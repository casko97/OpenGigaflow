"""Conflict episodes in recorded replays: braking onset and minimum time to contact.
usage: RISK_ANALYSIS_DIR=<dir with rec/> CT=<control pattern> CR=<other pattern> python conflicts.py <seed>...   (patterns with %d for the seed)"""

import os, re, sys
from concurrent.futures import ProcessPoolExecutor
from nmlib import *

DT_SECONDS = 0.3
CONFLICT_ENTER_TTC_SECONDS = float(os.environ.get("ENTER_TTC", "3.0"))
CRITICAL_TTC_SECONDS = 1.5
SEVERE_TTC_SECONDS = 0.5
MIN_EGO_SPEED_MPS = 1.0
BRAKE_DECEL_MPS2 = 1.0
HARD_BRAKE_DECEL_MPS2 = 3.0
LOOKBACK_STEPS = 5  # 1.5 s before onset
MARGIN_M = 0.3
PEDESTRIAN_MARGIN_M = 1.0
AHEAD_COS = 0.3


def one(path):
    header, chunks = load(path)
    st = state(chunks)
    T, N = st.shape[:2]
    NE = header["active_count"]
    I_ = chunks["agent_i32"]
    M = chunks["metrics_f32"]
    is_ped = np.ascontiguousarray((I_[0, :, 1] == 2).astype(np.int32))
    out = np.zeros((T, NE, 14), np.float32)
    L.run(st, T, N, NE, MARGIN_M, PEDESTRIAN_MARGIN_M, is_ped, out)
    use_ctrv = out[..., 11] < out[..., 7]
    ttc = np.where(use_ctrv, out[..., 11], out[..., 7])
    partner = np.where(use_ctrv, out[..., 12], out[..., 8]).astype(int)
    self_disturbed = (I_[:, :NE, 8] > 0).any(0) | (I_[:, :NE, 9] > 0).any(0)
    infraction = (I_[:, :NE, 4] > 0) | (I_[:, :NE, 5] > 0) | (M[:, :NE, 0] > 0) | (M[:, :NE, 1] > 0)
    first_infraction = np.where(infraction.any(0), infraction.argmax(0), T)
    collided = M[:, :NE, 0] > 0
    speed = np.abs(st[:, :NE, 7])
    decel = np.zeros((T, NE), np.float32)
    decel[1:] = (speed[:-1] - speed[1:]) / DT_SECONDS
    valid = st[:, :NE, 0] > -9000
    dist_m = 0.0
    rows = []
    for i in range(NE):
        if self_disturbed[i]:
            continue
        end = min(first_infraction[i] + 1, T)
        dist_m += float((speed[2:end, i] * valid[2:end, i]).sum()) * DT_SECONDS
        inside = np.zeros(T, bool)
        inside[2:end] = (ttc[2:end, i] < CONFLICT_ENTER_TTC_SECONDS) & valid[2:end, i]
        edges = np.diff(inside.astype(np.int8), prepend=0, append=0)
        starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
        for t0, t1 in zip(starts, stops):
            if t0 < 3 or speed[t0, i] < MIN_EGO_SPEED_MPS:
                continue
            j = partner[t0, i]
            if j < 0:
                continue
            e, p = st[t0 - 1, i], st[t0 - 1, j]
            d = p[:2] - e[:2]
            d = d / (np.hypot(*d) + 1e-6)
            forward = d[0] * e[3] + d[1] * e[4]
            where = "ahead" if forward > AHEAD_COS else "behind" if forward < -AHEAD_COS else "side"
            window = slice(t0, t1)
            braking = np.where(decel[max(t0 - LOOKBACK_STEPS, 1) : t1, i] >= BRAKE_DECEL_MPS2)[0]
            brake_rel_s = (braking[0] + max(t0 - LOOKBACK_STEPS, 1) - t0) * DT_SECONDS if len(braking) else np.nan
            brake_step = braking[0] + max(t0 - LOOKBACK_STEPS, 1) if len(braking) else -1
            rows.append(
                dict(
                    where=where,
                    ped=bool(is_ped[j]),
                    partner_blind=bool(I_[t0, j, 8] > 0),
                    speed=float(speed[t0, i]),
                    min_ttc=float(ttc[window, i].min()),
                    ttc_at_brake=float(ttc[brake_step, i]) if brake_step > t0 else np.nan,
                    mean_decel_first_second=float(decel[t0 : min(t0 + 4, T), i].mean()),
                    brake_rel_s=float(brake_rel_s),
                    max_decel=float(decel[window, i].max()),
                    duration_s=float((t1 - t0) * DT_SECONDS),
                    crash=bool(collided[t0 : min(t1 + 1, T), i].any()),
                )
            )
    return os.path.basename(path), dist_m, rows


def get(run):
    import pickle

    cache = (
        S
        + f"conf_cache/{run}"
        + ("" if CONFLICT_ENTER_TTC_SECONDS == 3.0 else f"_enter{CONFLICT_ENTER_TTC_SECONDS:g}")
        + ".pkl"
    )
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    os.makedirs(S + "conf_cache", exist_ok=True)
    files = sorted(
        glob.glob(S + f"rec/{run}/**/*.zlib", recursive=True),
        key=lambda f: re.search(r"(.*)__ep", os.path.basename(f)).group(1),
    )
    with ProcessPoolExecutor(int(os.environ.get("W", "6"))) as ex:
        result = list(ex.map(one, files, chunksize=2))
    pickle.dump(result, open(cache, "wb"))
    return result


STATS = (
    ("conflicts per km", None),
    ("reach <1.5 s %", lambda r: 100 * np.mean([x["min_ttc"] < CRITICAL_TTC_SECONDS for x in r])),
    ("reach <0.5 s %", lambda r: 100 * np.mean([x["min_ttc"] < SEVERE_TTC_SECONDS for x in r])),
    ("min TTC median s", lambda r: np.median([x["min_ttc"] for x in r])),
    ("braking by onset %", lambda r: 100 * np.mean([x["brake_rel_s"] <= 0 for x in r])),
    ("never brakes %", lambda r: 100 * np.mean([np.isnan(x["brake_rel_s"]) for x in r])),
    (
        "brake delay after onset median s",
        lambda r: np.nanmedian([x["brake_rel_s"] if x["brake_rel_s"] > 0 else np.nan for x in r] + [np.nan]),
    ),
    ("TTC at brake onset (after onset) med s", lambda r: np.nanmedian([x["ttc_at_brake"] for x in r] + [np.nan])),
    ("mean decel first 1 s m/s2", lambda r: np.mean([x["mean_decel_first_second"] for x in r])),
    ("hard brake (>=3 m/s2) %", lambda r: 100 * np.mean([x["max_decel"] >= HARD_BRAKE_DECEL_MPS2 for x in r])),
    ("speed at onset median m/s", lambda r: np.median([x["speed"] for x in r])),
    ("conflict ends in crash %", lambda r: 100 * np.mean([x["crash"] for x in r])),
)
SUBSETS = (
    ("all", lambda x: True),
    ("vehicle ahead", lambda x: x["where"] == "ahead" and not x["ped"]),
    ("pedestrian", lambda x: x["ped"]),
    ("vehicle behind", lambda x: x["where"] == "behind" and not x["ped"]),
    ("vehicle side", lambda x: x["where"] == "side" and not x["ped"]),
)


def stat_value(name, fn, scen, rows):
    if fn is None:
        return 1000 * sum(len(r) for r in rows) / max(sum(scen), 1e-9)
    flat = [x for r in rows for x in r]
    return fn(flat) if flat else np.nan


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]]
    groups = {"A": os.environ["CT"], "B": os.environ["CR"]}
    data = {g: [] for g in groups}
    for g, pattern in groups.items():
        for s in seeds:
            data[g] += get(pattern % s)
    keyed = {
        g: {re.search(r"(.*)__ep", f).group(1) + f"#{k // 240}": (d, r) for k, (f, d, r) in enumerate(v)}
        for g, v in data.items()
    }
    keys = sorted(set(keyed["A"]) & set(keyed["B"]))
    print(f"A={groups['A']}  B={groups['B']}  seeds {seeds}  paired scenario-runs {len(keys)}")
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(keys), len(keys)) for _ in range(200)]
    for subset_name, keep in SUBSETS:
        sel = {g: [([x for x in keyed[g][k][1] if keep(x)], keyed[g][k][0]) for k in keys] for g in groups}
        n = {g: sum(len(r) for r, _ in sel[g]) for g in groups}
        print(f"\n[{subset_name}]  conflicts A {n['A']}  B {n['B']}")
        for name, fn in STATS:
            vals = {
                g: stat_value(name, fn, None, [r for r, _ in sel[g]]) if fn else 1000 * n[g] / sum(d for _, d in sel[g])
                for g in groups
            }
            diffs = []
            for ix in boot:
                a = [sel["A"][q] for q in ix]
                b = [sel["B"][q] for q in ix]
                if fn is None:
                    va = 1000 * sum(len(r) for r, _ in a) / sum(d for _, d in a)
                    vb = 1000 * sum(len(r) for r, _ in b) / sum(d for _, d in b)
                else:
                    fa = [x for r, _ in a for x in r]
                    fb = [x for r, _ in b for x in r]
                    if not fa or not fb:
                        continue
                    va, vb = fn(fa), fn(fb)
                diffs.append(vb - va)
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan)
            print(
                f"  {name:34s} A {vals['A']:7.2f}  B {vals['B']:7.2f}  B-A {vals['B'] - vals['A']:+7.2f}  [{lo:+.2f}, {hi:+.2f}]"
            )
