"""Crash types, behaviour and near misses (old vs new measure) of the control and the critic on paired scenarios."""

import re, sys, os
from nmlib import *
from concurrent.futures import ProcessPoolExecutor

CT = os.environ.get("CT", "risk_baseline_pretrained_2b_s%d")
CR = os.environ.get("CR", "risk_fixed_state_value_pretrained_2b_w10_l065_s%d")


def one(path):
    h, o = load(path)
    st = state(o)
    T, N = st.shape[:2]
    NE = h["active_count"]
    I_ = o["agent_i32"]
    M = o["metrics_f32"]
    pd_ = np.ascontiguousarray((I_[0, :, 1] == 2).astype(np.int32))
    a = np.zeros((T, NE, 14), np.float32)
    b = a.copy()
    L.run(st, T, N, NE, 0.3, 1.0, pd_, a)
    L.run(st, T, N, NE, 0.6, 2.0, pd_, b)
    keep = ~((I_[:, :NE, 8] > 0).any(0) | (I_[:, :NE, 9] > 0).any(0))
    col = (M[:, :NE, 0] > 0) & keep
    inf = (I_[:, :NE, 4] > 0) | (I_[:, :NE, 5] > 0) | (M[:, :NE, 0] > 0) | (M[:, :NE, 1] > 0)
    fi = np.where(inf.any(0), inf.argmax(0), T)
    tc = np.where(col.any(0), col.argmax(0), 10**6)
    tt = np.arange(T)[:, None]
    ok = keep & (tt >= 2) & (tt < fi) & (st[:, :NE, 0] > -9000)
    old = np.minimum(sev(a[..., 0]) + prox(a[..., 2]), 10) / 10
    strict = np.minimum(a[..., 7], a[..., 11])
    wide = np.minimum(b[..., 7], b[..., 11])
    new = np.maximum(np.maximum(sev(np.minimum(a[..., 5], a[..., 11])), 0.5 * sev(a[..., 7])), 0.2 * sev(wide)) / 10
    v = np.abs(st[:, :NE, 7])
    R = dict(
        n=keep.sum(),
        steps=ok.sum(),
        dist=(v * ok).sum() * 0.3,
        old=(old * ok).sum(),
        new=(new * ok).sum(),
        old_nm=((a[..., 0] < 1.5) & ok).sum(),
        con_nm=((strict < 1.5) & ok).sum(),
        wide_nm=((wide < 1.5) & ok).sum(),
        old_off=((a[..., 0] < 1.5) & (wide >= 3) & ok).sum(),
        close=((a[..., 3] < 0.5) & (v > 1) & ok).sum(),
    )
    # time gap to a car ahead in the same direction, and speed when a pedestrian is within 20 m ahead
    i0 = np.zeros(0)
    e = st[:, :NE]
    hw = []
    pv = []
    fv = []
    for t in range(2, T, 3):
        x = st[t]
        dx = x[None, :, 0] - e[t][:, None, 0]
        dy = x[None, :, 1] - e[t][:, None, 1]
        c = e[t][:, None, 3]
        s = e[t][:, None, 4]
        lon = dx * c + dy * s
        lat = -dx * s + dy * c
        lv = np.abs(x[None, :, 2] - e[t][:, None, 2]) < 1.7
        cosh = c * x[None, :, 3] + s * x[None, :, 4]
        val = x[None, :, 0] > -9000
        m = ok[t] & (v[t] > 3)
        ah = val & lv & (lon > 0) & (np.abs(lat) < 1.5) & (cosh > 0.9) & (pd_[None] == 0)
        g = np.where(ah, lon - x[None, :, 5] / 2 - e[t][:, None, 5] / 2, 99).min(1)
        k = m & (g < 40)
        hw.append((np.maximum(g, 0) / np.maximum(v[t], 0.1))[k])
        pa = val & lv & (lon > 0) & (lon < 25) & (np.abs(lat) < 6) & (pd_[None] == 1)
        pp = pa.any(1) & ok[t]
        pv.append(v[t][pp])
        fv.append(v[t][ok[t]])
    R["hw"] = np.concatenate(hw)
    R["pv"] = np.concatenate(pv)
    R["fv"] = np.concatenate(fv)
    cr = []
    for k in np.where(col.any(0))[0]:
        t = tc[k]
        z = []
        for j in range(N):
            if j == k or st[t, j, 0] < -9000 or abs(st[t, j, 2] - st[t, k, 2]) > 1.7:
                continue
            g = np.zeros(1, np.float32)
            L.future_gap(st, T, N, np.array([[t, k, j]], np.int32), 1, 0, g)
            z.append((g[0], np.hypot(*(st[t, j, :2] - st[t, k, :2])), j))
        if not z:
            continue
        _, _, j = min(z)
        p = max(t - 1, 0)
        E = st[p, k]
        P = st[p, j]
        d = P[:2] - E[:2]
        d = d / (np.hypot(*d) + 1e-6)
        f = d[0] * E[3] + d[1] * E[4]
        ch = E[3] * P[3] + E[4] * P[4]
        w = slice(max(t - 10, 0), t)
        ped = I_[t, j, 1] == 2
        age = 0
        if ped:
            r = t
            while r > 0 and st[r - 1, j, 0] > -9000:
                r -= 1
            age = (t - r) * 0.3
        kind = (
            ("ped early" if age > 3 else "ped popup")
            if ped
            else "rear: other behind"
            if f < -0.7
            else "head-on"
            if ch < -0.7
            else "same dir: other ahead"
            if ch > 0.7 and f > 0.7
            else "same dir: side"
            if ch > 0.7
            else "crossing"
        )
        cr.append(
            (
                int(h["scenario_id"][-2:] == "xx"),
                int(k),
                kind,
                float(M[t, k, 12]),
                float(abs(E[7])),
                float(abs(P[7]) if P[0] > -9000 else 0),
                int(I_[w, j, 8].any()),
                int(I_[w, j, 9].any()),
                float(v[max(t - 7, 0), k] - v[p, k]),
                float(age),
            )
        )
    return os.path.basename(path), R, cr


def get(run):
    fs = sorted(
        glob.glob(S + f"rec/{run}/**/*.zlib", recursive=True),
        key=lambda f: re.search(r"(.*)__ep", os.path.basename(f)).group(1),
    )
    with ProcessPoolExecutor(int(os.environ.get("W", "5"))) as ex:
        return list(ex.map(one, fs, chunksize=2))


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]]
    D = {}
    for s in seeds:
        for g, n in (("control", CT % s), ("critic", CR % s)):
            D[g, s] = get(n)
    key = lambda r: re.search(r"(.*)__ep", r[0]).group(1)
    for s in seeds:
        print(
            "paired scenarios",
            s,
            [key(r) for r in D["control", s]] == [key(r) for r in D["critic", s]],
            len(D["control", s]),
        )
    tot = lambda R, k: sum(r[1][k] for r in R)
    kinds = [
        "ped popup",
        "ped early",
        "rear: other behind",
        "same dir: other ahead",
        "same dir: side",
        "crossing",
        "head-on",
    ]

    def cnt(R, f):
        return 1000 * sum(1 for r in R for c in r[2] if f(c)) / tot(R, "n")

    rows = (
        [("all crashes", lambda c: 1)]
        + [(k, lambda c, k=k: c[2] == k) for k in kinds]
        + [
            ("at fault", lambda c: c[3] > 0),
            ("not at fault", lambda c: c[3] == 0),
            ("partner blind", lambda c: c[6]),
            ("partner phantom", lambda c: c[7]),
            ("undisturbed vehicle", lambda c: not c[6] and not c[7] and not c[2].startswith("ped")),
            ("own speed <1", lambda c: c[4] < 1),
            ("own speed 1-5", lambda c: 1 <= c[4] < 5),
            ("own speed >=5", lambda c: c[4] >= 5),
        ]
    )
    rng = np.random.default_rng(0)

    def ci(fn):
        ns = len(D["control", seeds[0]])
        B = []
        for _ in range(1000):
            ix = rng.integers(0, ns, ns)
            B.append(fn(ix))
        return np.percentile(B, [2.5, 97.5])

    print(f"\n{'per 1000 cars':24s} control critic change  95% CI (scenario bootstrap)   per seed | counts")
    for n, f in rows:
        A = {
            g: np.array([[sum(1 for c in r[2] if f(c)) for r in D[g, s]] for s in seeds]) for g in ("control", "critic")
        }
        K = {g: np.array([[r[1]["n"] for r in D[g, s]] for s in seeds]) for g in A}
        ch = lambda ix: 100 * (
            A["critic"][:, ix].sum()
            / K["critic"][:, ix].sum()
            / max(A["control"][:, ix].sum() / K["control"][:, ix].sum(), 1e-9)
            - 1
        )
        al = np.arange(A["control"].shape[1])
        lo, hi = ci(ch) if A["control"].sum() > 5 else (np.nan, np.nan)
        print(
            f"{n:24s} {1000 * A['control'].sum() / K['control'].sum():6.2f} {1000 * A['critic'].sum() / K['critic'].sum():6.2f}  {ch(al):+5.0f}%  [{lo:+.0f}, {hi:+.0f}]   "
            + " ".join(
                f"{100 * (A['critic'][i].sum() / max(A['control'][i].sum(), 1) - 1):+.0f}" for i in range(len(seeds))
            )
            + f" | {A['control'].sum()} {A['critic'].sum()}"
        )
    print("\nnear misses and behaviour")
    for n, fn in (
        ("old score mean", lambda x: x["old"] / x["steps"]),
        ("new score mean", lambda x: x["new"] / x["steps"]),
        ("old TTC<1.5 time %", lambda x: 100 * x["old_nm"] / x["steps"]),
        ("new contact<1.5 time %", lambda x: 100 * x["con_nm"] / x["steps"]),
        ("new within 0.6m time %", lambda x: 100 * x["wide_nm"] / x["steps"]),
        ("old flagged, >0.6 m off, %", lambda x: 100 * x["old_off"] / x["steps"]),
        ("gap <0.5 m moving %", lambda x: 100 * x["close"] / x["steps"]),
        ("distance km/car", lambda x: x["dist"] / x["n"] / 1000),
    ):
        ks = ("old", "new", "steps", "old_nm", "con_nm", "wide_nm", "old_off", "close", "dist", "n")
        X = {
            (g, s): {k: np.array([r[1][k] for r in D[g, s]], float) for k in ks}
            for g in ("control", "critic")
            for s in seeds
        }

        def ch(ix, g=None):
            y = [fn({k: sum(X[g_, s][k][ix].sum() for s in seeds) for k in ks}) for g_ in ("control", "critic")]
            return y if g else 100 * (y[1] / y[0] - 1)

        al = np.arange(len(D["control", seeds[0]]))
        c, k = ch(al, 1)
        lo, hi = ci(ch)
        print(
            f"{n:28s} {c:8.4f} {k:8.4f} {100 * (k / c - 1):+5.1f}%  [{lo:+.1f}, {hi:+.1f}]  per seed "
            + " ".join(
                f"{100 * (fn({q: X['critic', s][q].sum() for q in ks}) / fn({q: X['control', s][q].sum() for q in ks}) - 1):+.0f}"
                for s in seeds
            )
        )
    for n, k in (("time gap to car ahead s", "hw"), ("speed near pedestrian", "pv"), ("speed all", "fv")):
        o = {g: np.concatenate([r[1][k] for s in seeds for r in D[g, s]]) for g in ("control", "critic")}
        print(
            f"{n:26s}"
            + "  ".join(
                f"{g}: p10 {np.percentile(v, 10):.2f} median {np.median(v):.2f} mean {v.mean():.2f} (n={len(v)})"
                for g, v in o.items()
            )
        )
