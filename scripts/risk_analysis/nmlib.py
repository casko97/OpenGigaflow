"""Shared replay loading and the near-miss C library for the risk replay analysis."""

import ctypes, glob, json, os, struct, subprocess, zlib
import numpy as np

S = os.path.join(os.environ.get("RISK_ANALYSIS_DIR", "experiments/risk_replays"), "")
LIB_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(LIB_DIR, "near_miss.so")
if not os.path.exists(LIB_PATH) or os.path.getmtime(LIB_PATH) < os.path.getmtime(os.path.join(LIB_DIR, "near_miss.c")):
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", "-o", LIB_PATH, os.path.join(LIB_DIR, "near_miss.c"), "-lm"], check=True
    )
L = ctypes.CDLL(LIB_PATH)
fp = np.ctypeslib.ndpointer(np.float32, flags="C")
ip = np.ctypeslib.ndpointer(np.int32, flags="C")
dp = np.ctypeslib.ndpointer(np.float64, flags="C")
I = ctypes.c_int
L.run.argtypes = [fp, I, I, I, ctypes.c_float, ctypes.c_float, ip, fp]
L.future_gap.argtypes = [fp, I, I, ip, I, I, fp]
L.bench.argtypes = [fp, I, I, I, ctypes.c_float, dp]


def load(f):
    d = zlib.decompress(open(f, "rb").read())
    n = struct.unpack("<I", d[:4])[0]
    h = json.loads(d[4 : 4 + n])
    out = {}
    for k in ("agent_f32", "agent_i32", "metrics_f32"):
        c = h["chunks"][k]
        out[k] = np.frombuffer(
            d, c["dtype"], int(np.prod(c["shape"])), 4 + n + ((-(4 + n)) % 4 if (4 + n) % 4 else 0) + c["offset"]
        ).reshape(c["shape"])
    return h, out


def state(o):
    A = o["agent_f32"]
    h = A[..., 3]
    v = A[..., 6]
    w = np.zeros_like(v)
    valid = A[..., 0] > -9000
    sgn = np.ones_like(v)
    if len(A) > 1:
        dx = np.diff(A[..., 0], axis=0)
        dy = np.diff(A[..., 1], axis=0)
        fwd = dx * np.cos(h[1:]) + dy * np.sin(h[1:])
        sgn[1:] = np.where(fwd < -0.02, -1, 1)
        dh = (np.diff(h, axis=0) + np.pi) % (2 * np.pi) - np.pi
        ok = valid[1:] & valid[:-1]
        w[1:] = np.where(ok & (np.abs(dh) < 1) & (v[1:] > 0.1), dh / 0.3, 0)
    ped = o["agent_i32"][..., 1] == 2
    w = np.where(ped, 0, w)
    return np.ascontiguousarray(
        np.stack([A[..., 0], A[..., 1], A[..., 2], np.cos(h), np.sin(h), A[..., 4], A[..., 5], v * sgn, w], -1).astype(
            np.float32
        )
    )


def sev(t):
    r = np.zeros_like(t)
    c = t < 1.5
    r[c] = np.minimum(np.exp(1 / np.maximum(t[c], 0.1)), 10)
    w = (t >= 1.5) & (t < 3)
    r[w] = (3 - t[w]) / 1.5
    return r


def prox(d):
    return np.where(d < 4, 10 * np.clip(1 - d / 4, 0, 1) ** 4, 0)
