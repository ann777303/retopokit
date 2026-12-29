"""隨機混合 MakeHuman 的臉型、年齡、表情，做成 110 個參數的臉型統計模型。"""

import glob
import os
import pickle
import numpy as np
from mesh import P

D = pickle.load(open("t0.pkl", "rb"))
u = D["orig"]
n = len(u)
inv = {int(o): i for i, o in enumerate(u)}
T = P + "targets/"


def tgt(p):
    d = np.zeros((n, 3), np.float32)
    for l in open(p):
        if l[0] == "#":
            continue
        s = l.split()
        if len(s) == 4:
            i = inv.get(int(s[0]))
            if i is not None:
                x, y, z = map(float, s[1:])
                d[i] = (x, -z, y)
    return d


M = {}
for p in glob.glob(T + "macrodetails/*.target"):
    M[os.path.basename(p)[:-7]] = tgt(p)
det = {}
for d in "cheek chin ears eyebrows eyes forehead head mouth neck nose".split():
    for p in glob.glob(T + d + "/*.target"):
        k = d + "/" + os.path.basename(p)[:-7]
        t = tgt(p)
        if np.abs(t).max() > 0:
            det[k] = t
print(len(M), len(det))
EX = {}
for p in glob.glob(T + "expression/units/caucasian/*.target"):
    EX[os.path.basename(p)[:-7]] = tgt(p)
print("expr", len(EX))
# pair l/r and +/-
OPP = dict(
    decr="incr", down="up", **{"in": "out"}, backward="forward", compress="uncompress", concave="convex", push1="push1"
)
sym = {}
for k, t in det.items():
    b = k.split("/")
    if b[1].startswith("r-"):
        continue
    if b[1].startswith("l-"):
        r = det.get(b[0] + "/r" + b[1][1:])
        sym[b[0] + "/" + b[1][2:]] = (t, r)
    elif not b[1].endswith("trans-in") and not b[1].endswith("trans-out"):
        sym[k] = (t, None)
groups = {}
for k in sym:
    s = k.rsplit("-", 1)
    groups.setdefault(s[0], []).append(k)
print(len(groups))
V0 = D["V"]
rng = np.random.default_rng(1)
z = V0[:, 2]
nb, nt = 5.75, 6.75  # neck bend range
S = []
head = V0[:, 2] > 6.15


def macro():
    races = rng.dirichlet([0.6] * 3)
    g = rng.random()
    if rng.random() < 0.6:
        g = round(g)
    a = rng.choice(["baby", "child", "young", "old"], p=[0.06, 0.18, 0.5, 0.26])
    b = rng.choice(["child", "young", "old"])
    wa = rng.random() if rng.random() < 0.5 else 1
    m = rng.choice(["minmuscle", "averagemuscle", "maxmuscle"], p=[0.2, 0.6, 0.2])
    w = rng.choice(["minweight", "averageweight", "maxweight"], p=[0.25, 0.45, 0.3])
    d = np.zeros((n, 3))
    for age, wt in ((a, wa), (b, 1 - wa)):
        if wt == 0:
            continue
        for gn, gw in (("male", g), ("female", 1 - g)):
            if gw == 0:
                continue
            for r, rw in zip(("caucasian", "asian", "african"), races):
                d += wt * gw * rw * M[f"{r}-{gn}-{age}"]
            k = f"universal-{gn}-{age}-{m}-{w}"
            if k in M:
                d += wt * gw * M[k]
            else:
                miss.add(k)
    return d


miss = set()


def procr(X, Y, idx):
    a, b = X[idx], Y[idx]
    ma, mb = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    sc = s.sum() / ((a - ma) ** 2).sum()
    return (X - ma) @ R * sc + mb


gl = list(groups.values())
for it in range(3600):
    v = V0 + macro()
    for g in gl:
        if rng.random() < 0.45:
            k = g[rng.integers(len(g))]
            w = min(abs(rng.normal(0, 0.55)), 1.3)
            l, r = sym[k]
            if k.startswith("neck"):
                w *= 0.7
            v = v + w * l
            if r is not None:
                v = v + w * (rng.uniform(0.8, 1.2) if rng.random() < 0.2 else 1) * r
    if rng.random() < 0.45:
        v = v + rng.choice([0.3, 0.6, 0.9, 1.1]) * EX["mouth-open"]
    if rng.random() < 0.35:
        a = rng.uniform(0.3, 1.05)
        k = rng.choice(["closure", "slit", "opened-up", "closure"])
        v = v + a * EX["eye-left-" + k] + (a if rng.random() < 0.8 else 0) * EX["eye-right-" + k]
    if rng.random() < 0.55:
        for k in rng.choice(
            [
                "mouth-compression",
                "mouth-corner-puller",
                "mouth-corner-puller",
                "mouth-depression-retraction",
                "mouth-depression",
                "mouth-elevation",
                "mouth-eversion",
                "mouth-parling",
                "mouth-protusion",
                "mouth-pursing",
                "mouth-retraction",
                "mouth-upward-retraction",
                "nose-compression",
                "nose-depression",
            ],
            2,
        ):
            v = v + rng.uniform(0.2, 0.9) * EX[k]
    if rng.random() < 0.35:
        k = rng.choice(["down", "extern-up", "inner-up", "up"])
        a = rng.uniform(0.3, 1)
        v = v + a * EX["eyebrows-left-" + k] + a * EX["eyebrows-right-" + k]
    if rng.random() < 0.6:  # neck bend, head stays, neck swings
        for ax, mx in ((0, 0.45), (1, 0.12)):
            a = rng.normal(0, mx) * 0.6
            t = np.clip((nt - z) / (nt - nb), 0, 1)
            t = t * t * (3 - 2 * t)
            back = np.clip((v[:, 1] + 0.9) / 0.6, 0, 1)
            t = t * np.where(z > 6.2, back, 1)
            c = np.array([0, -0.35, 6.7])
            p = v - c
            s, co = np.sin(a * t), np.cos(a * t)
            if ax == 0:
                q = np.stack([p[:, 0], co * p[:, 1] - s * p[:, 2], s * p[:, 1] + co * p[:, 2]], 1)
            else:
                q = np.stack([co * p[:, 0] + s * p[:, 2], p[:, 1], -s * p[:, 0] + co * p[:, 2]], 1)
            v = q + c
    S.append(v)
print("missing", list(miss)[:3], len(miss))
S = np.array(S)
ref = V0 - V0[head].mean(0)
for _ in range(2):
    S = np.array([procr(x, ref, head) for x in S])
    ref = S.mean(0)
    ref = (ref + ref[D["mir"]] * [-1, 1, 1]) / 2
    ref -= ref[head].mean(0)
    ref /= np.ptp(ref[head][:, 2])
S = np.array([procr(x, ref, head) for x in S])
X = (S - ref).reshape(len(S), -1).astype(np.float32)
fw = 1 + 3 * np.exp(-(((V0[:, 0]) / 0.8) ** 4 + ((V0[:, 2] - 6.9) / 0.8) ** 4)) * (V0[:, 1] < -0.7)
for k, c in (("eyeL", 4), ("eyeR", 4), ("mouth", 3)):
    dd = np.min(np.linalg.norm(V0[:, None] - V0[D[k]][None], axis=2), 1)
    fw += c * np.exp(-((dd / 0.12) ** 2))
fw[V0[:, 2] < 6.0] = 0.3
XW = X * np.repeat(np.sqrt(fw), 3)[None].astype(np.float32)
C = XW @ XW.T / len(X)
w, U = np.linalg.eigh(C)
w = w[::-1]
U = U[:, ::-1]
print("var kept", [(k, round(w[:k].sum() / w.sum(), 4)) for k in (20, 40, 60, 80, 100)])
K = 110
modes = (U[:, :K].T @ X) / np.sqrt(len(X))  # scaled so coeff~N(0,1)
D["mean"] = ref
D["modes"] = modes.reshape(K, n, 3).astype(np.float32)
pickle.dump(D, open("t1.pkl", "wb"))
