"""標記點，和每個點該不該貼到雕刻上（眼皮、嘴唇、鼻孔內側的比重低）。"""

from mesh import Q
import pickle
import numpy as np

D = pickle.load(open("t1.pkl", "rb"))
m = D["mean"]
n = len(m)
F = D["F"]
v0 = D["V"]


def near(p):
    return int(np.argmin(((v0 - np.array(p)) ** 2).sum(1)))


mid = np.where(np.abs(v0[:, 0]) < 1e-4)[0]
inv = {int(o): i for i, o in enumerate(D["orig"])}
nose = inv[297]
chin = inv[5225]
D["mark_chin"] = chin
D["mark_nose"] = nose
D["mark_lip"] = inv[474]
eL = D["eyeL"]
D["mark_eye_in"] = int(eL[np.argmin(v0[eL, 0])])
D["mark_eye_out"] = int(eL[np.argmax(v0[eL, 0])])
mo = D["mouth"]
D["mark_mouth"] = int(mo[np.argmax(v0[mo, 0])])
# trust weight: inner lids, inner lips, nostrils, ear bowl are regularised more than matched
core = np.ones(n)
q = Q(F)


def rings(seed, k):
    s = set(map(int, seed))
    cur = set(s)
    out = [set(s)]
    for _ in range(k):
        nx = set()
        for v in cur:
            nx |= q.vn[v]
        nx -= s
        s |= nx
        cur = nx
        out.append(nx)
    return out


for key, ws in (
    ("eyeL", (0.05, 0.2, 0.6)),
    ("eyeR", (0.05, 0.2, 0.6)),
    ("mouth", (0.05, 0.3, 0.8)),
    ("nosL", (0.0, 0.05, 0.3)),
    ("nosR", (0.0, 0.05, 0.3)),
    ("neck", (0.3, 0.6)),
):
    for w, r in zip(ws, rings(D[key], len(ws) - 1)):
        for v in r:
            core[v] = min(core[v], w)
ear = (np.abs(v0[:, 0]) > 0.74) & (v0[:, 2] > 6.7) & (v0[:, 2] < 7.6) & (v0[:, 1] > -0.9)
print("ear", ear.sum())
D["core"] = core
D["earmask"] = ear
pickle.dump(D, open("t2.pkl", "wb"))
print({k: D[k] for k in D if k.startswith("mark")})
