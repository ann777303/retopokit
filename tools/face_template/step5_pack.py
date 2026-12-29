"""打包成 native/src/face_model.bin 和 face_template.json。"""

import json
import os
import pickle
import struct
import numpy as np

D = pickle.load(open("t2.pkl", "rb"))
L = pickle.load(open("lod.pkl", "rb"))
m = D["mean"]
n = len(m)
mir = D["mir"]
V = D["V"]
inv = {int(o): i for i, o in enumerate(D["orig"])}
E = D["earmask"] & (V[:, 0] > 0)
ei = np.nonzero(E)[0]
et = int(ei[np.argmax(V[ei, 2])])
cand = ei[(V[ei, 0] > 0.74)]
eb = int(cand[np.argmin(V[cand, 2])])
marks = [
    ("nose", D["mark_nose"]),
    ("chin", D["mark_chin"]),
    ("eye_in.L", D["mark_eye_in"]),
    ("eye_out.L", D["mark_eye_out"]),
    ("mouth.L", D["mark_mouth"]),
    ("ear_top.L", et),
    ("ear_low.L", eb),
]
marks += [(a[:-1] + "R", int(mir[i])) for a, i in marks if a.endswith(".L")]
full = dict(F=D["F"], ids=np.repeat(np.arange(n)[:, None], 3, 1), w=np.tile([1.0, 0, 0], (n, 1)))
lods = [L[2], L[1], L[0], full]
out = dict(
    mean=m.astype(np.float32),
    modes=D["modes"].astype(np.float16),
    F=D["F"].astype(np.uint16),
    mir=mir.astype(np.uint16),
    core=D["core"].astype(np.float32),
    neck=D["neck"].astype(np.uint16),
    mark_chin=np.array(D["mark_chin"]),
    mark_names=np.array([a for a, _ in marks]),
    mark_ids=np.array([i for _, i in marks]),
)
for k in ("eyeL", "eyeR", "mouth", "nosL", "nosR"):
    out["ring_" + k] = D[k].astype(np.uint16)
out["ear"] = np.nonzero(D["earmask"])[0].astype(np.uint16)
for i, l in enumerate(lods):
    out[f"lod{i}_F"] = l["F"].astype(np.uint16)
    out[f"lod{i}_ids"] = l["ids"].astype(np.uint16)
    out[f"lod{i}_w"] = l["w"].astype(np.float32)
    print(i, len(l["F"]))
d = out
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "native", "src")
n = len(d["mean"])
K = len(d["modes"])
rim = np.where(np.isin(np.arange(n), d["neck"]), 1.0, d["core"])
o = bytearray()


def i32(a):
    a = np.asarray(a, "<i4").ravel()
    o.extend(struct.pack("<i", a.size))
    o.extend(a.tobytes())


def f32(a):
    a = np.asarray(a, "<f4").ravel()
    o.extend(struct.pack("<i", a.size))
    o.extend(a.tobytes())


i32([n, K])
f32(d["mean"])
m = d["modes"].astype(np.float64).reshape(K, -1)
sc = np.abs(m).max(1) / 32767
f32(sc)
q = np.round(m / sc[:, None]).astype("<i2")
o.extend(struct.pack("<i", q.size))
o.extend(q.tobytes())
i32(d["F"])
i32(d["mir"])
f32(d["core"])
f32(rim)
i32(d["neck"])
i32([d["mark_chin"]])
for r in ("eyeL", "eyeR", "mouth"):
    i32(d["ring_" + r])
for l in range(4):
    i32(d[f"lod{l}_ids"])
    f32(d[f"lod{l}_w"])
open(os.path.join(SRC, "face_model.bin"), "wb").write(o)
print(len(o) / 1e6, "MB")
# Python 那邊只需要面、標記點和選取集
F = d["F"].astype(int)
e = np.vstack([np.stack([F[:, k], F[:, (k + 1) % 4]], 1) for k in range(4)])


def grow(ids, t):
    a = np.zeros(n, bool)
    a[ids] = True
    for _ in range(t):
        a[e[a[e].any(1)].ravel()] = True
    return np.nonzero(a)[0]


sets = dict(
    eyelid_L=grow(d["ring_eyeL"], 5),
    eyelid_R=grow(d["ring_eyeR"], 5),
    lips=grow(d["ring_mouth"], 6),
    ears=d["ear"],
    neck_edge=d["neck"],
)
J = dict(marks=dict(zip(map(str, d["mark_names"]), map(int, d["mark_ids"]))), levels=[])
mean = d["mean"]
J["guess"] = {k: [round(float(x), 4) for x in mean[i]] for k, i in J["marks"].items()}
J["bounds"] = [mean.min(0).tolist(), mean.max(0).tolist()]
for l in range(4):
    ids = d[f"lod{l}_ids"].astype(int)
    w = d[f"lod{l}_w"].astype(float)
    L = dict(count=len(ids), faces=d[f"lod{l}_F"].astype(int).tolist(), sets={})
    for k, v in sets.items():
        a = np.zeros(n)
        a[v] = 1
        L["sets"][k] = np.nonzero((a[ids] * w).sum(1) > 0.5)[0].tolist()
    f = d[f"lod{l}_F"].astype(int)
    ed = np.sort(np.vstack([np.stack([f[:, k], f[:, (k + 1) % 4]], 1) for k in range(4)]), 1)
    u, c = np.unique(ed, axis=0, return_counts=True)
    bv = np.unique(u[c == 1])
    pz = (mean[ids] * w[:, :, None]).sum(1)[:, 2]
    L["sets"]["neck_edge"] = [int(i) for i in bv if pz[i] < mean[int(d["mark_chin"]), 2] - 0.05]
    L["sets"]["loose"] = np.nonzero((d["core"].astype(float)[ids] * w).sum(1) <= 0.45)[0].tolist()
    J["levels"].append(L)
    print(l, len(ids), len(L["faces"]), {k: len(v) for k, v in L["sets"].items()})
json.dump(J, open(os.path.join(SRC, "face_template.json"), "w"), separators=(",", ":"))
