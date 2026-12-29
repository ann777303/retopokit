"""從人體切出頭，挖開眼睛、嘴巴、鼻孔和脖子。"""

import pickle
import numpy as np
from scipy.spatial import cKDTree
from mesh import Q, load

V, F = load()
q = Q(F)


def le(a, b):
    L, c = q.loop(a, b)
    assert c, (a, len(L))
    return {(min(L[i], L[(i + 1) % len(L)]), max(L[i], L[(i + 1) % len(L)])) for i in range(len(L))}, L


def side(v, sel):
    return max(q.vn[v], key=sel)


def eloops(v0, size):
    for w in q.vn[v0]:
        L, c = q.loop(v0, w)
        if c and len(L) == size:
            return le(v0, w)


# mirror map
used = np.unique(F)
t = cKDTree(V[used])
d, i = t.query(V[used] * [-1, 1, 1])
print("mirror err", d.max())
mir = np.arange(len(V))
mir[used] = used[i]
bar = set()
e, neck = eloops(815, 42)
bar |= e


def ring(v, n, cond):
    for w in q.vn[v]:
        L, c = q.loop(v, w)
        if c and len(L) == n and cond(L):
            return le(v, w)
    raise 0


e, mouth = ring(520, 38, lambda L: True)
bar |= e


def flat(ax, lim):
    return lambda L: np.ptp(V[L][:, ax]) < lim


eye = ring(7787, 28, lambda L: np.ptp(V[L][:, 2]) < 0.09)[1]
nos = ring(7105, 12, lambda L: True)[1]


def alle(L):
    return {(min(a, b), max(a, b)) for a, b in zip(L, L[1:] + L[:1])}


eyeR = [int(mir[i]) for i in eye]
nosR = [int(mir[i]) for i in nos]
for L in (eye, eyeR, nos, nosR):
    bar |= alle(L)
# flood from crown
seen = set()
st = [q.vf[881][0]]
seen.add(st[0])
while st:
    f = st.pop()
    for a, b in zip(q.F[f], np.roll(q.F[f], -1)):
        k = (min(a, b), max(a, b))
        if k in bar:
            continue
        for g in q.ef[k]:
            if g not in seen:
                seen.add(g)
                st.append(g)
f = F[sorted(seen)]
print("faces", len(f))
u, i = np.unique(f, return_inverse=True)
inv = -np.ones(len(V), int)
inv[u] = np.arange(len(u))
D = dict(
    V=V[u],
    F=i.reshape(f.shape),
    orig=u,
    mir=inv[mir[u]],
    neck=inv[neck],
    mouth=inv[mouth],
    eyeL=inv[eye],
    eyeR=inv[eyeR],
    nosL=inv[nos],
    nosR=inv[nosR],
)
assert all((D[k] >= 0).all() for k in ("mir", "neck", "mouth", "eyeL", "eyeR", "nosL", "nosR"))
pickle.dump(D, open("t0.pkl", "wb"))
print(len(u))
q2 = Q(D["F"])
b = [k for k, v in q2.ef.items() if len(v) == 1]
print("boundary edges", len(b), "nonmanifold", sum(len(v) > 2 for v in q2.ef.values()))
