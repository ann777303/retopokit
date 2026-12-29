"""一次收掉一整條四邊面，做出三種比較低的密度，保持全四邊面和左右對稱。"""

import bpy  # noqa: F401  要先載入，mathutils 才找得到
import pickle
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mesh import Q

D = pickle.load(open("t2.pkl", "rb"))
V0 = D["mean"]
N = len(V0)
mir = D["mir"]


def strips(q):
    seen = set()
    out = []
    opp = {}
    for i, f in enumerate(q.F):
        for k in range(4):
            a = (min(f[k], f[(k + 1) % 4]), max(f[k], f[(k + 1) % 4]))
            b = (min(f[(k + 2) % 4], f[(k + 3) % 4]), max(f[(k + 2) % 4], f[(k + 3) % 4]))
            opp.setdefault(a, []).append((i, b))
    for e in list(q.ef):
        if e in seen:
            continue
        S = [e]
        seen.add(e)
        st = [e]
        while st:
            x = st.pop()
            for i, b in opp[x]:
                if b not in seen:
                    seen.add(b)
                    S.append(b)
                    st.append(b)
        out.append(S)
    return out


BD = np.zeros(N, bool)
for k in ("eyeL", "eyeR", "mouth", "nosL", "nosR", "neck"):
    BD[D[k]] = True
v0_ = D["V"]
MID = np.abs(v0_[:, 0]) < 1e-4
EAR = D["earmask"]
ec = v0_[EAR & (v0_[:, 0] > 0)]
ec = (ec.min(0) + ec.max(0)) / 2
_r = np.hypot((v0_[:, 1] - ec[1]) / 0.16, (v0_[:, 2] - ec[2]) / 0.26)
RIM = np.where(EAR, np.clip((np.abs(v0_[:, 0]) - 0.72) / 0.05, 0, 1) * np.clip((_r - 0.45) / 0.4, 0, 1), 0)


def pick(rep):
    ch = np.arange(N)
    order = np.argsort(rep, kind="stable")
    r = rep[order]
    st = np.nonzero(np.r_[True, r[1:] != r[:-1]])[0]
    for a, b in zip(st, np.r_[st[1:], N]):
        g = order[a:b]
        rid = r[a]
        if len(g) == 1:
            ch[rid] = g[0]
            continue
        c = V0[g].mean(0)
        h = g
        if BD[g].any():
            h = g[BD[g]]
        if MID[h].any():
            h = h[MID[h]]
        d = ((V0[h] - c) ** 2).sum(1) - 0.02 * RIM[h] * (1 + _r[h])
        ch[rid] = h[np.argmin(d)]
    # mirror the choice
    for rid in np.unique(rep):
        m = rep[mir[rid]] if True else rid
        if m != rid and v0_[ch[rid], 0] > 0:
            ch[m] = mir[ch[rid]]
    return ch


TRI = np.vstack([D["F"][:, [0, 1, 2]], D["F"][:, [0, 2, 3]]])
BV = BVHTree.FromPolygons(V0.tolist(), TRI.tolist())


def snap(p):
    co, no, i, d = BV.find_nearest(Vector(p))
    return np.array(co), i


def place(rep):
    ch = pick(rep)
    pos = V0[ch].copy()
    cnt = np.bincount(rep, minlength=N)
    for a in range(3):
        s = np.bincount(rep, V0[:, a], N)
        pos[cnt > 1, a] = s[cnt > 1] / cnt[cnt > 1]
    hard = D["earmask"][ch] | BD[ch]
    pos[hard] = V0[ch[hard]]
    for i in np.nonzero((cnt > 1) & ~hard)[0]:
        pos[i] = snap(pos[i])[0]
    return ch, pos


def finish(F, rep):
    ch, pos = place(rep)
    u, i = np.unique(F, return_inverse=True)
    f = i.reshape(F.shape)
    p = pos[u]
    c = ch[u]
    cur = np.full(N, -1)
    cur[u] = np.arange(len(u))
    m = cur[rep[mir[u]]]
    q = Q(f)
    ear = D["earmask"][c]
    bd = np.zeros(len(u), bool)
    for e, fs in q.ef.items():
        if len(fs) == 1:
            bd[list(e)] = True
    # hold the lip line and lids still, let everything else even out
    hold = np.zeros(len(u))
    d = np.min(
        np.linalg.norm(
            D["V"][c][:, None] - D["V"][np.r_[D["eyeL"], D["eyeR"], D["mouth"], D["nosL"], D["nosR"]]][None], axis=2
        ),
        1,
    )
    hold = np.exp(-((d / 0.10) ** 2))
    midv = m == np.arange(len(u))
    nb = [np.array(sorted(q.vn[k])) for k in range(len(u))]
    be = {k: [w for w in q.vn[k] if bd[w] and len(q.ef[(min(k, w), max(k, w))]) == 1] for k in np.nonzero(bd)[0]}
    for it in range(40):
        t = np.array([p[be[k]].mean(0) if bd[k] else p[nb[k]].mean(0) for k in range(len(u))])
        st = np.where(ear, 0.05 * (1 - RIM[c]), 0.5) * (1 - 0.92 * hold)
        np2 = p + (t - p) * st[:, None]
        np2 = np.array([snap(x)[0] if not (ear[k] and it % 8) else x for k, x in enumerate(np2)])
        if True:
            r = np2[m] * [-1, 1, 1]
            np2 = (np2 + r) / 2
            np2[midv, 0] = 0
        p = np2
    p = np.array([snap(x)[0] for x in p])
    ids = np.empty((len(u), 3), int)
    w = np.empty((len(u), 3))
    for k, x in enumerate(p):
        co, ti = snap(x)
        t = TRI[ti]
        A = np.vstack([V0[t].T, np.ones(3)])
        b = np.linalg.lstsq(A, np.r_[co, 1], rcond=None)[0]
        b = np.clip(b, 0, 1)
        ids[k] = t
        w[k] = b / b.sum()
    return dict(F=f, ids=ids, w=w, near=c)


def run(targets):
    F = D["F"].copy()
    rep = np.arange(N)
    ch = np.arange(N)  # original vertex -> current id
    pos = V0.copy()
    out = {}
    ringsz = {k: len(D[k]) for k in ("eyeL", "eyeR", "mouth", "nosL", "nosR", "neck")}
    limits = [dict(eyeL=16, mouth=20, nosL=8, neck=20), dict(eyeL=12, mouth=16, nosL=8, neck=16)]
    imp = np.ones(N)  # how precious detail is, higher = keep
    v0 = D["V"]
    face = np.exp(-(((v0[:, 0]) / 0.75) ** 4 + ((v0[:, 2] - 6.95) / 0.75) ** 4)) * (v0[:, 1] < -0.7)
    imp += 1.2 * face
    for k, c in (("eyeL", 2.4), ("eyeR", 2.4), ("mouth", 1.5)):
        d = np.min(np.linalg.norm(v0[:, None] - v0[D[k]][None], axis=2), 1)
        imp += c * np.exp(-((d / 0.16) ** 2))
    for k in ("nosL", "nosR"):
        d = np.min(np.linalg.norm(v0[:, None] - v0[D[k]][None], axis=2), 1)
        imp += 1.6 * np.exp(-((d / 0.12) ** 2))
    imp[EAR] = 0.7 + 3.2 * RIM[EAR]
    lim = limits[0]
    while True:
        q = Q(F)
        n = len(F)
        for t in list(targets):
            if n <= t:
                out[t] = (F.copy(), rep.copy(), pos.copy())
                targets.remove(t)
                print("LOD", t, n)
        if not targets:
            break
        S = strips(q)
        eid = {}
        for i, s in enumerate(S):
            for e in s:
                eid[e] = i
        bnd = set()
        for e, fs in q.ef.items():
            if len(fs) == 1:
                bnd |= set(e)
        cand = []
        curm = {}
        for o in range(N):
            curm[rep[o]] = rep[mir[o]]
        done = set()
        for i, s in enumerate(S):
            if i in done:
                continue
            e = s[0]
            me = (min(curm[e[0]], curm[e[1]]), max(curm[e[0]], curm[e[1]]))
            j = eid.get(me, None)
            if j is None:
                continue
            done |= {i, j}
            es = list(set(s) | set(S[j]))
            # merge groups with union find
            par = {}

            def fd(x):
                while par.setdefault(x, x) != x:
                    x = par[x]
                return x

            for a, b in es:
                ra, rb = fd(a), fd(b)
                if ra != rb:
                    par[max(ra, rb)] = min(ra, rb)
            grp = {}
            for x in par:
                grp.setdefault(fd(x), []).append(x)
            if max(len(g) for g in grp.values()) > 3:
                continue
            G = np.arange(N)
            for r, g in grp.items():
                G[g] = r
            nf = G[F]
            bad = np.array([len(set(x)) for x in nf])
            keep = bad == 4
            if (bad == 3).any():
                continue
            nf = nf[keep]
            if len(nf) == 0 or len(np.unique(np.sort(nf, 1), axis=0)) < len(nf):
                continue
            ok = True
            for k in ringsz:
                L = lim.get(k, lim.get(k[:-1] + "L"))
                if len(set(G[rep[D[k]]])) < L:
                    ok = False
            if not ok:
                continue
            q2 = Q(nf)
            if any(len(x) > 2 for x in q2.ef.values()):
                continue
            b2 = set()
            for e2, fs in q2.ef.items():
                if len(fs) == 1:
                    b2 |= set(e2)
            val = np.array([len(q2.vn[r]) if r not in b2 else 4 for r in grp if r in q2.vn])
            if val.max() > 5 or val.min() < 3:
                if val.max() > 6 or val.min() < 3:
                    continue
            pen = 1 + 0.5 * (val == 5).sum() / len(val) * 4 + 2 * (val > 5).sum() + 0.25 * (val == 3).sum()
            a = np.array(es)
            ln = np.linalg.norm(pos[a[:, 0]] - pos[a[:, 1]], axis=1)
            w = (imp[a[:, 0]] + imp[a[:, 1]]) / 2
            cand.append((np.sqrt(((ln * w) ** 2).mean()) * pen, es, G, nf, grp))
        if not cand:
            print("stuck at", n)
            if lim is limits[0]:
                lim = limits[1]
                continue
            for t in targets:
                out[t] = (F.copy(), rep.copy(), pos.copy())
            break
        c, es, G, nf, grp = min(cand, key=lambda t: t[0])
        F = nf
        rep = G[rep]
        ch, pos = place(rep)
    return out


if __name__ == "__main__":
    L = []
    for t, (F, rep, pos) in run([2000, 1400, 900]).items():
        L.append(finish(F, rep))
    pickle.dump(L, open("lod.pkl", "wb"))
