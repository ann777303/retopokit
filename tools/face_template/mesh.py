"""讀 MakeHuman 的基本人體，和沿著邊走環線的小工具。座標換成 Z 朝上、臉朝 -Y。"""

import collections
import os
import numpy as np

P = os.path.join(os.environ["MH_DATA"], "")  # MakeHuman 的 makehuman/data 資料夾


def load():
    V = []
    F = []
    g = ""
    for l in open(P + "3dobjs/base.obj"):
        if l[:2] == "v ":
            V.append([float(x) for x in l.split()[1:4]])
        elif l[:2] == "g ":
            g = l.split()[1]
        elif l[:2] == "f " and g == "body":
            F.append([int(t.split("/")[0]) - 1 for t in l.split()[1:]])
    V = np.array(V)
    V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)  # Z up, front -Y
    return V, np.array(F)


class Q:
    def __init__(s, F):
        s.F = np.asarray(F)
        s.ef = collections.defaultdict(list)
        s.vf = collections.defaultdict(list)
        for i, f in enumerate(s.F):
            for a, b in zip(f, np.roll(f, -1)):
                s.ef[(min(a, b), max(a, b))].append(i)
            for v in f:
                s.vf[v].append(i)
        s.vn = collections.defaultdict(set)
        for a, b in s.ef:
            s.vn[a].add(b)
            s.vn[b].add(a)

    def nxt(s, a, b):
        """continue edge loop a->b"""
        if len(s.vn[b]) != 4:
            return None
        near = set()
        for f in s.ef[(min(a, b), max(a, b))]:
            near |= set(s.F[f])
        o = [w for w in s.vn[b] if w not in near]
        return o[0] if len(o) == 1 else None

    def loop(s, a, b):
        L = [a, b]
        while len(L) < 2000:
            n = s.nxt(L[-2], L[-1])
            if n is None:
                return L, False
            if n == a:
                return L, True
            L.append(n)
        return L, False
