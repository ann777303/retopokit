# -*- coding: utf-8 -*-
"""比對 Rust 版和 Python 版的結果。不需要 Maya：

    cd native && cargo build --release && cd ..
    python tests/test_native.py

預設測 native/target/release 剛編好的元件，也可以用環境變數 RETOPOKIT_CORE 指定檔案。
"""
from __future__ import print_function

import json
import math
import os
import random
import re
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import retopokit as rk  # noqa: E402

BUILT = {"win32": "retopokit_core.dll", "darwin": "libretopokit_core.dylib"}.get(
    sys.platform, "libretopokit_core.so")
CORE_PATH = os.environ.get("RETOPOKIT_CORE") or os.path.join(ROOT, "native", "target", "release", BUILT)
CORE = rk.NativeCore(os.path.abspath(CORE_PATH))


def grid(n, seed=1, jitter=0.3):
    """n x n 四邊面，內部的點隨機推歪。"""
    rnd = random.Random(seed)
    pos, faces = {}, []
    for j in range(n + 1):
        for i in range(n + 1):
            e = 0 if i in (0, n) or j in (0, n) else jitter
            pos[j * (n + 1) + i] = (i + rnd.uniform(-e, e), j + rnd.uniform(-e, e))
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces.append([a, a + 1, a + n + 2, a + n + 1])
    return pos, faces


def bumpy_sphere(u, v, seed=3):
    """上下開口、表面凹凸的球。"""
    rnd = random.Random(seed)
    pts, tris = [], []
    for j in range(v + 1):
        t = math.pi * (j + 1) / (v + 2)
        for i in range(u):
            p = 2 * math.pi * i / u
            r = 1.0 + rnd.uniform(-0.03, 0.03)
            pts.append((r * math.sin(t) * math.cos(p), r * math.cos(t), r * math.sin(t) * math.sin(p)))
    for j in range(v):
        for i in range(u):
            a, b = j * u + i, j * u + (i + 1) % u
            tris += [a, b, b + u, a, b + u, a + u]
    return pts, tris


def closest_brute_force(pts, tris, p):
    """另一種算法的對照組：投影到平面，落在三角形外就比三條邊。"""
    best, best_d = None, None
    for k in range(0, len(tris), 3):
        a, b, c = (pts[i] for i in tris[k:k + 3])
        n = rk.v_cross(rk.v_sub(b, a), rk.v_sub(c, a))
        nn = rk.v_dot(n, n)
        cand = []
        if nn > 0:
            q = rk.v_sub(p, rk.v_scale(n, rk.v_dot(rk.v_sub(p, a), n) / nn))
            if all(rk.v_dot(rk.v_cross(rk.v_sub(e, s), rk.v_sub(q, s)), n) >= 0
                   for s, e in ((a, b), (b, c), (c, a))):
                cand.append(q)
        for s, e in ((a, b), (b, c), (c, a)):
            d = rk.v_sub(e, s)
            l2 = rk.v_dot(d, d)
            t = min(max(rk.v_dot(rk.v_sub(p, s), d) / l2, 0.0), 1.0) if l2 else 0.0
            cand.append(rk.v_lerp(s, e, t))
        for q in cand:
            dq = rk.v_dist(p, q)
            if best_d is None or dq < best_d:
                best, best_d = q, dq
    return best


class FakeSurface(object):
    """代替 Surface：snap 有 Rust 版（native）和 Python 版。"""

    def __init__(self, pts, tris):
        self.pts, self.tris = pts, tris
        self.native = rk.NativeSurface(CORE, pts, tris)
        self.calls = 0

    def snap(self, p):
        self.calls += 1
        return closest_brute_force(self.pts, self.tris, p)


def tube(fn, nu, nv, closed=True):
    """fn(a, b) 掃出來的四邊面；closed 表示 a 繞一圈接回來。"""
    w = nu if closed else nu + 1
    pts = [fn(i / float(nu), j / float(nv)) for j in range(nv + 1) for i in range(w)]
    faces = [[j * w + i, j * w + (i + 1) % w, (j + 1) * w + (i + 1) % w, (j + 1) * w + i]
             for j in range(nv) for i in range(nu)]
    return pts, faces


def egg(nu=24, nv=18):
    """下面開口的蛋形（像頭），正面朝 +Z，左右對稱。"""
    def fn(a, b):
        t = math.pi * (0.85 - 0.84 * b)
        r = math.sin(t)
        return 0.8 * r * math.cos(2 * math.pi * a), math.cos(t), -r * math.sin(2 * math.pi * a)
    pts, faces = tube(fn, nu, nv)
    faces.append([nv * nu + i for i in range(nu)])
    return pts, faces


def beveled_box(w=0.06):
    """每條邊都有一道倒角的箱子。前六個面是大面。"""
    pts, at = [], {}

    def v(axis, x, y, z):  # 角落 (x, y, z) 在垂直 axis 的那一面上的點
        c = [x, y, z]
        q = tuple(c[k] * (1.0 if k == axis else 1.0 - w) for k in range(3))
        if q not in at:
            at[q] = len(pts)
            pts.append(q)
        return at[q]
    faces = []
    for a in range(3):
        for s in (-1, 1):
            b, c = (a + 1) % 3, (a + 2) % 3
            ring = []
            for t, u in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0, 0, 0]
                p[a], p[b], p[c] = s, t, u
                ring.append(v(a, *p))
            faces.append(ring if s > 0 else ring[::-1])
    for a in range(3):  # 沿 a 方向的四條倒角
        b, c = (a + 1) % 3, (a + 2) % 3
        for t in (-1, 1):
            for u in (-1, 1):
                p, q = [0, 0, 0], [0, 0, 0]
                p[a], q[a] = -1, 1
                p[b] = q[b] = t
                p[c] = q[c] = u
                ring = [v(b, *p), v(b, *q), v(c, *q), v(c, *p)]
                faces.append(ring if t * u < 0 else ring[::-1])
    for x in (-1, 1):
        for y in (-1, 1):
            for z in (-1, 1):
                ring = [v(0, x, y, z), v(1, x, y, z), v(2, x, y, z)]
                faces.append(ring if x * y * z > 0 else ring[::-1])
    return pts, faces


def turned(profile, n):
    """把 (半徑, 高度) 這條線繞 Y 軸轉一圈。"""
    pts, rows = [], []
    for r, y in profile:
        if r == 0:
            pts.append((0.0, y, 0.0))
            rows.append([len(pts) - 1] * n)
        else:
            rows.append(list(range(len(pts), len(pts) + n)))
            pts += [(r * math.cos(2 * math.pi * k / n), y, r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    faces = []
    for lo, hi in zip(rows, rows[1:]):
        for k in range(n):
            f = [lo[k], hi[k], hi[(k + 1) % n], lo[(k + 1) % n]]
            faces.append([i for j, i in enumerate(f) if i != f[j - 1]])
    return pts, faces


def critter(res=30):
    """四條腿、一顆頭、一條尾巴的動物：一團一團的球融在一起，再取表面（四邊面）。
    回傳 (點, 面, 名字→那個部位最遠端的位置)。"""
    ends = {"head": (0.0, 0.62, 0.95), "tail": (0.0, 0.45, -1.15)}
    bones = [((0, 0, -.45), (0, 0, .45), .30), ((0, .1, .5), (0, .5, .8), .15), ((0, .55, .85), (0, .6, .9), .26),
             ((0, .15, -.6), (0, .45, -1.1), .08)]
    for x in (-1, 1):
        for z in (-1, 1):
            foot = (x * .34, -.95, z * .42)
            ends["leg%+d%+d" % (x, z)] = foot
            bones.append(((x * .24, -.15, z * .42), foot, .12))

    def inside(p):
        best = 9.0
        for a, b, r in bones:
            ab = rk.v_sub(b, a)
            t = min(max(rk.v_dot(rk.v_sub(p, a), ab) / rk.v_dot(ab, ab), 0.0), 1.0)
            best = min(best, v_gap(p, rk.v_lerp(a, b, t)) - r)
        return best

    def v_gap(p, q):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(p, q)))
    step = 2.8 / res
    val = {}

    def at(c):
        if c not in val:
            val[c] = inside(tuple((k + 0.5) * step - 1.4 for k in c))
        return val[c]
    ids, pts, faces = {}, [], []

    def corner(c):
        """格子裡表面經過的平均位置（Surface Nets）。"""
        if c not in ids:
            hit = []
            cs = [(c[0] + i, c[1] + j, c[2] + k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
            for m, a in enumerate(cs):
                for b in cs[m + 1:]:
                    if sum(abs(x - y) for x, y in zip(a, b)) == 1 and (at(a) < 0) != (at(b) < 0):
                        t = at(a) / (at(a) - at(b))
                        hit.append(tuple((x + (y - x) * t + 0.5) * step - 1.4 for x, y in zip(a, b)))
            ids[c] = len(pts)
            pts.append(rk.v_mean(hit))
        return ids[c]
    for i in range(1, res - 1):
        for j in range(1, res - 1):
            for k in range(1, res - 1):
                c = (i, j, k)
                for ax in range(3):
                    d = tuple(x + (n == ax) for n, x in enumerate(c))
                    if (at(c) < 0) == (at(d) < 0):
                        continue
                    u, v = (ax + 1) % 3, (ax + 2) % 3
                    ring = []
                    for a, b in ((1, 1), (0, 1), (0, 0), (1, 0)):
                        q = list(c)
                        q[u] -= a
                        q[v] -= b
                        ring.append(corner(tuple(q)))
                    faces.append(ring if at(c) < 0 else ring[::-1])
    return pts, faces, ends


def overlapping_pairs(tris):
    """面積有重疊的三角形有幾對（分離軸判斷）。"""
    def apart(p, q):
        for t in (p, q):
            for i in range(3):
                (ax, ay), (bx, by), (cx, cy) = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                nx, ny = ay - by, bx - ax
                side = nx * (cx - ax) + ny * (cy - ay)
                if side < 0:
                    nx, ny = -nx, -ny
                l = math.hypot(nx, ny) or 1.0
                other = q if t is p else p
                if max(nx * (x - ax) + ny * (y - ay) for x, y in other) / l < 1e-9:
                    return True
        return False
    return sum(not apart(p, q) for i, p in enumerate(tris) for q in tris[i + 1:])


def corner_tris(faces, uv):
    out, k = [], 0
    for f in faces:
        out += [(uv[k], uv[k + i], uv[k + i + 1]) for i in range(1, len(f) - 1)]
        k += len(f)
    return out


class NativeTest(unittest.TestCase):
    def setUp(self):
        rk._NATIVE.update(core=CORE, error=u"", enabled=True)

    def tearDown(self):
        self.assertEqual(rk._NATIVE["error"], u"")  # 沒有偷偷退回 Python

    def python(self, fn, *args, **kw):
        rk._NATIVE["enabled"] = False
        try:
            return fn(*args, **kw)
        finally:
            rk._NATIVE["enabled"] = True

    def assertClose(self, a, b, tol):
        self.assertEqual(list(a), list(b))  # 索引和順序都要一樣
        worst = max(abs(x - y) for k in a for x, y in zip(a[k], b[k]))
        self.assertLessEqual(worst, tol)

    def unwrap(self, pts, faces, split=0.5):
        uv, chart, n, mean, _ = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f],
                                         rk.split_to_stretch(split))
        self.assertEqual(sorted(set(chart)), list(range(n)))
        self.assertTrue(all(-1e-9 <= c <= 1 + 1e-9 for p in uv for c in p))
        return uv, chart, n, mean

    def assertClean(self, faces, uv):
        """沒有翻面，也沒有任何地方重疊。"""
        tris = corner_tris(faces, uv)
        area = [(b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) for a, b, c in tris]
        self.assertGreater(min(area), 0)
        self.assertEqual(overlapping_pairs(tris), 0)

    def test_unwrap_head_keeps_the_face_whole(self):
        pts, faces = egg()
        uv, chart, n, mean = self.unwrap(pts, faces)
        self.assertClean(faces, uv)
        self.assertLessEqual(n, 3)
        self.assertLess(mean, 1.25)
        front = set(c for f, c in zip(faces, chart) if min(pts[i][2] for i in f) > 0.35)
        self.assertEqual(len(front), 1)  # 正面沒有被切開

    def test_unwrap_hard_edges_stay_flat(self):
        pts, faces = tube(lambda a, b: (math.cos(2 * math.pi * a), 3 * b, -math.sin(2 * math.pi * a)), 16, 6)
        faces += [list(range(16))[::-1], [6 * 16 + i for i in range(16)]]
        uv, chart, n, mean = self.unwrap(pts, faces)
        self.assertClean(faces, uv)
        self.assertEqual(n, 3)  # 管身和上下兩個蓋子
        self.assertLess(mean, 1.02)

    def test_unwrap_animals_by_part(self):
        pts, faces, ends = critter()
        args = pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12
        uv, chart, n, mean, part = CORE.unwrap(*args)
        self.assertClean(faces, uv)
        center = [rk.v_mean([pts[i] for i in f]) for f in faces]
        near = lambda p: min(range(len(faces)), key=lambda k: rk.v_dist(center[k], p))
        label = dict((k, part[near(p)]) for k, p in ends.items())
        label["body"] = part[near((0.0, -0.3, 0.0))]
        self.assertEqual(len(set(label.values())), 7, label)  # 頭、尾巴、四條腿、身體都分開
        owner = {}
        for c, p in zip(chart, part):
            self.assertEqual(owner.setdefault(c, p), p)  # 沒有一片跨兩個部位
        self.assertLess(mean, 1.2)
        # 關掉就不分；單片頭髮、一顆頭本來就不分
        self.assertEqual(len(set(CORE.unwrap(*args, kind=0)[4])), 1)
        lock = tube(lambda a, b: ((0.5 - 0.48 * b) * math.cos(2 * math.pi * a) + b * b, 3 * b,
                                  (0.25 - 0.24 * b) * math.sin(2 * math.pi * a)), 8, 12)
        for p, f in (lock, egg()):
            self.assertEqual(len(set(CORE.unwrap(p, [len(x) for x in f], [i for x in f for i in x], 1.12)[4])), 1)

    def test_unwrap_legs_like_leggings(self):
        """只有下半身、赤腳的人：左右腿各一片，腳背和腳底各一片，膝蓋不切。"""
        with open(os.path.join(ROOT, "tests", "legs.json")) as f:
            data = json.load(f)
        pts, faces = [tuple(p) for p in data["points"]], data["faces"]
        for split in (0.0, 0.5, 0.75):  # 滑桿拉到最「多切」時，腿可以再多切一刀
            uv, chart, n, mean = self.unwrap(pts, faces, split)
            self.assertClean(faces, uv)
            self.assertEqual(n, 6)
            self.assertLess(mean, 1.12)
            low, high = min(p[1] for p in pts), max(p[1] for p in pts)
            level = [(sum(pts[i][1] for i in f) / len(f) - low) / (high - low) for f in faces]
            self.assertEqual(len(set(c for c, y in zip(chart, level) if y > 0.3)), 2)  # 腳踝以上只有左右兩片
            down = [rk.v_cross(rk.v_sub(pts[b], pts[a]), rk.v_sub(pts[c], pts[a]))[1] for a, b, c in faces]
            sole = set(c for c, y, d in zip(chart, level, down) if y < 0.01 and d < 0)
            self.assertEqual(len(sole), 2)  # 腳底一腳一片

    def test_unwrap_eyebrow_in_one_piece(self):
        """眉毛：有稜角、彎彎的、一頭鈍一頭尖。整條一片，正面沒有接縫。"""
        def brow(k, blunt, n=8, flat=0.45, bend=1.2, turn=0.0):
            pts, faces = [], []
            for i in range(n):
                t = i / float(n)
                w = 0.55 * (blunt + (1 - blunt) * math.sin(min(t / 0.45, 1) * math.pi / 2) if t < 0.45 else 1 - ((t - 0.45) / 0.55) ** 1.6)
                for j in range(k):
                    a = 2 * math.pi * (j + 0.5) / k
                    pts.append((7 * (t - 0.5), bend * (1 - (2 * t - 1) ** 2) + w * math.cos(a), flat * w * math.sin(a) - 1.1 * t * t))
            pts.append((3.6, -0.1, -1.15))
            for i in range(n - 1):
                for j in range(k):
                    faces.append([i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j])
            faces += [[(n - 1) * k + j, (n - 1) * k + (j + 1) % k, len(pts) - 1] for j in range(k)] + [list(range(k))[::-1]]
            c, d = math.cos(turn), math.sin(turn)
            return [(c * x - d * y, d * x + c * y, z) for x, y, z in pts], faces

        def wedge(pts, faces, k):
            """眉頭前後兩面夾成一條邊：第一圈捏成上、中、下三個點。"""
            top, low = max(range(k), key=lambda i: pts[i][1]), min(range(k), key=lambda i: pts[i][1])
            mid = rk.v_mean(pts[:k])
            new = [pts[top], pts[low], (mid[0] - 0.2, mid[1], mid[2])] + pts[k:]
            out = []
            for f in faces:
                g = []
                for i in f:
                    j = i - k + 3 if i >= k else 0 if i == top else 1 if i == low else 2
                    if j not in g:
                        g.append(j)
                if len(g) > 2 and any(j > 2 for j in g):
                    out.append(g)
            return new, out

        # 後三個是 v0.10.2 會把眉頭正面多切一刀的形狀
        for pinch, k, shape in ((0, 4, (0.45,)), (0, 6, (0.45,)), (0, 6, (0.65,)), (1, 4, (0.6,)), (1, 6, (0.6,)),
                                (1, 6, (0.41, 8, 0.31, 0.9, -0.4)), (1, 7, (0.41, 8, 0.65, 0.8, -0.3)),
                                (1, 8, (0.61, 8, 0.6, 0.8, -0.2))):
            pts, faces = brow(k, *shape)
            if pinch:
                pts, faces = wedge(pts, faces, k)
            uv, chart, n, mean = self.unwrap(pts, faces)
            self.assertEqual(n, 1)
            self.assertLess(mean, 1.18)
            edges, corner = {}, 0
            for f in faces:
                normal = rk.v_cross(rk.v_sub(pts[f[1]], pts[f[0]]), rk.v_sub(pts[f[2]], pts[f[0]]))
                front = normal[2] / math.sqrt(sum(x * x for x in normal))
                for i in range(len(f)):
                    a, b = (f[i], uv[corner + i]), (f[(i + 1) % len(f)], uv[corner + (i + 1) % len(f)])
                    edges.setdefault(tuple(sorted((a[0], b[0]))), []).append((abs(front), front, sorted((a, b))))
                corner += len(f)
            sign = 1 if sum(rk.v_dot(pts[f[0]], rk.v_cross(pts[f[1]], pts[f[2]])) for f in faces) > 0 else -1
            for two in edges.values():
                if len(two) == 2 and two[0][2] != two[1][2]:  # 接縫不能兩側都是正面
                    self.assertFalse(all(sign * s[1] > 0.4 for s in two))

    def test_unwrap_props_by_panel(self):
        def groups(pts, faces, **k):
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12, **k)
            self.assertClean(faces, uv)
            self.assertLess(mean, 1.2)
            return n, part

        # 有倒角的箱子：六個面，倒角跟著旁邊的面，不會自己一條
        pts, faces = beveled_box()
        n, part = groups(pts, faces)
        self.assertEqual((n, len(set(part))), (6, 6))
        self.assertEqual(len(set(part[:6])), 6)
        # 倒角粗細、箱子長寬不同，最多六片：四面連成一圈加兩個蓋子也可以，倒角不能自己一條
        for w in (0.01, 0.03, 0.1, 0.15):
            for sx, sy, sz in ((1, 1, 1), (3, 1, 0.4), (1, 4, 1)):
                p, f = beveled_box(w)
                self.assertLessEqual(groups([(x * sx, y * sy, z * sz) for x, y, z in p], f)[0], 6, (w, sx, sy, sz))
        # 杯子：外壁、內壁、底，外壁是一整條
        lathe = [(0.0, 0.0), (0.4, 0.0), (0.8, 0.0), (0.9, 0.5), (1.0, 1.0), (1.05, 1.6), (0.95, 1.6), (0.9, 1.0),
                 (0.8, 0.5), (0.7, 0.12), (0.35, 0.12), (0.0, 0.12)]
        pts, faces = turned(lathe, 24)
        n, part = groups(pts, faces)
        self.assertLessEqual(n, 6)
        side = [k for k, f in enumerate(faces) if all(rk.v_len((pts[i][0], 0, pts[i][2])) > 0.79 for i in f)
                and k < 24 * 5]
        self.assertEqual(len(set(part[k] for k in side)), 1)
        # 指定成道具、不分組都可以
        pts, faces = beveled_box()
        self.assertEqual(groups(pts, faces, kind=3)[0], 6)
        self.assertEqual(len(set(groups(pts, faces, kind=0)[1])), 1)
        with self.assertRaises(rk.NativeError):
            groups(pts, faces, kind=9)

    def test_unwrap_keeps_large_pieces_whole(self):
        def run(pts, faces, **k):
            t = time.time()
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12, **k)
            self.assertClean(faces, uv)
            return n, mean, time.time() - t

        # 螺絲：螺紋不能一圈一圈切開
        def screw(a, b):
            r = 1.0 + 0.16 * abs(2.0 * ((10.0 * b - a) % 1.0) - 1.0)
            return r * math.cos(2 * math.pi * a), 4.0 * b, -r * math.sin(2 * math.pi * a)
        pts, faces = tube(screw, 48, 80)
        n, mean, _ = run(pts, faces)
        self.assertLessEqual(n, 4)
        self.assertLess(mean, 1.2)
        # 甜甜圈：有把手的形狀也攤得開
        def ring(a, b):
            r = 1.0 + 0.3 * math.cos(2 * math.pi * b)
            return r * math.cos(2 * math.pi * a), 0.3 * math.sin(2 * math.pi * b), -r * math.sin(2 * math.pi * a)
        nu, nv = 48, 20
        pts = [ring(i / float(nu), j / float(nv)) for j in range(nv) for i in range(nu)]
        faces = [[j * nu + i, j * nu + (i + 1) % nu, (j + 1) % nv * nu + (i + 1) % nu, (j + 1) % nv * nu + i]
                 for j in range(nv) for i in range(nu)]
        self.assertLessEqual(run(pts, faces)[0], 4)
        # 鐵網：正面一片、背面一片，洞的側面跟著走
        cells, index, pts, faces = 17, {}, [], []

        def at(i, j, k):
            if (i, j, k) not in index:
                index[i, j, k] = len(pts)
                pts.append((i, j, 0.4 * k))
            return index[i, j, k]
        solid = lambda i, j: 0 <= i < cells and 0 <= j < cells and not (i % 2 and j % 2)
        for i in range(cells):
            for j in range(cells):
                if not solid(i, j):
                    continue
                faces.append([at(i, j, 1), at(i + 1, j, 1), at(i + 1, j + 1, 1), at(i, j + 1, 1)])
                faces.append([at(i, j, 0), at(i, j + 1, 0), at(i + 1, j + 1, 0), at(i + 1, j, 0)])
                for di, dj, (a, b) in ((1, 0, ((1, 0), (1, 1))), (0, 1, ((1, 1), (0, 1))), (-1, 0, ((0, 1), (0, 0))), (0, -1, ((0, 0), (1, 0)))):
                    if not solid(i + di, j + dj):
                        p, q = (i + a[0], j + a[1]), (i + b[0], j + b[1])
                        faces.append([at(p[0], p[1], 0), at(q[0], q[1], 0), at(q[0], q[1], 1), at(p[0], p[1], 1)])
        self.assertLessEqual(run(pts, faces, kind=0)[0], 4)

    def stretches(self, pts, faces, uv):
        """每個三角形最多被拉幾倍（整體縮放歸一）和它的面積。"""
        out, k = [], 0
        for f in faces:
            for i in range(1, len(f) - 1):
                a, b = rk.v_sub(pts[f[i]], pts[f[0]]), rk.v_sub(pts[f[i + 1]], pts[f[0]])
                l = rk.v_len(a)
                x, y = rk.v_dot(a, b) / l, rk.v_len(rk.v_cross(a, b)) / l
                p, q = [uv[k + i][j] - uv[k][j] for j in (0, 1)], [uv[k + i + 1][j] - uv[k][j] for j in (0, 1)]
                m = [[p[j] / l, (q[j] - p[j] * x / l) / y] for j in (0, 1)]
                e, d = sum(v * v for r in m for v in r), abs(m[0][0] * m[1][1] - m[0][1] * m[1][0])
                r = math.sqrt(max(0.0, e * e - 4 * d * d))
                out.append((math.sqrt((e + r) / 2), math.sqrt(max(1e-30, (e - r) / 2)), 0.5 * l * y))
            k += len(f)
        size = math.sqrt(sum(s * t * a for s, t, a in out) / sum(a for _, _, a in out))
        return [(max(s / size, size / t), a) for s, t, a in out]

    def test_unwrap_has_no_local_stretch(self):
        """不只平均，最糟的那一小塊也不能拉太多。"""
        # 很長、倒角很細的棒子：以前細面會被放大好幾倍
        ring = []
        for cx, cy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            for k in range(5):
                a = math.atan2(cy, cx) - math.pi / 4 + k * math.pi / 8
                ring.append((0.5 * cx + 0.01 * math.cos(a), 0.5 * cy + 0.01 * math.sin(a)))
        n = len(ring)
        pts = [(x, y, z) for z in (0.0, 60.0) for x, y in ring]
        faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)] + [list(range(n))[::-1], list(range(n, 2 * n))]
        uv = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)[0]
        self.assertClean(faces, uv)
        self.assertLess(max(s for s, _ in self.stretches(pts, faces, uv)), 1.05)
        # 長了一根角的平面：變形集中在角的根部，要多切一刀而不是硬拉
        m = 24
        pts = [(i / 4.0, 6.0 * math.exp(-((i - 12) ** 2 + (j - 12) ** 2) / 6.0), j / 4.0) for j in range(m + 1) for i in range(m + 1)]
        faces = [[j * (m + 1) + i, (j + 1) * (m + 1) + i, (j + 1) * (m + 1) + i + 1, j * (m + 1) + i + 1] for j in range(m) for i in range(m)]
        uv = CORE.unwrap(pts, [4] * len(faces), [i for f in faces for i in f], 1.12)[0]
        self.assertClean(faces, uv)
        worst, left, top = sorted(self.stretches(pts, faces, uv), reverse=True), 0.0, 0.0
        whole = 0.05 * sum(a for _, a in worst)
        for s, a in worst:
            k = min(a, whole - left)
            left, top = left + k, top + s * k
        self.assertLess(top / whole, 1.45)

    def test_unwrap_straightens_bands(self):
        """上下差不多寬的一圈攤成長方形；太斜的保持扇形，不硬拉。"""
        for top, box in ((1.0, True), (0.88, True), (0.6, False)):
            pts, faces = tube(lambda a, b: ((1 + (top - 1) * b) * math.cos(2 * math.pi * a), 1.5 * b,
                                            -(1 + (top - 1) * b) * math.sin(2 * math.pi * a)), 32, 6)
            pts, faces = pts, [f for f in faces if len(f) == 4]  # 不要蓋子
            uv, chart, n, mean, part = CORE.unwrap(pts, [4] * len(faces), [i for f in faces for i in f], 1.12)
            self.assertClean(faces, uv)
            self.assertLess(mean, 1.06)
            for c in range(n):
                q = [uv[4 * k + i] for k in range(len(faces)) if chart[k] == c for i in range(4)]
                area = 0.5 * abs(sum((q[k][0] * q[k + 1][1] - q[k + 1][0] * q[k][1]) if k % 4 < 3 else
                                     (q[k][0] * q[k - 3][1] - q[k - 3][0] * q[k][1]) for k in range(len(q))))
                w, h = [max(p[j] for p in q) - min(p[j] for p in q) for j in (0, 1)]
                (self.assertGreater if box else self.assertLess)(area / (w * h), 0.995 if box else 0.95)

    def test_layout_is_easy_to_paint(self):
        """排版：朝上、相連的在旁邊、不重疊、大小統一。"""
        pts, faces = beveled_box()
        pts = [(x, 2 * y, z) for x, y, z in pts]
        counts, ids = [len(f) for f in faces], [i for f in faces for i in f]
        uv, chart, n, mean, part = CORE.unwrap(pts, counts, ids, 1.12)
        # 兩個一樣的物件一起排，先把每一片亂轉、亂放大
        both, turned, owner = pts + [(x + 5, y, z) for x, y, z in pts], [], []
        for k in range(2):
            i = 0
            for f, c in zip(faces, chart):
                a, s = 1.0 + c + 3 * k, 1.0 + 0.5 * c
                for _ in f:
                    u, v = uv[i]
                    turned.append((s * (math.cos(a) * u - math.sin(a) * v) + 50 * (c + n * k), s * (math.sin(a) * u + math.cos(a) * v)))
                    i += 1
                owner.append(k)
        new, m = CORE.layout(both, counts * 2, ids + [i + len(pts) for i in ids], turned, owner, gap=0.004)
        self.assertEqual(m, 2 * n)
        self.assertGreaterEqual(min(min(p) for p in new), 0.0)
        self.assertLessEqual(max(max(p) for p in new), 1.0)
        both_faces = faces + [[i + len(pts) for i in f] for f in faces]
        self.assertClean(both_faces, new)
        self.assertLess(rk.uv_shared([[[new[j] for j in r] for r in rows] for rows in self.per_chart(both_faces, chart + [c + n for c in chart])], 512), 0.001)
        self.assertLess(max(s for s, _ in self.stretches(both, both_faces, new)), 1.2)  # 每一片大小一致
        k = 0
        for f in both_faces:
            for i in range(len(f)):
                j = (i + 1) % len(f)
                d = rk.v_sub(both[f[j]], both[f[i]])
                if abs(d[1]) > 1.5:  # 直的長邊：UV 也要是直的，而且上下沒有顛倒
                    a, b = new[k + i], new[k + j]
                    self.assertLess(abs(b[0] - a[0]), 0.02 * abs(b[1] - a[1]))
                    self.assertGreater((b[1] - a[1]) * d[1], 0)
            k += len(f)

    @staticmethod
    def per_chart(faces, chart):
        out, k = {}, 0
        for f, c in zip(faces, chart):
            out.setdefault(c, []).append(range(k, k + len(f)))
            k += len(f)
        return list(out.values())

    def test_layout_through_plugin(self):
        """外掛那一段：從網格讀 UV、排好、照 UV 編號寫回去（用假的 Maya 網格）。"""
        pts, faces = beveled_box()

        class Point(object):
            def __init__(self, p):
                self.x, self.y, self.z = p

        class Mesh(object):
            def __init__(self, shift):
                self.pts = [(x + shift, y, z) for x, y, z in pts]
                uv, chart, _, _, _ = CORE.unwrap(self.pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
                names, self.uvs, self.ids, k = {}, [], [], 0
                for f, c in zip(faces, chart):
                    for i in f:
                        if (i, c) not in names:
                            names[i, c] = len(self.uvs)
                            self.uvs.append(uv[k])
                        self.ids.append(names[i, c])
                        k += 1

            def getPoints(self, _):
                return [Point(p) for p in self.pts]

            def getUVs(self):
                return [u for u, _ in self.uvs], [v for _, v in self.uvs]

            def getAssignedUVs(self):
                return [len(f) for f in faces], self.ids

            def getPolygonVertices(self, f):
                return faces[f]
        meshes = {"a": Mesh(0.0), "b": Mesh(4.0)}
        wrote = {}
        keep = dict((k, getattr(rk, k)) for k in ("om", "_dag", "_mesh_shape", "_has_history", "_has_uvs", "_set_uvs", "native_core"))

        class Om(object):
            MFnMesh = staticmethod(lambda o: meshes[o])

            class MSpace(object):
                kWorld = 0
        try:
            rk.om, rk._dag, rk._mesh_shape = Om, lambda x: x, lambda x: x
            rk._has_history, rk._has_uvs, rk.native_core = lambda o: False, lambda o: True, lambda: CORE
            rk._set_uvs = lambda o, new: wrote.__setitem__(o, new)
            self.assertTrue(rk._layout_paint(["a", "b"]))
            rk._has_history = lambda o: True
            self.assertFalse(rk._layout_paint(["a"]))  # 有歷史的交給 Maya
        finally:
            for k, v in keep.items():
                setattr(rk, k, v)
        polys = []
        for o in ("a", "b"):
            self.assertEqual(sorted(wrote[o]), list(range(len(meshes[o].uvs))))
            it, rows = iter(meshes[o].ids), []
            for f in faces:
                rows.append([wrote[o][next(it)] for _ in f])
            polys.append(rows)
        self.assertTrue(all(0 <= x <= 1 for rows in polys for r in rows for p in r for x in p))
        self.assertLess(rk.uv_shared(polys, 512), 0.001)

    def test_unwrap_joins_small_strips(self):
        """滾花的一條條小面、整個物件裡的小柱子：接成一片，不要每一面都切開。"""
        def cut(pts, faces, **k):
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12, **k)
            self.assertClean(faces, uv)
            self.assertLess(max(s for s, _ in self.stretches(pts, faces, uv)), 1.05)
            return n, chart
        # 齒輪：40 齒、160 個側面
        teeth, pts, faces = 40, [], []
        for z in (0.0, 0.5):
            for i in range(teeth):
                for a, r in ((0.0, 0.9), (0.12, 1.0), (0.5, 1.0), (0.62, 0.9)):
                    t = 2 * math.pi * (i + a) / teeth
                    pts.append((r * math.cos(t), z, -r * math.sin(t)))
        n = 4 * teeth
        faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        pts += [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0)]
        faces += [[2 * n, (i + 1) % n, i] for i in range(n)] + [[2 * n + 1, n + i, n + (i + 1) % n] for i in range(n)]
        k, chart = cut(pts, faces)
        self.assertLess(k, 30)
        # 桌子：大桌面加四支方腳，每支腳的四個側面包成一片
        def box(c, h, at):
            v = [(c[0] + h[0] * x, c[1] + h[1] * y, c[2] + h[2] * z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            return v, [[at + i for i in f] for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        pts, faces = box((0, 1.05, 0), (1.5, 0.05, 1.0), 0)
        for x in (-1.4, 1.4):
            for z in (-0.9, 0.9):
                v, f = box((x, 0.5, z), (0.04, 0.5, 0.04), len(pts))
                pts, faces = pts + v, faces + f
        k, chart = cut(pts, faces)
        for leg in range(4):
            f = 6 + 6 * leg
            self.assertEqual(len(set(chart[f + i] for i in (0, 1, 4, 5))), 1)
        self.assertGreaterEqual(len(set(chart[:6])), 2)  # 桌面的上面、下面是分開的，薄薄的四個邊貼在旁邊
        self.assertLessEqual(k, 2 + 4)

    def test_unwrap_balls_in_two_halves(self):
        """球切成前後兩半，不要從極點切成一瓣一瓣；眼球的正面整個圓在一起，沒有從旁邊切進去。"""
        def ball(n, m, forward=False, at=0.0):
            lathe = [(math.sin(math.pi * j / m), -math.cos(math.pi * j / m)) for j in range(1, m)]
            pts, faces = turned([(0.0, -1.0)] + lathe + [(0.0, 1.0)], n)
            return [((x, -z, y) if forward else (x, y, z)) for x, y, z in pts] if not at else [(x + at, y, z) for x, y, z in pts], faces
        for n, m in ((16, 12), (20, 20), (24, 16), (32, 24)):
            pts, faces = ball(n, m)
            uv, chart, k, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
            self.assertClean(faces, uv)
            self.assertEqual(k, 2, (n, m))
            self.assertLess(mean, 1.14)
        pts, faces = ball(20, 20, True)
        uv, chart, k, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertEqual(k, 2)
        front = [f for f in range(len(faces)) if min(pts[i][2] for i in faces[f]) > -1e-6]
        self.assertEqual(len(set(chart[f] for f in front)), 1)
        # 正面同一個頂點只有一個 UV，就是中間沒有切口
        seen, i = {}, 0
        for f, l in enumerate(faces):
            for v in l:
                if f in front:
                    u = seen.setdefault(v, uv[i])
                    self.assertLess(abs(u[0] - uv[i][0]) + abs(u[1] - uv[i][1]), 1e-6)
                i += 1

    def test_unwrap_everyday_shapes(self):
        """常見的形狀：管壁一片、膠囊分成兩個圓頭加一圈。"""
        def cut(pts, faces):
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
            self.assertClean(faces, uv)
            return n, mean, chart
        # 有厚度的水管：外壁、內壁、上下兩圈
        ring = [(1.0, -1.0), (1.0, 1.0), (0.8, 1.0), (0.8, -1.0), (1.0, -1.0)]
        pts, faces = turned(ring[:-1], 20)
        faces += [[60 + k, k, (k + 1) % 20, 60 + (k + 1) % 20] for k in range(20)]
        n, mean, chart = cut(pts, faces)
        self.assertEqual(n, 4)
        # 膠囊，直的和橫的
        cap = [(math.sin(math.pi / 2 * i / 6), 1 + math.cos(math.pi / 2 * i / 6)) for i in range(1, 7)]
        lathe = [(0.0, -2.0)] + [(r, -y) for r, y in cap] + [(r, y) for r, y in cap[::-1]] + [(0.0, 2.0)]
        pts, faces = turned(lathe, 20)
        for turn in (lambda p: p, lambda p: (p[1], -p[0], p[2])):
            n, mean, chart = cut([turn(p) for p in pts], faces)
            self.assertEqual(n, 3)
            self.assertLess(mean, 1.08)

    def test_unwrap_round_shapes_in_halves(self):
        """橢圓球、花瓶、燈泡：前後各一片，左右對稱，中間沒有剪進去的口子。"""
        ball = [(0.0, -1.0)] + [(math.sin(math.pi * j / 16), -math.cos(math.pi * j / 16)) for j in range(1, 16)] + [(0.0, 1.0)]
        for size in ((1.0, 1.9, 1.0), (1.0, 1.6, 0.8), (1.0, 0.5, 1.0)):
            pts, faces = turned(ball, 24)
            pts = [tuple(a * b for a, b in zip(p, size)) for p in pts]
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
            self.assertClean(faces, uv)
            self.assertEqual(n, 2, size)
            self.assertLess(mean, 1.13)
        vase = [(0.0, -1.5), (0.5, -1.5), (0.9, -0.9), (1.0, -0.3), (0.8, 0.4), (0.4, 0.9), (0.35, 1.2)]
        bulb = [(0.0, -1.6), (0.35, -1.6), (0.4, -0.9), (0.75, -0.3), (0.95, 0.3), (0.85, 0.8), (0.5, 1.15), (0.0, 1.28)]
        for shape in (vase, bulb):
            pts, faces = turned(shape, 20)
            uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
            self.assertClean(faces, uv)
            self.assertEqual(n, 3)  # 前、後、底
            sizes = sorted(chart.count(c) for c in set(chart))
            self.assertEqual(sizes[1], sizes[2])
        # 瓶子：底和瓶身之間是圓角，沒有硬邊，還是要分成底、長方形的瓶身、肩膀、瓶頸
        bottle = [(0.0, 0.0), (0.7, 0.0), (0.9, 0.03), (0.98, 0.1), (1.0, 0.2), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0), (0.95, 3.2), (0.7, 3.5), (0.45, 3.75), (0.35, 3.95), (0.33, 4.2), (0.33, 4.8)]
        pts, faces = turned(bottle, 32)
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertLessEqual(n, 4)
        self.assertLess(mean, 1.03)
        side = [c for c, f in zip(chart, faces) if min(pts[i][1] for i in f) >= 0.2 and max(pts[i][1] for i in f) <= 3.0]
        self.assertEqual(len(set(side)), 1)

    def test_unwrap_grooves_and_small_boxes(self):
        """握把上一圈圈的溝連成一張；很多小方塊的物件，每個方塊攤成一片。"""
        lathe = [(0.0, 0.0), (1.0, 0.0)] + [p for k in range(12) for p in ((1.0, 0.2 + 0.4 * k), (0.88, 0.4 + 0.4 * k))] + [(1.0, 5.0), (0.0, 5.0)]
        pts, faces = turned(lathe, 24)
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertLessEqual(n, 6)
        pts, faces = [], []
        for k in range(10):
            at = len(pts)
            pts += [(1.5 * k + x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
            faces += [[at + i for i in f] for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertEqual(n, 10)
        self.assertLess(mean, 1.0001)

    def test_unwrap_attaches_thin_strips(self):
        """倒角、薄邊貼在旁邊的大片上，不會自己變成一條一條。"""
        pts, faces = beveled_box(0.02)
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertLessEqual(n, 6)
        self.assertLess(mean, 1.01)
        # 有洞的板子，洞壁很淺：壁貼在正面，攤進洞裡不會壓到對面
        pts, faces = [], []
        for y in (0.0, 0.02):
            pts += [(x, y, z) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [(0.5 * x, y, 0.5 * z) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in range(4):
            j = (k + 1) % 4
            faces += [[k, j, 4 + j, 4 + k], [8 + k, 12 + k, 12 + j, 8 + j], [k, 8 + k, 8 + j, j], [4 + k, 4 + j, 12 + j, 12 + k]]
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        self.assertClean(faces, uv)
        self.assertLessEqual(n, 4)
        self.assertLess(mean, 1.02)

    def test_unwrap_unmerged_points(self):
        """點疊在一起但沒有合併：當成連著拆，排版時也一起動。"""
        ball = [(0.0, -1.0)] + [(math.sin(math.pi * j / 12), -math.cos(math.pi * j / 12)) for j in range(1, 12)] + [(0.0, 1.0)]
        pts, faces = turned(ball, 16)
        whole = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        loose, flat = [], []
        for f in faces:  # 每個面各用自己的點
            flat.append(list(range(len(loose), len(loose) + len(f))))
            loose += [pts[i] for i in f]
        counts, ids = [len(f) for f in flat], [i for f in flat for i in f]
        r = CORE.unwrap(loose, counts, ids, 1.12)
        self.assertEqual(r[2], whole[2])
        self.assertClean(flat, r[0])
        # Maya 裡這些點各有各的 UV 編號
        new, n = CORE.layout(loose, counts, ids, r[0], [0] * len(flat), list(range(len(ids))), 0.005)
        self.assertEqual(n, whole[2])
        # 正反兩面疊在一起的葉子不能黏起來
        leaf = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        self.assertEqual(CORE.unwrap(leaf + leaf, [4, 4], [0, 1, 2, 3, 7, 6, 5, 4], 1.12)[2], 2)

    def test_unwrap_dense_lattice(self):
        """很密的格柵：正面、背面各一整片，洞的側壁分開，而且算得快。"""
        k, d, cells = 5, 0.6, 5  # 每格邊上幾段、多深、一邊幾格
        pts, index, faces = [], {}, []

        def at(x, y, z):
            key = (round(x, 6), round(y, 6), round(z, 6))
            if key not in index:
                index[key] = len(pts)
                pts.append((x, z, -y))
            return index[key]

        n = cells * 2 + 1  # 實心、洞、實心、洞……
        solid = [[i % 2 == 0 or j % 2 == 0 for j in range(n)] for i in range(n)]
        full = lambda i, j: 0 <= i < n and 0 <= j < n and solid[i][j]
        for i in range(n):
            for j in range(n):
                if not solid[i][j]:
                    continue
                for a in range(k):
                    for b in range(k):
                        q = [(i + (a + s) / k, j + (b + t) / k) for s, t in ((0, 0), (1, 0), (1, 1), (0, 1))]
                        faces.append([at(x, y, d) for x, y in q])
                        faces.append([at(x, y, 0.0) for x, y in q[::-1]])
                for (di, dj), (p, r) in (((1, 0), ((1, 0), (1, 1))), ((-1, 0), ((0, 1), (0, 0))), ((0, 1), ((1, 1), (0, 1))), ((0, -1), ((0, 0), (1, 0)))):
                    if full(i + di, j + dj):
                        continue
                    for a in range(k):
                        u, v = [(i + p[0] + (r[0] - p[0]) * s / k, j + p[1] + (r[1] - p[1]) * s / k) for s in (a, a + 1)]
                        faces.append([at(u[0], u[1], 0.0), at(v[0], v[1], 0.0), at(v[0], v[1], d), at(u[0], u[1], d)])
        t = time.time()
        uv, chart, count, mean, part = CORE.unwrap(pts, [4] * len(faces), [i for f in faces for i in f], 1.12)
        self.assertLess(time.time() - t, 20.0)
        for side in (0.0, d):
            flat = [f for f, l in enumerate(faces) if all(abs(pts[i][1] - side) < 1e-9 for i in l)]
            self.assertEqual(len(set(chart[f] for f in flat)), 1)
        self.assertLessEqual(count, 2 + 4 * (cells * cells + 1))

    def test_loose_edges(self):
        """點疊在一起但沒有合併的邊數得出來。"""
        pts, faces = turned([(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], 12)
        counts, ids = [4] * 24, [i for f in faces for i in f]
        self.assertEqual(rk.loose_edges(pts, counts, ids), 0)
        # 上半圈換成自己的一份點
        more = {}
        for f in range(12, 24):
            for k in range(4 * f, 4 * f + 4):
                if ids[k] not in more:
                    more[ids[k]] = len(pts)
                    pts.append(pts[ids[k]])
                ids[k] = more[ids[k]]
        self.assertEqual(rk.loose_edges(pts, counts, ids), 12)
        self.assertIn(u"12 條邊", rk._report_unwrap([(3, 1.0, 1, 12)], [], u"好了"))
        self.assertNotIn(u"條邊", rk._report_unwrap([(3, 1.0, 1, 0)], [], u"好了"))

    def test_unwrap_reversed_faces(self):
        """法線整個反過來的模型，UV 照原本的法線看也要是正的。"""
        pts, faces = beveled_box()
        faces = [f[::-1] for f in faces]
        # 中間有幾個面和鄰居相反
        faces = [f[::-1] if k % 11 == 0 else f for k, f in enumerate(faces)]
        uv, chart, n, mean, part = CORE.unwrap(pts, [len(f) for f in faces], [i for f in faces for i in f], 1.12)
        side, i = {}, 0
        for f, c in zip(faces, chart):
            q = uv[i:i + len(f)]
            i += len(f)
            a = sum(q[j][0] * q[(j + 1) % len(f)][1] - q[(j + 1) % len(f)][0] * q[j][1] for j in range(len(f)))
            side[c] = side.get(c, 0.0) + a
        self.assertGreater(min(side.values()), 0.0)

    def test_layout_is_quick(self):
        """小物件的排版不能比拆還久。"""
        pts, faces = beveled_box()
        counts, ids = [len(f) for f in faces], [i for f in faces for i in f]
        uv = CORE.unwrap(pts, counts, ids, 1.12)[0]
        t = time.time()
        for _ in range(5):
            CORE.layout(pts, counts, ids, uv, gap=0.004)
        self.assertLess(time.time() - t, 5.0)

    def test_unwrap_big_meshes_in_time(self):
        # 一大片平的面以前要算好幾分鐘
        def wave(a, b):
            return 4.0 * a, 0.02 * math.sin(20 * a) * math.sin(17 * b), 3.0 * b
        pts, faces = tube(wave, 170, 150, closed=False)
        ids = [i for f in faces for i in f]
        t = time.time()
        uv, chart, n, mean, part = CORE.unwrap(pts, [4] * len(faces), ids, 1.12)
        self.assertEqual(n, 1)
        self.assertLess(time.time() - t, 30.0)
        # 時間到了就要停，停下來的結果也不能有翻面
        def lump(a, b):
            r = 1.0 + 0.25 * math.sin(14 * math.pi * a) * math.sin(9 * math.pi * b)
            t = math.pi * (0.02 + 0.96 * b)
            return r * math.sin(t) * math.cos(2 * math.pi * a), r * math.cos(t), -r * math.sin(t) * math.sin(2 * math.pi * a)
        pts, faces = tube(lump, 160, 120)
        t = time.time()
        uv, chart, n, mean, part = CORE.unwrap(pts, [4] * len(faces), [i for f in faces for i in f], 1.12, seconds=2.0)
        self.assertLess(time.time() - t, 25.0)
        self.assertEqual(len(uv), 4 * len(faces))

    def test_unwrap_slider_and_bad_meshes(self):
        pts, faces = critter()[:2]
        self.assertLess(self.unwrap(pts, faces, 0.0)[2], self.unwrap(pts, faces, 1.0)[2])
        pts, faces = egg(16, 12)
        messy = [f[::-1] if k % 7 == 0 else f for k, f in enumerate(faces)] + faces[:5]  # 翻面、重複的面
        self.assertEqual(self.unwrap(pts, messy)[2], self.unwrap(pts, faces)[2])
        fin = faces + [[faces[40][0], faces[40][1], len(pts)]]  # 三個面共用一條邊
        self.unwrap(pts + [(0.0, 0.0, 3.0)], fin)
        flat = [(0.0, 0.0, 0.0)] * 4
        self.assertRaises(rk.NativeError, CORE.unwrap, flat, [4], [0, 1, 2, 3], 1.12)
        self.assertRaises(rk.NativeError, CORE.unwrap, pts, [3], [0, 1, 99999], 1.12)

    def test_square_shell(self):
        def shell(fn, nu, nv):
            pts, faces = tube(fn, nu, nv, closed=False)
            return dict(enumerate(pts)), faces
        # 疏密不均的格子：方正化後比例要和 3D 一樣
        pts, faces = shell(lambda a, b: (4 * a ** 2.2, 2 * b ** 1.8, 0.0), 10, 6)
        rnd = random.Random(4)
        old = dict((i, (0.3 + 0.05 * p[0] + rnd.uniform(-.004, .004), 0.4 + 0.05 * p[1])) for i, p in pts.items())
        new, how = rk.square_shell(old, faces, pts)
        self.assertEqual(how, "grid")
        q, flipped = rk.shell_quality(new, faces, pts)
        self.assertLess(q, 1.001)
        self.assertEqual(flipped, 0)
        self.assertEqual(len(set(round(new[i][1], 9) for i in range(11))), 1)  # 一排真的是直的
        # 一頭尖的髮片：不硬撐成長方形
        pts, faces = shell(lambda a, b: ((a - 0.5) * (1.05 - b), 4 * b, 0.0), 4, 10)
        new, how = rk.square_shell(dict((i, p[:2]) for i, p in pts.items()), faces, pts)
        self.assertEqual(how, "taper")
        self.assertLess(rk.shell_quality(new, faces, pts)[0], 1.1)
        # L 形也能整；沒切開的管子不是格子
        pts, faces = shell(lambda a, b: (6 * a, 6 * b, 0.0), 6, 6)
        el = [f for k, f in enumerate(faces) if not (k % 6 > 2 and k // 6 > 2)]
        self.assertTrue(rk.grid_coords(el))
        self.assertIsNone(rk.grid_coords(tube(lambda a, b: (a, b, 0.0), 8, 3)[1]))

    def test_square_shell_does_not_force_round_islands(self):
        pts, faces = egg()
        uv, chart, _, _ = self.unwrap(pts, faces, 0.0)
        ids, pos, p3, shell, k = {}, {}, {}, [], 0
        for f, c in zip(faces, chart):
            row = []
            for i in f:
                v = ids.setdefault((i, uv[k]), len(ids))
                pos[v], p3[v] = uv[k], pts[i]
                row.append(v)
                k += 1
            if c == chart[0]:
                shell.append(row)
        used = set(i for f in shell for i in f)
        pos = dict((i, pos[i]) for i in used)
        self.assertIsNone(rk.square_shell(pos, shell, p3)[0])  # 沒選就不動它
        new, how = rk.square_shell(pos, shell, p3, chosen=True)
        self.assertEqual(how, "upright")
        self.assertAlmostEqual(rk.shell_quality(new, shell, p3)[0], rk.shell_quality(pos, shell, p3)[0], 6)

    def test_new_collisions(self):
        a, b, far = (0.1, 0.1, 0.3, 0.3), (0.35, 0.1, 0.5, 0.3), (0.7, 0.7, 0.8, 0.8)
        self.assertEqual(rk.new_collisions({1: a, 2: b, 3: far}, {1: a, 2: b, 3: far}), 0)
        self.assertEqual(rk.new_collisions({1: a, 2: b, 3: far}, {1: (0.1, 0.1, 0.4, 0.3), 2: b, 3: far}), 1)
        self.assertEqual(rk.new_collisions({1: a, 2: b, 3: far}, {1: a, 2: b, 3: (0.7, 0.7, 1.2, 0.8)}), 1)

    def test_seam_edges(self):
        # 兩個三角形共用邊 (1, 2)：UV 一樣就不是接縫
        e = {(0, 1): 0, (1, 2): 1, (0, 2): 2, (1, 3): 3, (2, 3): 4}
        uv = [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1)]
        self.assertEqual(rk.seam_edges([3, 3], [0, 1, 2, 1, 3, 2], uv, e), [])
        self.assertEqual(rk.seam_edges([3, 3], [0, 1, 2, 1, 3, 2], uv[:3] + [(3, 0), (1, 1), (0, 1)], e), [1])
        self.assertEqual(rk._ranges("m", "e", [7, 1, 2, 3]), ["m.e[1:3]", "m.e[7]"])

    def test_snap_stays_on_its_side_of_thin_parts(self):
        # 厚度 0.02 的薄板：上面的點不能被拉到下面
        n = 12
        top = [(i / float(n), 0.02, j / float(n)) for j in range(n + 1) for i in range(n + 1)]
        tris = []
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                tris += [a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]
        m = len(top)
        pts = top + [(x, 0.0, z) for x, _, z in top]
        both = tris + [m + t for k in range(0, len(tris), 3) for t in (tris[k], tris[k + 2], tris[k + 1])]
        s = rk.NativeSurface(CORE, pts, both)
        # 中間的點鄰居都凹下去，平均後會更靠近下面那一面
        pos = [(0.5, 0.02, 0.5)] + [(0.5 + dx, -0.05, 0.5 + dz) for dx, dz in ((.1, 0), (-.1, 0), (0, .1), (0, -.1))]
        nb = [[1, 2, 3, 4], [], [], [], []]
        self.assertAlmostEqual(CORE.relax(pos, nb, [0], 3, 0.8, s)[0][1], 0.02)
        self.assertAlmostEqual(CORE.average(pos, nb, [0], 10, -1.0, s, 5)[0][1], 0.02)

    def test_box_shell_is_identical(self):
        for n in (2, 7, 25):
            for equal in (True, False):
                pos, faces = grid(n, seed=n)
                a, _ = rk.box_shell(pos, faces, equal_spacing=equal)
                b, _ = self.python(rk.box_shell, pos, faces, equal_spacing=equal)
                self.assertEqual(a, b)

    def test_box_shell_errors_match(self):
        pos, faces = grid(4)
        hole = [f for i, f in enumerate(faces) if i != 5]
        self.assertEqual(rk.box_shell(pos, hole), self.python(rk.box_shell, pos, hole))

    def test_even_patch_without_surface_is_identical(self):
        pos, faces = grid(12)
        pos = dict((k, (x, y, math.sin(x) * 0.2)) for k, (x, y) in pos.items())
        self.assertEqual(rk.even_patch(pos, faces), self.python(rk.even_patch, pos, faces))

    def patch_on_sphere(self):
        pts, tris = bumpy_sphere(16, 10)
        pos, faces = grid(6)
        pos = dict((k, rk.v_norm((x / 6 - 0.5, y / 6 - 0.5, 1.0))) for k, (x, y) in pos.items())
        return FakeSurface(pts, tris), pos, faces

    def test_even_patch_on_surface(self):
        surf, pos, faces = self.patch_on_sphere()
        a = rk.even_patch(pos, faces, snap=surf.snap)
        self.assertEqual(surf.calls, 0)  # 全部在 Rust 裡做完
        self.assertClose(a, self.python(rk.even_patch, pos, faces, snap=surf.snap), 1e-9)

    def test_relax(self):
        surf, pos, faces = self.patch_on_sphere()
        nbrs = [[] for _ in pos]
        for a, b in rk.uv_edges_from_faces(faces):
            nbrs[a].append(b)
            nbrs[b].append(a)
        points = [pos[i] for i in range(len(pos))]
        args = (points, nbrs, list(range(len(points))), set([0, 1, 2]), 5, 0.5)
        self.assertEqual(rk.relax_positions(*args), self.python(rk.relax_positions, *args))
        a = rk.relax_positions(*args, snap=surf.snap)
        self.assertEqual(surf.calls, 0)
        self.assertClose(a, self.python(rk.relax_positions, *args, snap=surf.snap), 1e-9)

    def test_closest_point(self):
        pts, tris = bumpy_sphere(20, 12)
        tris = tris + [0, 0, 0, 1, 1, 2]  # 壓扁的三角形不能弄壞結果
        native = rk.NativeSurface(CORE, pts, tris)
        rnd = random.Random(7)
        ask = [tuple(rnd.uniform(-1.6, 1.6) for _ in range(3)) for _ in range(300)] + pts[:20]
        for p, q in zip(ask, native.closest(ask)):
            self.assertAlmostEqual(rk.v_dist(p, q), rk.v_dist(p, closest_brute_force(pts, tris, p)), 12)

    def test_slice_mesh_is_identical(self):
        pts, tris = bumpy_sphere(40, 30)
        native = rk.NativeSurface(CORE, pts, tris)
        native.cap = 8  # 順便測空間不夠時重試
        keeps = (None, lambda p: p[0] > -0.2)
        for center, normal, radius in (((0, 0.1, 0), (0, 1, 0), 3.0), ((0.9, 0, 0), (0.6, 0.0, 0.8), 0.7),
                                       ((0, 5, 0), (0, 1, 0), 1.0), (pts[45], (0, 1, 0), 3.0)):
            for keep in keeps:
                self.assertEqual(rk.slice_mesh(pts, tris, center, normal, radius, keep_fn=keep, native=native),
                                 rk.slice_mesh(pts, tris, center, normal, radius, keep_fn=keep))

    def test_bad_input_is_rejected(self):
        with self.assertRaises(rk.NativeError):
            rk.NativeSurface(CORE, [(0, 0, 0)], [0, 1, 2])
        with self.assertRaises(rk.NativeError):
            rk.NativeSurface(CORE, [(0, 0, 0), (1, 0, 0), (0, float("nan"), 0)], [0, 1, 2])
        with self.assertRaises(rk.NativeError):
            CORE.average([(0.0, 0.0)] * 3, [[9], [], []], [0], 1)
        with self.assertRaises(rk.NativeError):
            CORE.relax([(0.0, 0.0, 0.0)] * 3, [[1], [0], []], [-1], 1, 0.5)
        ok = rk.NativeSurface(CORE, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        self.assertTrue(all(math.isnan(c) for c in ok.closest([(float("nan"),) * 3])[0]))


class FallbackTest(unittest.TestCase):
    """Rust 執行時出錯，要改用 Python 做完，而且之後不再使用。"""

    def test_failure_falls_back(self):
        class Broken(object):
            def average(self, *_):
                raise rk.NativeError(u"測試")

        pos, faces = grid(6)
        rk._NATIVE.update(core=None, error=u"", enabled=True)
        expected = rk.box_shell(pos, faces)
        rk._NATIVE["core"] = Broken()
        self.assertEqual(rk.box_shell(pos, faces), expected)
        self.assertIsNone(rk.native_core())
        self.assertIn(u"測試", rk._NATIVE["error"])


class LayoutTest(unittest.TestCase):
    """好幾個物件排進同一張 UV。Maya 的指令用假的代替。"""

    def test_pack_boxes(self):
        rnd = random.Random(5)
        for n in (1, 2, 3, 8, 40):
            for _ in range(20):
                sizes = [(rnd.uniform(0.02, 1), rnd.uniform(0.02, 1)) for _ in range(n)]
                gap = 0.004
                k, at = rk.pack_boxes(sizes, gap)
                box = [(x, y, x + w * k, y + h * k) for (x, y), (w, h) in zip(at, sizes)]
                for i, a in enumerate(box):
                    self.assertTrue(min(a) >= gap - 1e-9 and max(a) <= 1 - gap + 1e-9)
                    for b in box[:i]:
                        self.assertTrue(a[2] + gap <= b[0] + 1e-9 or b[2] + gap <= a[0] + 1e-9
                                        or a[3] + gap <= b[1] + 1e-9 or b[3] + gap <= a[1] + 1e-9)
                if n >= 8:  # 一兩個細長條本來就填不滿
                    self.assertGreater(sum(w * h for w, h in sizes) * k * k, 0.4)

    def test_shared_uvs_are_found(self):
        def square(x, y, s):
            return [[(x, y), (x + s, y), (x + s, y + s), (x, y + s)]]
        self.assertEqual(rk.uv_shared([square(0, 0, 0.5), square(0.5, 0, 0.5)]), 0)
        self.assertAlmostEqual(rk.uv_shared([square(0, 0, 0.5), square(0.25, 0, 0.5)]), 1 / 3.0, places=2)
        self.assertEqual(rk.uv_shared([square(0, 0, 1), square(0, 0, 1)]), 1)

    def layout(self, maya):
        """腿 100 平方單位、眉毛 1 平方單位。maya 決定假的 u3dLayout 怎麼排。"""
        solid = {"leg": 100.0, "brow": 1.0}
        shape = {"leg": [[(0, 0), (1, 0), (1, 1), (0, 1)]], "brow": [[(0, 0), (1, 0), (1, 0.25), (0, 0.25)]]}
        uv = dict((k, [list(q) for q in v]) for k, v in shape.items())

        def area(o):
            return sum(0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1]))) for q in uv[o])

        def move(o, s, du, dv):
            uv[o] = [[(u * s + du, v * s + dv) for u, v in q] for q in uv[o]]

        def lay(o, prescale=1):
            for x in (o if isinstance(o, list) else [o]):
                maya(uv, shape, x, isinstance(o, list), move)
        fake = {"_uv_map": lambda o: (uv[o], area(o) / solid[o]), "_move_uvs": move, "_layout": lay, "_has_uvs": lambda o: True}
        real = dict((k, getattr(rk, k)) for k in fake)
        try:
            for k, v in fake.items():
                setattr(rk, k, v)
            rk._layout_together(["leg", "brow"])
        finally:
            for k, v in real.items():
                setattr(rk, k, v)
        self.assertEqual(rk.uv_shared(list(uv.values())), 0)
        size = [area(o) / solid[o] for o in uv]
        self.assertLess(max(size) / min(size), 1.15)
        self.assertTrue(all(-1e-9 <= c <= 1 + 1e-9 for v in uv.values() for q in v for p in q for c in p))
        return uv

    def test_layout_together(self):
        def good(uv, shape, o, together, move):
            uv[o] = [list(q) for q in shape[o]]
            move(o, 0.8 if o == "leg" else 0.16, 0.0 if o == "leg" else 0.82, 0.0)

        def piled(uv, shape, o, together, move):
            uv[o] = [list(q) for q in shape[o]]  # 每個物件各自占滿一張，疊在一起

        def broken(uv, shape, o, together, move):
            raise RuntimeError("u3dLayout")
        self.assertAlmostEqual(self.layout(good)["leg"][0][2][0], 0.8)  # Maya 排得好就不動它
        self.layout(piled)
        self.layout(broken)


class FaceTest(unittest.TestCase):
    """自動做頭。測試的頭在 tests/head.json：Y 朝上、臉朝 +Z、左右對稱，高 20。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "tests", "head.json")) as f:
            cls.head = [tuple(p) for p in json.load(f)["points"]]
        cls.template = CORE.face_template()
        faces = cls.template["levels"][3]["faces"]
        cls.tris = rk._ints(i for a, b, c, d in faces for i in (a, b, c, a, c, d))

    @staticmethod
    def flat(points):
        return rk._doubles(rk._to_face_space(p, True) for p in points)

    def run_job(self, job):
        """等到算完，回傳狀態。"""
        end = time.time() + 120
        while job.poll()[0] == job.RUNNING:
            self.assertLess(time.time(), end)
            time.sleep(0.01)
        return job.poll()[0]

    def fit(self, points, *args, **kw):
        job = rk.FaceJob.fit(CORE, self.flat(points), self.tris, *args, **kw)
        self.assertEqual(self.run_job(job), job.DONE, job.error())
        return job

    def gap(self, points, sculpt):
        """每個點離雕刻多遠，單位是頭高。"""
        near = rk.NativeSurface(CORE, [rk._to_face_space(p, True) for p in sculpt], self.tris).closest(points)
        return [rk.v_dist(a, b) / 20.0 for a, b in zip(points, near)]

    def test_template_is_all_quads(self):
        for lod, about in zip(self.template["levels"], (900, 1400, 2000, 3200)):
            self.assertLess(abs(len(lod["faces"]) - about), 60)
            self.assertTrue(all(len(set(f)) == 4 for f in lod["faces"]))
            self.assertEqual(set(i for f in lod["faces"] for i in f), set(range(lod["count"])))
            edges = {}
            for f in lod["faces"]:
                for k in range(4):
                    e = tuple(sorted((f[k], f[k - 1])))
                    edges[e] = edges.get(e, 0) + 1
            self.assertLessEqual(max(edges.values()), 2)  # 沒有三個面共用一條邊
            for key in rk.FACE_SETS:
                self.assertTrue(all(i < lod["count"] for i in lod["sets"][key]))

    def test_fits_every_density(self):
        for level, lod in enumerate(self.template["levels"]):
            job = self.fit(self.head, level)
            cage = rk._rows(job.points(job.CAGE), 3)
            self.assertEqual(len(cage), lod["count"])
            loose = set(lod["sets"]["loose"])
            gap = [g for i, g in enumerate(self.gap(cage, self.head)) if i not in loose]
            self.assertLess(max(gap), 0.01)
            info = job.info()
            self.assertTrue(info["symmetric"])
            self.assertFalse(info["unsure"])
            for x, y, z in cage:  # 左右對稱：鏡像過去也有一個點
                self.assertLess(min(abs(a + x) + abs(b - y) + abs(c - z) for a, b, c in cage), 0.05)

    def test_finds_features_when_turned(self):
        """頭轉了方向、換了大小和位置，五官還是要落在對的地方。"""
        c, s = math.cos(2.2), math.sin(2.2)

        def move(p):
            return (0.1 * (c * p[0] + s * p[2]) + 3, 0.1 * p[1] - 1, 0.1 * (c * p[2] - s * p[0]) + 5)
        moved = [move(p) for p in self.head]
        job = self.fit(moved)
        full = rk._rows(job.points(job.FULL), 3)
        for name, i in self.template["marks"].items():
            want = rk._to_face_space(moved[i], True)
            self.assertLess(rk.v_dist(full[i], want), 0.06, name)  # 頭高 2，所以是 3%

    def test_marks_pull_the_features(self):
        i = self.template["marks"]["nose"]
        marks = dict((k, rk._to_face_space(self.head[k], True)) for k in self.template["marks"].values())
        marks[i] = rk.v_add(marks[i], (0.0, 0.0, 0.6))  # 鼻尖往上拉
        job = self.fit(self.head, 1, marks=marks)
        moved = rk._rows(job.points(job.FULL), 3)[i]
        self.assertGreater(moved[2] - self.head[i][1], 0.2)

    def test_detail_follows_the_sculpt(self):
        job = self.fit(self.head)
        cage = job.points(job.CAGE)
        faces = self.template["levels"][1]["faces"]
        loose = set(self.template["levels"][1]["sets"]["loose"])
        trust = rk._doubles((0.0 if i in loose else 1.0,) for i in range(len(cage) // 3))
        job = rk.FaceJob.detail(CORE, self.flat(self.head), self.tris, cage, rk._ints([4] * len(faces)),
                                rk._ints(i for f in faces for i in f), trust)
        self.assertEqual(self.run_job(job), job.DONE, job.error())
        points, quads = rk._rows(job.points(job.PREVIEW), 3), job.quads()
        self.assertEqual(len(quads), len(faces) * 16 * 4)
        self.assertEqual(max(quads), len(points) - 1)
        gap = sorted(self.gap(points, self.head))
        self.assertLess(gap[len(gap) // 2], 0.002)

    def test_bad_input_is_refused(self):
        flat = self.flat(self.head)
        with self.assertRaises(rk.NativeError):
            rk.FaceJob.fit(CORE, flat, rk._ints([0, 1, 999999]))
        with self.assertRaises(rk.NativeError):
            rk.FaceJob.fit(CORE, rk._doubles([(0, 0, 0), (1, 0, 0), (0, float("nan"), 0)]), rk._ints([0, 1, 2]))
        with self.assertRaises(rk.NativeError):
            rk.FaceJob.fit(CORE, flat, self.tris, marks={999999: (0, 0, 0)})
        job = rk.FaceJob.fit(CORE, rk._doubles([(0, 0, 0), (1, 0, 0), (0, 0, 1)]), rk._ints([0, 1, 2]))
        self.assertEqual(self.run_job(job), job.FAILED)
        self.assertIn(job.error(), rk.FACE_ERRORS)

    def test_cancel(self):
        job = rk.FaceJob.fit(CORE, self.flat(self.head), self.tris)
        job.cancel()
        self.assertEqual(self.run_job(job), job.CANCELLED)
        job.free()
        job.free()  # 多釋放一次也不會出事
        rk.FaceJob.fit(CORE, self.flat(self.head), self.tris).free()  # 還在算就釋放


class PTTest(unittest.TestCase):
    """PT 材質：讀檔名和配對材質，不需要 Maya。"""

    def test_names(self):
        for name, want in (
                ("chr_body_BaseColor.png", ("chr_body", "basecolor", None)),
                ("body_Base_color.png", ("body", "basecolor", None)),
                ("chr_body_BaseColor.1001.png", ("chr_body", "basecolor", "1001")),
                ("body_BaseColor_Utility - sRGB - Texture.1001.exr", ("body", "basecolor", "1001")),
                ("body_Normal_DirectX.png", ("body", "normal", None)),
                ("body_Mixed_AO.png", ("body", "ao", None)),
                ("body_OcclusionRoughnessMetallic.png", ("body", "orm", None)),
                ("robot_metallic_part_Roughness_2K.png", ("robot_metallic_part", "roughness", None)),
                ("body_World_Space_Normal.png", ("body", "unused", None)),
                ("BaseColor.png", ("", "basecolor", None))):
            base, channel, _, udim = rk.pt_parse_name(name)
            self.assertEqual((base, channel, udim), want, name)
        for name in ("screenshot.png", "body_normal_base.png", "robot_metal.png", "arm.png"):
            self.assertIsNone(rk.pt_parse_name(name), name)

    def test_match(self):
        def material(name, linked=None):
            return {"sg": name + "SG", "mat": name, "set": linked}
        body, skin = material("body"), material("skin")
        self.assertEqual(rk.pt_match_target("body", [skin, body], []), ("sg", "bodySG"))
        self.assertEqual(rk.pt_match_target("chr_body", [skin, body], []), ("sg", "bodySG"))  # 前面多了模型檔名
        self.assertEqual(rk.pt_match_target("x", [material("y", "x"), body], []), ("sg", "ySG"))  # 之前接過的
        self.assertEqual(rk.pt_match_target("sword", [body], ["|grp|sword"]), ("mesh", "|grp|sword"))
        self.assertIsNone(rk.pt_match_target("hat", [body, skin], ["|sword"]))


class VersionTest(unittest.TestCase):
    def test_versions_match(self):
        with open(os.path.join(ROOT, "version.json"), "rb") as f:
            info = json.loads(f.read().decode("utf-8"))
        self.assertEqual(info["version"], rk.__version__)
        with open(os.path.join(ROOT, "native", "Cargo.toml"), "rb") as f:
            major = re.search(r'^version = "(\d+)\.', f.read().decode("utf-8"), re.M).group(1)
        self.assertEqual(int(major), rk.NATIVE_CORE)


def benchmark():
    """印出兩版的時間（秒）。貼回表面那部分在 Maya 外測不到 Python 版，不列。"""
    def timed(fn):
        t = time.time()
        fn()
        return time.time() - t

    pts, tris = bumpy_sphere(1000, 250)
    pos, faces = grid(60)
    pos3 = dict((k, (x, y, 0.0)) for k, (x, y) in pos.items())
    surface = [None]

    def make():
        surface[0] = rk.NativeSurface(CORE, pts, tris)
    print("讀入 50 萬個三角形  %.3f" % timed(make))
    ask = [rk.v_scale(p, 1.02) for p in pts[:70580]]
    print("找 70,580 次最近點  %.3f" % timed(lambda: surface[0].closest(ask)))
    for name, fn in (
            ("方正化 3,600 面", lambda: rk.box_shell(pos, faces)),
            ("平均間距 3,600 面（不貼表面）", lambda: rk.even_patch(pos3, faces)),
            ("Contours 切 50 萬三角形", lambda: rk.slice_mesh(
                pts, tris, (0, .1, 0), (0, 1, 0), 3.0, native=surface[0]))):
        rk._NATIVE.update(core=None, enabled=True)
        py = timed(fn)
        rk._NATIVE.update(core=CORE)
        print("%s  Python %.3f  Rust %.3f" % (name, py, timed(fn)))


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
