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
