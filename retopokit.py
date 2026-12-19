# -*- coding: utf-8 -*-
"""
RetopoKit for Maya  v0.1
========================
仿 Blender RetopoFlow 的 Maya 重拓樸工具組（Maya 2022 以上，Python 3）。

工具：
  - Contours  ：在圓柱狀部位（手、腳、脖子、尾巴）上橫畫一條線，自動切出一圈環，
                連續畫多圈就會自動接成四邊面。
  - PolyStrips：沿著表面畫一筆，生成一條貼著表面的四邊面帶子。
  - Relax     ：把拓樸網格的點鬆弛平均，再貼回高模表面。
  - Snap      ：把點全部貼回高模表面。
  - Merge     ：合併重疊的點。
  - Mirror X  ：把做好的一半鏡像到另一側並在中線縫合。
  - Quad Draw ：一鍵把高模設為 Live 並開啟 Maya 內建 Quad Draw 手動補面。
  - 拆 UV     ：自動切縫、沿邊切開／縫合、展開、放鬆、排版、棋盤格檢查，
                面板裡有即時 UV 預覽。

用法：
    import retopokit
    retopokit.show()
"""
from __future__ import division, print_function

import math
import re

try:
    import maya.cmds as cmds
    import maya.mel as mel
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaUI as omui
    IN_MAYA = True
except ImportError:  # 讓幾何演算法可以在 Maya 外測試
    cmds = mel = om = omui = None
    IN_MAYA = False

try:
    import numpy as np
except Exception:
    np = None

__version__ = "0.4.0"

# 自動更新來源（GitHub 公開 repo 的 main 分支）
UPDATE_BASE = "https://raw.githubusercontent.com/ann777303/retopokit/main/"
UPDATE_OPTVAR = "retopoKit_autoCheckUpdate"

WINDOW = "retopoKitWin"
CTX_CONTOUR = "retopoKitContourCtx"
CTX_STRIP = "retopoKitStripCtx"
MAT_NAME = "retopoKit_MAT"
PREVIEW_CONTOUR = "retopoKit_contourPreview"
PREVIEW_STRIP = "retopoKit_stripPreview"
DEFAULT_RETOPO_NAME = "retopo_GEO"

CHECKER_MAT = "retopoKit_checker_MAT"

# 所有參數都放這裡，介面改動時寫進來，工具執行時從這裡讀
SETTINGS = {
    "segments": 8,          # Contours 一圈幾段
    "strip_width": 1.0,     # PolyStrips 寬度
    "merge": 0.001,         # 合併距離
    "relax_iter": 5,
    "relax_strength": 0.5,
    "keep_border": True,
    "center_tol": 0.01,     # 鏡像中線吸附距離
    "uv_res": 2048,         # 貼圖解析度
    "uv_pad_px": 8,         # UV 島間距（像素）
    "uv_seam_split": 0.5,   # 自動切縫碎度 0~1
    "checker_repeat": 16,   # 棋盤格格數
    "uv_equal": True,       # 方正化時邊界點等距
    "bridge_div": 0,        # 接橋中間加幾段（0 = 自動）
}


# ---------------------------------------------------------------------------
# 向量小工具（全部用 tuple，方便在 Maya 外測試）
# ---------------------------------------------------------------------------
def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def v_len(a):
    return math.sqrt(v_dot(a, a))


def v_dist(a, b):
    return v_len(v_sub(a, b))


def v_norm(a):
    l = v_len(a)
    if l < 1e-20:
        return (0.0, 0.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def v_lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


def v_mean(pts):
    n = float(len(pts))
    sx = sy = sz = 0.0
    for p in pts:
        sx += p[0]
        sy += p[1]
        sz += p[2]
    return (sx / n, sy / n, sz / n)


# ---------------------------------------------------------------------------
# 幾何演算法（不依賴 Maya）
# ---------------------------------------------------------------------------
def resample_polyline(pts, n_segments, closed):
    """把折線等弧長重新取樣成 n_segments 段。
    閉合：回傳 n_segments 個點；開放：回傳 n_segments + 1 個點（含頭尾）。"""
    if len(pts) < 2 or n_segments < 1:
        return None
    P = list(pts)
    if closed:
        P = P + [P[0]]
    cum = [0.0]
    for i in range(1, len(P)):
        cum.append(cum[-1] + v_dist(P[i - 1], P[i]))
    total = cum[-1]
    if total <= 1e-20:
        return None
    count = n_segments if closed else n_segments + 1
    out = []
    j = 0
    last = len(P) - 2
    for k in range(count):
        target = total * k / float(n_segments)
        while j < last and cum[j + 1] < target:
            j += 1
        seg = cum[j + 1] - cum[j]
        t = 0.0 if seg <= 1e-20 else (target - cum[j]) / seg
        t = min(max(t, 0.0), 1.0)
        out.append(v_lerp(P[j], P[j + 1], t))
    return out


def resample_by_spacing(pts, spacing):
    """開放折線依間距重新取樣（段數取最接近的整數，至少 1 段）。"""
    if len(pts) < 2 or spacing <= 0:
        return None
    total = sum(v_dist(pts[i - 1], pts[i]) for i in range(1, len(pts)))
    n = max(1, int(round(total / spacing)))
    return resample_polyline(pts, n, False)


def chain_segments(segs):
    """把線段（每段是兩個 key）串成鏈。回傳 [(keys, closed), ...]。"""
    adj = {}
    for idx, (a, b) in enumerate(segs):
        adj.setdefault(a, []).append(idx)
        adj.setdefault(b, []).append(idx)
    used = [False] * len(segs)
    chains = []
    # 先從端點（只接一段）開始走，開放的鏈才能一次走完整
    starts = [k for k, v in adj.items() if len(v) == 1] + list(adj.keys())
    for start in starts:
        for si in adj[start]:
            if used[si]:
                continue
            chain = [start]
            cur = start
            seg = si
            closed = False
            while True:
                used[seg] = True
                a, b = segs[seg]
                nxt = b if a == cur else a
                if nxt == chain[0] and len(chain) > 2:
                    closed = True
                    break
                chain.append(nxt)
                cur = nxt
                seg = None
                for s2 in adj[cur]:
                    if not used[s2]:
                        seg = s2
                        break
                if seg is None:
                    break
            chains.append((chain, closed))
    return chains


def slice_mesh(points, tris, center, normal, radius,
               np_pts=None, np_tris=None, keep_fn=None):
    """用平面（過 center、法向 normal）切三角網格，只看 center 半徑 radius 內的三角形。
    points：[(x,y,z), ...]；tris：扁平的頂點索引 [a,b,c, a,b,c, ...]
    keep_fn(point) -> bool：可選，過濾交點（例如只留在畫線範圍內的）。
    回傳 [(點列表, closed), ...]"""
    cx, cy, cz = center
    nx, ny, nz = normal
    r2 = radius * radius

    if np is not None and np_pts is not None and np_tris is not None:
        cc = np.array(center, dtype=float)
        nn = np.array(normal, dtype=float)
        rel = np_pts - cc
        dist = rel.dot(nn)
        near = np.einsum("ij,ij->i", rel, rel) < r2
        pos = dist >= 0.0
        tp = pos[np_tris]
        tn = near[np_tris]
        mask = tn.any(axis=1) & ~(tp.all(axis=1) | (~tp).all(axis=1))
        cand = np_tris[mask].tolist()
        dist = dist.tolist()
    else:
        nv = len(points)
        dist = [0.0] * nv
        near = [False] * nv
        for i, p in enumerate(points):
            dx = p[0] - cx
            dy = p[1] - cy
            dz = p[2] - cz
            dist[i] = dx * nx + dy * ny + dz * nz
            near[i] = (dx * dx + dy * dy + dz * dz) < r2
        cand = []
        for k in range(0, len(tris) - 2, 3):
            a, b, c = tris[k], tris[k + 1], tris[k + 2]
            if not (near[a] or near[b] or near[c]):
                continue
            pa = dist[a] >= 0.0
            if pa == (dist[b] >= 0.0) == (dist[c] >= 0.0):
                continue
            cand.append((a, b, c))

    edge_pt = {}
    keep_cache = {}
    segs = []
    for a, b, c in cand:
        keys = []
        for i, j in ((a, b), (b, c), (c, a)):
            di = dist[i]
            dj = dist[j]
            if (di >= 0.0) != (dj >= 0.0):
                key = (i, j) if i < j else (j, i)
                if key not in edge_pt:
                    t = di / (di - dj)
                    edge_pt[key] = v_lerp(points[i], points[j], t)
                keys.append(key)
        if len(keys) != 2:
            continue
        if keep_fn is not None:
            ok = True
            for key in keys:
                if key not in keep_cache:
                    keep_cache[key] = bool(keep_fn(edge_pt[key]))
                if not keep_cache[key]:
                    ok = False
            if not ok:
                continue
        segs.append((keys[0], keys[1]))

    out = []
    for keys, closed in chain_segments(segs):
        out.append(([edge_pt[k] for k in keys], closed))
    return out


def pick_chain(chains, center, radius):
    """挑最靠近 center 的鏈，閉合的優先。"""
    best = None
    best_score = None
    for pts, closed in chains:
        if len(pts) < 2 or (closed and len(pts) < 3):
            continue
        md = min(v_dist(p, center) for p in pts)
        score = md + (0.0 if closed else radius * 0.5)
        if best_score is None or score < best_score:
            best_score = score
            best = (pts, closed)
    return best


def align_ring(prev, ring, closed):
    """把新的環旋轉／反向，讓它和上一圈的點一一對齊，避免扭轉。"""
    n = len(ring)
    best = ring
    best_cost = None
    for cand in (list(ring), list(reversed(ring))):
        shifts = range(n) if closed else [0]
        for k in shifts:
            r = cand[k:] + cand[:k]
            cost = 0.0
            for i in range(n):
                cost += v_dist(prev[i], r[i])
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best = r
    return best


def ring_bridge_faces(prev, ring, closed):
    """兩圈之間接四邊面。每個面是四個點座標。"""
    n = len(ring)
    faces = []
    count = n if closed else n - 1
    for i in range(count):
        j = (i + 1) % n
        faces.append([prev[i], prev[j], ring[j], ring[i]])
    return faces


def build_strip_faces(samples, normals, width, snap=None):
    """沿著取樣點做一條帶子。samples/normals 一一對應。"""
    n = len(samples)
    if n < 2:
        return []
    h = width * 0.5
    lefts = []
    rights = []
    for i in range(n):
        a = samples[max(i - 1, 0)]
        b = samples[min(i + 1, n - 1)]
        t = v_norm(v_sub(b, a))
        side = v_norm(v_cross(normals[i], t))
        l = v_add(samples[i], v_scale(side, -h))
        r = v_add(samples[i], v_scale(side, h))
        if snap is not None:
            l = snap(l)
            r = snap(r)
        lefts.append(l)
        rights.append(r)
    return [[lefts[i], lefts[i + 1], rights[i + 1], rights[i]] for i in range(n - 1)]


def face_normal(face):
    if len(face) >= 4:
        return v_cross(v_sub(face[2], face[0]), v_sub(face[3], face[1]))
    return v_cross(v_sub(face[1], face[0]), v_sub(face[2], face[0]))


def orient_faces(faces, normal_at):
    """讓每個面的法線朝向高模表面法線同側（朝外）。"""
    out = []
    for f in faces:
        c = v_mean(f)
        if v_dot(face_normal(f), normal_at(c)) < 0.0:
            f = list(reversed(f))
        out.append(f)
    return out


def relax_positions(positions, neighbors, ids, fixed, iterations, strength, snap=None):
    """Laplacian 鬆弛。positions：list；neighbors：list of lists。回傳 {index: 新位置}。"""
    cur = {}
    movable = [i for i in ids if i not in fixed and neighbors[i]]
    for _ in range(max(1, iterations)):
        new = {}
        for i in movable:
            pi = cur.get(i, positions[i])
            avg = v_mean([cur.get(j, positions[j]) for j in neighbors[i]])
            p = v_lerp(pi, avg, strength)
            if snap is not None:
                p = snap(p)
            new[i] = p
        cur.update(new)
    return cur


# ---------------------------------------------------------------------------
# UV 整理演算法（不依賴 Maya）
# ---------------------------------------------------------------------------
def uv_edges_from_faces(faces):
    """faces：每個面的 UV 索引列表。回傳 {(a,b): 使用次數}（a<b）。"""
    count = {}
    for f in faces:
        n = len(f)
        for i in range(n):
            a, b = f[i], f[(i + 1) % n]
            if a == b:
                continue
            k = (a, b) if a < b else (b, a)
            count[k] = count.get(k, 0) + 1
    return count


def boundary_loops(faces):
    """回傳 UV 邊界的閉合環（每個環是 UV 索引列表）。"""
    edges = uv_edges_from_faces(faces)
    bnd = [k for k, c in edges.items() if c == 1]
    chains = chain_segments(bnd)
    return [c for c, closed in chains if closed]


def _signed_area(loop, pos):
    a = 0.0
    n = len(loop)
    for i in range(n):
        u1, v1 = pos[loop[i]]
        u2, v2 = pos[loop[(i + 1) % n]]
        a += u1 * v2 - u2 * v1
    return a * 0.5


def find_corners(loop, pos, faces, strict=False):
    """找出四個角：優先用「只屬於一個面」的邊界點（四邊面網格的角），不然用轉角最大的四點。"""
    face_count = {}
    for f in faces:
        for i in set(f):
            face_count[i] = face_count.get(i, 0) + 1
    ones = [i for i, uv in enumerate(loop) if face_count.get(uv, 0) == 1]
    if len(ones) == 4:
        return ones
    if strict:
        return None
    n = len(loop)
    turns = []
    for i in range(n):
        p0 = pos[loop[i - 1]]
        p1 = pos[loop[i]]
        p2 = pos[loop[(i + 1) % n]]
        a1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        a2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        d = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        turns.append((abs(d), i))
    turns.sort(reverse=True)
    picked = []
    gap = max(1, n // 8)
    for _, i in turns:
        if all(min(abs(i - j), n - abs(i - j)) >= gap for j in picked):
            picked.append(i)
        if len(picked) == 4:
            break
    return sorted(picked) if len(picked) == 4 else None


def box_shell(pos, faces, equal_spacing=True, iterations=3000, strict=False):
    """把一個 UV 島整成矩形：邊界貼到矩形四邊，內部用 Laplacian 平均。
    pos：{uv索引: (u, v)}；faces：這個島每個面的 UV 索引列表。
    回傳 ({uv索引: (u, v)}, None) 或 (None, 失敗原因)。"""
    loops = boundary_loops(faces)
    if len(loops) != 1:
        return None, u"有洞或邊界不只一圈"
    loop = loops[0]
    if _signed_area(loop, pos) < 0:
        loop = list(reversed(loop))
    corners = find_corners(loop, pos, faces, strict)
    if not corners:
        return None, u"找不到四個角"
    corners = sorted(corners)
    n = len(loop)
    sides = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        idx = [(a + j) % n for j in range(((b - a) % n) + 1)]
        sides.append([loop[i] for i in idx])

    def arclen(side):
        return sum(math.hypot(pos[side[i]][0] - pos[side[i - 1]][0],
                              pos[side[i]][1] - pos[side[i - 1]][1]) for i in range(1, len(side)))

    # 讓第 0 邊是最接近水平往右的那一邊
    def horiz(side):
        d = (pos[side[-1]][0] - pos[side[0]][0], pos[side[-1]][1] - pos[side[0]][1])
        l = math.hypot(*d) or 1.0
        return d[0] / l
    start = max(range(4), key=lambda k: horiz(sides[k]))
    sides = sides[start:] + sides[:start]

    L = [arclen(s) for s in sides]
    if L[1] + L[3] > L[0] + L[2]:  # 長邊放水平，帶子會被拉成橫的
        sides = sides[1:] + sides[:1]
        L = L[1:] + L[:1]
    w = max((L[0] + L[2]) * 0.5, 1e-6)
    h = max((L[1] + L[3]) * 0.5, 1e-6)
    us = [p[0] for p in pos.values()]
    vs = [p[1] for p in pos.values()]
    ox, oy = min(us), min(vs)
    rect = [((ox, oy), (ox + w, oy)), ((ox + w, oy), (ox + w, oy + h)),
            ((ox + w, oy + h), (ox, oy + h)), ((ox, oy + h), (ox, oy))]

    new = {}
    for side, (p0, p1), length in zip(sides, rect, L):
        m = len(side) - 1
        acc = 0.0
        for j, uv in enumerate(side):
            if equal_spacing or length <= 1e-12:
                t = j / float(m)
            else:
                if j > 0:
                    acc += math.hypot(pos[side[j]][0] - pos[side[j - 1]][0],
                                      pos[side[j]][1] - pos[side[j - 1]][1])
                t = acc / length
            new[uv] = (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)

    # 內部：Gauss-Seidel Laplacian（四邊面網格會變成整齊的格子）
    nbrs = {}
    for (a, b) in uv_edges_from_faces(faces):
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    interior = [i for i in pos if i not in new]
    cur = dict(pos)
    cur.update(new)
    tol = max(w, h) * 1e-7
    for _ in range(iterations):
        moved = 0.0
        for i in interior:
            nb = nbrs.get(i)
            if not nb:
                continue
            su = sv = 0.0
            for j in nb:
                su += cur[j][0]
                sv += cur[j][1]
            nu, nv = su / len(nb), sv / len(nb)
            moved = max(moved, abs(nu - cur[i][0]) + abs(nv - cur[i][1]))
            cur[i] = (nu, nv)
        if moved < tol:
            break
    return dict((i, cur[i]) for i in pos), None


def _even_boundary(loops, pos, face_count):
    new = {}
    for loop in loops:
        n = len(loop)
        corners = [k for k, vtx in enumerate(loop) if face_count.get(vtx, 0) == 1]
        if len(corners) >= 2:
            for c in range(len(corners)):
                a, b = corners[c], corners[(c + 1) % len(corners)]
                idx = [(a + j) % n for j in range(((b - a) % n) + 1)]
                seg = [loop[i] for i in idx]
                pts = resample_polyline([pos[v] for v in seg], len(seg) - 1, False)
                if pts:
                    for v, p in zip(seg, pts):
                        new[v] = p
        else:
            pts = resample_polyline([pos[v] for v in loop], n, True)
            if pts:
                for v, p in zip(loop, pts):
                    new[v] = p
    return new


def even_patch(pos, faces, snap=None, iterations=200, snap_every=10):
    """平均間距：把一塊選取的面的邊界點沿著邊界平均分布（遇到角就分段），
    內部用 Laplacian 平均，過程中一直貼回表面。
    pos：{頂點: (x,y,z)}；faces：每個面的頂點列表。回傳 {頂點: 新位置}。"""
    face_count = {}
    for f in faces:
        for i in set(f):
            face_count[i] = face_count.get(i, 0) + 1
    loops = boundary_loops(faces)
    src = dict(pos)
    new = {}
    for _pass in range(4 if snap is not None else 1):  # 重新取樣→貼表面，重複幾次收斂
        new = _even_boundary(loops, src, face_count)
        if snap is not None:
            new = dict((v, snap(p)) for v, p in new.items())
        src.update(new)
    new = dict((v, src[v]) for v in new)

    nbrs = {}
    for (a, b) in uv_edges_from_faces(faces):
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    cur = dict(pos)
    cur.update(new)
    interior = [v for v in pos if v not in new]
    for it in range(iterations):
        for v in interior:
            nb = nbrs.get(v)
            if nb:
                cur[v] = v_mean([cur[j] for j in nb])
        if snap is not None and (it % snap_every == snap_every - 1 or it == iterations - 1):
            for v in interior:
                cur[v] = snap(cur[v])
    return dict((v, cur[v]) for v in pos)


def even_chains(chains, pos):
    """沿著每一串邊把點平均分布（端點不動）。chains：[(頂點列表, closed)]。"""
    new = {}
    for verts, closed in chains:
        if len(verts) < 3:
            continue
        n = len(verts) if closed else len(verts) - 1
        pts = resample_polyline([pos[v] for v in verts], n, closed)
        if pts:
            for v, p in zip(verts, pts):
                new[v] = p
    return new


def bridge_divisions(chain_a, chain_b, pos):
    """依兩串邊之間的距離和平均邊長，估計中間要加幾段。"""
    def edge_len(ch):
        ls = [v_dist(pos[ch[i]], pos[ch[i + 1]]) for i in range(len(ch) - 1)]
        return sum(ls) / len(ls) if ls else 0.0
    avg = (edge_len(chain_a) + edge_len(chain_b)) * 0.5
    if avg <= 1e-12:
        return 0
    gap = v_dist(v_mean([pos[v] for v in chain_a]), v_mean([pos[v] for v in chain_b]))
    return max(0, int(round(gap / avg)) - 1)


def straighten_uvs(pos):
    """把一串 UV 對齊成一條水平或垂直的直線（依範圍較大的方向）。"""
    if len(pos) < 2:
        return {}
    us = [p[0] for p in pos.values()]
    vs = [p[1] for p in pos.values()]
    if max(us) - min(us) >= max(vs) - min(vs):
        mv = sum(vs) / len(vs)
        return dict((i, (p[0], mv)) for i, p in pos.items())
    mu = sum(us) / len(us)
    return dict((i, (mu, p[1])) for i, p in pos.items())


# ---------------------------------------------------------------------------
# 以下需要 Maya
# ---------------------------------------------------------------------------
def _warn(msg):
    om.MGlobal.displayWarning(u"[RetopoKit] " + msg)
    _notify("message", ("warn", msg))


def _info(msg):
    om.MGlobal.displayInfo(u"[RetopoKit] " + msg)
    _notify("message", ("info", msg))


def _mesh_shape(transform):
    if cmds.nodeType(transform) == "mesh":
        return transform
    shapes = cmds.listRelatives(transform, shapes=True, noIntermediate=True,
                                fullPath=True, type="mesh") or []
    return shapes[0] if shapes else None


def _dag(node):
    sel = om.MSelectionList()
    sel.add(node)
    return sel.getDagPath(0)


class Surface(object):
    """高模：負責射線偵測、找最近點，並快取三角形資料給 Contours 切片用。"""

    def __init__(self, transform):
        shape = _mesh_shape(transform)
        if not shape:
            raise RuntimeError(u"「%s」不是多邊形網格" % transform)
        self.name = transform
        self.dag = _dag(shape)
        self.fn = om.MFnMesh(self.dag)
        self.matrix = self.dag.inclusiveMatrix()
        try:
            self.accel = self.fn.autoUniformGridParams()
        except Exception:
            self.accel = None

        mpts = self.fn.getPoints(om.MSpace.kWorld)
        self.points = [(p.x, p.y, p.z) for p in mpts]
        _, tri_verts = self.fn.getTriangles()
        self.tris = list(tri_verts)
        self.np_pts = None
        self.np_tris = None
        if np is not None:
            self.np_pts = np.array(self.points, dtype=float)
            self.np_tris = np.array(self.tris, dtype=np.int64).reshape(-1, 3)

        bb = cmds.exactWorldBoundingBox(transform)
        self.diag = math.sqrt((bb[3] - bb[0]) ** 2 + (bb[4] - bb[1]) ** 2 + (bb[5] - bb[2]) ** 2) or 1.0

        self._mi = None
        self._mode = None
        self._init_intersector()

    # -- 最近點 ---------------------------------------------------------------
    def _closest_fn(self, p):
        res = self.fn.getClosestPointAndNormal(om.MPoint(p[0], p[1], p[2]), om.MSpace.kWorld)
        q, n = res[0], res[1]
        return (q.x, q.y, q.z), v_norm((n.x, n.y, n.z))

    def _closest_mi(self, mi, mode, p, inv):
        mp = om.MPoint(p[0], p[1], p[2])
        if mode.startswith("local_in"):
            mp = mp * inv
        pom = mi.getClosestPoint(mp)
        fp = pom.point
        fn = pom.normal
        q = om.MPoint(fp.x, fp.y, fp.z)
        n = om.MVector(fn.x, fn.y, fn.z)
        if mode.endswith("local_out"):
            q = q * self.matrix
            n = n * self.matrix
        return (q.x, q.y, q.z), v_norm((n.x, n.y, n.z))

    def _init_intersector(self):
        """MMeshIntersector 比較快，但不同 Maya 版本的座標空間行為要先驗證。"""
        try:
            mi = om.MMeshIntersector()
            mi.create(self.dag.node(), self.matrix)
        except Exception:
            return
        inv = self.matrix.inverse()
        d = self.diag * 0.02
        n = len(self.points)
        tests = []
        for k, off in enumerate(((d, d * 0.5, -d), (-d, d, d * 0.3), (d * 0.2, -d, d))):
            base = self.points[(k * 7919) % n]
            tests.append(v_add(base, off))
        for mode in ("world_in_local_out", "local_in_local_out", "world_in_world_out"):
            try:
                ok = all(v_dist(self._closest_mi(mi, mode, t, inv)[0], self._closest_fn(t)[0])
                         < self.diag * 1e-4 for t in tests)
            except Exception:
                ok = False
            if ok:
                self._mi = mi
                self._mode = mode
                self._inv = inv
                return

    def closest(self, p):
        """回傳 (最近點, 法線)，都是 tuple。"""
        if self._mi is not None:
            try:
                return self._closest_mi(self._mi, self._mode, p, self._inv)
            except Exception:
                pass
        return self._closest_fn(p)

    def snap(self, p):
        return self.closest(p)[0]

    def normal_at(self, p):
        return self.closest(p)[1]

    # -- 射線 -----------------------------------------------------------------
    def raycast(self, src, direction):
        """src, direction：MPoint, MVector（世界座標）。回傳 (命中點 tuple, 距離) 或 None。"""
        s = om.MFloatPoint(src.x, src.y, src.z)
        v = om.MFloatVector(direction.x, direction.y, direction.z)
        res = None
        if self.accel is not None:
            try:
                res = self.fn.closestIntersection(s, v, om.MSpace.kWorld, 1e9, False,
                                                  accelParams=self.accel)
            except TypeError:
                res = None
        if res is None:
            res = self.fn.closestIntersection(s, v, om.MSpace.kWorld, 1e9, False)
        if not res:
            return None
        hp, param, face = res[0], res[1], res[2]
        if face is None or face < 0:
            return None
        return (hp.x, hp.y, hp.z), param


class _State(object):
    def __init__(self):
        self.surface = None
        self.retopo = None
        self.retopo_name = DEFAULT_RETOPO_NAME
        self.last_ring = None
        self.last_closed = False
        self.view = None
        self.press_xy = None
        self.stroke = []
        self.checker_restore = {}


STATE = _State()


# -- 介面通知 -----------------------------------------------------------------
_LISTENERS = []


def _notify(kind, payload=None):
    """通知介面更新（kind：'status'、'message'、'settings'、'uv'）。"""
    for fn in list(_LISTENERS):
        try:
            fn(kind, payload)
        except Exception:
            pass


# -- 狀態檢查 ------------------------------------------------------------------
def _require_surface():
    s = STATE.surface
    if s is None or not cmds.objExists(s.name):
        _warn(u"請先選高模，按「設為高模」")
        return None
    return s


def _retopo_exists():
    r = STATE.retopo
    return bool(r) and cmds.objExists(r)


def _require_retopo():
    if not _retopo_exists():
        _warn(u"還沒有拓樸網格。先用 Contours 或 PolyStrips 畫幾筆，或選一個網格按「用選取的」")
        return None
    return STATE.retopo


def _unique_name(base):
    if not cmds.objExists(base):
        return base
    i = 1
    while cmds.objExists("%s%d" % (base, i)):
        i += 1
    return "%s%d" % (base, i)


def _merge_dist():
    s = STATE.surface
    tiny = (s.diag * 1e-6) if s else 1e-6
    return max(float(SETTINGS["merge"]), tiny)


# -- 材質與顯示 ----------------------------------------------------------------
def _ensure_material():
    if not cmds.objExists(MAT_NAME):
        m = cmds.shadingNode("lambert", asShader=True, name=MAT_NAME)
        cmds.setAttr(m + ".color", 0.25, 0.6, 1.0, type="double3")
        cmds.setAttr(m + ".transparency", 0.35, 0.35, 0.35, type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=MAT_NAME + "SG")
        cmds.connectAttr(m + ".outColor", sg + ".surfaceShader", force=True)
    sgs = cmds.listConnections(MAT_NAME + ".outColor", type="shadingEngine") or []
    return sgs[0] if sgs else "initialShadingGroup"


def _undo_off():
    cmds.undoInfo(stateWithoutFlush=False)


def _undo_on():
    cmds.undoInfo(stateWithoutFlush=True)


def _delete_quiet(node):
    if cmds.objExists(node):
        _undo_off()
        try:
            cmds.delete(node)
        finally:
            _undo_on()


def _draw_preview_curve(name, pts, closed=False):
    _undo_off()
    try:
        if cmds.objExists(name):
            cmds.delete(name)
        if len(pts) >= 2:
            p = list(pts) + ([pts[0]] if closed else [])
            crv = cmds.curve(degree=1, point=p, name=name)
            shape = (cmds.listRelatives(crv, shapes=True) or [None])[0]
            if shape:
                cmds.setAttr(shape + ".overrideEnabled", 1)
                cmds.setAttr(shape + ".overrideColor", 17)  # 黃色
                cmds.setAttr(shape + ".lineWidth", 2)
    finally:
        _undo_on()


# -- 把新的面加進拓樸網格 ------------------------------------------------------
def _unite(objs, name):
    if len(objs) == 1:
        res = objs[0]
    else:
        res = cmds.polyUnite(objs, constructionHistory=True, mergeUVSets=1)[0]
        cmds.delete(res, constructionHistory=True)
        for o in objs:
            if cmds.objExists(o):
                cmds.delete(o)
    if res.split("|")[-1] != name:
        res = cmds.rename(res, name if not cmds.objExists(name) else _unique_name(name))
    return res


def add_faces_to_retopo(faces):
    """faces：每個面是座標點列表。會和現有拓樸網格合併、焊接重疊點。"""
    if not faces:
        return
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_add")
    try:
        pieces = []
        for f in faces:
            pieces.append(cmds.polyCreateFacet(point=[tuple(p) for p in f],
                                               constructionHistory=False)[0])
        objs = list(pieces)
        if _retopo_exists():
            name = STATE.retopo.split("|")[-1]
            objs.insert(0, STATE.retopo)
        else:
            name = _unique_name(STATE.retopo_name or DEFAULT_RETOPO_NAME)
        res = _unite(objs, name)
        cmds.polyMergeVertex(res + ".vtx[*]", distance=_merge_dist(), constructionHistory=False)
        cmds.sets(res, edit=True, forceElement=_ensure_material())
        STATE.retopo = res
        STATE.retopo_name = res
        cmds.select(clear=True)
        _notify("status")
    finally:
        cmds.undoInfo(closeChunk=True)


# -- 螢幕 <-> 世界 -------------------------------------------------------------
def screen_ray(view, x, y):
    p = om.MPoint()
    v = om.MVector()
    view.viewToWorld(int(x), int(y), p, v)
    v.normalize()
    return p, v


def world_to_view(view, p):
    res = view.worldToView(om.MPoint(p[0], p[1], p[2]))
    return res[0], res[1]


# ---------------------------------------------------------------------------
# Contours 工具
# ---------------------------------------------------------------------------
def compute_contour(surf, view, x0, y0, x1, y1, n_seg):
    """回傳 (ring 點列表, closed, 錯誤訊息)。"""
    s0, d0 = screen_ray(view, x0, y0)
    s1, d1 = screen_ray(view, x1, y1)

    hit = None
    for t in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9):
        s, d = screen_ray(view, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        hit = surf.raycast(s, d)
        if hit:
            break
    if not hit:
        return None, False, u"畫的線要橫跨過高模"
    center, depth = hit

    # 切平面：包含視線方向和畫的那條線
    n = (s1 - s0) ^ d0
    if n.length() < 1e-12:
        n = d1 ^ d0
    if n.length() < 1e-12:
        return None, False, u"線太短了"
    n.normalize()
    normal = (n.x, n.y, n.z)

    e0 = s0 + d0 * depth
    e1 = s1 + d1 * depth
    stroke_len = e0.distanceTo(e1)
    radius = max(stroke_len * 1.1, surf.diag * 1e-4)

    dx, dy = x1 - x0, y1 - y0
    l2 = float(dx * dx + dy * dy)

    def keep(p):
        sx, sy = world_to_view(view, p)
        u = ((sx - x0) * dx + (sy - y0) * dy) / l2
        return -0.02 <= u <= 1.02

    chains = slice_mesh(surf.points, surf.tris, center, normal, radius,
                        surf.np_pts, surf.np_tris, keep_fn=keep)
    best = pick_chain(chains, center, radius)
    if not best:
        return None, False, u"這條線沒切到東西，試著畫長一點、整條橫跨過去"
    pts, closed = best
    ring = resample_polyline(pts, n_seg, closed)
    if not ring:
        return None, False, u"切出來的形狀太小"
    ring = [surf.snap(p) for p in ring]
    return ring, closed, None


def _contour_press():
    STATE.view = omui.M3dView.active3dView()
    x, y, _ = cmds.draggerContext(CTX_CONTOUR, q=True, anchorPoint=True)
    STATE.press_xy = (x, y)


def _contour_drag():
    if STATE.press_xy is None or STATE.view is None:
        return
    x, y, _ = cmds.draggerContext(CTX_CONTOUR, q=True, dragPoint=True)
    x0, y0 = STATE.press_xy
    # 在攝影機前方畫一條預覽線
    s0, d0 = screen_ray(STATE.view, x0, y0)
    s1, d1 = screen_ray(STATE.view, x, y)
    depth = STATE.surface.diag * 0.05 if STATE.surface else 1.0
    a = s0 + d0 * depth
    b = s1 + d1 * depth
    _draw_preview_curve(PREVIEW_STRIP, [(a.x, a.y, a.z), (b.x, b.y, b.z)])


def _contour_release():
    _delete_quiet(PREVIEW_STRIP)
    surf = _require_surface()
    if not surf or STATE.press_xy is None:
        return
    x1, y1, _ = cmds.draggerContext(CTX_CONTOUR, q=True, dragPoint=True)
    x0, y0 = STATE.press_xy
    STATE.press_xy = None
    if math.hypot(x1 - x0, y1 - y0) < 6:
        return
    n = max(3, int(SETTINGS["segments"]))
    ring, closed, err = compute_contour(surf, STATE.view, x0, y0, x1, y1, n)
    if err:
        _warn(err)
        return
    prev = STATE.last_ring
    if prev is not None and len(prev) == len(ring) and STATE.last_closed == closed:
        ring = align_ring(prev, ring, closed)
        faces = orient_faces(ring_bridge_faces(prev, ring, closed), surf.normal_at)
        add_faces_to_retopo(faces)
    elif prev is not None:
        _warn(u"段數或開合跟上一圈不同，這圈當作新的一串的起點")
    else:
        _info(u"第一圈已記下（黃線），再畫下一圈就會接成面")
    STATE.last_ring = ring
    STATE.last_closed = closed
    _draw_preview_curve(PREVIEW_CONTOUR, ring, closed)


def contour_tool(*_):
    if not _require_surface():
        return
    if cmds.draggerContext(CTX_CONTOUR, exists=True):
        cmds.deleteUI(CTX_CONTOUR)
    cmds.draggerContext(CTX_CONTOUR, pressCommand=_contour_press, dragCommand=_contour_drag,
                        releaseCommand=_contour_release, space="screen",
                        cursor="crossHair", undoMode="step")
    cmds.setToolTo(CTX_CONTOUR)
    _info(u"Contours：在手腳等圓柱部位上「橫畫」一條線（要整條跨過去）。按 Q 結束。")


def new_contour_chain(*_):
    STATE.last_ring = None
    _delete_quiet(PREVIEW_CONTOUR)
    _info(u"下一圈會當作新的一串的開頭")


# ---------------------------------------------------------------------------
# PolyStrips 工具
# ---------------------------------------------------------------------------
def _strip_sample(x, y):
    surf = STATE.surface
    s, d = screen_ray(STATE.view, x, y)
    hit = surf.raycast(s, d)
    if not hit:
        return
    p = hit[0]
    step = surf.diag * 0.002
    if not STATE.stroke or v_dist(STATE.stroke[-1], p) > step:
        STATE.stroke.append(p)


def _strip_press():
    if not _require_surface():
        return
    STATE.view = omui.M3dView.active3dView()
    STATE.stroke = []
    x, y, _ = cmds.draggerContext(CTX_STRIP, q=True, anchorPoint=True)
    _strip_sample(x, y)


def _strip_drag():
    if STATE.surface is None or STATE.view is None:
        return
    x, y, _ = cmds.draggerContext(CTX_STRIP, q=True, dragPoint=True)
    before = len(STATE.stroke)
    _strip_sample(x, y)
    if len(STATE.stroke) != before and len(STATE.stroke) % 3 == 0:
        _draw_preview_curve(PREVIEW_STRIP, STATE.stroke)


def _strip_release():
    _delete_quiet(PREVIEW_STRIP)
    surf = _require_surface()
    if not surf:
        return
    stroke = STATE.stroke
    STATE.stroke = []
    width = float(SETTINGS["strip_width"])
    if len(stroke) < 2:
        return
    samples = resample_by_spacing(stroke, width)
    if not samples or len(samples) < 2:
        _warn(u"線太短，至少要比帶狀寬度長")
        return
    snapped = [surf.closest(p) for p in samples]
    pts = [s[0] for s in snapped]
    nrm = [s[1] for s in snapped]
    faces = build_strip_faces(pts, nrm, width, snap=surf.snap)
    add_faces_to_retopo(orient_faces(faces, surf.normal_at))


def strip_tool(*_):
    if not _require_surface():
        return
    if cmds.draggerContext(CTX_STRIP, exists=True):
        cmds.deleteUI(CTX_STRIP)
    cmds.draggerContext(CTX_STRIP, pressCommand=_strip_press, dragCommand=_strip_drag,
                        releaseCommand=_strip_release, space="screen",
                        cursor="crossHair", undoMode="step")
    cmds.setToolTo(CTX_STRIP)
    _info(u"PolyStrips：沿著表面拖曳畫一筆，放開就生成四邊面帶。按 Q 結束。")


# ---------------------------------------------------------------------------
# 整理工具
# ---------------------------------------------------------------------------
_IDX_RE = re.compile(r"\[(\d+)\]$")


def _selected_vertex_ids(mesh):
    shapes = set(s.split("|")[-1] for s in (cmds.listRelatives(mesh, shapes=True) or []))
    shapes.add(mesh.split("|")[-1])
    comps = [s for s in (cmds.ls(selection=True) or [])
             if "." in s and s.split(".")[0].split("|")[-1] in shapes]
    if not comps:
        return None
    vtx = cmds.ls(cmds.polyListComponentConversion(comps, toVertex=True) or [], flatten=True)
    ids = []
    for v in vtx:
        m = _IDX_RE.search(v)
        if m:
            ids.append(int(m.group(1)))
    return ids or None


def _read_retopo(mesh):
    dag = _dag(_mesh_shape(mesh))
    fn = om.MFnMesh(dag)
    pos = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
    nbrs = [[] for _ in pos]
    border = [False] * len(pos)
    it = om.MItMeshVertex(dag)
    while not it.isDone():
        i = it.index()
        nbrs[i] = list(it.getConnectedVertices())
        border[i] = it.onBoundary()
        it.next()
    return pos, nbrs, border


def _write_vertices(mesh, new_pos, chunk):
    if not new_pos:
        return
    cmds.undoInfo(openChunk=True, chunkName=chunk)
    try:
        for i, p in new_pos.items():
            cmds.xform("%s.vtx[%d]" % (mesh, i), worldSpace=True, translation=p)
    finally:
        cmds.undoInfo(closeChunk=True)


def relax(*_):
    surf = _require_surface()
    mesh = _require_retopo()
    if not surf or not mesh:
        return
    pos, nbrs, border = _read_retopo(mesh)
    ids = _selected_vertex_ids(mesh) or list(range(len(pos)))
    fixed = set(i for i in ids if border[i]) if SETTINGS["keep_border"] else set()
    new = relax_positions(pos, nbrs, ids, fixed,
                          int(SETTINGS["relax_iter"]), float(SETTINGS["relax_strength"]),
                          snap=surf.snap)
    _write_vertices(mesh, new, "retopoKit_relax")
    _info(u"已鬆弛 %d 個點" % len(new))


def snap_all(*_):
    surf = _require_surface()
    mesh = _require_retopo()
    if not surf or not mesh:
        return
    pos, _, _ = _read_retopo(mesh)
    ids = _selected_vertex_ids(mesh) or list(range(len(pos)))
    new = dict((i, surf.snap(pos[i])) for i in ids)
    _write_vertices(mesh, new, "retopoKit_snap")
    _info(u"已把 %d 個點貼回表面" % len(new))


def merge_verts(*_):
    mesh = _require_retopo()
    if not mesh:
        return
    before = cmds.polyEvaluate(mesh, vertex=True)
    cmds.polyMergeVertex(mesh + ".vtx[*]", distance=_merge_dist(), constructionHistory=False)
    after = cmds.polyEvaluate(mesh, vertex=True)
    _info(u"合併了 %d 個點" % (before - after))


def mirror_x(*_):
    mesh = _require_retopo()
    if not mesh:
        return
    center_tol = float(SETTINGS["center_tol"])
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_mirror")
    try:
        cmds.makeIdentity(mesh, apply=True, translate=True, rotate=True, scale=True)
        flat = cmds.xform(mesh + ".vtx[*]", q=True, worldSpace=True, translation=True)
        for i in range(len(flat) // 3):
            x, y, z = flat[i * 3:i * 3 + 3]
            if abs(x) < center_tol:
                cmds.xform("%s.vtx[%d]" % (mesh, i), worldSpace=True, translation=(0.0, y, z))
        name = mesh.split("|")[-1]
        dup = cmds.duplicate(mesh)[0]
        cmds.xform(dup, worldSpace=True, pivots=(0, 0, 0))
        cmds.setAttr(dup + ".scaleX", -1)
        cmds.makeIdentity(dup, apply=True, translate=True, rotate=True, scale=True)
        cmds.polyNormal(dup, normalMode=0, userNormalMode=0, constructionHistory=False)
        res = _unite([mesh, dup], name)
        cmds.polyMergeVertex(res + ".vtx[*]", distance=_merge_dist(), constructionHistory=False)
        cmds.sets(res, edit=True, forceElement=_ensure_material())
        STATE.retopo = res
        _notify("status")
    finally:
        cmds.undoInfo(closeChunk=True)
    _info(u"已鏡像到 X 軸另一側")


def _selected_edge_ids(mesh):
    shapes = set(x.split("|")[-1] for x in (cmds.listRelatives(mesh, shapes=True) or []))
    shapes.add(mesh.split("|")[-1])
    edges = [e for e in (cmds.filterExpand(selectionMask=32, expand=True) or [])
             if e.split(".")[0].split("|")[-1] in shapes]
    out = []
    for e in edges:
        m = _IDX_RE.search(e)
        if m:
            out.append(int(m.group(1)))
    return out


def _selected_face_ids(mesh):
    shapes = set(x.split("|")[-1] for x in (cmds.listRelatives(mesh, shapes=True) or []))
    shapes.add(mesh.split("|")[-1])
    faces = [f for f in (cmds.filterExpand(selectionMask=34, expand=True) or [])
             if f.split(".")[0].split("|")[-1] in shapes]
    out = []
    for f in faces:
        m = _IDX_RE.search(f)
        if m:
            out.append(int(m.group(1)))
    return out


def bridge(*_):
    """接橋：選兩串邊（例如兩條帶子相對的邊），中間自動補四邊面並貼回表面。"""
    surf = _require_surface()
    mesh = _require_retopo()
    if not surf or not mesh:
        return
    eids = _selected_edge_ids(mesh)
    if not eids:
        _warn(u"切到「邊」模式，選兩串要接起來的邊（兩邊的邊數要一樣）")
        return
    fn = om.MFnMesh(_dag(_mesh_shape(mesh)))
    pairs = [tuple(fn.getEdgeVertices(e)) for e in eids]
    chains = [c for c, closed in chain_segments(pairs)]
    if len(chains) != 2:
        _warn(u"要剛好選兩串邊，現在是 %d 串" % len(chains))
        return
    if len(chains[0]) != len(chains[1]):
        _warn(u"兩串邊的點數不一樣（%d 和 %d），接不起來" % (len(chains[0]), len(chains[1])))
        return
    pos = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
    div = int(SETTINGS["bridge_div"]) or bridge_divisions(chains[0], chains[1], pos)
    before = cmds.polyEvaluate(mesh, vertex=True)
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_bridge")
    try:
        edges = ["%s.e[%d]" % (mesh, e) for e in eids]
        cmds.polyBridgeEdge(edges, divisions=div, constructionHistory=False)
        after = cmds.polyEvaluate(mesh, vertex=True)
        new_ids = list(range(before, after))
        if new_ids:
            pos2, nbrs, _ = _read_retopo(mesh)
            moved = relax_positions(pos2, nbrs, new_ids, set(), 10, 0.5, snap=surf.snap)
            for i in new_ids:
                if i not in moved:
                    moved[i] = surf.snap(pos2[i])
            for i, p in moved.items():
                cmds.xform("%s.vtx[%d]" % (mesh, i), worldSpace=True, translation=p)
        cmds.polyMergeVertex(mesh + ".vtx[*]", distance=_merge_dist(), constructionHistory=False)
    except Exception as e:
        _warn(u"接橋失敗：%s" % e)
        return
    finally:
        cmds.undoInfo(closeChunk=True)
    cmds.select(clear=True)
    _notify("status")
    _info(u"已接橋，中間加了 %d 段" % div)


def spread(*_):
    """平均間距：選面就整塊平均；選邊就沿著那幾串邊平均。"""
    surf = _require_surface()
    mesh = _require_retopo()
    if not surf or not mesh:
        return
    fn = om.MFnMesh(_dag(_mesh_shape(mesh)))
    pos = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
    fids = _selected_face_ids(mesh)
    if fids:
        faces = [list(fn.getPolygonVertices(f)) for f in fids]
        verts = set(v for f in faces for v in f)
        new = even_patch(dict((v, pos[v]) for v in verts), faces, snap=surf.snap)
        what = u"%d 個面" % len(fids)
    else:
        eids = _selected_edge_ids(mesh)
        if not eids:
            _warn(u"先選一塊面（整塊平均），或選幾串邊（沿著邊平均）")
            return
        pairs = [tuple(fn.getEdgeVertices(e)) for e in eids]
        chains = chain_segments(pairs)
        new = even_chains(chains, pos)
        new = dict((v, surf.snap(p)) for v, p in new.items())
        what = u"%d 串邊" % len(chains)
    _write_vertices(mesh, new, "retopoKit_spread")
    _info(u"已平均 %s 的間距" % what)


def quad_draw(*_):
    surf = _require_surface()
    if not surf:
        return
    cmds.makeLive(surf.name)
    if _retopo_exists():
        cmds.select(STATE.retopo, replace=True)
    else:
        cmds.select(clear=True)
        _warn(u"沒有拓樸網格，Quad Draw 會建一個新的；畫完記得選它按「用選取的」")
    try:
        mel.eval("dR_quadDrawTool")
    except Exception:
        _warn(u"開不了 Quad Draw，請從 Modeling Toolkit 手動開啟")


def end_live(*_):
    cmds.makeLive(none=True)


def toggle_xray(value):
    s = STATE.surface
    if s and cmds.objExists(s.name):
        cmds.displaySurface(s.name, xRay=bool(value))


def toggle_wire(value):
    for p in cmds.getPanel(type="modelPanel") or []:
        try:
            cmds.modelEditor(p, edit=True, wireframeOnShaded=bool(value))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 設定高模／拓樸網格
# ---------------------------------------------------------------------------
def _selected_mesh_transform():
    for s in cmds.ls(selection=True, objectsOnly=True) or []:
        node = s
        if cmds.nodeType(node) == "mesh":
            node = (cmds.listRelatives(node, parent=True) or [node])[0]
        if _mesh_shape(node):
            return node
    return None


def set_target(*_):
    node = _selected_mesh_transform()
    if not node:
        _warn(u"請先選取高模")
        return
    if _retopo_exists() and node == STATE.retopo:
        _warn(u"這個是拓樸網格，不能同時當高模")
        return
    cmds.waitCursor(state=True)
    try:
        STATE.surface = Surface(node)
    except Exception as e:
        _warn(u"讀取高模失敗：%s" % e)
        return
    finally:
        cmds.waitCursor(state=False)
    STATE.last_ring = None
    d = STATE.surface.diag
    SETTINGS["strip_width"] = round(d * 0.03, 5)
    SETTINGS["merge"] = round(d * 0.002, 6)
    SETTINGS["center_tol"] = round(d * 0.005, 6)
    _notify("settings")
    _notify("status")
    speed = u"（numpy 加速）" if np is not None else u"（沒有 numpy，Contours 會慢一點）"
    _info(u"高模：%s，%d 個三角形 %s" % (node, len(STATE.surface.tris) // 3, speed))


def reload_target(*_):
    if STATE.surface and cmds.objExists(STATE.surface.name):
        cmds.select(STATE.surface.name, replace=True)
        set_target()


def set_retopo(*_):
    node = _selected_mesh_transform()
    if not node:
        _warn(u"請先選取要當拓樸的網格")
        return
    if STATE.surface and node == STATE.surface.name:
        _warn(u"這個是高模，不能同時當拓樸網格")
        return
    STATE.retopo = node
    STATE.retopo_name = node
    _notify("status")
    cmds.sets(node, edit=True, forceElement=_ensure_material())


def new_retopo(*_):
    STATE.retopo = None
    STATE.retopo_name = _unique_name(DEFAULT_RETOPO_NAME)
    STATE.last_ring = None
    _notify("status")


# ---------------------------------------------------------------------------
# 自動更新
# ---------------------------------------------------------------------------
def parse_version(text):
    nums = re.findall(r"\d+", str(text))
    return tuple(int(n) for n in nums[:4]) or (0,)


def _fetch(url, timeout=8):
    import time
    try:
        from urllib.request import urlopen, Request
    except ImportError:  # Python 2
        from urllib2 import urlopen, Request
    sep = "&" if "?" in url else "?"
    req = Request(url + sep + "t=%d" % int(time.time()),
                  headers={"User-Agent": "RetopoKit-Updater", "Cache-Control": "no-cache"})
    return urlopen(req, timeout=timeout).read()


def _auto_check_enabled():
    if not cmds.optionVar(exists=UPDATE_OPTVAR):
        return True
    return bool(cmds.optionVar(q=UPDATE_OPTVAR))


def _set_auto_check(value):
    cmds.optionVar(intValue=(UPDATE_OPTVAR, 1 if value else 0))


def _install_update(remote_version, notes):
    """下載新版 retopokit.py，驗證後取代目前的檔案，再重新開啟視窗。"""
    import os
    import shutil
    try:
        code = _fetch(UPDATE_BASE + "retopokit.py", timeout=20).decode("utf-8")
        compile(code, "retopokit.py", "exec")  # 語法有錯就不裝
        m = re.search(r'__version__\s*=\s*"([^"]+)"', code)
        if not m or parse_version(m.group(1)) < parse_version(remote_version):
            raise RuntimeError(u"下載到的檔案版本不對，可能 GitHub 還在更新，幾分鐘後再試")
    except Exception as e:
        cmds.confirmDialog(title=u"RetopoKit 更新失敗", message=u"下載失敗：%s" % e, button=["OK"])
        return
    path = os.path.abspath(__file__)
    if path.endswith((".pyc", ".pyo")):
        path = path[:-1]
    try:
        shutil.copy2(path, path + ".bak")  # 留一份舊版備份
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
    except Exception as e:
        cmds.confirmDialog(title=u"RetopoKit 更新失敗", message=u"寫入檔案失敗：%s" % e, button=["OK"])
        return
    _info(u"已更新到 v%s（舊版備份在 %s.bak）" % (remote_version, path))
    cmds.evalDeferred("import importlib, retopokit\nimportlib.reload(retopokit)\nretopokit.show(check_update=False)")


def _on_update_info(info, silent):
    if info is None:
        if not silent:
            cmds.confirmDialog(title=u"RetopoKit", message=u"連不到更新伺服器，請檢查網路", button=["OK"])
        return
    remote = info.get("version", "0")
    notes = info.get("notes", "")
    if parse_version(remote) <= parse_version(__version__):
        if not silent:
            cmds.confirmDialog(title=u"RetopoKit", message=u"已經是最新版 v%s" % __version__, button=["OK"])
        return
    msg = u"有新版本 v%s（目前 v%s）\n\n%s\n\n要現在更新嗎？" % (remote, __version__, notes)
    ans = cmds.confirmDialog(title=u"RetopoKit 有新版本", message=msg,
                             button=[u"更新", u"之後再說"], defaultButton=u"更新",
                             cancelButton=u"之後再說", dismissString=u"之後再說")
    if ans == u"更新":
        _install_update(remote, notes)


def check_for_updates(silent=False, *_):
    """在背景查 version.json，不會卡住 Maya；有新版才跳視窗。"""
    import json
    import threading
    import maya.utils

    def worker():
        try:
            info = json.loads(_fetch(UPDATE_BASE + "version.json").decode("utf-8"))
        except Exception:
            info = None
        maya.utils.executeDeferred(_on_update_info, info, silent)

    t = threading.Thread(target=worker)
    t.daemon = True
    t.start()


# ---------------------------------------------------------------------------
# 拆 UV
# ---------------------------------------------------------------------------
def _ensure_unfold3d():
    try:
        if not cmds.pluginInfo("Unfold3D", q=True, loaded=True):
            cmds.loadPlugin("Unfold3D", quiet=True)
        return True
    except Exception:
        _warn(u"載入不了 Unfold3D 外掛（Maya 內建的 UV 展開工具），請到 Plug-in Manager 勾選 Unfold3D")
        return False


def uv_targets(quiet=False):
    """拆 UV 的對象：選取的網格；沒選就用拓樸網格。"""
    objs = []
    for s in cmds.ls(selection=True, objectsOnly=True) or []:
        node = s
        if cmds.nodeType(node) == "mesh":
            node = (cmds.listRelatives(node, parent=True) or [node])[0]
        if _mesh_shape(node) and node not in objs:
            objs.append(node)
    if not objs and _retopo_exists():
        objs = [STATE.retopo]
    if not objs and not quiet:
        _warn(u"請先選一個網格（沒選的話會用拓樸網格）")
    return objs


def _has_uvs(obj):
    try:
        return (cmds.polyEvaluate(obj, uvcoord=True) or 0) > 0
    except Exception:
        return False


def _selected_edges():
    return cmds.filterExpand(selectionMask=32, expand=True) or []


def _uv_chunk(name, func):
    """包一層 undo，跑完通知預覽更新。"""
    cmds.undoInfo(openChunk=True, chunkName=name)
    try:
        return func()
    except Exception as e:
        _warn(u"執行失敗：%s" % e)
    finally:
        cmds.undoInfo(closeChunk=True)
        _notify("uv")


def _run_u3d(cmd, obj, **flags):
    """先用 Python 呼叫，失敗再用 MEL（不同 Maya 版本的旗標寫法略有差異）。"""
    try:
        return getattr(cmds, cmd)(obj, **flags)
    except Exception:
        parts = []
        for k, v in flags.items():
            if isinstance(v, (list, tuple)):
                parts.append("-%s %s" % (k, " ".join(str(x) for x in v)))
            else:
                parts.append("-%s %s" % (k, v))
        return mel.eval('%s %s "%s";' % (cmd, " ".join(parts), obj))


def uv_reset(*_):
    objs = uv_targets()
    if not objs:
        return

    def go():
        for o in objs:
            cmds.polyPlanarProjection(o + ".f[*]", mapDirection="b", constructionHistory=False)
        _info(u"已重設成平面投影（%d 個物件）" % len(objs))
    _uv_chunk("retopoKit_uvReset", go)


def uv_auto_seams(*_):
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return

    def go():
        for o in objs:
            if not _has_uvs(o):
                cmds.polyPlanarProjection(o + ".f[*]", mapDirection="b", constructionHistory=False)
            _run_u3d("u3dAutoSeam", o, s=float(SETTINGS["uv_seam_split"]), p=1)
        _info(u"已自動切縫，接著按「展開」")
    _uv_chunk("retopoKit_autoSeam", go)


def uv_cut(*_):
    edges = _selected_edges()
    if not edges:
        _warn(u"先切到「邊」模式，選要切開的邊")
        return
    _uv_chunk("retopoKit_cut", lambda: (cmds.polyMapCut(edges, constructionHistory=False),
                                         _info(u"已沿 %d 條邊切開" % len(edges))))


def uv_sew(*_):
    edges = _selected_edges()
    if not edges:
        _warn(u"先切到「邊」模式，選要縫合的邊")
        return
    _uv_chunk("retopoKit_sew", lambda: (cmds.polyMapSew(edges, constructionHistory=False),
                                         _info(u"已縫合 %d 條邊" % len(edges))))


def uv_unfold(*_):
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return
    res = int(SETTINGS["uv_res"])

    def go():
        for o in objs:
            if not _has_uvs(o):
                cmds.polyPlanarProjection(o + ".f[*]", mapDirection="b", constructionHistory=False)
            _run_u3d("u3dUnfold", o, ite=1, p=0, bi=1, tf=1, ms=res, rs=2)
        _info(u"已展開，接著按「排版」")
    _uv_chunk("retopoKit_unfold", go)


def uv_optimize(*_):
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return
    res = int(SETTINGS["uv_res"])

    def go():
        for o in objs:
            _run_u3d("u3dOptimize", o, ite=10, pow=1, sa=1, bi=0, tf=1, ms=res, rs=2)
        _info(u"已放鬆，減少拉伸")
    _uv_chunk("retopoKit_optimize", go)


def uv_layout(*_):
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return
    res = int(SETTINGS["uv_res"])
    pad = float(SETTINGS["uv_pad_px"]) / float(res)

    def go():
        for o in objs:
            _run_u3d("u3dLayout", o, res=max(256, res // 4), scl=1, spc=pad, mar=pad * 0.5,
                     box=(0, 1, 0, 1))
        _info(u"已排進 0～1 範圍，島間距 %d px（以 %d 貼圖計）" % (SETTINGS["uv_pad_px"], res))
    _uv_chunk("retopoKit_layout", go)


def uv_auto(*_):
    """一鍵：自動切縫 → 展開 → 排版。"""
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return
    res = int(SETTINGS["uv_res"])
    pad = float(SETTINGS["uv_pad_px"]) / float(res)

    def go():
        cmds.waitCursor(state=True)
        try:
            for o in objs:
                if not _has_uvs(o):
                    cmds.polyPlanarProjection(o + ".f[*]", mapDirection="b", constructionHistory=False)
                _run_u3d("u3dAutoSeam", o, s=float(SETTINGS["uv_seam_split"]), p=1)
                _run_u3d("u3dUnfold", o, ite=1, p=0, bi=1, tf=1, ms=res, rs=2)
                _run_u3d("u3dLayout", o, res=max(256, res // 4), scl=1, spc=pad, mar=pad * 0.5,
                         box=(0, 1, 0, 1))
        finally:
            cmds.waitCursor(state=False)
        _info(u"自動拆 UV 完成。打開棋盤格檢查拉伸，接縫位置不滿意就手動切開或縫合再展開一次")
    _uv_chunk("retopoKit_autoUV", go)


def _checker_sg():
    if not cmds.objExists(CHECKER_MAT):
        m = cmds.shadingNode("lambert", asShader=True, name=CHECKER_MAT)
        chk = cmds.shadingNode("checker", asTexture=True, name=CHECKER_MAT + "_tex")
        p2d = cmds.shadingNode("place2dTexture", asUtility=True, name=CHECKER_MAT + "_p2d")
        cmds.connectAttr(p2d + ".outUV", chk + ".uvCoord", force=True)
        cmds.connectAttr(p2d + ".outUvFilterSize", chk + ".uvFilterSize", force=True)
        cmds.setAttr(chk + ".color1", 0.85, 0.85, 0.85, type="double3")
        cmds.setAttr(chk + ".color2", 0.25, 0.25, 0.25, type="double3")
        cmds.connectAttr(chk + ".outColor", m + ".color", force=True)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=CHECKER_MAT + "SG")
        cmds.connectAttr(m + ".outColor", sg + ".surfaceShader", force=True)
    rep = SETTINGS["checker_repeat"]
    p2d = CHECKER_MAT + "_p2d"
    if cmds.objExists(p2d):
        cmds.setAttr(p2d + ".repeatU", rep)
        cmds.setAttr(p2d + ".repeatV", rep)
    sgs = cmds.listConnections(CHECKER_MAT + ".outColor", type="shadingEngine") or []
    return sgs[0] if sgs else None


def uv_checker(on):
    objs = uv_targets()
    if not objs:
        return
    _undo_off()
    try:
        if on:
            sg = _checker_sg()
            for o in objs:
                shape = _mesh_shape(o)
                if o not in STATE.checker_restore:
                    STATE.checker_restore[o] = [s for s in (cmds.listConnections(shape, type="shadingEngine") or [])
                                                if s != sg]
                cmds.sets(o, edit=True, forceElement=sg)
            for p in cmds.getPanel(type="modelPanel") or []:
                try:
                    cmds.modelEditor(p, edit=True, displayTextures=True)
                except Exception:
                    pass
        else:
            for o in objs:
                old = STATE.checker_restore.pop(o, None) or ["initialShadingGroup"]
                if cmds.objExists(o):
                    cmds.sets(o, edit=True, forceElement=old[0])
    finally:
        _undo_on()


def uv_checker_repeat(value):
    SETTINGS["checker_repeat"] = int(value)
    p2d = CHECKER_MAT + "_p2d"
    if cmds.objExists(p2d):
        _undo_off()
        try:
            cmds.setAttr(p2d + ".repeatU", int(value))
            cmds.setAttr(p2d + ".repeatV", int(value))
        finally:
            _undo_on()


def uv_show_seams(on):
    objs = uv_targets(quiet=True)
    for o in objs:
        try:
            cmds.polyOptions(o, displayMapBorder=bool(on))
        except Exception:
            pass
    try:
        cmds.polyOptions(sizeBorder=4 if on else 1)
    except Exception:
        pass


def uv_editor(*_):
    try:
        mel.eval("TextureViewWindow")
    except Exception:
        _warn(u"開不了 UV Editor，請從 Windows > Modeling Editors > UV Editor 開啟")


def _uv_shell_data(obj):
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    us, vs = fn.getUVs()
    counts, ids = fn.getAssignedUVs()
    _, shell_ids = fn.getUvShellsIds()
    faces_by_shell = {}
    k = 0
    for c in counts:
        f = list(ids[k:k + c])
        k += c
        if c >= 3:
            faces_by_shell.setdefault(shell_ids[f[0]], []).append(f)
    return list(us), list(vs), list(shell_ids), faces_by_shell


def _selected_uv_ids(obj):
    shapes = set(x.split("|")[-1] for x in (cmds.listRelatives(obj, shapes=True) or []))
    shapes.add(obj.split("|")[-1])
    comps = [c for c in (cmds.ls(selection=True) or [])
             if "." in c and c.split(".")[0].split("|")[-1] in shapes]
    if not comps:
        return None
    uvs = cmds.ls(cmds.polyListComponentConversion(comps, toUV=True) or [], flatten=True)
    out = []
    for u in uvs:
        m = _IDX_RE.search(u)
        if m:
            out.append(int(m.group(1)))
    return out or None


def _set_uvs(obj, new):
    for i, (u, v) in new.items():
        cmds.polyEditUV("%s.map[%d]" % (obj, i), u=u, v=v, relative=False)


def uv_box(*_):
    """方正化：有選 UV／面就整選到的島；沒選就自動找四邊面帶子和格子。"""
    objs = uv_targets()
    if not objs:
        return

    def go():
        done = skipped = 0
        reasons = set()
        for o in objs:
            if not _has_uvs(o):
                continue
            us, vs, shell_ids, faces_by_shell = _uv_shell_data(o)
            sel = _selected_uv_ids(o)
            if sel:
                shells, strict = set(shell_ids[i] for i in sel), False
            else:
                shells, strict = set(faces_by_shell.keys()), True
            for sh in shells:
                faces = faces_by_shell.get(sh)
                if not faces:
                    continue
                uvset = set(i for f in faces for i in f)
                pos = dict((i, (us[i], vs[i])) for i in uvset)
                new, err = box_shell(pos, faces, equal_spacing=SETTINGS["uv_equal"], strict=strict)
                if err:
                    skipped += 1
                    reasons.add(err)
                    continue
                _set_uvs(o, new)
                done += 1
        if done:
            msg = u"已方正化 %d 個 UV 島" % done
            if skipped:
                msg += u"，跳過 %d 個（%s）" % (skipped, u"、".join(sorted(reasons)))
            _info(msg)
        else:
            _warn(u"沒有可以方正化的 UV 島。沒選東西時只會處理四邊面的帶子和格子；"
                  u"要整其他形狀的島，先選它的 UV 或面")
    _uv_chunk("retopoKit_box", go)


def uv_straighten(*_):
    objs = uv_targets()
    if not objs:
        return

    def go():
        n = 0
        for o in objs:
            sel = _selected_uv_ids(o)
            if not sel:
                continue
            us, vs = om.MFnMesh(_dag(_mesh_shape(o))).getUVs()
            new = straighten_uvs(dict((i, (us[i], vs[i])) for i in sel))
            _set_uvs(o, new)
            n += len(new)
        if n:
            _info(u"已把 %d 個 UV 對齊成一條直線" % n)
        else:
            _warn(u"先選一排 UV 或邊（在 UV 編輯器或模型上都可以）")
    _uv_chunk("retopoKit_straighten", go)


def uv_merge_splits(*_):
    objs = uv_targets()
    if not objs:
        return

    def go():
        for o in objs:
            if _has_uvs(o):
                before = cmds.polyEvaluate(o, uvcoord=True)
                cmds.polyMergeUV(o + ".map[*]", distance=0.0001, constructionHistory=False)
                after = cmds.polyEvaluate(o, uvcoord=True)
                _info(u"%s：接回 %d 個重疊的 UV（真正的接縫不會被縫起來）"
                      % (o.split("|")[-1], before - after))
    _uv_chunk("retopoKit_mergeUV", go)


GPACK_URL = "https://giosculpts.gumroad.com/l/gpack"


def gpack_available():
    try:
        import importlib.util
        return importlib.util.find_spec("gpack") is not None
    except Exception:
        return False


def gpack_open(*_):
    try:
        import gpack
    except Exception:
        _warn(u"找不到 G-Pack。到 Gumroad 免費下載後，把 gpack.py 拖進 Maya 安裝")
        return
    for name in ("show", "main", "run", "launch", "ui", "start", "showUI", "create_ui"):
        fn = getattr(gpack, name, None)
        if callable(fn):
            try:
                fn()
                return
            except TypeError:
                continue
    _warn(u"偵測到 G-Pack，但不確定怎麼從這裡打開它，請用工具架上的 G-Pack 按鈕")


def get_uv_data(obj):
    """回傳 (us, vs, 每面 UV 數, UV 索引, 島數) 給預覽畫圖。"""
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    us, vs = fn.getUVs()
    counts, ids = fn.getAssignedUVs()
    try:
        nshells = fn.getUvShellsIds()[0]
    except Exception:
        nshells = None
    return list(us), list(vs), list(counts), list(ids), nshells


def uv_stats(us, vs, counts, ids):
    """UV 佔用率（重疊會重複計算）和超出 0～1 的 UV 數。"""
    area = 0.0
    k = 0
    for c in counts:
        a = 0.0
        for i in range(c):
            p = ids[k + i]
            q = ids[k + (i + 1) % c]
            a += us[p] * vs[q] - us[q] * vs[p]
        area += abs(a) * 0.5
        k += c
    outside = sum(1 for u, v in zip(us, vs) if u < -1e-4 or u > 1.0001 or v < -1e-4 or v > 1.0001)
    return area, outside


# ---------------------------------------------------------------------------
# 圖像化介面（PySide2／PySide6）
# ---------------------------------------------------------------------------
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    try:
        from shiboken6 import wrapInstance
    except ImportError:
        wrapInstance = None
except ImportError:
    try:
        from PySide2 import QtCore, QtGui, QtWidgets
        try:
            from shiboken2 import wrapInstance
        except ImportError:
            wrapInstance = None
    except ImportError:
        QtCore = QtGui = QtWidgets = wrapInstance = None

QT_WINDOW_NAME = "retopoKitQtWindow"

# 顏色：一組中性灰階 + 一個強調色
C_BG = "#323232"
C_SURFACE = "#3b3b3b"
C_RAISED = "#454545"
C_HOVER = "#4d4d4d"
C_LINE = "rgba(255,255,255,0.08)"
C_TEXT = "#e4e4e4"
C_TEXT2 = "#a8a8a8"
C_TEXT3 = "#7c7c7c"
C_ACCENT = "#4fb0a5"
C_ACCENT_DIM = "#3b8a81"
C_WARN = "#d9a05b"

QSS = """
QWidget#rkRoot { background: %(bg)s; }
QWidget { color: %(text)s; font-size: 12px; }
QLabel#rkTitle { font-size: 15px; font-weight: 500; }
QLabel#rkSection { color: %(text2)s; font-size: 12px; font-weight: 500; padding-top: 4px; }
QLabel#rkHint { color: %(text3)s; font-size: 11px; }
QLabel#rkValue { background: %(surface)s; border: 1px solid %(line)s; border-radius: 4px; padding: 4px 8px; }
QLabel#rkStatus { color: %(text2)s; padding: 6px 8px; border-top: 1px solid %(line)s; }
QFrame#rkCard { background: %(surface)s; border: 1px solid %(line)s; border-radius: 6px; }
QPushButton { background: %(raised)s; border: 1px solid %(line)s; border-radius: 4px; padding: 5px 10px; }
QPushButton:hover { background: %(hover)s; }
QPushButton:pressed { background: %(surface)s; }
QPushButton:checked { background: %(accent_dim)s; border-color: %(accent)s; }
QPushButton#rkPrimary { background: %(accent)s; color: #10201e; font-weight: 500; border: none; padding: 9px 12px; font-size: 13px; }
QPushButton#rkPrimary:hover { background: #5cc2b6; }
QToolButton { background: %(raised)s; border: 1px solid %(line)s; border-radius: 4px; padding: 4px 8px; }
QToolButton:hover { background: %(hover)s; }
QToolButton:checked { background: %(accent_dim)s; border-color: %(accent)s; }
QToolButton#rkFold { background: transparent; border: none; color: %(text2)s; padding: 2px 0; }
QTabWidget::pane { border: none; border-top: 1px solid %(line)s; }
QTabBar::tab { background: transparent; color: %(text2)s; padding: 8px 16px; border: none; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: %(text)s; border-bottom: 2px solid %(accent)s; }
QTabBar::tab:hover { color: %(text)s; }
QSpinBox, QDoubleSpinBox, QComboBox { background: %(surface)s; border: 1px solid %(line)s; border-radius: 4px; padding: 3px 6px; min-height: 18px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 16px; border: none; background: transparent; }
QAbstractSpinBox::up-arrow { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-bottom: 5px solid %(text2)s; }
QAbstractSpinBox::down-arrow { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid %(text2)s; }
QComboBox::drop-down { width: 18px; border: none; }
QComboBox::down-arrow { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid %(text2)s; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(line)s; selection-background-color: %(accent_dim)s; }
QSlider::groove:horizontal { height: 4px; background: %(raised)s; border-radius: 2px; }
QSlider::sub-page:horizontal { background: %(accent_dim)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(text)s; width: 12px; margin: -5px 0; border-radius: 6px; }
QCheckBox { spacing: 6px; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
""" % dict(bg=C_BG, surface=C_SURFACE, raised=C_RAISED, hover=C_HOVER, line=C_LINE,
           text=C_TEXT, text2=C_TEXT2, text3=C_TEXT3, accent=C_ACCENT, accent_dim=C_ACCENT_DIM)


def _draw_icon(name, size=28, color=C_TEXT, accent=C_ACCENT):
    """用 QPainter 畫線條圖示（同一粗細、同一風格），不需要外部圖檔。"""
    pm = QtGui.QPixmap(size * 2, size * 2)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size * 2 / 24.0, size * 2 / 24.0)  # 24x24 座標系
    pen = QtGui.QPen(QtGui.QColor(color), 1.5)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    acc = QtGui.QPen(QtGui.QColor(accent), 1.5)
    acc.setCapStyle(QtCore.Qt.RoundCap)
    acc.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    R = QtCore.QRectF
    P = QtCore.QPointF

    def line(x1, y1, x2, y2):
        p.drawLine(P(x1, y1), P(x2, y2))

    def poly(pts, closed=False):
        path = QtGui.QPainterPath(P(*pts[0]))
        for q in pts[1:]:
            path.lineTo(P(*q))
        if closed:
            path.closeSubpath()
        p.drawPath(path)

    if name == "target":
        p.drawEllipse(R(5, 5, 14, 14))
        p.setPen(acc)
        p.drawEllipse(R(10, 10, 4, 4))
        p.setPen(pen)
        line(12, 2, 12, 5); line(12, 19, 12, 22); line(2, 12, 5, 12); line(19, 12, 22, 12)
    elif name == "contour":
        line(7, 3, 7, 21); line(17, 3, 17, 21)
        p.drawArc(R(7, 1, 10, 4), 0, 360 * 16)
        p.setPen(acc)
        for y in (8, 13, 18):
            p.drawEllipse(R(7, y - 2, 10, 4))
    elif name == "strip":
        path = QtGui.QPainterPath(P(3, 16))
        path.cubicTo(P(8, 4), P(14, 22), P(21, 8))
        p.drawPath(path)
        p.setPen(acc)
        path2 = QtGui.QPainterPath(P(3, 11))
        path2.cubicTo(P(8, -1), P(14, 17), P(21, 3))
        p.drawPath(path2)
        for x, y1, y2 in ((6, 9, 13), (10, 9, 14), (14, 10, 15), (18, 6, 11)):
            line(x, y1, x, y2 + 1)
    elif name == "quaddraw":
        for i in (4, 10, 16):
            line(i, 4, i, 16); line(4, i, 16, i)
        p.setPen(acc)
        poly([(14, 20), (20, 14), (22, 16), (16, 22), (13, 23)], True)
    elif name == "relax":
        poly([(3, 15), (6, 9), (9, 17), (12, 7), (15, 16), (18, 10), (21, 14)])
        p.setPen(acc)
        path = QtGui.QPainterPath(P(3, 20))
        path.cubicTo(P(9, 17), P(15, 23), P(21, 19))
        p.drawPath(path)
    elif name == "snap":
        path = QtGui.QPainterPath(P(6, 4))
        path.lineTo(P(6, 12)); path.arcTo(R(6, 6, 12, 12), 180, 180); path.lineTo(P(18, 4))
        p.drawPath(path)
        line(10, 4, 10, 12); line(14, 4, 14, 12)
        p.setPen(acc)
        line(4, 21, 20, 21)
    elif name == "merge":
        p.drawEllipse(R(3, 5, 4, 4)); p.drawEllipse(R(3, 15, 4, 4))
        poly([(7, 7), (12, 12), (7, 17)])
        line(12, 12, 16, 12)
        p.setPen(acc)
        p.setBrush(QtGui.QColor(accent))
        p.drawEllipse(R(16, 10, 5, 4))
    elif name == "mirror":
        p.setPen(QtGui.QPen(QtGui.QColor(color), 1.2, QtCore.Qt.DashLine))
        line(12, 2, 12, 22)
        p.setPen(pen)
        poly([(10, 5), (4, 8), (4, 16), (10, 19)])
        p.setPen(acc)
        poly([(14, 5), (20, 8), (20, 16), (14, 19)])
    elif name == "seam":
        p.drawRect(R(4, 4, 16, 16))
        p.setPen(QtGui.QPen(QtGui.QColor(accent), 1.8, QtCore.Qt.DashLine))
        line(12, 4, 12, 20)
    elif name == "cut":
        p.drawEllipse(R(3, 14, 5, 5)); p.drawEllipse(R(3, 5, 5, 5))
        line(7.5, 9, 21, 17); line(7.5, 15, 21, 7)
        p.setPen(acc)
        line(14, 3, 14, 6); line(14, 18, 14, 21)
    elif name == "sew":
        line(4, 6, 4, 18); line(20, 6, 20, 18)
        p.setPen(acc)
        for y in (7, 12, 17):
            line(6, y - 2, 18, y + 2)
    elif name == "reset":
        p.drawRect(R(5, 9, 14, 11))
        p.setPen(acc)
        path = QtGui.QPainterPath(P(12, 3))
        path.lineTo(P(12, 13))
        p.drawPath(path)
        poly([(9, 10), (12, 13), (15, 10)])
    elif name == "unfold":
        poly([(3, 7), (12, 4), (12, 20), (3, 17)], True)
        p.setPen(acc)
        poly([(12, 4), (21, 7), (21, 17), (12, 20)], True)
    elif name == "optimize":
        p.drawRect(R(4, 4, 16, 16))
        p.setPen(acc)
        line(4, 12, 20, 12); line(12, 4, 12, 20)
        p.drawEllipse(R(8, 8, 8, 8))
    elif name == "layout":
        p.drawRect(R(3, 3, 18, 18))
        p.setPen(acc)
        p.drawRect(R(5.5, 5.5, 7, 7)); p.drawRect(R(14.5, 5.5, 4, 9)); p.drawRect(R(5.5, 14.5, 7, 4))
    elif name == "checker":
        p.drawRect(R(4, 4, 16, 16))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(accent))
        p.drawRect(R(4, 4, 8, 8)); p.drawRect(R(12, 12, 8, 8))
    elif name == "uveditor":
        p.drawRect(R(3, 3, 18, 18))
        p.setPen(acc)
        poly([(7, 16), (10, 8), (16, 10), (17, 17)], True)
    elif name == "auto":
        poly([(4, 6), (11, 12), (4, 18)], True)
        p.setPen(acc)
        poly([(12, 6), (19, 12), (12, 18)], True)
    elif name == "bridge":
        line(3, 5, 3, 19); line(21, 5, 21, 19)
        p.setPen(acc)
        for y in (7, 12, 17):
            line(3, y, 21, y)
        line(12, 7, 12, 17)
    elif name == "spread":
        line(3, 4, 3, 20); line(21, 4, 21, 20)
        line(7, 4, 7, 20); line(9, 4, 9, 20)
        p.setPen(acc)
        line(13, 4, 13, 20); line(17, 4, 17, 20)
        poly([(5, 12), (8, 12)])
    elif name == "box":
        poly([(4, 8), (9, 4), (15, 7), (20, 5)])
        poly([(4, 19), (10, 16), (15, 20), (20, 17)])
        p.setPen(acc)
        p.drawRect(R(5, 9, 14, 6))
    elif name == "straight":
        poly([(3, 15), (8, 10), (13, 14), (18, 9), (21, 11)])
        p.setPen(acc)
        line(3, 19, 21, 19)
        for x in (3, 9, 15, 21):
            p.drawEllipse(R(x - 1.2, 17.8, 2.4, 2.4))
    elif name == "mergeuv":
        p.drawRect(R(3, 6, 8, 12))
        p.drawRect(R(13, 6, 8, 12))
        p.setPen(acc)
        line(11, 9, 13, 9); line(11, 15, 13, 15)
    elif name == "refresh":
        p.drawArc(R(5, 5, 14, 14), 40 * 16, 280 * 16)
        poly([(17, 3), (18, 8), (13, 8)])
    elif name == "eye":
        path = QtGui.QPainterPath(P(2, 12))
        path.quadTo(P(12, 3), P(22, 12)); path.quadTo(P(12, 21), P(2, 12))
        p.drawPath(path)
        p.setPen(acc)
        p.drawEllipse(R(9, 9, 6, 6))
    elif name == "new":
        line(12, 5, 12, 19); line(5, 12, 19, 12)
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QtGui.QIcon(pm)


if QtWidgets is not None:

    class ToolCard(QtWidgets.QAbstractButton):
        """大卡片：圖示 + 標題 + 一行說明。用在主要工具。"""

        def __init__(self, icon, title, desc, parent=None, checkable=False):
            super(ToolCard, self).__init__(parent)
            self._icon = _draw_icon(icon, 28)
            self._title = title
            self._desc = desc
            self.setCheckable(checkable)
            self.setCursor(QtCore.Qt.PointingHandCursor)
            self.setMinimumHeight(64)
            self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.setToolTip(desc)
            self._hover = False

        def sizeHint(self):
            return QtCore.QSize(160, 64)

        def enterEvent(self, e):
            self._hover = True
            self.update()

        def leaveEvent(self, e):
            self._hover = False
            self.update()

        def paintEvent(self, e):
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            if self.isChecked():
                bg, border = QtGui.QColor(C_ACCENT_DIM), QtGui.QColor(C_ACCENT)
                bg.setAlpha(90)
            else:
                bg = QtGui.QColor(C_HOVER if (self._hover or self.isDown()) else C_SURFACE)
                border = QtGui.QColor(255, 255, 255, 22)
            p.setPen(QtGui.QPen(border, 1))
            p.setBrush(bg)
            p.drawRoundedRect(r, 6, 6)
            self._icon.paint(p, QtCore.QRect(12, (self.height() - 28) // 2, 28, 28))
            x = 52
            p.setPen(QtGui.QColor(C_TEXT))
            f = QtGui.QFont(self.font())
            if f.pixelSize() > 0:
                f.setPixelSize(f.pixelSize() + 1)
            elif f.pointSizeF() > 0:
                f.setPointSizeF(f.pointSizeF() + 1)
            f.setWeight(QtGui.QFont.Medium)
            p.setFont(f)
            p.drawText(QtCore.QRect(x, 10, self.width() - x - 8, 20),
                       QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, self._title)
            f2 = self.font()
            p.setFont(f2)
            p.setPen(QtGui.QColor(C_TEXT2))
            p.drawText(QtCore.QRect(x, 30, self.width() - x - 8, self.height() - 34),
                       QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap, self._desc)
            p.end()

    class StepHeader(QtWidgets.QWidget):
        """步驟標題：圓形數字 + 標題 + 說明。"""

        def __init__(self, num, title, desc, parent=None):
            super(StepHeader, self).__init__(parent)
            self._num = str(num)
            lay = QtWidgets.QHBoxLayout(self)
            lay.setContentsMargins(32, 0, 0, 0)
            lay.setSpacing(0)
            box = QtWidgets.QVBoxLayout()
            box.setSpacing(0)
            t = QtWidgets.QLabel(title)
            t.setStyleSheet("font-size: 13px; font-weight: 500;")
            d = QtWidgets.QLabel(desc)
            d.setObjectName("rkHint")
            d.setWordWrap(True)
            box.addWidget(t)
            box.addWidget(d)
            lay.addLayout(box)

        def paintEvent(self, e):
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.setPen(QtGui.QPen(QtGui.QColor(C_ACCENT), 1.5))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawEllipse(QtCore.QRectF(2, 2, 20, 20))
            p.setPen(QtGui.QColor(C_ACCENT))
            p.drawText(QtCore.QRectF(2, 2, 20, 20), QtCore.Qt.AlignCenter, self._num)
            p.end()

    class UVPreview(QtWidgets.QWidget):
        """即時 UV 預覽：0～1 方框、格線、每個面的 UV 邊。"""

        MAX_FACES = 40000

        def __init__(self, parent=None):
            super(UVPreview, self).__init__(parent)
            self.setMinimumSize(220, 220)
            self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            self._path = None
            self._empty_text = u"選一個網格就會顯示它的 UV"

        def heightForWidth(self, w):
            return w

        def hasHeightForWidth(self):
            return True

        def set_data(self, us, vs, counts, ids):
            path = QtGui.QPainterPath()
            step = max(1, len(counts) // self.MAX_FACES)
            k = 0
            for fi, c in enumerate(counts):
                if c >= 3 and fi % step == 0:
                    a = ids[k]
                    path.moveTo(us[a], 1.0 - vs[a])
                    for i in range(1, c):
                        b = ids[k + i]
                        path.lineTo(us[b], 1.0 - vs[b])
                    path.closeSubpath()
                k += c
            self._path = path
            self.update()

        def clear(self, text=None):
            self._path = None
            if text:
                self._empty_text = text
            self.update()

        def paintEvent(self, e):
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            side = min(self.width(), self.height()) - 16
            ox = (self.width() - side) / 2.0
            oy = (self.height() - side) / 2.0
            box = QtCore.QRectF(ox, oy, side, side)
            p.fillRect(QtCore.QRectF(self.rect()), QtGui.QColor(C_SURFACE))
            p.fillRect(box, QtGui.QColor("#2a2a2a"))
            grid = QtGui.QColor(255, 255, 255, 14)
            p.setPen(QtGui.QPen(grid, 1))
            for i in range(1, 8):
                x = ox + side * i / 8.0
                y = oy + side * i / 8.0
                p.drawLine(QtCore.QPointF(x, oy), QtCore.QPointF(x, oy + side))
                p.drawLine(QtCore.QPointF(ox, y), QtCore.QPointF(ox + side, y))
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 40), 1))
            p.drawRect(box)
            if self._path is None:
                p.setPen(QtGui.QColor(C_TEXT3))
                p.drawText(box, QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self._empty_text)
                p.end()
                return
            p.save()
            p.translate(ox, oy)
            p.scale(side, side)
            fill = QtGui.QColor(C_ACCENT)
            fill.setAlpha(38)
            pen = QtGui.QPen(QtGui.QColor(C_ACCENT), 1.0)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawPath(self._path)
            p.restore()
            p.end()

    def _hrow(*widgets, **kw):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(kw.get("spacing", 8))
        for x in widgets:
            if x == "stretch":
                lay.addStretch(1)
            elif isinstance(x, int):
                lay.addSpacing(x)
            else:
                lay.addWidget(x)
        return w

    def _label(text, kind=None, wrap=False):
        l = QtWidgets.QLabel(text)
        if kind:
            l.setObjectName(kind)
        l.setWordWrap(wrap)
        return l

    def _action(icon, text, tip, cb, checkable=False):
        b = QtWidgets.QToolButton()
        b.setIcon(_draw_icon(icon, 18))
        b.setIconSize(QtCore.QSize(18, 18))
        b.setText(text)
        b.setToolTip(tip)
        b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        b.setMinimumHeight(32)
        b.setCheckable(checkable)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        if checkable:
            b.toggled.connect(cb)
        else:
            b.clicked.connect(lambda *_: cb())
        return b

    def _spin(value, lo, hi, step=1, decimals=None, suffix=""):
        if decimals is None:
            s = QtWidgets.QSpinBox()
        else:
            s = QtWidgets.QDoubleSpinBox()
            s.setDecimals(decimals)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(value)
        if suffix:
            s.setSuffix(suffix)
        s.setFixedWidth(96)
        return s

    class Fold(QtWidgets.QWidget):
        """可收合區塊：預設收起進階參數，畫面保持乾淨。"""

        def __init__(self, title, content, opened=False, parent=None):
            super(Fold, self).__init__(parent)
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(4)
            self.btn = QtWidgets.QToolButton()
            self.btn.setObjectName("rkFold")
            self.btn.setText(title)
            self.btn.setCheckable(True)
            self.btn.setChecked(opened)
            self.btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            self.btn.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
            self.btn.toggled.connect(self._toggle)
            self.content = content
            content.setVisible(opened)
            lay.addWidget(self.btn)
            lay.addWidget(content)

        def _toggle(self, on):
            self.btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
            self.content.setVisible(on)

    def _form(rows):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        g.setContentsMargins(20, 0, 0, 4)
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(6)
        for i, (label, widget) in enumerate(rows):
            g.addWidget(_label(label), i, 0)
            g.addWidget(widget, i, 1, QtCore.Qt.AlignLeft)
        g.setColumnStretch(2, 1)
        return w

    class RetopoKitWindow(QtWidgets.QWidget):

        def __init__(self, parent=None):
            super(RetopoKitWindow, self).__init__(parent)
            self.setObjectName(QT_WINDOW_NAME)
            self.setWindowTitle(u"RetopoKit")
            self.setWindowFlags(QtCore.Qt.Window)
            self.resize(400, 760)
            self.setStyleSheet(QSS)
            self._jobs = []
            self._uv_timer = QtCore.QTimer(self)
            self._uv_timer.setSingleShot(True)
            self._uv_timer.timeout.connect(self.refresh_uv)
            self._build()
            _LISTENERS.append(self._on_event)

        # -- 結構 ------------------------------------------------------------
        def _build(self):
            root = QtWidgets.QWidget()
            root.setObjectName("rkRoot")
            outer = QtWidgets.QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.addWidget(root)
            lay = QtWidgets.QVBoxLayout(root)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)

            head = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(head)
            hl.setContentsMargins(16, 12, 16, 8)
            hl.addWidget(_label(u"RetopoKit", "rkTitle"))
            hl.addStretch(1)
            hl.addWidget(_label(u"v" + __version__, "rkHint"))
            lay.addWidget(head)

            self.tabs = QtWidgets.QTabWidget()
            self.tabs.setDocumentMode(True)
            self.tabs.addTab(self._scroll(self._retopo_tab()), u"重拓樸")
            self.tabs.addTab(self._scroll(self._uv_tab()), u"拆 UV")
            self.tabs.addTab(self._scroll(self._settings_tab()), u"設定")
            self.tabs.currentChanged.connect(lambda i: self.refresh_uv() if i == 1 else None)
            lay.addWidget(self.tabs, 1)

            self.status = _label(u"選高模，按「設為高模」開始", "rkStatus", wrap=True)
            lay.addWidget(self.status)

        def _scroll(self, w):
            sa = QtWidgets.QScrollArea()
            sa.setWidgetResizable(True)
            sa.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            sa.setWidget(w)
            return sa

        def _page(self):
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)
            lay.setContentsMargins(16, 12, 16, 16)
            lay.setSpacing(8)
            return w, lay

        # -- 重拓樸分頁 ------------------------------------------------------
        def _retopo_tab(self):
            w, lay = self._page()

            lay.addWidget(_label(u"對象", "rkSection"))
            self.lbl_target = _label(u"尚未設定", "rkValue")
            self.lbl_retopo = _label(u"畫第一筆時自動建立", "rkValue")
            b_t = QtWidgets.QPushButton(u"設為高模")
            b_t.setIcon(_draw_icon("target", 16))
            b_t.setToolTip(u"選取你的雕刻模型後按這裡")
            b_t.clicked.connect(lambda *_: set_target())
            b_r = QtWidgets.QPushButton(u"用選取的")
            b_r.setToolTip(u"把選取的網格當作拓樸網格，新的面會加在它上面")
            b_r.clicked.connect(lambda *_: set_retopo())
            b_n = QtWidgets.QPushButton()
            b_n.setIcon(_draw_icon("new", 16))
            b_n.setToolTip(u"新建一個拓樸網格")
            b_n.clicked.connect(lambda *_: new_retopo())
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.addWidget(_label(u"高模", "rkHint"), 0, 0)
            grid.addWidget(self.lbl_target, 0, 1)
            grid.addWidget(b_t, 0, 2, 1, 2)
            grid.addWidget(_label(u"拓樸", "rkHint"), 1, 0)
            grid.addWidget(self.lbl_retopo, 1, 1)
            grid.addWidget(b_r, 1, 2)
            grid.addWidget(b_n, 1, 3)
            grid.setColumnStretch(1, 1)
            lay.addLayout(grid)
            self.chk_xray = QtWidgets.QCheckBox(u"高模 X 光")
            self.chk_xray.toggled.connect(lambda v: toggle_xray(v))
            self.chk_wire = QtWidgets.QCheckBox(u"線框疊在著色上")
            self.chk_wire.toggled.connect(lambda v: toggle_wire(v))
            lay.addWidget(_hrow(self.chk_xray, self.chk_wire, "stretch", spacing=16))

            lay.addSpacing(8)
            lay.addWidget(_label(u"畫拓樸", "rkSection"))
            self.card_contour = ToolCard("contour", u"Contours",
                                         u"在手腳、脖子上橫畫一條線，切出一圈；連續畫就接成面", checkable=True)
            self.card_contour.clicked.connect(self._start_contour)
            self.card_strip = ToolCard("strip", u"PolyStrips",
                                       u"沿著表面畫一筆，生成一條四邊面帶子", checkable=True)
            self.card_strip.clicked.connect(self._start_strip)
            self.card_qd = ToolCard("quaddraw", u"Quad Draw", u"Maya 內建，手動補面、連接各區塊")
            self.card_qd.clicked.connect(lambda *_: (quad_draw(), self._sync_tool()))
            lay.addWidget(self.card_contour)
            self.spin_seg = _spin(SETTINGS["segments"], 3, 256)
            self.spin_seg.valueChanged.connect(lambda v: SETTINGS.__setitem__("segments", v))
            b_chain = QtWidgets.QPushButton(u"換新的一串")
            b_chain.setToolTip(u"下一圈不會跟前面的接在一起（換到另一隻腳時用）")
            b_chain.clicked.connect(lambda *_: new_contour_chain())
            lay.addWidget(_hrow(20, _label(u"一圈幾段"), self.spin_seg, "stretch", b_chain))
            lay.addWidget(self.card_strip)
            self.spin_width = _spin(SETTINGS["strip_width"], 0.00001, 1e6, 0.1, 4)
            self.spin_width.valueChanged.connect(lambda v: SETTINGS.__setitem__("strip_width", v))
            lay.addWidget(_hrow(20, _label(u"帶子寬度"), self.spin_width, "stretch"))
            lay.addWidget(self.card_qd)
            lay.addWidget(_label(u"畫完按 Q 回到選取工具，每一筆都能 Ctrl+Z", "rkHint"))

            lay.addSpacing(8)
            lay.addWidget(_label(u"整理", "rkSection"))
            g = QtWidgets.QGridLayout()
            g.setSpacing(8)
            g.addWidget(_action("bridge", u"接橋", u"選兩串邊（例如兩條帶子相對的邊），中間自動補四邊面", bridge), 0, 0)
            g.addWidget(_action("spread", u"平均間距", u"選一塊面就整塊平均；選幾串邊就沿著邊平均", spread), 0, 1)
            g.addWidget(_action("relax", u"鬆弛", u"把點平均分布並貼回表面；有選點就只動選的", relax), 1, 0)
            g.addWidget(_action("snap", u"貼回表面", u"把點貼回高模表面；有選點就只動選的", snap_all), 1, 1)
            g.addWidget(_action("merge", u"合併重疊點", u"焊接距離很近的點", merge_verts), 2, 0)
            g.addWidget(_action("mirror", u"鏡像 X", u"只做半邊，按這裡鏡像到另一側並在中線縫合", mirror_x), 2, 1)
            lay.addLayout(g)

            self.spin_iter = _spin(SETTINGS["relax_iter"], 1, 200)
            self.spin_iter.valueChanged.connect(lambda v: SETTINGS.__setitem__("relax_iter", v))
            self.spin_str = _spin(SETTINGS["relax_strength"], 0.05, 1.0, 0.05, 2)
            self.spin_str.valueChanged.connect(lambda v: SETTINGS.__setitem__("relax_strength", v))
            self.chk_border = QtWidgets.QCheckBox(u"固定邊緣的點")
            self.chk_border.setChecked(SETTINGS["keep_border"])
            self.chk_border.toggled.connect(lambda v: SETTINGS.__setitem__("keep_border", v))
            self.spin_merge = _spin(SETTINGS["merge"], 0.0, 1e6, 0.001, 5)
            self.spin_merge.valueChanged.connect(lambda v: SETTINGS.__setitem__("merge", v))
            self.spin_center = _spin(SETTINGS["center_tol"], 0.0, 1e6, 0.001, 5)
            self.spin_center.valueChanged.connect(lambda v: SETTINGS.__setitem__("center_tol", v))
            self.spin_div = _spin(SETTINGS["bridge_div"], 0, 64)
            self.spin_div.setSpecialValueText(u"自動")
            self.spin_div.valueChanged.connect(lambda v: SETTINGS.__setitem__("bridge_div", v))
            adv = _form([(u"接橋中間段數", self.spin_div), (u"鬆弛次數", self.spin_iter), (u"鬆弛強度", self.spin_str),
                         (u"", self.chk_border), (u"合併距離", self.spin_merge),
                         (u"中線吸附距離", self.spin_center)])
            lay.addWidget(Fold(u"進階參數", adv))
            b_live = QtWidgets.QPushButton(u"結束 Live")
            b_live.clicked.connect(lambda *_: end_live())
            b_reload = QtWidgets.QPushButton(u"重新讀取高模")
            b_reload.setToolTip(u"移動或修改過高模後按這裡")
            b_reload.clicked.connect(lambda *_: reload_target())
            lay.addWidget(_hrow(b_live, b_reload))
            lay.addStretch(1)
            return w

        # -- 拆 UV 分頁 ------------------------------------------------------
        def _uv_tab(self):
            w, lay = self._page()

            top = _hrow(_label(u"UV 預覽", "rkSection"), "stretch")
            self.lbl_uv_obj = _label(u"", "rkHint")
            b_ref = QtWidgets.QToolButton()
            b_ref.setIcon(_draw_icon("refresh", 16))
            b_ref.setToolTip(u"重新整理預覽")
            b_ref.clicked.connect(lambda *_: self.refresh_uv())
            top.layout().addWidget(self.lbl_uv_obj)
            top.layout().addWidget(b_ref)
            lay.addWidget(top)
            self.uv_preview = UVPreview()
            lay.addWidget(self.uv_preview)
            self.lbl_uv_stats = _label(u"", "rkHint")
            lay.addWidget(self.lbl_uv_stats)

            prim = QtWidgets.QPushButton(u"一鍵自動拆 UV")
            prim.setObjectName("rkPrimary")
            prim.setIcon(_draw_icon("auto", 18, color="#10201e", accent="#10201e"))
            prim.setToolTip(u"自動切縫 → 展開 → 排版，一次完成")
            prim.setCursor(QtCore.Qt.PointingHandCursor)
            prim.clicked.connect(lambda *_: uv_auto())
            lay.addSpacing(4)
            lay.addWidget(prim)
            lay.addWidget(_label(u"不滿意再用下面四個步驟手動調整", "rkHint"))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(1, u"切縫", u"決定 UV 從哪裡剪開，像把衣服拆成版型"))
            g = QtWidgets.QGridLayout()
            g.setContentsMargins(32, 0, 0, 0)
            g.setSpacing(8)
            g.addWidget(_action("seam", u"自動切縫", u"依形狀自動決定接縫位置", uv_auto_seams), 0, 0)
            g.addWidget(_action("reset", u"重設投影", u"清掉現有 UV，重新做一次平面投影", uv_reset), 0, 1)
            g.addWidget(_action("cut", u"沿選取的邊切開", u"切到邊模式，選邊後按這裡", uv_cut), 1, 0)
            g.addWidget(_action("sew", u"縫合選取的邊", u"把切開的邊接回去", uv_sew), 1, 1)
            lay.addLayout(g)
            self.sld_split = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sld_split.setRange(0, 100)
            self.sld_split.setValue(int(SETTINGS["uv_seam_split"] * 100))
            self.sld_split.valueChanged.connect(lambda v: SETTINGS.__setitem__("uv_seam_split", v / 100.0))
            lay.addWidget(_hrow(32, _label(u"少切", "rkHint"), self.sld_split, _label(u"多切", "rkHint")))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(2, u"展開", u"把剪開的部分攤平，讓格子不變形"))
            lay.addWidget(_hrow(32, _action("unfold", u"展開", u"攤平所有 UV 島", uv_unfold),
                                _action("optimize", u"放鬆", u"再減少一些拉伸", uv_optimize)))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(3, u"排版", u"把所有 UV 島整齊排進 0～1 的方框"))
            self.cmb_res = QtWidgets.QComboBox()
            for r in (512, 1024, 2048, 4096):
                self.cmb_res.addItem(u"%d px" % r, r)
            self.cmb_res.setCurrentIndex([512, 1024, 2048, 4096].index(SETTINGS["uv_res"]))
            self.cmb_res.currentIndexChanged.connect(
                lambda i: SETTINGS.__setitem__("uv_res", self.cmb_res.itemData(i)))
            self.spin_pad = _spin(SETTINGS["uv_pad_px"], 0, 64, 1, None, u" px")
            self.spin_pad.valueChanged.connect(lambda v: SETTINGS.__setitem__("uv_pad_px", v))
            lay.addWidget(_hrow(32, _action("layout", u"排版", u"自動旋轉、縮放、排列 UV 島", uv_layout)))
            lay.addWidget(_hrow(32, _label(u"貼圖大小"), self.cmb_res, 8, _label(u"間距"), self.spin_pad, "stretch"))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(4, u"檢查", u"貼上棋盤格：格子大小一致、沒有拉長就是好的 UV"))
            self.btn_checker = _action("checker", u"棋盤格", u"貼上棋盤格材質；再按一次還原", uv_checker, True)
            self.btn_seams = _action("eye", u"顯示接縫", u"在模型上把 UV 接縫畫粗", uv_show_seams, True)
            lay.addWidget(_hrow(32, self.btn_checker, self.btn_seams))
            self.spin_rep = _spin(SETTINGS["checker_repeat"], 1, 128)
            self.spin_rep.valueChanged.connect(uv_checker_repeat)
            lay.addWidget(_hrow(32, _label(u"格數"), self.spin_rep, "stretch",
                                _action("uveditor", u"開 UV 編輯器", u"開啟 Maya 的 UV Editor 細修", uv_editor)))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(5, u"整理", u"把帶子和格子整成整齊的矩形，接回轉移後裂開的 UV"))
            g5 = QtWidgets.QGridLayout()
            g5.setContentsMargins(32, 0, 0, 0)
            g5.setSpacing(8)
            g5.addWidget(_action("box", u"方正化", u"選了 UV 島就整它；沒選就自動整所有四邊面帶子和格子", uv_box), 0, 0)
            g5.addWidget(_action("straight", u"對齊成直線", u"選一排 UV 或邊，拉成一條水平或垂直線", uv_straighten), 0, 1)
            g5.addWidget(_action("mergeuv", u"接回裂開的 UV", u"把位置重疊、其實該連在一起的 UV 接回去", uv_merge_splits), 1, 0, 1, 2)
            lay.addLayout(g5)
            self.chk_equal = QtWidgets.QCheckBox(u"邊界點等距（四邊面網格會變成整齊格子）")
            self.chk_equal.setChecked(SETTINGS["uv_equal"])
            self.chk_equal.toggled.connect(lambda v: SETTINGS.__setitem__("uv_equal", v))
            lay.addWidget(_hrow(32, self.chk_equal, "stretch"))
            self.gpack_row = QtWidgets.QWidget()
            gl = QtWidgets.QHBoxLayout(self.gpack_row)
            gl.setContentsMargins(32, 4, 0, 0)
            gl.setSpacing(8)
            self.lbl_gpack = _label(u"", "rkHint", wrap=True)
            self.btn_gpack = QtWidgets.QPushButton(u"")
            self.btn_gpack.clicked.connect(self._gpack_clicked)
            gl.addWidget(self.lbl_gpack, 1)
            gl.addWidget(self.btn_gpack)
            lay.addWidget(self.gpack_row)
            self.refresh_gpack()
            lay.addStretch(1)
            return w

        def refresh_gpack(self):
            found = gpack_available() if IN_MAYA else False
            if found:
                self.lbl_gpack.setText(u"已偵測到 G-Pack，可以用它做更細的方正化、拉直和排版")
                self.btn_gpack.setText(u"開啟 G-Pack")
            else:
                self.lbl_gpack.setText(u"裝了免費的 G-Pack 外掛，這裡會多一個開啟它的按鈕")
                self.btn_gpack.setText(u"下載 G-Pack")

        def _gpack_clicked(self):
            if IN_MAYA and gpack_available():
                gpack_open()
            else:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl(GPACK_URL))

        # -- 設定分頁 --------------------------------------------------------
        def _settings_tab(self):
            w, lay = self._page()
            lay.addWidget(_label(u"更新", "rkSection"))
            lay.addWidget(_label(u"目前版本 v%s，更新來源 GitHub ann777303/retopokit" % __version__,
                                 "rkHint", wrap=True))
            self.chk_auto = QtWidgets.QCheckBox(u"打開工具時自動檢查更新")
            self.chk_auto.setChecked(_auto_check_enabled() if IN_MAYA else True)
            self.chk_auto.toggled.connect(lambda v: _set_auto_check(v))
            lay.addWidget(self.chk_auto)
            b = QtWidgets.QPushButton(u"立即檢查更新")
            b.clicked.connect(lambda *_: check_for_updates(silent=False))
            lay.addWidget(_hrow(b, "stretch"))
            lay.addStretch(1)
            return w

        # -- 互動 ------------------------------------------------------------
        def _start_contour(self):
            contour_tool()
            self._sync_tool()

        def _start_strip(self):
            strip_tool()
            self._sync_tool()

        def _sync_tool(self):
            try:
                ctx = cmds.currentCtx()
            except Exception:
                ctx = ""
            self.card_contour.setChecked(ctx == CTX_CONTOUR)
            self.card_strip.setChecked(ctx == CTX_STRIP)

        def _on_event(self, kind, payload=None):
            if kind == "status":
                self.refresh_status()
            elif kind == "settings":
                self.spin_width.setValue(SETTINGS["strip_width"])
                self.spin_merge.setValue(SETTINGS["merge"])
                self.spin_center.setValue(SETTINGS["center_tol"])
            elif kind == "message":
                level, msg = payload
                self.status.setStyleSheet("color: %s;" % (C_WARN if level == "warn" else C_TEXT2))
                self.status.setText(msg)
            elif kind == "uv":
                self._uv_timer.start(120)

        def refresh_status(self):
            s = STATE.surface
            self.lbl_target.setText(s.name if s and cmds.objExists(s.name) else u"尚未設定")
            if _retopo_exists():
                self.lbl_retopo.setText(u"%s · %d 面" % (STATE.retopo, cmds.polyEvaluate(STATE.retopo, face=True)))
            else:
                self.lbl_retopo.setText(u"畫第一筆時自動建立")

        def refresh_uv(self):
            if not hasattr(self, "uv_preview"):
                return
            objs = uv_targets(quiet=True) if IN_MAYA else []
            if not objs:
                self.uv_preview.clear(u"選一個網格就會顯示它的 UV")
                self.lbl_uv_obj.setText(u"")
                self.lbl_uv_stats.setText(u"")
                return
            obj = objs[0]
            try:
                us, vs, counts, ids, nsh = get_uv_data(obj)
            except Exception:
                us = []
            self.lbl_uv_obj.setText(obj.split("|")[-1])
            if not us:
                self.uv_preview.clear(u"這個網格還沒有 UV\n按「一鍵自動拆 UV」")
                self.lbl_uv_stats.setText(u"")
                return
            self.uv_preview.set_data(us, vs, counts, ids)
            self.show_uv_stats(us, vs, counts, ids, nsh)

        def show_uv_stats(self, us, vs, counts, ids, nsh):
            area, outside = uv_stats(us, vs, counts, ids)
            parts = []
            if nsh is not None:
                parts.append(u"%d 個 UV 島" % nsh)
            parts.append(u"佔用 %d%%" % round(area * 100))
            if outside:
                parts.append(u"%d 個點超出方框" % outside)
            self.lbl_uv_stats.setText(u" · ".join(parts))

        # -- Maya 事件 -------------------------------------------------------
        def start_jobs(self):
            for ev in ("SelectionChanged", "Undo", "Redo"):
                self._jobs.append(cmds.scriptJob(event=[ev, lambda: self._on_event("uv")]))
            self._jobs.append(cmds.scriptJob(event=["ToolChanged", self._sync_tool]))
            self._jobs.append(cmds.scriptJob(event=["SelectionChanged", self.refresh_status]))

        def closeEvent(self, e):
            for j in self._jobs:
                try:
                    if cmds.scriptJob(exists=j):
                        cmds.scriptJob(kill=j, force=True)
                except Exception:
                    pass
            self._jobs = []
            if self._on_event in _LISTENERS:
                _LISTENERS.remove(self._on_event)
            super(RetopoKitWindow, self).closeEvent(e)


def _maya_main_window():
    if wrapInstance is None or omui is None:
        return None
    try:
        ptr = omui.MQtUtil.mainWindow()
        return wrapInstance(int(ptr), QtWidgets.QWidget)
    except Exception:
        return None


_WINDOW = [None]


def show(check_update=True):
    if not IN_MAYA:
        raise RuntimeError("RetopoKit 需要在 Maya 裡執行")
    if QtWidgets is None:
        raise RuntimeError("找不到 PySide，RetopoKit 需要 Maya 2022 以上")
    old = _WINDOW[0]
    if old is not None:
        try:
            old.close()
            old.deleteLater()
        except Exception:
            pass
    win = RetopoKitWindow(_maya_main_window())
    _WINDOW[0] = win
    win.start_jobs()
    win.refresh_status()
    win.show()
    if check_update and _auto_check_enabled():
        check_for_updates(silent=True)
    return win
