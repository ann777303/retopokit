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
  - 自動做頭  ：選雕刻好的頭，自動做出有眼圈、嘴圈和耳朵的四邊面低模（FaceLoop）。
  - PT 材質   ：把 Substance Painter 輸出的貼圖一鍵接成 Maya 材質。

用法：
    import retopokit
    retopokit.show()
"""
from __future__ import division, print_function

import array
import contextlib
import json
import math
import os
import random
import re
import time
import traceback
import uuid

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

__version__ = "0.12.0"

# 自動更新來源（GitHub 公開 repo 的 main 分支）
UPDATE_BASE = "https://raw.githubusercontent.com/ann777303/retopokit/main/"
UPDATE_OPTVAR = "retopoKit_autoCheckUpdate"
FONT_OPTVAR = "retopoKit_fontScale"
CHECKER_STYLE_OPTVAR = "retopoKit_checkerStyle"
CHECKER_IMAGE_OPTVAR = "retopoKit_checkerImage"
NATIVE_OPTVAR = "retopoKit_useNative"
NATIVE_ASKED_OPTVAR = "retopoKit_nativeAsked"
PT_PREFS_OPTVAR = "ptLinkPrefs"  # 沿用獨立版「PT 材質連接」的名字，之前的設定不會不見
FONT_SCALES = ((u"小", 0.9), (u"標準", 1.0), (u"大", 1.15), (u"特大", 1.3), (u"超大", 1.5))

WINDOW = "retopoKitWin"
CTX_CONTOUR = "retopoKitContourCtx"
CTX_STRIP = "retopoKitStripCtx"
MAT_NAME = "retopoKit_MAT"
PREVIEW_CONTOUR = "retopoKit_contourPreview"
PREVIEW_STRIP = "retopoKit_stripPreview"
DEFAULT_RETOPO_NAME = "retopo_GEO"

CHECKER_MAT = "retopoKit_checker_MAT"
CHECKER_STYLES = (("checker", u"黑白棋盤格"), ("grid", u"彩色數字格"), ("image", u"自己的圖片…"))
GRID_FILE = "retopokit_uv_grid_v1.png"  # 改了畫法就換檔名，才會重畫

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
    "checker_image_repeat": 1,  # 彩色數字格／自己的圖片重複幾次（1 = 剛好鋪滿 0～1）
    "checker_style": "checker",  # CHECKER_STYLES 其中一個
    "checker_image": "",    # 自己的圖片路徑
    "uv_symmetric": True,   # 一鍵拆 UV 時左右一起切
    "uv_kind": 1,           # 一鍵拆 UV 怎麼分組（UV_KINDS）
    "uv_equal": False,      # 方正化時每格一樣大（不管 3D 的比例）
    "uv_together": True,    # 選了好幾個物件時排進同一張 UV（共用一張貼圖）
    "uv_paint": True,       # 排版時好畫優先（朝上、相連的排在旁邊）；關掉就用 Maya 的省空間排法
    "bridge_div": 0,        # 接橋中間加幾段（0 = 自動）
    "ref_height": 0.0,      # 三視圖：角色高度（0 = 依模型或 10）
    "ref_distance": 0.0,    # 三視圖：參考圖離中心多遠（0 = 自動）
    "ref_alpha": 0.6,       # 三視圖：圖片不透明度
    "ref_cx": 0.0, "ref_cz": 0.0, "ref_base": 0.0,  # 角色中心與腳底
    "ref_detect": True,     # 自動偵測圖上角色範圍
    "sil_alpha": 0.35,      # 剪影透明度
    "ref_lock": True,       # 參考圖鎖定（點不到）
    "normal_strength": 1.0, # 球形法線強度（0 = 原本法線，1 = 完全球形）
    "bang_offset": 0.0,     # 瀏海陰影往臉推多少（0 = 自動）
    "outline_width": 0.0,   # 描邊粗細（0 = 自動）
    "sac_amp": 2.0,         # 眼球微動幅度（度）
    "sac_rate": 0.7,        # 每秒大約跳幾次
}


try:
    if IN_MAYA and cmds.optionVar(exists=CHECKER_STYLE_OPTVAR):
        if cmds.optionVar(q=CHECKER_STYLE_OPTVAR) in dict(CHECKER_STYLES):
            SETTINGS["checker_style"] = cmds.optionVar(q=CHECKER_STYLE_OPTVAR)
        SETTINGS["checker_image"] = cmds.optionVar(q=CHECKER_IMAGE_OPTVAR) or ""
except Exception:
    pass


# ---------------------------------------------------------------------------
# Rust 加速元件（選用）
# ---------------------------------------------------------------------------
# 重的運算有兩份：native/ 裡的 Rust 版，和這個檔案裡的 Python 版，結果一樣。
# 找得到元件就用 Rust；沒有元件、載入失敗或執行出錯，都自動改用 Python。
# 原始碼在 GitHub 的 native 資料夾，用 ctypes 載入，所以各版本的 Maya 共用同一個檔案。
NATIVE_CORE = 8  # 要和 native/Cargo.toml 的主版號一樣


def native_platform():
    """回傳 (平台代號, 副檔名)，沒有提供元件的平台回傳 (None, None)。"""
    import platform
    import sys
    x64 = platform.machine().lower() in ("amd64", "x86_64")
    if sys.platform == "win32" and x64:
        return "win64", "dll"
    if sys.platform == "darwin":
        return "macos", "dylib"  # Intel 和 Apple 晶片合在同一個檔案
    if sys.platform.startswith("linux") and x64:
        return "linux64", "so"
    return None, None


def native_filename():
    """檔名帶元件版號：Windows 上使用中的檔案不能覆蓋，新版要用新檔名。"""
    plat, ext = native_platform()
    return "retopokit_core_v%d_%s.%s" % (NATIVE_CORE, plat, ext) if plat else None


def _module_dir():
    return os.path.dirname(os.path.abspath(__file__))


def _doubles(rows):
    """[(x, y, z), ...] 攤平成 C 的 double 陣列。"""
    import array
    import itertools
    return array.array("d", itertools.chain.from_iterable(rows))


def _ints(values):
    import array
    return array.array("i", values)


def _ptr(arr):
    """array.array -> C 指標（不複製）。"""
    import ctypes
    kind = ctypes.c_double if arr.typecode == "d" else ctypes.c_int32
    return (kind * len(arr)).from_buffer(arr) if len(arr) else None


def _rows(arr, dim):
    it = iter(arr)
    return list(zip(*[it] * dim))


def _flat_neighbors(neighbors):
    """每個點的鄰居列表 -> (起點陣列, 攤平的鄰居陣列)。"""
    off = [0]
    idx = []
    for nb in neighbors:
        idx.extend(nb)
        off.append(len(idx))
    return _ints(off), _ints(idx)


class NativeError(Exception):
    pass


class NativeCore(object):
    """retopokit_core 的 ctypes 包裝。任何錯誤都丟 NativeError，由呼叫端改用 Python。"""

    def __init__(self, path):
        import ctypes as c
        self.path = path
        lib = self.lib = c.CDLL(path)
        dbl, i32, ptr, size = c.POINTER(c.c_double), c.POINTER(c.c_int32), c.c_void_p, c.c_size_t
        lib.rk_core_version.argtypes = []
        lib.rk_core_version.restype = c.c_uint32
        if lib.rk_core_version() != NATIVE_CORE:
            raise NativeError(u"元件版本不符")
        for name, args, res in (
                ("rk_surface_new", [dbl, size, i32, size], ptr),
                ("rk_surface_free", [ptr], None),
                ("rk_surface_closest", [ptr, dbl, size], c.c_int64),
                ("rk_surface_slice", [ptr, dbl, dbl, c.c_double, i32, dbl, size], c.c_int64),
                ("rk_average", [ptr, size, dbl, size, i32, i32, size, i32, size,
                                size, c.c_double, size], c.c_int64),
                ("rk_relax", [ptr, dbl, size, i32, i32, size, i32, size,
                              size, c.c_double], c.c_int64),
                ("rk_unwrap", [dbl, size, i32, size, i32, size, c.c_double, c.c_int32, c.c_int32,
                               c.c_double, dbl, i32, i32, dbl], c.c_int64),
                ("rk_layout", [dbl, size, i32, size, i32, size, i32, i32, c.c_double, c.c_int32, dbl], c.c_int64),
                ("rk_face_template", [c.POINTER(size)], ptr),
                ("rk_face_start", [dbl, c.c_int32, i32, c.c_int32, c.c_int32, c.c_double, i32, dbl, c.c_int32,
                                   c.c_int32], ptr),
                ("rk_face_detail", [dbl, c.c_int32, i32, c.c_int32, dbl, c.c_int32, i32, c.c_int32, i32, c.c_int32,
                                    dbl, c.c_int32], ptr),
                ("rk_face_poll", [ptr, dbl, i32, i32], c.c_int32),
                ("rk_face_count", [ptr, c.c_int32], c.c_int32),
                ("rk_face_points", [ptr, c.c_int32, dbl, c.c_int32], c.c_int32),
                ("rk_face_quads", [ptr, i32, c.c_int32], c.c_int32),
                ("rk_face_info", [ptr, dbl], c.c_int32),
                ("rk_face_error", [ptr, c.c_char_p, c.c_int32], c.c_int32),
                ("rk_face_cancel", [ptr], None),
                ("rk_face_free", [ptr], None)):
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = res

    def average(self, pos, neighbors, ids, iterations, tol=-1.0, surface=None, snap_every=0):
        """pos 的 ids 這些點反覆移到鄰居平均位置。回傳全部點的新位置。"""
        dim = len(pos[0])
        p = _doubles(pos)
        off, idx = _flat_neighbors(neighbors)
        ids = _ints(ids)
        res = self.lib.rk_average(surface.handle if surface else None, dim, _ptr(p), len(pos),
                                  _ptr(off), _ptr(idx), len(idx), _ptr(ids), len(ids),
                                  iterations, tol, snap_every)
        if res < 0:
            raise NativeError(u"average")
        return _rows(p, dim)

    def relax(self, pos, neighbors, ids, iterations, strength, surface=None):
        p = _doubles(pos)
        off, idx = _flat_neighbors(neighbors)
        ids = _ints(ids)
        res = self.lib.rk_relax(surface.handle if surface else None, _ptr(p), len(pos),
                                _ptr(off), _ptr(idx), len(idx), _ptr(ids), len(ids),
                                iterations, strength)
        if res < 0:
            raise NativeError(u"relax")
        return _rows(p, 3)


    def unwrap(self, points, counts, ids, stretch, symmetric=True, kind=1, seconds=30.0):
        """自動拆 UV。counts 是每個面幾個角，ids 是攤平的頂點索引。
        kind：0 不分組、1 自動判斷、2 人物動物依部位、3 道具依板件。
        回傳 (每個面角的 UV, 每個面屬於第幾片, 片數, 平均拉伸, 每個面屬於哪一組)。"""
        p, cnt, idx = _doubles(points), _ints(counts), _ints(ids)
        uv = _doubles([(0.0, 0.0)]) * len(idx)
        chart, part = _ints([0]) * len(cnt), _ints([0]) * len(cnt)
        mean = _doubles([(0.0,)])
        n = self.lib.rk_unwrap(_ptr(p), len(points), _ptr(cnt), len(cnt), _ptr(idx), len(idx),
                               stretch, 1 if symmetric else 0, int(kind), seconds,
                               _ptr(uv), _ptr(chart), _ptr(part), _ptr(mean))
        if n < 0:
            raise NativeError(u"unwrap")
        return _rows(uv, 2), list(chart), n, mean[0], list(part)

    def layout(self, points, counts, ids, uv, owner=None, names=None, gap=0.004, turn=True):
        """排版：每片轉正、3D 相連的片排在旁邊、大小統一，排進 0～1。uv 是每個面角的座標。
        owner：每個面屬於哪個物件；names：每個面角的 UV 編號（沒給就看座標）；gap：間距佔貼圖邊長的比例。
        回傳 (每個面角的新座標, 片數)。"""
        p, cnt, idx, u = _doubles(points), _ints(counts), _ints(ids), _doubles(uv)
        own = _ints(owner if owner is not None else [0] * len(cnt))
        ref = _ints(names) if names is not None else None
        n = self.lib.rk_layout(_ptr(p), len(points), _ptr(cnt), len(cnt), _ptr(idx), len(idx), _ptr(own),
                               _ptr(ref) if ref is not None else None, gap, 1 if turn else 0, _ptr(u))
        if n < 0:
            raise NativeError(u"layout")
        return _rows(u, 2), n

    def face_template(self):
        """自動做頭的模板：每種密度的面和選取集、標記點在哪些頂點。"""
        import ctypes as c
        n = c.c_size_t()
        data = self.lib.rk_face_template(c.byref(n))
        return json.loads(c.string_at(data, n.value).decode("ascii"))


class NativeSurface(object):
    """高模在 Rust 那邊的副本：找最近點、切片。"""

    handle = None

    def __init__(self, core, points, tris):
        self.core = core
        self.cap = 4096
        p, t = _doubles(points), _ints(tris)
        self.handle = core.lib.rk_surface_new(_ptr(p), len(points), _ptr(t), len(tris) // 3)
        if not self.handle:
            raise NativeError(u"surface")

    def __del__(self):
        if self.handle:
            self.core.lib.rk_surface_free(self.handle)
            self.handle = None

    def closest(self, points):
        """回傳每個點在表面上的最近點。"""
        p = _doubles(points)
        if self.core.lib.rk_surface_closest(self.handle, _ptr(p), len(points)) < 0:
            raise NativeError(u"closest")
        return _rows(p, 3)

    def slice(self, center, normal, radius):
        """回傳 [(邊, 交點, 邊, 交點), ...]，邊是 (小索引, 大索引)。"""
        c, n = _doubles([center]), _doubles([normal])
        while True:
            keys = _ints([0]) * (self.cap * 4)
            pts = _doubles([(0.0,)]) * (self.cap * 6)
            count = self.core.lib.rk_surface_slice(self.handle, _ptr(c), _ptr(n), radius,
                                                   _ptr(keys), _ptr(pts), self.cap)
            if count < 0:
                raise NativeError(u"slice")
            if count <= self.cap:
                break
            self.cap = count
        k, p = _rows(keys[:count * 4], 2), _rows(pts[:count * 6], 3)
        return [(k[i], p[i], k[i + 1], p[i + 1]) for i in range(0, count * 2, 2)]


class FaceJob(object):
    """自動做頭的一次計算，在元件自己的執行緒跑，介面用 poll 問進度。點都是攤平的 x, y, z。"""

    RUNNING, DONE, FAILED, CANCELLED = range(4)
    PREVIEW, CAGE, FULL, QUADS = range(4)

    def __init__(self, core, handle):
        self.lib = core.lib
        self.handle = handle
        if not handle:
            raise NativeError(u"讀不懂這個模型的資料")

    @classmethod
    def fit(cls, core, points, tris, level=1, yaw=None, marks=None, symmetry=0):
        """points 是 array('d')，tris 是 array('i')，marks 是 {模板頂點: (x, y, z)}。
        yaw 是臉朝哪邊（弧度），None 就自動找；symmetry：0 自動判斷、1 強制對稱、2 保留左右差異。"""
        ids = _ints(sorted(marks or {}))
        pos = _doubles([marks[i] for i in ids])
        return cls(core, core.lib.rk_face_start(
            _ptr(points), len(points) // 3, _ptr(tris), len(tris) // 3, level,
            float("nan") if yaw is None else yaw, _ptr(ids), _ptr(pos), len(ids), symmetry))

    @classmethod
    def detail(cls, core, points, tris, cage, counts, connects, trust, levels=2):
        """把低模細分 levels 次，再貼到雕刻上。"""
        return cls(core, core.lib.rk_face_detail(
            _ptr(points), len(points) // 3, _ptr(tris), len(tris) // 3, _ptr(cage), len(cage) // 3,
            _ptr(counts), len(counts), _ptr(connects), len(connects), _ptr(trust), levels))

    def poll(self):
        """(狀態, 完成比例, 第幾步, 預覽的編號)。編號變了才需要重畫預覽。"""
        import ctypes as c
        done, step, serial = c.c_double(), c.c_int32(), c.c_int32()
        state = self.lib.rk_face_poll(self.handle, c.byref(done), c.byref(step), c.byref(serial))
        return state, done.value, step.value, serial.value

    def points(self, what):
        n = self.lib.rk_face_count(self.handle, what)
        out = _doubles([(0.0,)]) * (n * 3)
        return out[:min(n, self.lib.rk_face_points(self.handle, what, _ptr(out), n)) * 3]

    def quads(self):
        n = self.lib.rk_face_count(self.handle, self.QUADS)
        out = _ints([0]) * (n * 4)
        self.lib.rk_face_quads(self.handle, _ptr(out), n)
        return out

    def info(self):
        a = _doubles([(0.0,) * 4])
        self.lib.rk_face_info(self.handle, _ptr(a))
        return {"symmetric": bool(a[0]), "unsure": bool(a[1]), "scale": a[2], "yaw": a[3]}

    def error(self):
        import ctypes
        buf = ctypes.create_string_buffer(64)
        n = self.lib.rk_face_error(self.handle, buf, len(buf))
        return buf.raw[:n].decode("ascii", "replace")

    def cancel(self):
        self.lib.rk_face_cancel(self.handle)

    def free(self):
        """還在算就先取消，等執行緒停下來再釋放。"""
        if self.handle:
            self.lib.rk_face_free(self.handle)
            self.handle = None

    __del__ = free


_NATIVE = {"core": None, "error": u"", "enabled": True}


def load_native():
    """找元件並載入。回傳有沒有成功，失敗原因放在 _NATIVE["error"]。"""
    _NATIVE["core"] = None
    name = native_filename()
    if not name:
        _NATIVE["error"] = u"這個作業系統沒有提供元件"
        return False
    if "__file__" not in globals():  # 整份貼進 Script Editor 執行時，不知道檔案在哪
        _NATIVE["error"] = u"要用 import retopokit 的方式開啟才能載入"
        return False
    # 安裝後放在 retopokit.py 旁邊；直接用 GitHub 下載的資料夾時在 native/bin
    for folder in (_module_dir(), os.path.join(_module_dir(), "native", "bin")):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            _NATIVE["core"] = NativeCore(path)
            _NATIVE["error"] = u""
            return True
        except Exception as e:
            _NATIVE["error"] = u"載入失敗：%s" % e
            return False
    _NATIVE["error"] = u"還沒安裝"
    return False


def native_core():
    """目前要用的 Rust 元件；沒有或被關掉時是 None。"""
    return _NATIVE["core"] if _NATIVE["enabled"] else None


def use_native(value):
    _NATIVE["enabled"] = bool(value)
    if IN_MAYA:
        cmds.optionVar(intValue=(NATIVE_OPTVAR, 1 if value else 0))


def _native_failed(e):
    """執行中出錯：這次開啟期間都改用 Python，不要每個動作都再錯一次。"""
    _NATIVE["core"] = None
    _NATIVE["error"] = u"執行時出錯（%s），已改用 Python" % e
    if IN_MAYA:
        cmds.warning(u"[RetopoKit] Rust 加速元件%s" % _NATIVE["error"])


def _native_surface(snap):
    """snap 是 Surface.snap、而且那個高模有 Rust 副本時，回傳副本。"""
    return getattr(getattr(snap, "__self__", None), "native", None)


try:
    if IN_MAYA and cmds.optionVar(exists=NATIVE_OPTVAR):
        _NATIVE["enabled"] = bool(cmds.optionVar(q=NATIVE_OPTVAR))
except Exception:
    pass
load_native()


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


def _link_segments(segs, edge_pt, keep_fn):
    """過濾交點後把線段串起來。segs：[(邊, 邊), ...]；edge_pt：{邊: 交點}。"""
    if keep_fn is not None:
        keep = dict((k, bool(keep_fn(p))) for k, p in edge_pt.items())
        segs = [(a, b) for a, b in segs if keep[a] and keep[b]]
    return [([edge_pt[k] for k in keys], closed) for keys, closed in chain_segments(segs)]


def slice_mesh(points, tris, center, normal, radius,
               np_pts=None, np_tris=None, keep_fn=None, native=None):
    """用平面（過 center、法向 normal）切三角網格，只看 center 半徑 radius 內的三角形。
    points：[(x,y,z), ...]；tris：扁平的頂點索引 [a,b,c, a,b,c, ...]
    keep_fn(point) -> bool：可選，過濾交點（例如只留在畫線範圍內的）。
    native：可選，同一個網格的 NativeSurface。
    回傳 [(點列表, closed), ...]"""
    if native is not None and native_core():
        try:
            edge_pt = {}
            segs = []
            for ka, pa, kb, pb in native.slice(center, normal, radius):
                edge_pt.setdefault(ka, pa)
                edge_pt.setdefault(kb, pb)
                segs.append((ka, kb))
            return _link_segments(segs, edge_pt, keep_fn)
        except Exception as e:
            _native_failed(e)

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
        if len(keys) == 2:
            segs.append((keys[0], keys[1]))
    return _link_segments(segs, edge_pt, keep_fn)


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
    core = native_core()
    surface = _native_surface(snap)
    if core and movable and (snap is None or surface):
        try:
            res = core.relax(positions, neighbors, movable, max(1, iterations), strength, surface)
            return dict((i, res[i]) for i in movable)
        except Exception as e:
            _native_failed(e)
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


def _native_average(cur, nbrs, interior, iterations, tol=-1.0, snap=None, snap_every=0):
    """用 Rust 把內部的點移到鄰居平均位置。cur：{索引: 座標}；nbrs：{索引: 鄰居集合}。
    回傳 {索引: 新座標}；這次不能用 Rust 就回傳 None。"""
    core = native_core()
    surface = _native_surface(snap)
    if not core or not interior or (snap is not None and not surface):
        return None
    try:
        keys = list(cur)
        order = dict((k, i) for i, k in enumerate(keys))
        res = core.average([cur[k] for k in keys],
                           [[order[j] for j in nbrs.get(k, ())] for k in keys],
                           [order[k] for k in interior], iterations, tol, surface, snap_every)
        return dict(zip(keys, res))
    except Exception as e:
        _native_failed(e)
        return None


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
    res = _native_average(cur, nbrs, interior, iterations, tol)
    if res is not None:
        return res, None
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


def tri_stretch(p3, p2):
    """三角形從 3D 到 UV 的 (大, 小) 兩個方向的縮放，翻面時小的是負的；3D 沒有面積時回傳 None。"""
    ab, ac = v_sub(p3[1], p3[0]), v_sub(p3[2], p3[0])
    l = v_len(ab)
    if l <= 1e-12:
        return None
    x = v_dot(ab, ac) / l
    y2 = v_dot(ac, ac) - x * x
    if y2 <= 1e-12 * l * l:
        return None
    y = math.sqrt(y2)
    a = ((p2[1][0] - p2[0][0]) / l, (p2[1][1] - p2[0][1]) / l)
    b = ((p2[2][0] - p2[0][0] - a[0] * x) / y, (p2[2][1] - p2[0][1] - a[1] * x) / y)
    q = math.hypot(a[0] + b[1], a[1] - b[0])
    p = math.hypot(a[0] - b[1], a[1] + b[0])
    return 0.5 * (q + p), 0.5 * (q - p), 0.5 * l * y


def shell_quality(pos, faces, points):
    """回傳 (平均拉伸, 翻面的面數)。拉伸不管整體大小，1 是完全沒變形。
    pos：{UV 索引: (u, v)}；points：{UV 索引: 3D 位置}。"""
    data = []
    signed = 0.0
    for f in faces:
        for i in range(1, len(f) - 1):
            t = (f[0], f[i], f[i + 1])
            r = tri_stretch([points[k] for k in t], [pos[k] for k in t])
            if r:
                data.append(r)
                signed += r[0] * r[1] * r[2]
    area = sum(d[2] for d in data)
    uv_area = sum(d[0] * abs(d[1]) * d[2] for d in data)
    if area <= 0 or uv_area <= 0:
        return 99.0, len(data)
    k = math.sqrt(area / uv_area)
    way = 1 if signed >= 0 else -1
    total, flipped = 0.0, 0
    for s1, s2, a in data:
        if s2 * way <= 0:
            flipped += 1
        total += a * min(max(s1 * k, 1.0 / max(abs(s2) * k, 1e-6)), 20.0)
    return total / area, flipped


def grid_coords(faces):
    """四邊面的島 → 每個 UV 在格子裡的 (第幾欄, 第幾列)。不是整齊的格子就回傳 None。
    形狀不用是長方形，L 形、階梯形都可以。"""
    if any(len(f) != 4 for f in faces):
        return None
    edges = {}
    for k, f in enumerate(faces):
        for i in range(4):
            edges.setdefault((f[i], f[(i + 1) % 4]), []).append((k, i))
    if any(len(v) > 1 for v in edges.values()):
        return None  # 有面的方向不一致，或同一條邊用了兩次
    at = {}
    done = set()
    todo = [(0, dict(zip(faces[0], ((0, 0), (1, 0), (1, 1), (0, 1)))))]
    while todo:
        k, corner = todo.pop()
        if any(at.get(v, c) != c for v, c in corner.items()):
            return None  # 繞一圈回來對不上（有極點，或是沒切開的管子）
        at.update(corner)
        if k in done:
            continue
        done.add(k)
        f = faces[k]
        for i in range(4):
            a, b = f[i], f[(i + 1) % 4]
            for g, j in edges.get((b, a), ()):
                if g in done:
                    continue
                h = faces[g]
                (px, py), (qx, qy) = at[b], at[a]  # h 從 b 走到 a，裡面在左手邊
                nx, ny = -(qy - py), qx - px
                todo.append((g, {h[j]: (px, py), h[(j + 1) % 4]: (qx, qy),
                                 h[(j + 2) % 4]: (qx + nx, qy + ny), h[(j + 3) % 4]: (px + nx, py + ny)}))
    if len(done) != len(faces) or len(set(at.values())) != len(at):
        return None
    ox, oy = min(c[0] for c in at.values()), min(c[1] for c in at.values())
    return dict((v, (c[0] - ox, c[1] - oy)) for v, c in at.items())


def _grid_sizes(coords, faces, points):
    """每一欄的寬、每一列的高：那一欄（列）所有邊的 3D 長度平均。"""
    cols, rows, seen = {}, {}, set()
    for f in faces:
        for i in range(4):
            a, b = f[i], f[(i + 1) % 4]
            k = (min(a, b), max(a, b))
            if k in seen:
                continue
            seen.add(k)
            (xa, ya), (xb, yb) = coords[a], coords[b]
            d = v_dist(points[a], points[b])
            if ya == yb:
                cols.setdefault(min(xa, xb), []).append(d)
            else:
                rows.setdefault(min(ya, yb), []).append(d)
    mean = lambda t: [sum(t[i]) / len(t[i]) for i in range(max(t) + 1)]
    return mean(cols), mean(rows)


def _run_sum(sizes):
    out = [0.0]
    for v in sizes:
        out.append(out[-1] + v)
    return out


def grid_square(coords, faces, points, equal=False):
    """格子 → 橫平豎直的長方格，欄寬列高照 3D 的長度；equal 為真時每格一樣大。"""
    cols, rows = _grid_sizes(coords, faces, points)
    if equal:
        cols = [sum(cols) / len(cols)] * len(cols)
        rows = [sum(rows) / len(rows)] * len(rows)
    x, y = _run_sum(cols), _run_sum(rows)
    return dict((v, (x[c[0]], y[c[1]])) for v, c in coords.items())


def grid_taper(coords, faces, points, axis):
    """格子 → 拉直，但保留寬窄（例如一頭尖的髮片）。axis=0 讓橫排保持真正的寬度，1 是直排。"""
    flip = (lambda c: c) if axis == 0 else (lambda c: (c[1], c[0]))
    lines = {}
    for v, c in coords.items():
        i, j = flip(c)
        lines.setdefault(j, []).append((i, v))
    cols, rows = _grid_sizes(coords, faces, points)
    y = _run_sum(rows if axis == 0 else cols)
    out = {}
    for j, line in lines.items():
        line.sort()
        if [i for i, _ in line] != list(range(line[0][0], line[0][0] + len(line))):
            return None  # 中間斷開的形狀不適用
        x = _run_sum([v_dist(points[line[k][1]], points[line[k + 1][1]]) for k in range(len(line) - 1)])
        for (_, v), u in zip(line, x):
            out[v] = flip((u - x[-1] * 0.5, y[j]))
    return out


def upright_shell(pos):
    """把島轉到最省空間的角度，形狀不變。"""
    pts = sorted(set(pos.values()))
    if len(pts) < 3:
        return dict(pos)

    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    hull = half(pts) + half(reversed(pts))
    best = None
    for i in range(len(hull)):
        (ax, ay), (bx, by) = hull[i - 1], hull[i]
        a = -math.atan2(by - ay, bx - ax)
        a -= round(a / (math.pi / 2)) * (math.pi / 2)  # 只轉不到 45 度，方向才不會亂掉
        c, s = math.cos(a), math.sin(a)
        us = [c * p[0] - s * p[1] for p in hull]
        vs = [s * p[0] + c * p[1] for p in hull]
        size = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or size < best[0] - 1e-12:
            best = (size, c, s)
    _, c, s = best
    return dict((k, (c * p[0] - s * p[1], s * p[0] + c * p[1])) for k, p in pos.items())


BOX_STRETCH = 1.3  # 方正化後平均拉伸超過這個就不硬拉成長方形


def square_shell(pos, faces, points, equal=False, chosen=False):
    """把一個島整成方正的，但不讓它明顯變形、翻面。
    chosen：使用者有選這個島（沒選的話只處理四邊面格子）。
    回傳 (新的 UV, 做法)；做法是 "grid"、"taper"、"box"、"upright"，不處理時是 (None, 原因)。"""
    coords = grid_coords(faces)
    if coords:
        flat = grid_square(coords, faces, points, equal)
        if equal:
            new, how = flat, "grid"  # 使用者指定每格一樣大
        else:
            tries = [(shell_quality(flat, faces, points)[0], "grid", flat)]
            if tries[0][0] > BOX_STRETCH:
                for axis in (0, 1):
                    t = grid_taper(coords, faces, points, axis)
                    if t:
                        q, bad = shell_quality(t, faces, points)
                        if not bad:
                            tries.append((q, "taper", t))
            q, how, new = min(tries, key=lambda t: t[0])
            if q > max(BOX_STRETCH, shell_quality(pos, faces, points)[0]) + 0.05:
                new = None
    else:
        new = None
        if not chosen:
            return None, u"不是四邊面格子"
        before = shell_quality(pos, faces, points)[0]
        box, _ = box_shell(pos, faces, equal_spacing=False)
        if box:
            q, bad = shell_quality(box, faces, points)
            if not bad and q <= max(1.0 + (before - 1.0) * 1.3, 1.2):
                new, how = box, "box"
    if new is None:
        if not chosen:
            return None, u"拉成長方形會變形"
        new, how = upright_shell(pos), "upright"
        return _fit_shell(new, pos, faces, points, keep=True), how
    return _fit_shell(new, pos, faces, points), how


def _fit_shell(new, old, faces, points, keep=False):
    """放回原本的位置和大小（貼圖密度不變），橫直方向和翻轉也跟原本一樣。"""
    def area(p):
        return sum(p[f[i]][0] * p[f[(i + 1) % len(f)]][1] - p[f[i]][1] * p[f[(i + 1) % len(f)]][0]
                   for f in faces for i in range(len(f))) * 0.5
    a_old, a_new = area(old), area(new)
    k = 1.0 if keep or not a_new else math.sqrt(abs(a_old / a_new)) or 1.0
    keys = list(old)
    if a_old * a_new < 0:  # 原本是翻面的（例如左右共用貼圖），就維持翻面
        new = dict((i, (-new[i][0], new[i][1])) for i in keys)
    mid = lambda p: (sum(p[i][0] for i in keys) / len(keys), sum(p[i][1] for i in keys) / len(keys))
    (ox, oy), (nx, ny) = mid(old), mid(new)
    if not keep:
        # 轉 0／90／180／270 度裡最接近原本方向的
        c = sum((new[i][0] - nx) * (old[i][0] - ox) + (new[i][1] - ny) * (old[i][1] - oy) for i in keys)
        s = sum((new[i][0] - nx) * (old[i][1] - oy) - (new[i][1] - ny) * (old[i][0] - ox) for i in keys)
        t = int(round(math.atan2(s, c) / (math.pi / 2))) % 4
        co, si = ((1, 0), (0, 1), (-1, 0), (0, -1))[t]
        new = dict((i, (co * new[i][0] - si * new[i][1], si * new[i][0] + co * new[i][1])) for i in keys)
        nx, ny = mid(new)
    lo = [min(old[i][n] for i in keys) for n in (0, 1)]
    hi = [max(old[i][n] for i in keys) for n in (0, 1)]
    nlo = [min(new[i][n] for i in keys) for n in (0, 1)]
    nhi = [max(new[i][n] for i in keys) for n in (0, 1)]
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    mx, my = (nlo[0] + nhi[0]) / 2, (nlo[1] + nhi[1]) / 2
    return dict((i, (cx + (new[i][0] - mx) * k, cy + (new[i][1] - my) * k)) for i in keys)


def _box_of(pos, ids):
    us, vs = [pos[i][0] for i in ids], [pos[i][1] for i in ids]
    return min(us), min(vs), max(us), max(vs)


def new_collisions(before, after):
    """外框原本沒碰到、現在碰到的島有幾對，加上跑出 0～1 的島。before、after：{島: 外框}。"""
    def hit(a, b):
        e = 1e-6
        return a[0] < b[2] - e and b[0] < a[2] - e and a[1] < b[3] - e and b[1] < a[3] - e
    keys = sorted(after)
    n = sum(1 for i, a in enumerate(keys) for b in keys[i + 1:]
            if (before[a] != after[a] or before[b] != after[b])
            and hit(after[a], after[b]) and not hit(before[a], before[b]))
    inside = lambda b: b[0] >= -1e-4 and b[1] >= -1e-4 and b[2] <= 1.0001 and b[3] <= 1.0001
    return n + sum(1 for a in keys if inside(before[a]) and not inside(after[a]))


def snap_points(snap, points):
    """一次把很多點貼回表面；有 Rust 副本就整批交給它。"""
    surface = _native_surface(snap)
    if surface and native_core():
        try:
            return surface.closest(points)
        except Exception as e:
            _native_failed(e)
    return [snap(p) for p in points]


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
            new = dict(zip(new, snap_points(snap, list(new.values()))))
        src.update(new)
    new = dict((v, src[v]) for v in new)

    nbrs = {}
    for (a, b) in uv_edges_from_faces(faces):
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    cur = dict(pos)
    cur.update(new)
    interior = [v for v in pos if v not in new]
    res = _native_average(cur, nbrs, interior, iterations, snap=snap, snap_every=snap_every)
    if res is not None:
        return dict((v, res[v]) for v in pos)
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


def subject_bounds(get_pixel, w, h, tol=40):
    """找出圖上角色的範圍（去掉背景）。get_pixel(x, y) -> (r, g, b, a)。
    背景用四個角的顏色判斷；透明像素也算背景。回傳 (x0, y0, x1, y1)，0～1、y 從上往下。"""
    corners = [get_pixel(0, 0), get_pixel(w - 1, 0), get_pixel(0, h - 1), get_pixel(w - 1, h - 1)]
    opaque = [c for c in corners if c[3] > 20]
    bg = tuple(sum(c[i] for c in opaque) / len(opaque) for i in range(3)) if opaque else None
    x0, y0, x1, y1 = w, h, -1, -1
    for y in range(h):
        for x in range(w):
            r, g, b, a = get_pixel(x, y)
            if a <= 20:
                continue
            if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) <= tol:
                continue
            if x < x0:
                x0 = x
            if x > x1:
                x1 = x
            if y < y0:
                y0 = y
            if y > y1:
                y1 = y
    if x1 < 0:
        return None
    return (x0 / float(w), y0 / float(h), (x1 + 1) / float(w), (y1 + 1) / float(h))


def ref_plane_layout(img_w, img_h, bounds, height, center_h, base_y, flip=False):
    """算參考圖大小和位置，讓圖上角色的高度＝height、腳底在 base_y、水平置中在 center_h。
    回傳 (平面寬, 平面高, 水平位移, 平面中心 y)。水平位移是沿著平面自己的左右方向。"""
    bx0, by0, bx1, by1 = bounds or (0.0, 0.0, 1.0, 1.0)
    sub_h = max(by1 - by0, 1e-4)
    ph = height / sub_h
    pw = ph * img_w / float(max(img_h, 1))
    off = ((bx0 + bx1) * 0.5 - 0.5) * pw
    if flip:
        off = -off
    cy = base_y - (0.5 - by1) * ph
    return pw, ph, center_h - off, cy


SCAN_SKIP = set(n.lower() for n in (
    "AppData", "Application Data", "Library", "Windows", "Program Files", "Program Files (x86)",
    "ProgramData", "node_modules", "__pycache__", "site-packages", "System Volume Information",
    "Recovery", "PerfLogs", "Applications", "System", "usr", "bin", "proc", "dev", "tmp", "var",
    "Autodesk", "cache", "Caches", "Temp"))


def find_maya_projects(roots, max_depth=5, should_stop=None, on_found=None, time_limit=25.0):
    """在 roots 底下找 Maya 專案（含 workspace.mel 的資料夾）。
    roots：[(路徑, 最深幾層)] 或路徑列表。找到專案就不再往它裡面找。回傳專案路徑列表。"""
    import os
    import time
    t0 = time.time()
    found = []
    seen = set()
    queue = []
    for r in roots:
        path, depth = (r if isinstance(r, tuple) else (r, max_depth))
        if path and os.path.isdir(path):
            queue.append((os.path.abspath(path), 0, depth))
    while queue:
        if (should_stop and should_stop()) or time.time() - t0 > time_limit:
            break
        path, d, limit = queue.pop(0)
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        if os.path.isfile(os.path.join(path, "workspace.mel")):
            found.append(path)
            if on_found:
                on_found(path)
            continue
        if d >= limit:
            continue
        try:
            entries = list(os.scandir(path))
        except Exception:
            continue
        for e in entries:
            try:
                if not e.is_dir(follow_symlinks=False):
                    continue
            except Exception:
                continue
            n = e.name
            if n.startswith(".") or n.startswith("$") or n.lower() in SCAN_SKIP:
                continue
            queue.append((e.path, d + 1, limit))
    return found


def read_sourceimages_rule(project_root):
    """從 workspace.mel 讀 sourceImages 規則，沒有就用 sourceimages。"""
    import os
    try:
        with open(os.path.join(project_root, "workspace.mel"), encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        m = re.search(r'workspace\s+-fr\s+"sourceImages"\s+"([^"]*)"', txt)
        if m and m.group(1).strip():
            return m.group(1).strip()
    except Exception:
        pass
    return "sourceimages"


def ellipsoid_normals(points, inv_matrix_rows, normals=None, strength=1.0):
    """球形法線：把每個點換到單位球空間，球面法線再轉回世界空間。
    points：[(x,y,z)]；inv_matrix_rows：法線球世界矩陣的反矩陣（4x4，Maya 列向量慣例）；
    normals：原本法線（用來和球形法線混合）。回傳 [(nx,ny,nz)]。"""
    m = inv_matrix_rows
    out = []
    for k, p in enumerate(points):
        # 點換到球的區域空間（p * M^-1）
        lx = p[0] * m[0][0] + p[1] * m[1][0] + p[2] * m[2][0] + m[3][0]
        ly = p[0] * m[0][1] + p[1] * m[1][1] + p[2] * m[2][1] + m[3][1]
        lz = p[0] * m[0][2] + p[1] * m[1][2] + p[2] * m[2][2] + m[3][2]
        # 法線用反轉置矩陣：n * (M^-1)^T
        nx = lx * m[0][0] + ly * m[0][1] + lz * m[0][2]
        ny = lx * m[1][0] + ly * m[1][1] + lz * m[1][2]
        nz = lx * m[2][0] + ly * m[2][1] + lz * m[2][2]
        n = v_norm((nx, ny, nz))
        if normals is not None and strength < 1.0:
            n = v_norm(v_lerp(normals[k], n, strength))
        out.append(n)
    return out


def saccade_expression(obj, seed, amp, rate):
    """眼球微動的 MEL 表達式：每段時間跳到一個新的小角度並停住（快速跳、慢慢停）。
    用 rotateAxis，不會蓋掉控制器原本的旋轉動畫；rkSaccade 屬性（0～1）可以 key 來開關。"""
    return (
        "float $w = {o}.rkSaccade;\n"
        "float $t = time * {r} + {s};\n"
        "float $k = floor($t);\n"
        "float $f = $t - $k;\n"
        "float $b = smoothstep(0, 0.12, $f);\n"
        "float $py = noise($k - 1 + {s}) * {a};\n"
        "float $cy = noise($k + {s}) * {a};\n"
        "float $px = noise(($k - 1) * 1.7 + {s} + 31) * {a} * 0.6;\n"
        "float $cx = noise($k * 1.7 + {s} + 31) * {a} * 0.6;\n"
        "{o}.rotateAxisY = ($py + ($cy - $py) * $b) * $w;\n"
        "{o}.rotateAxisX = ($px + ($cx - $px) * $b) * $w;\n"
    ).format(o=obj, s=float(seed), a=float(amp), r=float(rate))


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
        self.native = None
        if np is not None:
            self.np_pts = np.array(self.points, dtype=float)
            self.np_tris = np.array(self.tris, dtype=np.int64).reshape(-1, 3)

        bb = cmds.exactWorldBoundingBox(transform)
        self.diag = math.sqrt((bb[3] - bb[0]) ** 2 + (bb[4] - bb[1]) ** 2 + (bb[5] - bb[2]) ** 2) or 1.0

        self._mi = None
        self._mode = None
        self._init_intersector()
        self.init_native()

    def init_native(self):
        """建立 Rust 副本。先拿一批點比對：Rust 找到的點要真的在 Maya 的表面上，
        而且不比 Maya 找到的遠，才會使用。
        （不要求完全一樣：三軸縮放不同時，Maya 找到的不一定是最近的點。）"""
        core = native_core()
        if not core:
            return
        try:
            native = NativeSurface(core, self.points, self.tris)
        except Exception as e:
            _native_failed(e)
            return
        n = len(self.points)
        d = self.diag * 0.02
        tests = [v_add(self.points[(k * 7919) % n],
                       (d * math.sin(k * 1.7), d * math.sin(k * 2.9 + 1), d * math.sin(k * 4.3 + 2)))
                 for k in range(24)]
        tol = self.diag * 1e-4
        try:
            ok = all(v_dist(t, q) < v_dist(t, self._closest_fn(t)[0]) + tol
                     and v_dist(q, self._closest_fn(q)[0]) < tol
                     for t, q in zip(tests, native.closest(tests)))
        except Exception:
            ok = False
        if ok:
            self.native = native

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
        if self.native and native_core():
            try:
                return self.native.closest([p])[0]
            except Exception as e:
                _native_failed(e)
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
        self.sil_restore = {}
        self.normal_targets = []
        self.ref_project = None   # 三視圖圖片要放的專案（None = Maya 目前專案）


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
                        surf.np_pts, surf.np_tris, keep_fn=keep, native=surf.native)
    best = pick_chain(chains, center, radius)
    if not best:
        return None, False, u"這條線沒切到東西，試著畫長一點、整條橫跨過去"
    pts, closed = best
    ring = resample_polyline(pts, n_seg, closed)
    if not ring:
        return None, False, u"切出來的形狀太小"
    ring = snap_points(surf.snap, ring)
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


def _write_vertices_batch(mesh, new_pos):
    """用一個 setAttr 寫完全部的點（寫在頂點微調值 pnts，可以復原），比逐點快很多。
    寫完讀回來核對，不一樣就回傳 False，由呼叫端改成逐點寫。"""
    try:
        dag = _dag(_mesh_shape(mesh))
        shape = dag.fullPathName()
        inv = dag.inclusiveMatrixInverse()
        local = om.MFnMesh(dag).getPoints(om.MSpace.kObject)
        lo, hi = min(new_pos), max(new_pos)
        attr = "%s.pnts[%d:%d]" % (shape, lo, hi)
        tweaks = cmds.getAttr(attr)
        if len(tweaks) != hi - lo + 1:
            return False
        flat = []
        for i, (x, y, z) in enumerate(tweaks, lo):
            if i in new_pos:
                p = om.MPoint(*new_pos[i]) * inv
                x += p.x - local[i].x
                y += p.y - local[i].y
                z += p.z - local[i].z
            flat += (x, y, z)
        cmds.setAttr(attr, *flat)
        now = om.MFnMesh(_dag(shape)).getPoints(om.MSpace.kWorld)
        tol = 1e-5 * max(1.0, max(abs(c) for p in new_pos.values() for c in p))
        return all(v_dist((now[i].x, now[i].y, now[i].z), p) < tol for i, p in new_pos.items())
    except Exception:
        return False


def _write_vertices(mesh, new_pos, chunk):
    if not new_pos:
        return
    cmds.undoInfo(openChunk=True, chunkName=chunk)
    try:
        if not _write_vertices_batch(mesh, new_pos):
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
    new = dict(zip(ids, snap_points(surf.snap, [pos[i] for i in ids])))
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
            node = (cmds.listRelatives(node, parent=True, path=True) or [node])[0]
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
    if STATE.surface.native:
        speed = u"（Rust 加速）"
    elif np is not None:
        speed = u"（numpy 加速）"
    else:
        speed = u"（沒有 numpy，Contours 會慢一點）"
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


def _font_scale():
    try:
        if IN_MAYA and cmds.optionVar(exists=FONT_OPTVAR):
            return min(2.0, max(0.7, float(cmds.optionVar(q=FONT_OPTVAR))))
    except Exception:
        pass
    return 1.0


def _fs(px):
    """依「文字大小」設定換算字級／高度（像素）。"""
    return int(round(px * _font_scale()))


def _scale_css(css):
    return re.sub(r"font-size:\s*(\d+)px", lambda m: "font-size: %dpx" % _fs(int(m.group(1))), css)


def _set_auto_check(value):
    cmds.optionVar(intValue=(UPDATE_OPTVAR, 1 if value else 0))


def native_status():
    """給介面看的一句話。"""
    if not _NATIVE["core"]:
        return u"未使用：%s。目前用 Python 計算會比較慢，一鍵拆 UV 用的是 Maya 內建的切法，自動做頭不能用。" % _NATIVE["error"]
    if not _NATIVE["enabled"]:
        return u"已安裝，但關閉中。目前用 Python 計算。"
    return u"使用中。"


def _native_entry(info):
    """version.json 裡這台電腦能用的元件；沒有或版本對不上就回傳 None。"""
    native = (info or {}).get("native") or {}
    if native.get("core") != NATIVE_CORE:
        return None
    return (native.get("files") or {}).get(native_platform()[0])


def _remove_old_natives():
    """刪掉其他版號的舊元件；還在使用中的刪不掉，留到下次。"""
    for name in os.listdir(_module_dir()):
        if re.match(r"retopokit_core_v\d+_\w+\.(dll|dylib|so)$", name) and name != native_filename():
            try:
                os.remove(os.path.join(_module_dir(), name))
            except OSError:
                pass


def _install_native(entry):
    """下載元件，核對 SHA-256 後放到 retopokit.py 旁邊並載入。失敗時丟例外。"""
    import hashlib
    data = _fetch(UPDATE_BASE + entry["path"], timeout=30)
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise RuntimeError(u"下載的檔案不完整，請稍後再試")
    path = os.path.join(_module_dir(), native_filename())
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    if not load_native():
        raise RuntimeError(_NATIVE["error"])
    _remove_old_natives()


def _native_install_clicked(info):
    """設定分頁的按鈕：安裝並回報結果。"""
    entry = _native_entry(info)
    if not entry:
        cmds.confirmDialog(title=u"RetopoKit", button=["OK"], message=(
            u"連不到更新伺服器，請檢查網路" if info is None else u"目前沒有適合這台電腦的元件"))
        return
    try:
        _install_native(entry)
    except Exception as e:
        cmds.confirmDialog(title=u"RetopoKit", message=u"Rust 加速元件安裝失敗：%s" % e, button=["OK"])
        return
    if STATE.surface:
        STATE.surface.init_native()
    _notify("native")
    _info(u"Rust 加速元件已安裝")


def offer_native():
    """剛更新完時呼叫：新版需要新元件的話，問要不要一起裝。"""
    if not _NATIVE["core"]:
        _fetch_info(_offer_native)


def _offer_native(info):
    """還沒裝元件時問一次；選「之後再說」就不再問，設定分頁隨時可以裝。"""
    entry = _native_entry(info)
    if not entry or _NATIVE["core"] or os.path.exists(os.path.join(_module_dir(), native_filename())):
        return
    if cmds.optionVar(exists=NATIVE_ASKED_OPTVAR) and cmds.optionVar(q=NATIVE_ASKED_OPTVAR) == NATIVE_CORE:
        return
    cmds.optionVar(intValue=(NATIVE_ASKED_OPTVAR, NATIVE_CORE))
    ans = cmds.confirmDialog(
        title=u"RetopoKit", button=[u"安裝", u"之後再說"], defaultButton=u"安裝",
        cancelButton=u"之後再說", dismissString=u"之後再說",
        message=u"要安裝 Rust 加速元件嗎？（約 %.1f MB）\n\n「自動做頭」和新的「一鍵自動拆 UV」需要它，沒裝就不能自動做頭，拆 UV 會用 Maya 內建的切法。"
                u"平均間距、鬆弛、貼回表面也會快很多。" % (entry.get("size", 0) / 1048576.0))
    if ans == u"安裝":
        _native_install_clicked(info)


def _install_update(remote_version, info):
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
    cmds.evalDeferred("import importlib, retopokit\nimportlib.reload(retopokit)\nretopokit.show(check_update=False)\n"
                      "retopokit.offer_native()")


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
        _offer_native(info)
        return
    msg = u"有新版本 v%s（目前 v%s）\n\n%s\n\n要現在更新嗎？" % (remote, __version__, notes)
    ans = cmds.confirmDialog(title=u"RetopoKit 有新版本", message=msg,
                             button=[u"更新", u"之後再說"], defaultButton=u"更新",
                             cancelButton=u"之後再說", dismissString=u"之後再說")
    if ans == u"更新":
        _install_update(remote, info)


def check_for_updates(silent=False, *_):
    """在背景查 version.json，不會卡住 Maya；有新版才跳視窗。"""
    _fetch_info(lambda info: _on_update_info(info, silent))


def _fetch_info(callback):
    """在背景讀 version.json，讀完回到主執行緒呼叫 callback(info)；讀不到時 info 是 None。"""
    import json
    import threading
    import maya.utils

    def worker():
        try:
            info = json.loads(_fetch(UPDATE_BASE + "version.json").decode("utf-8"))
        except Exception:
            info = None
        maya.utils.executeDeferred(callback, info)

    t = threading.Thread(target=worker)
    t.daemon = True
    t.start()


# ---------------------------------------------------------------------------
# 三視圖參考板
# ---------------------------------------------------------------------------
REF_GRP = "retopoKit_refs_GRP"
REF_VIEWS = {"front": u"正面", "side": u"側面"}
SIL_MAT = "retopoKit_silhouette_MAT"


def project_info():
    """回傳 (圖片要放的專案根目錄, sourceimages 路徑, 是不是預設專案)。
    有在「選擇專案」挑過就用那個，不然用 Maya 目前專案。"""
    import os
    root = STATE.ref_project or cmds.workspace(q=True, rootDirectory=True)
    rule = read_sourceimages_rule(root)
    path = rule if os.path.isabs(rule) else os.path.join(root, rule)
    norm = os.path.normpath(root).replace("\\", "/").lower().rstrip("/")
    is_default = norm.endswith("/projects/default")
    return root, os.path.normpath(path), is_default


def maya_scan_roots():
    """要掃描的位置：最近用過的專案、Maya 專案資料夾、使用者資料夾、其他磁碟。"""
    import os
    import string
    roots = []
    try:
        for p in cmds.optionVar(q="RecentProjectsList") or []:
            roots.append((p, 0))
    except Exception:
        pass
    try:
        cur = cmds.workspace(q=True, rootDirectory=True)
        roots.append((cur, 0))
        roots.append((os.path.dirname(os.path.normpath(cur)), 1))
    except Exception:
        pass
    try:
        roots.append((cmds.internalVar(userWorkspaceDir=True), 2))
    except Exception:
        pass
    roots.append((os.path.expanduser("~"), 5))
    if os.name == "nt":
        for L in string.ascii_uppercase:
            if L == "C":
                continue
            d = "%s:\\" % L
            if os.path.isdir(d):
                roots.append((d, 4))
    else:
        for d in ("/Volumes", "/mnt", "/media"):
            if os.path.isdir(d):
                roots.append((d, 4))
    return roots


def set_ref_project(path, set_maya=True):
    STATE.ref_project = path
    if set_maya:
        try:
            mel.eval('setProject "%s"' % path.replace("\\", "/"))
        except Exception:
            try:
                cmds.workspace(path, openWorkspace=True)
            except Exception as e:
                _warn(u"設定 Maya 專案失敗：%s（圖片還是會放到這個專案）" % e)
    _info(u"圖片會放到：%s" % path)
    _notify("project")


def copy_to_sourceimages(src):
    """把圖片複製到專案的 sourceimages（已經在裡面就直接用；同名但內容不同就改名）。"""
    import os
    import shutil
    import filecmp
    _, dst_dir, _ = project_info()
    if not os.path.isdir(dst_dir):
        os.makedirs(dst_dir)
    src = os.path.abspath(src)
    if os.path.normcase(os.path.dirname(src)) == os.path.normcase(os.path.abspath(dst_dir)):
        return src
    base, ext = os.path.splitext(os.path.basename(src))
    dst = os.path.join(dst_dir, base + ext)
    n = 1
    while os.path.exists(dst):
        try:
            if filecmp.cmp(src, dst, shallow=False):
                return dst
        except Exception:
            pass
        dst = os.path.join(dst_dir, "%s_%d%s" % (base, n, ext))
        n += 1
    shutil.copy2(src, dst)
    return dst


def _image_info(path):
    """讀圖片尺寸，並偵測角色範圍（縮小到 256px 再掃，很快）。"""
    if QtGui is None:
        return None, None, None
    img = QtGui.QImage(path)
    if img.isNull():
        return None, None, None
    w, h = img.width(), img.height()
    bounds = None
    if SETTINGS["ref_detect"]:
        small = img.scaled(256, 256, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        small = small.convertToFormat(QtGui.QImage.Format_ARGB32)
        sw, sh = small.width(), small.height()

        def px(x, y):
            v = small.pixel(x, y)
            return ((v >> 16) & 255, (v >> 8) & 255, v & 255, (v >> 24) & 255)
        bounds = subject_bounds(px, sw, sh)
    return w, h, bounds


def _ref_name(view):
    return "retopoKit_ref_%s" % view


def _ref_target_bbox():
    """角色範圍：優先用選取的網格，其次高模。回傳 bbox 或 None。"""
    objs = [o for o in (cmds.ls(selection=True, objectsOnly=True, type="transform") or [])
            if _mesh_shape(o) and not o.startswith("retopoKit_ref")]
    if not objs and STATE.surface and cmds.objExists(STATE.surface.name):
        objs = [STATE.surface.name]
    if not objs:
        return None
    return cmds.exactWorldBoundingBox(objs)


def ref_fit_to_model(*_):
    bb = _ref_target_bbox()
    if not bb:
        _warn(u"先選角色模型（或設好高模），再按這個")
        return
    SETTINGS["ref_height"] = round(bb[4] - bb[1], 4)
    SETTINGS["ref_base"] = bb[1]
    SETTINGS["ref_cx"] = (bb[0] + bb[3]) * 0.5
    SETTINGS["ref_cz"] = (bb[2] + bb[5]) * 0.5
    SETTINGS["ref_distance"] = 0.0
    _notify("settings")
    ref_relayout()
    _info(u"已把參考圖對齊到模型：高度 %.3g" % SETTINGS["ref_height"])


def _ref_height():
    h = float(SETTINGS["ref_height"])
    if h > 0:
        return h
    bb = _ref_target_bbox()
    return (bb[4] - bb[1]) if bb else 10.0


def _ref_distance(height):
    d = float(SETTINGS["ref_distance"])
    return d if d > 0 else height * 0.6


def _ref_place(view):
    tr = _ref_name(view)
    if not cmds.objExists(tr):
        return
    shape = (cmds.listRelatives(tr, shapes=True) or [None])[0]
    w = cmds.getAttr(tr + ".rkImgW")
    h = cmds.getAttr(tr + ".rkImgH")
    bounds = None
    braw = cmds.getAttr(tr + ".rkBounds") or ""
    if braw:
        try:
            bounds = tuple(float(x) for x in braw.split(","))
        except Exception:
            bounds = None
    flip = bool(cmds.getAttr(tr + ".rkFlip"))
    height = _ref_height()
    dist = _ref_distance(height)
    base = float(SETTINGS["ref_base"])
    if view == "front":
        pw, ph, hpos, cy = ref_plane_layout(w, h, bounds, height, SETTINGS["ref_cx"], base, flip)
        cmds.xform(tr, worldSpace=True, translation=(hpos, cy, SETTINGS["ref_cz"] - dist),
                   rotation=(0, 0, 0))
    else:
        # 側面圖面向 +X；平面自己的右邊是世界 -Z，所以水平中心用 -cz 計算
        pw, ph, hpos, cy = ref_plane_layout(w, h, bounds, height, -SETTINGS["ref_cz"], base, flip)
        cmds.xform(tr, worldSpace=True, translation=(SETTINGS["ref_cx"] - dist, cy, -hpos),
                   rotation=(0, 90, 0))
    cmds.setAttr(tr + ".scaleX", -1 if flip else 1)
    if shape:
        for attr, val in (("width", pw), ("height", ph), ("alphaGain", float(SETTINGS["ref_alpha"]))):
            try:
                cmds.setAttr("%s.%s" % (shape, attr), val)
            except Exception:
                pass


def ref_relayout(*_):
    _undo_off()
    try:
        for v in REF_VIEWS:
            _ref_place(v)
    finally:
        _undo_on()


def ref_set_image(view, path):
    """選好圖片後：複製進 sourceimages、建立或更新參考平面、自動對齊。回傳專案裡的路徑。"""
    try:
        dst = copy_to_sourceimages(path)
    except Exception as e:
        _warn(u"複製圖片失敗：%s" % e)
        return None
    w, h, bounds = _image_info(dst)
    if not w:
        _warn(u"讀不了這張圖（支援 png、jpg、tif、bmp、tga）")
        return None
    tr = _ref_name(view)
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_ref")
    try:
        if not cmds.objExists(REF_GRP):
            cmds.group(empty=True, name=REF_GRP)
        if cmds.objExists(tr):
            shape = cmds.listRelatives(tr, shapes=True)[0]
            cmds.setAttr(shape + ".imageName", dst, type="string")
        else:
            res = cmds.imagePlane(fileName=dst, showInAllViews=True, maintainRatio=False)
            node = cmds.rename(res[0], tr)
            cmds.parent(node, REF_GRP)
            for attr, kw in (("rkImgW", {"attributeType": "long"}), ("rkImgH", {"attributeType": "long"}),
                             ("rkBounds", {"dataType": "string"}), ("rkFlip", {"attributeType": "bool"})):
                cmds.addAttr(tr, longName=attr, **kw)
        cmds.setAttr(tr + ".rkImgW", w)
        cmds.setAttr(tr + ".rkImgH", h)
        cmds.setAttr(tr + ".rkBounds", ",".join("%.5f" % b for b in bounds) if bounds else "",
                     type="string")
        _ref_place(view)
    finally:
        cmds.undoInfo(closeChunk=True)
    ref_lock(SETTINGS["ref_lock"])
    _info(u"%s參考圖已放好（圖片在專案 sourceimages 裡）%s" % (
        REF_VIEWS[view], u"" if bounds else u"，沒偵測到角色範圍，用整張圖對齊"))
    return dst


def ref_remove(view):
    tr = _ref_name(view)
    if cmds.objExists(tr):
        cmds.delete(tr)
    if cmds.objExists(REF_GRP) and not cmds.listRelatives(REF_GRP, children=True):
        cmds.delete(REF_GRP)


def ref_flip(view):
    tr = _ref_name(view)
    if cmds.objExists(tr):
        cmds.setAttr(tr + ".rkFlip", not cmds.getAttr(tr + ".rkFlip"))
        ref_relayout()


def ref_lock(on):
    if not cmds.objExists(REF_GRP):
        return
    _undo_off()
    try:
        cmds.setAttr(REF_GRP + ".overrideEnabled", 1 if on else 0)
        cmds.setAttr(REF_GRP + ".overrideDisplayType", 2 if on else 0)  # 2 = Reference，點不到
    finally:
        _undo_on()


def ref_visible(on):
    if cmds.objExists(REF_GRP):
        _undo_off()
        try:
            cmds.setAttr(REF_GRP + ".visibility", bool(on))
        finally:
            _undo_on()


def ref_current(view):
    """目前這個視角的圖片路徑（沒有就 None）。"""
    tr = _ref_name(view)
    if not cmds.objExists(tr):
        return None
    shape = (cmds.listRelatives(tr, shapes=True) or [None])[0]
    return cmds.getAttr(shape + ".imageName") if shape else None


def ref_look(view):
    panel = cmds.getPanel(withFocus=True)
    if cmds.getPanel(typeOf=panel) != "modelPanel":
        panels = cmds.getPanel(type="modelPanel") or []
        panel = panels[0] if panels else None
    if panel:
        cmds.lookThru(panel, "front" if view == "front" else ("side" if view == "side" else "persp"))
        cmds.viewFit(panel=panel, allObjects=True)


def _sil_sg():
    if not cmds.objExists(SIL_MAT):
        m = cmds.shadingNode("surfaceShader", asShader=True, name=SIL_MAT)
        cmds.setAttr(m + ".outColor", 0.02, 0.02, 0.02, type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=SIL_MAT + "SG")
        cmds.connectAttr(m + ".outColor", sg + ".surfaceShader", force=True)
    a = float(SETTINGS["sil_alpha"])
    cmds.setAttr(SIL_MAT + ".outTransparency", a, a, a, type="double3")
    sgs = cmds.listConnections(SIL_MAT + ".outColor", type="shadingEngine") or []
    return sgs[0] if sgs else None


def silhouette(on):
    """剪影比對：把模型變成半透明黑色剪影，疊在原畫上看輪廓有沒有對齊。"""
    _undo_off()
    try:
        if on:
            objs = [o for o in (cmds.ls(selection=True, objectsOnly=True, type="transform") or [])
                    if _mesh_shape(o) and not o.startswith("retopoKit_ref")]
            if not objs and STATE.surface and cmds.objExists(STATE.surface.name):
                objs = [STATE.surface.name]
            if not objs:
                _warn(u"先選要比對的模型")
                return False
            sg = _sil_sg()
            for o in objs:
                if o not in STATE.sil_restore:
                    STATE.sil_restore[o] = [x for x in (cmds.listConnections(_mesh_shape(o), type="shadingEngine") or [])
                                            if x != sg]
                cmds.sets(o, edit=True, forceElement=sg)
            _info(u"剪影比對中：%d 個模型。切到正面或側面視角看輪廓" % len(objs))
        else:
            for o, old in list(STATE.sil_restore.items()):
                if cmds.objExists(o):
                    cmds.sets(o, edit=True, forceElement=(old or ["initialShadingGroup"])[0])
            STATE.sil_restore.clear()
        return True
    finally:
        _undo_on()


def silhouette_alpha(value):
    SETTINGS["sil_alpha"] = float(value)
    if cmds.objExists(SIL_MAT):
        _undo_off()
        try:
            cmds.setAttr(SIL_MAT + ".outTransparency", value, value, value, type="double3")
        finally:
            _undo_on()


# ---------------------------------------------------------------------------
# 二次元工具
# ---------------------------------------------------------------------------
NORMAL_SPHERE = "retopoKit_normalSphere"
BANG_MAT = "retopoKit_bangShadow_MAT"
OUTLINE_MAT = "retopoKit_outline_MAT"
OUTLINE_GRP = "retopoKit_outline_GRP"


def _selected_meshes(exclude_prefix="retopoKit_"):
    out = []
    for o in cmds.ls(selection=True, objectsOnly=True) or []:
        if cmds.nodeType(o) == "mesh":
            o = (cmds.listRelatives(o, parent=True, path=True) or [o])[0]
        if _mesh_shape(o) and not o.split("|")[-1].startswith(exclude_prefix) and o not in out:
            out.append(o)
    return out


def _skin_cluster(obj):
    try:
        sc = mel.eval('findRelatedSkinCluster "%s"' % obj)
        return sc or None
    except Exception:
        return None


def _copy_skin(src, dst):
    """把 src 的蒙皮權重複製到 dst（dst 綁到同一組骨頭）。"""
    sc = _skin_cluster(src)
    if not sc:
        return False
    infl = cmds.skinCluster(sc, q=True, influence=True) or []
    if not infl:
        return False
    new_sc = cmds.skinCluster(infl, dst, toSelectedBones=True, name=dst.split("|")[-1] + "_skin")[0]
    cmds.copySkinWeights(sourceSkin=sc, destinationSkin=new_sc, noMirror=True,
                         surfaceAssociation="closestPoint",
                         influenceAssociation=["oneToOne", "closestJoint"])
    return True


def _bake_history(obj):
    """凍結法線等修改：有蒙皮就只烘焙變形器前的歷史，避免把綁定刪掉。"""
    if _skin_cluster(obj):
        cmds.bakePartialHistory(obj, prePostDeformers=True)
    else:
        cmds.delete(obj, constructionHistory=True)


# -- 2. 球形法線 ---------------------------------------------------------------
def normal_sphere_create(*_):
    objs = _selected_meshes()
    if not objs:
        _warn(u"先選頭髮（或臉）的網格")
        return
    bb = cmds.exactWorldBoundingBox(objs)
    cx, cy, cz = (bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2
    rx, ry, rz = (bb[3] - bb[0]) / 2, (bb[4] - bb[1]) / 2, (bb[5] - bb[2]) / 2
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_normalSphere")
    try:
        if cmds.objExists(NORMAL_SPHERE):
            cmds.delete(NORMAL_SPHERE)
        sph = cmds.polySphere(radius=1, subdivisionsX=32, subdivisionsY=24,
                              name=NORMAL_SPHERE, constructionHistory=False)[0]
        cmds.xform(sph, worldSpace=True, translation=(cx, cy - ry * 0.1, cz))
        cmds.setAttr(sph + ".scale", rx * 0.9, ry * 0.9, rz * 0.9, type="double3")
        shape = cmds.listRelatives(sph, shapes=True)[0]
        cmds.setAttr(shape + ".overrideEnabled", 1)
        cmds.setAttr(shape + ".overrideShading", 0)   # 只顯示線框
        cmds.setAttr(shape + ".overrideColor", 17)
        cmds.setAttr(shape + ".primaryVisibility", 0)
        cmds.select(sph, replace=True)
    finally:
        cmds.undoInfo(closeChunk=True)
    STATE.normal_targets = objs
    _info(u"法線球已建立（黃色線框）。移動、縮放讓它像一顆頭，再按「套用球形法線」")


def normal_sphere_apply(*_):
    if not cmds.objExists(NORMAL_SPHERE):
        _warn(u"先選頭髮按「建立法線球」")
        return
    objs = [o for o in _selected_meshes() if o != NORMAL_SPHERE] or \
        [o for o in getattr(STATE, "normal_targets", []) if cmds.objExists(o)]
    if not objs:
        _warn(u"選要套用的頭髮網格（或先用「建立法線球」）")
        return
    m = _dag(NORMAL_SPHERE).inclusiveMatrix().inverse()
    rows = [[m.getElement(i, j) for j in range(4)] for i in range(4)]
    strength = float(SETTINGS["normal_strength"])
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_sphereNormals")
    cmds.waitCursor(state=True)
    try:
        total = 0
        for o in objs:
            fn = om.MFnMesh(_dag(_mesh_shape(o)))
            pts = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
            orig = None
            if strength < 1.0:
                orig = [(n.x, n.y, n.z) for n in fn.getVertexNormals(False, om.MSpace.kWorld)]
            nrm = ellipsoid_normals(pts, rows, orig, strength)
            for i, n in enumerate(nrm):
                cmds.polyNormalPerVertex("%s.vtx[%d]" % (o, i), xyz=n)
            total += len(nrm)
    finally:
        cmds.waitCursor(state=False)
        cmds.undoInfo(closeChunk=True)
    _info(u"已套用球形法線（%d 個點）。之後如果再改網格，法線可能要重套" % total)


def normal_reset(*_):
    objs = [o for o in _selected_meshes() if o != NORMAL_SPHERE]
    if not objs:
        _warn(u"選要還原法線的網格")
        return
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_resetNormals")
    try:
        for o in objs:
            cmds.polyNormalPerVertex(o + ".vtx[*]", unFreezeNormal=True)
            cmds.polySoftEdge(o, angle=180, constructionHistory=False)
    finally:
        cmds.undoInfo(closeChunk=True)
    _info(u"已還原成平滑的原本法線")


# -- 3. 瀏海陰影面片 -----------------------------------------------------------
def _bang_sg():
    if not cmds.objExists(BANG_MAT):
        m = cmds.shadingNode("surfaceShader", asShader=True, name=BANG_MAT)
        cmds.setAttr(m + ".outColor", 0.45, 0.28, 0.32, type="double3")
        cmds.setAttr(m + ".outTransparency", 0.45, 0.45, 0.45, type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=BANG_MAT + "SG")
        cmds.connectAttr(m + ".outColor", sg + ".surfaceShader", force=True)
    return (cmds.listConnections(BANG_MAT + ".outColor", type="shadingEngine") or [None])[0]


def bang_shadow(*_):
    faces = cmds.filterExpand(selectionMask=34, expand=True) or []
    if not faces:
        _warn(u"切到「面」模式，選瀏海要投影在臉上的那些面")
        return
    obj = faces[0].split(".")[0]
    if cmds.nodeType(obj) == "mesh":
        obj = cmds.listRelatives(obj, parent=True, path=True)[0]
    keep = set()
    for f in faces:
        m = _IDX_RE.search(f)
        if m and f.split(".")[0].split("|")[-1] in (obj.split("|")[-1], _mesh_shape(obj).split("|")[-1]):
            keep.add(int(m.group(1)))
    bb = cmds.exactWorldBoundingBox(obj)
    diag = math.sqrt((bb[3] - bb[0]) ** 2 + (bb[4] - bb[1]) ** 2 + (bb[5] - bb[2]) ** 2)
    off = float(SETTINGS["bang_offset"]) or diag * 0.02
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_bangShadow")
    try:
        dup = cmds.duplicate(obj, name=obj.split("|")[-1] + "_bangShadow")[0]
        cmds.delete(dup, constructionHistory=True)
        for sh in cmds.listRelatives(dup, shapes=True, fullPath=True) or []:
            if cmds.getAttr(sh + ".intermediateObject"):
                cmds.delete(sh)
        n = cmds.polyEvaluate(dup, face=True)
        drop = ["%s.f[%d]" % (dup, i) for i in range(n) if i not in keep]
        if drop:
            cmds.delete(drop)
        cmds.polySoftEdge(dup, angle=180, constructionHistory=False)
        cmds.polyMoveVertex(dup + ".vtx[*]", localTranslateZ=-off, constructionHistory=False)
        cmds.sets(dup, edit=True, forceElement=_bang_sg())
        try:
            cmds.parent(dup, world=True)
        except Exception:
            pass
        skinned = _copy_skin(obj, dup)
    finally:
        cmds.undoInfo(closeChunk=True)
    cmds.select(dup, replace=True)
    if skinned:
        _info(u"瀏海陰影面片已建立，也綁到和頭髮同樣的骨頭了（建議在綁定姿勢下做）")
    else:
        _info(u"瀏海陰影面片已建立。之後頭髮綁好骨頭時，把它綁到同一根骨頭，就會一起動")


# -- 4. 描邊外殼 ---------------------------------------------------------------
def _outline_sg():
    if not cmds.objExists(OUTLINE_MAT):
        m = cmds.shadingNode("surfaceShader", asShader=True, name=OUTLINE_MAT)
        cmds.setAttr(m + ".outColor", 0.08, 0.06, 0.07, type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=OUTLINE_MAT + "SG")
        cmds.connectAttr(m + ".outColor", sg + ".surfaceShader", force=True)
    return (cmds.listConnections(OUTLINE_MAT + ".outColor", type="shadingEngine") or [None])[0]


def outline_create(*_):
    objs = _selected_meshes()
    if not objs:
        _warn(u"先選要加描邊的模型")
        return
    made = []
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_outline")
    try:
        if not cmds.objExists(OUTLINE_GRP):
            cmds.group(empty=True, name=OUTLINE_GRP)
        for o in objs:
            bb = cmds.exactWorldBoundingBox(o)
            diag = math.sqrt((bb[3] - bb[0]) ** 2 + (bb[4] - bb[1]) ** 2 + (bb[5] - bb[2]) ** 2)
            width = float(SETTINGS["outline_width"]) or diag * 0.004
            name = o.split("|")[-1] + "_outline"
            if cmds.objExists(name):
                cmds.delete(name)
            dup = cmds.duplicate(o, name=name)[0]
            cmds.delete(dup, constructionHistory=True)
            for sh in cmds.listRelatives(dup, shapes=True, fullPath=True) or []:
                if cmds.getAttr(sh + ".intermediateObject"):
                    cmds.delete(sh)
            cmds.polySoftEdge(dup, angle=180, constructionHistory=False)
            cmds.polyMoveVertex(dup + ".vtx[*]", localTranslateZ=width, constructionHistory=False)
            cmds.polyNormal(dup, normalMode=0, userNormalMode=0, constructionHistory=False)
            shape = _mesh_shape(dup)
            cmds.setAttr(shape + ".backfaceCulling", 3)   # 3 = Full：只看得到朝向鏡頭的面
            cmds.setAttr(shape + ".castsShadows", 0)
            cmds.setAttr(shape + ".receiveShadows", 0)
            cmds.sets(dup, edit=True, forceElement=_outline_sg())
            if not cmds.attributeQuery("rkOutlineOf", node=dup, exists=True):
                cmds.addAttr(dup, longName="rkOutlineOf", dataType="string")
            cmds.setAttr(dup + ".rkOutlineOf", o, type="string")
            dup = cmds.parent(dup, OUTLINE_GRP)[0]
            _copy_skin(o, dup)
            made.append(dup)
    finally:
        cmds.undoInfo(closeChunk=True)
    cmds.select(objs, replace=True)
    _info(u"已加上 %d 個描邊外殼（在 %s 裡）。看不到的話，確認視窗是 Viewport 2.0" % (len(made), OUTLINE_GRP))


def outline_remove(*_):
    if cmds.objExists(OUTLINE_GRP):
        cmds.delete(OUTLINE_GRP)
        _info(u"已移除所有描邊外殼")
    else:
        _warn(u"沒有描邊外殼可以移除")


def outline_color(rgb):
    if cmds.objExists(OUTLINE_MAT):
        cmds.setAttr(OUTLINE_MAT + ".outColor", rgb[0], rgb[1], rgb[2], type="double3")


# -- 5. 眼球微動 ---------------------------------------------------------------
def saccade_add(*_):
    import random
    objs = [o for o in (cmds.ls(selection=True, type="transform") or [])]
    if not objs:
        _warn(u"先選眼睛的控制器或骨頭（兩隻眼睛一起選，會同步跳動）")
        return
    seed = round(random.uniform(1, 999), 2)
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_saccade")
    try:
        for o in objs:
            short = re.sub(r"[^A-Za-z0-9_]", "_", o.split("|")[-1])
            expr = "retopoKit_saccade_" + short
            if cmds.objExists(expr):
                cmds.delete(expr)
            if not cmds.attributeQuery("rkSaccade", node=o, exists=True):
                cmds.addAttr(o, longName="rkSaccade", niceName=u"眼球微動", attributeType="double",
                             minValue=0, maxValue=1, defaultValue=1, keyable=True)
            for ax in "XY":
                cmds.setAttr("%s.rotateAxis%s" % (o, ax), lock=False)
            cmds.expression(name=expr, string=saccade_expression(o, seed,
                            SETTINGS["sac_amp"], SETTINGS["sac_rate"]), alwaysEvaluate=True)
    finally:
        cmds.undoInfo(closeChunk=True)
    _info(u"已加上眼球微動（%d 個）。播放動畫就看得到；物件上的「眼球微動」屬性可以 key 0～1 來開關" % len(objs))


def saccade_remove(*_):
    exprs = cmds.ls("retopoKit_saccade_*", type="expression") or []
    sel = set(cmds.ls(selection=True, type="transform", long=True) or [])

    def targets(e):
        outs = cmds.listConnections(e, source=False, destination=True, type="transform") or []
        return set(cmds.ls(outs, long=True) or [])
    if sel:
        exprs = [e for e in exprs if targets(e) & sel]
    if not exprs:
        _warn(u"沒有找到眼球微動")
        return
    cmds.undoInfo(openChunk=True, chunkName="retopoKit_saccadeRemove")
    try:
        for e in exprs:
            tg = targets(e)
            cmds.delete(e)
            for t in tg:
                for ax in "XY":
                    try:
                        cmds.setAttr("%s.rotateAxis%s" % (t, ax), 0)
                    except Exception:
                        pass
    finally:
        cmds.undoInfo(closeChunk=True)
    _info(u"已移除 %d 個眼球微動" % len(exprs))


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
            node = (cmds.listRelatives(node, parent=True, path=True) or [node])[0]
        if _mesh_shape(node) and node not in objs:
            objs.append(node)
    if not objs and _retopo_exists():
        objs = [STATE.retopo]
    if not objs and not quiet:
        _warn(u"請先選一個網格（沒選的話會用拓樸網格）")
    return objs


UV_REDONE = u"原本的 UV 有壞掉的地方，已清掉重拆（可以 Ctrl+Z）。"


def _has_uvs(obj):
    try:
        return (cmds.polyEvaluate(obj, uvcoord=True) or 0) > 0
    except Exception:
        return False


def _selected_edges():
    return cmds.filterExpand(selectionMask=32, expand=True) or []


def _explain_nonmanifold(error):
    """Maya 說網格或 UV 是 non-manifold 時，把有問題的地方選起來，換成看得懂的說明。"""
    in_uv = "non-manifold uv" in str(error).lower()
    flags = ("nonManifoldUVs", "nonManifoldUVEdges") if in_uv else ("nonManifoldVertices", "nonManifoldEdges")
    bad = []
    for o in uv_targets(quiet=True):
        for f in flags:
            try:
                bad += cmds.polyInfo(o, **{f: True}) or []
            except Exception:
                pass
    found = u"，已經選起來" if bad else u""
    if bad:
        cmds.select(bad)
    if in_uv:
        _warn(u"現有的 UV 有壞掉的地方%s。選模型按「重設投影」，再按「一鍵自動拆 UV」重拆（原本的接縫會清掉）" % found)
    else:
        _warn(u"模型有接錯的地方%s，常見的是三個面共用一條邊，或面只用一個點相連。"
              u"修好再拆，也可以用 Mesh > Cleanup 勾 Nonmanifold geometry" % found)


def _uv_chunk(name, func):
    """包一層 undo，跑完通知預覽更新。"""
    cmds.undoInfo(openChunk=True, chunkName=name)
    try:
        return func()
    except Exception as e:
        if "non-manifold" in str(e).lower():
            _explain_nonmanifold(e)
        else:
            _warn(u"執行失敗：%s" % e)
    finally:
        cmds.undoInfo(closeChunk=True)
        _notify("uv")


def _run_u3d(cmd, obj, **flags):
    """先用 Python 呼叫，失敗再用 MEL（不同 Maya 版本的旗標寫法略有差異）。obj 可以是一個物件或一串。"""
    try:
        return getattr(cmds, cmd)(obj, **flags)
    except Exception:
        parts = []
        for k, v in flags.items():
            if isinstance(v, (list, tuple)):
                parts.append("-%s %s" % (k, " ".join(str(x) for x in v)))
            else:
                parts.append("-%s %s" % (k, v))
        names = " ".join('"%s"' % o for o in (obj if isinstance(obj, (list, tuple)) else [obj]))
        return mel.eval('%s %s %s;' % (cmd, " ".join(parts), names))


def _project(obj):
    """清掉現有 UV，換成一整片的平面投影。"""
    cmds.polyPlanarProjection(obj + ".f[*]", mapDirection="b", constructionHistory=False)


def _auto_seam(obj):
    """自動切縫。現有的 UV 壞掉、Maya 不肯切時，清掉重來一次。回傳有沒有清掉。"""
    if not _has_uvs(obj):
        _project(obj)
    flags = dict(s=float(SETTINGS["uv_seam_split"]), p=1)
    try:
        _run_u3d("u3dAutoSeam", obj, **flags)
        return False
    except Exception as e:
        if "non-manifold uv" not in str(e).lower():
            raise
    _project(obj)
    _run_u3d("u3dAutoSeam", obj, **flags)
    return True


def uv_reset(*_):
    objs = uv_targets()
    if not objs:
        return

    def go():
        for o in objs:
            _project(o)
        _info(u"已重設成平面投影（%d 個物件）" % len(objs))
    _uv_chunk("retopoKit_uvReset", go)


def split_to_stretch(split):
    """少切（0）～多切（1）換成允許的平均拉伸。"""
    return 1.25 - 0.26 * split if split < 0.5 else 1.12 - 0.14 * (split - 0.5)


def seam_edges(counts, ids, uv, edge_ids):
    """兩側 UV 沒接在一起的邊。uv 是每個面角的 UV；edge_ids：{(小頂點, 大頂點): 邊}。"""
    side, seams = {}, set()
    k = 0
    for c in counts:
        for i in range(c):
            a, b = k + i, k + (i + 1) % c
            va, vb = ids[a], ids[b]
            key, val = ((va, vb), (uv[a], uv[b])) if va < vb else ((vb, va), (uv[b], uv[a]))
            old = side.setdefault(key, val)
            if old != val and key in edge_ids:
                seams.add(edge_ids[key])
        k += c
    return sorted(seams)


def _ranges(obj, kind, ids):
    """[1, 2, 3, 7] → ["obj.e[1:3]", "obj.e[7]"]，元件很多時指令才不會太長。"""
    out = []
    for i in sorted(ids):
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ["%s.%s[%d:%d]" % (obj, kind, a, b) if a != b else "%s.%s[%d]" % (obj, kind, a) for a, b in out]


def _write_corner_uvs(obj, counts, ids, chart, uv):
    """把每個面角的 UV 寫進網格：先投影成一整片，再沿接縫切開，最後放到正確位置。"""
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    edge_ids = {}
    for e in range(fn.numEdges):
        a, b = fn.getEdgeVertices(e)
        edge_ids[(min(a, b), max(a, b))] = e
    seams = seam_edges(counts, ids, uv, edge_ids)
    _project(obj)
    if seams:
        cmds.polyMapCut(_ranges(obj, "e", seams), constructionHistory=False)
    if _has_history(obj):
        # 有歷史（例如已經綁骨架）時 UV 不能整批寫；縫已經切好，交給 Maya 攤平
        _unfold(obj)
        return

    def read():
        """目前每個 UV 要放哪裡，和一個 UV 要放兩個位置的那些片。"""
        fn = om.MFnMesh(_dag(_mesh_shape(obj)))
        got, uv_ids = fn.getAssignedUVs()
        if list(got) != list(counts):
            raise RuntimeError(u"UV 和面對不起來")
        new, clash = {}, set()
        k = 0
        for f, c in enumerate(counts):
            for i in range(k, k + c):
                if max(abs(p - q) for p, q in zip(new.setdefault(uv_ids[i], uv[i]), uv[i])) > 1e-9:
                    clash.add(chart[f])
            k += c
        return new, clash
    new, clash = read()
    if clash:
        # 兩片只在一個點相碰時會共用同一個 UV，把那幾片各自重新投影就會分開
        for c in sorted(clash):
            cmds.polyPlanarProjection(_ranges(obj, "f", [f for f, x in enumerate(chart) if x == c]),
                                      mapDirection="b", constructionHistory=False)
        if seams:
            cmds.polyMapCut(_ranges(obj, "e", seams), constructionHistory=False)
        new, _ = read()
    _set_uvs(obj, new)


def _has_history(obj):
    return bool(cmds.listConnections(_mesh_shape(obj) + ".inMesh", source=True, destination=False))


def loose_edges(points, counts, ids):
    """看起來接在一起、其實沒有焊起來的邊有幾條：兩條開口邊的位置一樣，方向相反。"""
    size = max(max(p[k] for p in points) - min(p[k] for p in points) for k in range(3)) or 1.0
    owner, edges, i = {}, {}, 0
    for c in counts:
        f = ids[i:i + c]
        i += c
        for a, b in zip(f, f[1:] + f[:1]):
            k = (min(a, b), max(a, b))
            owner[k] = owner.get(k, 0) + 1
            edges[k] = (a, b)
    spot = lambda v: tuple(int(round(x / size * 1e6)) for x in points[v])
    seen, n = {}, 0
    for k, c in owner.items():
        if c != 1:
            continue
        a, b = [spot(v) for v in edges[k]]
        if a == b:
            continue
        if seen.get((b, a)):
            seen[(b, a)] -= 1
            n += 1
        else:
            seen[(a, b)] = seen.get((a, b), 0) + 1
    return n


def _smart_unwrap(obj):
    """用 Rust 自動拆 UV 並寫回去。回傳 (片數, 平均拉伸, 組數, 沒焊起來的邊數)；沒有元件時回傳 None。"""
    core = native_core()
    if not core:
        return None
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    points = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
    counts, ids = [list(x) for x in fn.getVertices()]
    try:
        uv, chart, n, mean, part = core.unwrap(points, counts, ids, split_to_stretch(float(SETTINGS["uv_seam_split"])),
                                               SETTINGS["uv_symmetric"], SETTINGS["uv_kind"])
    except NativeError:
        return None  # 這個模型算不了，不代表元件壞了；改用 Maya 內建的
    _write_corner_uvs(obj, counts, ids, chart, uv)
    return n, mean, len(set(part)), loose_edges(points, counts, ids)


def _unfold(obj):
    _run_u3d("u3dUnfold", obj, ite=1, p=0, bi=1, tf=1, ms=int(SETTINGS["uv_res"]), rs=2)


def _layout(obj, prescale=1):
    """排進 0～1。obj 可以是一個物件或一串；prescale 1 = 先照 3D 面積縮放，0 = 維持現在的大小比例。"""
    res = int(SETTINGS["uv_res"])
    pad = float(SETTINGS["uv_pad_px"]) / float(res)
    _run_u3d("u3dLayout", obj, res=max(256, res // 4), scl=prescale, spc=pad, mar=pad * 0.5, box=(0, 1, 0, 1))


def uv_shared(polys, size=256):
    """好幾個物件的 UV 有沒有疊在一起。polys：每個物件的 [[(u, v), ...], ...]。
    回傳重疊的比例（畫在 size x size 的格子上，被兩個以上物件蓋到的格子 ÷ 有蓋到的格子）。"""
    owner, shared = {}, set()
    for k, faces in enumerate(polys):
        for f in faces:
            vs = [p[1] * size for p in f]
            for y in range(int(math.ceil(min(vs) - 0.5)), int(math.floor(max(vs) - 0.5)) + 1):
                xs = []
                for (u0, v0), (u1, v1) in zip(f, f[1:] + f[:1]):
                    a, b = v0 * size - y - 0.5, v1 * size - y - 0.5
                    if (a < 0) != (b < 0):
                        xs.append((u0 + (u1 - u0) * a / (a - b)) * size)
                xs.sort()
                for x0, x1 in zip(xs[::2], xs[1::2]):
                    for x in range(int(math.ceil(x0 - 0.5)), int(math.ceil(x1 - 0.5))):
                        if owner.setdefault((x, y), k) != k:
                            shared.add((x, y))
    return len(shared) / float(max(1, len(owner)))


def pack_boxes(sizes, gap):
    """把一堆長方形排進 1 x 1。sizes：[(寬, 高), ...]，彼此的大小比例不變；gap 是排好後的間距。
    回傳 (縮放, [(左, 下), ...])。高的先放，一層一層往上疊。"""
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0], i))
    area = sum(w * h for w, h in sizes)
    widest = max(w for w, _ in sizes)

    def place(width):
        x = y = row = used = 0.0
        at, count, most, rows = [None] * len(sizes), 0, 0, 1
        for i in order:
            w, h = sizes[i]
            if count and x + w > width * (1 + 1e-9):
                y, x, row, count, rows = y + row, 0.0, 0.0, 0, rows + 1
            at[i] = (x, y, count, rows - 1)  # 前面有幾個、下面有幾層，間距最後再加
            x, row, count = x + w, max(row, h), count + 1
            used, most = max(used, x), max(most, count)
        scale = min((1.0 - gap * (most + 1)) / used, (1.0 - gap * (rows + 1)) / (y + row))
        return scale, [(a[0] * scale + gap * (a[2] + 1), a[1] * scale + gap * (a[3] + 1)) for a in at]
    return max((place(max(widest, math.sqrt(area) * (0.7 + 0.05 * k))) for k in range(30)), key=lambda p: p[0])


def _uv_map(obj):
    """(每個面的 UV 多邊形, 每單位面積的 UV 有多大)。面積用世界座標算，縮放過的物件才會準。"""
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    us, vs = fn.getUVs()
    counts, ids = fn.getAssignedUVs()
    pts = [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
    polys, flat, solid, k = [], 0.0, 0.0, 0
    for f, c in enumerate(counts):
        if c < 3:
            k += c
            continue
        q = [(us[i], vs[i]) for i in ids[k:k + c]]
        k += c
        polys.append(q)
        flat += 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1])))
        p = [pts[v] for v in fn.getPolygonVertices(f)]
        n = (0.0, 0.0, 0.0)
        for i in range(1, len(p) - 1):
            n = v_add(n, v_cross(v_sub(p[i], p[0]), v_sub(p[i + 1], p[0])))
        solid += 0.5 * v_len(n)
    return polys, flat / max(solid, 1e-12)


def _move_uvs(obj, scale, du, dv):
    """整個物件的 UV 先以原點縮放再平移。"""
    us, vs = om.MFnMesh(_dag(_mesh_shape(obj))).getUVs()
    new = dict((i, (u * scale + du, v * scale + dv)) for i, (u, v) in enumerate(zip(us, vs)))
    if not _set_uvs_batch(obj, new):
        cmds.polyEditUV(obj + ".map[*]", pivotU=0, pivotV=0, scaleU=scale, scaleV=scale)
        cmds.polyEditUV(obj + ".map[*]", relative=True, uValue=du, vValue=dv)


def _layout_together(objs):
    """好幾個物件排進同一張 UV：互不重疊，格子大小一致。先請 Maya 一起排，
    排完自己檢查；疊到或大小不一致，就改成一個物件一個方框自己排。"""
    objs = [o for o in objs if _has_uvs(o)]
    if len(objs) < 2:
        for o in objs:
            _layout(o)
        return

    def fine():
        maps = [_uv_map(o) for o in objs]
        size = [m[1] for m in maps]
        return max(size) < 1.15 * min(size) and uv_shared([m[0] for m in maps]) < 0.002

    def even():
        """先讓每個物件的 UV 和 3D 面積成一樣的比例。"""
        size = [_uv_map(o)[1] for o in objs]
        for o, d in zip(objs, size):
            if d > 0:
                _move_uvs(o, math.sqrt(min(size) / d) if min(size) > 0 else 1.0, 0.0, 0.0)
    for prescale in (1, 0):
        try:
            if not prescale:
                even()
            _layout(list(objs), prescale)
            if fine():
                return
        except Exception:
            pass
    for o in objs:
        try:
            _layout(o)
        except Exception:  # 這個物件 Maya 排不了，用它現在的排法
            pass
    even()
    boxes = []
    for o in objs:
        pts = [p for f in _uv_map(o)[0] for p in f]
        lo = (min(p[0] for p in pts), min(p[1] for p in pts))
        boxes.append((lo, (max(p[0] for p in pts) - lo[0], max(p[1] for p in pts) - lo[1])))
    gap = float(SETTINGS["uv_pad_px"]) / float(SETTINGS["uv_res"])
    scale, at = pack_boxes([b[1] for b in boxes], gap)
    for o, (lo, _), (x, y) in zip(objs, boxes, at):
        _move_uvs(o, scale, x - lo[0] * scale, y - lo[1] * scale)


def _layout_paint(objs):
    """好畫的排法：每片朝上，3D 相連的部位照攤開的樣子排在旁邊，全部的格子一樣大。
    好幾個物件會排進同一張。做不到就回傳 False，由呼叫端改用 Maya 的排法。"""
    core = native_core() if SETTINGS["uv_paint"] else None
    if not core or any(_has_history(o) or not _has_uvs(o) for o in objs):
        return False  # 有歷史（例如已經綁骨架）時 UV 不能整批寫
    points, counts, ids, uv, owner, names, first = [], [], [], [], [], [], []
    for k, o in enumerate(objs):
        fn = om.MFnMesh(_dag(_mesh_shape(o)))
        base, start = len(points), max(names) + 1 if names else 0
        first.append((len(ids), start))
        points += [(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)]
        us, vs = fn.getUVs()
        uc, ui = fn.getAssignedUVs()
        i = 0
        for f, c in enumerate(uc):
            if c < 3:
                i += c
                continue
            counts.append(c)
            owner.append(k)
            ids += [base + v for v in fn.getPolygonVertices(f)]
            names += [start + n for n in ui[i:i + c]]
            uv += [(us[n], vs[n]) for n in ui[i:i + c]]
            i += c
    if not counts:
        return False
    try:
        new, _ = core.layout(points, counts, ids, uv, owner, names,
                             float(SETTINGS["uv_pad_px"]) / float(SETTINGS["uv_res"]))
    except NativeError:
        return False
    for k, o in enumerate(objs):
        i, start = first[k]
        end = first[k + 1][0] if k + 1 < len(objs) else len(ids)
        _set_uvs(o, dict((n - start, p) for n, p in zip(names[i:end], new[i:end])))
    return True


def _layout_all(objs):
    """排版選取的物件。回傳是不是排進同一張。"""
    if len(objs) > 1 and SETTINGS["uv_together"]:
        if not _layout_paint(objs):
            _layout_together(objs)
        return True
    for o in objs:
        if not _layout_paint([o]):
            _layout(o)
    return False


UV_KINDS = [(1, u"自動判斷（人物、動物或道具）"), (2, u"人物、動物：依部位"), (3, u"道具、機械：依板件和硬邊"), (0, u"不分組：盡量少切")]

NO_CORE_HINT = u"（用的是 Maya 內建的切法，效果比較差。到「設定」分頁裝 Rust 加速元件，就會用新的拆法）"


def _report_unwrap(done, old, verb):
    """拆完的一句話：幾片、變形多少。"""
    if old:
        return (UV_REDONE if any(old) else u"") + verb + NO_CORE_HINT
    n, parts = sum(d[0] for d in done), sum(d[2] for d in done)
    what = u"%d 組、%d 片" % (parts, n) if SETTINGS["uv_kind"] and parts > 1 else u"%d 片" % n
    worst = max(d[1] for d in done)
    text = u"%s：%s，平均拉伸 %d%%。接縫不滿意就調「少切／多切」再按一次，或手動切開、縫合" % (
        verb, what, round((worst - 1.0) * 100))
    loose = sum(d[3] for d in done)
    if loose > 3:
        text += u"。這個模型有 %d 條邊的點疊在一起但沒有合併，這次先當成連著來拆；在 UV 編輯器裡點選時還是會分開，想要真的連著，就先選起來按 Edit Mesh → Merge 再拆" % loose
    return text


def uv_auto_seams(*_):
    objs = uv_targets()
    if not objs or not (native_core() or _ensure_unfold3d()):
        return

    def go():
        done, old = [], []
        for o in objs:
            r = _smart_unwrap(o)
            if r:
                done.append(r)
            elif _ensure_unfold3d():
                old.append(_auto_seam(o))
        if old:
            _info(_report_unwrap(done, old, u"已自動切縫，接著按「展開」"))
        elif done:
            _info(_report_unwrap(done, old, u"已自動切縫並攤平，接著按「排版」"))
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


def uv_sew_all(*_):
    """把整個模型的 UV 接縫全部縫起來，讓使用者從零開始切。不用選邊。"""
    objs = uv_targets()
    if not objs:
        return
    todo = [o for o in objs if _has_uvs(o)]
    if not todo:
        _warn(u"這個模型還沒有 UV，沒有線可以縫")
        return

    def go():
        for o in todo:
            cmds.polyMapSew(o + ".e[*]", constructionHistory=False)
        _info(u"已縫合所有線（%d 個物件）。接著選邊按「沿選取的邊切開」，再按「展開」" % len(todo))
    _uv_chunk("retopoKit_sewAll", go)


def uv_unfold(*_):
    objs = uv_targets()
    if not objs or not _ensure_unfold3d():
        return

    def go():
        for o in objs:
            if not _has_uvs(o):
                _project(o)
            _unfold(o)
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
    if not objs or not (SETTINGS["uv_paint"] and native_core() or _ensure_unfold3d()):
        return
    res = int(SETTINGS["uv_res"])

    def go():
        if _layout_all(objs):
            _info(u"%d 個物件已排進同一張 UV，互不重疊，格子大小一致" % len(objs))
        else:
            _info(u"已排進 0～1 範圍，島間距 %d px（以 %d 貼圖計）" % (SETTINGS["uv_pad_px"], res))
    _uv_chunk("retopoKit_layout", go)


def uv_auto(*_):
    """一鍵：自動切縫 → 展開 → 排版。"""
    objs = uv_targets()
    if not objs:
        return
    maya_ok = _ensure_unfold3d()
    if not maya_ok and not native_core():
        return
    shared = len(objs) > 1 and SETTINGS["uv_together"] and (maya_ok or SETTINGS["uv_paint"])

    def go():
        done, old = [], []
        cmds.waitCursor(state=True)
        try:
            for o in objs:
                r = _smart_unwrap(o)
                if r:
                    done.append(r)
                elif maya_ok:
                    old.append(_auto_seam(o))
                    _unfold(o)
                if not shared and not _layout_paint([o]) and maya_ok:
                    try:
                        _layout(o)
                    except Exception:
                        if not r:  # 新拆法本來就排進 0～1 了，排不了更密也能用
                            raise
            if shared and not _layout_paint(objs) and maya_ok:
                _layout_together(objs)
        finally:
            cmds.waitCursor(state=False)
        if done or old:
            _info(_report_unwrap(done, old, u"自動拆 UV 完成"))
    _uv_chunk("retopoKit_autoUV", go)


def draw_uv_grid(path, size=2048):
    """畫彩色數字格：每格一個不重複的代號（左上 A0、右下 K9），顏色沿對角線變化、一深一淺。
    代號看位置和方向，粗框看拉伸，細格看局部變形。"""
    cells = 10
    img = QtGui.QImage(size, size, QtGui.QImage.Format_RGB32)
    edge = [size * i // cells for i in range(cells + 1)]
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        font = QtGui.QFont("Arial")
        font.setBold(True)
        font.setPixelSize(int(size / cells * 0.46))
        p.setFont(font)
        for r in range(cells):
            for c in range(cells):
                box = QtCore.QRect(edge[c], edge[r], edge[c + 1] - edge[c], edge[r + 1] - edge[r])
                step = (c - r) % cells
                dark = step % 2 == 1
                p.fillRect(box, QtGui.QColor.fromHslF(step / float(cells), 0.5, 0.32 if dark else 0.72))
                ink = QtGui.QColor(255, 255, 255) if dark else QtGui.QColor(20, 20, 20)
                thin = QtGui.QColor(ink)
                thin.setAlpha(70)
                p.setPen(QtGui.QPen(thin, 2))
                for k in range(1, 8):
                    x = box.left() + box.width() * k // 8
                    y = box.top() + box.height() * k // 8
                    p.drawLine(x, box.top(), x, box.bottom())
                    p.drawLine(box.left(), y, box.right(), y)
                p.setPen(ink)
                p.drawText(box, QtCore.Qt.AlignCenter, u"%s%d" % ("ABCDEFGHJK"[r], c))  # 不用 I，會看成 1
        p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), max(2, size // 340)))
        for e in edge:
            p.drawLine(e, 0, e, size)
            p.drawLine(0, e, size, e)
    finally:
        p.end()
    if not img.save(path, "PNG"):
        raise RuntimeError(u"存不了圖片：%s" % path)


def _checker_image_path():
    """目前圖樣要用的圖片；彩色數字格第一次用時才畫，存在 Maya 的 prefs/icons。"""
    if SETTINGS["checker_style"] == "image":
        if os.path.isfile(SETTINGS["checker_image"]):
            return SETTINGS["checker_image"]
        _warn(u"找不到圖片 %s，先改用彩色數字格" % SETTINGS["checker_image"])
    path = os.path.join(cmds.internalVar(userBitmapsDir=True), GRID_FILE)
    if not os.path.isfile(path):
        if not os.path.isdir(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        draw_uv_grid(path)
    return path


def _checker_repeat_key():
    return "checker_repeat" if SETTINGS["checker_style"] == "checker" else "checker_image_repeat"


def _checker_node(kind, suffix, **flags):
    name = CHECKER_MAT + suffix
    if not cmds.objExists(name):
        cmds.shadingNode(kind, name=name, **flags)
    return name


def _checker_update():
    """依目前的圖樣和重複次數，更新檢查用的材質。"""
    p2d = _checker_node("place2dTexture", "_p2d", asUtility=True)
    links = [("outUV", "uvCoord"), ("outUvFilterSize", "uvFilterSize")]
    if SETTINGS["checker_style"] == "checker":
        new = not cmds.objExists(CHECKER_MAT + "_tex")
        tex = _checker_node("checker", "_tex", asTexture=True)
        if new:
            cmds.setAttr(tex + ".color1", 0.85, 0.85, 0.85, type="double3")
            cmds.setAttr(tex + ".color2", 0.25, 0.25, 0.25, type="double3")
    else:
        path = _checker_image_path().replace("\\", "/")
        tex = _checker_node("file", "_file", asTexture=True, isColorManaged=True)
        if cmds.getAttr(tex + ".fileTextureName") != path:
            cmds.setAttr(tex + ".fileTextureName", path, type="string")
        links += [(n, n) for n in (
            "coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger", "wrapU", "wrapV",
            "repeatUV", "offset", "rotateUV", "noiseUV", "vertexUvOne", "vertexUvTwo", "vertexUvThree",
            "vertexCameraOne")]
    for src, dst in links:
        if not cmds.isConnected(p2d + "." + src, tex + "." + dst):
            cmds.connectAttr(p2d + "." + src, tex + "." + dst, force=True)
    if not cmds.isConnected(tex + ".outColor", CHECKER_MAT + ".color"):
        cmds.connectAttr(tex + ".outColor", CHECKER_MAT + ".color", force=True)
    rep = SETTINGS[_checker_repeat_key()]
    cmds.setAttr(p2d + ".repeatU", rep)
    cmds.setAttr(p2d + ".repeatV", rep)


def _checker_group():
    """檢查材質的 shadingEngine；還沒建立過就是 None。"""
    if not cmds.objExists(CHECKER_MAT):
        return None
    return (cmds.listConnections(CHECKER_MAT + ".outColor", type="shadingEngine") or [None])[0]


def _checker_sg():
    if not cmds.objExists(CHECKER_MAT):
        cmds.shadingNode("lambert", asShader=True, name=CHECKER_MAT)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=CHECKER_MAT + "SG")
        cmds.connectAttr(CHECKER_MAT + ".outColor", sg + ".surfaceShader", force=True)
    _checker_update()
    return _checker_group()


def _members_of(sg, obj):
    """obj 有哪些部分套了 sg：整個物件，或 pCube1.f[0:2] 這樣的面。"""
    names = set(cmds.ls(obj, _mesh_shape(obj), long=True))
    return [m for m in (cmds.sets(sg, q=True) or [])
            if (cmds.ls(m.split(".")[0], long=True) or [None])[0] in names]


def _materials_of(obj):
    """[(shadingEngine, 套用的部分)]。一個模型可以分面套不同材質，要連面一起記才還原得回來。"""
    sgs = sorted(set(cmds.listConnections(_mesh_shape(obj), type="shadingEngine") or []))
    return [(sg, m) for sg, m in ((sg, _members_of(sg, obj)) for sg in sgs) if m]


def _restore_materials(obj, saved):
    for sg, members in saved:
        for m in members:
            try:
                cmds.sets(m, edit=True, forceElement=sg)
            except Exception:  # 材質刪掉了，或網格改過、那些面已經不在
                pass
    left = _members_of(_checker_group(), obj)
    if left:  # 沒有紀錄可以對應的面，套回第一種材質
        sg = next((g for g, _ in saved if cmds.objExists(g)), "initialShadingGroup")
        cmds.sets(left, edit=True, forceElement=sg)


def uv_checker(on):
    if not on:
        _checker_off()
        return
    objs = uv_targets()
    if not objs:
        return
    _undo_off()
    try:
        sg = _checker_sg()
        for o in objs:
            if not _members_of(sg, o):
                STATE.checker_restore[o] = _materials_of(o)
            cmds.sets(o, edit=True, forceElement=sg)
        for p in cmds.getPanel(type="modelPanel") or []:
            try:
                cmds.modelEditor(p, edit=True, displayTextures=True)
            except Exception:
                pass
    except Exception as e:
        _warn(u"貼不上檢查圖樣：%s" % e)
    finally:
        _undo_on()


def _checker_off():
    """還原所有貼過檢查圖樣的模型，不管現在選了什麼。沒貼過的模型不會動到。"""
    sg = _checker_group()
    if not sg:
        return
    using = []
    for m in cmds.sets(sg, q=True) or []:
        node = m.split(".")[0]
        if cmds.nodeType(node) == "mesh":
            node = (cmds.listRelatives(node, parent=True, path=True) or [node])[0]
        if node not in using:
            using.append(node)
    saved = dict(((cmds.ls(o, long=True) or [o])[0], v) for o, v in STATE.checker_restore.items())
    _undo_off()
    try:
        for o in using:
            _restore_materials(o, saved.get(cmds.ls(o, long=True)[0], []))
        STATE.checker_restore.clear()
    finally:
        _undo_on()


def uv_checker_repeat(value):
    SETTINGS[_checker_repeat_key()] = int(value)
    _checker_refresh()


def uv_checker_style(style, image=None):
    """換圖樣，記住選擇；已經貼在模型上的會馬上跟著換。"""
    SETTINGS["checker_style"] = style
    if image:
        SETTINGS["checker_image"] = image
    if IN_MAYA:
        cmds.optionVar(stringValue=(CHECKER_STYLE_OPTVAR, style))
        cmds.optionVar(stringValue=(CHECKER_IMAGE_OPTVAR, SETTINGS["checker_image"]))
    _checker_refresh()


def _checker_refresh():
    if not cmds.objExists(CHECKER_MAT):
        return
    _undo_off()
    try:
        _checker_update()
    except Exception as e:
        _warn(u"換不了檢查圖樣：%s" % e)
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


def _set_uvs_batch(obj, new):
    """沒有歷史的網格用一個 setAttr 寫完全部的 UV。寫完讀回來核對，不行就回傳 False。"""
    try:
        dag = _dag(_mesh_shape(obj))
        shape = dag.fullPathName()
        if cmds.listConnections(shape + ".inMesh", source=True, destination=False):
            return False  # 有歷史時 UV 由前面的節點決定，不能直接改
        name = cmds.polyUVSet(shape, q=True, currentUVSet=True)[0]
        index = cmds.polyUVSet(shape, q=True, allUVSetsIndices=True)[
            cmds.polyUVSet(shape, q=True, allUVSets=True).index(name)]
        us, vs = om.MFnMesh(dag).getUVs(name)
        lo, hi = min(new), max(new)
        flat = []
        for i in range(lo, hi + 1):
            flat += new.get(i, (us[i], vs[i]))
        cmds.setAttr("%s.uvSet[%d].uvSetPoints[%d:%d]" % (shape, index, lo, hi), *flat, type="float2")
        us, vs = om.MFnMesh(_dag(shape)).getUVs(name)
        return all(abs(us[i] - u) + abs(vs[i] - v) < 1e-5 for i, (u, v) in new.items())
    except Exception:
        return False


def _set_uvs(obj, new):
    if not new or _set_uvs_batch(obj, new):
        return
    for i, (u, v) in new.items():
        cmds.polyEditUV("%s.map[%d]" % (obj, i), u=u, v=v, relative=False)


def _uv_points(obj, us):
    """每個 UV 對應的 3D 位置（世界座標）。"""
    fn = om.MFnMesh(_dag(_mesh_shape(obj)))
    pts = fn.getPoints(om.MSpace.kWorld)
    counts, uv_ids = fn.getAssignedUVs()
    out = [None] * len(us)
    k = 0
    for f, c in enumerate(counts):
        if c:
            for i, v in zip(uv_ids[k:k + c], fn.getPolygonVertices(f)):
                out[i] = (pts[v].x, pts[v].y, pts[v].z)
        k += c
    return out


BOX_WORDS = (("grid", u"%d 個整成方格"), ("box", u"%d 個整成長方形"), ("taper", u"%d 個拉直（保留寬窄）"),
             ("upright", u"%d 個只轉正（硬拉成方的會變形）"))


def uv_box(*_):
    """方正化：有選 UV／面就整選到的島；沒選就自動整所有四邊面格子。"""
    objs = uv_targets()
    if not objs:
        return

    def go():
        count, skipped, packed = {}, {}, []
        for o in objs:
            if not _has_uvs(o):
                continue
            us, vs, shell_ids, faces_by_shell = _uv_shell_data(o)
            points = _uv_points(o, us)
            sel = _selected_uv_ids(o)
            shells = set(shell_ids[i] for i in sel) if sel else set(faces_by_shell)
            before, after, moved = {}, {}, {}
            for sh, faces in faces_by_shell.items():
                ids = set(i for f in faces for i in f)
                pos = dict((i, (us[i], vs[i])) for i in ids)
                before[sh] = after[sh] = _box_of(pos, ids)
                if sh not in shells:
                    continue
                new, how = square_shell(pos, faces, dict((i, points[i]) for i in ids),
                                        equal=SETTINGS["uv_equal"], chosen=bool(sel))
                if new is None:
                    skipped[how] = skipped.get(how, 0) + 1
                    continue
                count[how] = count.get(how, 0) + 1
                moved.update(new)
                after[sh] = _box_of(new, ids)
            if not moved:
                continue
            _set_uvs(o, moved)
            if new_collisions(before, after) and _ensure_unfold3d():
                packed.append(o)
        if packed:
            _layout_all(objs if len(objs) > 1 and SETTINGS["uv_together"] else packed)
        parts = [w % count[k] for k, w in BOX_WORDS if count.get(k)]
        if not parts:
            _warn(u"沒有可以方正化的 UV 島。沒選東西時只會處理四邊面的格子；要整其他形狀的島，先選它的 UV 或面")
            return
        if skipped:
            parts.append(u"跳過 %d 個（%s）" % (sum(skipped.values()), u"、".join(sorted(skipped))))
        _info(u"方正化：" + u"，".join(parts) + (u"。島會互相壓到，已經重新排版" if packed else u""))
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
# 自動做頭（FaceLoop）
# ---------------------------------------------------------------------------
# 把一顆已經布好線的頭（模板）變形、貼到雕刻上。運算在 Rust 元件的另一條執行緒跑，
# 介面定時問進度。只有 Rust 版，沒有元件時不能用。
# 元件裡的座標是 Z 朝上、臉朝 -Y，讀寫場景時在這裡換算。
FACE_MARK_GRP = "FaceLoop_marks"
FACE_STEPS = {1: u"尋找頭部的位置和方向", 2: u"對齊五官和臉型", 3: u"鋪設眼圈、嘴圈和耳朵", 4: u"貼到雕刻表面"}
FACE_DENSITY = (u"低，約 900 面", u"中，約 1400 面", u"高，約 2000 面", u"最高，約 3200 面")
FACE_SYMMETRY = (u"自動判斷", u"強制對稱", u"保留左右差異")
FACE_YAW = (None, 0.0, math.pi / 2, math.pi, -math.pi / 2)  # 臉朝向選單：自動、前、右、後、左
FACE_MIN_FACES = 1000
FACE_ERRORS = {
    "small": u"面數太少，這裡需要高面數的雕刻頭部",
    "inside": u"讀不到模型的外表面，請檢查法線方向",
    "nohead": u"找不到頭部。確認頭是直立的，並把頭髮、帽子分離成別的模型，或改用標記點",
    "loosepoints": u"模型裡有沒連到任何面的頂點，請先執行 Mesh > Cleanup",
    "crash": u"計算中斷，請把模型的狀況告訴我",
}
FACE_MARK_PAIRS = (("eye_in", u"內眼角"), ("eye_out", u"外眼角"), ("mouth", u"嘴角"),
                   ("ear_top", u"耳朵上緣"), ("ear_low", u"耳垂"))
FACE_SETS = ("eyelid_L", "eyelid_R", "lips", "ears", "neck_edge")
_FACE = {"template": None}


def face_ready():
    """自動做頭只看元件在不在，和「使用 Rust 加速」的開關無關（沒有 Python 版可以換）。"""
    return _NATIVE["core"] is not None


def face_template():
    """模板的面、標記點和選取集。存在 Rust 元件裡，第一次用才讀。"""
    if _FACE["template"] is None:
        _FACE["template"] = _NATIVE["core"].face_template()
    return _FACE["template"]


@contextlib.contextmanager
def _no_undo():
    """暫時的東西（預覽）不要進復原紀錄。"""
    on = cmds.undoInfo(q=True, state=True)
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        yield
    finally:
        cmds.undoInfo(stateWithoutFlush=on)


@contextlib.contextmanager
def _one_undo(name):
    cmds.undoInfo(openChunk=True, chunkName=name)
    try:
        yield
    finally:
        cmds.undoInfo(closeChunk=True)


# -- 座標 ---------------------------------------------------------------------
def _y_up():
    return cmds.upAxis(q=True, axis=True) == "y"


def _to_face_space(p, yup):
    return (p[0], -p[2], p[1]) if yup else (p[0], p[1], p[2])


def _from_face_space(flat, yup):
    if yup:
        return om.MPointArray([om.MPoint(flat[i], flat[i + 2], -flat[i + 1]) for i in range(0, len(flat), 3)])
    return om.MPointArray([om.MPoint(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat), 3)])


# -- 讀場景 -------------------------------------------------------------------
def _mesh_shapes(nodes):
    if not nodes:
        return []
    return cmds.ls(nodes, dag=True, type="mesh", noIntermediate=True, long=True) or []


def _short(node):
    return node.split("|")[-1].split(":")[-1]


def _uuids(nodes):
    return cmds.ls(nodes, uuid=True) or []


def _from_uuids(ids):
    """改過名字、換過群組也找得到；已經刪掉的就略過。"""
    return [n for i in ids for n in (cmds.ls(i, long=True) or [])]


def _face_count(nodes):
    return sum(om.MFnMesh(_dag(s)).numPolygons for s in _mesh_shapes(nodes))


def face_selected():
    """選取的網格（選到點、面也算），回傳 transform 的完整路徑。"""
    found = []
    for s in _mesh_shapes(cmds.ls(selection=True, objectsOnly=True, long=True) or []):
        t = cmds.listRelatives(s, parent=True, fullPath=True)[0]
        if t not in found:
            found.append(t)
    return found


def face_read_sculpt(nodes):
    """把幾個網格合成一份點和三角形（世界座標）。眼球分開的雕刻也能一起讀。"""
    yup = _y_up()
    pts, tris = array.array("d"), array.array("i")
    for s in _mesh_shapes(nodes):
        path = _dag(s)
        fn = om.MFnMesh(path)
        if not fn.numPolygons:
            continue
        base = len(pts) // 3
        world = fn.getPoints(om.MSpace.kWorld)
        if yup:  # 雕刻常常上百萬點，這裡不能一點一點呼叫函式
            pts.extend(c for p in world for c in (p.x, -p.z, p.y))
        else:
            pts.extend(c for p in world for c in (p.x, p.y, p.z))
        ids = fn.getTriangles()[1]
        if path.inclusiveMatrix().det3x3() < 0:  # 用負縮放鏡像的物件，面的方向是反的
            ids = [ids[i + k] for i in range(0, len(ids), 3) for k in (0, 2, 1)]
        tris.extend(i + base for i in ids)
    return pts, tris


def face_read_cage(node):
    """一個網格的點、每面幾個角、面的頂點，給細節模型用。"""
    yup = _y_up()
    fn = om.MFnMesh(_dag(_mesh_shapes([node])[0]))
    pts = array.array("d", (c for p in fn.getPoints(om.MSpace.kWorld) for c in _to_face_space((p.x, p.y, p.z), yup)))
    counts, connects = fn.getVertices()
    return pts, array.array("i", counts), array.array("i", connects)


# -- 建網格 -------------------------------------------------------------------
def _new_mesh(points, counts, connects, name):
    obj = om.MFnMesh().create(points, counts, connects)
    node = cmds.rename(om.MFnDagNode(obj).fullPathName(), name)
    node = cmds.ls(node, long=True)[0]
    cmds.sets(_mesh_shapes([node]), edit=True, forceElement="initialShadingGroup")
    return node


def _undoable_mesh(points, counts, connects, name, sg):
    """API 建的網格不能復原，所以先偷偷建一份，再用指令複製出可以復原的那份。"""
    with _no_undo():
        temp = _new_mesh(points, counts, connects, "faceloop_temp")
    try:
        node = cmds.ls(cmds.duplicate(temp, name=name)[0], long=True)[0]
        cmds.sets(_mesh_shapes([node]), edit=True, forceElement=sg)
        cmds.polySoftEdge(node, angle=180, constructionHistory=False)
        cmds.xform(node, centerPivots=True)
    finally:
        with _no_undo():
            cmds.delete(temp)
    return node


def _next_name(base):
    n = 1
    while cmds.objExists("%s%d" % (base, n)):
        n += 1
    return "%s%d" % (base, n)


class FacePreview(object):
    """計算時顯示的網格，不進復原紀錄。"""

    def __init__(self, level):
        self.faces = face_template()["levels"][level]["faces"]
        self.uuid = None
        self.yup = _y_up()

    def node(self):
        found = _from_uuids([self.uuid]) if self.uuid else []
        return found[0] if found else None

    def update(self, flat):
        """回傳 False 表示預覽被刪掉，或已經換了場景。"""
        pts = _from_face_space(flat, self.yup)
        with _no_undo():
            if self.uuid is None:
                node = _new_mesh(pts, [4] * len(self.faces), [i for f in self.faces for i in f], "faceloop_preview")
                self.uuid = _uuids(node)[0]
                cmds.select(node)  # 選著才看得到線框
            else:
                node = self.node()
                if node is None:
                    return False
                fn = om.MFnMesh(_dag(_mesh_shapes([node])[0]))
                fn.setPoints(pts, om.MSpace.kObject)
                fn.updateSurface()
        cmds.refresh(currentView=True)
        return True

    def remove(self):
        node = self.node()
        if node:
            with _no_undo():
                cmds.delete(node)
        self.uuid = None


def _set_text(node, attr, value):
    if not cmds.attributeQuery(attr, node=node, exists=True):
        cmds.addAttr(node, longName=attr, dataType="string")
    cmds.setAttr(node + "." + attr, value, type="string")


def _get_text(node, attr):
    if node and cmds.objExists(node) and cmds.attributeQuery(attr, node=node, exists=True):
        return cmds.getAttr(node + "." + attr)
    return None


def face_commit(cage, full, level, sources, previous=()):
    """把算好的低模放進場景，一次 Ctrl+Z 就能還原。previous 是上一次做的低模（重算時換成新的）。"""
    t = face_template()
    lod = t["levels"][level]
    yup = _y_up()
    with _one_undo("FaceLoop"):
        node = _undoable_mesh(_from_face_space(cage, yup), [4] * len(lod["faces"]), [i for f in lod["faces"] for i in f],
                              _next_name(_short(sources[0]) + "_retopo"), _ensure_material())
        name = _short(node)
        groups = [cmds.sets(["%s.vtx[%d]" % (node, i) for i in lod["sets"][key]], name="%s_%s" % (name, key))
                  for key in FACE_SETS if lod["sets"][key]]
        if groups:
            cmds.sets(groups, name=name + "_faceloopSets")
        full = _from_face_space(full, yup)
        _set_text(node, "faceloopMarks", json.dumps(
            dict((k, [full[i].x, full[i].y, full[i].z]) for k, i in t["marks"].items())))
        _set_text(node, "faceloopLevel", str(level))
        cmds.select(node)
    # 沒有正在做的拓樸（或就是上一次做的頭），就直接接著用鬆弛、貼回表面這些工具修
    if not _retopo_exists() or cmds.ls(STATE.retopo, long=True)[0] in previous:
        STATE.retopo = STATE.retopo_name = cmds.ls(node)[0]
        STATE.last_ring = None
        _notify("status")
    return node


def face_trust(node, count, counts, connects):
    """每個點 1 或 0；0 的點（眼皮、嘴唇內側）不要貼到雕刻，跟著鄰居走。"""
    level = _get_text(node, "faceloopLevel")
    if level is not None:
        lod = face_template()["levels"][int(level)]
        if lod["count"] == count:
            loose = set(lod["sets"]["loose"])
            return array.array("d", (0.0 if i in loose else 1.0 for i in range(count)))
    # 布線改過就認不出來了：放開開口邊和它的下一圈
    seen, at = {}, 0
    for c in counts:
        f = connects[at:at + c]
        at += c
        for k in range(c):
            e = (min(f[k], f[k - 1]), max(f[k], f[k - 1]))
            seen[e] = seen.get(e, 0) + 1
    border = set(i for e, n in seen.items() if n == 1 for i in e)
    ring = set(i for e in seen if e[0] in border or e[1] in border for i in e)
    return array.array("d", (0.0 if i in ring else 1.0 for i in range(count)))


def face_commit_detail(flat, quads, cage):
    with _one_undo("FaceLoop detail"):
        node = _undoable_mesh(_from_face_space(flat, _y_up()), [4] * (len(quads) // 4), list(quads),
                              _next_name(_short(cage) + "_detail"), "initialShadingGroup")
        cmds.hide(cage)
        cmds.select(node)
    return node


# -- 標記點 -------------------------------------------------------------------
def face_marks():
    """場景裡的標記點：{名字: 定位點}。"""
    out = {}
    if face_ready() and cmds.objExists(FACE_MARK_GRP):
        for n in cmds.listRelatives(FACE_MARK_GRP, children=True, fullPath=True) or []:
            key = _get_text(n, "faceloopMark")
            if key in face_template()["marks"]:
                out[key] = n
    return out


def _guess_marks(box):
    """還沒算過時，依模型的外框猜大概的位置，讓人從那裡開始拖。"""
    t = face_template()
    yup = _y_up()
    a, b = _to_face_space(box[:3], yup), _to_face_space(box[3:], yup)
    lo, hi = [min(x) for x in zip(a, b)], [max(x) for x in zip(a, b)]
    tlo, thi = t["bounds"]
    k = (hi[2] - lo[2]) / (thi[2] - tlo[2])
    flat = [(t["guess"][name][i] - (tlo[i] + thi[i]) / 2.0) * k + (lo[i] + hi[i]) / 2.0
            for name in t["marks"] for i in range(3)]
    return dict((name, [p.x, p.y, p.z]) for name, p in zip(t["marks"], _from_face_space(flat, yup)))


def face_show_marks(sources, result):
    """在五官位置放定位點，拖動時會吸附在雕刻上。"""
    box = cmds.exactWorldBoundingBox(sources)
    stored = _get_text(result, "faceloopMarks")
    where = json.loads(stored) if stored else _guess_marks(box)
    size = max(box[3] - box[0], box[4] - box[1], box[5] - box[2]) * 0.02
    with _one_undo("FaceLoop markers"):
        face_clear_marks()
        group = cmds.group(empty=True, name=FACE_MARK_GRP)
        for name, p in where.items():
            loc = cmds.parent(cmds.spaceLocator(name="FL_" + name.replace(".", "_"))[0], group)[0]
            loc = cmds.ls(loc, long=True)[0]
            shape = cmds.listRelatives(loc, shapes=True, fullPath=True)[0]
            for ax in "XYZ":
                cmds.setAttr(shape + ".localScale" + ax, size)
            cmds.setAttr(shape + ".overrideEnabled", True)
            cmds.setAttr(shape + ".overrideColor", {"L": 6, "R": 13}.get(name[-1], 17))  # 左藍、右紅、中間黃
            cmds.xform(loc, worldSpace=True, translation=p)
            _set_text(loc, "faceloopMark", name)
        cmds.select(clear=True)
    shapes = _mesh_shapes(sources)
    if shapes:
        cmds.makeLive(max(shapes, key=lambda s: om.MFnMesh(_dag(s)).numPolygons))


def face_clear_marks():
    if cmds.objExists(FACE_MARK_GRP):
        cmds.delete(FACE_MARK_GRP)


def face_read_marks():
    yup = _y_up()
    ids = face_template()["marks"]
    return dict((ids[k], _to_face_space(cmds.xform(n, q=True, worldSpace=True, translation=True), yup))
                for k, n in face_marks().items())


def face_pick_mark(name):
    n = face_marks().get(name)
    if n:
        cmds.select(n)
        cmds.setToolTo("moveSuperContext")
    return bool(n)


def face_toggle_visible(nodes):
    """顯示或隱藏雕刻，回傳新的狀態。"""
    on = not all(cmds.getAttr(n + ".visibility") for n in nodes)
    for n in nodes:
        cmds.setAttr(n + ".visibility", on)
    return on


def _face_stop(run):
    """停掉計算、拿掉預覽。介面被刪除時也會呼叫，所以這裡不能碰任何 Qt 物件。"""
    job, preview = run["job"], run["preview"]
    run["job"] = run["preview"] = None
    if job:
        job.free()
    if preview:
        try:
            preview.remove()
        except Exception:  # Maya 正在關閉或開新場景
            pass


# ---------------------------------------------------------------------------
# PT 材質（Substance 3D Painter）
# ---------------------------------------------------------------------------
# 讀 PT 輸出的檔名，配對場景裡的材質或模型，再把貼圖接好。
# 接出來的節點都有 ptLink 開頭的屬性，再按一次只會更新，不會多出一套。

# -- 讀檔名 -------------------------------------------------------------------
PT_IMAGE_EXT = {".png", ".tif", ".tiff", ".tga", ".jpg", ".jpeg", ".exr", ".bmp"}
PT_SKIP_DIRS = {".mayaswatches", "autosave", "__pycache__"}
PT_MAX_DEPTH = 3
PT_MAX_FILES = 5000

PT_LABEL = {
    "basecolor": u"顏色", "metalness": u"金屬", "roughness": u"粗糙", "glossiness": u"光澤",
    "normal": u"法線", "height": u"高度", "emissive": u"發光", "opacity": u"透明",
    "ao": u"AO", "transmission": u"穿透", "orm": u"ORM 合併圖",
    "unitymask": u"Unity 金屬＋光滑", "maskmap": u"Unity Mask Map",
}

_PT_SEP = r"[ _\-]?"
# 順序重要：長的、會被短的誤認的放前面
_PT_PATTERNS = [
    ("unused", r"world{0}space{0}normals?|bent{0}normals?|coat{0}(?:opacity|roughness|colou?r|normal|ior|specular{0}level)"
               r"|sheen{0}(?:opacity|roughness|colou?r)|scattering(?:{0}(?:colou?r|distance|scale))?|absorption{0}colou?r"
               r"|specular{0}(?:level|edge{0}colou?r|colou?r)|specular|anisotropy{0}(?:level|angle)|curvature|thickness|position"),
    ("orm", r"occlusion{0}roughness{0}metal(?:lic|ness)|metal(?:lic|ness){0}roughness|orm"),
    ("maskmap", r"mask{0}map"),
    ("unitymask", r"metal(?:lic|ness){0}(?:smoothness|gloss(?:iness)?)"),
    ("basecolor", r"base{0}colou?r|base{0}map|albedo(?:{0}transparency)?|diffuse(?:{0}colou?r)?|colou?r"),
    ("ao", r"(?:mixed{0})?ao|ambient{0}occlusion|occlusion"),
    ("metalness", r"metalness|metallic"),
    ("roughness", r"roughness|rough"),
    ("glossiness", r"glossiness|gloss|smoothness"),
    ("normal", r"normal(?:{0}(?:map|opengl|directx|ogl|gl|dx))?|nrm"),
    ("height", r"height|displacement|disp"),
    ("emissive", r"emissive(?:{0}colou?r)?|emission(?:{0}colou?r)?"),
    ("opacity", r"opacity|alpha|transparency"),
    ("transmission", r"transmissive|transmission|translucency"),
]
_PT_CHANNEL_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:" + "|".join("(?P<%s>%s)" % (k, p.replace("{0}", _PT_SEP)) for k, p in _PT_PATTERNS)
    + r")(?![0-9A-Za-z])", re.I)
_PT_UDIM_RE = re.compile(r"[._\- ](1[0-9]{3})$")
# 通道名稱後面允許出現的字：色彩空間、解析度、位元深度、法線格式
_PT_TAIL_WORDS = set("utility srgb raw texture aces acescg aces2065 linear lin rec rec709 scene data tx encoded input "
                  "generic ap1 opengl directx ogl gl dx map".split())
_PT_TAIL_NUM = re.compile(r"^(?:\d{1,4}|\d{1,2}k|\d{1,2}bits?|v\d+)$")


class PTTexture(object):
    """一張貼圖（UDIM 時是一組）。"""

    def __init__(self, channel, path, tag, ext):
        self.channel, self.path, self.tag, self.ext = channel, path, tag, ext
        self.tiles = {}            # udim -> path
        self.mtime = 0

    @property
    def is_udim(self):
        return bool(self.tiles)

    @property
    def normal_hint(self):
        words = set(re.split(r"[^0-9a-z]+", self.tag))
        if words & {"directx", "dx", "normaldirectx", "normaldx"}:
            return "directx"
        if words & {"opengl", "ogl", "gl", "normalopengl", "normalogl", "normalgl"}:
            return "opengl"
        return None


class PTTextureSet(object):
    def __init__(self, name, folder):
        self.name, self.folder = name, folder
        self.maps = {}             # channel -> Texture
        self.unused = []           # 認得但不會接的通道檔名

    @property
    def mtime(self):
        return max(t.mtime for t in self.maps.values())

    @property
    def udim_count(self):
        return max([len(t.tiles) for t in self.maps.values()] or [0])


def pt_parse_name(filename):
    """回傳 (貼圖組名稱, 通道, 標記字串, udim)；認不出來回傳 None。"""
    stem, _ = os.path.splitext(filename)
    udim = None
    m = _PT_UDIM_RE.search(stem)
    if m:
        udim, stem = m.group(1), stem[:m.start()]
    for hit in reversed(list(_PT_CHANNEL_RE.finditer(stem))):
        tail = stem[hit.end():].lower()
        words = [w for w in re.split(r"[^0-9a-z]+", tail) if w]
        if all(w in _PT_TAIL_WORDS or _PT_TAIL_NUM.match(w) for w in words):
            name = stem[:hit.start()].strip(" _-.")
            return name, hit.lastgroup, (hit.group(0) + " " + tail).lower(), udim
    return None


def pt_scan_folder(root):
    """掃描資料夾，回傳 ([TextureSet], [認不出來的檔名])。"""
    root = os.path.abspath(root)
    found, unknown, count = {}, [], 0
    for folder, dirs, files in os.walk(root):
        depth = os.path.relpath(folder, root).count(os.sep) + (folder != root)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in PT_SKIP_DIRS) \
            if depth < PT_MAX_DEPTH else []
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            if ext not in PT_IMAGE_EXT or f.startswith("."):
                continue
            count += 1
            if count > PT_MAX_FILES:
                break
            parsed = pt_parse_name(f)
            if not parsed:
                unknown.append(f)
                continue
            name, channel, tag, udim = parsed
            name = name or os.path.basename(folder)
            ts = found.setdefault((folder, name.lower()), PTTextureSet(name, folder.replace("\\", "/")))
            if channel == "unused":
                ts.unused.append(f)
                continue
            path = os.path.join(folder, f).replace("\\", "/")
            # 同一通道可能有好幾種版本（png/exr、GL/DX），先分開收
            tex = ts.maps.setdefault(channel, {}).setdefault((ext, tag), PTTexture(channel, path, tag, ext))
            if udim:
                tex.tiles[udim] = path
            tex.mtime = max(tex.mtime, os.path.getmtime(path))
    sets = []
    for ts in found.values():
        chosen = {}
        for channel, variants in ts.maps.items():
            # 法線優先用 OpenGL；其他取最新輸出的
            tex = max(variants.values(), key=lambda t: (t.normal_hint == "opengl", t.mtime))
            if tex.tiles:
                if list(tex.tiles) == ["1024"]:      # 檔名結尾是解析度，不是 UDIM
                    tex.tiles = {}
                else:
                    tex.path = tex.tiles[min(tex.tiles)]
            chosen[channel] = tex
        ts.maps = chosen
        if chosen:
            sets.append(ts)
    sets.sort(key=lambda s: (s.name.lower(), s.folder))
    return sets, unknown


def pt_normal_format(path, samples=40000):
    """看像素判斷法線貼圖是 OpenGL 還是 DirectX；看不出來回傳 None。

    高度變化產生的法線，X 往下的變化和 Y 往右的變化必須互相抵銷（旋度為 0）。
    綠色通道方向反了，兩者的正負關係就會跟著反過來。
    """
    img = QtGui.QImage(path)
    if img.isNull() or img.width() < 8 or img.height() < 8:
        return None
    img = img.convertToFormat(QtGui.QImage.Format_RGB888)
    w, h, stride = img.width(), img.height(), img.bytesPerLine()
    data = bytes(img.constBits())
    rnd = random.Random(7)

    def slope(x, y, c):
        i = y * stride + x * 3
        z = max(data[i + 2] / 127.5 - 1.0, 0.1)
        return -(data[i + c] / 127.5 - 1.0) / z

    ab = aa = bb = 0.0
    for _ in range(samples):
        x, y = rnd.randrange(1, w - 1), rnd.randrange(1, h - 1)
        a = slope(x, y + 1, 0) - slope(x, y - 1, 0)
        b = slope(x + 1, y, 1) - slope(x - 1, y, 1)
        if abs(a) > 1.0 or abs(b) > 1.0:            # UV 邊界
            continue
        ab += a * b
        aa += a * a
        bb += b * b
    if aa < 1e-3 or bb < 1e-3:
        return None
    r = ab / (aa * bb) ** 0.5
    if abs(r) < 0.12:
        return None
    return "opengl" if r < 0 else "directx"


# -- 對應場景裡的材質和模型 ---------------------------------------------------
def _pt_norm(name):
    return re.sub(r"[^0-9a-z]+", "_", name.split(":")[-1].lower()).strip("_")


def _pt_leaf(node):
    return node.split("|")[-1].split(":")[-1]


def _pt_first(items):
    return items[0] if items else None


def pt_scene_materials():
    """場景裡有指定到模型的材質：[{sg, mat, set}]，不含 Maya 預設材質。"""
    out = []
    for sg in cmds.ls(type="shadingEngine") or []:
        if sg in ("initialShadingGroup", "initialParticleSE"):
            continue
        mat = _pt_first(cmds.listConnections(sg + ".surfaceShader", source=True, destination=False))
        linked = _pt_get(sg, "ptLinkSet")
        if mat and (cmds.sets(sg, query=True) or linked):
            out.append({"sg": sg, "mat": mat, "set": linked})
    return out


def pt_scene_meshes():
    shapes = cmds.ls(type="mesh", noIntermediate=True, long=True) or []
    return sorted(set(cmds.listRelatives(shapes, parent=True, fullPath=True) or [])) if shapes else []


def pt_mesh_items(nodes):
    """把選取的東西換成可以指定材質的項目：面保持原樣，物件和群組換成底下的網格。"""
    out = []
    for n in nodes:
        if ".f[" in n:
            out.append(n)
        elif "." in n:
            continue
        elif cmds.nodeType(n) == "mesh":
            out.append(n)
        else:
            out += cmds.listRelatives(n, allDescendents=True, type="mesh", noIntermediate=True, fullPath=True) or []
    return out


def pt_match_target(set_name, materials, meshes):
    """替貼圖組找對應：之前接過的 → 同名材質 → 同名模型。找不到回傳 None。"""
    for m in materials:
        if m["set"] == set_name:
            return ("sg", m["sg"])
    key = _pt_norm(set_name)
    if not key:
        return None

    def best(pairs):
        exact = [v for n, v in pairs if n == key]
        if exact:
            return exact[0] if len(set(exact)) == 1 else None
        # PT 常見檔名是「模型檔名_貼圖組名稱」
        tails = sorted(((len(n), v) for n, v in pairs if n and key.endswith("_" + n)), reverse=True)
        return tails[0][1] if tails and (len(tails) == 1 or tails[0][0] > tails[1][0]
                                         or tails[0][1] == tails[1][1]) else None

    free = [m for m in materials if not m["set"]]
    # OBJ 匯出時 PT 拿到的是 shading group 的名字，所以兩種都比
    sg = best([(_pt_norm(m["mat"]), m["sg"]) for m in free] + [(_pt_norm(m["sg"]), m["sg"]) for m in free])
    if sg:
        return ("sg", sg)
    mesh = best([(_pt_norm(_pt_leaf(t)), t) for t in meshes])
    return ("mesh", mesh) if mesh else None


# -- 接節點 -------------------------------------------------------------------
PT_MATERIALS = [
    ("aiStandardSurface", u"Arnold（aiStandardSurface）"),
    ("openPBRSurface", u"OpenPBR（openPBRSurface）"),
    ("standardSurface", u"Maya 標準（standardSurface）"),
]
_PT_STD = {
    "basecolor": "baseColor", "metalness": "metalness", "roughness": "specularRoughness",
    "normal": "normalCamera", "emissive": "emissionColor", "opacity": "opacity",
    "transmission": "transmission", "_set": {"base": 1.0}, "_emit": ("emission", 1.0),
}
PT_ATTRS = {
    "aiStandardSurface": _PT_STD,
    "standardSurface": _PT_STD,
    "openPBRSurface": {
        "basecolor": "baseColor", "metalness": "baseMetalness", "roughness": "specularRoughness",
        "normal": "normalCamera", "emissive": "emissionColor", "opacity": "geometryOpacity",
        "transmission": "transmissionWeight", "_set": {"baseWeight": 1.0},
        # Arnold 以 1000 nits 對應 Standard Surface 的 emission = 1
        "_emit": ("emissionLuminance", 1000.0),
    },
}
_PT_PLACE2D = ("coverage translateFrame rotateFrame mirrorU mirrorV stagger wrapU wrapV repeatUV offset rotateUV "
            "noiseUV vertexUvOne vertexUvTwo vertexUvThree vertexCameraOne").split()
PT_SPACES = {
    "srgb": ["sRGB", "sRGB Encoded Rec.709 (sRGB)", "Utility - sRGB - Texture", "sRGB - Texture", "srgb_tx"],
    "raw": ["Raw", "Utility - Raw", "raw", "Data"],
    "linear": ["scene-linear Rec.709-sRGB", "scene-linear Rec. 709-sRGB", "Linear Rec.709 (sRGB)",
               "Utility - Linear - sRGB", "lin_srgb"],
    "acescg": ["ACEScg", "ACES - ACEScg"],
}
PT_DEFAULTS = {"material": "aiStandardSurface", "normal": "auto", "height": "auto", "height_scale": 0.1, "ao": False}


def _pt_has(node, attr):
    return bool(cmds.attributeQuery(attr, node=node, exists=True))


def _pt_get(node, attr):
    return cmds.getAttr(node + "." + attr) if _pt_has(node, attr) else None


def _pt_set(node, attr, value):
    """有這個屬性才設，回傳有沒有設成功。"""
    if not _pt_has(node, attr):
        return False
    if isinstance(value, str):
        cmds.setAttr(node + "." + attr, value, type="string")
    else:
        cmds.setAttr(node + "." + attr, value)
    return True


def _pt_tag(node, **values):
    for attr, value in values.items():
        if not _pt_has(node, attr):
            cmds.addAttr(node, longName=attr, dataType="string")
        cmds.setAttr(node + "." + attr, value, type="string")


def _pt_node_name(text, suffix=""):
    base = re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_") or "ptMaterial"
    if base[0].isdigit():
        base = "_" + base
    return base + suffix


def _pt_clear_inputs(plug):
    """清掉 plug 和它的子屬性（R/G/B、X/Y/Z）上的輸入。"""
    node, attr = plug.split(".", 1)
    children = cmds.attributeQuery(attr, node=node, listChildren=True) or []
    pairs = set()
    for p in [plug] + [node + "." + c for c in children]:
        found = cmds.listConnections(p, source=True, destination=False, plugs=True, connections=True) or []
        pairs.update(zip(found[0::2], found[1::2]))
    for dst, src in pairs:
        cmds.disconnectAttr(src, dst)


def _pt_feeds(node, plug):
    """node 是否已經（直接或隔著其他節點）接到 plug。"""
    sources = cmds.listConnections(plug, source=True, destination=False) or []
    return node in sources or bool(sources and node in (cmds.listHistory(sources) or []))


def _pt_wire(src, dst):
    """把 src 接到 dst。已經接著就不動，保留使用者自己插在中間的調色節點。"""
    if _pt_feeds(src.split(".")[0], dst):
        return
    _pt_clear_inputs(dst)
    cmds.connectAttr(src, dst, force=True)


def pt_pick_space(kind):
    names = cmds.colorManagementPrefs(query=True, inputSpaceNames=True) or []
    for want in PT_SPACES[kind]:
        if want in names:
            return want
    lower = {n.lower(): n for n in names}
    for want in PT_SPACES[kind]:
        if want.lower() in lower:
            return lower[want.lower()]
    return None


def pt_color_kind(tex):
    """顏色類貼圖該用哪個色彩空間。"""
    words = set(re.split(r"[^0-9a-z]+", tex.tag))
    for word, kind in (("acescg", "acescg"), ("raw", "raw"), ("linear", "linear"), ("lin", "linear"), ("srgb", "srgb")):
        if word in words:
            return kind
    return "linear" if tex.ext == ".exr" else "srgb"


class PTBuilder(object):
    """把一個貼圖組接到一個 shading group。重複執行會更新，不會多長一套節點。"""

    def __init__(self, ts, opts):
        self.ts, self.opts = ts, dict(PT_DEFAULTS, **opts)
        self.done, self.warn, self.info = [], [], []
        self.sg = self.mat = self.uid = None

    # ---- 管理節點
    def owned(self, role):
        for node in cmds.ls("*.ptLinkOwner", objectsOnly=True, recursive=True) or []:
            if cmds.getAttr(node + ".ptLinkOwner") == self.uid and _pt_get(node, "ptLinkRole") == role:
                return node
        return None

    def node(self, role, node_type, suffix, **kind):
        node = self.owned(role)
        if not node:
            node = cmds.shadingNode(node_type, name=_pt_node_name(self.ts.name, suffix), **(kind or {"asUtility": True}))
            _pt_tag(node, ptLinkOwner=self.uid, ptLinkRole=role)
        return node

    def drop(self, *roles):
        for role in roles:
            node = self.owned(role)
            if node:
                cmds.delete(node)

    def file(self, channel, color=False):
        tex = self.ts.maps[channel]
        fresh = not self.owned("file_" + channel)
        node = self.node("file_" + channel, "file", "_" + channel, asTexture=True, isColorManaged=True)
        if fresh:
            place = self.node("place2d", "place2dTexture", "_place2d")
            for attr in _PT_PLACE2D:
                cmds.connectAttr(place + "." + attr, node + "." + attr, force=True)
            cmds.connectAttr(place + ".outUV", node + ".uvCoord", force=True)
            cmds.connectAttr(place + ".outUvFilterSize", node + ".uvFilterSize", force=True)
        _pt_set(node, "fileTextureName", tex.path)
        _pt_set(node, "uvTilingMode", 3 if tex.is_udim else 0)
        space = pt_pick_space(pt_color_kind(tex) if color else "raw")
        if space:
            _pt_set(node, "ignoreColorSpaceFileRules", True)
            _pt_set(node, "colorSpace", space)
        else:
            self.warn.append(u"%s：場景的色彩設定裡找不到對應的色彩空間，請自己檢查" % PT_LABEL[channel])
        return node

    # ---- 材質與 shading group
    def prepare(self, target):
        kind, value = target
        if kind == "sg":
            self.sg = value
        else:
            for sg in cmds.ls(type="shadingEngine") or []:
                if _pt_get(sg, "ptLinkSet") == self.ts.name:
                    self.sg = sg
            if not self.sg:
                self.sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True,
                                    name=_pt_node_name(self.ts.name, "SG"))
        self.uid = _pt_get(self.sg, "ptLinkId") or uuid.uuid4().hex
        _pt_tag(self.sg, ptLinkId=self.uid, ptLinkSet=self.ts.name)

        want = self.opts["material"]
        old = _pt_first(cmds.listConnections(self.sg + ".surfaceShader", source=True, destination=False))
        if old and cmds.nodeType(old) == want:
            self.mat = old
            return
        new = cmds.shadingNode(want, asShader=True, name=_pt_node_name(self.ts.name, "_new"))
        cmds.connectAttr(new + ".outColor", self.sg + ".surfaceShader", force=True)
        name = _pt_node_name(self.ts.name)
        if old:
            if _pt_get(old, "ptLinkOwner") == self.uid:            # 之前是我們建的，換類型就換掉
                name = _pt_leaf(old)
                cmds.delete(old)
            elif not (cmds.referenceQuery(old, isNodeReferenced=True) or old in (cmds.ls(defaultNodes=True) or [])):
                # 新材質沿用原本的名字，之後再匯出 FBX 給 PT，貼圖組才對得上
                name = _pt_leaf(old)
                kept = cmds.rename(old, name + "_old")
                self.info.append(u"原本的材質保留成 %s" % kept)
        self.mat = cmds.rename(new, name)
        _pt_tag(self.mat, ptLinkOwner=self.uid, ptLinkRole="mat")

    def assign(self, target, selection):
        kind, value = target
        if kind == "mesh":
            cmds.sets(pt_mesh_items([value]), edit=True, forceElement=self.sg)
        elif kind == "selection":
            if selection:
                cmds.sets(selection, edit=True, forceElement=self.sg)
            elif not cmds.sets(self.sg, query=True):
                self.warn.append(u"沒有選取模型，材質建好了但還沒指定")

    def shapes(self):
        out = []
        for item in cmds.sets(self.sg, query=True) or []:
            shape = item.split(".")[0]
            if cmds.nodeType(shape) == "transform":
                shape = _pt_first(cmds.listRelatives(shape, shapes=True, noIntermediate=True, fullPath=True))
            if shape and shape not in out:
                out.append(shape)
        return out

    # ---- 各通道
    def plug(self, channel, src, label=None):
        attr = PT_ATTRS[self.opts["material"]][channel]
        if not _pt_has(self.mat, attr):
            self.warn.append(u"%s：這種材質沒有 %s，沒有接" % (PT_LABEL[channel], attr))
            return
        _pt_wire(src, self.mat + "." + attr)
        self.done.append(label or PT_LABEL[channel])

    def scalar_source(self, maps):
        """找出金屬、粗糙、AO 各自來自哪張圖的哪個通道。"""
        out = {}
        if "orm" in maps:
            f = self.file("orm")
            out.update(ao=f + ".outColorR", roughness=f + ".outColorG", metalness=f + ".outColorB")
        packed = "unitymask" if "unitymask" in maps else "maskmap" if "maskmap" in maps else None
        if packed:
            f = self.file(packed)
            out["metalness"] = f + ".outColorR"
            out["roughness"] = self.invert(packed, f + ".outAlpha")
            if packed == "maskmap":
                out["ao"] = f + ".outColorG"
        if "glossiness" in maps:
            out["roughness"] = self.invert("glossiness", self.file("glossiness") + ".outColorR")
        for channel in ("metalness", "roughness"):
            if channel in maps:
                out[channel] = self.file(channel) + ".outColorR"
        if "ao" in maps and self.opts["ao"]:
            out["ao"] = self.file("ao") + ".outColorR"
        return out

    def invert(self, channel, src):
        rev = self.node("rev_" + channel, "reverse", "_%s_reverse" % channel)
        _pt_wire(src, rev + ".inputX")
        return rev + ".outputX"

    def build(self, target, selection):
        self.prepare(target)
        self.assign(target, selection)
        maps, table = self.ts.maps, PT_ATTRS[self.opts["material"]]
        for attr, value in table["_set"].items():
            if not cmds.listConnections(self.mat + "." + attr, source=True, destination=False):
                _pt_set(self.mat, attr, value)

        scalars = self.scalar_source(maps)
        if "basecolor" in maps:
            base = self.file("basecolor", color=True) + ".outColor"
            if self.opts["ao"] and scalars.get("ao"):
                mult = self.node("ao_mult", "multiplyDivide", "_ao_multiply")
                _pt_wire(base, mult + ".input1")
                for axis in "XYZ":
                    _pt_wire(scalars["ao"], mult + ".input2" + axis)
                if not _pt_feeds(mult, self.mat + "." + table["basecolor"]):
                    _pt_clear_inputs(self.mat + "." + table["basecolor"])
                base = mult + ".output"
                self.done.append(u"AO")
            elif self.owned("ao_mult"):
                self.drop("ao_mult", "file_ao")
            self.plug("basecolor", base)
        for channel in ("metalness", "roughness"):
            if scalars.get(channel):
                self.plug(channel, scalars[channel])
        self.build_normal(maps)
        self.build_height(maps)
        if "emissive" in maps:
            self.plug("emissive", self.file("emissive", color=True) + ".outColor")
            _pt_set(self.mat, *table["_emit"])
        if "opacity" in maps:
            f = self.file("opacity")
            self.plug("opacity", f + (".outColorR" if table["opacity"] == "geometryOpacity" else ".outColor"))
            for shape in self.shapes():
                _pt_set(shape, "aiOpaque", False)
        if "transmission" in maps:
            self.plug("transmission", self.file("transmission") + ".outColorR")

    def bump(self):
        node = self.node("bump", "bump2d", "_bump2d")
        for attr in ("aiFlipR", "aiFlipG", "aiSwapTangents"):    # MtoA 預設會翻轉，PT 的圖不用
            _pt_set(node, attr, False)
        return node

    def build_normal(self, maps):
        if "normal" not in maps:
            return
        if self.opts["height"] == "bump" and "height" in maps:   # 使用者選了用高度取代法線
            self.drop("file_normal")
            return
        tex, fmt = maps["normal"], self.opts["normal"]
        if fmt == "auto":
            fmt = tex.normal_hint or pt_normal_format(tex.path)
            if not fmt:
                fmt = "opengl"
                self.warn.append(u"看不出法線格式，先當 OpenGL；凹凸相反時改選 DirectX 再接一次")
        bump = self.bump()
        _pt_set(bump, "bumpInterp", 1)
        _pt_set(bump, "bumpDepth", 1.0)
        _pt_set(bump, "aiFlipG", fmt == "directx")
        _pt_wire(self.file("normal") + ".outAlpha", bump + ".bumpValue")
        self.plug("normal", bump + ".outNormal", u"法線（%s）" % ("DirectX" if fmt == "directx" else "OpenGL"))
        if fmt == "directx":
            self.warn.append(u"法線是 DirectX：Arnold 算圖已修正，但視窗預覽的凹凸會相反。PT 改輸出 OpenGL 就會一致")

    def build_height(self, maps):
        mode = self.opts["height"]
        if mode == "auto":                                       # PT 輸出的法線已包含高度細節
            mode = "none" if "normal" in maps else "bump"
        if "height" not in maps:
            return
        if mode != "displacement":
            self.drop("disp")
        if mode == "none":
            self.drop("file_height")
            if self.opts["height"] == "auto":
                self.info.append(u"高度沒有接，法線已經包含高度細節")
            if "normal" not in maps:
                self.drop("bump")
            return
        scale = float(self.opts["height_scale"])
        f = self.file("height")
        _pt_set(f, "alphaIsLuminance", True)
        if mode == "bump":
            _pt_set(f, "alphaGain", 1.0)
            _pt_set(f, "alphaOffset", 0.0)
            bump = self.bump()
            _pt_set(bump, "bumpInterp", 0)
            _pt_set(bump, "bumpDepth", scale)
            _pt_wire(f + ".outAlpha", bump + ".bumpValue")
            _pt_wire(bump + ".outNormal", self.mat + "." + PT_ATTRS[self.opts["material"]]["normal"])
            self.done.append(u"高度（凹凸）")
            return
        # PT 的高度以中間灰為 0，所以把 0.5 平移到 0
        _pt_set(f, "alphaGain", scale)
        _pt_set(f, "alphaOffset", -scale / 2.0)
        disp = self.node("disp", "displacementShader", "_displacement", asShader=True)
        _pt_wire(f + ".outAlpha", disp + ".displacement")
        _pt_wire(disp + ".displacement", self.sg + ".displacementShader")
        for shape in self.shapes():
            if _pt_get(shape, "aiSubdivType") == 0:
                # 有開平滑預覽用 catclark，沒開用 linear，才不會改變外形
                _pt_set(shape, "aiSubdivType", 1 if _pt_get(shape, "displaySmoothMesh") else 2)
                _pt_set(shape, "aiSubdivIterations", max(_pt_get(shape, "aiSubdivIterations") or 0, 2))
        self.done.append(u"高度（置換）")


def pt_material_type(name):
    """確認材質類型可以用，不行就退到 standardSurface。回傳 (可用類型, 提醒)。"""
    if name == "aiStandardSurface" and not cmds.pluginInfo("mtoa", query=True, loaded=True):
        try:
            cmds.loadPlugin("mtoa", quiet=True)
        except RuntimeError:
            pass
    if name in (cmds.allNodeTypes() or []):
        return name, None
    if name == "aiStandardSurface":
        return "standardSurface", u"Arnold（mtoa）沒有載入，先改用 Maya 標準材質"
    return "standardSurface", u"這個版本的 Maya 沒有 %s，先改用 Maya 標準材質" % name


def pt_connect(jobs, opts):
    """jobs: [(TextureSet, target)]。整批可以用一次 Undo 還原。回傳 [{set, done, warn, info, error}]。"""
    opts = dict(PT_DEFAULTS, **opts)
    selection = cmds.ls(selection=True, long=True) or []
    pickable = pt_mesh_items(selection)
    opts["material"], note = pt_material_type(opts["material"])
    results = []
    cmds.undoInfo(openChunk=True, chunkName="PT Link")
    try:
        for ts, target in jobs:
            b, error = PTBuilder(ts, opts), None
            try:
                b.build(target, pickable)
            except Exception as exc:                             # 一組失敗不影響其他組
                traceback.print_exc()
                error = str(exc).strip() or exc.__class__.__name__
            results.append({"set": ts, "done": b.done, "warn": ([note] if note else []) + b.warn, "info": b.info,
                            "error": error})
        if selection:
            cmds.select([s for s in selection if cmds.objExists(s)], replace=True)
        else:
            cmds.select(clear=True)
        pt_show_textures()
    finally:
        cmds.undoInfo(closeChunk=True)
    return results


def pt_show_textures():
    for panel in cmds.getPanel(type="modelPanel") or []:
        try:
            cmds.modelEditor(panel, edit=True, displayTextures=True)
        except RuntimeError:
            pass


def pt_reload_textures():
    """PT 重新輸出（檔名不變）後，叫 Maya 和 Arnold 重讀。回傳張數。"""
    nodes = [n for n in cmds.ls("*.ptLinkOwner", objectsOnly=True, recursive=True) or [] if cmds.nodeType(n) == "file"]
    for n in nodes:
        cmds.setAttr(n + ".fileTextureName", cmds.getAttr(n + ".fileTextureName"), type="string")
        if _pt_get(n, "uvTilingMode"):
            try:
                cmds.ogs(regenerateUVTilePreview=n)
            except RuntimeError:
                pass
    if nodes and hasattr(cmds, "arnoldFlushCache"):
        try:
            cmds.arnoldFlushCache(textures=True)
        except RuntimeError:
            pass
    return len(nodes)


# -- 介面用的小工具 -----------------------------------------------------------
PT_STRIP = (("basecolor", u"顏色"), ("metalness", u"金屬"), ("roughness", u"粗糙"), ("normal", u"法線"),
            ("height", u"高度"), ("emissive", u"發光"), ("opacity", u"透明"))


def pt_covered(ts):
    """這組貼圖涵蓋哪些通道（合併圖會展開）。"""
    have = set(ts.maps)
    if have & {"orm", "unitymask", "maskmap"}:
        have |= {"metalness", "roughness"}
    if "glossiness" in have:
        have.add("roughness")
    return have


def pt_thumb(path, size):
    reader = QtGui.QImageReader(path)
    reader.setAutoTransform(True)
    if reader.canRead():
        reader.setScaledSize(QtCore.QSize(size, size))
        img = reader.read()
        if not img.isNull():
            return QtGui.QPixmap.fromImage(img)
    return None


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

try:
    from PySide6 import QtSvg
except ImportError:
    try:
        from PySide2 import QtSvg
    except ImportError:
        QtSvg = None

# 圖示：Master Icons（soft 風格，16／20／24px 各自微調），授權見檔案最後
MASTER_ICONS = {
"target": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"8\" cy=\"8\" r=\"6\"/><circle cx=\"8\" cy=\"8\" r=\"3.3333\"/><circle cx=\"8\" cy=\"8\" r=\"0.8\" fill=\"currentColor\" stroke=\"none\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"10\" cy=\"10\" r=\"7.5\"/><circle cx=\"10\" cy=\"10\" r=\"4.1667\"/><circle cx=\"10\" cy=\"10\" r=\"1\" fill=\"currentColor\" stroke=\"none\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"12\" cy=\"12\" r=\"9\"/><circle cx=\"12\" cy=\"12\" r=\"5\"/><circle cx=\"12\" cy=\"12\" r=\"1.2\" fill=\"currentColor\" stroke=\"none\"/></svg>"
},
"contour": {
"16": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2 3.3333A6 2 0 0 1 14 3.3333V12.6667A6 2 0 0 1 2 12.6667Z\"/><path d=\"M2.1686 2.8626A0.7975 0.7975 0 0 0 2 3.3333V4.3638Q2.0474 4.4083 2.0992 4.452Q2.6298 4.8987 3.5993 5.2219Q4.5232 5.5299 5.726 5.6886A17.9406 17.9406 0 0 0 10.274 5.6886Q11.4767 5.5299 12.4008 5.2219Q13.3702 4.8987 13.9008 4.452Q13.9526 4.4083 14 4.3638V3.3333A0.791 0.791 0 0 0 13.8314 2.8626A0.4999 0.4999 0 0 0 13.5 3.3333Q13.5 3.4821 13.2567 3.687Q12.8725 4.0105 12.0845 4.2732Q11.2512 4.551 10.1432 4.6972A16.9428 16.9428 0 0 1 5.8568 4.6972Q4.7488 4.551 3.9155 4.2732Q3.1275 4.0105 2.7433 3.687Q2.5 3.4821 2.5 3.3333A0.5002 0.5002 0 0 0 2.1686 2.8626Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"20": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.5 4.1667A7.5 2.5 0 0 1 17.5 4.1667V15.8333A7.5 2.5 0 0 1 2.5 15.8333Z\"/><path d=\"M2.7107 3.5783A1.0731 1.0731 0 0 0 2.5132 4.0183Q2.5 4.0924 2.5 4.1667V5.4548Q2.5592 5.5105 2.624 5.565Q3.2873 6.1235 4.4991 6.5274Q5.6541 6.9124 7.1575 7.1108A22.4227 22.4227 0 0 0 12.8425 7.1108Q14.3459 6.9124 15.5009 6.5274Q16.7127 6.1235 17.3759 5.565Q17.4408 5.5105 17.5 5.4548V4.1667A0.8937 0.8937 0 0 0 17.4208 3.8044Q17.3706 3.6903 17.2894 3.5783A0.6247 0.6247 0 0 0 16.875 4.1667Q16.875 4.3528 16.5709 4.6088Q16.0906 5.0132 15.1057 5.3415Q14.064 5.6888 12.6789 5.8715A21.1677 21.1677 0 0 1 7.3211 5.8715Q5.936 5.6888 4.8943 5.3415Q3.9094 5.0132 3.4291 4.6088Q3.125 4.3528 3.125 4.1667A0.6251 0.6251 0 0 0 2.7107 3.5783Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"24": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3 5A9 3 0 0 1 21 5V19A9 3 0 0 1 3 19Z\"/><path d=\"M3.2534 4.2941A1.2878 1.2878 0 0 0 3.016 4.822Q3.0001 4.9109 3 5V6.5447Q3.0716 6.612 3.15 6.6779Q3.9461 7.3477 5.4 7.8322Q6.7859 8.294 8.5897 8.532A26.9061 26.9061 0 0 0 15.4103 8.532Q17.2141 8.294 18.6 7.8322Q20.0539 7.3477 20.85 6.6779Q20.9284 6.612 21 6.5447V5A1.1109 1.1109 0 0 0 20.857 4.4684Q20.8095 4.3807 20.7466 4.2941A0.75 0.75 0 0 0 20.25 4.9992Q20.2498 5.2227 19.8844 5.5301Q19.3077 6.0153 18.1258 6.4091Q16.8758 6.8256 15.2141 7.0449A25.4093 25.4093 0 0 1 8.7859 7.0449Q7.1242 6.8256 5.8742 6.4091Q4.6923 6.0153 4.1156 5.5301Q3.7502 5.2227 3.75 4.9992A0.7501 0.7501 0 0 0 3.2534 4.2941Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>"
},
"strip": {
"16": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"3.3333\" cy=\"12.6667\" r=\"1.5\"/><circle cx=\"12.6667\" cy=\"3.3333\" r=\"1.5\"/><path d=\"M11.2526 3.8337A1.4998 1.4998 0 0 1 11.2524 2.8337A8.5 8.5 0 0 0 2.8337 11.2524A1.4998 1.4998 0 0 1 3.8337 11.2526A7.5001 7.5001 0 0 1 11.2526 3.8337Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"20": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"4.1667\" cy=\"15.8333\" r=\"1.875\"/><circle cx=\"15.8333\" cy=\"4.1667\" r=\"1.875\"/><path d=\"M14.0653 4.7922A1.8822 1.8822 0 0 1 14.0649 3.5422Q12.0927 3.5605 10.2557 4.2877Q8.2097 5.0977 6.6537 6.6537Q5.0977 8.2097 4.2877 10.2557Q3.5604 12.0929 3.5422 14.0654A1.8747 1.8747 0 0 1 4.7922 14.0657Q4.8103 12.3315 5.4499 10.7158Q6.1646 8.9105 7.5376 7.5376Q8.9105 6.1646 10.7158 5.4499Q12.3313 4.8104 14.0653 4.7922Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"24": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"5\" cy=\"19\" r=\"2.25\"/><circle cx=\"19\" cy=\"5\" r=\"2.25\"/><path d=\"M16.8789 5.7506A2.2505 2.2505 0 0 1 16.8784 4.2506Q14.5115 4.2724 12.3068 5.1452Q9.8516 6.1172 7.9844 7.9844Q6.1172 9.8516 5.1452 12.3068Q4.2724 14.5115 4.2506 16.8784A2.2505 2.2505 0 0 1 5.7506 16.8789Q5.7723 14.7978 6.5399 12.8589Q7.3975 10.6926 9.045 9.045Q10.6926 7.3975 12.8589 6.5399Q14.7978 5.7723 16.8789 5.7506Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>"
},
"quaddraw": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.6556 12.4849L3.2844 10.1793A0.7 0.7 0 0 1 3.4647 9.8686L10.505 2.8283A0.7 0.7 0 0 1 11.495 2.8283L13.1717 4.505A0.7 0.7 0 0 1 13.1717 5.495L6.1314 12.5353A0.7 0.7 0 0 1 5.8207 12.7156L3.5151 13.3444A0.7 0.7 0 0 1 2.6556 12.4849Z\"/><path d=\"M9.6667 3.6667L12.3333 6.3333\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.239 15.9015L4.1178 12.6793A0.7 0.7 0 0 1 4.2981 12.3686L13.255 3.4117A0.7 0.7 0 0 1 14.245 3.4117L16.5883 5.755A0.7 0.7 0 0 1 16.5883 6.745L7.6314 15.7019A0.7 0.7 0 0 1 7.3207 15.8822L4.0985 16.761A0.7 0.7 0 0 1 3.239 15.9015Z\"/><path d=\"M12.0833 4.5833L15.4167 7.9167\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.8223 19.3182L4.9511 15.1793A0.7 0.7 0 0 1 5.1314 14.8686L16.005 3.995A0.7 0.7 0 0 1 16.995 3.995L20.005 7.005A0.7 0.7 0 0 1 20.005 7.995L9.1314 18.8686A0.7 0.7 0 0 1 8.8207 19.0489L4.6818 20.1777A0.7 0.7 0 0 1 3.8223 19.3182Z\"/><path d=\"M14.5 5.5L18.5 9.5\"/></svg>"
},
"relax": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2 4C4 1.3333 6 6.6667 8 4S12 6.6667 14 4\"/><path d=\"M2 8C4 5.3333 6 10.6667 8 8S12 10.6667 14 8\"/><path d=\"M2 12C4 9.3333 6 14.6667 8 12S12 14.6667 14 12\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.5 5C5 1.6667 7.5 8.3333 10 5S15 8.3333 17.5 5\"/><path d=\"M2.5 10C5 6.6667 7.5 13.3333 10 10S15 13.3333 17.5 10\"/><path d=\"M2.5 15C5 11.6667 7.5 18.3333 10 15S15 18.3333 17.5 15\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3 6C6 2 9 10 12 6S18 10 21 6\"/><path d=\"M3 12C6 8 9 16 12 12S18 16 21 12\"/><path d=\"M3 18C6 14 9 22 12 18S18 22 21 18\"/></svg>"
},
"snap": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.3333 2.2333Q3.3333 2 3.5667 2H5.7667Q6 2 6 2.2333V9.3333C6 12 10 12 10 9.3333V2.2333Q10 2 10.2333 2H12.4333Q12.6667 2 12.6667 2.2333V9.3333C12.6667 15.5333 3.3333 15.5333 3.3333 9.3333Z\"/><path d=\"M3.3333 4.6667L6 4.6667\"/><path d=\"M10 4.6667L12.6667 4.6667\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M4.1667 2.7917Q4.1667 2.5 4.4583 2.5H7.2083Q7.5 2.5 7.5 2.7917V11.6667C7.5 15 12.5 15 12.5 11.6667V2.7917Q12.5 2.5 12.7917 2.5H15.5417Q15.8333 2.5 15.8333 2.7917V11.6667C15.8333 19.4167 4.1667 19.4167 4.1667 11.6667Z\"/><path d=\"M4.1667 5.8333L7.5 5.8333\"/><path d=\"M12.5 5.8333L15.8333 5.8333\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M5 3.35Q5 3 5.35 3H8.65Q9 3 9 3.35V14C9 18 15 18 15 14V3.35Q15 3 15.35 3H18.65Q19 3 19 3.35V14C19 23.3 5 23.3 5 14Z\"/><path d=\"M5 7L9 7\"/><path d=\"M15 7L19 7\"/></svg>"
},
"merge": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"4\" cy=\"3.6667\" r=\"1.6667\"/><circle cx=\"4\" cy=\"12.3333\" r=\"1.6667\"/><circle cx=\"12\" cy=\"10.6667\" r=\"1.6667\"/><path d=\"M4 5.3333L4 10.6667\"/><path d=\"M4 5.3333C4 8.6667 7 10.6667 10.3333 10.6667\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"5\" cy=\"4.5833\" r=\"2.0833\"/><circle cx=\"5\" cy=\"15.4167\" r=\"2.0833\"/><circle cx=\"15\" cy=\"13.3333\" r=\"2.0833\"/><path d=\"M5 6.6667L5 13.3333\"/><path d=\"M5 6.6667C5 10.8333 8.75 13.3333 12.9167 13.3333\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"6\" cy=\"5.5\" r=\"2.5\"/><circle cx=\"6\" cy=\"18.5\" r=\"2.5\"/><circle cx=\"18\" cy=\"16\" r=\"2.5\"/><path d=\"M6 8L6 16\"/><path d=\"M6 8C6 13 10.5 16 15.5 16\"/></svg>"
},
"mirror": {
"16": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M8 1.6667L8 14.3333\"/><path d=\"M5.6667 6.3298L5.6667 11.45A0.55 0.55 0 0 1 5.1167 12L2.5566 12A0.55 0.55 0 0 1 2.0647 11.204L4.6248 6.0839A0.55 0.55 0 0 1 5.6667 6.3298Z\"/><path d=\"M10.3333 6.3298L10.3333 11.45A0.55 0.55 0 0 0 10.8833 12L13.4434 12A0.55 0.55 0 0 0 13.9353 11.204L11.3752 6.0839A0.55 0.55 0 0 0 10.3333 6.3298Z\"/></svg>",
"20": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M10 2.0833L10 17.9167\"/><path d=\"M7.0833 7.9123L7.0833 14.3125A0.6875 0.6875 0 0 1 6.3958 15L3.1957 15A0.6875 0.6875 0 0 1 2.5808 14.005L5.7809 7.6048A0.6875 0.6875 0 0 1 7.0833 7.9123Z\"/><path d=\"M12.9167 7.9123L12.9167 14.3125A0.6875 0.6875 0 0 0 13.6042 15L16.8043 15A0.6875 0.6875 0 0 0 17.4192 14.005L14.2191 7.6048A0.6875 0.6875 0 0 0 12.9167 7.9123Z\"/></svg>",
"24": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M12 2.5L12 21.5\"/><path d=\"M8.5 9.4948L8.5 17.175A0.825 0.825 0 0 1 7.675 18L3.8349 18A0.825 0.825 0 0 1 3.097 16.806L6.9371 9.1258A0.825 0.825 0 0 1 8.5 9.4948Z\"/><path d=\"M15.5 9.4948L15.5 17.175A0.825 0.825 0 0 0 16.325 18L20.1651 18A0.825 0.825 0 0 0 20.903 16.806L17.0629 9.1258A0.825 0.825 0 0 0 15.5 9.4948Z\"/></svg>"
},
"seam": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"4\" cy=\"4\" r=\"2\"/><circle cx=\"4\" cy=\"12\" r=\"2\"/><path d=\"M5.4142 5.4142L13.3333 13.3333\"/><path d=\"M5.4142 10.5858L13.3333 2.6667\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"5\" cy=\"5\" r=\"2.5\"/><circle cx=\"5\" cy=\"15\" r=\"2.5\"/><path d=\"M6.7678 6.7678L16.6667 16.6667\"/><path d=\"M6.7678 13.2322L16.6667 3.3333\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"6\" cy=\"6\" r=\"3\"/><circle cx=\"6\" cy=\"18\" r=\"3\"/><path d=\"M8.1213 8.1213L20 20\"/><path d=\"M8.1213 15.8787L20 4\"/></svg>"
},
"cut": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2.6667\" width=\"12\" height=\"10.6667\" rx=\"1\"/><path d=\"M2 6L14 6\"/><path d=\"M2 10L14 10\"/><path d=\"M8 6L8 10\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"3.3333\" width=\"15\" height=\"13.3333\" rx=\"1.25\"/><path d=\"M2.5 7.5L17.5 7.5\"/><path d=\"M2.5 12.5L17.5 12.5\"/><path d=\"M10 7.5L10 12.5\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"1.5\"/><path d=\"M3 9L21 9\"/><path d=\"M3 15L21 15\"/><path d=\"M12 9L12 15\"/></svg>"
},
"sew": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2.6667\" width=\"12\" height=\"10.6667\" rx=\"1\"/><path d=\"M2 6L14 6\"/><path d=\"M2 10L14 10\"/><path d=\"M8 2.6667L8 6\"/><path d=\"M8 10L8 13.3333\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"3.3333\" width=\"15\" height=\"13.3333\" rx=\"1.25\"/><path d=\"M2.5 7.5L17.5 7.5\"/><path d=\"M2.5 12.5L17.5 12.5\"/><path d=\"M10 3.3333L10 7.5\"/><path d=\"M10 12.5L10 16.6667\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"1.5\"/><path d=\"M3 9L21 9\"/><path d=\"M3 15L21 15\"/><path d=\"M12 4L12 9\"/><path d=\"M12 15L12 20\"/></svg>"
},
"reset": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.1626 8.6029A4.8333 4.8333 0 0 0 12.5278 9.5552A4.8333 4.8333 0 0 0 4.5522 4.5549L2.653 6.3845A0.5001 0.5001 0 0 1 2.4222 6.492A0.7044 0.7044 0 0 1 1.8413 5.9111A0.4998 0.4998 0 0 1 1.9862 5.6401L3.8478 3.8451Q4.7383 2.9615 5.9133 2.5222Q7.2234 2.0323 8.6132 2.1898Q10.003 2.3473 11.1703 3.1179A5.8276 5.8276 0 0 1 13.4737 9.8799Q13.0195 11.2028 12.0149 12.176A5.8276 5.8276 0 0 1 4.9149 12.9636Q3.7213 12.2343 2.9883 11.0431Q2.3309 9.9747 2.1708 8.7305A0.5 0.5 0 0 1 2.5032 8.1942Q2.6066 8.1862 2.7088 8.1685A0.4998 0.4998 0 0 1 3.1626 8.6029Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M2.3333 2.3333L2.3333 5.8A0.2 0.2 0 0 0 2.5333 6L6 6\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.9532 10.7535Q4.119 12.0422 4.7999 13.1487Q5.559 14.3826 6.7952 15.1379Q8.0313 15.8933 9.4756 16.0059A6.0357 6.0357 0 0 0 15.6598 11.9443Q16.1302 10.5741 15.9281 9.1396A6.0358 6.0358 0 0 0 10.6259 3.9793Q9.1864 3.8162 7.8295 4.3235Q6.6125 4.7786 5.6902 5.6937L3.3143 7.9822A0.626 0.626 0 0 1 3.0069 8.1185Q2.7352 8.0852 2.5333 7.8834Q2.3315 7.6815 2.2982 7.4098A0.6257 0.6257 0 0 1 2.4829 7.0501L4.8098 4.8063Q5.923 3.7019 7.3917 3.1527Q9.0294 2.5404 10.7666 2.7372Q12.5039 2.9341 13.963 3.8974A7.2849 7.2849 0 0 1 16.8422 12.3501Q16.2744 14.0038 15.0186 15.2202A7.2846 7.2846 0 0 1 6.1434 16.2045Q4.6515 15.2929 3.7353 13.8038Q2.9135 12.4683 2.7134 10.9131A0.625 0.625 0 0 1 3.9257 10.6341A0.6251 0.6251 0 0 1 3.9532 10.7535Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M2.9167 2.9167L2.9167 7.3A0.2 0.2 0 0 0 3.1167 7.5L7.5 7.5\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M4.7439 12.9043Q4.9428 14.4506 5.7599 15.7784Q6.6709 17.2591 8.1543 18.1655Q9.6377 19.0719 11.3708 19.207A7.243 7.243 0 0 0 18.7919 14.333Q19.3562 12.6888 19.1136 10.9674A7.2427 7.2427 0 0 0 12.751 4.7752Q11.0237 4.5794 9.3954 5.1882Q7.935 5.7343 6.8282 6.8324L3.9984 9.5604A0.7507 0.7507 0 0 1 3.5911 9.7445Q3.2672 9.7107 3.0282 9.4718Q2.7893 9.2328 2.7555 8.9089A0.7509 0.7509 0 0 1 2.9794 8.4601L5.7718 5.7676Q7.1075 4.4423 8.87 3.7832Q10.8352 3.0484 12.9199 3.2847Q15.0046 3.5209 16.7555 4.6769Q18.3258 5.7136 19.3311 7.3042Q20.3364 8.8949 20.5991 10.7581Q20.8917 12.8357 20.2105 14.82Q19.5294 16.8044 18.0223 18.2641Q16.6708 19.5733 14.9004 20.2111Q13.1301 20.8489 11.2541 20.7025Q9.1624 20.5394 7.3722 19.4455Q5.5819 18.3514 4.4824 16.5645Q3.4963 14.962 3.2561 13.0957A0.75 0.75 0 0 1 4.7109 12.761A0.7523 0.7523 0 0 1 4.7439 12.9043Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M3.5 3.5L3.5 8.8A0.2 0.2 0 0 0 3.7 9L9 9\"/></svg>"
},
"unfold": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.6667 6L2.6667 3.6667A1 1 0 0 1 3.6667 2.6667L6 2.6667\"/><path d=\"M10 2.6667L12.3333 2.6667A1 1 0 0 1 13.3333 3.6667L13.3333 6\"/><path d=\"M13.3333 10L13.3333 12.3333A1 1 0 0 1 12.3333 13.3333L10 13.3333\"/><path d=\"M6 13.3333L3.6667 13.3333A1 1 0 0 1 2.6667 12.3333L2.6667 10\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.3333 7.5L3.3333 4.5833A1.25 1.25 0 0 1 4.5833 3.3333L7.5 3.3333\"/><path d=\"M12.5 3.3333L15.4167 3.3333A1.25 1.25 0 0 1 16.6667 4.5833L16.6667 7.5\"/><path d=\"M16.6667 12.5L16.6667 15.4167A1.25 1.25 0 0 1 15.4167 16.6667L12.5 16.6667\"/><path d=\"M7.5 16.6667L4.5833 16.6667A1.25 1.25 0 0 1 3.3333 15.4167L3.3333 12.5\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M4 9L4 5.5A1.5 1.5 0 0 1 5.5 4L9 4\"/><path d=\"M15 4L18.5 4A1.5 1.5 0 0 1 20 5.5L20 9\"/><path d=\"M20 15L20 18.5A1.5 1.5 0 0 1 18.5 20L15 20\"/><path d=\"M9 20L5.5 20A1.5 1.5 0 0 1 4 18.5L4 15\"/></svg>"
},
"optimize": {
"16": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2 4.6667H3.3333C5 4.6667 6.3333 4.1667 8 3.3333C9.6667 4.1667 11 4.6667 12.6667 4.6667H14\"/><path d=\"M3.3333 4.6667L1.3333 10.6667Q3.3333 12.3333 5.3333 10.6667Z\"/><path d=\"M12.6667 4.6667L10.6667 10.6667Q12.6667 12.3333 14.6667 10.6667Z\"/><path d=\"M8 1.3333L8 14.6667\"/><path d=\"M4.6667 14.6667L11.3333 14.6667\"/></svg>",
"20": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.5 5.8333H4.1667C6.25 5.8333 7.9167 5.2083 10 4.1667C12.0833 5.2083 13.75 5.8333 15.8333 5.8333H17.5\"/><path d=\"M4.1667 5.8333L1.6667 13.3333Q4.1667 15.4167 6.6667 13.3333Z\"/><path d=\"M15.8333 5.8333L13.3333 13.3333Q15.8333 15.4167 18.3333 13.3333Z\"/><path d=\"M10 1.6667L10 18.3333\"/><path d=\"M5.8333 18.3333L14.1667 18.3333\"/></svg>",
"24": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3 7H5C7.5 7 9.5 6.25 12 5C14.5 6.25 16.5 7 19 7H21\"/><path d=\"M5 7L2 16Q5 18.5 8 16Z\"/><path d=\"M19 7L16 16Q19 18.5 22 16Z\"/><path d=\"M12 2L12 22\"/><path d=\"M7 22L17 22\"/></svg>"
},
"layout": {
"16": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2\" width=\"12\" height=\"4.6667\" rx=\"0.8\"/><rect x=\"2\" y=\"9.3333\" width=\"6\" height=\"4.6667\" rx=\"0.8\"/><rect x=\"10.6667\" y=\"9.3333\" width=\"3.3333\" height=\"4.6667\" rx=\"0.8\"/></svg>",
"20": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"2.5\" width=\"15\" height=\"5.8333\" rx=\"1\"/><rect x=\"2.5\" y=\"11.6667\" width=\"7.5\" height=\"5.8333\" rx=\"1\"/><rect x=\"13.3333\" y=\"11.6667\" width=\"4.1667\" height=\"5.8333\" rx=\"1\"/></svg>",
"24": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"3\" width=\"18\" height=\"7\" rx=\"1.25\"/><rect x=\"3\" y=\"14\" width=\"9\" height=\"7\" rx=\"1.25\"/><rect x=\"16\" y=\"14\" width=\"5\" height=\"7\" rx=\"1.25\"/></svg>"
},
"checker": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"2.5\" width=\"4\" height=\"4\" rx=\"1\"/><rect x=\"9.5\" y=\"2.5\" width=\"4\" height=\"4\" rx=\"1\"/><rect x=\"2.5\" y=\"9.5\" width=\"4\" height=\"4\" rx=\"1\"/><rect x=\"9.5\" y=\"9.5\" width=\"4\" height=\"4\" rx=\"1\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"3\" width=\"5.25\" height=\"5.25\" rx=\"1.25\"/><rect x=\"11.75\" y=\"3\" width=\"5.25\" height=\"5.25\" rx=\"1.25\"/><rect x=\"3\" y=\"11.75\" width=\"5.25\" height=\"5.25\" rx=\"1.25\"/><rect x=\"11.75\" y=\"11.75\" width=\"5.25\" height=\"5.25\" rx=\"1.25\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3.5\" y=\"3.5\" width=\"6.5\" height=\"6.5\" rx=\"1.5\"/><rect x=\"14\" y=\"3.5\" width=\"6.5\" height=\"6.5\" rx=\"1.5\"/><rect x=\"3.5\" y=\"14\" width=\"6.5\" height=\"6.5\" rx=\"1.5\"/><rect x=\"14\" y=\"14\" width=\"6.5\" height=\"6.5\" rx=\"1.5\"/></svg>"
},
"uveditor": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2.6667\" width=\"12\" height=\"10.6667\" rx=\"1\"/><path d=\"M5.3356 13.3334H4.1667A0.5 0.5 0 0 1 4.293 13.0011L9.4854 7.1596Q9.6862 6.9338 9.9881 6.925Q10.29 6.9162 10.5036 7.1298L14 10.6262V11.8333A0.5006 0.5006 0 0 1 13.6465 11.6869L10.0214 8.0618L5.3356 13.3334Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><circle cx=\"5\" cy=\"5.6667\" r=\"0.9\" fill=\"currentColor\" stroke=\"none\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"3.3333\" width=\"15\" height=\"13.3333\" rx=\"1.25\"/><path d=\"M6.6696 16.6666H5.2083A0.6248 0.6248 0 0 1 5.3662 16.2514L11.892 8.91Q12.1286 8.6438 12.4845 8.6335Q12.8403 8.6231 13.092 8.8748L17.5 13.2828V14.7917A0.6248 0.6248 0 0 1 17.0581 14.6086L12.5267 10.0773L6.6696 16.6666Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><circle cx=\"6.25\" cy=\"7.0833\" r=\"1.1\" fill=\"currentColor\" stroke=\"none\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"1.5\"/><path d=\"M8.0035 20H6.25A0.7506 0.7506 0 0 1 6.4394 19.5017L14.2985 10.6602Q14.571 10.3538 14.9808 10.3418Q15.3906 10.3298 15.6805 10.6197L21 15.9394V17.75A0.7488 0.7488 0 0 1 20.4697 17.5303L15.0321 12.0928L8.0035 20Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><circle cx=\"7.5\" cy=\"8.5\" r=\"1.25\" fill=\"currentColor\" stroke=\"none\"/></svg>"
},
"auto": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.3414 3.6747L6.5253 7.8586A0.2 0.2 0 0 1 6.5253 8.1414L2.3414 12.3253A0.2 0.2 0 0 1 2 12.1839L2 3.8161A0.2 0.2 0 0 1 2.3414 3.6747Z\"/><path d=\"M9.6747 3.6747L13.8586 7.8586A0.2 0.2 0 0 1 13.8586 8.1414L9.6747 12.3253A0.2 0.2 0 0 1 9.3333 12.1839L9.3333 3.8161A0.2 0.2 0 0 1 9.6747 3.6747Z\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.8414 4.5081L8.1919 9.8586A0.2 0.2 0 0 1 8.1919 10.1414L2.8414 15.4919A0.2 0.2 0 0 1 2.5 15.3505L2.5 4.6495A0.2 0.2 0 0 1 2.8414 4.5081Z\"/><path d=\"M12.0081 4.5081L17.3586 9.8586A0.2 0.2 0 0 1 17.3586 10.1414L12.0081 15.4919A0.2 0.2 0 0 1 11.6667 15.3505L11.6667 4.6495A0.2 0.2 0 0 1 12.0081 4.5081Z\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.3414 5.3414L9.8586 11.8586A0.2 0.2 0 0 1 9.8586 12.1414L3.3414 18.6586A0.2 0.2 0 0 1 3 18.5172L3 5.4828A0.2 0.2 0 0 1 3.3414 5.3414Z\"/><path d=\"M14.3414 5.3414L20.8586 11.8586A0.2 0.2 0 0 1 20.8586 12.1414L14.3414 18.6586A0.2 0.2 0 0 1 14 18.5172L14 5.4828A0.2 0.2 0 0 1 14.3414 5.3414Z\"/></svg>"
},
"refresh": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.1767 6.5674A5.9666 5.9666 0 0 1 12.3585 3.6514L13.7126 5.0075A0.5 0.5 0 0 1 13.8253 5.2444A0.7044 0.7044 0 0 1 13.2444 5.8253A0.5008 0.5008 0 0 1 12.9797 5.6869L11.6364 4.3432Q10.6813 3.3314 9.3396 2.9629Q7.9979 2.5945 6.66 2.9768Q5.3222 3.359 4.3776 4.3807Q3.4331 5.4023 3.1567 6.766A0.5 0.5 0 0 1 2.1667 6.6649A0.4988 0.4988 0 0 1 2.1767 6.5674Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M13.3333 2.3333L13.3333 5.1333A0.2 0.2 0 0 1 13.1333 5.3333L10.3333 5.3333\"/><path d=\"M2.1747 10.7556A0.5008 0.5008 0 0 0 2.3131 11.0203L3.6415 12.3486A5.9659 5.9659 0 0 0 13.8276 9.4084A0.5 0.5 0 0 0 12.8631 9.1632L12.8433 9.234Q12.5669 10.5977 11.6224 11.6193Q10.6778 12.641 9.34 13.0232Q8.0021 13.4055 6.6604 13.0371Q5.3187 12.6686 4.3636 11.6568L2.9925 10.2874A0.5 0.5 0 0 0 2.7556 10.1747A0.7044 0.7044 0 0 0 2.1747 10.7556Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M2.6667 13.6667L2.6667 10.8667A0.2 0.2 0 0 1 2.8667 10.6667L5.6667 10.6667\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.7207 8.2092A7.4584 7.4584 0 0 1 15.4482 4.5643L17.1425 6.2615A0.6242 0.6242 0 0 1 17.2852 6.5765Q17.2519 6.8482 17.05 7.0501Q16.8481 7.2519 16.5764 7.2852A0.626 0.626 0 0 1 16.2247 7.1086L14.5455 5.429A6.209 6.209 0 0 0 3.939 8.4873A0.625 0.625 0 0 1 2.7092 8.3004L2.7207 8.2092Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M16.6667 2.9167L16.6667 6.4667A0.2 0.2 0 0 1 16.4667 6.6667L12.9167 6.6667\"/><path d=\"M2.7148 13.4235A0.6252 0.6252 0 0 0 2.8914 13.7752L4.5518 15.4357A7.4572 7.4572 0 0 0 17.2845 11.7606A0.6249 0.6249 0 0 0 16.0791 11.454L16.0542 11.5426A6.2085 6.2085 0 0 1 5.4419 14.5581L3.7385 12.8574A0.6263 0.6263 0 0 0 3.4235 12.7148Q3.1518 12.7481 2.9499 12.9499Q2.7481 13.1518 2.7148 13.4235Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M3.3333 17.0833L3.3333 13.5333A0.2 0.2 0 0 1 3.5333 13.3333L7.0833 13.3333\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.2649 9.8511A8.95 8.95 0 0 1 18.5378 5.4772L20.5519 7.4921A0.7502 0.7502 0 0 1 20.7444 7.9089Q20.7106 8.2328 20.4717 8.4718Q20.2328 8.7107 19.9089 8.7445A0.7498 0.7498 0 0 1 19.4697 8.5303L17.4545 6.5148A7.4506 7.4506 0 0 0 4.7269 10.1848A0.75 0.75 0 0 1 3.251 9.9605A0.7541 0.7541 0 0 1 3.2649 9.8511Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M20 3.5L20 7.8A0.2 0.2 0 0 1 19.8 8L15.5 8\"/><path d=\"M3.2555 16.0911A0.7498 0.7498 0 0 0 3.4697 16.5303L5.4622 18.5228A8.9489 8.9489 0 0 0 20.7416 14.1127A0.7501 0.7501 0 0 0 19.2947 13.7448A0.7501 0.7501 0 0 0 19.265 13.8511A7.4502 7.4502 0 0 1 6.5303 17.4697L4.5079 15.4481A0.7505 0.7505 0 0 0 4.0911 15.2555Q3.7672 15.2893 3.5282 15.5282Q3.2893 15.7672 3.2555 16.0911Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/><path d=\"M4 20.5L4 16.2A0.2 0.2 0 0 1 4.2 16L8.5 16\"/></svg>"
},
"eye": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M1.6667 8C3.3333 5 5.3333 3.6667 8 3.6667C10.6667 3.6667 12.6667 5 14.3333 8C12.6667 11 10.6667 12.3333 8 12.3333C5.3333 12.3333 3.3333 11 1.6667 8Z\"/><circle cx=\"8\" cy=\"8\" r=\"2\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.0833 10C4.1667 6.25 6.6667 4.5833 10 4.5833C13.3333 4.5833 15.8333 6.25 17.9167 10C15.8333 13.75 13.3333 15.4167 10 15.4167C6.6667 15.4167 4.1667 13.75 2.0833 10Z\"/><circle cx=\"10\" cy=\"10\" r=\"2.5\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.5 12C5 7.5 8 5.5 12 5.5C16 5.5 19 7.5 21.5 12C19 16.5 16 18.5 12 18.5C8 18.5 5 16.5 2.5 12Z\"/><circle cx=\"12\" cy=\"12\" r=\"3\"/></svg>"
},
"new": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3 8L13 8\"/><path d=\"M8 3L8 13\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M4 10L16 10\"/><path d=\"M10 4L10 16\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M4.5 12L19.5 12\"/><path d=\"M12 4.5L12 19.5\"/></svg>"
},
"bridge": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"8\" cy=\"8\" r=\"1.5\"/><path d=\"M1.5 13.6667Q1.5 11.5502 2.1056 10.1876Q2.6619 8.9358 3.7405 8.2809Q4.6051 7.756 5.8736 7.5926Q6.1967 7.551 6.576 7.5286A1.4996 1.4996 0 0 0 6.5965 8.5292Q6.2742 8.5493 6.0014 8.5845Q4.943 8.7208 4.2595 9.1357Q3.4486 9.6281 3.0194 10.5937Q2.5 11.7624 2.5 13.6667A0.5 0.5 0 0 1 1.5096 13.7643A0.5005 0.5005 0 0 1 1.5 13.6667ZM9.424 8.4714Q9.8033 8.449 10.1264 8.4074Q11.3949 8.244 12.2595 7.7191Q13.3381 7.0642 13.8944 5.8124Q14.5 4.4498 14.5 2.3333A0.5 0.5 0 0 0 13.5096 2.2357A0.5005 0.5005 0 0 0 13.5 2.3333Q13.5 4.2376 12.9806 5.4063Q12.5514 6.3719 11.7405 6.8643Q11.057 7.2793 9.9986 7.4155Q9.7258 7.4507 9.4035 7.4708A1.4996 1.4996 0 0 1 9.424 8.4714Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"10\" cy=\"10\" r=\"1.875\"/><path d=\"M1.875 17.0833Q1.875 14.4377 2.632 12.7344Q3.3274 11.1697 4.6757 10.3512Q5.7564 9.695 7.3421 9.4908Q7.7458 9.4388 8.22 9.4108A1.8743 1.8743 0 0 0 8.2456 10.6615Q7.8428 10.6866 7.5017 10.7306Q6.1787 10.9009 5.3244 11.4197Q4.3107 12.0351 3.7743 13.2421Q3.125 14.7029 3.125 17.0833A0.625 0.625 0 0 1 1.887 17.2052A0.6246 0.6246 0 0 1 1.875 17.0833ZM11.78 10.5892Q12.2542 10.5612 12.6579 10.5092Q14.2436 10.305 15.3243 9.6488Q16.6725 8.8303 17.368 7.2656Q18.125 5.5623 18.125 2.9167A0.625 0.625 0 0 0 16.887 2.7948A0.6225 0.6225 0 0 0 16.875 2.9167Q16.875 5.2971 16.2258 6.7579Q15.6892 7.9649 14.6756 8.5803Q13.8213 9.0991 12.4983 9.2694Q12.1572 9.3134 11.7544 9.3385A1.8743 1.8743 0 0 1 11.78 10.5892Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"12\" cy=\"12\" r=\"2.25\"/><path d=\"M2.25 20.5Q2.25 17.3252 3.1584 15.2813Q3.9929 13.4037 5.6108 12.4214Q6.9077 11.634 8.8105 11.389Q9.295 11.3265 9.864 11.293A2.249 2.249 0 0 0 9.8947 12.7938Q9.4113 12.824 9.002 12.8767Q7.4145 13.0811 6.3892 13.7036Q5.1729 14.4421 4.5291 15.8905Q3.75 17.6436 3.75 20.5A0.75 0.75 0 0 1 2.2644 20.6462A0.7487 0.7487 0 0 1 2.25 20.5ZM14.136 12.707Q14.705 12.6735 15.1895 12.611Q17.0923 12.366 18.3892 11.5786Q20.007 10.5963 20.8416 8.7187Q21.75 6.6748 21.75 3.5A0.75 0.75 0 0 0 20.2644 3.3537A0.7487 0.7487 0 0 0 20.25 3.5Q20.25 6.3565 19.4709 8.1095Q18.8272 9.5579 17.6108 10.2964Q16.5855 10.9189 14.998 11.1233Q14.5887 11.176 14.1053 11.2062A2.249 2.249 0 0 1 14.136 12.707Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>"
},
"spread": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.6667\" y=\"4\" width=\"3.3333\" height=\"8\" rx=\"0.5\"/><rect x=\"10\" y=\"5.3333\" width=\"3.3333\" height=\"5.3333\" rx=\"0.5\"/><path d=\"M4.3333 2L4.3333 4\"/><path d=\"M4.3333 12L4.3333 14\"/><path d=\"M11.6667 2L11.6667 5.3333\"/><path d=\"M11.6667 10.6667L11.6667 14\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3.3333\" y=\"5\" width=\"4.1667\" height=\"10\" rx=\"0.65\"/><rect x=\"12.5\" y=\"6.6667\" width=\"4.1667\" height=\"6.6667\" rx=\"0.65\"/><path d=\"M5.4167 2.5L5.4167 5\"/><path d=\"M5.4167 15L5.4167 17.5\"/><path d=\"M14.5833 2.5L14.5833 6.6667\"/><path d=\"M14.5833 13.3333L14.5833 17.5\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"4\" y=\"6\" width=\"5\" height=\"12\" rx=\"0.8\"/><rect x=\"15\" y=\"8\" width=\"5\" height=\"8\" rx=\"0.8\"/><path d=\"M6.5 3L6.5 6\"/><path d=\"M6.5 18L6.5 21\"/><path d=\"M17.5 3L17.5 8\"/><path d=\"M17.5 16L17.5 21\"/></svg>"
},
"box": {
"16": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2\" width=\"2.6667\" height=\"2.6667\" rx=\"0.2\"/><rect x=\"11.3333\" y=\"2\" width=\"2.6667\" height=\"2.6667\" rx=\"0.2\"/><rect x=\"11.3333\" y=\"11.3333\" width=\"2.6667\" height=\"2.6667\" rx=\"0.2\"/><rect x=\"2\" y=\"11.3333\" width=\"2.6667\" height=\"2.6667\" rx=\"0.2\"/><path d=\"M11.3333 2.8333H4.6667V3.8333H11.3333V2.8333ZM2.8333 11.3333H3.8333V4.6667H2.8333V11.3333ZM11.3333 13.1667H4.6667V12.1667H11.3333V13.1667ZM12.1667 11.3333H13.1667V4.6667H12.1667V11.3333Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"20": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"2.5\" width=\"3.3333\" height=\"3.3333\" rx=\"0.2\"/><rect x=\"14.1667\" y=\"2.5\" width=\"3.3333\" height=\"3.3333\" rx=\"0.2\"/><rect x=\"14.1667\" y=\"14.1667\" width=\"3.3333\" height=\"3.3333\" rx=\"0.2\"/><rect x=\"2.5\" y=\"14.1667\" width=\"3.3333\" height=\"3.3333\" rx=\"0.2\"/><path d=\"M14.1667 3.5417H5.8333V4.7917H14.1667V3.5417ZM3.5417 14.1667H4.7917V5.8333H3.5417V14.1667ZM14.1667 16.4583H5.8333V15.2083H14.1667V16.4583ZM15.2083 14.1667H16.4583V5.8333H15.2083V14.1667Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"24": "<!--\nMIT License\n\nCopyright (c) 2020-2026 Paweł Kuna\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"3\" width=\"4\" height=\"4\" rx=\"0.2\"/><rect x=\"17\" y=\"3\" width=\"4\" height=\"4\" rx=\"0.2\"/><rect x=\"17\" y=\"17\" width=\"4\" height=\"4\" rx=\"0.2\"/><rect x=\"3\" y=\"17\" width=\"4\" height=\"4\" rx=\"0.2\"/><path d=\"M17 4.25H7V5.75H17V4.25ZM4.25 17H5.75V7H4.25V17ZM17 19.75H7V18.25H17V19.75ZM18.25 17H19.75V7H18.25V17Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>"
},
"straight": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"5.6667\" y=\"1.6667\" width=\"4.6667\" height=\"12.6667\" rx=\"0.7\" transform=\"rotate(-45 8 8)\"/><path d=\"M10.3333 4.6667L8.5 4.6667\" transform=\"rotate(-45 8 8)\"/><path d=\"M10.3333 8L9.1667 8\" transform=\"rotate(-45 8 8)\"/><path d=\"M10.3333 11.3333L8.5 11.3333\" transform=\"rotate(-45 8 8)\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"7.0833\" y=\"2.0833\" width=\"5.8333\" height=\"15.8333\" rx=\"0.9\" transform=\"rotate(-45 10 10)\"/><path d=\"M12.9167 5L10.625 5\" transform=\"rotate(-45 10 10)\"/><path d=\"M12.9167 7.5L11.4583 7.5\" transform=\"rotate(-45 10 10)\"/><path d=\"M12.9167 10L10.625 10\" transform=\"rotate(-45 10 10)\"/><path d=\"M12.9167 12.5L11.4583 12.5\" transform=\"rotate(-45 10 10)\"/><path d=\"M12.9167 15L10.625 15\" transform=\"rotate(-45 10 10)\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"8.5\" y=\"2.5\" width=\"7\" height=\"19\" rx=\"1.2\" transform=\"rotate(-45 12 12)\"/><path d=\"M15.5 6L12.75 6\" transform=\"rotate(-45 12 12)\"/><path d=\"M15.5 9L13.75 9\" transform=\"rotate(-45 12 12)\"/><path d=\"M15.5 12L12.75 12\" transform=\"rotate(-45 12 12)\"/><path d=\"M15.5 15L13.75 15\" transform=\"rotate(-45 12 12)\"/><path d=\"M15.5 18L12.75 18\" transform=\"rotate(-45 12 12)\"/></svg>"
},
"mergeuv": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M9 4.3333L10 3.3333C11.0125 2.3208 12.6541 2.3208 13.6667 3.3333C14.6792 4.3459 14.6792 5.9875 13.6667 7L11.6667 9C10.6541 10.0125 9.0125 10.0125 8 9\"/><path d=\"M9 4.3333L10 3.3333C11.0125 2.3208 12.6541 2.3208 13.6667 3.3333C14.6792 4.3459 14.6792 5.9875 13.6667 7L11.6667 9C10.6541 10.0125 9.0125 10.0125 8 9\" transform=\"rotate(180 8 8)\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M11.25 5.4167L12.5 4.1667C13.7657 2.901 15.8177 2.901 17.0833 4.1667C18.349 5.4323 18.349 7.4843 17.0833 8.75L14.5833 11.25C13.3177 12.5157 11.2657 12.5157 10 11.25\"/><path d=\"M11.25 5.4167L12.5 4.1667C13.7657 2.901 15.8177 2.901 17.0833 4.1667C18.349 5.4323 18.349 7.4843 17.0833 8.75L14.5833 11.25C13.3177 12.5157 11.2657 12.5157 10 11.25\" transform=\"rotate(180 10 10)\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M13.5 6.5L15 5C16.5188 3.4812 18.9812 3.4812 20.5 5C22.0188 6.5188 22.0188 8.9812 20.5 10.5L17.5 13.5C15.9812 15.0188 13.5188 15.0188 12 13.5\"/><path d=\"M13.5 6.5L15 5C16.5188 3.4812 18.9812 3.4812 20.5 5C22.0188 6.5188 22.0188 8.9812 20.5 10.5L17.5 13.5C15.9812 15.0188 13.5188 15.0188 12 13.5\" transform=\"rotate(180 12 12)\"/></svg>"
},
"normalsphere": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"8\" cy=\"8\" r=\"6\"/><path d=\"M8.7707 2.0497A6.0005 6.0005 0 0 0 7.2293 2.0497Q6.1162 3.1938 5.4813 4.6077Q4.8542 6.0044 4.7648 7.5H2.0209A5.9913 5.9913 0 0 0 2.0209 8.5H4.7648Q4.8542 9.9956 5.4813 11.3923Q6.1162 12.8062 7.2293 13.9503A6.0005 6.0005 0 0 0 8.7707 13.9503Q9.8838 12.8062 10.5187 11.3923Q11.1458 9.9956 11.2352 8.5H13.9791A5.9913 5.9913 0 0 0 13.9791 7.5H11.2352Q11.1458 6.0044 10.5187 4.6077Q9.8838 3.1938 8.7707 2.0497ZM9.6064 5.0173Q10.1455 6.2181 10.2331 7.5H5.7669Q5.8545 6.2181 6.3936 5.0173Q6.971 3.7314 8 2.6921Q9.029 3.7314 9.6064 5.0173ZM6.3936 10.9827Q5.8545 9.7819 5.7669 8.5H10.2331Q10.1455 9.7819 9.6064 10.9827Q9.029 12.2686 8 13.3079Q6.971 12.2686 6.3936 10.9827Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"10\" cy=\"10\" r=\"7.5\"/><path d=\"M10.9634 2.5621A7.504 7.504 0 0 0 9.0366 2.5621Q7.6452 3.9922 6.8517 5.7596Q6.0678 7.5056 5.9561 9.375H2.5261A7.4963 7.4963 0 0 0 2.5261 10.625H5.9561Q6.0678 12.4944 6.8517 14.2404Q7.6452 16.0078 9.0366 17.4378A7.492 7.492 0 0 0 10.9634 17.4378Q12.3547 16.0078 13.1483 14.2404Q13.9322 12.4944 14.0439 10.625H17.4739A7.4963 7.4963 0 0 0 17.4739 9.375H14.0439Q13.9322 7.5056 13.1483 5.7596Q12.3547 3.9922 10.9634 2.5621ZM12.0079 6.2716Q12.6818 7.7726 12.7913 9.375H7.2087Q7.3182 7.7726 7.9921 6.2716Q8.7137 4.6643 10 3.3652Q11.2863 4.6643 12.0079 6.2716ZM7.9921 13.7284Q7.3182 12.2274 7.2087 10.625H12.7913Q12.6818 12.2274 12.0079 13.7284Q11.2863 15.3357 10 16.6348Q8.7137 15.3357 7.9921 13.7284Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"M13.1526 3.071A9.0012 9.0012 0 0 0 10.8474 3.071Q9.1753 4.7885 8.222 6.9116Q7.2814 9.0067 7.1473 11.25H3.031A9.0881 9.0881 0 0 0 3.031 12.75H7.1473Q7.2814 14.9933 8.222 17.0884Q9.1753 19.2116 10.8474 20.9291A9.0133 9.0133 0 0 0 13.1526 20.9291Q14.8247 19.2116 15.778 17.0884Q16.7186 14.9933 16.8527 12.75H20.9689A9.059 9.059 0 0 0 20.9689 11.25H16.8527Q16.7186 9.0067 15.778 6.9116Q14.8247 4.7885 13.1526 3.071ZM14.4095 7.5259Q15.2182 9.3271 15.3495 11.25H8.6505Q8.7818 9.3271 9.5905 7.5259Q10.4565 5.5971 12 4.0382Q13.5435 5.5971 14.4095 7.5259ZM9.5905 16.4741Q8.7818 14.6729 8.6505 12.75H15.3495Q15.2182 14.6729 14.4095 16.4741Q13.5435 18.4028 12 19.9619Q10.4565 18.4028 9.5905 16.4741Z\" fill=\"currentColor\" stroke=\"none\" fill-rule=\"evenodd\"/></svg>"
},
"bang": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2\" y=\"2.6667\" width=\"12\" height=\"10.6667\" rx=\"1\"/><circle cx=\"8\" cy=\"8\" r=\"2.25\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"2.5\" y=\"3.3333\" width=\"15\" height=\"13.3333\" rx=\"1.25\"/><circle cx=\"10\" cy=\"10\" r=\"3\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"1.5\"/><circle cx=\"12\" cy=\"12\" r=\"3.75\"/></svg>"
},
"outline": {
"16": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.3611 2.1111L10.5683 4.6364A0.2 0.2 0 0 1 10.6992 4.7643L11.9609 8.5494A0.2 0.2 0 0 1 11.9126 8.7541L8.7541 11.9126A0.2 0.2 0 0 1 8.5494 11.9609L4.7643 10.6992A0.2 0.2 0 0 1 4.6364 10.5683L2.1111 2.3611A0.2 0.2 0 0 1 2.3611 2.1111Z\"/><path d=\"M8.6667 12L10.1717 13.505A0.7 0.7 0 0 0 11.1617 13.505L13.505 11.1617A0.7 0.7 0 0 0 13.505 10.1717L12 8.6667\"/><circle cx=\"7.3333\" cy=\"7.3333\" r=\"1.3333\"/><path d=\"M2.3333 2.3333L6.2667 6.2667\"/></svg>",
"20": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.8611 2.6111L13.2349 5.803A0.2 0.2 0 0 1 13.3658 5.9309L14.9609 10.716A0.2 0.2 0 0 1 14.9126 10.9207L10.9207 14.9126A0.2 0.2 0 0 1 10.716 14.9609L5.9309 13.3658A0.2 0.2 0 0 1 5.803 13.2349L2.6111 2.8611A0.2 0.2 0 0 1 2.8611 2.6111Z\"/><path d=\"M10.8333 15L12.8383 17.005A0.7 0.7 0 0 0 13.8283 17.005L17.005 13.8283A0.7 0.7 0 0 0 17.005 12.8383L15 10.8333\"/><circle cx=\"9.1667\" cy=\"9.1667\" r=\"1.9167\"/><path d=\"M2.9167 2.9167L7.8333 7.8333\"/></svg>",
"24": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3.3611 3.1111L15.9016 6.9697A0.2 0.2 0 0 1 16.0325 7.0976L17.9609 12.8827A0.2 0.2 0 0 1 17.9126 13.0874L13.0874 17.9126A0.2 0.2 0 0 1 12.8827 17.9609L7.0976 16.0325A0.2 0.2 0 0 1 6.9697 15.9016L3.1111 3.3611A0.2 0.2 0 0 1 3.3611 3.1111Z\"/><path d=\"M13 18L15.505 20.505A0.7 0.7 0 0 0 16.495 20.505L20.505 16.495A0.7 0.7 0 0 0 20.505 15.505L18 13\"/><circle cx=\"11\" cy=\"11\" r=\"2.3\"/><path d=\"M3.5 3.5L9.4 9.4\"/></svg>"
},
"saccade": {
"16": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2 4.6667L2 3A1 1 0 0 1 3 2L4.6667 2\"/><path d=\"M11.3333 2L13 2A1 1 0 0 1 14 3L14 4.6667\"/><path d=\"M14 11.3333L14 13A1 1 0 0 1 13 14L11.3333 14\"/><path d=\"M4.6667 14L3 14A1 1 0 0 1 2 13L2 11.3333\"/><circle cx=\"6\" cy=\"6\" r=\"0.65\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"10\" cy=\"6\" r=\"0.65\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M5.3333 9.3333C6 10.2222 6.8889 10.6667 8 10.6667C9.1111 10.6667 10 10.2222 10.6667 9.3333\"/></svg>",
"20": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\" viewBox=\"0 0 20 20\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.25\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M2.5 5.8333L2.5 3.75A1.25 1.25 0 0 1 3.75 2.5L5.8333 2.5\"/><path d=\"M14.1667 2.5L16.25 2.5A1.25 1.25 0 0 1 17.5 3.75L17.5 5.8333\"/><path d=\"M17.5 14.1667L17.5 16.25A1.25 1.25 0 0 1 16.25 17.5L14.1667 17.5\"/><path d=\"M5.8333 17.5L3.75 17.5A1.25 1.25 0 0 1 2.5 16.25L2.5 14.1667\"/><circle cx=\"7.5\" cy=\"7.5\" r=\"0.8\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"12.5\" cy=\"7.5\" r=\"0.8\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M6.6667 11.6667C7.5 12.7777 8.6111 13.3333 10 13.3333C11.3889 13.3333 12.5 12.7777 13.3333 11.6667\"/></svg>",
"24": "<!--\nISC License\n\nCopyright (c) 2026 Lucide Icons and Contributors\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted, provided that the above\ncopyright notice and this permission notice appear in all copies.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\" AND THE AUTHOR DISCLAIMS ALL WARRANTIES\nWITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF\nMERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR\nANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES\nWHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN\nACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF\nOR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.\n-->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-miterlimit=\"3\"><path d=\"M3 7L3 4.5A1.5 1.5 0 0 1 4.5 3L7 3\"/><path d=\"M17 3L19.5 3A1.5 1.5 0 0 1 21 4.5L21 7\"/><path d=\"M21 17L21 19.5A1.5 1.5 0 0 1 19.5 21L17 21\"/><path d=\"M7 21L4.5 21A1.5 1.5 0 0 1 3 19.5L3 17\"/><circle cx=\"9\" cy=\"9\" r=\"0.9\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"15\" cy=\"9\" r=\"0.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M8 14C9 15.3333 10.3333 16 12 16C13.6667 16 15 15.3333 16 14\"/></svg>"
}
}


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
C_BAD = "#e59a8f"

QSS = """
QWidget#rkRoot { background: %(bg)s; }
QWidget { color: %(text)s; font-size: 12px; }
QLabel#rkTitle { font-size: 15px; font-weight: 500; }
QLabel#rkSection { color: %(text2)s; font-size: 12px; font-weight: 500; padding-top: 4px; }
QLabel#rkHint { color: %(text3)s; font-size: 11px; }
QLabel#rkWarn { color: %(warn)s; font-size: 11px; }
QLabel#rkBad { color: %(bad)s; font-size: 11px; }
QLabel#rkGood { color: %(accent)s; font-size: 11px; }
QLabel#rkValue { background: %(surface)s; border: 1px solid %(line)s; border-radius: 4px; padding: 4px 8px; }
QLabel#rkStatus { color: %(text2)s; padding: 6px 8px; border-top: 1px solid %(line)s; }
QFrame#rkCard { background: %(surface)s; border: 1px solid %(line)s; border-radius: 6px; }
QFrame#rkRow { border: none; border-bottom: 1px solid %(line)s; }
QLabel#rkThumb { background: %(raised)s; border-radius: 4px; color: %(text3)s; }
QPushButton { background: %(raised)s; border: 1px solid %(line)s; border-radius: 4px; padding: 5px 10px; }
QPushButton:hover { background: %(hover)s; }
QPushButton:pressed { background: %(surface)s; }
QPushButton:checked { background: %(accent_dim)s; border-color: %(accent)s; }
QPushButton#rkPrimary { background: %(accent)s; color: #10201e; font-weight: 500; border: none; padding: 9px 12px; font-size: 13px; }
QPushButton#rkPrimary:hover { background: #5cc2b6; }
QPushButton:disabled { color: %(text3)s; }
QPushButton#rkPrimary:disabled { background: %(raised)s; color: %(text3)s; }
QToolButton { background: %(raised)s; border: 1px solid %(line)s; border-radius: 4px; padding: 4px 8px; }
QToolButton:hover { background: %(hover)s; }
QToolButton:checked { background: %(accent_dim)s; border-color: %(accent)s; }
QToolButton#rkFold { background: transparent; border: none; color: %(text2)s; padding: 2px 0; }
QTabWidget::pane { border: none; border-top: 1px solid %(line)s; }
QTabBar::tab { background: transparent; color: %(text2)s; padding: 8px 12px; border: none; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: %(text)s; border-bottom: 2px solid %(accent)s; }
QTabBar::tab:hover { color: %(text)s; }
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit { background: %(surface)s; border: 1px solid %(line)s; border-radius: 4px; padding: 3px 6px; min-height: 18px; }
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
QProgressBar { border: none; border-radius: 2px; background: %(raised)s; }
QProgressBar::chunk { border-radius: 2px; background: %(accent)s; }
QScrollArea { border: none; background: transparent; }
QScrollArea#rkList { background: %(surface)s; border: 1px solid %(line)s; border-radius: 6px; }
QScrollArea > QWidget > QWidget { background: transparent; }
""" % dict(bg=C_BG, surface=C_SURFACE, raised=C_RAISED, hover=C_HOVER, line=C_LINE,
           text=C_TEXT, text2=C_TEXT2, text3=C_TEXT3, accent=C_ACCENT, accent_dim=C_ACCENT_DIM, warn=C_WARN, bad=C_BAD)


def _svg_icon(name, size, color):
    """Master Icons：依顯示大小挑 16／20／24 的版本，用 QtSvg 畫成高解析圖。"""
    if QtSvg is None or name not in MASTER_ICONS:
        return None
    key = "16" if size <= 16 else ("20" if size <= 20 else "24")
    svg = MASTER_ICONS[name][key].replace("currentColor", color)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode("utf-8")))
    if not renderer.isValid():
        return None
    pm = QtGui.QPixmap(size * 2, size * 2)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    renderer.render(p, QtCore.QRectF(0, 0, size * 2, size * 2))
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QtGui.QIcon(pm)


def _draw_icon(name, size=28, color=C_TEXT, accent=C_ACCENT):
    """圖示：優先用 Master Icons；沒有 QtSvg 時退回用 QPainter 畫的備用圖示。"""
    icon = _svg_icon(name, size, color)
    if icon is not None:
        return icon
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
            self.setMinimumHeight(_fs(64))
            self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.setToolTip(desc)
            self._hover = False

        def sizeHint(self):
            return QtCore.QSize(160, _fs(64))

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
            th = _fs(20)
            p.drawText(QtCore.QRect(x, 10, self.width() - x - 8, th),
                       QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, self._title)
            f2 = self.font()
            p.setFont(f2)
            p.setPen(QtGui.QColor(C_TEXT2))
            p.drawText(QtCore.QRect(x, 10 + th, self.width() - x - 8, self.height() - 14 - th),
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
            t.setStyleSheet(_scale_css("font-size: 13px; font-weight: 500;"))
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

    class ProjectPicker(QtWidgets.QDialog):
        """掃描電腦裡的 Maya 專案，讓使用者挑一個。"""

        def __init__(self, parent=None):
            super(ProjectPicker, self).__init__(parent)
            self.setWindowTitle(u"選擇 Maya 專案")
            self.setStyleSheet(_scale_css(QSS) + "QDialog { background: %s; } QListWidget { background: %s; border: 1px solid %s; border-radius: 4px; } QListWidget::item { padding: 6px; } QListWidget::item:selected { background: %s; }" % (C_BG, C_SURFACE, C_LINE, C_ACCENT_DIM))
            self.resize(520, 460)
            self.result_path = None
            self._found = []
            self._pending = []
            self._stop = False
            self._done = False
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(16, 16, 16, 16)
            lay.setSpacing(8)
            lay.addWidget(_label(u"原畫要放到哪個專案的 sourceimages？", "rkTitle"))
            self.lbl = _label(u"掃描中…", "rkHint", wrap=True)
            lay.addWidget(self.lbl)
            self.search = QtWidgets.QLineEdit()
            self.search.setPlaceholderText(u"篩選")
            self.search.setStyleSheet("background: %s; border: 1px solid %s; border-radius: 4px; padding: 5px 8px;" % (C_SURFACE, C_LINE))
            self.search.textChanged.connect(self._filter)
            lay.addWidget(self.search)
            self.list = QtWidgets.QListWidget()
            self.list.itemDoubleClicked.connect(lambda *_: self._accept())
            lay.addWidget(self.list, 1)
            b_add = QtWidgets.QPushButton(u"再掃描一個資料夾…")
            b_add.clicked.connect(self._scan_more)
            b_other = QtWidgets.QPushButton(u"直接選資料夾…")
            b_other.setToolTip(u"清單裡沒有的話，直接指定一個專案資料夾")
            b_other.clicked.connect(self._pick_other)
            lay.addWidget(_hrow(b_add, b_other, "stretch"))
            self.chk_set = QtWidgets.QCheckBox(u"同時把 Maya 目前專案設成這個（Set Project）")
            self.chk_set.setChecked(True)
            lay.addWidget(self.chk_set)
            ok = QtWidgets.QPushButton(u"使用這個專案")
            ok.setObjectName("rkPrimary")
            ok.clicked.connect(self._accept)
            cancel = QtWidgets.QPushButton(u"取消")
            cancel.clicked.connect(self.reject)
            lay.addWidget(_hrow("stretch", cancel, ok))
            try:
                self._current = os.path.normcase(os.path.normpath(cmds.workspace(q=True, rootDirectory=True)))
            except Exception:
                self._current = ""
            self._timer = QtCore.QTimer(self)
            self._timer.timeout.connect(self._drain)
            self._timer.start(150)
            self._start_scan(maya_scan_roots() if IN_MAYA else [])

        def _start_scan(self, roots):
            import threading
            self._done = False
            self.lbl.setText(u"掃描中…（會找含 workspace.mel 的資料夾，最多約 25 秒）")

            def work():
                find_maya_projects(roots, should_stop=lambda: self._stop,
                                   on_found=lambda p: self._pending.append(p))
                self._done = True
            t = threading.Thread(target=work)
            t.daemon = True
            t.start()

        def _drain(self):
            while self._pending:
                self._add(self._pending.pop(0))
            n = len(self._found)
            if self._done:
                self.lbl.setText(u"找到 %d 個 Maya 專案。選一個，或用下面的按鈕找其他位置" % n if n
                                 else u"沒找到 Maya 專案。用「直接選資料夾」指定一個")
            else:
                self.lbl.setText(u"掃描中…已找到 %d 個" % n)

        def _add(self, path):
            import time
            key = os.path.normcase(os.path.normpath(path))
            if key in [os.path.normcase(os.path.normpath(p)) for p in self._found]:
                return
            self._found.append(path)
            try:
                mt = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))
            except Exception:
                mt = ""
            name = os.path.basename(os.path.normpath(path)) or path
            tag = u"　（Maya 目前專案）" if key == self._current else u""
            item = QtWidgets.QListWidgetItem(u"%s%s\n%s%s" % (name, tag, path, (u"　·　" + mt) if mt else u""))
            item.setData(QtCore.Qt.UserRole, path)
            self.list.addItem(item)
            if key == self._current and not self.list.currentItem():
                self.list.setCurrentItem(item)
            self._filter(self.search.text())

        def _filter(self, text):
            t = (text or "").lower()
            for i in range(self.list.count()):
                it = self.list.item(i)
                it.setHidden(bool(t) and t not in it.text().lower())

        def _scan_more(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, u"選要掃描的資料夾")
            if d:
                self._start_scan([(d, 6)])

        def _pick_other(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, u"選專案資料夾")
            if not d:
                return
            if not os.path.isfile(os.path.join(d, "workspace.mel")):
                ans = QtWidgets.QMessageBox.question(
                    self, u"不是 Maya 專案", u"這個資料夾沒有 workspace.mel。\n還是要把圖片放到它的 sourceimages 嗎？")
                if ans != QtWidgets.QMessageBox.Yes:
                    return
            self.result_path = d
            self._finish()

        def _accept(self):
            it = self.list.currentItem()
            if not it:
                return
            self.result_path = it.data(QtCore.Qt.UserRole)
            self._finish()

        def _finish(self):
            self._stop = True
            self.accept()

        def reject(self):
            self._stop = True
            super(ProjectPicker, self).reject()

    class FacePanel(QtWidgets.QWidget):
        """「重拓樸」分頁裡的自動做頭。雕刻預設用高模，也可以另外指定。"""

        def __init__(self, parent=None):
            super(FacePanel, self).__init__(parent)
            self.sources = []   # 另外指定的雕刻（UUID）；空的就用高模
            self.result = None  # 最後做出來的低模（UUID）
            self.run = {"job": None, "preview": None}
            self.after = None
            self.serial = 0
            self.clock = 0.0
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(60)
            self.timer.timeout.connect(self.tick)
            self._build()
            self.refresh()
            # 停靠時關掉分頁會直接刪除介面，計算要跟著停
            run = self.run
            self.destroyed.connect(lambda *_: _face_stop(run))

        def _build(self):
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(8)
            lay.addWidget(_label(u"選雕刻好的頭，自動做出有眼圈、嘴圈和耳朵的四邊面低模。頭要直立，頭髮、帽子先分開",
                                 "rkHint", wrap=True))
            self.need = _label(u"需要 Rust 加速元件，到「設定」分頁安裝後就能用", "rkWarn", wrap=True)
            lay.addWidget(self.need)

            self.name = _label(u"", "rkValue")
            self.name.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            self.take = self._button(u"用選取的", self.use_selection,
                                     u"不想用高模時按這裡。眼球分開的雕刻可以一起選；什麼都沒選就改回用高模")
            self.density = self._combo(FACE_DENSITY, 1)
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(1, 1)
            grid.addWidget(_label(u"雕刻", "rkHint"), 0, 0)
            grid.addWidget(self.name, 0, 1)
            grid.addWidget(self.take, 0, 2)
            grid.addWidget(_label(u"密度", "rkHint"), 1, 0)
            grid.addWidget(self.density, 1, 1, 1, 2)
            lay.addLayout(grid)

            self.main = self._button(u"自動做頭", self.main_clicked)
            self.main.setObjectName("rkPrimary")
            lay.addWidget(self.main)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setRange(0, 1000)
            self.bar.setTextVisible(False)
            self.bar.setFixedHeight(4)
            lay.addWidget(self.bar)
            self.message = _label(u"", "rkHint", wrap=True)
            lay.addWidget(self.message)

            self.detail = self._button(u"產生細節模型", self.make_detail, u"把低模細分後貼回雕刻，另存成一個新模型")
            self.eye = self._button(u"顯示／隱藏雕刻", self.toggle_sculpt)
            lay.addWidget(_hrow(self.detail, self.eye))

            fix = QtWidgets.QWidget()
            fl = QtWidgets.QVBoxLayout(fix)
            fl.setContentsMargins(20, 0, 0, 4)
            fl.setSpacing(6)
            self.mark = self._button(u"放上標記點", self.show_marks, u"在五官位置放上定位點，拖到正確位置後重算")
            self.redo = self._button(u"依標記點重算", lambda: self.start(True))
            fl.addWidget(_hrow(self.mark, self.redo))
            self.picks = QtWidgets.QWidget()
            g = QtWidgets.QGridLayout(self.picks)
            g.setContentsMargins(0, 0, 0, 0)
            g.setSpacing(4)
            g.setColumnStretch(1, 1)
            g.setColumnStretch(2, 1)
            g.addWidget(_label(u"按名稱選取標記點，再用移動工具拖，會吸附在雕刻表面。左右以角色為準", "rkHint", wrap=True),
                        0, 0, 1, 3)
            g.addWidget(_label(u"中央", "rkHint"), 1, 0)
            g.addWidget(self._picker("nose", u"鼻尖"), 1, 1)
            g.addWidget(self._picker("chin", u"下巴"), 1, 2)
            for i, (key, text) in enumerate(FACE_MARK_PAIRS, 2):
                g.addWidget(_label(text, "rkHint"), i, 0)
                g.addWidget(self._picker(key + ".R", u"右"), i, 1)
                g.addWidget(self._picker(key + ".L", u"左"), i, 2)
            g.addWidget(self._button(u"移除標記點", self.clear_marks), len(FACE_MARK_PAIRS) + 2, 1, 1, 2)
            fl.addWidget(self.picks)
            self.fold = Fold(u"五官位置不準時", fix)
            lay.addWidget(self.fold)

            axes = (u"+Z", u"+X", u"-Z", u"-X") if not IN_MAYA or _y_up() else (u"-Y", u"+X", u"+Y", u"-X")
            self.facing = self._combo((u"自動判斷",) + axes)
            self.symmetry = self._combo(FACE_SYMMETRY)
            self.symmetry.setToolTip(u"對稱以世界座標 X = 0 為中心")
            lay.addWidget(Fold(u"臉朝向、左右對稱", _form([(u"臉朝向", self.facing), (u"左右對稱", self.symmetry)])))

        def _button(self, text, slot, tip=None):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda *_: self._guard(slot))
            if tip:
                b.setToolTip(tip)
            return b

        def _picker(self, key, text):
            return self._button(text, lambda: face_pick_mark(key))

        @staticmethod
        def _combo(items, index=0):
            c = QtWidgets.QComboBox()
            c.addItems(list(items))
            c.setCurrentIndex(index)
            return c

        def _guard(self, slot):
            """按鈕出錯時把原因寫在介面上，不要沒反應。"""
            try:
                slot()
            except Exception as e:
                self._failed(e)
            self.refresh()

        def _failed(self, e):
            traceback.print_exc()
            self.stop()
            self.say(u"發生錯誤：%s。詳細內容在 Script Editor" % e)

        def say(self, text):
            self.message.setText(text)
            self.message.setVisible(bool(text))

        def picked(self):
            """要用的雕刻：另外指定的，沒有就是高模。"""
            own = _from_uuids(self.sources)
            if own:
                return own
            s = STATE.surface
            return (cmds.ls(s.name, long=True) or []) if s else []

        def made(self):
            return _from_uuids([self.result]) if self.result else []

        def refresh(self):
            ready, busy = face_ready(), self.run["job"] is not None
            src, res = (self.picked(), self.made()) if IN_MAYA else ([], [])
            marked = bool(face_marks()) if IN_MAYA else False
            if not src:
                text = u"先設高模，或選一個頭按右邊"
            else:
                text = _short(src[0]) + (u"，共 %d 個" % len(src) if len(src) > 1 else u"")
                if not _from_uuids(self.sources):
                    text += u"（高模）"
            self.name.setText(text)
            self.name.setToolTip(u"\n".join(src))
            self.need.setVisible(not ready)
            self.main.setText(u"取消" if busy else u"自動做頭")
            self.main.setEnabled(busy or (ready and bool(src)))
            self.bar.setVisible(busy)
            for w in (self.take, self.density, self.facing, self.symmetry):
                w.setEnabled(ready and not busy)
            idle = ready and bool(src) and not busy
            self.mark.setEnabled(idle)
            self.redo.setEnabled(idle and marked)
            self.picks.setVisible(marked)
            self.picks.setEnabled(not busy)
            self.detail.setEnabled(idle and bool(res))
            self.eye.setEnabled(idle)
            self.message.setVisible(bool(self.message.text()))

        # -- 動作 ------------------------------------------------------------
        def use_selection(self):
            got = [n for n in face_selected() if n not in self.made()]
            self.sources = _uuids(got) if got else []
            self.say(u"" if got else u"沒有選取網格，改用高模")

        def main_clicked(self):
            if self.run["job"]:
                self.stop()
                self.say(u"已取消")
            else:
                self.start(False)

        def _begin(self, job, after):
            self.run["job"], self.after, self.serial = job, after, 0
            self.clock = time.time()
            self.bar.setValue(0)
            self.timer.start()

        def start(self, use_marks):
            src = self.picked()
            if not src:
                self.say(u"找不到雕刻模型，請重新選取")
                return
            if _face_count(src) < FACE_MIN_FACES:
                self.say(FACE_ERRORS["small"])
                return
            marks = face_read_marks() if use_marks else {}
            if use_marks and len(marks) < 4:
                self.say(u"標記點不足 4 個，請重新放上標記點")
                return
            self.say(u"讀取模型")
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
            pts, tris = face_read_sculpt(src)
            level = self.density.currentIndex()
            job = FaceJob.fit(_NATIVE["core"], pts, tris, level, FACE_YAW[self.facing.currentIndex()], marks,
                              self.symmetry.currentIndex())
            self.run["preview"] = FacePreview(level)
            self._begin(job, lambda: self._finish(level, src))

        def tick(self):
            job, preview = self.run["job"], self.run["preview"]
            if not job:
                self.timer.stop()
                return
            try:
                state, done, step, serial = job.poll()
                if state == job.RUNNING:
                    self.bar.setValue(int(done * 1000))
                    self.say(u"%s，%d / 4" % (FACE_STEPS.get(step, u"準備中"), max(step, 1)) if preview
                             else u"細分並貼合雕刻")
                    if preview and serial != self.serial:
                        self.serial = serial
                        if not preview.update(job.points(job.PREVIEW)):
                            self.stop()
                            self.say(u"預覽模型被刪除，已停止")
                            self.refresh()
                    return
                self.timer.stop()
                if state == job.DONE:
                    self.after()
                else:
                    self.say(FACE_ERRORS.get(job.error(), u"已取消"))
            except Exception as e:
                self._failed(e)
            self.stop()
            self.refresh()

        def stop(self):
            self.timer.stop()
            _face_stop(self.run)

        def _finish(self, level, src):
            job = self.run["job"]
            info = job.info()
            cage, full = job.points(job.CAGE), job.points(job.FULL)
            self.run["preview"].remove()
            node = face_commit(cage, full, level, src, self.made())
            self.result = _uuids(node)[0]
            cmds.makeLive(none=True)
            text = u"完成，%d 面，全部四邊面，%.1f 秒" % (_face_count([node]), time.time() - self.clock)
            if info["symmetric"]:
                text += u"，左右對稱"
            if info["unsure"]:
                text += u"\n這顆頭和一般人臉差很多，請檢查五官，不準就用標記點"
                self.fold.btn.setChecked(True)
            self.say(text)

        def show_marks(self):
            res = self.made()
            face_show_marks(self.picked(), res[0] if res else None)
            self.say(u"把標記點拖到正確位置，再按「依標記點重算」")

        def clear_marks(self):
            with _one_undo("FaceLoop markers"):
                face_clear_marks()
            cmds.makeLive(none=True)
            self.say(u"")

        def make_detail(self):
            cage = self.made()[0]
            pts, tris = face_read_sculpt(self.picked())
            c, counts, connects = face_read_cage(cage)
            trust = face_trust(cage, len(c) // 3, counts, connects)
            self._begin(FaceJob.detail(_NATIVE["core"], pts, tris, c, counts, connects, trust),
                        lambda: self._finish_detail(cage))

        def _finish_detail(self, cage):
            job = self.run["job"]
            node = face_commit_detail(job.points(job.PREVIEW), job.quads(), cage)
            self.say(u"已產生 %s，%d 面。低模先隱藏起來了，在 Outliner 裡" % (_short(node), _face_count([node])))

        def toggle_sculpt(self):
            self.say(u"雕刻已顯示" if face_toggle_visible(self.picked()) else u"雕刻已隱藏")

    class PTRow(QtWidgets.QFrame):
        """一組貼圖：勾選、縮圖、有哪些通道、要接到哪個材質。"""

        THUMB = 56

        def __init__(self, ts, root, parent=None):
            super(PTRow, self).__init__(parent)
            self.setObjectName("rkRow")
            self.ts, self.manual = ts, False
            self.check = QtWidgets.QCheckBox()
            self.check.setChecked(True)
            self.check.setAccessibleName(ts.name)
            self.thumb = QtWidgets.QLabel()
            self.thumb.setObjectName("rkThumb")
            self.thumb.setFixedSize(self.THUMB, self.THUMB)
            self.thumb.setAlignment(QtCore.Qt.AlignCenter)

            title = _label(ts.name)
            title.setToolTip(ts.folder)
            title.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            head = QtWidgets.QHBoxLayout()
            head.setSpacing(8)
            head.addWidget(title, 1)
            sub = os.path.relpath(ts.folder, root).replace("\\", "/")
            meta = ([] if sub == "." else [sub]) + ([u"UDIM %d 格" % ts.udim_count] if ts.udim_count else [])
            if meta:
                head.addWidget(_label(u"  ".join(meta), "rkHint"))

            have = pt_covered(ts)
            text = u"  ".join(t for k, t in PT_STRIP if k in have)
            missing = [t for k, t in PT_STRIP if k in ("basecolor", "roughness", "normal") and k not in have]
            if missing:
                text += u"（沒有%s）" % u"、".join(missing)
            channels = _label(text, "rkHint", wrap=True)
            tip = [u"%s：%s" % (PT_LABEL[k], os.path.basename(t.path)) for k, t in sorted(ts.maps.items())]
            if ts.unused:
                tip.append(u"不會接：" + u"、".join(ts.unused))
            channels.setToolTip("\n".join(tip))

            self.target = QtWidgets.QComboBox()
            self.target.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.target.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.target.setMinimumContentsLength(8)
            self.target.activated.connect(lambda *_: setattr(self, "manual", True))
            self.target.setAccessibleName(u"接到")
            to = QtWidgets.QHBoxLayout()
            to.setSpacing(8)
            to.addWidget(_label(u"接到", "rkHint"))
            to.addWidget(self.target, 1)

            self.status = _label(u"", "rkGood", wrap=True)
            self.notes = _label(u"", "rkWarn", wrap=True)
            self.info = _label(u"", "rkHint", wrap=True)
            body = QtWidgets.QVBoxLayout()
            body.setSpacing(4)
            body.addLayout(head)
            body.addWidget(channels)
            body.addLayout(to)
            for w in (self.status, self.notes, self.info):
                w.hide()
                body.addWidget(w)
            lay = QtWidgets.QHBoxLayout(self)
            lay.setContentsMargins(8, 10, 8, 10)
            lay.setSpacing(10)
            lay.addWidget(self.check, 0, QtCore.Qt.AlignTop)
            lay.addWidget(self.thumb, 0, QtCore.Qt.AlignTop)
            lay.addLayout(body, 1)

        def load_thumb(self):
            tex = self.ts.maps.get("basecolor") or next(iter(self.ts.maps.values()))
            ratio = self.devicePixelRatioF()
            pix = pt_thumb(tex.path, int(self.THUMB * ratio))
            if pix:
                pix.setDevicePixelRatio(ratio)
                self.thumb.setPixmap(pix)
            else:
                self.thumb.setText(tex.ext.strip(".").upper())

        def set_targets(self, materials, meshes, single):
            current = self.target.currentData() if self.manual else None
            auto = pt_match_target(self.ts.name, materials, meshes)
            items = []
            if auto and auto[0] == "mesh":
                items.append((u"模型 %s" % _pt_leaf(auto[1]), auto))
            for m in materials:
                note = u"（接過，會更新）" if m["set"] == self.ts.name else u""
                items.append((u"材質 %s%s" % (_pt_leaf(m["mat"]), note), ("sg", m["sg"])))
            items += [(u"目前選取的模型", ("selection", None)), (u"只建材質，先不指定", ("none", None))]
            fallback = auto or (("selection", None) if single else ("none", None))
            self.target.blockSignals(True)
            self.target.clear()
            for text, data in items:
                self.target.addItem(text, json.dumps(data))
            index = self.target.findData(current or json.dumps(fallback))
            if index < 0:  # 之前選的材質已經不在場景裡
                self.manual = False
                index = self.target.findData(json.dumps(auto or ("none", None)))
            self.target.setCurrentIndex(max(index, 0))
            self.target.blockSignals(False)

        def chosen(self):
            return tuple(json.loads(self.target.currentData()))

        def report(self, result):
            if result["error"]:
                text, kind = u"失敗：" + result["error"], "rkBad"
            else:
                text, kind = u"已接上 " + u"、".join(result["done"]), "rkGood"
            self.status.setObjectName(kind)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
            self.status.setText(text)
            self.status.show()
            for w, lines in ((self.notes, result["warn"]), (self.info, result["info"])):
                w.setText("\n".join(lines))
                w.setVisible(bool(lines))

    class PTPanel(QtWidgets.QWidget):
        """「PT 材質」分頁：選 Substance Painter 輸出的資料夾，一鍵接成材質。"""

        def __init__(self, parent=None):
            super(PTPanel, self).__init__(parent)
            self.setAcceptDrops(True)
            self.rows, self.queue, self.scene_state = [], [], None
            self.scanned = False  # 第一次切到這個分頁才掃描，不拖慢開啟

            self.path = QtWidgets.QLineEdit()
            self.path.setPlaceholderText(u"PT 輸出貼圖的資料夾")
            self.path.returnPressed.connect(self.rescan)
            pick = QtWidgets.QPushButton(u"選資料夾")
            pick.clicked.connect(lambda *_: self.pick_folder())
            rescan = QtWidgets.QPushButton(u"重新掃描")
            rescan.clicked.connect(self.rescan)
            top = QtWidgets.QHBoxLayout()
            top.setSpacing(8)
            top.addWidget(self.path, 1)
            top.addWidget(pick)
            top.addWidget(rescan)
            self.summary = _label(u"", "rkHint", wrap=True)

            holder = QtWidgets.QWidget()
            self.list = QtWidgets.QVBoxLayout(holder)
            self.list.setContentsMargins(0, 0, 0, 0)
            self.list.setSpacing(0)
            self.list.addStretch(1)
            scroll = QtWidgets.QScrollArea()
            scroll.setObjectName("rkList")
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            scroll.setMinimumHeight(120)
            scroll.setWidget(holder)

            self.material = self._combo(PT_MATERIALS)
            self.normal = self._combo((("auto", u"自動判斷"), ("opengl", u"OpenGL"), ("directx", u"DirectX")))
            self.height_mode = self._combo((("auto", u"自動（有法線就不接）"), ("displacement", u"置換"),
                                            ("bump", u"凹凸，取代法線"), ("none", u"不接")))
            self.height_mode.setToolTip(u"PT 輸出的法線已經包含高度細節，一般不用再接。\n需要真的改變外形時選「置換」，算圖會變慢。")
            self.scale = _spin(0.1, 0.0, 1000.0, 0.05, 3)
            self.scale.setToolTip(u"置換或凹凸的強度，單位跟場景一樣（預設是公分）")
            self.ao = QtWidgets.QCheckBox(u"把 AO 疊進顏色")
            self.ao.setToolTip(u"Arnold 會自己算陰影，通常不用開。\n只在視窗預覽想看起來更立體時開。")
            form = QtWidgets.QGridLayout()
            form.setHorizontalSpacing(12)
            form.setVerticalSpacing(6)
            form.setColumnStretch(1, 1)
            for r, (text, w) in enumerate(((u"材質", self.material), (u"法線", self.normal), (u"高度", self.height_mode))):
                form.addWidget(_label(text), r, 0)
                form.addWidget(w, r, 1, 1, 1 if r == 2 else 2)
            form.addWidget(self.scale, 2, 2)
            form.addWidget(self.ao, 3, 1, 1, 2)

            self.go = QtWidgets.QPushButton(u"一鍵連接")
            self.go.setObjectName("rkPrimary")
            self.go.clicked.connect(lambda *_: self.connect_all())
            self.reload = QtWidgets.QPushButton(u"重新載入貼圖")
            self.reload.setToolTip(u"PT 用同樣檔名重新輸出後按這裡，不用重接")
            self.reload.clicked.connect(lambda *_: self.reload_all())
            bottom = QtWidgets.QHBoxLayout()
            bottom.setSpacing(8)
            bottom.addWidget(self.reload)
            bottom.addWidget(self.go, 1)

            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(16, 12, 16, 12)
            lay.setSpacing(8)
            lay.addLayout(top)
            lay.addWidget(self.summary)
            lay.addWidget(scroll, 1)
            lay.addLayout(form)
            lay.addLayout(bottom)

            self.load_prefs()
            self.height_mode.currentIndexChanged.connect(self.sync)
            self.sync()
            self.update_go()

        @staticmethod
        def _combo(items):
            w = QtWidgets.QComboBox()
            for key, text in items:
                w.addItem(text, key)
            return w

        # -- 設定 ------------------------------------------------------------
        def load_prefs(self):
            prefs = {}
            if IN_MAYA and cmds.optionVar(exists=PT_PREFS_OPTVAR):
                try:
                    prefs = json.loads(cmds.optionVar(q=PT_PREFS_OPTVAR))
                except ValueError:
                    pass
            opts = dict(PT_DEFAULTS, **prefs)
            for w, key in ((self.material, "material"), (self.normal, "normal"), (self.height_mode, "height")):
                w.setCurrentIndex(max(w.findData(opts[key]), 0))
            self.scale.setValue(float(opts["height_scale"]))
            self.ao.setChecked(bool(opts["ao"]))
            self.path.setText(prefs.get("folder", ""))

        def options(self):
            return {"material": self.material.currentData(), "normal": self.normal.currentData(),
                    "height": self.height_mode.currentData(), "height_scale": self.scale.value(),
                    "ao": self.ao.isChecked()}

        def save_prefs(self):
            cmds.optionVar(stringValue=(PT_PREFS_OPTVAR, json.dumps(dict(self.options(), folder=self.path.text()))))

        def sync(self, *_):
            self.scale.setEnabled(self.height_mode.currentData() != "none")

        # -- 資料夾 ----------------------------------------------------------
        def pick_folder(self):
            start = self.path.text()
            if not os.path.isdir(start):
                start = cmds.workspace(q=True, rootDirectory=True) or ""
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, u"選 PT 輸出的資料夾", start)
            if folder:
                self.path.setText(folder)
                self.rescan()

        def dragEnterEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()

        def dropEvent(self, e):
            path = e.mimeData().urls()[0].toLocalFile()
            self.path.setText(path if os.path.isdir(path) else os.path.dirname(path))
            self.rescan()
            e.acceptProposedAction()

        def rescan(self, *_):
            self.scanned = True
            for row in self.rows:
                self.list.removeWidget(row)
                row.setParent(None)
                row.deleteLater()
            self.rows, self.queue = [], []
            folder = self.path.text().strip().strip('"')
            self.summary.setToolTip("")
            if not folder:
                self.summary.setText(u"選 PT 的輸出資料夾，或把資料夾拖進來。PT 輸出時範本選 Arnold (AiStandard)")
            elif not os.path.isdir(folder):
                self.summary.setText(u"找不到這個資料夾")
            else:
                self._fill(folder)
            self.update_go()

        def _fill(self, folder):
            sets, unknown = pt_scan_folder(folder)
            newest = {}
            for ts in sets:
                if ts.name not in newest or ts.mtime > newest[ts.name].mtime:
                    newest[ts.name] = ts
            for ts in sets:
                row = PTRow(ts, folder)
                if newest[ts.name] is not ts:  # 舊的輸出資料夾裡有同名的一組
                    row.check.setChecked(False)
                row.check.toggled.connect(self.update_go)
                self.list.insertWidget(self.list.count() - 1, row)
                self.rows.append(row)
            if sets:
                text = u"%d 組材質，%d 張貼圖" % (len(sets), sum(max(len(t.tiles), 1) for s in sets for t in s.maps.values()))
                if unknown:
                    text += u"，%d 個檔案認不出來" % len(unknown)
                    self.summary.setToolTip("\n".join(unknown[:30]))
            else:
                text = u"這裡沒有認得的 PT 貼圖。檔名要包含 BaseColor、Roughness、Normal 這類通道名稱"
            self.summary.setText(text)
            self.save_prefs()
            self.refresh_targets()
            self.queue = list(self.rows)
            QtCore.QTimer.singleShot(0, self.next_thumb)

        def next_thumb(self):
            """一次讀一張縮圖，貼圖很多時介面也不會卡住。"""
            if self.queue:
                self.queue.pop(0).load_thumb()
                QtCore.QTimer.singleShot(0, self.next_thumb)

        def refresh_targets(self, only_if_changed=False):
            materials, meshes = pt_scene_materials(), pt_scene_meshes()
            # 下拉選單開關也會觸發，場景沒變就不要重填，免得蓋掉正在選的項目
            state = json.dumps([materials, meshes])
            if only_if_changed and state == self.scene_state:
                return
            self.scene_state = state
            for row in self.rows:
                row.set_targets(materials, meshes, len(self.rows) == 1)

        def update_go(self, *_):
            self.go.setEnabled(any(r.check.isChecked() for r in self.rows))

        def showEvent(self, e):
            super(PTPanel, self).showEvent(e)
            if not IN_MAYA:
                return
            if not self.scanned:
                self.rescan()
            elif self.rows:
                self.refresh_targets(only_if_changed=True)

        def enterEvent(self, e):
            # 滑鼠從場景移回來時，材質或模型可能變了
            if IN_MAYA and self.rows:
                self.refresh_targets(only_if_changed=True)
            super(PTPanel, self).enterEvent(e)

        # -- 動作 ------------------------------------------------------------
        def connect_all(self):
            rows = [r for r in self.rows if r.check.isChecked()]
            self.save_prefs()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                results = pt_connect([(r.ts, r.chosen()) for r in rows], self.options())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            for row, result in zip(rows, results):
                row.report(result)
                row.manual = False
            self.refresh_targets()
            bad = sum(1 for r in results if r["error"])
            self.summary.setText(u"接好 %d 組%s。要還原就在 Maya 按一次 Ctrl+Z"
                                 % (len(results) - bad, u"，%d 組失敗" % bad if bad else u""))

        def reload_all(self):
            n = pt_reload_textures()
            self.summary.setText(u"重新載入 %d 張貼圖" % n if n else u"場景裡還沒有用這個工具接過的貼圖")

    class RetopoKitWindow(QtWidgets.QWidget):

        def __init__(self, parent=None):
            super(RetopoKitWindow, self).__init__(parent)
            self.setObjectName(QT_WINDOW_NAME)
            self.setWindowTitle(u"RetopoKit")
            self.setWindowFlags(QtCore.Qt.Window)
            self.resize(400, 760)
            self.setStyleSheet(_scale_css(QSS))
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
            self.tabs.addTab(self._scroll(self._ref_tab()), u"三視圖")
            self.tabs.addTab(self._scroll(self._retopo_tab()), u"重拓樸")
            self.tabs.addTab(self._scroll(self._uv_tab()), u"拆 UV")
            self.pt_panel = PTPanel()
            self.tabs.addTab(self.pt_panel, u"PT 材質")  # 貼圖清單自己會捲動，按鈕固定在下面
            self.tabs.addTab(self._scroll(self._toon_tab()), u"二次元")
            self.tabs.addTab(self._scroll(self._settings_tab()), u"設定")
            self.tabs.currentChanged.connect(lambda i: self.refresh_uv() if i == 2 else self.refresh_ref() if i == 0 else None)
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

        # -- 三視圖分頁 ------------------------------------------------------
        def _ref_tab(self):
            w, lay = self._page()
            lay.addWidget(_label(u"專案", "rkSection"))
            self.lbl_proj = _label(u"", "rkHint", wrap=True)
            b_proj = QtWidgets.QPushButton(u"選擇專案…")
            b_proj.setToolTip(u"掃描電腦裡的 Maya 專案，挑一個放原畫")
            b_proj.clicked.connect(lambda *_: self._choose_project())
            b_dir = QtWidgets.QPushButton(u"開啟 sourceimages")
            b_dir.clicked.connect(self._open_sourceimages)
            lay.addWidget(self.lbl_proj)
            lay.addWidget(_hrow(b_proj, b_dir, "stretch"))

            lay.addSpacing(8)
            lay.addWidget(_label(u"原畫", "rkSection"))
            lay.addWidget(_label(u"選圖後會複製到專案的 sourceimages，自動放到模型後面並對齊身高", "rkHint", wrap=True))
            self.ref_slots = {}
            for view in ("front", "side"):
                lay.addWidget(self._ref_slot(view))

            lay.addSpacing(8)
            lay.addWidget(_label(u"對齊", "rkSection"))
            b_fit = QtWidgets.QPushButton(u"對齊到選取的模型")
            b_fit.setIcon(_draw_icon("target", 16))
            b_fit.setToolTip(u"用模型的身高、腳底、中心重新擺放參考圖")
            b_fit.clicked.connect(lambda *_: ref_fit_to_model())
            lay.addWidget(_hrow(b_fit, "stretch"))
            self.spin_refh = _spin(SETTINGS["ref_height"], 0.0, 1e6, 0.1, 3)
            self.spin_refh.setSpecialValueText(u"自動")
            self.spin_refh.valueChanged.connect(lambda v: (SETTINGS.__setitem__("ref_height", v), ref_relayout()))
            self.spin_refbase = _spin(SETTINGS["ref_base"], -1e6, 1e6, 0.1, 3)
            self.spin_refbase.valueChanged.connect(lambda v: (SETTINGS.__setitem__("ref_base", v), ref_relayout()))
            self.spin_refd = _spin(SETTINGS["ref_distance"], 0.0, 1e6, 0.1, 3)
            self.spin_refd.setSpecialValueText(u"自動")
            self.spin_refd.valueChanged.connect(lambda v: (SETTINGS.__setitem__("ref_distance", v), ref_relayout()))
            self.sld_refa = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sld_refa.setRange(5, 100)
            self.sld_refa.setValue(int(SETTINGS["ref_alpha"] * 100))
            self.sld_refa.valueChanged.connect(lambda v: (SETTINGS.__setitem__("ref_alpha", v / 100.0), ref_relayout()))
            self.chk_detect = QtWidgets.QCheckBox(u"自動偵測圖上角色範圍（白底或透明背景最準）")
            self.chk_detect.setChecked(SETTINGS["ref_detect"])
            self.chk_detect.toggled.connect(lambda v: SETTINGS.__setitem__("ref_detect", v))
            lay.addWidget(_form([(u"角色身高", self.spin_refh), (u"腳底高度", self.spin_refbase),
                                 (u"離模型距離", self.spin_refd), (u"圖片不透明度", self.sld_refa)]))
            lay.addWidget(_hrow(20, self.chk_detect, "stretch"))
            self.chk_reflock = QtWidgets.QCheckBox(u"鎖定參考圖（點不到）")
            self.chk_reflock.setChecked(SETTINGS["ref_lock"])
            self.chk_reflock.toggled.connect(lambda v: (SETTINGS.__setitem__("ref_lock", v), ref_lock(v)))
            self.chk_refshow = QtWidgets.QCheckBox(u"顯示參考圖")
            self.chk_refshow.setChecked(True)
            self.chk_refshow.toggled.connect(lambda v: ref_visible(v))
            lay.addWidget(_hrow(20, self.chk_refshow, self.chk_reflock, "stretch", spacing=16))

            lay.addSpacing(8)
            lay.addWidget(_label(u"比對輪廓", "rkSection"))
            self.btn_sil = _action("eye", u"剪影比對", u"把選取的模型變成半透明黑色剪影，疊在原畫上看輪廓；再按一次還原",
                                   self._toggle_sil, True)
            lay.addWidget(self.btn_sil)
            self.sld_sil = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sld_sil.setRange(0, 90)
            self.sld_sil.setValue(int(SETTINGS["sil_alpha"] * 100))
            self.sld_sil.valueChanged.connect(lambda v: silhouette_alpha(v / 100.0))
            lay.addWidget(_hrow(20, _label(u"實心", "rkHint"), self.sld_sil, _label(u"透明", "rkHint")))
            vf = QtWidgets.QPushButton(u"正面視角")
            vf.clicked.connect(lambda *_: ref_look("front"))
            vs = QtWidgets.QPushButton(u"側面視角")
            vs.clicked.connect(lambda *_: ref_look("side"))
            vp = QtWidgets.QPushButton(u"透視")
            vp.clicked.connect(lambda *_: ref_look("persp"))
            lay.addWidget(_hrow(vf, vs, vp))
            lay.addStretch(1)
            return w

        def _ref_slot(self, view):
            card = QtWidgets.QFrame()
            card.setObjectName("rkCard")
            h = QtWidgets.QHBoxLayout(card)
            h.setContentsMargins(8, 8, 8, 8)
            h.setSpacing(12)
            thumb = QtWidgets.QLabel()
            thumb.setFixedSize(72, 72)
            thumb.setAlignment(QtCore.Qt.AlignCenter)
            thumb.setStyleSheet("background: #2a2a2a; border-radius: 4px; color: %s;" % C_TEXT3)
            thumb.setText(u"沒有圖")
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(4)
            title = QtWidgets.QLabel(REF_VIEWS[view])
            title.setStyleSheet(_scale_css("font-size: 13px; font-weight: 500;"))
            name = _label(u"還沒選圖片", "rkHint")
            b_pick = QtWidgets.QPushButton(u"選擇圖片")
            b_pick.clicked.connect(lambda *_: self._pick_ref(view))
            b_flip = QtWidgets.QPushButton(u"左右翻轉")
            b_flip.clicked.connect(lambda *_: ref_flip(view))
            b_del = QtWidgets.QToolButton()
            b_del.setText(u"移除")
            b_del.clicked.connect(lambda *_: (ref_remove(view), self.refresh_ref()))
            col.addWidget(title)
            col.addWidget(name)
            col.addWidget(_hrow(b_pick, b_flip, b_del, "stretch", spacing=6))
            h.addWidget(thumb)
            h.addLayout(col, 1)
            self.ref_slots[view] = (thumb, name)
            return card

        def _choose_project(self):
            dlg = ProjectPicker(self)
            if dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec():
                if dlg.result_path:
                    set_ref_project(dlg.result_path, dlg.chk_set.isChecked())
                    self.refresh_ref()
                    return True
            return False

        def _pick_ref(self, view):
            if IN_MAYA and STATE.ref_project is None:
                # 這次開 Maya 還沒選過專案：先跳出專案清單
                if not self._choose_project():
                    return
            start = ""
            if IN_MAYA:
                try:
                    start = project_info()[1]
                except Exception:
                    start = ""
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, u"選%s原畫" % REF_VIEWS[view], start,
                u"圖片 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.tga)")
            if not path:
                return
            ref_set_image(view, path)
            self.refresh_ref()

        def _open_sourceimages(self):
            import os
            try:
                path = project_info()[1]
                if not os.path.isdir(path):
                    os.makedirs(path)
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
            except Exception as e:
                _warn(u"打不開資料夾：%s" % e)

        def _toggle_sil(self, on):
            if not silhouette(on) and on:
                self.btn_sil.blockSignals(True)
                self.btn_sil.setChecked(False)
                self.btn_sil.blockSignals(False)

        def refresh_ref(self):
            if not hasattr(self, "ref_slots") or not IN_MAYA:
                return
            import os
            try:
                root, src, is_default = project_info()
                if STATE.ref_project is None:
                    txt = u"還沒選專案。選圖時會先跳出專案清單讓你挑\n（Maya 目前專案：%s）" % root
                else:
                    txt = u"%s\n圖片放在：%s" % (root, src)
                self.lbl_proj.setText(txt)
            except Exception:
                pass
            for view, (thumb, name) in self.ref_slots.items():
                path = ref_current(view)
                if path and os.path.exists(path):
                    pm = QtGui.QPixmap(path)
                    thumb.setPixmap(pm.scaled(72, 72, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                    name.setText(os.path.basename(path))
                else:
                    thumb.setPixmap(QtGui.QPixmap())
                    thumb.setText(u"沒有圖")
                    name.setText(u"還沒選圖片")

        # -- 二次元分頁 ------------------------------------------------------
        def _toon_tab(self):
            w, lay = self._page()
            lay.addWidget(_label(u"讓模型在 Maya 裡就有動畫感：照建模順序由上往下做", "rkHint", wrap=True))

            lay.addSpacing(4)
            lay.addWidget(StepHeader(1, u"球形法線", u"讓頭髮的天使環高光、臉部陰影像原畫一樣整齊"))
            lay.addWidget(_hrow(32, _action("normalsphere", u"建立法線球", u"選頭髮或臉，產生一顆可以移動縮放的橢圓球", normal_sphere_create),
                                _action("snap", u"套用球形法線", u"把法線球的方向轉到選取（或剛才）的網格上", normal_sphere_apply)))
            self.sld_ns = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sld_ns.setRange(0, 100)
            self.sld_ns.setValue(int(SETTINGS["normal_strength"] * 100))
            self.sld_ns.valueChanged.connect(lambda v: SETTINGS.__setitem__("normal_strength", v / 100.0))
            b_rn = QtWidgets.QPushButton(u"還原法線")
            b_rn.setToolTip(u"清掉自訂法線，回到平滑的原本法線")
            b_rn.clicked.connect(lambda *_: normal_reset())
            lay.addWidget(_hrow(32, _label(u"原本", "rkHint"), self.sld_ns, _label(u"球形", "rkHint"), 8, b_rn))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(2, u"瀏海陰影面片", u"瀏海投在臉上那片清晰的陰影：複製一片往臉推，跟著瀏海一起動"))
            self.spin_bang = _spin(SETTINGS["bang_offset"], 0.0, 1e6, 0.01, 4)
            self.spin_bang.setSpecialValueText(u"自動")
            self.spin_bang.valueChanged.connect(lambda v: SETTINGS.__setitem__("bang_offset", v))
            lay.addWidget(_hrow(32, _action("bang", u"建立瀏海陰影", u"切到面模式，選瀏海要投影的面再按；頭髮有綁骨頭會自動複製權重", bang_shadow)))
            lay.addWidget(_hrow(32, _label(u"往臉推多少"), self.spin_bang, "stretch"))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(3, u"描邊外殼", u"複製模型、往外推一點、翻面塗黑，做出動畫的輪廓線"))
            self.spin_ol = _spin(SETTINGS["outline_width"], 0.0, 1e6, 0.001, 4)
            self.spin_ol.setSpecialValueText(u"自動")
            self.spin_ol.valueChanged.connect(lambda v: SETTINGS.__setitem__("outline_width", v))
            b_olc = QtWidgets.QPushButton(u"線條顏色")
            b_olc.clicked.connect(self._pick_outline_color)
            b_olr = QtWidgets.QPushButton(u"全部移除")
            b_olr.clicked.connect(lambda *_: outline_remove())
            lay.addWidget(_hrow(32, _action("outline", u"加上描邊", u"選模型再按；有綁骨頭的話描邊也會一起綁", outline_create)))
            lay.addWidget(_hrow(32, _label(u"粗細"), self.spin_ol, "stretch", b_olc, b_olr))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(4, u"眼球微動", u"待機時眼球偶爾小幅跳動，角色就活起來了"))
            self.spin_amp = _spin(SETTINGS["sac_amp"], 0.1, 30.0, 0.5, 1, u" 度")
            self.spin_amp.valueChanged.connect(lambda v: SETTINGS.__setitem__("sac_amp", v))
            self.spin_rate = _spin(SETTINGS["sac_rate"], 0.1, 5.0, 0.1, 1, u" 次/秒")
            self.spin_rate.valueChanged.connect(lambda v: SETTINGS.__setitem__("sac_rate", v))
            b_sr = QtWidgets.QPushButton(u"移除")
            b_sr.setToolTip(u"有選物件就只移除選取的；沒選就全部移除")
            b_sr.clicked.connect(lambda *_: saccade_remove())
            lay.addWidget(_hrow(32, _action("saccade", u"加上眼球微動", u"選眼睛的控制器或骨頭（兩眼一起選會同步）", saccade_add)))
            lay.addWidget(_hrow(32, _label(u"幅度"), self.spin_amp, 8, _label(u"頻率"), self.spin_rate, "stretch", b_sr))
            lay.addWidget(_label(u"加完後物件上會多一個「眼球微動」屬性，key 成 0 就停、1 就動", "rkHint", wrap=True))
            lay.addStretch(1)
            return w

        def _pick_outline_color(self):
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor(20, 15, 18), self, u"描邊顏色")
            if c.isValid():
                outline_color((c.redF(), c.greenF(), c.blueF()))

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
            lay.addWidget(_label(u"自動做頭", "rkSection"))
            self.face_panel = FacePanel()
            lay.addWidget(self.face_panel)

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
            prim.setToolTip(u"自動決定接縫、攤平、排版，一次完成。會盡量把縫藏在背面和凹處")
            prim.setCursor(QtCore.Qt.PointingHandCursor)
            prim.clicked.connect(lambda *_: uv_auto())
            lay.addSpacing(4)
            lay.addWidget(prim)
            lay.addWidget(_label(u"不滿意再用下面的步驟手動調整", "rkHint"))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(1, u"切縫", u"決定 UV 從哪裡剪開，像把衣服拆成版型"))
            g = QtWidgets.QGridLayout()
            g.setContentsMargins(32, 0, 0, 0)
            g.setSpacing(8)
            g.addWidget(_action("seam", u"自動切縫", u"依形狀自動決定接縫位置", uv_auto_seams), 0, 0)
            g.addWidget(_action("reset", u"重設投影", u"清掉現有 UV，重新做一次平面投影", uv_reset), 0, 1)
            g.addWidget(_action("cut", u"沿選取的邊切開", u"切到邊模式，選邊後按這裡", uv_cut), 1, 0)
            g.addWidget(_action("sew", u"縫合選取的邊", u"把切開的邊接回去", uv_sew), 1, 1)
            g.addWidget(_action("sew", u"縫合所有線", u"不用選邊，把整個模型的接縫全部縫起來，重新切縫時用。"
                                                    u"現在的 UV 排版會變掉，可以 Ctrl+Z", uv_sew_all), 2, 0, 1, 2)
            lay.addLayout(g)
            self.sld_split = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sld_split.setRange(0, 100)
            self.sld_split.setValue(int(SETTINGS["uv_seam_split"] * 100))
            self.sld_split.valueChanged.connect(lambda v: SETTINGS.__setitem__("uv_seam_split", v / 100.0))
            lay.addWidget(_hrow(32, _label(u"少切", "rkHint"), self.sld_split, _label(u"多切", "rkHint")))
            self.cmb_kind = QtWidgets.QComboBox()
            self.cmb_kind.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.cmb_kind.setMinimumContentsLength(10)
            self.cmb_kind.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.cmb_kind.setToolTip(u"人物、動物：頭、身體、手臂、手、腿、腳、尾巴、耳朵、角各自一組。\n"
                                     u"道具：沿硬邊和倒角分成一塊塊板件，圓柱是一條側面加上蓋子。\n"
                                     u"自動判斷認錯時，在這裡指定")
            for key, name in UV_KINDS:
                self.cmb_kind.addItem(name, key)
            self.cmb_kind.setCurrentIndex([k for k, _ in UV_KINDS].index(SETTINGS["uv_kind"]))
            self.cmb_kind.currentIndexChanged.connect(
                lambda i: SETTINGS.__setitem__("uv_kind", self.cmb_kind.itemData(i)))
            lay.addWidget(_hrow(32, _label(u"模型是"), self.cmb_kind))
            self.chk_sym = QtWidgets.QCheckBox(u"左右對稱的模型，左右一起切")
            self.chk_sym.setChecked(SETTINGS["uv_symmetric"])
            self.chk_sym.toggled.connect(lambda v: SETTINGS.__setitem__("uv_symmetric", v))
            lay.addWidget(_hrow(32, self.chk_sym, "stretch"))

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
            self.chk_together = QtWidgets.QCheckBox(u"多選時排進同一張（共用貼圖）")
            self.chk_together.setToolTip(u"勾選：選到的物件排在同一張 UV，互不重疊，格子大小一致。\n"
                                         u"不勾：每個物件各自占滿一張，用不同貼圖時才選這個")
            self.chk_together.setChecked(SETTINGS["uv_together"])
            self.chk_together.toggled.connect(lambda v: SETTINGS.__setitem__("uv_together", v))
            lay.addWidget(_hrow(32, self.chk_together, "stretch"))
            self.chk_paint = QtWidgets.QCheckBox(u"好畫優先（朝上、相連的排一起）")
            self.chk_paint.setToolTip(u"勾選：每一片朝上，模型上相連的部位排在旁邊，左右對稱的放一起，畫材質時好找。\n"
                                      u"不勾：用 Maya 的排法，只求塞得最滿，方向和位置比較亂")
            self.chk_paint.setChecked(SETTINGS["uv_paint"])
            self.chk_paint.toggled.connect(lambda v: SETTINGS.__setitem__("uv_paint", v))
            lay.addWidget(_hrow(32, self.chk_paint, "stretch"))

            lay.addSpacing(8)
            lay.addWidget(StepHeader(4, u"檢查", u"貼上棋盤格：格子大小一致、沒有拉長就是好的 UV"))
            self.btn_checker = _action("checker", u"棋盤格", u"貼上檢查圖樣；再按一次還原成原本的材質", uv_checker, True)
            self.btn_seams = _action("eye", u"顯示接縫", u"在模型上把 UV 接縫畫粗", uv_show_seams, True)
            lay.addWidget(_hrow(32, self.btn_checker, self.btn_seams))
            self.cmb_checker = QtWidgets.QComboBox()
            self.cmb_checker.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.cmb_checker.setMinimumContentsLength(10)
            self.cmb_checker.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.cmb_checker.setToolTip(u"選了會馬上貼到模型上")
            for key, name in CHECKER_STYLES:
                self.cmb_checker.addItem(name, key)
            self.cmb_checker.activated.connect(self._pick_checker)
            lay.addWidget(_hrow(32, _label(u"圖樣"), self.cmb_checker))
            self.spin_rep = _spin(1, 1, 128)
            self.spin_rep.valueChanged.connect(uv_checker_repeat)
            self.lbl_rep = _label(u"格數")
            lay.addWidget(_hrow(32, self.lbl_rep, self.spin_rep, "stretch",
                                _action("uveditor", u"開 UV 編輯器", u"開啟 Maya 的 UV Editor 細修", uv_editor)))
            self.row_checker_hint = _hrow(32, _label(
                u"字左右相反：UV 翻面了。方格變長：有拉伸。字的大小差很多：貼圖密度不一致。", "rkHint", wrap=True))
            lay.addWidget(self.row_checker_hint)
            self._sync_checker()

            lay.addSpacing(8)
            lay.addWidget(StepHeader(5, u"整理", u"把帶子和格子整成整齊的矩形，接回轉移後裂開的 UV"))
            g5 = QtWidgets.QGridLayout()
            g5.setContentsMargins(32, 0, 0, 0)
            g5.setSpacing(8)
            g5.addWidget(_action("box", u"方正化", u"選了 UV 島就整它；沒選就自動整所有四邊面格子。會變形太多的不會硬拉", uv_box), 0, 0)
            g5.addWidget(_action("straight", u"對齊成直線", u"選一排 UV 或邊，拉成一條水平或垂直線", uv_straighten), 0, 1)
            g5.addWidget(_action("mergeuv", u"接回裂開的 UV", u"把位置重疊、其實該連在一起的 UV 接回去", uv_merge_splits), 1, 0, 1, 2)
            lay.addLayout(g5)
            self.chk_equal = QtWidgets.QCheckBox(u"每格一樣大（貼圖會拉伸）")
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

        def _sync_checker(self):
            """讓圖樣選單、重複次數和說明對上目前的設定。"""
            style = SETTINGS["checker_style"]
            image = os.path.basename(SETTINGS["checker_image"])
            last = self.cmb_checker.count() - 1
            self.cmb_checker.setItemText(last, u"自己的圖片：%s" % image if image else CHECKER_STYLES[last][1])
            self.cmb_checker.setCurrentIndex([k for k, _ in CHECKER_STYLES].index(style))
            self.lbl_rep.setText(u"格數" if style == "checker" else u"重複")
            self.spin_rep.blockSignals(True)
            self.spin_rep.setValue(SETTINGS[_checker_repeat_key()])
            self.spin_rep.blockSignals(False)
            self.row_checker_hint.setVisible(style != "checker")

        def _pick_checker(self, idx):
            style = self.cmb_checker.itemData(idx)
            image = None
            if style == "image":  # 每次點都讓人重選，按取消就維持原本的圖樣
                image, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, u"選檢查用的圖片", os.path.dirname(SETTINGS["checker_image"]),
                    u"圖片 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.tga)")
                if not image:
                    self._sync_checker()
                    return
            uv_checker_style(style, image)
            self._sync_checker()
            if not self.btn_checker.isChecked() and uv_targets(quiet=True):
                self.btn_checker.click()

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

            lay.addWidget(_label(u"Rust 加速", "rkSection"))
            self.lbl_native = _label(u"", "rkHint", wrap=True)
            lay.addWidget(self.lbl_native)
            self.chk_native = QtWidgets.QCheckBox(u"使用 Rust 加速（關掉就用 Python 計算）")
            self.chk_native.setChecked(_NATIVE["enabled"])
            self.chk_native.toggled.connect(self._toggle_native)
            lay.addWidget(self.chk_native)
            self.btn_native = QtWidgets.QPushButton(u"安裝加速元件")
            self.btn_native.clicked.connect(lambda *_: _fetch_info(_native_install_clicked))
            lay.addWidget(_hrow(self.btn_native, "stretch"))
            self.refresh_native()

            lay.addWidget(_label(u"介面", "rkSection"))
            self.cmb_font = QtWidgets.QComboBox()
            cur = _font_scale()
            for i, (name, val) in enumerate(FONT_SCALES):
                self.cmb_font.addItem(u"%s（%d%%）" % (name, round(val * 100)), val)
                if abs(val - cur) < 0.01:
                    self.cmb_font.setCurrentIndex(i)
            self.cmb_font.activated.connect(self._set_font_scale)
            lay.addWidget(_hrow(_label(u"文字大小"), self.cmb_font))
            lay.addWidget(_label(u"選了之後介面會自動重新整理。", "rkHint", wrap=True))
            lay.addStretch(1)
            return w

        def _toggle_native(self, value):
            use_native(value)
            if value and STATE.surface and not STATE.surface.native:
                STATE.surface.init_native()
            self.refresh_native()

        def refresh_native(self):
            self.lbl_native.setText(native_status())
            self.chk_native.setVisible(bool(_NATIVE["core"]))
            self.btn_native.setVisible(not _NATIVE["core"] and bool(native_platform()[0]))

        def _set_font_scale(self, idx):
            val = self.cmb_font.itemData(idx)
            if val is None or abs(float(val) - _font_scale()) < 0.01:
                return
            cmds.optionVar(floatValue=(FONT_OPTVAR, float(val)))
            _REOPEN_TAB[0] = self.tabs.currentIndex()
            cmds.evalDeferred("import retopokit\nretopokit.show(check_update=False)")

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
                for sp, key in ((self.spin_refh, "ref_height"), (self.spin_refbase, "ref_base"),
                                (self.spin_refd, "ref_distance")):
                    sp.blockSignals(True)
                    sp.setValue(SETTINGS[key])
                    sp.blockSignals(False)
                self.spin_width.setValue(SETTINGS["strip_width"])
                self.spin_merge.setValue(SETTINGS["merge"])
                self.spin_center.setValue(SETTINGS["center_tol"])
            elif kind == "message":
                level, msg = payload
                self.status.setStyleSheet("color: %s;" % (C_WARN if level == "warn" else C_TEXT2))
                self.status.setText(msg)
            elif kind == "uv":
                self._uv_timer.start(120)
            elif kind == "project":
                self.refresh_ref()
            elif kind == "native":
                self.refresh_native()
                self.face_panel.refresh()

        def refresh_status(self):
            s = STATE.surface
            self.lbl_target.setText(s.name if s and cmds.objExists(s.name) else u"尚未設定")
            if _retopo_exists():
                self.lbl_retopo.setText(u"%s · %d 面" % (STATE.retopo, cmds.polyEvaluate(STATE.retopo, face=True)))
            else:
                self.lbl_retopo.setText(u"畫第一筆時自動建立")
            self.face_panel.refresh()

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
            # 停靠在右側時，關掉分頁會直接刪除視窗、不會觸發 closeEvent，所以也接 destroyed
            jobs, listener = self._jobs, self._on_event
            self.destroyed.connect(lambda *_: _cleanup_window_refs(jobs, listener))

        def closeEvent(self, e):
            self.face_panel.stop()
            _cleanup_window_refs(self._jobs, self._on_event)
            super(RetopoKitWindow, self).closeEvent(e)


def _cleanup_window_refs(jobs, listener):
    for j in list(jobs):
        try:
            if cmds.scriptJob(exists=j):
                cmds.scriptJob(kill=j, force=True)
        except Exception:
            pass
    del jobs[:]
    try:
        while listener in _LISTENERS:
            _LISTENERS.remove(listener)
    except Exception:
        pass


def _qt_from_ptr(ptr):
    if not ptr or wrapInstance is None:
        return None
    return wrapInstance(int(ptr), QtWidgets.QWidget)


def _maya_main_window():
    try:
        import maya.OpenMayaUI as omui1  # MQtUtil 只在舊版 API 裡
        return _qt_from_ptr(omui1.MQtUtil.mainWindow())
    except Exception:
        return None


_WINDOW = [None]
_REOPEN_TAB = [None]
WS_CONTROL = "retopoKitWorkspaceControl"
# 右側面板：Modeling Toolkit、Attribute Editor、Channel Box，依序找第一個開著的併成分頁
_DOCK_TARGETS = ("NEXDockControl", "AttributeEditor", "ChannelBoxLayerEditor")


def _alive(w):
    if w is None:
        return False
    try:
        w.objectName()
        return True
    except Exception:
        return False


def _close_old_windows(container=None):
    olds = []
    app = QtWidgets.QApplication.instance()
    if app is not None:
        olds += [w for w in app.topLevelWidgets() if w.objectName() == QT_WINDOW_NAME]
    if container is not None:
        olds += container.findChildren(QtWidgets.QWidget, QT_WINDOW_NAME)
    for w in olds:
        try:
            w.close()
            w.setParent(None)
            w.deleteLater()
        except Exception:
            pass


def _populate(container):
    """把 RetopoKit 介面放進容器（右側停靠面板）。"""
    _close_old_windows(container)
    lay = container.layout()
    if lay is None:
        lay = QtWidgets.QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
    win = RetopoKitWindow(container)
    win.setWindowFlags(QtCore.Qt.Widget)
    lay.addWidget(win)
    _WINDOW[0] = win
    win.start_jobs()
    win.refresh_status()
    win.refresh_ref()
    if _REOPEN_TAB[0] is not None:
        try:
            win.tabs.setCurrentIndex(_REOPEN_TAB[0])
        except Exception:
            pass
        _REOPEN_TAB[0] = None
    win.show()
    return win


def _dock_ui():
    """workspaceControl 的 uiScript：Maya 建立或重開時（例如重新啟動 Maya）會呼叫。"""
    import maya.OpenMayaUI as omui1
    parent = _qt_from_ptr(omui1.MQtUtil.getCurrentParent())
    if parent is not None:
        _populate(parent)


def _ws_container():
    import maya.OpenMayaUI as omui1
    return _qt_from_ptr(omui1.MQtUtil.findControl(WS_CONTROL))


def _show_docked():
    if cmds.workspaceControl(WS_CONTROL, exists=True):
        cmds.workspaceControl(WS_CONTROL, e=True, visible=True)
        container = _ws_container()
        if container is None:
            raise RuntimeError(u"找不到停靠面板")
        win = _populate(container)
    else:
        kw = dict(label=u"RetopoKit", retain=False, initialWidth=400, minimumWidth=320,
                  widthProperty="preferred",
                  uiScript="import retopokit\nretopokit._dock_ui()")
        target = None
        for name in _DOCK_TARGETS:
            try:
                if (cmds.workspaceControl(name, exists=True)
                        and cmds.workspaceControl(name, q=True, visible=True)
                        and not cmds.workspaceControl(name, q=True, floating=True)):
                    target = name
                    break
            except Exception:
                pass
        if target:
            kw["tabToControl"] = [target, -1]
        else:
            kw["dockToMainWindow"] = ["right", False]
        _WINDOW[0] = None
        cmds.workspaceControl(WS_CONTROL, **kw)
        win = _WINDOW[0]
        if not _alive(win):  # uiScript 沒有自動執行時自己放進去
            container = _ws_container()
            if container is None:
                raise RuntimeError(u"找不到停靠面板")
            win = _populate(container)
    try:
        cmds.workspaceControl(WS_CONTROL, e=True, restore=True)  # 切到 RetopoKit 分頁
    except Exception:
        pass
    return win


def _show_floating():
    _close_old_windows()
    win = RetopoKitWindow(_maya_main_window())
    _WINDOW[0] = win
    win.start_jobs()
    win.refresh_status()
    win.refresh_ref()
    win.show()
    return win


def show(check_update=True, floating=False):
    """打開 RetopoKit。預設停靠在 Maya 右側面板（和 Modeling Toolkit 同一排分頁）；
    floating=True 則開成獨立的浮動視窗。"""
    if not IN_MAYA:
        raise RuntimeError("RetopoKit 需要在 Maya 裡執行")
    if QtWidgets is None:
        raise RuntimeError("找不到 PySide，RetopoKit 需要 Maya 2022 以上")
    win = None
    if not floating and wrapInstance is not None:
        try:
            win = _show_docked()
        except Exception as e:
            cmds.warning(u"[RetopoKit] 無法停靠到右側，改用浮動視窗（%s）" % e)
            win = None
    if win is None:
        if cmds.workspaceControl(WS_CONTROL, exists=True):
            try:
                cmds.deleteUI(WS_CONTROL)
            except Exception:
                pass
        win = _show_floating()
    if check_update and _auto_check_enabled():
        check_for_updates(silent=True)
    return win


# ---------------------------------------------------------------------------
# 第三方授權（圖示）
# ---------------------------------------------------------------------------
# Icons from Master Icons (https://github.com/master-co/icons), soft style.
# cylinder, spline, scale, layout-template, scan-face are Master redraws after Lucide (ISC);
# vector-square, flip-horizontal are Master redraws after Tabler Icons (MIT).
#
# === Master Icons ===
# MIT License
#
# Copyright (c) 2026 Master and contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# === Lucide ===
# ISC License
#
# Copyright (c) 2026 Lucide Icons and Contributors
#
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
#
# ---
#
# The following Lucide icons are derived from the Feather project:
#
# airplay, alert-circle, alert-octagon, alert-triangle, aperture, arrow-down-circle, arrow-down-left, arrow-down-right, arrow-down, arrow-left-circle, arrow-left, arrow-right-circle, arrow-right, arrow-up-circle, arrow-up-left, arrow-up-right, arrow-up, at-sign, calendar, cast, check, chevron-down, chevron-left, chevron-right, chevron-up, chevrons-down, chevrons-left, chevrons-right, chevrons-up, circle, clipboard, clock, code, columns, command, compass, corner-down-left, corner-down-right, corner-left-down, corner-left-up, corner-right-down, corner-right-up, corner-up-left, corner-up-right, crosshair, database, divide-circle, divide-square, dollar-sign, download, external-link, feather, frown, hash, headphones, help-circle, info, italic, key, layout, life-buoy, link-2, link, loader, lock, log-in, log-out, maximize, meh, minimize, minimize-2, minus-circle, minus-square, minus, monitor, moon, more-horizontal, more-vertical, move, music, navigation-2, navigation, octagon, pause-circle, percent, plus-circle, plus-square, plus, power, radio, rss, search, server, share, shopping-bag, sidebar, smartphone, smile, square, table-2, tablet, target, terminal, trash-2, trash, triangle, tv, type, upload, x-circle, x-octagon, x-square, x, zoom-in, zoom-out
#
# The MIT License (MIT) (for the icons listed above)
#
# Copyright (c) 2013-present Cole Bemis
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# === Tabler Icons ===
# MIT License
#
# Copyright (c) 2020-2026 Paweł Kuna
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
