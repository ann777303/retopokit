# -*- coding: utf-8 -*-
"""
把這個檔案直接拖進 Maya 的 3D 視窗就會安裝 RetopoKit：
  1. 把 retopokit.py（和 native/bin 裡的 Rust 加速元件，有的話）複製到你的 Maya scripts 資料夾
  2. 在 Poly Modeling 工具架（Shelf）加一個 RetopoKit 按鈕
  3. 打開 RetopoKit，停靠在右側面板（和 Modeling Toolkit 同一排分頁）
（retopokit.py 要和這個檔案放在同一個資料夾）
"""
import filecmp
import os
import shutil
import sys

import maya.cmds as cmds
import maya.mel as mel

SHELF_CMD = ("import importlib, retopokit\n"
             "importlib.reload(retopokit)\n"
             "retopokit.show()")


def _here():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        pass
    try:
        import inspect
        f = inspect.getsourcefile(_here)
        if f and os.path.exists(f):
            return os.path.dirname(os.path.abspath(f))
    except Exception:
        pass
    return None


def _find_source():
    d = _here()
    if d:
        src = os.path.join(d, "retopokit.py")
        if os.path.exists(src):
            return src
    picked = cmds.fileDialog2(fileFilter="retopokit.py (retopokit.py)", fileMode=1,
                              caption=u"找不到 retopokit.py，請手動選取")
    return picked[0] if picked else None


def _copy_native(retopokit, src_dir, dst_dir):
    """把這台電腦能用的 Rust 加速元件放到 retopokit.py 旁邊。沒有元件也能正常使用。"""
    name = retopokit.native_filename()
    if not name:
        return
    src = os.path.join(src_dir, "native", "bin", name)
    dst = os.path.join(dst_dir, name)
    if not os.path.isfile(src) or (os.path.isfile(dst) and filecmp.cmp(src, dst, shallow=False)):
        return
    try:
        shutil.copy2(src, dst)
    except OSError as e:  # Windows 上舊元件使用中時不能覆蓋
        cmds.warning(u"[RetopoKit] Rust 加速元件沒有更新（%s），重開 Maya 後再安裝一次" % e)
        return
    retopokit.load_native()


def install():
    src = _find_source()
    if not src:
        cmds.warning(u"[RetopoKit] 安裝取消")
        return
    dst_dir = cmds.internalVar(userScriptDir=True)
    if not os.path.isdir(dst_dir):
        os.makedirs(dst_dir)
    shutil.copy2(src, os.path.join(dst_dir, "retopokit.py"))
    if dst_dir not in sys.path:
        sys.path.append(dst_dir)

    shelf = None
    try:
        shelf_top = mel.eval("$tmp = $gShelfTopLevel")
        tabs = cmds.tabLayout(shelf_top, q=True, childArray=True) or []
        # 優先放在 Poly Modeling 工具架，沒有才放目前選中的那排
        shelf = "PolyModeling" if "PolyModeling" in tabs else cmds.tabLayout(shelf_top, q=True, selectTab=True)
        for t in tabs:  # 先移除舊的 RetopoKit 按鈕，避免重複
            for b in cmds.shelfLayout(t, q=True, childArray=True) or []:
                try:
                    if cmds.shelfButton(b, q=True, label=True) == "RetopoKit":
                        cmds.deleteUI(b)
                except Exception:
                    pass
        cmds.shelfButton(parent=shelf, label="RetopoKit", annotation=u"RetopoKit 重拓樸工具",
                         image1="commandButton.png", imageOverlayLabel="Retopo",
                         command=SHELF_CMD, sourceType="python")
        cmds.tabLayout(shelf_top, e=True, selectTab=shelf)
    except Exception as e:
        cmds.warning(u"[RetopoKit] 工具架按鈕沒加成功（%s），可以改用 Script Editor 執行" % e)

    import importlib
    import retopokit
    importlib.reload(retopokit)
    _copy_native(retopokit, os.path.dirname(src), dst_dir)
    retopokit.show()
    where = u"Poly Modeling 工具架" if shelf == "PolyModeling" else u"目前的工具架"
    cmds.inViewMessage(amg=u"RetopoKit 安裝完成，已停靠在右側面板；%s上多了一個 Retopo 按鈕" % where,
                       pos="topCenter", fade=True)


def onMayaDroppedPythonFile(*args):
    install()


# 用 Script Editor 的 File > Source Script 執行時也會安裝（拖曳安裝走上面的 onMayaDroppedPythonFile）
if __name__ == "__main__":
    install()
