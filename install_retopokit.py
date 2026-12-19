# -*- coding: utf-8 -*-
"""
把這個檔案直接拖進 Maya 的 3D 視窗就會安裝 RetopoKit：
  1. 把 retopokit.py 複製到你的 Maya scripts 資料夾
  2. 在目前的工具架（Shelf）加一個 RetopoKit 按鈕
  3. 打開 RetopoKit 視窗
（retopokit.py 要和這個檔案放在同一個資料夾）
"""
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

    try:
        shelf_top = mel.eval("$tmp = $gShelfTopLevel")
        shelf = cmds.tabLayout(shelf_top, q=True, selectTab=True)
        cmds.shelfButton(parent=shelf, label="RetopoKit", annotation=u"RetopoKit 重拓樸工具",
                         image1="commandButton.png", imageOverlayLabel="Retopo",
                         command=SHELF_CMD, sourceType="python")
    except Exception as e:
        cmds.warning(u"[RetopoKit] 工具架按鈕沒加成功（%s），可以改用 Script Editor 執行" % e)

    import importlib
    import retopokit
    importlib.reload(retopokit)
    retopokit.show()
    cmds.inViewMessage(amg=u"RetopoKit 安裝完成，工具架上多了一個 Retopo 按鈕",
                       pos="topCenter", fade=True)


def onMayaDroppedPythonFile(*args):
    install()
