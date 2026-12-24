# -*- coding: utf-8 -*-
"""把三個平台編好的元件放進 native/bin，並把路徑和 SHA-256 寫進 version.json。

GitHub Actions 在用：python native/publish.py <放元件的資料夾>
原始碼沒變而且檔案都在的話什麼都不做，避免每次編譯都多一筆紀錄。
"""
from __future__ import print_function

import hashlib
import io
import json
import os
import re
import sys

NATIVE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(NATIVE)
VERSION_JSON = os.path.join(ROOT, "version.json")
PLATFORMS = {"win64": "dll", "macos": "dylib", "linux64": "so"}


def read(path):
    with open(path, "rb") as f:
        return f.read()


def source_hash():
    src = os.path.join(NATIVE, "src")
    files = [os.path.join(NATIVE, n) for n in ("Cargo.toml", "Cargo.lock", ".cargo/config.toml")]
    files += [os.path.join(src, n) for n in sorted(os.listdir(src))]
    h = hashlib.sha256()
    for path in files:
        h.update(read(path).replace(b"\r\n", b"\n"))
    return h.hexdigest()


def main(built):
    core = int(re.search(r'^version = "(\d+)\.', read(os.path.join(NATIVE, "Cargo.toml")).decode("utf-8"),
                         re.M).group(1))
    names = dict((p, "retopokit_core_v%d_%s.%s" % (core, p, ext)) for p, ext in PLATFORMS.items())
    info = json.loads(read(VERSION_JSON).decode("utf-8"))
    source = source_hash()
    out = os.path.join(NATIVE, "bin")
    if info.get("native", {}).get("source") == source and all(
            os.path.isfile(os.path.join(out, n)) for n in names.values()):
        print("原始碼沒變，不用更新元件")
        return
    if not os.path.isdir(out):
        os.makedirs(out)
    for old in os.listdir(out):
        os.remove(os.path.join(out, old))
    files = {}
    for plat, name in sorted(names.items()):
        data = read(os.path.join(built, name))
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        files[plat] = {"path": "native/bin/" + name, "sha256": hashlib.sha256(data).hexdigest(),
                       "size": len(data)}
    info["native"] = {"core": core, "source": source, "files": files}
    with io.open(VERSION_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print("已更新 native/bin 和 version.json")


if __name__ == "__main__":
    main(sys.argv[1])
