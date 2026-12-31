# 切線模型怎麼來的

`native/src/seams.bin` 是 900 棵小決策樹，回答一個問題：美術師會不會在這條邊下刀？
答案是從 3702 個美術師已經拆好 UV 的模型學來的，另外留了 670 個從來沒拿來訓練的模型當考題。

模型、作者、授權和連結都在 `sources.csv`（Poly Haven 的 CC0 道具、Objaverse 收錄的 Sketchfab CC BY 模型、NVIDIA SimReady 的 CC BY 道具），`added` 是哪一天加進來的。
這個資料夾只有統計和訓練的程式，不包含任何原始模型。

## 重做一次

1. 把模型放到 `$UV_DATA/ph/<id>/m.gltf`（和 `m.bin`）、`$UV_DATA/ob/<uid>.glb`、`$UV_DATA/nv/<名字>/simready_usd/`（SimReady，要裝 `usd-core`）；`ph.json` 是 Poly Haven 的清單，`ob_pick2.json` 是 Objaverse 挑出來的清單（uid、kind、name、by、lic）。
2. `cargo build --release --features study`，把 `RETOPOKIT_STUDY_CORE` 指到編出來的檔案。
3. `python3 ds.py`：拆成一個個零件，丟掉不像手拆的（貼圖色票、投影、碎成一片片的）。
4. `python3 feat.py`：每條邊算 63 個線索（`native/src/seams.rs` 的 `features`）。
5. `python3 train.py ../../native/src/seams.bin`：訓練 700 棵新的，和第一批模型訓練的 200 棵（`first.bin`）各投一半的票。

`score.py` 是評分方式：切線（我們的線和美術師的線有多重合，容許誤差是零件大小的 2%）和分片（面積有多少分在同一塊）。
不同的人拆同一個形狀也不會一樣，所以滿分不是合理的目標。
