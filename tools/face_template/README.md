# 自動做頭的模板怎麼來的

`native/src/face_model.bin` 是一顆布好線的頭，加上 110 個臉型參數；`face_template.json` 是四種密度的面、標記點和選取集。
布線和臉型都來自 [MakeHuman](https://github.com/makehumancommunity/makehuman) 的 CC0 素材（`makehuman/data/3dobjs`、`makehuman/data/targets`）。

## 重做一次

```
pip install numpy scipy bpy
git clone --depth 1 https://github.com/makehumancommunity/makehuman.git
export MH_DATA=$PWD/makehuman/makehuman/data PYTHONPATH=<這個資料夾>
mkdir work && cd work
for i in step1_head step2_shapes step3_weights step4_density step5_pack; do python3 $PYTHONPATH/$i.py; done
```

1. `step1_head.py`：從人體切出頭，挖開眼睛、嘴巴、鼻孔和脖子。
2. `step2_shapes.py`：隨機混合臉型、年齡、表情，取出最主要的 110 種變化。
3. `step3_weights.py`：標記點，和每個點該不該貼到雕刻上。
4. `step4_density.py`：一次收掉一整條四邊面，做出三種比較低的密度。要幾分鐘。
5. `step5_pack.py`：直接寫進 `native/src`。

臉型是照檔案順序隨機取樣的，不同電腦列出檔案的順序不一樣，重做出來會很接近，但不會每個位元都相同。
做完要把 `NATIVE_CORE` 和 `native/Cargo.toml` 的主版號加一，再跑 `python tests/test_native.py`。
