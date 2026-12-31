"""讀 feat.py 算好的線索，學美術師在哪裡下刀，寫成 native/src/seams.bin。"""
import os; DATA=os.environ.get('UV_DATA','data')
import collections,pickle,sys,lightgbm as lgb,numpy as np,store,export
from score import split
PAR=dict(objective='binary',num_leaves=127,learning_rate=.04,min_data_in_leaf=600,feature_fraction=.4,bagging_fraction=.6,bagging_freq=1,lambda_l2=20,verbose=-1,max_bin=127,num_threads=2)
B=DATA+'/feat'; D=store.index(); sp=split(D); Z=pickle.load(open(B+'.idx','rb')); ids=Z['id']; part=np.repeat(np.arange(len(ids)),Z['n'])
y=np.fromfile(B+'.y',np.uint8).astype(bool); w=np.fromfile(B+'.w',np.float32); X=np.memmap(B+'.X',np.float32,'r').reshape(len(y),-1)
# 每個模型一樣重要，不會被零件多的模型帶著走
share=collections.defaultdict(float)
for i in ids: share[D[i]['file']]+=D[i]['area']**.5
w=w*np.array([D[i]['area']**.5/share[D[i]['file']] for i in ids],np.float32)[part]
# test 只拿來驗收；CC BY-SA 的模型不拿來訓練
s=np.flatnonzero(np.array([sp[D[i]['file']]!='test' and D[i]['lic']!='by-sa' for i in ids])[part])
# NVIDIA 的寫實道具最像使用者會拆的東西，但數量少，每個算三個
w=w[s]*np.where(np.array([D[i]['src']=='nv' for i in ids])[part][s],3.,1).astype(np.float32)
# NVIDIA 道具的切線比較少，整體會偏少切，加回 0.2
export.pack(lgb.train(PAR,lgb.Dataset(X[s],y[s],weight=w/w.mean()),700),700,DATA+'/second.bin',.2)
# 和第一批（2026-12-27，200 棵）各投一半的票：箱子、鐵網這種簡單的形狀比較穩
export.blend('first.bin',DATA+'/second.bin',sys.argv[1],.05)
