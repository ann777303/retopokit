"""讀 feat.py 算好的線索，學美術師在哪裡下刀，寫成 native/src/seams.bin。"""
import os; DATA=os.environ.get('UV_DATA','data')
import collections,pickle,sys,lightgbm as lgb,numpy as np,store,export
from score import split
PAR=dict(objective='binary',num_leaves=63,learning_rate=.06,min_data_in_leaf=600,feature_fraction=.4,bagging_fraction=.6,bagging_freq=1,lambda_l2=20,verbose=-1,max_bin=127)
D=store.index(); sp=split(D); Z=pickle.load(open(DATA+'/feat.pkl','rb')); ids=Z['id']; part=np.repeat(np.arange(len(ids)),Z['n'])
# 每個模型一樣重要，不會被零件多的模型帶著走
share=collections.defaultdict(float)
for i in ids: share[D[i]['file']]+=D[i]['area']**.5
w=Z['w']*np.array([D[i]['area']**.5/share[D[i]['file']] for i in ids],np.float32)[part]
# test 只拿來驗收；CC BY-SA 的模型不拿來訓練
use=np.array([sp[D[i]['file']]!='test' and D[i]['lic']!='by-sa' for i in ids])[part]
export.pack(lgb.train(PAR,lgb.Dataset(Z['X'][use],Z['y'][use],weight=w[use]/w[use].mean()),200),200,sys.argv[1])
