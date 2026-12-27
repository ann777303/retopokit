import os; DATA=os.environ.get('UV_DATA','data')
import pickle,numpy as np
BASE=DATA+'/parts'
BIG={'V':np.float32,'F':np.int32,'c':np.float32,'mat':np.int16,'A':np.float32,'E':np.int32,'cut':bool,'lab':np.int32}
def save(it):
    meta=[]
    with open(BASE+'.bin','wb') as f:
        for x in it:
            o=f.tell(); pickle.dump({k:x[k].astype(t) for k,t in BIG.items()},f,4); m={k:v for k,v in x.items() if k not in BIG and k!='N'}; m['at']=o; m['nf']=len(x['F']); meta.append(m)
    pickle.dump(meta,open(BASE+'.idx','wb'))
def index(): return pickle.load(open(BASE+'.idx','rb'))
_f=None
def full(m):
    global _f
    import os
    if _f is None or _f[0]!=os.getpid(): _f=(os.getpid(),open(BASE+'.bin','rb'))
    _f[1].seek(m['at']); x=pickle.load(_f[1]); x['V']=x['V'].astype(np.float64); x['A']=x['A'].astype(float); x['E']=x['E'].astype(np.int64); x['F']=x['F'].astype(np.int64); return {**m,**x}
