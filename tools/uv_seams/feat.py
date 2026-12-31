import os; DATA=os.environ.get('UV_DATA','data')
import store,numpy as np,ctypes as C,pickle,sys,time
from multiprocessing import Pool
from score import prep,split
LAST=[None]; NF=63; L=None
def lib():
    global L
    if L is None: L=C.CDLL(os.environ['RETOPOKIT_STUDY_CORE']); L.rk_study.restype=C.c_int64
    return L
def quads(P):
    """三角形兩兩併回四邊形（Maya 裡大多是四邊形）。美術的切線不會是對角線"""
    V,F=P['V'],P['F']; E,cut=P['E'],P['cut']; N=P['N']
    i,j=E[:,2],E[:,3]; ok=~cut&((N[i]*N[j]).sum(1)>.94); k=np.flatnonzero(ok)
    a,b=E[k,0],E[k,1]; c=F[i[k]].sum(1)-a-b; d=F[j[k]].sum(1)-a-b
    def cosang(p,q,r): x=V[p]-V[q]; y=V[r]-V[q]; return (x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-15)
    w=np.abs(np.stack([cosang(a,c,b),cosang(c,b,d),cosang(b,d,a),cosang(d,a,c)])).max(0)+(1-(N[i[k]]*N[j[k]]).sum(1))
    used=np.zeros(len(F),bool); polys=[]
    for s in np.argsort(w,kind='stable'):
        if w[s]>.72: break
        e=k[s]; f,g=E[e,2],E[e,3]
        if used[f] or used[g]: continue
        t=F[f]; o=F[g].sum()-E[e,0]-E[e,1]; m=int(np.flatnonzero((t!=E[e,0])&(t!=E[e,1]))[0]); used[f]=used[g]=True; polys.append((f,g,[t[m],t[(m+1)%3],o,t[(m+2)%3]]))
    return polys+[(f,-1,list(F[f])) for f in np.flatnonzero(~used)]
def raw(V,polys):
    cnt=np.array([len(p) for p in polys],np.int32); ids=np.array([x for p in polys for x in p],np.int32); n=len(ids); e=np.zeros((n,2),np.int32); x=np.zeros((n,NF),np.float32); z=np.zeros(n); q=lambda a:a.ctypes.data_as(C.c_void_p); V=np.ascontiguousarray(V,np.float64)
    k=lib().rk_study(q(V),C.c_size_t(len(V)),q(cnt),C.c_size_t(len(polys)),q(ids),C.c_size_t(n),q(e),q(x),q(z)); LAST[0]=z[:max(k,0)]; return (e[:k],x[:k]) if k>=0 else (None,None)
def one(a):
    k,P,mode=a; P=store.full(P); prep(P); poly=[p[2] for p in quads(P)] if mode else P['F']; e,x=raw(P['V'],poly)
    if e is None: return None
    n=len(P['V'])+1; key=np.minimum(e[:,0],e[:,1])*n+np.maximum(e[:,0],e[:,1]); K=P['E'][:,0]*n+P['E'][:,1]; o=np.argsort(K); i=np.searchsorted(K[o],key).clip(0,len(K)-1); ok=K[o][i]==key; j=o[i[ok]]
    l=np.linalg.norm(P['V'][P['E'][j,0]]-P['V'][P['E'][j,1]],axis=1)/P['area']**.5
    return k,x[ok],P['cut'][j],l.astype(np.float32),j.astype(np.int32)
def job(a):
    k,P,mode=a; r=one(a)
    if r is None: return None
    k,x,y,l,j=r; w=l/max(l.sum(),1e-9); rng=np.random.default_rng(k); lim=700; q=np.minimum(1,w*lim); m=rng.random(len(w))<q
    return k,x[m],y[m],(w[m]/q[m]).astype(np.float32),mode,int(len(w))
if __name__=='__main__':
    # 邊算邊寫到硬碟，幾千個模型也不會把記憶體用完
    D=store.index(); t=time.time(); B=DATA+'/feat'; ids=[];n=[]; fx,fy,fw=(open(B+e,'wb') for e in ('.X','.y','.w'))
    with Pool(2) as p:
        for r in p.imap(job,((i,x,i%3>0) for i,x in enumerate(D)),8):
            if r and len(r[1]): ids.append(r[0]); n.append(len(r[1])); fx.write(r[1].astype(np.float32).tobytes()); fy.write(r[2].astype(np.uint8).tobytes()); fw.write(r[3].astype(np.float32).tobytes())
    [f.close() for f in (fx,fy,fw)]; pickle.dump(dict(id=np.array(ids),n=np.array(n)),open(B+'.idx','wb')); print(len(ids),sum(n),time.time()-t)
