import os; DATA=os.environ.get('UV_DATA','data')
import store,numpy as np,pickle,random,collections,ctypes as C,sys,time
from scipy.spatial import cKDTree
from ds import seams,charts
def points(P,mask,step):
    E=P['E'][mask]; 
    if len(E)==0: return np.zeros((0,3)),np.zeros((0,3)),np.zeros(0)
    a,b=P['V'][E[:,0]],P['V'][E[:,1]]; l=np.linalg.norm(b-a,axis=1); k=np.maximum(1,np.ceil(l/step).astype(int)); i=np.repeat(np.arange(len(E)),k); o=np.arange(len(i))-np.repeat(np.cumsum(k)-k,k); t=((o+.5)/k[i])[:,None]
    n=P['N'][E[:,2]]+P['N'][E[:,3]]; n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]
    return a[i]*(1-t)+b[i]*t,n[i],(l/k)[i]
def near(p,n,q,m,tol):
    """p 的每一點附近有沒有 q（同一側）"""
    if len(p)==0: return np.zeros(0,bool)
    if len(q)==0: return np.zeros(len(p),bool)
    d,i=cKDTree(q).query(p,k=min(8,len(q)),distance_upper_bound=tol); d=d.reshape(len(p),-1); i=i.reshape(len(p),-1); ok=np.isfinite(d); i[~ok]=0
    return (ok&((n[:,None]*m[i]).sum(2)>-.1)).any(1)
def prep(P):
    V,F=P['V'],P['F']; N=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); P['N']=N/np.maximum(np.linalg.norm(N,axis=1),1e-300)[:,None]; return P
def agree(P,l):
    """兩種分片的一致度（面積）"""
    a=P['lab']; T=np.zeros((a.max()+1,l.max()+1)); np.add.at(T,(a,l),P['A']); return (T.max(0).sum()+T.max(1).sum())/2/P['area']
def score(P,cut,tol=.02):
    s=P['size']; p,n,w=points(P,cut,s*.01); q,m,x=points(P,P['cut'],s*.01); T=tol*s
    good=(w*near(p,n,q,m,T)).sum(); hit=(x*near(q,m,p,n,T)).sum(); lp,lq=w.sum(),x.sum()
    k,l=charts(len(P['F']),P['E'],cut)
    # 都沒切＝完全一致
    pr=good/lp if lp>0 else 1.; rc=hit/lq if lq>0 else 1.; f=2*pr*rc/(pr+rc) if pr+rc>0 else 0.
    if lp==0 and lq>0: f=0.; 
    if lq==0 and lp>0: f=max(0.,1-lp/(2*s))  # 美術沒切，我們切了多少
    return dict(p=pr,r=rc,f=f,agree=agree(P,l),k=k,extra=(lp-good)/s,miss=(lq-hit)/s)
class Core:
    def __init__(s,so=os.environ.get('RETOPOKIT_CORE','')): s.L=C.CDLL(so); s.L.rk_unwrap.restype=C.c_int64
    def __call__(s,P,stretch=1.12,sym=1,kind=1,sec=20.):
        p=lambda a:a.ctypes.data_as(C.c_void_p); V=np.ascontiguousarray(P['V'],np.float64); F=P['F'].astype(np.int32).reshape(-1); n=len(P['F']); cnt=np.full(n,3,np.int32); uv=np.zeros((3*n,2)); ch=np.zeros(n,np.int32); g=np.zeros(n,np.int32); m=C.c_double()
        k=s.L.rk_unwrap(p(V),C.c_size_t(len(V)),p(cnt),C.c_size_t(n),p(F),C.c_size_t(3*n),C.c_double(stretch),C.c_int(sym),C.c_int(kind),C.c_double(sec),p(uv),p(ch),p(g),C.byref(m)); return k,uv.reshape(-1,3,2),ch,g,m.value
ROLE=None
def where(f):
    """這個模型拿來做什麼。第一批用檔名的雜湊分，後來加的照 sources.csv 寫的。test 只在最後驗收用"""
    import zlib,csv; global ROLE
    if ROLE is None: ROLE={r[4].split('/')[-1]:'test' if r[0]=='exam' else 'train' for r in csv.reader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sources.csv'),encoding='utf-8')) if r[5]>'2026-12-27' and r[0]!='use'}
    p=f.split('/'); uid=p[-2] if p[-3]=='nv' else p[-1].split('.')[0]
    if uid in ROLE: return ROLE[uid]
    h=zlib.crc32(('uv7'+p[-1]+p[-2]).encode())%100
    return 'test' if h<15 else 'dev' if h<30 else 'train'
def split(D,seed=0): return {x['file']:where(x['file']) for x in D}
def pick(D,which,cap=3,maxf=6000,minf=40,limit=None,seed=3,kinds=None):
    by=collections.defaultdict(list)
    for x in D:
        if where(x['file'])==which and minf<=x['nf']<=maxf and (kinds is None or x['kind'] in kinds): by[x['file']].append(x)
    ks=sorted(by); random.Random(seed).shuffle(ks); return [x for k in ks[:limit] for x in by[k][:cap]]
PROPS=('prop','weapon','vehicle','gadget','furniture','other')
def total(rows,name=''):
    """每個模型平均，再對模型平均"""
    by=collections.defaultdict(list)
    for x,r in rows: by[x['file']].append((x['area']**.5,r))
    m=lambda k:np.mean([sum(w*r[k] for w,r in v)/sum(w for w,_ in v) for v in by.values()])
    d={k:m(k) for k in ('f','agree','p','r','extra','miss','k')}
    print('%-22s 切線 %.1f  分片 %.1f | 我們的線在對的地方 %.0f%%  美術的線有切到 %.0f%% | 多切 %.2f 漏切 %.2f 片數 %.1f  (%d 模型 %d 零件)'%(name,100*d['f'],100*d['agree'],100*d['p'],100*d['r'],d['extra'],d['miss'],d['k'],len(by),len(rows)),flush=True); return d
