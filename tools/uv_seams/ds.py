import os; DATA=os.environ.get('UV_DATA','data')
# 把每個模型拆成一個個相連的零件，存下頂點、三角面、美術師的 UV 和切線
import sys,json,struct,os,glob,numpy as np,pickle
from multiprocessing import Pool
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as cc
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def read(p):
    if p.endswith('.glb'):
        b=open(p,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; return json.loads(b[20:20+n]),b[28+n:]
    return json.load(open(p)),open(os.path.dirname(p)+'/m.bin','rb').read()
def objects(p):
    if p.startswith(DATA+'/nv/'): import usd; return usd.objects(p.split('/')[-2])
    j,bn=read(p); bn=np.frombuffer(bn,np.uint8)
    def acc(i):
        a=j['accessors'][i]; bv=j['bufferViews'][a['bufferView']]; t=np.dtype(CT[a['componentType']]); c=NC[a['type']]; st=bv.get('byteStride') or t.itemsize*c; off=bv.get('byteOffset',0)+a.get('byteOffset',0); n=a['count']
        x=np.lib.stride_tricks.as_strided(bn[off:],(n,t.itemsize*c),(st,1),writeable=False) if n else np.zeros((0,t.itemsize*c),np.uint8)
        if off+st*(n-1)+t.itemsize*c>len(bn): raise ValueError('short')
        x=x.copy().view(t).reshape(n,c); return x.astype(float)/np.iinfo(t).max if a.get('normalized') else x
    def mat(n):
        if 'matrix' in n: return np.array(n['matrix'],float).reshape(4,4).T
        M=np.eye(4); x,y,z,w=n.get('rotation',[0,0,0,1]); R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]); M[:3,:3]=R*np.array(n.get('scale',[1,1,1])); M[:3,3]=n.get('translation',[0,0,0]); return M
    out=[]; stack=[(r,np.eye(4)) for r in j['scenes'][j.get('scene',0)]['nodes']]
    while stack:
        i,P=stack.pop(); n=j['nodes'][i]; M=P@mat(n)
        if 'mesh' in n:
            vs=[];us=[];fs=[];ms=[];o=0
            for pr in j['meshes'][n['mesh']]['primitives']:
                if pr.get('mode',4)!=4 or 'extensions' in pr and 'KHR_draco_mesh_compression' in pr['extensions'] or not {'POSITION','TEXCOORD_0'}<=set(pr['attributes']): continue
                v=acc(pr['attributes']['POSITION']).astype(float); u=acc(pr['attributes']['TEXCOORD_0']).astype(float)
                f=(acc(pr['indices']).reshape(-1) if 'indices' in pr else np.arange(len(v))).astype(int); f=f[:len(f)//3*3].reshape(-1,3)
                vs.append(v);us.append(u);fs.append(f+o);ms.append(np.full(len(f),pr.get('material',0)));o+=len(v)
            if vs:
                S=np.eye(4) if 'skin' in n else M; v=np.vstack(vs); f=np.vstack(fs)
                if np.linalg.det(S[:3,:3])<0: f=f[:,::-1]
                out.append((n.get('name','')or'',v@S[:3,:3].T+S[:3,3],np.vstack(us),f,np.concatenate(ms)))
        stack+=[(c,M) for c in n.get('children',[])]
    return out
def parts(p):
    out=[]; seen=set()
    try: O=objects(p)
    except Exception as e: return [('ERR',repr(e)[:80])]
    for name,v,uv,f,mt in O:
        if len(f)<24 or len(f)>80000 or not np.isfinite(v).all() or not np.isfinite(uv).all(): continue
        s=np.ptp(v,0).max()
        if s<=0: continue
        _,ix,inv=np.unique(np.round((v-v.min(0))/s*2e5).astype(np.int64),axis=0,return_index=True,return_inverse=True); inv=inv.reshape(-1); F=inv[f]
        ok=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]); F=F[ok]; c=uv[f[ok]]; m=mt[ok]; V=v[ix]
        if len(F)<24: continue
        n=len(V); _,lab=cc(coo_matrix((np.ones(2*len(F)),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),(n,n)),directed=False); lf=lab[F[:,0]]
        order=np.argsort(lf,kind='stable'); b=np.flatnonzero(np.r_[True,np.diff(lf[order])>0,True])
        for a,z in zip(b[:-1],b[1:]):
            if z-a<24: continue
            q=order[a:z]; G=F[q]; u,g=np.unique(G,return_inverse=True); g=g.reshape(-1,3); W=V[u]; k=c[q]
            A=np.linalg.norm(np.cross(W[g[:,1]]-W[g[:,0]],W[g[:,2]]-W[g[:,0]]),axis=1)/2; size=np.linalg.norm(np.ptp(W,axis=0))
            key=(len(g),round(A.sum()/max(size,1e-12)**2,4))
            if key in seen or A.sum()<=0: continue
            seen.add(key); out.append(dict(name=name,V=W,F=g,c=k,mat=m[q],A=A,area=A.sum(),size=size))
    return out
def seams(F,c,mat=None):
    """內部邊：(a,b,面1,面2,是不是切線)。只留剛好兩個面的邊"""
    n=len(F); a=F.reshape(-1); b=F[:,[1,2,0]].reshape(-1); ua=np.round(c.reshape(-1,2),5); ub=np.round(c[:,[1,2,0]].reshape(-1,2),5); f=np.repeat(np.arange(n),3)
    sw=a>b; lo=np.where(sw,b,a); hi=np.where(sw,a,b); U=np.where(sw[:,None],np.c_[ub,ua],np.c_[ua,ub]); o=np.lexsort((hi,lo)); lo,hi,U,f=lo[o],hi[o],U[o],f[o]
    st=np.flatnonzero(np.r_[True,(np.diff(lo)!=0)|(np.diff(hi)!=0),True]); L=np.diff(st); i=st[:-1][L==2]
    cut=np.abs(U[i]-U[i+1]).max(1)>2e-5
    if mat is not None: cut|=mat[f[i]]!=mat[f[i+1]]
    return np.c_[lo[i],hi[i],f[i],f[i+1]],cut,int((L>2).sum()),int((L==1).sum())
def charts(n,E,cut):
    k=~cut; return cc(coo_matrix((np.ones(k.sum()),(E[k,2],E[k,3])),(n,n)),directed=False)
def stretch(P):
    """每個三角形的拉伸（整體縮放歸一），和 UV 面積"""
    V,F,c,A=P['V'],P['F'],P['c'],P['A']; e1=V[F[:,1]]-V[F[:,0]]; e2=V[F[:,2]]-V[F[:,0]]; l=np.maximum(np.linalg.norm(e1,axis=1),1e-15); x=(e1*e2).sum(1)/l; y=np.maximum(2*A/l,1e-15); p=c[:,1]-c[:,0]; q=c[:,2]-c[:,0]
    J=np.stack([p/l[:,None],(q-p*(x/l)[:,None])/y[:,None]],2); return np.linalg.svd(J,compute_uv=False),np.abs(p[:,0]*q[:,1]-p[:,1]*q[:,0])/2
def judge(P):
    """這個零件的 UV 像不像人手拆的；不像就說原因"""
    n=len(P['F']); s,ua=stretch(P); A=P['A']; w=A/A.sum()
    if w[ua<1e-9].sum()>.03: return 'palette'
    an=np.median(np.where(s[:,1]>1e-12,s[:,0]/np.maximum(s[:,1],1e-12),50)); P['aniso']=float((np.minimum(s[:,0]/np.maximum(s[:,1],1e-12),20)*w).sum())
    if P['aniso']>1.9: return 'stretched'
    E,cut,nm,bd=seams(P['F'],P['c'],P['mat']); P['E']=E; P['cut']=cut; k,l=charts(n,E,cut); P['k']=k; P['lab']=l
    if nm>.05*len(E): return 'nonmanifold'
    if k>max(6,.12*n): return 'confetti'
    if k==1 and not cut.any(): P['none']=True
    return ''
def do(p): 
    r=parts(p); out=[]; why=[]
    for x in r:
        if isinstance(x,tuple): why.append('ERR'); continue
        w=judge(x); why.append(w)
        if not w: out.append(x)
    return p,out,why
if __name__=='__main__':
    import collections
    ph=sorted(glob.glob(DATA+'/ph/*/m.gltf')); ob={DATA+'/ob/%s.glb'%x['uid']:x for x in json.load(open(DATA+'/ob_pick2.json'))}; W=collections.Counter(); D=[]
    info=json.load(open(DATA+'/ph.json')); nv=sorted(DATA+'/nv/%s/m.usd'%x for x in (os.listdir(DATA+'/nv') if os.path.isdir(DATA+'/nv') else []))
    kind=lambda x:{'furniture':'furniture','electronics':'gadget','appliance':'gadget','computer':'gadget','vehicle':'vehicle'}.get(x.split('_')[0],'prop'); fs=[p for p in ph+sorted(ob) if os.path.exists(p)]+nv
    with Pool(2) as pool:
        for p,o,why in pool.imap(do,fs,4):
            W.update((p[len(DATA)+1:][:2]+' '+(w or 'ok')) for w in why)
            o.sort(key=lambda x:-x['area'])
            for x in [x for x in o if len(x['F'])<=25000][:12]:
                if p in ob: q=ob[p]; x.update(kind=q['kind'],model=q['name'],src='ob',by=q['by'],lic=q['lic'],uid=q['uid'])
                elif p in nv: k=p.split('/')[-2]; x.update(kind=kind(k),model=k,src='nv',by='NVIDIA',lic='by',uid=k)
                else: k=p.split('/')[-2]; x.update(kind='prop',model=k,src='ph',by=','.join(info[k]['authors']),lic='cc0',uid=k)
                x['file']=p; x['V']=x['V'].astype(np.float32).astype(float); D.append(x)
    seen=set(); K=[]
    for x in D:
        k=(len(x['F']),round(x['area']/x['size']**2,3),x['k'])
        if k in seen and len(x['F'])>60: W['重複']+=1; continue
        seen.add(k); K.append(x)
    __import__('store').save(K); print(W); print(len(K),len({x['file'] for x in K}),collections.Counter(x['kind'] for x in K))
