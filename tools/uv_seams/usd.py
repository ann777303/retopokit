# 讀 NVIDIA SimReady 的道具（$UV_DATA/nv/<名字>/simready_usd）
import os; DATA=os.environ.get('UV_DATA','data')
import glob,numpy as np
from pxr import Usd,UsdGeom
OUT=DATA+'/nv/'
def meshes(x):
    """一個道具的所有可見網格：(名字, 點, 面數, 頂點, UV 或 None, 世界矩陣們)"""
    r=[p for p in glob.glob(OUT+x+'/simready_usd/*.usda')+glob.glob(OUT+x+'/simready_usd/*.usd')]; st=Usd.Stage.Open(r[0]); T=UsdGeom.XformCache(); got={}
    for p in Usd.PrimRange(st.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh): continue
        im=UsdGeom.Imageable(p)
        if im.ComputePurpose() in ('guide','proxy') or im.ComputeVisibility()=='invisible': continue
        g=UsdGeom.Mesh(p); v=g.GetPointsAttr().Get(); c=g.GetFaceVertexCountsAttr().Get(); i=g.GetFaceVertexIndicesAttr().Get()
        if not v or not c: continue
        M=np.array(T.GetLocalToWorldTransform(p)); v=np.array(v,float); c=np.array(c,np.int32); i=np.array(i,np.int32); k=(len(v),len(c),v[:50].tobytes(),i[:200].tobytes())
        if k in got: got[k][5].append(M); continue
        uv=None; A=UsdGeom.PrimvarsAPI(p)
        for q in A.GetPrimvars():
            if q.GetTypeName().role=='TextureCoordinate' or q.GetPrimvarName() in ('st','UVMap','map1'):
                f=q.ComputeFlattened()
                if f is not None and uv is None:
                    f=np.array(f,float); uv=f if len(f)==len(i) else f[i] if len(f)==len(v) else None
        left=UsdGeom.Mesh(p).GetOrientationAttr().Get()=='leftHanded'
        got[k]=[p.GetName(),v,c,i,uv,[M],left]
    return list(got.values()),UsdGeom.GetStageUpAxis(st)
def tris(c):
    o=np.r_[0,np.cumsum(c)]; T=[]
    for n in np.unique(c):
        k=np.flatnonzero(c==n)
        for j in range(1,n-1): T.append(np.c_[o[k],o[k]+j,o[k]+j+1])
    return np.vstack(T)
def objects(x):
    """跟 ds.objects 一樣的格式：(名字, 點, UV, 三角面, 材質)"""
    out=[]; M,up=meshes(x)
    for name,v,c,i,uv,Ms,left in M:
        if uv is None or len(uv)!=len(i) or (c<3).any(): continue
        W=np.c_[v,np.ones(len(v))]@Ms[0][:,:3]; W=np.c_[W[:,0],W[:,2],-W[:,1]] if up=='Z' else W; T=tris(c)
        if left!=(np.linalg.det(Ms[0][:3,:3])<0): T=T[:,::-1]
        out.append((name,W[i],np.asarray(uv,float)[:,:2],T.astype(int),np.zeros(len(T),int)))
    return out
