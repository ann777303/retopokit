# LightGBM 的樹 -> 小小的二進位檔
import lightgbm as lgb,struct,sys,numpy as np
def pack(m,k,out):
    T=m.dump_model(num_iteration=k)['tree_info']; b=struct.pack('<I',len(T))
    for t in T:
        N=[];L=[]
        def go(q):
            if 'leaf_value' in q and 'split_feature' not in q: L.append(q['leaf_value']); return -len(L)
            i=len(N); N.append(None); a=go(q['left_child']); c=go(q['right_child']); assert q['decision_type']=='<='; N[i]=(q['split_feature'],q['threshold'],a,c); return i
        go(t['tree_structure']); b+=struct.pack('<HH',len(N),len(L))
        for f,h,a,c in N:
            g=np.float32(min(max(h,-3e38),3e38)); g=np.nextafter(g,np.float32(-np.inf)) if float(g)>h else g; h=float(g)
            b+=struct.pack('<Bfhh',f,min(max(h,-3e38),3e38),a,c)
        b+=struct.pack('<%df'%len(L),*L)
    open(out,'wb').write(b); print(len(T),'棵',len(b)//1024,'KB')
if __name__=='__main__': pack(lgb.Booster(model_file=sys.argv[1]),int(sys.argv[2]),sys.argv[3])
