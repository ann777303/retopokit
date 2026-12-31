# LightGBM 的樹 -> 小小的二進位檔
import lightgbm as lgb,struct,sys,numpy as np
def pack(m,k,out,bias=0.):
    T=m.dump_model(num_iteration=k)['tree_info']; b=struct.pack('<I',len(T))
    for h_,t in enumerate(T):
        N=[];L=[]
        def go(q):
            if 'leaf_value' in q and 'split_feature' not in q: L.append(q['leaf_value']); return -len(L)
            i=len(N); N.append(None); a=go(q['left_child']); c=go(q['right_child']); assert q['decision_type']=='<='; N[i]=(q['split_feature'],q['threshold'],a,c); return i
        go(t['tree_structure']); b+=struct.pack('<HH',len(N),len(L))
        for f,h,a,c in N:
            g=np.float32(min(max(h,-3e38),3e38)); g=np.nextafter(g,np.float32(-np.inf)) if float(g)>h else g; h=float(g)
            b+=struct.pack('<Bfhh',f,min(max(h,-3e38),3e38),a,c)
        L=[l+(bias if h_==0 else 0) for l in L]; b+=struct.pack('<%df'%len(L),*L)
    open(out,'wb').write(b); print(len(T),'棵',len(b)//1024,'KB')
def read(p):
    b=open(p,'rb').read(); i=4; T=[]
    for _ in range(struct.unpack('<I',b[:4])[0]):
        n,l=struct.unpack('<HH',b[i:i+4]); i+=4; N=b[i:i+9*n]; i+=9*n; T.append((n,N,np.frombuffer(b[i:i+4*l],'<f4'))); i+=4*l
    return T
def blend(a,b,out,bias):
    """兩份決策樹各投一半的票，再加上偏移"""
    T=[(n,N,L*.5) for p in (a,b) for n,N,L in read(p)]; T[0]=T[0][:2]+(T[0][2]+bias,)
    d=struct.pack('<I',len(T))+b''.join(struct.pack('<HH',n,len(L))+N+L.astype('<f4').tobytes() for n,N,L in T); open(out,'wb').write(d); print(len(T),'棵',len(d)//1024,'KB')
if __name__=='__main__': pack(lgb.Booster(model_file=sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]) if len(sys.argv)>4 else 0.)
