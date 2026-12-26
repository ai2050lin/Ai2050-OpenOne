from p4636_predict import *
def panel(doc):
    rr=doc['rows'];bins=defaultdict(list)
    for a,b in doc['pairs']:
        assert rr[a]['gold']==rr[b]['gold']!=1 and rr[a]['genus']==rr[b]['genus']
        bins[rr[a]['genus']].append([a,b])
    ans=[]
    for gen,x in sorted(bins.items()):
        a,b=min(x,key=key36)
        ext=min([i for i,r in enumerate(rr)if r['genus']!=gen and r['origin']=='old'and not r['form']],key=lambda i:(rr[i]['gold']!=rr[a]['gold'],key36((i,a))))
        ans.extend([[a,b,ext],[b,a,ext]])
    assert len(ans)==42
    return ans
def source(doc):
    ret={}
    for k in ['fit1','test1']:
        p=valid36(k)
        A=[np.load(p/f,mmap_mode='r')for f in ['hs28.npy','grad.npy','y.npy']]
        for j,i in enumerate(read(p/'audit.json')['ix']):ret[i]=(A[0][j],A[1][j],A[2][0,j])
    return ret
def qp(M,b):
    lam=np.zeros(len(b))
    for k in range(2000):
        for j in range(len(lam)):
            lam[j]=max(0,lam[j]+(b[j]-M[j]@lam)/max(M[j,j],1e-20))
        if k%10==0 and max(np.max(b-M@lam),np.max(abs((M@lam-b)*(lam>1e-8))))<1e-6:break
    return lam
def solve(x,g,y,cap):
    # x[3,22,H], g[3,10,22,1024]; exact shared-parameter gradient Gram
    x=x.reshape(66,-1).astype('d')
    a=np.zeros((30,66,g.shape[-1]))
    for j in range(3):a[10*j:10*j+10,22*j:22*j+22]=g[j]
    C=x@x.T
    K=(C@a).reshape(30,-1)@a.reshape(30,-1).T
    eye=np.vstack([np.eye(10),np.zeros((1,10))])
    R=eye[[COL.index(c)if c!=9 else 10 for c in range(11)]]
    opp=[j for j in range(11)if j!=1]
    D=R[1]-R[opp];m=1+y[opp]-y[1]
    P=np.eye(30,10);P[10:]=-np.linalg.pinv(K[10:,10:],rcond=1e-9)@K[10:,:10]
    def calc(B):
        T=B@D.T;q=qp(T.T@K@T,m);w=T@q
        return w,np.sqrt(w@K@w)
    z,raw=calc(P);t0,bare=calc(np.eye(30,10));budget=min(raw,cap)
    coeff=np.stack([t0*(budget/max(bare,1e-14)),z*(budget/max(raw,1e-14))])
    U=coeff@a.reshape(30,-1)
    V=U.reshape(2,66,-1).astype('f')
    check=V.astype('d')
    norms=np.sqrt(((C@check)*check).sum((1,2)))
    assert abs(norms-budget).max()<1.e-4
    return V,dict(cap=cap,raw=float(raw),plain=float(bare),norm=norms.tolist(),maxLeak=abs(coeff@K[:,10:]).max(1).tolist(),minGap=(coeff@K[:,:10]@D.T-m+1).min(1).tolist())
@t.no_grad()
def run(doc):
    pp=panel(doc);v=source(doc);X=[];U=[];audit=[]
    with s.layers(28)as ls:
        l=ls[0];cap=.05*float(l.self_attn.v_proj.weight.norm(dtype=t.float64))
        for j,(a,b,_)in enumerate(pp):
            ids=[a,b,b+1]
            assert doc['rows'][b]['id']==doc['rows'][b+1]['id']
            x=l.input_layernorm(t.from_numpy(np.stack([v[i][0] for i in ids])).cuda()).cpu().numpy()
            u,h=solve(x,np.stack([v[i][1]for i in ids]),v[a][2].astype(float),cap)
            X.append(x.reshape(66,-1));U.append(u);audit.append(h)
            if j%4==0:s.log('solve '+str(j),5+2*j)
    np.savez(s.out/'adapters.npz',X=X,U=U)
    write(s.out/'info.json',dict(panel=pp,audit=audit,adapter=sha(s.out/'adapters.npz'),rule=sha(H/'protect.md')))
if __name__=='__main__':launch36(run)
