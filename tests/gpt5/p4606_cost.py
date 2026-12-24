from p4606_eval import *
from p4605_bound import maximin
def cost(tag):
    sd=ok6(tag);H=np.load(sd/'H.npy');s=np.load(sd/'scores.npy');_,z,bd=design6()
    v=margins6(s,z);result={}
    for j in (0,1):
        T,P0,sub=split6(j);out=dict(budget=float(bd[j]),maxF=float(v[T].max()))
        for name,ix in [('free',None),('one',P0),('both',np.r_[P0,P0+N])]:
            G=H[np.ix_(T,T)]
            if ix is not None:
                M=H[np.ix_(T,ix)]
                G-=M@np.linalg.solve(H[np.ix_(ix,ix)],M.T)
            G=(G+G.T)/2
            assert np.linalg.eigvalsh(G).min()>0
            for condition,c in [('need',-np.log(10)),('enough',0.)]:
                d=c-v[T];use=d>0.
                W=G[np.ix_(use,use)]/d[use,None]/d[None,use]
                q=maximin(W)
                a=np.array(q['weights']);p0=G[:,use]@(a/d[use])/(q['hi']*q['lo'])
                assert np.min(p0[use]-d[use])>-1e-6
                out[name+'_'+condition]=dict(lower=1/q['hi'],achievable=1/q['lo']if np.all(p0>=d-1e-6)else None,n=int(use.sum()))
        result[str(j)]=out
        print(j,out)
    save(V6/'cost.json',result)
def flips(tag):
    d=ok6(tag);raw=np.load(d/'scores.npz');sel,pairs,z,ix,tr,far=ids5()
    orig=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    pre=np.load(SR/'scores.npz')['right0'][:32].argmax(-1)
    out={}
    for k,j in labels6()[::2]:
        parts=[]
        for j in (0,1):
            q=[6*j+v for v in (0,1,3,4)]+[12+2*j,13+2*j]
            y=np.setdiff1d(np.arange(16),q)
            a=orig[:,y];b0=pre[:,y];c=raw[k+str(j)][:512].reshape(32,16,11).argmax(-1)[:,y]
            bad=c!=a;stale=b0!=a;fresh=bad&~stale
            h=np.stack([stale,bad,bad&stale,fresh,fresh&np.isin(c,[1,7]),(~bad)&stale])
            parts.append(h.sum((1,2)))
        v=dict(zip(['before','after','stillWrong','fresh','toBluePurple','repair'],np.sum(parts,0).tolist()))
        out[k]=v;print(k,v)
    save(V6/'flips.json',out)
if __name__=='__main__':
    if sys.argv[1].startswith('seed'):cost(sys.argv[1])
    else:flips(sys.argv[1])
