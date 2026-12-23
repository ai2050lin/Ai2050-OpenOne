"""Forecast single-piece V_j and F-E without teacher values from the test target."""
from p4580_trace import *
from p4577_input import design
L=int(length[:568].sum())
def h8(f,stream):
    x=np.load(D77/f'h8_{f}.npy',mmap_mode='r')
    return unpack(x[:,stream][mask])
def train(f):
    ids,e=embed()
    W=W26()
    checks=[test_proj(f,0,np.broadcast_to(e[:,None,:],(len(e),2,5120)),W),
           test_proj(f,16,np.stack([h8(f,s)for s in (0,1)],1),W)]
    subj=rid//4
    p=pos
    v=take('V',f).reshape(len(e),2,-1)
    y=np.concatenate([v[:,0],pair(v)],1)
    def avg(t):
        return np.stack([mean(t[:L][p[:L]==j]) if (p[:L]==j).any() else mean(t[:L])for j in range(11)])
    def gram(t):
        x=t-mean(t[:L])
        x/=np.linalg.norm(x,axis=1,keepdims=True).clip(min=1e-7)
        return x@x[:L].T
    base=avg(y)[p]
    resp=y-base
    u,pref,_=design(e,p)
    g=gram(u)
    t=gram(pref)
    h=h8(f,0)
    unknown=~np.isin(ids,ids[:L])
    result={};saved=[]
    selections={'all':np.ones(len(y),bool),'last':last,'interior':~(last|first),'unseen':unknown}
    for lab in ['ordinal','own','history','joint','h8','h8minusE','proj8']:
        if lab=='ordinal':pred=base[L:]
        else:
            if lab=='own':k=g
            if lab=='history':k=t
            if lab=='joint':k=(g+t+g*t)/3
            if lab=='h8':k=gram(h)
            if lab=='h8minusE':k=gram(h-e)
            if lab=='proj8':
                x=take('x16',f)[:,0]
                k=gram(x[:,:-1]/x[:,-1:])
            beta=la.solve(k[:L]+np.eye(L,dtype='f4'),resp[:L],assume_a='pos')
            pred=base[L:]+k[L:]@beta
        err=((pred-y[L:]).reshape(-1,2,1024).astype('f8')**2).sum(-1)
        saved.append(err)
        print(clock(),f,lab,1-err.sum(0)/saved[0].sum(0))
    arr=np.stack(saved,1)
    for lab,sel in selections.items():
        vals=np.zeros((N,7,2));pick=sel[L:]
        np.add.at(vals,subj[L:][pick],arr[pick])
        m=boot(vals,splits['new']).reshape(4001,7,2)
        a=1-m/m[:,:1]
        result[lab]=dict(n=int(pick.sum()),R=np.array(ci(a.reshape(4001,-1))).reshape(7,2,3).tolist(),
                       jointGain=ci(a[:,3]-a[:,1]),h8Gain=ci(a[:,4]-a[:,3]))
    np.save(B/f'piece{f}.npy',arr)
    save80(f'piece{f}.json',dict(checks=checks,results=result))
if __name__=='__main__':train(int(sys.argv[-1]))
