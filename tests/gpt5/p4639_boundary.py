"""Exploratory oracle decomposition. Never a prospectively available model."""
from p4639_base import *
def main():
    check_write(M,1<<26)
    r=read(M/'design.json')['rows'][::4]
    val=np.array([not o['train']for o in r])
    y=np.load(M/'matrix.npy')[val]
    d=np.stack([y[:,:,:,0],y[:,:,:,1]-y[:,:,:,0]],axis=3)
    d-=d.mean(-1,keepdims=True)
    p=np.load(M/'pred.npz')['joint'].reshape(-1,2,2,2,11)[val]
    def parts(x):
        n=x.mean(2,keepdims=True);q=x.mean(1,keepdims=True);g=n.mean(1,keepdims=True)
        return np.stack(np.broadcast_arrays(g,n-g,q-g,x-n-q+g))
    def measure(x):
        a=x[:,:,:,0].argmax(-1);b=x.sum(3).argmax(-1)
        u,v=y.argmax(-1).transpose(3,0,1,2)
        def at(q):
            flip=u[:,:,q]!=v[:,:,q];chg=a[:,:,q]!=b[:,:,q]
            same=(a[:,:,q]==u[:,:,q])&(b[:,:,q]==v[:,:,q])
            return dict(starts=int((a[:,:,q]==u[:,:,q]).sum()),ends=int((b[:,:,q]==v[:,:,q]).sum()),both=int((same&flip).sum()),fp=int((chg&~flip).sum()),detected=int((chg&flip).sum()))
        return [at(0),at(1)]
    truth,pred=parts(d),parts(p)
    assert np.allclose(truth.sum(0),d)
    use={}
    for j in range(16):
        z=np.stack([truth[k]if j&(1<<k)else pred[k] for k in range(4)])
        m=z.sum(0)
        use[j]=dict(full=measure(m),initial=measure(np.stack([m[:,:,:,0],p[:,:,:,1]],3)),delta=measure(np.stack([p[:,:,:,0],m[:,:,:,1]],3)))
    assert use[15]['full'][1]['both']==read(M/'summary.json')['D']['flip']
    drop=[measure(d-x)for x in truth]
    g=np.array([o['group']for o in r])[val]
    def subtype(q):
        top=y[:,:,q,0].argmax(-1);end=y[:,:,q,1].argmax(-1)
        flipped=top!=end
        out={}
        for j in range(4):
            z=d-truth[j]
            keep=(z[:,:,q,0].argmax(-1)==top)&(z[:,:,q].sum(2).argmax(-1)==end)
            miss=cluster(g,(flipped&~keep).mean(1))
            out[j]=interval(miss,cluster(g,flipped.mean(1)))
        return out
    write(M/'boundary.json',dict(factors=['common','name','question','interaction'],oracle=use,dropTrue=drop,missShareD=subtype(1)))
    print([s[1]for s in drop])
if __name__=='__main__':main()
