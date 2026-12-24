"""Out-of-family competition prediction, saved before test forward."""
from p4612_base import *
from p4611_score import margin
from p4611_forecast import axes
def kernels(rr,e):
    tokens=[q['ids'][q['start']:q['end']] for q in rr]
    words=sorted({k for u in tokens for k in u})
    def norm(x):
        v=x/np.linalg.norm(x,axis=1,keepdims=True)
        return v@v.T
    lens=np.array([len(z)for z in tokens])
    le=np.exp(-((lens[:,None]-lens[None,:])**2)/4)
    bag=norm(np.array([[u.count(k)for k in words]for u in tokens],float))
    direction=sum(norm(x.astype(float))for x in e.transpose(1,0,2))/3
    return np.stack([np.ones_like(le),le,(le+bag)/2,(le+bag+direction)/3,direction])
def regress(K,y,fold):
    z=np.empty((2,5,*y.shape))
    for a in [0,1]:
        for b in [0,1]:
            yy=y[b].reshape(len(fold),-1)
            for f in range(4):
                i=fold!=f;j=~i;center=yy[i].mean(0)
                for k,H in enumerate(K):
                    v=H[j][:,i]@np.linalg.inv(H[i][:,i]+.1*np.eye(i.sum()))
                    z[int(a!=b),k,a,j]=(v@(yy[i]-center)+center).reshape((-1,*y.shape[2:]))
    return z
def effects(scores,ids):
    lab=np.array([read_doc['pairs'][i]['new']for i in ids])
    m=margin(scores,lab[:,None,None])
    return np.array([axes(z[...,1:]-z[...,:1])for z in m])
def run():
    global read_doc
    check_write(B,1<<29)
    assert not (B/'lock.json').exists()
    read_doc=read(R/'qwen.json')
    d=verify('train1');obs=np.load(d/'obs.npz')
    rr=read(d/'rows.json');e=np.load(d/'e.npy')
    assert len(set(z['family']for z in read_doc['pairs']))==32
    ids=read(U/'rep1/check.json')['pairs']
    fold=np.arange(32)%4
    assert all(rr[i]['ids'][rr[i]['start']:rr[i]['end']]==rr[i+128]['ids'][rr[i+128]['start']:rr[i+128]['end']]for i in range(128))
    K=kernels(rr[:128],e[:128])
    # Templates have separate regressions. Kernel is name only.
    att=obs['att'].reshape(2,128,33,40,6)
    pred=regress(K,att,np.repeat(fold,4)).reshape(2,5,2,32,4,33,40,6)
    # Ordered teaching and neighbor pairs. The target is direction-specific.
    def pair(K):
        a=np.arange(128).reshape(32,4)[:,:2].flatten()
        b=a.reshape(-1,2)[:,::-1].flatten()
        return (K[:,a][:,:,a]+K[:,b][:,:,b]+K[:,a][:,:,a]*K[:,b][:,:,b])/3
    H=pair(K)
    y=effects(obs['scores'][:,:,:2],range(32))
    cd=regress(H,y.reshape(2,64,2),np.repeat(fold,2)).reshape(2,5,2,32,2,2)
    ref=np.load(U/'rep1/scores.npy')
    loss=y[:,ids]-effects(ref[7].reshape(2,24,2,3,11),ids)
    sel=np.array([[i*2,i*2+1]for i in ids]).flatten()
    dl=regress(H[:,sel][:,:,sel],loss.reshape(2,48,2),np.repeat(fold[ids],2)).reshape(2,5,2,24,2,2)
    np.savez(B/'forecast.npz',att=pred.astype('f'),cd=cd,loss=dl,fold=fold,ids=ids,K=K)
    write(B/'lock.json',dict(time=time.strftime('%F %T'),methods=['mean','length','bag+length','joint','embedding'],train=sha(d/'done.json'),code=sha(Path(__file__)),pred=sha(B/'forecast.npz'),old=sha(U/'rep1/scores.npy'),labels=['bg','name','post','L','score','p']))
if __name__=='__main__':run()
