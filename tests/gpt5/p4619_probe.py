from p4619_verify import *
from p4616_roles import prep
def start19(fn):
    def wrapper():
        f=s.out/'plan.json';p=read(f);p['code19']={u.name:sha(u)for u in N.parent.parent.glob('p4619_*.py')}
        write(f,p)
        fn()
    engine.B=N
    engine.start(wrapper)
def guards(a,d,lengths,r):
    # Project the two teacher inputs off both neighbor forms and both plants' leaves.
    ix=[r,r+2]
    u=t.cat([a[j,:lengths[j]]for j in [1-r,3-r,4,5,6,7]])
    u=F.normalize(u.double(),dim=-1)
    w,v=np.linalg.eigh((u@u.T).cpu().numpy());keep=w>w[-1]*1e-11
    H=t.tensor((v[:,keep]/np.sqrt(w[keep])).T,device='cuda')@u
    src=a[ix].double()
    p=(src-(src@H.T)@H).float()
    grad=d[ix]
    def gram(x):
        x=x.flatten(0,1);y=grad.flatten(0,1)
        return ((x@x.T)*(y@y.T)).view(2,s.W,2,s.W).double().sum((1,3)).cpu().numpy()
    K=gram(p);K0=gram(a[ix])
    w,v=np.linalg.eigh(K);assert w[0]>1e-8*w[1]
    return p,grad,(v/np.sqrt(w)).T,K,K0,len(H)
def inputs19():
    older=read(J/'rows.json');prep(older)
    ids=[int(404+4*i+j)for i in test for j in range(4)]
    rows=read(L/'rows.json')
    lens=[[len(older[8*i+j]['ids']) for j in range(4)]+[len(rows[404+4*i+j]['ids']) for j in range(4)]for i in test]
    u=t.from_numpy(np.load(L/'capture1/h8.npy',mmap_mode='r')[ids]).cuda()
    u=F.pad(u,(0,0,0,s.W-u.size(1)))
    for j in range(8,19):
        s.fwd(u,j,40)
        if j%3==0:s.log('leaf B'+str(j),j-7)
    return u.view(len(test),4,s.W,s.H),lens,np.load(J/'capture2/h19.npy',mmap_mode='r'),np.load(J/'capture2/grad.npy',mmap_mode='r')
@t.no_grad()
def run():
    s.init_scores()
    u,lens,hh,gg=inputs19();b=len(test)
    out=t.empty((b,2,5,2,s.W,s.H),device='cuda')
    norms=np.load(L/'adapter.npz')['norms'][2]
    stats=[];end=[]
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            sl=slice(8*i,8*i+4);h,a=s.tapped(ls[0],t.cat([t.from_numpy(hh[sl].copy()).cuda(),u[z]]))
            d=t.from_numpy(gg[sl].copy()).cuda()
            for r in [0,1]:
                p,grad,V,K,K0,rank=guards(a,d,lens[z],r)
                ix=[r,r+2];end.extend([lens[z][j]-1 for j in ix]*5)
                W=V*norms[z,r]
                raw=(a[ix].flatten(0,1)@p.transpose(1,2))@grad
                dv=(t.tensor(W,device='cuda',dtype=t.float32)@raw.flatten(1)).view(2,2,s.W,s.H)
                out[z,r,0]=h[ix];out[z,r,1:3]=h[ix]+.4*dv;out[z,r,3:]=h[ix]-.4*dv
                stats.append(dict(rank=rank,white=W.tolist(),K=K.tolist(),orig=K0.tolist()))
            if z%5==0:s.log('project '+str(i),12+z//3)
    x=out.flatten(0,3)
    for j in range(20,40):
        s.fwd(x,j,40)
        if j%2:s.log('probe B'+str(j),29+int(3.4*(j-19)))
    y=s.score(x,t.tensor(end,device='cuda')).view(b,2,5,2,11).cpu().numpy()
    raw=np.load(J/'capture2/base.npy')[test,:4].reshape(b,2,2,11).transpose(0,2,1,3)
    err=float(abs(y[:,:,0]-raw).max())
    write(s.out/'metric.json',dict(replay=err,stats=stats));np.save(s.out/'probe.npy',y)
    assert err<.002 and np.isfinite(y).all()
if __name__=='__main__':start19(run)
