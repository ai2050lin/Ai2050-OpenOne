from p4620_base import *
def inputs(rr,q):
    w=max(len(r['ids'])for r in rr)
    a=[r['ids'] for r in rr[852*q:852*(q+1)]]
    x,last=engine.inputs(a+[[0]*w])
    return x[:-1],last[:-1]
def labels(y):
    order=np.argsort(-y[:,:,:11],axis=-1)
    x=[]
    for i,u,j in zip(test,y,order):
        p=orig['pairs'][i];new=p['new'];gold=p['gold']
        v=u[:4,:11].copy();v[:,[new,gold]]=-np.inf
        nt=np.array([[new,gold]]*4)
        x.append([nt,np.column_stack([nt[:,0],v.argmax(-1)]),j[:4,:2],j[4:8,:2],np.argsort(-u[8:,11:],axis=-1)+11,nt,np.column_stack([j[4:8,0],nt[:,0]])])
    return np.array(x)
def run(rr):
    x,last=inputs(rr,0)
    cache={}
    with t.no_grad():
        for j in range(40):
            if j==19:np.save(s.out/'h19.npy',x[:612].cpu().numpy())
            if j in (20,24,28,32,36):cache[j]=x[:612].cpu()
            s.fwd(x,j,40)
            if j%3==0:s.log('source B'+str(j),1+j)
        y=s.score(x,last).cpu().numpy()
        np.save(s.out/'base.npy',y)
        u=y[:612].reshape(51,12,13)
        prev=np.load(L/'capture1/scores.npy')[:808,:11].reshape(2,101,4,11)[:,test].transpose(1,0,2,3).reshape(51,8,11)
        err=float(abs(prev-u[:,:8,:11]).max())
        print('replay',err)
        assert err<.002
        lab=labels(u);np.save(s.out/'labels.npy',lab)
    idx=t.arange(612,device='cuda').view(51,3,4)[:,[0,0,0,1,2,1,1]].flatten()
    y0=x[idx].detach().requires_grad_(True)
    raw=s.score(y0,last[idx]).gather(1,t.tensor(lab.reshape(-1,2),device='cuda'))
    grad=t.autograd.grad((raw[:,0]-raw[:,1]).sum(),y0)[0]
    del y0,raw,x
    sel=idx.cpu()
    for lo in [36,32,28,24,20]:
        with s.layers(lo,4)as ls:
            tmp=cache.pop(lo)
            for i in range(0,len(idx),20):
                sl=slice(i,i+20);u=tmp[sel[sl]].cuda().requires_grad_(True);v=u
                for l in ls:v=s.block(l,v)
                grad[sl].copy_(t.autograd.grad(v,u,grad[sl])[0])
                del u,v
                if i%500==0:s.log('vjp B'+str(lo)+' '+str(i),42+(36-lo)*3+int(10*i/len(idx)))
        del tmp
    assert t.isfinite(grad).all() and not grad[t.arange(s.W,device='cuda')>last[idx,None]].count_nonzero()
    np.save(s.out/'grad.npy',grad.view(51,7,4,s.W,s.H).cpu().numpy())
    write(s.out/'audit.json',dict(replay=err,width=s.W))
if __name__=='__main__':start20(run)
