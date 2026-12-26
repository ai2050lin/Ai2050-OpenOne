from p4636_predict import *
def shared(rr,tr,ts,g):
    n=np.array([o['n']for o in rr]);base=g.mean(0)
    means={}
    for k in range(2,12):
        ii=n[tr]==k
        means[k]=(g[ii].mean(0)if ii.sum()>=4 else base)*(np.arange(11)<k)[None,:,None]
    return np.stack([means[k]for k in n[ts]])
def proj(x,G):
    y=x.flatten(2).double();g=G.flatten(2).double()
    M=g@g.transpose(-1,-2);r=(y@g.transpose(-1,-2))@t.linalg.pinv(M,rtol=1.e-7,hermitian=True)
    return (r@g).reshape_as(x).float()
@t.no_grad()
def run(doc):
    p=valid36('test1');fit=valid36('fit1');rr=doc['rows']
    lk=read(H/'lock.json');ts=lk['ts'];tr=lk['tr']
    r=[rr[i]for i in ts];N=len(ts)
    x,last=inp(r);del x
    n=np.array([a['n']for a in rr])
    a=gradname(np.load(fit/'grad.npy',mmap_mode='r'),n[tr])
    cg=shared(rr,tr,ts,a);del a
    np.save(s.out/'common.npy',cg)
    g=t.from_numpy(gradname(np.load(p/'grad.npy',mmap_mode='r'),n[ts])).cuda()
    pred=t.from_numpy(np.load(H/'ghat.npy',mmap_mode='r')[ts]).cuda()
    c=t.from_numpy(cg).cuda()
    d=-.75*t.from_numpy(np.load(p/'V.npy')).cuda()[:,None]
    dp=-.75*t.from_numpy(np.load(H/'v.npz')['x14'][ts]).cuda()[:,None]
    solo=g-proj(g,c)
    A=proj(d,c);B=proj(d,solo);U=proj(d,g);S=proj(d,pred)
    vec=dict(zero=d*0,full=d,noC=d-A,noR=d-B,noCR=d-A-B,noTrue=d-U,rotate=d-U.roll(509,-1),noPred=d-S,forecast=dp)
    energies=t.stack([(d-w).square().sum((1,2,3)) for w in vec.values()])
    np.save(s.out/'energy.npy',energies.cpu().numpy())
    np.save(s.out/'gradenergy.npy',t.stack([v.square().sum((1,2,3)) for v in [g,solo,c,pred]]).cpu().numpy())
    del g,pred,c,solo
    h=t.from_numpy(np.load(p/'hs28.npy')).cuda()
    z=t.empty((N,len(vec),*h.shape[1:]),device=h.device)
    nt=t.tensor(n[ts],device=h.device)
    with s.layers(28)as ls:
        l=ls[0]
        for i in range(0,N,4):
            sl=slice(i,i+4)
            def hook(mod,args,out):
                v=t.stack([restore(w[sl,0],nt[sl])for w in vec.values()],1)
                return out+v.flatten(0,1)
            handle=l.self_attn.v_proj.register_forward_hook(hook)
            try:z[sl]=s.block(l,h[sl].repeat_interleave(len(vec),0)).reshape_as(z[sl])
            finally:handle.remove()
    for j in range(29,40):
        s.fwd(z.flatten(0,1),j,40)
        s.log('V projection B'+str(j),15+int((j-28)*7.5))
    y=s.score(z.flatten(0,1),last.repeat_interleave(len(vec)))[:,:11].reshape(N,len(vec),11).transpose(0,1).cpu().numpy()
    err=float(abs(y[:2]-np.load(p/'y.npy')).max())
    print('replay',err);assert err<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(err=err,arms=list(vec)))
if __name__=='__main__':launch36(run)
