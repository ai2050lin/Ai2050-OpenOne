from p4636_score import *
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
    ids=read(valid36('split2')/'source.json')['idx']
    ix=[ts.index(i)for i in ids];mates=np.arange(len(ts));mates[ix]=np.array(ix).reshape(-1,2)[:,::-1].flatten()
    S=proj(d,pred);mag=S.flatten(1).norm(dim=1)
    def match(a):
        ratio=mag/a.flatten(1).norm(dim=1).clamp_min(1.e-12)
        return a*ratio[:,None,None,None]
    vec=dict(zero=d*0,full=d,own=d-S,other=d-match(proj(d,pred[mates])),train=d-match(proj(d,c)),rotate=d-S.roll(509,-1),actual=d-match(proj(d,g)))
    err=max(float(abs((d-w).flatten(1).norm(dim=1)-mag).max())for w in list(vec.values())[2:])
    assert err<1e-4
    del g,pred,c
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
    q=Panel([rr[i] for i in ids]);z=pair((y-y[0])[:,ix].astype(float))**2
    out={k:dict(rms=float(q.agg(z[i]).mean()**.5),gain=q.gain(z[i],z[1]),ownVs=q.gain(z[2],z[i]) if i else None)for i,k in enumerate(vec)}
    write(s.out/'audit.json',dict(err=err,arms=list(vec),stats=out,idx=ix))
if __name__=='__main__':launch36(run)
