from p4636_edit import *
@t.no_grad()
def run(doc):
    f=valid36('edit1');a=read(f/'info.json');p=np.load(f/'adapters.npz')
    ix=[i for m,n,k in a['panel'] for i in (m,n,n+1)]
    ret=source(doc);r=[doc['rows'][i] for i in ix]
    h,last=inp(r);del h
    z=t.from_numpy(np.stack([ret[i][0]for i in ix])).cuda()
    wt=t.tensor([-.01,0,.01,.1,.25],device='cuda')
    out=t.empty((42,5,3,*z.shape[1:]),device='cuda')
    pred=[]
    with s.layers(28)as ls:
        l=ls[0]
        for j in range(42):
            x=t.from_numpy(p['X'][j]).cuda()
            m=t.from_numpy(p['U'][j,1]).cuda().T@x
            x=z[3*j:3*j+3]
            dv=l.input_layernorm(x)@m.T
            g=t.from_numpy(np.stack([ret[i][1]for i in ix[3*j:3*j+3]])).cuda()
            pred.append((g*dv[:,None]).sum((2,3)))
            def hook(mod,args,res):return res+(wt[:,None,None,None]*dv).flatten(0,1)
            a0=l.self_attn.v_proj.register_forward_hook(hook)
            try:out[j]=s.block(l,x.repeat(5,1,1)).view_as(out[j])
            finally:a0.remove()
        s.log('local check',20)
    for j in range(29,40):
        s.fwd(out.flatten(0,2),j,32);s.log(str(j),20+(j-28)*7)
    y=s.score(out.flatten(0,2),last.view(42,1,3).expand(-1,5,-1).reshape(-1))[:,:11].reshape(42,5,3,11)
    y=y.cpu().numpy();pred=t.stack(pred).cpu().numpy()
    main=np.load(valid36('reload1')/'scores.npy')[:,:, [0,2,3],:11]
    err=float(abs(y[:,1]-main[:,0]).max());assert err<.002
    v=np.concatenate([y,main[:,2:3]],axis=1).astype('d');w=v[...,COL]-v[...,9,None]
    d=(w[:,2]-w[:,0])/.02
    ratio=float(np.linalg.norm(d-pred)/np.linalg.norm(pred))
    b=w-w[:,1:2];gap=np.median(abs(b[:,:,1:]).max((2,3)),axis=0)
    np.savez(s.out/'check.npz',y=v,pred=pred)
    write(s.out/'audit.json',dict(replay=err,dose=[-.01,0,.01,.1,.25,1],medianLeak=gap.tolist(),jointError=ratio,
        maxLinear=float(abs(pred[:,1:]).max()),centerDiffGuard=float(abs(d[:,1:]).max()),rms=np.sqrt((b[:,:,1:]**2).mean((0,2,3))).tolist()))
if __name__=='__main__':launch36(run)
