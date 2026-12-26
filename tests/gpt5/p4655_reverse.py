"""Reverse the reference and compare the terminal pullback to fixed random probes."""
from p4655_local import *
def run():
    rows,ds=start();n=len(ds)
    write(s.out/'control.json',{'control':sha(Z5/'control.md'),'seed':4655})
    rr=[rows[o['a']*8+k]for o in ds for k in test]
    x,last,im=tensors(rr);bank=[];J=len(x)
    ix=t.arange(n,device=C)^1
    randoms=t.tensor(np.random.default_rng(4655).normal(size=(4,s.H)),device=C,dtype=t.float32)
    randoms=t.nn.functional.normalize(randoms,dim=-1)
    with t.no_grad():
        for k in range(40):
            if k>=8:bank.append(x.clone())
            s.fwd(x,k,48)
            if k%5==4:s.log('reverse fwd B'+str(k),int((k+1)*.8))
    z=s.score(x.requires_grad_(),last)
    err=float(abs(arr(z).reshape(n,4,11)-np.load(Z5/(s.tag[0]+'2/scores.npy'))).max())
    assert err<.002
    g=t.autograd.grad(f(z,t.ones(J,device=C,dtype=t.long)).sum(),x)[0]
    turn=[];labels=[];check=[]
    for k in reversed(range(8,40)):
        x=bank.pop()
        probe=8<=k<14 or 26<=k<32
        if probe:
            base=take(g,last).reshape(n,2,2,-1)[:,:,1]
            r=t.stack([base,base[ix]]).unsqueeze(3).expand(-1,-1,-1,2,-1).reshape(2,J,s.H)
            signals=t.cat([r,randoms[:,None,:].expand(-1,J,-1)])
            dest=[]
            check.append(.5*unitv(take(g,last).reshape(n,2,2,-1)).diff(dim=2).square().sum(-1).squeeze(-1))
        with s.layers(k)as (l,):
            for i in range(0,J,8 if probe else 32):
                a=slice(i,min(i+(8 if probe else 32),J));m=len(x[a])
                u=x[a].repeat(7 if probe else 1,1,1).requires_grad_()
                if probe:
                    incoming=t.zeros(7,m,s.W,s.H,device=C)
                    incoming[0]=g[a];incoming[1:,t.arange(m,device=C),last[a]]=signals[:,a]
                    b=incoming.flatten(0,1)
                else:b=g[a]
                v,=t.autograd.grad(s.block(l,u),u,b)
                if probe:
                    dest.append(take(v[m:],last[a].repeat(6)).reshape(6,m,s.H)-signals[:,a])
                g[a]=v[:m]
        if probe:
            h=unitv(t.cat(dest,1).reshape(6,n,2,2,s.H))
            ref=t.cat([h[:1],h[2:]])[:,:,:,1]
            own=t.cat([h[:1],h[2:]])[:,:,:,0]
            other=t.cat([h[1:2,ix],h[2:,ix]])[:,:,:,1]
            turn.append(arr(t.stack([(ref*own).sum(-1),(ref*other).sum(-1)],-1)))
            labels.append(k)
        if k%4==0:s.log('reverse B'+str(k),32+2*(40-k))
    d=np.load(Z5/(s.tag[0]+'2/local.npz'))['inherited'][labels,0]
    ge=float(np.max(abs(arr(t.stack(check))-d)))
    assert ge<.002 and np.isfinite(turn).all()
    np.savez(s.out/'reverse.npz',layers=labels,cos=turn,random=arr(randoms))
    write(s.out/'errors.json',dict(score=err,distance=ge))
    s.log(str([err,ge]),99)
if __name__=='__main__':launch(run)
