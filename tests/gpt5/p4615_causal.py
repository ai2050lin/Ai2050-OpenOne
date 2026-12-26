from p4615_base import *
keys=['candidate','active','random']
arms=['base','M','Ma','Mr','Me','Mae','H','Ha','Hr','He','Hae','MfixH','MfixHa','MfixAll','noRoute','onlyH','onlyHa','undo','diff','diffA','gate','up','both','MfixHr']
N=len(arms)
def eq(a,b):
    A=a.norm(dim=(-2,-1));B=b.norm(dim=(-2,-1));m=t.minimum(A,B)
    return [z*(m/u.clamp_min(1e-15))[:,None,None]for z,u in [(a,A),(b,B)]]
def group(l,z,j,loc,last,g):
    n=z.shape[1]
    ix=[t.tensor(g[k],device='cuda') for k in keys]
    name=(loc==1)[...,None]
    equal=((loc[::2]==loc[1::2]).all(1)&(last[::2]==last[1::2])).repeat_interleave(2)
    def half(a):return (a-a.reshape(n//2,2,*a.shape[1:]).flip(1).reshape_as(a))*equal[:,None,None]/2
    if j<14:
        hold=[]
        handle=l.mlp.register_forward_pre_hook(lambda mod,args:hold.append(args[0]))
        try:y,u=s.tapped(l,z.flatten(0,1))
        finally:handle.remove()
        y=y.view_as(z);u=u.view(N,n,s.W,-1)
        W=l.mlp.down_proj.weight
        def delta(i,a):return F.linear(a,W[:,ix[i]])*name
        def rm(k,i):return delta(i,u[k].index_select(-1,ix[i]))
        for k,i in [(1,0),(2,1),(3,2),(11,0),(12,0),(13,0),(23,0)]:
            y[k]-=rm(k,i)
        a,b=eq(rm(4,0),rm(5,1))
        y[4]-=a;y[5]-=b
        d=rm(17,0);y[17]-=d;y[17]+=d
        for k,i in [(18,0),(19,1)]:
            y[k]-=delta(i,half(u[0].index_select(-1,ix[i])))
        inp=hold[0].view_as(z)[0]
        def reduce(m):return F.linear(inp,m.weight[ix[0]])
        gate=F.silu(reduce(l.mlp.gate_proj));up=reduce(l.mlp.up_proj)
        dg=half(gate);du=half(up)
        for k,r in [(20,dg*up),(21,du*gate),(22,dg*up+du*gate-dg*du)]:
            y[k]-=delta(0,r)
        return y
    query=(loc==2)&(t.arange(s.W,device='cuda')<=last[:,None])
    def track(q,k,v,**kw):
        y=native(q,k,v,**kw).contiguous().view(N,n,*q.shape[1:])
        part=component(q,k,v,loc.repeat(N,1),kw).view_as(y)*query[None,:,None,:,None]
        for a,i in [(6,0),(7,1),(8,2)]:
            y[a,:,ix[i]]-=part[a,:,ix[i]]
        for a,i in [(11,0),(12,1),(23,2)]:
            y[a,:,ix[i]]+=part[0,:,ix[i]]-part[a,:,ix[i]]
        y[13]+=part[0]-part[13]
        y[14:17]-=part[14:17]
        for a,i in [(15,0),(16,1)]:y[a,:,ix[i]]+=part[a,:,ix[i]]
        y[17]-=part[17];y[17]+=part[17]
        # Equalize projected write size before the downstream nonlinearities.
        def output(i):
            p=part[9+i].index_select(1,ix[i]).transpose(1,2).flatten(2)
            W=l.self_attn.o_proj.weight.view(s.H,40,-1).index_select(1,ix[i]).flatten(1)
            return F.linear(p,W)
        A=output(0).norm(dim=(-2,-1));B=output(1).norm(dim=(-2,-1))
        for i,w in enumerate([A,B]):
            y[9+i,:,ix[i]]-=part[9+i,:,ix[i]]*(t.minimum(A,B)/w.clamp_min(1e-15))[:,None,None,None]
        return y.flatten(0,1)
    with patch.object(F,'scaled_dot_product_attention',track):
        return s.block(l,z.flatten(0,1)).view_as(z)
@t.no_grad()
def run(rr,last,loc,x):
    for k,h in read(T/'locked.json')['hashes'].items():assert sha(ROOT/k)==h
    G=read(T/'groups.json')
    # run all 32 families. Differential-only arms are scored on equal-length pairs.
    match=(loc[::2]==loc[1::2]).all(1)&(last[::2]==last[1::2])
    assert match.view(2,32,2)[:,:,0].sum().item()==48
    write(s.out/'design.json',dict(lock=sha(T/'locked.json'),arms=arms,match=match.cpu().tolist()))
    s.fwd(x,7)
    x=x[None].repeat(N,1,1,1)
    for j in range(8,20):
        with s.layers(j)as ls:
            for i in range(0,len(rr),4):
                sl=slice(i,i+4)
                x[:,sl]=group(ls[0],x[:,sl],j,loc[sl],last[sl],G[str(j)])
        s.log('B'+str(j),3+4*(j-7))
    x=x.flatten(0,1)
    for j in range(20,40):
        s.fwd(x,j,48)
        if j%2:s.log('B'+str(j),52+(j-20)*2)
    y=s.score(x,last.repeat(N)).view(N,2,32,4,11).cpu().numpy()
    b=np.load(B/'test1/obs.npz')['scores'][...,0,:]
    check=[float(abs(y[k]-b).max())for k in [0,17]]
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(err=check))
    assert max(check)<.002 and np.isfinite(y).all(),check
if __name__=='__main__':launch(run)
