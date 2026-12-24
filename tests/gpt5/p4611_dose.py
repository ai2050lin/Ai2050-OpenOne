from p4611_glm import *
@t.no_grad()
def run():
    assert s.tag=='glm'
    src=verify('glm3')
    info=read(src/'info.json')
    assert info['units'][1]['top']==4131
    ids=read(U/'common1/pool.json')['ids']
    x,last=inputs([ids[i] for i in info['idx']])
    s.init_scores()
    for j in range(38):
        s.fwd(x,j)
        if j%4==1:s.log('B'+str(j),2*j+3)
    with s.layers(38)as L:
        l=L[0];pre=[]
        def snap(m,args):pre.append(args[0][:,0].clone())
        hook=l.post_attention_layernorm.register_forward_pre_hook(snap)
        y,u=s.tapped(l,x)
        hook.remove()
        write0=u[:,0,4131,None]*l.mlp.down_proj.weight[:,4131]
        del u,x
    natural=y[:,0]
    grid=[0,.5,.9,.99,.999,1,1.001,1.01,1.1]
    bank=[natural-tau*write0 for tau in grid]
    def like(a,b):return a*(b.norm(dim=1)/a.norm(dim=1))[:,None]
    bank+=[pre[0],like(bank[5],natural),like(natural,bank[5])]
    labels=list(map(str,grid))+['eraseDirect','blockedDir','naturalDir']
    states=t.stack(bank)
    scores=[];weights=[];key=[];value=[]
    def track(q,k,v,**kw):
        n=q.size(1)//k.size(1)
        a=q[t.arange(len(q)),:,last].unsqueeze(-2)
        z=(a@k.repeat_interleave(n,1).transpose(-1,-2)).squeeze(-2)*kw['scale']
        z=z.masked_fill(t.arange(s.W,device='cuda')>last[:,None,None],-t.inf)
        weights.append(z.softmax(-1)[...,0].cpu().numpy())
        key.append(k[0,:,0].flatten().cpu().numpy());value.append(v[0,:,0].flatten().cpu().numpy())
        return native(q,k,v,**kw)
    with s.layers(39)as L,patch.object(F,'scaled_dot_product_attention',track):
        for i,h in enumerate(bank):
            a=y.clone();a[:,0]=h
            z=s.block(L[0],a)
            scores.append(s.score(z,last).cpu().numpy())
            if i%4==0:s.log('dose '+str(i),81+i)
    ref=np.load(src/'scores.npy')[[0,10,12]]
    check=np.max(np.abs(np.stack(scores)[[0,5,9]]-ref),axis=(1,2))
    write(s.out/'check.json',dict(labels=labels,errors=check.tolist()))
    np.savez(s.out/'read.npz',states=states[:,0].cpu(),write=write0[0].cpu(),scores=scores,weights=weights,key=key,value=value)
    assert np.isfinite(scores).all() and max(check[:2])<.001
if __name__=='__main__':start(run)
