from p4645_base import *
def err(x,y):return float(abs(x-y).max())
def proj(g,x):
    def delta(a):
        v=a.reshape(len(a)//3,3,-1).double()
        return v[:,1:]-v[:,:1]
    return (delta(g)*delta(x)).sum(-1)
def choose(rows,pairs):
    fam=defaultdict(lambda:defaultdict(dict))
    for k,(a,b)in enumerate(pairs):
        u=rows[a]
        fam[u['family']][a][int(u['gold']!=rows[b]['gold'])]=k
    take=[];triples=[]
    for name,pool in sorted(fam.items()):
        common=sorted([a for a in pool if len(pool[a])==2],key=key45)
        if common:
            for a in common[:2]:
                triples.append([len(take),len(take)+1])
                take.extend([pool[a][0],pool[a][1]])
        else:
            bycolor=[sorted([v[c]for v in pool.values()if c in v],key=key45)for c in [0,1]]
            take.extend((bycolor[0][:2]+bycolor[1][:2]+bycolor[0][2:]+bycolor[1][2:])[:4])
    return np.array(take),np.array(triples)
def run(doc,layer):
    base=verified45(s.tag[0]+'map1')
    rows=doc['rows'];tab=np.load(base/'index.npz');pairs=tab['pairs'][tab['test']]
    take,triples=choose(rows,pairs);i0,i1=pairs[take].T
    ref=np.load(base/'test.npy')[take][:,[0,2]]
    N=len(take)
    with t.no_grad():
        raw=[dict(ids=rows[i][s.tag]['ids'][1])for i in np.r_[i0,i1]]
        x,last=inp(raw)
        for j in range(layer):
            s.fwd(x,j,24)
            if j%3==0:s.log('pre '+str(j),1+j)
        with s.layers(layer)as ls:
            l=ls[0];v=t.cat([l.self_attn.v_proj(l.input_layernorm(xx)) for xx in x.split(32)])
        mask=t.tensor([[rows[i][s.tag]['s']<=w<rows[i][s.tag]['e'] for w in range(22)]for i in i0],device='cuda')
        diff=(v[N:]-v[:N])*mask[:,:,None]
        signs=t.randint(0,2,diff.shape,device='cuda',generator=t.Generator(device='cuda').manual_seed(4645))*2-1
        dx=t.stack([diff,diff*signs],1);assert t.equal(dx[:,0].abs(),dx[:,1].abs())
        vnorm=diff.flatten(1).norm(dim=1).cpu().numpy()
        x=x[:N];last=last[:N]
        del v,signs,diff
    def hook(mod,args,v):
        a,b=h.start//3,h.stop//3
        change=t.zeros_like(v);change[1::3]=dx[a:b,0];change[2::3]=dx[a:b,1]
        return v+change
    z=x.repeat_interleave(3,0);bank=[]
    with t.no_grad():
        for j in range(layer,40):
            bank.append(z.cpu())
            with s.layers(j)as ls:
                l=ls[0]
                if j==layer:handle=l.self_attn.v_proj.register_forward_hook(hook)
                try:
                    for i in range(0,len(z),24):
                        h=slice(i,min(i+24,len(z)));z[h]=s.block(l,z[h])
                finally:
                    if j==layer:handle.remove()
            s.log('paired B'+str(j),29+int(23*(j-layer)/(40-layer)))
    # propagate a fixed pair of score coordinates at both endpoints
    z=z.requires_grad_();jj=t.arange(len(z),device='cuda')
    v=s.net.model.norm(z[jj,last.repeat_interleave(3)])
    y=t.stack([a.logsumexp(-1)for a in (v@s.head.T).split(list(map(len,s.cols)),-1)],-1)
    values=y.detach().cpu().numpy().reshape(N,3,11)
    which=np.tile([10,9],(N,1))
    a,b=t.tensor(which,device='cuda').repeat_interleave(3,0).T
    f=y[jj,a]-y[jj,b]
    g,gv=t.autograd.grad(f.sum(),[z,v]);checks=dict(scores=err(values[:,0],ref[:,0]))
    if ref.shape[1]>1:checks["ref1"]=err(values[:,1],ref[:,1])
    out=proj(gv,v.detach());norm=proj(g,z.detach())-out
    parts=t.zeros((N,2,40-layer,7),device='cuda',dtype=t.float64)
    micro=t.zeros((N,2,40-layer,5),device='cuda',dtype=t.float64)

    parts[:,:,-1,5]=norm;parts[:,:,-1,6]=out
    slopes=[]
    del z,gv,v,y
    for j in range(39,layer-1,-1):
        start=bank.pop().cuda()
        with s.layers(j)as ls:
            l=ls[0]
            if j==layer:handle=l.self_attn.v_proj.register_forward_hook(hook)
            for i in range(0,len(start),21):
                h=slice(i,min(i+21,len(start)));x=start[h].detach().requires_grad_()
                trace={}
                def capture(key):
                    def grab(mod,args,v):trace[key]=(args[0],v)
                    return grab
                taps=[l.input_layernorm.register_forward_hook(capture('ln1')),l.post_attention_layernorm.register_forward_hook(capture('ln2')),l.mlp.down_proj.register_forward_hook(capture('down'))]
                if s.tag=='qwen':
                    taps.extend([l.mlp.up_proj.register_forward_hook(capture('up')),l.mlp.act_fn.register_forward_hook(capture('act'))])
                else:taps.append(l.mlp.gate_up_proj.register_forward_hook(capture('both')))
                try:y=s.block(l,x)
                finally:
                    for a0 in taps:a0.remove()
                u=trace['ln1'][1];r,m=trace['ln2'];p=trace['down'][0]
                gy=g[h];gx,gu,gr,gm,gp=t.autograd.grad(y,[x,u,r,m,p],gy)
                with t.no_grad():
                    if s.tag=='qwen':act,up=trace['act'][1],trace['up'][1]
                    else:
                        gate,up=trace['both'][1].chunk(2,-1);act=t.nn.functional.silu(gate)
                    assert (p-act*up).abs().max()<.0001
                    vec=parts[h.start//3:h.stop//3,:,j-layer]
                    if j==layer:
                        view=r.reshape(-1,3,22,r.shape[-1]).double()
                        chord=(view[:,1:]-view[:,:1]).flatten(2)
                        gv0=gr.reshape(len(chord),3,-1).double()
                        slopes.append(t.stack([(gv0[:,:1]*chord).sum(2),(gv0[:,1:]*chord).sum(2)],2))
                    else:
                        att=proj(gu,u)
                        vec[:,:,0]=proj(gx-gr,x)-att
                        vec[:,:,1]=att-proj(gr,r-x)
                    post=proj(gm,m)
                    pair=proj(gp*up,act)+proj(gp*act,up)
                    vec[:,:,2]=proj(gr-gy,r)-post
                    vec[:,:,3]=post-pair
                    vec[:,:,4]=pair-proj(gp,p)
                    # Product identity for each unit at each position, divided by half-step.
                    aa,uu,pp=[q.reshape(-1,3,22,q.shape[-1]).double() for q in (act,up,gp)]
                    local=(pp[:,1:]+pp[:,:1])*(aa[:,1:]-aa[:,:1])*(uu[:,1:]-uu[:,:1])
                    mi=micro[h.start//3:h.stop//3,:,j-layer]
                    mi[:,:,0]=local.sum((2,3))
                    mi[:,:,1]=local.abs().sum((2,3))
                    mi[:,:,2]=local.sum(3).abs().sum(2)
                    mi[:,:,3]=local.square().sum((2,3))
                    mi[:,:,4]=local.sum(3).square().sum(2)
                    del aa,uu,pp,local
                    g[h]=gx
            if j==layer:handle.remove()
        s.log('back B'+str(j),53+int(46*(39-j)/(40-layer)))
    parts=parts.cpu().numpy();sl=t.cat(slopes).cpu().numpy()
    checks['sum']=err(parts.sum((2,3)),sl[:,:,1]-sl[:,:,0])

    micro=micro.cpu().numpy()
    checks['product']=err(micro[:,:,:,0],parts[:,:,:,4])
    print('checks',checks,N,len(triples));assert max(checks.values())<.002
    np.savez(s.out/'effects.npz',values=values,slopes=sl,parts=parts,micro=micro,take=take,triples=triples,norm=vnorm)
    write(s.out/'checks.json',checks)
if __name__=='__main__':launch45(run)
