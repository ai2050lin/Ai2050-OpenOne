from p4767_run import *
from p4767_predict import *
def score(y,w):
    # flat final hidden
    rec=collections.defaultdict(list)
    for b in y.split(64):
        lg=s.net.model.norm(b)@w.T
        val,ids=lg.topk(3);sp=lg[:,220]
        gap=sp-t.where(ids[:,0]==220,val[:,1],val[:,0])
        norm=lg.logsumexp(1)
        for k,v in dict(ids=ids,logit=val,sp=sp-norm,gap=gap,number=lg[:,16]-norm).items():rec[k].append(cpu(v))
    return {k:np.concatenate(q)for k,q in rec.items()}
def projections(j,b,x,p,W):
    box=collections.defaultdict(list);pos=[0]
    def pre(m,args):
        y=args[0];ix=p[pos[0]:pos[0]+len(y)];v=y[ar(len(y)),ix].view(len(y),32,128)
        w=m.weight.T.reshape(32,128,-1)
        proj=(w@W.T);gram=w@w.transpose(1,2)
        box['heads'].append(cpu(t.einsum('nhi,hik->nhk',v,proj)))
        box['headsNorm'].append(cpu((t.einsum('nhi,hij,nhj->nh',v,gram,v)).clamp_min(0).sqrt()))
    def hook(m,args,out):
        ix=p[pos[0]:pos[0]+len(out)];pos[0]+=len(out)
        y=out[ar(len(out)),ix]
        if j==31:
            v=args[0]
            box['z'].append(cpu(v[ar(len(v)),ix][:,UNITS]))
        else:
            box['mlps'].append(cpu((y@W.T)[:,None]));box['mlpsNorm'].append(cpu(y.norm(dim=-1)[:,None]))
    def norm(m,args):
        ix=p[pos[0]:pos[0]+len(args[0])]
        v=args[0][ar(len(ix)),ix]
        box['scale'].append(cpu(t.rsqrt((v*v).mean(1,keepdim=True)+m.variance_epsilon)))
        box['raw'].append(cpu((v@W.T)))
    handles=[b.self_attn.o_proj.register_forward_pre_hook(pre),b.mlp.down_proj.register_forward_hook(hook)]
    if j==31:handles.append(b.post_attention_layernorm.register_forward_pre_hook(norm))
    try:bank=step(b,x,s.rot,s.W if j>=24 else None)
    finally:
        for a in handles:a.remove()
    return {k:np.concatenate(v)for k,v in box.items()},bank
def grab(d):
    rr,seq,order=design(d);N=len(rr)
    x,p=runner.inputs(seq);idx=ar(N);features=[]
    w=t.cat([s.load(f'model.layers.31.mlp.{k}_proj.weight',UNITS) for k in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
    def rep():
        v=x[idx,p];valid=((ar(s.W)[None]<=p[:,None])&(ar(s.W)[None]>0)).float()
        features.append([cpu(v),cpu(x[idx,p-1]),cpu((valid[:,None]@x)[:,0]/p[:,None])])
    rep();trace={};h={};bank={}
    def project(j,b,v,pp):
        z,cache=projections(j,b,v,pp,w)
        return z,cache
    base=cpu(x[idx,p]@w.T)
    for j in range(14):
        with s.layers(j)as(b,):
            trace[j],_=project(j,b,x,p)
        if j in (7,13):rep()
        s.log(f'input B{j}',2+2*j)
    np.savez(s.out/'inputs.npz',order=order,**{'x'+str(i):np.asarray(a) for i,a in enumerate(features)})
    for split,sl in [('train',slice(0,D)),('held',slice(D,None))]:
        v=x[sl];pp=p[sl];ii=ar(len(pp));layers=[{k:a[sl]for k,a in trace[j].items()}for j in range(14)]
        for j in range(14,32):
            if split=='held' and j>=24:h[j]=v[ii,pp].clone()
            with s.layers(j)as(b,):z,cache=project(j,b,v,pp)
            if split=='held'and j>=24:bank[j]=tuple(a.cpu()for a in cache)
            del cache
            layers.append(z)
            s.log(split+f' B{j}',30+(j-14)+(21 if split=='held'else 0))
        a={k:np.stack([r[k]for r in layers if k in r],1)for k in ('heads','headsNorm','mlps','mlpsNorm')}
        a['scale']=z['scale'];a['base']=base[sl]
        raw=(a['base']+a['heads'].sum((1,2))+a['mlps'].sum((1,2)))*a['scale']
        assert abs(raw-z['raw']*a['scale']).max()<.002
        g,u=np.split(z['raw']*a['scale'],2,axis=-1)
        prod=g*u/(1+np.exp(-g))
        err=float(abs(prod-z['z']).max());assert np.allclose(prod,z['z'],rtol=.001,atol=.001),err
        lm=s.load('lm_head.weight');natural=score(v[ii,pp],lm);del lm
        natural.update(gate=g,up=u,z=z['z'])
        np.savez(s.out/(split+'.npz'),**a,**natural)
        if split=='train':
            rank=select(a,natural);pred=fit(features,seq,natural)
            np.savez(s.out/'prediction.npz',**pred)
            write(s.out/'lock.json',dict(selected=rank,when=time.strftime('%F %T'),sha=sha(s.out/'prediction.npz'),training=sha(s.out/'train.npz')))
            s.log(str(rank),49)
    del x,v
    return h,bank,p[D:],rank,pred,natural
def cause(d,h,bank,p,rank,pred,natural):
    H,head,peer=rank['heads'][:3];M,_,mp=rank['mlps'][:3]
    C=len(arms);N=len(p);ix=arms.index;sel=UNITS;ctrl=d['control'];predz=gpu(pred['pred'][:,:,4:6]).float()
    y=h[24][None].repeat(C,1,1);logs=collections.defaultdict(list)
    for j in range(24,32):
        kv=tuple(r.cuda()for r in bank.pop(j))
        with s.layers(j)as(b,):
            for sl in ar(N).split(16):
                n=len(sl);r=sl.repeat(C);activ={};handles=[]
                def suppress(m,args):
                    a=args[0].view(C,n,32,128).clone()
                    def mag(v,k):return (v@m.weight[:,128*k:128*(k+1)].T).norm(dim=-1)
                    ref=a[ix('energy'),:,peer].clone()
                    target=mag(a[0,:,head],head);rho=target/mag(ref,peer).clamp_min(1e-8)
                    a[ix('energy'),:,peer]*=1-rho[:,None]
                    diff=mag(ref-a[ix('energy'),:,peer],peer)
                    assert t.allclose(target,diff,atol=.0002,rtol=.0002)
                    logs['energy'].append(cpu(t.stack([target,diff,rho],1)))
                    a[[ix(k)for k in ['head','joint','up','gate','both','predicted','headRestore']],:,head]=0
                    a[ix('peer'),:,peer]=0
                    return (a.view_as(args[0]),)
                def drop(m,args,out):
                    a=out.view(C,n,-1).clone()
                    q=['mlpPeer']if j==mp else ['mlp','mlpRestore','joint','up','gate','both','predicted']
                    a[[ix(k)for k in q]]=0
                    return a.view_as(out)
                def patch(m,args):
                    raw=args[0].view(C,n,-1);a=raw.clone()
                    g=activ['gate'];u=activ['up'];z=raw[:,:,sel]
                    a[ix('off'),:,sel]=0;a[ix('control'),:,ctrl]=0
                    a[ix('only4790off'),:,sel[0]]=0;a[ix('only5099off'),:,sel[1]]=0
                    a[ix('restore')][:,sel]=z[0]
                    a[ix('mean')][:,sel]=gpu(pred['mean'][4:6]).float()
                    for i,key in enumerate(['emb','hs8','hs14']):a[ix(key)][:,sel]=predz[i+1,sl]
                    for key in ('both','headRestore','mlpRestore'):a[ix(key)][:,sel]=z[0]
                    a[ix('predicted')][:,sel]=predz[3,sl]
                    a[ix('up')][:,sel]=t.nn.functional.silu(g[ix('joint')])*u[0]
                    a[ix('gate')][:,sel]=t.nn.functional.silu(g[0])*u[ix('joint')]
                    for k,v in dict(g=g,u=u,z=z,applied=a[:,:,sel]).items():logs[k].append(cpu(v.transpose(0,1)))
                    return (a.view_as(args[0]),)
                if j==H:handles.append(b.self_attn.o_proj.register_forward_pre_hook(suppress))
                if j in [M,mp]:handles.append(b.mlp.register_forward_hook(drop))
                if j==31:
                    def collect(key):
                        def op(m,args,v):activ[key]=v.view(C,n,-1)[:,:,sel]
                        return op
                    handles.extend([b.mlp.gate_proj.register_forward_hook(collect('gate')),b.mlp.up_proj.register_forward_hook(collect('up')),b.mlp.down_proj.register_forward_pre_hook(patch)])
                try:y[:,sl]=last(b,y[:,sl].reshape(-1,s.H),tuple(a[r]for a in kv),p[r]).reshape(C,n,-1)
                finally:
                    for hook in handles:hook.remove()
        del kv
        s.log(f'causal B{j}',70+2*(j-24))
    out={k:np.concatenate(v)for k,v in logs.items()};w=s.load('lm_head.weight')
    for k,v in score(y.transpose(0,1).reshape(-1,s.H),w).items():out[k]=v.reshape(N,C,*v.shape[1:])
    np.savez(s.out/'cause.npz',**out)
    assert np.array_equal(out['ids'][:,0],out['ids'][:,1])and np.array_equal(out['ids'][:,0],out['ids'][:,ix('restore')])
    err=float(abs(out['sp'][:,0]-natural['sp']).max());changed=np.where(out['ids'][:,0,0]!=natural['ids'][:,0])[0]
    write(s.out/'check.json',dict(n=N,err=err,changed=changed.tolist(),arms=arms))
    assert err<.02 and len(changed)<.01*N
def work(d):cause(d,*grab(d))
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[src/('p4767_'+k+'.py')for k in ('panel','run','path','predict')]+[R/k for k in ['llama.json','rows.json','verified.json','protocol.md']]+[ROOT/k for k in read(prior/'seal.json') if k.endswith('.py')]
        assert not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:run(work,'main')
