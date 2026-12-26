"""Follow-up: fix the B8–12 V corruption and restore B13 computations."""
from p4663_run import runner,Panel,s,t,np,B,sha,read,write,Path,sys,ROOT,kv_swap
def clamped(layer,bad,last,clean,candidate,label):
    out=bad.clone()
    for i in range(0,len(bad),48):
        sl=slice(i,i+48)
        row=t.arange(len(bad[sl]),device='cuda')
        pos=last[sl]
        hooks=[]
        for key,proj in [('head',layer.self_attn.o_proj),('product',layer.mlp.down_proj)]:
            if label not in [key,'both','control',key+'All','bothAll']:continue
            def patch(mod,args,name=key):
                z=args[0].clone()
                a=z[row,pos]
                delta=clean[name][sl]-a
                if label.endswith('All'):
                    z[row,pos]=clean[name][sl]
                else:
                    target,ref=candidate[name]
                    ids=ref if label=='control' else target
                    change=delta[:,ids]
                    if label=='control':
                        def amplitude(ind):
                            return (delta[:,ind]@mod.weight[:,ind].T).norm(dim=1,keepdim=True)
                        change=change*(amplitude(target)/amplitude(ref).clamp_min(1e-12))
                    z[row[:,None],pos[:,None],ids[None,:]]=a[:,ids]+change
                return (z,)
            hooks.append(proj.register_forward_pre_hook(patch))
        try:out[sl].copy_(s.block(layer,bad[sl]))
        finally:
            for hook in hooks:hook.remove()
    return out

@t.no_grad()
def run():
    s.init_scores()
    p=Panel()
    base=B/('q1' if s.tag=='qwen' else 'g2')
    for k in ['chosen.json','writes.npz','scores.npz']:
        assert sha(base/k)==read(base/'done.json')[k]
    info=read(base/'chosen.json')
    a=p.x[t.cat([p.rec,p.other])]
    del p.x
    last=p.last[p.rec]
    n=len(p.rec)
    row=t.arange(n,device='cuda')
    for k in range(13):
        with s.layers(k) as (layer,):
            if k==8:bad=a[:n].clone()
            if k<8:
                for x in a.split(48):x.copy_(s.block(layer,x))
            else:
                values=[]
                hook=layer.self_attn.v_proj.register_forward_hook(lambda m,args,v:values.append(v))
                try:
                    for x in a.split(48):x.copy_(s.block(layer,x))
                finally:hook.remove()
                kv_swap(layer,bad,p,(None,t.cat(values)),row+n,'V')
        if k%3==0:s.log('V source B'+str(k),2+2*k)
    clean={}
    with s.layers(13) as (layer,):
        for key,mod in [('head',layer.self_attn.o_proj),('product',layer.mlp.down_proj)]:
            clean[key]=[]
        def record(key):
            def hook(mod,args):clean[key].append(args[0])
            return hook
        hooks=[layer.self_attn.o_proj.register_forward_pre_hook(record('head')),
               layer.mlp.down_proj.register_forward_pre_hook(record('product'))]
        natural=a[:n].clone()
        try:
            for x in natural.split(48):x.copy_(s.block(layer,x))
        finally:
            for hook in hooks:hook.remove()
        candidate={}
        for key in clean:
            clean[key]=t.cat(clean[key])[row,last]
            width=layer.self_attn.head_dim if key=='head' else 1
            candidate[key]=[(t.tensor(info[key][method],device='cuda')[:,None]*width+t.arange(width,device='cuda')).flatten()
                            for method in ('chosen','control')]
        stages={key:clamped(layer,bad,last,clean,candidate,key) for key in
                ['corrupt','head','product','both','control','headAll','productAll','bothAll']}
        w=natural[row,last]-a[:n][row,last]
        np.savez(s.out/'writes.npz',natural=w.cpu().numpy(),**{k:(x[row,last]-bad[row,last]).cpu().numpy() for k,x in stages.items()})
        for key,mask in [('last',t.arange(s.W,device='cuda')==last[:,None]),('name',p.span[p.rec]),('question',~p.span[p.rec])]:
            stages[key]=t.where(mask[:,:,None],natural,stages['corrupt'])
        stages['full']=natural
        x=t.cat(list(stages.values()))
        names=list(stages)
        del stages
    for k in range(14,40):
        s.fwd(x,k,48)
        if k%3==0:s.log('rescue B'+str(k),int(32+(k-13)*2.5))
    y=s.score(x,last.repeat(len(names))).reshape(len(names),n,11).cpu().numpy()
    old=np.load(base/'scores.npz')
    diff=dict(corrupt=float(abs(y[0]-old['B8_other_V']).max()),full=float(abs(y[-1]-old['natural'][p.rec.cpu().numpy()]).max()))
    write(s.out/'checks.json',diff)
    assert np.isfinite(y).all() and max(diff.values())<.005
    np.savez(s.out/'scores.npz',**dict(zip(names,y)))

if __name__=='__main__':
    runner.B=B
    if sys.argv[1]=='freeze':
        files=read(B/'seal.json')
        for path in [B/'rescue.md',Path(__file__),B/'q1/done.json',B/'g2/done.json']:
            files[str(path.relative_to(ROOT))]=sha(path)
        write(B/'extension.json',files)
    else:
        for name,h in read(B/'extension.json').items():
            if 'model-' not in name:assert sha(ROOT/name)==h,name
        runner.start(run)
