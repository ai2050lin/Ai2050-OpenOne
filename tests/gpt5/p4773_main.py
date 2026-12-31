"""P4773. Last-query causal reruns with native activation replacement; natural prefixes immutable."""
import p4772_main as orig, p4772_run as runtime
from p4772_main import s,t,cpu,gpu,ar,step,last,score,heads,fwd
from p4773_panel import *
orig.R=runtime.R=R;orig.G8=G8
routes=['clean','replay','h23','peer23','h30','peer30','joint','peerBoth','kill30','kill30ctl','repair30','repair30ctl','restore30all','restore31att']
arms=routes+['minus11873','minus10544','minusBoth','minusNine','minusNew','minusCtl','minusUnion','minusAnchorCtl',
             'nine','new','ctl','union','nineCtl','predict','constant','reverse','scramble','predictNine','jointNoNew','restore31all','freeze9new0']
def alloc(u,skip,energy,rank):
    sel=[int(h)for h in np.argsort(-rank)if h not in skip][:u]
    taboo=set(skip)|set(sel);ctrl=[]
    for a in sel:
        h=next(int(h)for h in np.argsort(abs(energy-energy[a]))if h not in taboo)
        ctrl.append(h);taboo.add(h)
    return [sel,ctrl]
def lens(b,idx):
    return t.cat([s.load('model.layers.31.mlp.'+x+'_proj.weight',t.tensor(idx))for x in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
def branch(b,l,kv,P,fixed,ref,axis):
    c=len(routes);store=collections.defaultdict(list)
    for inds in P.q.split(10):
        hooks=[];n=len(inds);idx=inds.repeat(c)
        def ohook(mod,args):
            a=args[0].view(c,n,32,128).clone()
            if l in [23,30]:
                h,peer=(13,25)if l==23 else(12,18)
                assert (a[0]-ref[inds]).abs().max()<.002
                def norm(x,k):return (x@mod.weight[:,k*128:(k+1)*128].T).norm(dim=-1,keepdim=True)
                target=2 if l==23 else 4
                for dest,src in [(target+1,0),(7,7)]:
                    u=a[src,:,peer];v=u*norm(a[src,:,h],h)/norm(u,peer).clamp_min(1.e-10)
                    assert t.allclose(norm(v,peer),norm(a[src,:,h],h),atol=.001,rtol=.001)
                    a[dest,:,peer]-=v
                a[target,:,h]=0;a[6,:,h]=0
                a[10:,:,h]=0
            if l==31:a[13]=a[0]
            return (a.reshape_as(args[0]),)
        def capture(mod,args,out):
            x=out.reshape(c,n,-1)
            store['att'].append(x[[0,6]])
        def mlp(mod,args):
            z=args[0].view(c,n,-1).clone()
            if l==30 and fixed:
                for i,h in enumerate(fixed['b30']):
                    z[8+i,:,h]=0;z[10+i,:,h]=z[0,:,h]
            if l==30:z[12]=z[0]
            if l in [30,31]:
                unit=P.units if l==31 else P.ids30
                store['z'].append(z[:,:,unit].contiguous())
            return (z.reshape_as(args[0]),)
        def keep(name):
            def hook(mod,args,out):store[name].append(out.view(c,n,-1)[:,:,G8].clone())
            return hook
        if l in [23,30,31]:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(ohook))
        hooks.append(b.self_attn.o_proj.register_forward_hook(capture))
        hooks.append(b.mlp.down_proj.register_forward_pre_hook(mlp))
        if l==31:hooks.extend([b.mlp.gate_proj.register_forward_hook(keep('gate')),b.mlp.up_proj.register_forward_hook(keep('up'))])
        try:P.last[:,inds]=last(b,P.last[:,inds].reshape(-1,s.H),tuple(a[idx]for a in kv),P.p[idx]).reshape(c,n,-1)
        finally:
            for h in hooks:h.remove()
    return {k:t.cat(v,1)for k,v in store.items()}
def fit(z,a,h):
    x=z[6][:,a].astype('float64');y=(z[0]-z[6])[:,h]
    m=x.mean(0);scale=x.std(0).clip(.01);q=(x-m)/scale
    beta=np.linalg.solve(q.T@q+len(x)*.15*np.eye(len(a)),q.T@(y-y.mean(0)))
    return dict(mu=m.tolist(),scale=scale.tolist(),beta=beta.tolist(),average=y.mean(0).tolist())
def work(d,start,n,F):
    check_write(R,5<<30)
    orig.s.out=s.out
    P=orig.Data(d,start,n);P.ids30=sum(F['b30'],[]) if F else list(range(14336))
    P.units=F['units']if F else list(range(14336))
    row=ar(n);left=gpu(np.array([voc.index(r['left'])for r in P.rows])).long()
    right=gpu(np.array([voc.index(r['right'])for r in P.rows])).long()
    mat=s.load('lm_head.weight',t.tensor(sum(s.cols,[])))*s.load('model.norm.weight')
    axis=mat[left]-mat[right]
    pack={};track=[P.get()@P.proj.T];motion=[];B=routes.index('joint')
    def projections(r):return t.cat([r@P.proj.T,(r*axis).sum(-1,keepdim=True)],-1)
    for j in range(32):
        v=P.get()
        if j==23:P.last=v[None].repeat(len(routes),1,1)
        with s.layers(j)as(b,):
            kv,data=fwd(b,j,P);u=data['attn'];ref=None
            if j in [23,30]:
                ref,mass,proj,norm=heads(b,v,kv,P)
                pack['p'+str(j)]=proj;pack['mass'+str(j)]=mass
            if j>=23:
                before=P.last[[0,B]]
                res=branch(b,j,kv,P,F,ref,axis)
                if j==31:P.mlp=P.last[[0,B]]-before-res['att']
                motion.extend([projections(res['att']),projections(P.last[[0,B]]-before-res['att'])])
                if j==30:
                    W=b.mlp.down_proj.weight
                    Z30=res['z'];pack['z30']=cpu(Z30 if F else Z30[[0,B]])
                    if not F:
                        impact=(Z30[0]-Z30[B]).square().mean(0).sqrt()*(P.proj@W).norm(dim=0)
                        energy=Z30[0].square().mean(0).sqrt()*W.norm(dim=0)
                        pack.update(rank30=cpu(impact),rms30=cpu(energy))
                        group30=alloc(16,[],cpu(energy),cpu(impact))
                    del W,Z30
            track.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if j==31:down=b.mlp.down_proj.weight[:,P.units].clone();pre=v+u
            del kv,ref
        if j%4==3:s.log(f'{start}+{n} B{j}',int(100*(start+n*(j+1)/36)/2496))
    comp=t.stack(track[:-1],1);rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    err=(comp.sum(1)/rms-t.cat((data['gate'],data['up']),1)).abs().max().item()
    assert err<.001,err
    w=s.load('lm_head.weight')
    D=mat@down;natural=score(P.get(),w)
    Z=res['z'];G=res['gate'];U=res['up']
    assert (Z[0]-data['z']).abs().max()<.001 and (t.nn.functional.silu(G)*U-Z[:,:,[P.units.index(h) for h in G8]]).abs().max()<.001
    motion=t.stack(motion,2)
    assert (motion[0].sum(1)-motion[1].sum(1)-projections(P.last[0]-P.last[B])).abs().max()<.003
    pack.update(gate=cpu(G),up=cpu(U),proj=cpu(comp),motion=cpu(motion),preRMS=cpu(rms),err=err,direct=cpu(D),units=P.units,
                z=cpu(Z if F else Z[[0,B]]),**{'natural_'+k:x for k,x in natural.items()})
    out=s.out/f'part{start}.npz'
    if not F:
        energy=Z[0].square().mean(0).sqrt()*down.norm(dim=0)
        rank=((Z[0]-Z[B])*(D[left]-D[right])/gpu(natural['rms'])[:,None]).abs().mean(0)
        groups=alloc(16,set(nine+[3359,6090,1978,3024]),cpu(energy),cpu(rank))
        ids=nine+sum(groups,[])+[3359,6090]
        pred=fit(cpu(Z),ids,groups[0])
        pack.update(rank31=cpu(rank),rms31=cpu(energy))
        np.savez(out,**pack)
        F=dict(b30=group30,b31=groups,units=ids,nine=nine,fit=pred,source=sha(out),arms=arms,when=time.strftime('%F %T'))
        write(s.out/'lock.json',F);s.log('freeze '+str(group30[0])+' '+str(groups[0]),18)
        return F
    results=collections.defaultdict(list)
    def record(y):
        for k,v in score(y,w).items():results[k].append(v)
    for x in P.last:record(x)
    def write_z(z,ids):
        h=[P.units.index(u)for u in ids]
        return z[:,h]@down[:,h].T
    new,ctl=F['b31']
    for a in [[11873],[10544],G8,nine,new,ctl,nine+new,[3359,6090]]:record(P.last[0]-write_z(Z[0],a))
    y=P.last[B];delta=Z[0]-Z[B];add=write_z(delta,nine)
    for a in [nine,new,ctl,nine+new,nine+ctl]:record(y+write_z(delta,a))
    f=F['fit'];c0=np.asarray(f['average'])
    pred=(cpu(Z[B])-f['mu'])/f['scale']@np.asarray(f['beta'])+c0
    pack['predict']=pred.astype('float32')
    f0=gpu(pack['predict']);dw=down[:,[P.units.index(h)for h in new]].T
    dy=f0@dw
    bad=f0.roll(1,1)@dw
    bad=bad*(dy.norm(dim=1,keepdim=True)/bad.norm(dim=1,keepdim=True).clamp_min(1.e-10))
    assert t.allclose(bad.norm(dim=1),dy.norm(dim=1),rtol=.001,atol=.001)
    for r in [dy,gpu(c0.astype('float32'))@dw,-dy,bad,add+dy]:record(y+r)
    record(y-write_z(Z[B],new))
    record(y+P.mlp[0]-P.mlp[1])
    record(y+add-write_z(Z[B],new))
    assert len(arms)==len(results['ids'])
    result={k:np.stack(x,1)for k,x in results.items()}
    assert np.array_equal(result['ids'][:,0],result['ids'][:,1])
    bad=np.flatnonzero(result['ids'][:,0,0]!=natural['ids'][:,0]);drift=abs(result['option'][:,0]-natural['option']).max()
    assert len(bad)<P.n*.01 and drift<.03,(bad,drift)
    np.savez(out,**pack,**result,changed=bad,maxerr=drift)
    s.log(f'{start}+{n} verified',int(100*(start+n)/2496))
def main(d):
    f=work(d,0,448,None)
    for i in range(448,2496,512):work(d,i,512,f)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[src/f'p4773_{x}.py'for x in ['panel','main']]+[R/k for k in ['rows.json','llama.json','verified.json','protocol.md']]+[ROOT/k for k in read(old/'seal.json')if k.endswith('.py')]+[old/'final.json',old/'main/lock.json',base/'p4772/llama.json']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    else:runtime.run(main,'main')
