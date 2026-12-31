"""B14 span writes, B31 native discovery and last-query counterfactuals."""
from p4769_run import *
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
N=416
heads=['clean','replay','list','short','tags','both','head','peer','same','opposite']
more=['off'+str(i)for i in range(4)]+['ctrl'+str(i)for i in range(4)]+['union','matched','stageBack','via','viaCtrl','pair']
arms=heads+more
def margin(lab,ids):
    return lab.gather(1,ids[:,:2]).logsumexp(1)-lab.gather(1,ids[:,2:]).logsumexp(1)
def score(y,w,targets):
    res=collections.defaultdict(list)
    for i in ar(len(y)).split(96):
        lg=s.net.model.norm(y[i])@w.T;val,ids=lg.topk(3)
        a=lg[:,[220,16,13]];lp=a-lg.logsumexp(1,keepdim=True)
        gap=a[:,0]-t.where(ids[:,0]==220,val[:,1],val[:,0])
        for k,v in dict(top=ids,logits=val,lp=lp,m=gap,category=margin(lg,targets[i]),options=lg.gather(1,targets[i])).items():
            res[k].append(cpu(v))
    return {k:np.concatenate(a)for k,a in res.items()}
def discover(y,z,w,down,labels,mask):
    dot=[];mag=[];width=down.shape[-1]
    for i in ar(len(y)).split(80):
        with t.enable_grad():
            x=y[i].detach().requires_grad_(True)
            lg=s.net.model.norm(x)@w.T
            target=t.cat([lg[:,[220,16,13]]-lg.logsumexp(1,keepdim=True),margin(lg,labels[i])[:,None]],1)
            grad=t.autograd.grad(target[ar(len(i)),i%4].sum(),x)[0]
        dot.append(z[i]*(grad@down));mag.append(z[i].abs()*down.norm(dim=0))
    x=t.cat(dot).reshape(-1,4,width)[mask];a=t.cat(mag).reshape(-1,4,width)[mask]
    scores=cpu(x.mean(0));sizes=cpu(a.mean((0,1)))
    sel=np.argsort(-scores,axis=1)[:,:8].tolist()
    assert all(min(v[k])>0 for v,k in zip(scores,sel))
    union=sorted(set(sum(sel,[])));use=set(union+UNITS);ctl={}
    for u in union:
        v=next(int(h)for h in np.argsort(abs(sizes-sizes[u]))if h not in use)
        ctl[u]=v;use.add(v)
    groups=sel+[[ctl[h]for h in k]for k in sel]+[union,[ctl[h]for h in union],UNITS]
    np.savez(s.out/'ranks.npz',scores=scores,meanAbs=sizes,std=cpu(x.std(0)))
    write(s.out/'lock.json',dict(groups=groups,at=time.strftime('%F %T'),rank=sha(s.out/'ranks.npz')))
    return groups
def partition(b,v,kv,pos,reg,qid):
    norm=b.input_layernorm(v)
    q=b.self_attn.q_proj(norm).reshape(len(v),32,1,128)[:,12:13]
    co,si=[r[0,pos,None,:]for r in s.rot]
    q=apply_rotary_pos_emb(q,q,co,si)[0][:,0]
    logit=(q@kv[0][qid,3].transpose(-1,-2))[:,0]*b.self_attn.scaling
    A=logit.masked_fill(ar(s.W)[None]>pos[:,None],-t.inf).softmax(-1)
    a=t.stack([A*(reg[qid]==r)for r in range(5)],1)
    return a@kv[1][qid,3],a.sum(2),A
def headplan(b,vec,peer,donor):
    W=b.self_attn.o_proj.weight
    def mag(u,h):return (u@W[:,h*128:h*128+128].T).norm(dim=1,keepdim=True)
    scale=mag(vec[:,2],12)
    def match(x,h):
        v=x*(scale/mag(x,h).clamp_min(1e-9))
        assert (mag(v,h)-scale).abs().max()<.001
        return v
    return t.stack([match(peer,26),match(vec[donor[:,0],2],12),match(vec[donor[:,1],2],12)],1),scale
def changed(b,j,y,kv,p,qid,vec,ctrl,units,logs):
    n=y.shape[1];c=len(heads)
    for idx in ar(n).split(24):
        l=len(idx);rep=idx.repeat(c);hooks=[]
        def edit(m,u):
            x=u[0].reshape(c,l,32,128).clone();h=x[:,:,12];a=vec[idx]
            err=(h[0]-a.sum(1)).abs().max()
            assert err<.002,float(err)
            h[2]-=a[:,2];h[3]-=a[:,1];h[4]-=a[:,3]+a[:,4];h[5]-=a[:,1]+a[:,2];h[6]=0
            x[7,:,26]-=ctrl[idx,0];h[8]+=ctrl[idx,1]-a[:,2];h[9]+=ctrl[idx,2]-a[:,2]
            return (x.reshape_as(u[0]),)
        def trace(m,u):
            z=u[0].reshape(c,l,-1)
            logs.append(z[:,:,units].clone())
        if j==14:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(edit))
        if j==31:hooks.append(b.mlp.down_proj.register_forward_pre_hook(trace))
        try:
            y[:,idx]=last(b,y[:,idx].reshape(-1,s.H),tuple(x[qid[rep]]for x in kv),p[rep]).reshape(c,l,-1)
        finally:
            for h in hooks:h.remove()
def experiment(d,train,groups=None):
    sl=slice(0,N)if train else slice(N,None);rows=read(R/'rows.json')[sl];n=len(rows)
    x,lastpos=runner.inputs([r+[220,16,13]for r in d['seq'][sl]])
    ids=ar(n);qid=ids.repeat_interleave(4)
    p=(lastpos[:,None]+ar(4)[None]-3).flatten()
    reg=gpu([a+[0]*(s.W-len(a))for a in d['reg'][sl]])
    labels=gpu([r['target']+r['wrong']for r in rows])[qid]
    width=13 if train else 21
    links=[[(i//width)*width+((i%width)^m)for m in (2,3)]if r['mode']=='pair'else[i,i]for i,r in enumerate(rows)]
    for i,r in enumerate(rows):
        if r['mode']=='pair':
            for m,k in enumerate(links[i]):
                a=rows[k]
                assert a['mode']=='pair' and all(a[g]==r[g]for g in ['frame','order','obj']) and a['far']!=r['far'] and a['active']==(r['active']^m)
    donor=gpu(links)[qid]*4+(ar(len(p))%4)[:,None]
    logs=[];stages=[]
    if not train:units=sorted(set(sum(groups,[])))
    for j in range(32):
        if j==14:
            v=x[qid,p].clone()
            if not train:y=v[None].repeat(len(heads),1,1)
        with s.layers(j)as(b,):
            buf=[];ptr=[0]
            def probe(m,u):
                a=u[0];l=len(a);k=ptr[0];ptr[0]+=l
                h=a[ar(l)[:,None],p.view(n,4)[k:k+l]].reshape(4*l,-1)
                buf.append(h[:,26*128:27*128].clone()if j==14 else h)
            hooks=[]
            if j==14:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(probe))
            if j==31 and train:hooks.append(b.mlp.down_proj.register_forward_pre_hook(probe))
            try:kv=step(b,x,s.rot,s.W)
            finally:
                for hook in hooks:hook.remove()
            if j==14:
                vec,mass,A=partition(b,v,kv,p,reg,qid)
                ctrl,scale=headplan(b,vec,t.cat(buf),donor)
                np.savez(s.out/('sourceTrain.npz'if train else 'source.npz'),v=cpu(vec),mass=cpu(mass),attention=cpu(A),ctrl=cpu(ctrl),scale=cpu(scale),donor=cpu(donor))
            if j>=14 and not train:changed(b,j,y,kv,p,qid,vec,ctrl,units,logs)
            if j==31:down=b.mlp.down_proj.weight.clone()
            del kv
        if j%2==1:s.log(('discovery'if train else 'held')+f' B{j}',int((j+1)*.65)if train else 22+int((j+1)*2))
    real=x[qid,p];del x
    w=s.load('lm_head.weight');ref=score(real,w,labels)
    if train:
        z=t.cat(buf)
        np.savez(s.out/'train.npz',**ref,z=cpu(z))
        return discover(real,z,w,down,labels,gpu([r['mode']=='pair'for r in rows]))
    z=t.cat(logs,1);qwidth=z.shape[1]
    data=collections.defaultdict(list)
    def push(yi):
        for k,v in score(yi,w,labels).items():data[k].append(v)
    for yy in y:push(yy)
    def diff(g,refarm=0,tozero=True):
        c=[units.index(u)for u in g];zz=z[0][:,c]
        if not tozero:zz=zz-z[refarm][:,c]
        return zz@down[:,g].T
    for j,g in enumerate(groups[:10]):
        push(y[0]-diff(g))
        if j%3==0:s.log('MLP '+str(j),87+j)
    acts=t.stack([diff(g)for g in groups[:4]])
    push(y[0]-diff(groups[8])+acts[ar(qwidth)%4,ar(qwidth)])
    for g in groups[8:10]:push(y[2]+diff(g,2,False))
    push(y[0]-diff(UNITS))
    a={k:np.stack(v,1)for k,v in data.items()}
    assert a['top'].shape==(n*4,len(arms),3)
    np.savez(s.out/'scores.npz',**a,z=cpu(z),units=units)
    np.savez(s.out/'natural.npz',**ref)
    bad=np.flatnonzero(ref['top'][:,0]!=a['top'][:,0,0])
    err=abs(ref['lp']-a['lp'][:,0]).max()
    write(s.out/'audit.json',dict(arms=arms,bad=bad.tolist(),maxerr=float(err)))
    assert len(bad)<len(p)*.01 and err<.03 and np.array_equal(a['top'][:,0],a['top'][:,1])
def main(d):experiment(d,False,experiment(d,True))
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[src/f'p4769_{x}.py'for x in ['panel','run','main']]+[R/k for k in ['rows.json','llama.json','verified.json','protocol.md']]+[ROOT/k for k in read(prior68/'seal.json')if k.endswith('.py')]
        files.extend([Path(__file__),R/'seal0.json',R/'retry.md'])
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    else:run(main,'main')
