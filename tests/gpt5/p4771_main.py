"""Last-query gate/up provenance, native causal routes and whole vocabulary at B31."""
from p4771_run import *
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
headarms=['clean','replay','name','namePeer','choice','choicePeer','both']
ops=['off','control','union','back','u11873','u1978','reverse11873','reverse1978','meanGate','meanUp']
arms=headarms+ops+[a+k for a in ['name','choice','both']for k in ['Gate','Up','Restore','Control','Only11873','Only1978']]
def score(y,w):
    buf=collections.defaultdict(list)
    for z in y.split(96):
        h=s.net.model.norm(z)
        v=h@w.T;val,ids=v.topk(3)
        for k,x in dict(ids=ids,logits=val,option=v[:,sum(s.cols,[])],lse=v.logsumexp(1),rms=(z.square().mean(1)+s.net.config.rms_norm_eps).sqrt()).items():buf[k].append(cpu(x))
    return {k:np.concatenate(v)for k,v in buf.items()}
class Data:
    def __init__(self,d,start,n):
        self.start=start
        self.rows=read(R/'rows.json')[start:start+n];seq=d['seq'][start:start+n]
        self.x,self.p=runner.inputs(seq)
        self.q=ar(n);self.n=n
        self.reg=gpu([v+[0]*(s.W-len(v))for v in d['reg'][start:start+n]])
        self.track=[];self.heads=[];self.parts=[];self.g=d['groups'];self.units=self.g[8]+self.g[7]
        self.pick=[self.units.index(u)for u in G8]
        self.proj=t.cat([s.load('model.layers.31.mlp.'+x+'_proj.weight',t.tensor(G8))for x in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
    def get(self):return self.x[self.q,self.p]
def fwd(b,j,P):
    parts=collections.defaultdict(list);hooks=[]
    def watch(k):
        stepno=[0]
        def f(m,u,out):
            n=len(out);start=stepno[0];stepno[0]+=n
            y=out[ar(n),P.p[start:start+n]]
            parts[k].append(y[:,G8]if k in ['gate','up']else y)
        return f
    hooks.append(b.self_attn.o_proj.register_forward_hook(watch('attn')))
    if j==31:
        hooks.append(b.mlp.gate_proj.register_forward_hook(watch('gate')))
        hooks.append(b.mlp.up_proj.register_forward_hook(watch('up')))
        def keep(m,args):
            a=args[0];n=len(a);start=sum(len(x)for x in parts['z'])
            parts['z'].append(a[ar(n),P.p[start:start+n]][:,P.units])
        hooks.append(b.mlp.down_proj.register_forward_pre_hook(keep))
    try:kv=step(b,P.x,s.rot,s.W)
    finally:
        for h in hooks:h.remove()
    return kv,{k:t.cat(q)for k,q in parts.items()}
def heads(b,v,kv,P):
    q=b.self_attn.q_proj(b.input_layernorm(v)).view(P.n,32,1,128)
    co,si=[a[0,P.p,None,:]for a in s.rot]
    q=apply_rotary_pos_emb(q,q,co,si)[0].reshape(P.n,8,4,128)
    logits=q@kv[0].transpose(-1,-2)*b.self_attn.scaling
    A=logits.masked_fill(ar(s.W)[None,None,None]>P.p[:,None,None,None],-t.inf).softmax(-1)
    W=b.self_attn.o_proj.weight.T.reshape(32,128,-1);proj=W@P.proj.T
    vec=[];stats=[];mass=[]
    for r in [1,2,0]:
        a=A*(P.reg[:,None,None]==r)
        x=(a@kv[1]).reshape(P.n,32,128)
        vec.append(x);mass.append(a.reshape(P.n,32,-1).sum(2))
        if r:
            y=t.einsum('nhd,hde->nhe',x,proj)
            G=W@W.transpose(-1,-2)
            size=t.einsum('nhd,hde,nhe->nh',x,G,x).clamp_min(0).sqrt()
            stats.append(t.stack((y.norm(dim=2).mean(0),size.mean(0),mass[-1].mean(0))))
    return t.stack(vec,2),t.stack(mass,2),cpu(t.stack(stats))
def select(H):
    chosen=[];out=[]
    for k in range(2):
        score=H[:,k,0].copy()
        for j,h in chosen:score[j,h]=-1
        j,h=map(int,np.unravel_index(score.argmax(),score.shape));chosen.append((j,h))
        x=H[j,k,1];other=next(int(u)for u in np.argsort(abs(x-x[h]))if u!=h)
        out.append([j,h,other])
    return out
def edit(P,b,j,kv,y,events,vec,mass):
    c=len(headarms);prep=[]
    for k,h,other in events:
        w=b.self_attn.o_proj.weight
        def mag(q,u):return (q@w[:,u*128:u*128+128].T).norm(dim=-1,keepdim=True)
        x=vec[:,h,k];norm=mag(x,h);ctrl=vec[:,other,k]
        ctrl=ctrl*(norm/mag(ctrl,other).clamp_min(1e-10))
        check=mag(ctrl,other)
        assert t.allclose(check,norm,atol=.001,rtol=.001)
        prep.append((2+k*2,h,other,x,ctrl))
        P.parts.append((k,cpu(t.cat((mass[:,h],norm,check),1)),cpu(t.stack((x,ctrl),1))))
    for inds in P.q.split(24):
        hooks=[];n=len(inds);idx=inds.repeat(c)
        def ohook(m,args):
            a=args[0].view(c,n,32,128).clone()
            for lab,h,peer,x,z in prep:
                assert (a[0,:,h]-vec[inds,h].sum(1)).abs().max()<.002
                a[lab,:,h]-=x[inds];a[6,:,h]-=x[inds];a[lab+1,:,peer]-=z[inds]
            return (a.reshape_as(args[0]),)
        def zhook(m,args):
            P.z.append(args[0].reshape(c,n,-1)[:,:,P.units].clone())
        if events:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(ohook))
        if j==31:
            def save(lst):
                def f(m,args,out):lst.append(out.reshape(c,n,-1)[:,:,G8].clone())
                return f
            hooks.extend([b.mlp.down_proj.register_forward_pre_hook(zhook),b.mlp.gate_proj.register_forward_hook(save(P.gates)),b.mlp.up_proj.register_forward_hook(save(P.ups))])
        try:y[:,inds]=last(b,y[:,inds].reshape(-1,s.H),tuple(a[idx]for a in kv),P.p[idx]).reshape(c,n,-1)
        finally:
            for h in hooks:h.remove()
def work(d,start,lock=None):
    P=Data(d,start,512);train=lock is None;P.z=[];P.gates=[];P.ups=[]
    frac=lambda j:int(start/2560*99+min(j,36)*99/180)
    inputs=P.get()@P.proj.T
    for j in range(32):
        v=P.get()
        events=[]if train else [(k,h,o)for k,(l,h,o)in enumerate(lock['heads'])if l==j]
        if events and not hasattr(P,'branch'):P.branch=v[None].repeat(len(headarms),1,1)
        with s.layers(j)as(b,):
            kv,data=fwd(b,j,P);u=data['attn']
            vec=mass=None
            if train or events:
                vec,mass,rank=heads(b,v,kv,P)
                if train:P.heads.append(rank)
            if hasattr(P,'branch'):edit(P,b,j,kv,P.branch,events,vec,mass)
            P.track.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if j==31:down=b.mlp.down_proj.weight[:,P.units].clone();pre=v+u
            del kv,vec,mass
        if (j+1)%4==0:s.log(f'rows {start}+512 B{j}',frac(j+1))
    comp=t.stack([inputs]+P.track[:-1],1);rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    gate=data['gate'];up=data['up'];z=data['z']
    err=(comp.sum(1)/rms-t.cat((gate,up),1)).abs().max().item()
    assert err<.01 and t.allclose(t.nn.functional.silu(gate)*up,z[:,P.pick],atol=1e-5,rtol=1e-5),err
    w=s.load('lm_head.weight');y=P.get()
    natural=score(y,w)
    pack=dict(gate=cpu(gate),up=cpu(up),z=cpu(z),proj=cpu(comp),preRMS=cpu(rms),err=err,units=P.units,**{'natural_'+k:a for k,a in natural.items()})
    out=s.out/f'part{start}.npz'
    if train:
        H=np.stack(P.heads)
        np.savez(out,**pack,heads=H)
        lock=dict(heads=select(H),gate=cpu(gate.mean(0)).tolist(),up=cpu(up.mean(0)).tolist(),z=cpu(z[:,P.pick].mean(0)).tolist(),arms=arms,source=sha(out),at=time.strftime('%F %T'))
        write(s.out/'lock.json',lock);s.log('lock '+str(lock['heads']),frac(36))
        return lock
    # Native single-unit effects at the final block: Down writes add before final RMS.
    Z=t.cat(P.z,1);assert (Z[0]-z).abs().max()<.01
    pack['branchZ']=cpu(Z)
    for k,info,xy in P.parts:pack['head'+str(k)]=info;pack['vectors'+str(k)]=xy
    def change(a,ids,alt=0):
        cols=[P.units.index(k)for k in ids]
        return (a[:,cols]-alt)@down[:,cols].T
    results=collections.defaultdict(list)
    def record(a):
        for k,x in score(a,w).items():results[k].append(x)
    for branch in P.branch:record(branch)
    # All readouts use the replayed natural path for the same reference.
    x=P.branch[0];clean=Z[0]
    ctrl=[3359,3024]
    for g in [G8,ctrl,P.g[8],[u for u in P.g[8]if u not in G8],[11873],[1978]]:
        record(x-change(clean,g))
    for u in G8:record(x-2*change(clean,[u]))
    for alt in [t.nn.functional.silu(gpu(lock['gate']))*up,t.nn.functional.silu(gate)*gpu(lock['up'])]:
        record(x-change(clean,G8,alt))
    gateB=t.cat(P.gates,1);upB=t.cat(P.ups,1)
    assert (t.nn.functional.silu(gateB)*upB-Z[:,:,P.pick]).abs().max()<.001
    pack.update(branchGate=cpu(gateB),branchUp=cpu(upB))
    for k in [2,4,6]:
        for alt in [t.nn.functional.silu(gateB[0])*upB[k],t.nn.functional.silu(gateB[k])*upB[0]]:
            record(P.branch[k]-change(Z[k],G8,alt))
        for g in [G8,ctrl,[11873],[1978]]:record(P.branch[k]+change(clean-Z[k],g))
    result={k:np.stack(a,1)for k,a in results.items()}
    assert len(arms)==result['ids'].shape[1] and np.array_equal(result['ids'][:,0],result['ids'][:,1])
    bad=np.flatnonzero(result['ids'][:,0,0]!=natural['ids'][:,0])
    drift=abs(result['option'][:,0]-natural['option']).max()
    assert len(bad)<P.n*.01 and drift<.03,(bad,drift)
    D=(w[sum(s.cols,[])]*s.net.model.norm.weight)@down[:,P.pick]
    np.savez(out,**pack,**result,changed=bad,maxerr=drift,direct=cpu(D))
    s.log(f'rows {start}+512 sealed',frac(36))
def main(d):
    lock=work(d,0)
    for i in range(512,2560,512):work(d,i,lock)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[src/f'p4771_{x}.py'for x in ['panel','run','main']]+[R/k for k in ['rows.json','llama.json','verified.json','protocol.md']]+[ROOT/k for k in read(prior70/'seal.json')if k.endswith('.py')]+[prior70/'main/lock.json',prior70/'final.json',base/'p4770/llama.json']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    else:run(main,'main')
