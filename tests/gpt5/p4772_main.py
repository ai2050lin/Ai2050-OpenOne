"""P4772. Frozen native directions, held rule-by-query permutation and head/cell rescue."""
from p4772_run import *
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
branches=['clean','replay','h23','peer23','h30','peer30','joint','all23','all30','allJoint']
cuts=['h23','h30','joint','all23','all30','allJoint']
arms=branches+['u11873','u1978','pos','posCtl','pair','pairCtl','pairExtra','backPos','backPair','singleCtl']+[a+'_'+b for a in cuts for b in ['neg','pos','pair','ctl']]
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
        self.track=[];self.heads=[];self.parts=[];self.units=list(range(14336)) if start==0 else list(read(s.out/"lock.json")["units"])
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
    W=b.self_attn.o_proj.weight.T.reshape(32,128,-1)
    vec=[];mass=[]
    for r in range(6):
        a=A*(P.reg[:,None,None]==r)
        vec.append((a@kv[1]).reshape(P.n,32,128));mass.append(a.reshape(P.n,32,-1).sum(2))
    V=t.stack(vec,2);full=V.sum(2)
    norm=t.einsum('nhd,hde,nhe->nh',full,W@W.transpose(-1,-2),full).clamp_min(0).sqrt()
    proj=t.einsum('nhrd,hde->nhre',V,W@P.proj.T)
    return full,cpu(t.stack(mass,2)),cpu(proj),cpu(norm)
def discover(pack,D,L,rows):
    sel=np.array([i for i,r in enumerate(rows)if r['frame']=='neutral' and r['domain']!='transport'and r['side']==0])
    z=pack['z']/pack['natural_rms'][:,None]
    groups=[]
    for t0 in types[:3]:
        ii=[i for i in sel if rows[i]['domain']==t0]
        score=z[ii].mean(0)*(D[0]-D[5+types.index(t0)])
        groups.append(score)
    scores=np.array(groups)
    rank=scores.min(0)
    skip=set([11873,1978,3359,3024])
    pos=[int(k)for k in np.argsort(-rank)if k not in skip and rank[k]>0][:8]
    assert len(pos)==8
    e=(pack['z']**2).mean(0)**.5*L
    skip.update(pos);ctrl=[]
    for k in pos:
        p=next(int(h)for h in np.argsort(abs(e-e[k]))if h not in skip and rank[h]<=0)
        skip.add(p);ctrl.append(p)
    hlist=[]
    for layer in [23,30]:
        x=pack['p'+str(layer)].sum(2)[:,:,:1+2][:,:,[0,2]]
        q=np.linalg.norm(x[sel]-x[sel+1],axis=2).mean(0)
        h=13 if layer==23 else int(q.argmax())
        m=pack['norm'+str(layer)].mean(0)
        peer=next(int(u)for u in np.argsort(abs(m-m[h]))if h!=u)
        hlist.append([layer,h,peer])
        pack['rank'+str(layer)]=q
    pack.update(country=scores,norms=e)
    return dict(heads=hlist,pos=pos,ctrl=ctrl,units=G8+pos+ctrl+[3359,3024],arms=arms)
def step_end(b,layer,kv,P,lock,ref):
    c=len(branches)
    for inds in P.q.split(12):
        hooks=[];n=len(inds);idx=inds.repeat(c)
        def ohook(mod,args):
            a=args[0].view(c,n,32,128).clone()
            _,h,peer=lock['heads'][int(layer==30)]
            assert (a[0]-ref[inds]).abs().max()<.002
            def norm(v,k):return (v@mod.weight[:,k*128:(k+1)*128].T).norm(dim=-1,keepdim=True)
            src=norm(a[0,:,h],h);other=a[0,:,peer]*src/norm(a[0,:,peer],peer).clamp_min(1e-10)
            assert t.allclose(norm(other,peer),src,atol=.001,rtol=.001)
            target,match,whole=(2,3,7)if layer==23 else(4,5,8)
            a[target,:,h]=0;a[match,:,peer]-=other;a[6,:,h]=0
            a[whole]=0;a[9]=0
            return (a.reshape_as(args[0]),)
        if layer in [23,30]:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(ohook))
        if layer==31:
            def track(key):
                def f(m,args,out):P.buff[key].append(out.reshape(c,n,-1)[:,:,P.units].clone())
                return f
            def take(mod,args):P.buff['z'].append(args[0].reshape(c,n,-1)[:,:,P.units].clone())
            hooks.extend([b.mlp.down_proj.register_forward_pre_hook(take),b.mlp.gate_proj.register_forward_hook(track('gate')),b.mlp.up_proj.register_forward_hook(track('up'))])
        try:P.last[:,inds]=last(b,P.last[:,inds].reshape(-1,s.H),tuple(a[idx]for a in kv),P.p[idx]).reshape(c,n,-1)
        finally:
            for h in hooks:h.remove()
def work(d,start,lock):
    P=Data(d,start,640);P.buff=collections.defaultdict(list)
    pack={};track=[P.get()@P.proj.T];progress=lambda j:int((start/640*36+j)*99/180)
    for j in range(32):
        v=P.get()
        if j==23 and lock:P.last=v[None].repeat(len(branches),1,1)
        with s.layers(j)as(b,):
            kv,data=fwd(b,j,P);u=data['attn'];ref=None
            if j in [23,30]:
                ref,mass,proj,norm=heads(b,v,kv,P)
                pack['p'+str(j)]=proj;pack['mass'+str(j)]=mass;pack['norm'+str(j)]=norm
            if j>=23 and lock:step_end(b,j,kv,P,lock,ref)
            track.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if j==31:down=b.mlp.down_proj.weight[:,P.units].clone();pre=v+u
            del kv,ref
        if j%4==3:s.log(f'{start}+640 B{j}',progress(j+1))
    comp=t.stack(track[:-1],1);rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    err=(comp.sum(1)/rms-t.cat((data['gate'],data['up']),1)).abs().max().item()
    assert err<.001,err
    w=s.load('lm_head.weight')
    D=(w[sum(s.cols,[])]*s.net.model.norm.weight)@down
    natural=score(P.get(),w)
    pack.update(z=cpu(data['z']),gate=cpu(data['gate']),up=cpu(data['up']),proj=cpu(comp),preRMS=cpu(rms),err=err,direct=cpu(D),units=P.units,**{'natural_'+k:x for k,x in natural.items()})
    out=s.out/f'part{start}.npz'
    if not lock:
        lock=discover(pack,cpu(D),cpu(down.norm(dim=0)),P.rows)
        np.savez(out,**pack)
        lock.update(source=sha(out),when=time.strftime('%F %T'));write(s.out/'lock.json',lock)
        s.log('freeze '+str(lock['heads'])+' '+str(lock['pos']),progress(36))
        return lock
    Z,G,U=[t.cat(P.buff[k],1)for k in ['z','gate','up']]
    assert (Z[0]-data['z']).abs().max()<.001 and (t.nn.functional.silu(G)*U-Z).abs().max()<.001
    pack.update(branchZ=cpu(Z),branchGate=cpu(G),branchUp=cpu(U))
    results=collections.defaultdict(list)
    def record(a):
        for k,v in score(a,w).items():results[k].append(v)
    for a in P.last:record(a)
    def write_z(z,ids):
        h=[P.units.index(u)for u in ids]
        return z[:,h]@down[:,h].T
    pos=lock['pos'];control=lock['ctrl'];neg=[11873];pair=neg+pos;ctl=[3359]+control
    for group in [neg,[1978],pos,control,pair,ctl,pair+[1978,3024],[11873,1978,3024],[1978,3024],[3359]]:
        record(P.last[0]-write_z(Z[0],group))
    for label in cuts:
        k=branches.index(label)
        for group in [neg,pos,pair,ctl]:record(P.last[k]+write_z(Z[0]-Z[k],group))
    result={k:np.stack(x,1)for k,x in results.items()}
    assert len(arms)==result['ids'].shape[1] and np.array_equal(result['ids'][:,0],result['ids'][:,1])
    bad=np.flatnonzero(result['ids'][:,0,0]!=natural['ids'][:,0])
    drift=abs(result['option'][:,0]-natural['option']).max()
    assert len(bad)<P.n*.01 and drift<.03,(bad,drift)
    np.savez(out,**pack,**result,changed=bad,maxerr=drift)
    s.log(f'{start}+640 verified',progress(36))
def main(d):
    lock=work(d,0,None)
    for i in range(640,3200,640):work(d,i,lock)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[src/f'p4772_{x}.py'for x in ['panel','run','main']]+[R/k for k in ['rows.json','llama.json','verified.json','protocol.md']]+[ROOT/k for k in read(prior71/'seal.json')if k.endswith('.py')]+[prior71/'final.json',base/'p4771/llama.json']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    else:run(main,'main')
