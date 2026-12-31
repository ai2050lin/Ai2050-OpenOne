"""Native last-token replay. Q, scene K/V and query-suffix K/V interventions."""
import p4772_main as lib,p4772_run as runtime
from p4772_main import s,t,ar,gpu,cpu,last,score,fwd,apply_rotary_pos_emb
from p4775_panel import *
lib.R=runtime.R=R;lib.G8=anchor
M=R/'main'
ops=['cut','peer','q','k','v','kv','qkv','suffix','qSuffix','sceneOff','otherQ','wrongQ']
arms=['clean','replay']+[str(l)+op for l in [21,28] for op in ops]+['joint','restore28','restoreQ28','jointPeer','state','cache','both','transfer','wrong','restore21cache','restore28cache','restoreBothCache','block21']
N=len(arms);j=arms.index
def query(b,v,p):
    q=b.self_attn.q_proj(b.input_layernorm(v)).view(len(p),32,1,128)
    co,si=[a[0,p,None,:]for a in s.rot]
    return apply_rotary_pos_emb(q,q,co,si)[0].squeeze(2)
def readout(b,q,kv,p,reg):
    logits=q.view(len(p),8,4,128)@kv[0].transpose(-1,-2)*b.self_attn.scaling
    A=logits.masked_fill(ar(s.W)[None,None,None]>p[:,None,None,None],-t.inf).softmax(-1)
    W=b.self_attn.o_proj.weight.T.reshape(32,128,-1)
    y=(A@kv[1]).reshape(len(p),32,128)
    mass=t.stack([(A*(reg[:,None,None]==r)).sum(-1).reshape(len(p),32)for r in range(6)],-1)
    mag=t.einsum('nhd,hde,nhe->nh',y,W@W.transpose(-1,-2),y).clamp_min(0).sqrt()
    return y,mass,mag
def intervene(b,l,v,kv,D,pack,F):
    p=D.p;r=D.reg;a=D.q
    q=query(b,v,p)
    y,mass,mag=readout(b,q,kv,p,r)
    pre=str(l)
    for key,x in [('mass',mass),('norm',mag),('project',t.einsum('nhd,hde->nhe',y,b.self_attn.o_proj.weight.T.reshape(32,128,-1)@D.proj.T))]:
        pack[pre+key]=cpu(x)
    if F is None:return
    h,peer=F['heads'][pre];g=h//4
    K,V=(x[:,g]for x in kv);Q=q[:,h]
    scene=((r==2)|(r==3));suf=(ar(s.W)[None]>=p[:,None]-3)&(ar(s.W)[None]<p[:,None])
    flip=a^1;swap=(a//48)*48+(a%48+24)%48
    # Matched vs opposite selection via an alternative form, identical scenes.
    # plain and trap use their own opposite when no identical-prefix alternative exists (excluded from transfer).
    other=t.where(a%12<8,a//12*12+gpu([6,7,4,5,2,3,0,1,8,9,10,11])[a%12],a)
    assert (p==p[swap]).all() and (p==p[other]).all() and (scene==scene[swap]).all()
    assert (K-K[flip]).masked_select(scene[:,:,None]).abs().max()<.001
    def att(u,k,w,drop=False):
        z=(u[:,None]@k.transpose(-1,-2))*b.self_attn.scaling
        z=z.masked_fill(ar(s.W)[None,None,:]>p[:,None,None],-t.inf).softmax(-1)
        return ((z*(~scene[:,None])if drop else z)@w)[:,0]
    assert (att(Q,K,V)-y[:,h]).abs().max()<.001
    out={}
    for mask,idx,choices in [(scene,swap,['k','v','kv','qkv']),(suf,flip,['suffix','qSuffix'])]:
        kk,vv=[t.where(mask[:,:,None],x[idx],x)for x in (K,V)]
        for key in choices:out[key]=att(Q[flip] if key.startswith('q')else Q, K if key=='v'else kk,V if key=='k'else vv)
    for key,idx in [('q',flip),('otherQ',other),('wrongQ',other^1)]:out[key]=att(Q[idx],K,V)
    out['sceneOff']=att(Q,K,V,True)
    scale=mag[:,h,None]/mag[:,peer,None].clamp_min(1.e-9)
    ctrl=y[:,peer]*scale
    assert t.allclose((ctrl@b.self_attn.o_proj.weight[:,peer*128:(peer+1)*128].T).norm(dim=-1),mag[:,h],atol=.001,rtol=.001)
    assert t.allclose(ctrl@b.self_attn.o_proj.weight[:,peer*128:(peer+1)*128].T,
                      (y[:,peer]@b.self_attn.o_proj.weight[:,peer*128:(peer+1)*128].T)*scale,rtol=.001,atol=.001)
    pack[pre+'Q']=cpu(Q);pack[pre+'branches']=cpu(t.stack([y[:,h]]+[out[z] for z in ops[2:]],1))
    pack[pre+'matched']=cpu(ctrl.norm(dim=-1))
    return y,h,peer,ctrl,out,Q
def branch(b,l,kv,D,extras,pack):
    for ids in D.q.split(8):
        m=len(ids);ii=ids.repeat(N);hooks=[]
        kvs=[]
        for x in kv:
            z=x[ii].view(N,m,8,s.W,128)
            for name,idx in [('cache',ids^1),('both',ids^1),('transfer',D.alt[ids]),('wrong',D.alt[ids]^1)]:
                z[j(name)]=x[idx]
            for key,keep in [('restore21cache',[21]),('restore28cache',[28]),('restoreBothCache',[21,28])]:
                if l not in keep:z[j(key)]=x[ids^1]
            kvs.append(z.flatten(0,1))
        if extras:
            y,h,peer,ctrl,out,Q=extras
            def change(mod,args):
                a=args[0].reshape(N,m,32,128).clone()
                assert (a[0]-y[ids]).abs().max()<.002
                for op in ops[2:]:a[j(str(l)+op),:,h]=out[op][ids]
                for k in [str(l)+'cut','joint']+(['restore28','restoreQ28']if l==21 else []):a[j(k),:,h]=0
                for k in [str(l)+'peer','jointPeer']:a[j(k),:,peer]-=ctrl[ids]
                if l==21:a[j('block21')]=0
                if l==28:
                    # Incoming states for 21cut, restore28 and restoreQ28 are identical.
                    a[j('restore28'),:,h]=y[ids,h]
                    D.edge.append(a[[0,j('21cut'),j('restoreQ28')],:,h].clone())
                return (a.reshape_as(args[0]),)
            def replaceQ(mod,args,z):
                a=z.reshape(N,m,32,128).clone()
                D.qedge.append(a[[0,j('21cut')],:,h].clone())
                a[j('restoreQ28'),:,h]=a[0,:,h]
                return a.reshape_as(z)
            if l==28:hooks.append(b.self_attn.q_proj.register_forward_hook(replaceQ))
            hooks.append(b.self_attn.o_proj.register_forward_pre_hook(change))
        if l==31:
            def save(key,inp=False):
                def fn(mod,args,z):
                    a=args[0] if inp else z
                    D.buff[key].append(a.view(N,m,-1)[:,:,anchor].clone())
                return fn
            hooks.extend([b.mlp.gate_proj.register_forward_hook(save('gate')),b.mlp.up_proj.register_forward_hook(save('up')),b.mlp.down_proj.register_forward_hook(save('z',True))])
        try:D.last[:,ids]=last(b,D.last[:,ids].flatten(0,1),tuple(kvs),D.p[ii]).reshape(N,m,-1)
        finally:
            for hook in hooks:hook.remove()
def work(doc,start,n,F):
    check_write(R,6<<30);D=lib.Data(doc,start,n);D.units=anchor
    D.buff=collections.defaultdict(list);D.qedge=[];D.edge=[];a=D.q
    D.alt=a//12*12+gpu([6,7,4,5,2,3,0,1,8,9,10,11])[a%12]
    pack={};trace=[D.get()@D.proj.T]
    def log(l):return min(99,int(100*(start+n*l/34)/len(doc['seq'])))
    for l in range(32):
        v=D.get()
        if F and l==21:
            D.last=v[None].repeat(N,1,1)
            for k in ['state','both']:D.last[j(k)]=v[a^1]
        with s.layers(l)as(b,):
            kv,info=fwd(b,l,D);att=info['attn']
            ex=intervene(b,l,v,kv,D,pack,F)if l in [21,28]else None
            if F and l>=21:branch(b,l,kv,D,ex,pack)
            trace.extend([att@D.proj.T,(D.get()-v-att)@D.proj.T])
            if l==31:pre=v+att
            del kv,ex
        if l%4==3:s.log(f'{start}+{n} B{l}',log(l+1))
    rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    proj=t.stack(trace[:-1],1)/rms[:,:,None]
    assert (proj.sum(1)-t.cat([info['gate'],info['up']],1)).abs().max()<.001
    w=s.load('lm_head.weight');ref=score(D.get(),w)
    pack.update(trace=cpu(proj),naturalZ=cpu(info['z']),preRMS=cpu(rms),**{'orig_'+k:x for k,x in ref.items()})
    path=M/f'part{start}.npz'
    if F is None:
        np.savez(path,**pack)
        return pack
    pack.update(edge=cpu(t.cat(D.edge,1)),qedge=cpu(t.cat(D.qedge,1)))
    for k,x in D.buff.items():pack[k]=cpu(t.cat(x,1))
    assert np.max(abs(pack['z'][0]-pack['naturalZ']))<.001
    bu=collections.defaultdict(list)
    for x in D.last:
        for k,z in score(x,w).items():bu[k].append(z)
    pack.update({k:np.stack(z,1)for k,z in bu.items()})
    assert np.array_equal(pack['ids'][:,0],pack['ids'][:,1])
    pack['drift']=abs(pack['option'][:,0]-ref['option']).max()
    pack['opposite']=abs(pack['option'][:,j('both')]-pack['option'][np.arange(n)^1,0]).max()
    assert pack['drift']<.03 and pack['opposite']<.03
    assert (pack['ids'][:,0,0]==ref['ids'][:,0]).all()
    np.savez(path,**pack);s.log(f'{start}+{n} verified',log(34))
def main(doc):
    ps=[work(doc,i,384,None)for i in [0,384]]
    mass,mag=[np.concatenate([p['21'+k]for p in ps])for k in ['mass','norm']]
    ix=np.arange(768);ix=ix[ix%12<8]
    strength=((mass[ix,:,2]-mass[ix,:,3])*(1-2*(ix%2))[:,None]).mean(0)
    h=int(strength.argmax());amp=mag[ix].mean(0);peer=next(int(i)for i in np.argsort(abs(amp-amp[h]))if i!=h)
    F=dict(arms=arms,heads={'21':[h,peer],'28':[0,20]},strength=strength.tolist(),time=time.strftime('%F %T'),discovery=[sha(M/f'part{i}.npz')for i in [0,384]])
    write(M/'lock.json',F);s.log(f'frozen {h} vs {peer}',14)
    for i in range(768,len(doc['seq']),384):work(doc,i,384,F)
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[src/f'p4775_{k}.py'for k in ['main','panel']]+[R/k for k in ['rows.json','llama.json','protocol.md','verified.json']]+[ROOT/k for k in read(old/'seal.json')if k.endswith('.py')]+[old/'final.json',base/'p4774/llama.json']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in fs})
    else:runtime.run(main,'main')
