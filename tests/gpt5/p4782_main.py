"""P4782. Factorial topic, spelling and mapping at named native edges."""
from p4782_panel import *
from p4776_main import Data,lib,s,t,score,runtime,record_layer,ar,cpu,last
from p4772_main import apply_rotary_pos_emb
runtime.R=lib.R=R;lib.G8=anchor
A={k:{}for k in ['clean','replay','rule','topic','both','role','family','ruleRot','topicRot','off','offRot','restore','fix','peer','opposite']}
for k in ['rule','topic']:
    for x in ['E','A0','M0','A8','M8','scale']:A[k+x]={}
for k in ['erase','cross','sameOutput','lock','wrong','otherRule','dynRot']:
    for name,mask in [('24',1),('27',2),('pair',3)]:
        if k in ['sameOutput','wrong','otherRule','dynRot']and mask!=3:continue
        A[k+name]=dict(action=k,bits=mask)
arms=list(A);N=len(A);j=arms.index

def start_trace(d,vec):
    d.cue=t.where(d.reg==4)[1].reshape(d.n,9)
    d.V=s.load('model.layers.15.self_attn.v_proj.weight')[256:384]*s.load('model.layers.15.input_layernorm.weight')
    d.axis=d.V.T@(vec@s.load('model.layers.15.self_attn.o_proj.weight')[:,1024:1152])
    d.adds=[d.x[d.q[:,None],d.cue]@d.V.T];d.heads=[]
def trace(b,d,l):
    orig=[];mlp=[];hh=[]
    # exact additive branch decomposition at the nine question positions
    coeff=(d.axis@b.self_attn.o_proj.weight).reshape(32,128)
    def capture(mod,args,out):
        start=sum(len(z) for z in orig);idx=(ar(len(out))[:,None],d.cue[start:start+len(out)])
        hh.append((args[0][idx].reshape(len(out),9,32,128)*coeff).sum(-1))
        orig.append(out[idx]@d.V.T)
    def after(mod,args,out):
        start=sum(len(z) for z in mlp)
        mlp.append(out[ar(len(out))[:,None],d.cue[start:start+len(out)]]@d.V.T)
    h=b.self_attn.o_proj.register_forward_hook(capture);u=b.mlp.down_proj.register_forward_hook(after)
    try:ret=record_layer(b,l,d)
    finally:h.remove();u.remove()
    d.adds.extend([t.cat(orig),t.cat(mlp)]);d.heads.append(t.cat(hh))
    return ret
def save_trace(d,kv,pack):
    d.adds=t.stack(d.adds,1);d.h=t.stack(d.heads,1)
    v=kv[1][d.q[:,None],2,d.cue]
    err=(d.adds.sum(1)*d.inv-v).abs().max()
    assert err<.001,err
    pack.update(adds=cpu(d.adds),inv=cpu(d.inv),cueV=cpu(v),heads=cpu(d.h),verr=cpu(err.reshape(1)))
def measure(b,l,d,kv,buf,pack,vec):
    hist=collections.defaultdict(list)
    heads={15:[8],17:[24,27]}.get(l,[])
    if l==18:
        W=b.mlp.down_proj.weight
        ratio=W[:,10857].norm()/W[:,2496].norm();pack['ratio']=cpu(ratio.reshape(1))
        pack['origZ']=cpu(buf['M'][:,10857])
    for ids in d.q.split(16):
        ii=ids.repeat(N);n=len(ids);handles=[];pre={}
        def watch(k):
            def hook(mod,args,y):pre[k]=y
            return hook
        def route(mod,args):
            v=args[0].reshape(N,n,32,128).clone()
            p=d.p[ii];batch=ar(len(ii))
            Q=pre['q'].view(-1,32,1,128);K=pre['k'].view(-1,8,1,128)
            co,si=[r[0,p,None,:]for r in s.rot]
            Q,K=apply_rotary_pos_emb(Q,K,co,si)
            V=pre['v'].view(-1,8,128)
            for h in heads:
                tag=str(h);W=b.self_attn.o_proj.weight[:,128*h:128*(h+1)]
                gram=W.T@W;axis=vec@W
                def norm(w):return ((w@gram)*w).sum(-1,keepdim=True).clamp_min(0).sqrt()
                def rot(w):
                    z=w.roll(37,-1)
                    y=z*norm(w)/norm(z).clamp_min(1e-12)
                    hist['amp'+tag].append(t.cat([norm(w),norm(y)],-1)[None])
                    return y
                key,value=[x[ii,h//4]for x in kv]
                key[batch,p]=K[:,h//4,0];value[batch,p]=V[:,h//4]
                raw=Q[:,h]@key.transpose(1,2)*b.self_attn.scaling
                att=raw.masked_fill(ar(s.W)[None,None,:]>p[:,None,None],-t.inf).softmax(-1)
                reg=(d.reg[ii]==(4 if l==15 else 6))[:,None,:]
                z=v[:,:,h].clone()
                rec=(att@value).reshape(N,n,128)
                term=((att*reg)@value).reshape(N,n,128)
                mass=(att*reg).sum(-1).reshape(N,n)
                hist['replay'+tag].append((rec-z).abs().amax(-1))
                hist['term'+tag].append(term);hist['mass'+tag].append(mass)
                hist['axis'+tag].append(term@axis)
                a=z.clone();a[1]=rec[1];r=ar(n)
                if l==15:
                    base=z[0]-term[0]
                    attention=att[:n,0].gather(1,d.cue[ids])
                    hist['cueAtt'].append(attention[None])
                    def wsum(v):return (attention[:,None,:]@v).squeeze(1)
                    vals=value[:n][r[:,None],d.cue[ids]]
                    for key0,bit in [('rule',2),('topic',1),('both',3),('role',8),('family',4)]:
                        donor=ids^bit;rr=r^bit
                        add=wsum(vals[rr]-vals)
                        a[j(key0)]=z[0]+add
                        if bit>2:continue
                        a[j(key0+'Rot')]=z[0]+rot(add)
                        # Compare matched residual updates at fixed receiver RMS, then donor scale
                        diff=(d.adds[donor]-d.adds[ids])*d.inv[ids,None]
                        for nm,x in [('E',diff[:,0]),('A0',diff[:,1:17:2].sum(1)),('M0',diff[:,2:17:2].sum(1)),
                            ('A8',diff[:,17::2].sum(1)),('M8',diff[:,18::2].sum(1)),
                            ('scale',d.adds[donor].sum(1)*(d.inv[donor]-d.inv[ids]))]:
                            a[j(key0+nm)]=z[0]+wsum(x)
                    a[j('offRot')]=z[0]-rot(term[0])
                    a[j('restore')]=base+term[0]
                    for y,w in enumerate(arms):
                        if w in ['off','fix','opposite','peer'] or A[w].get('action') in ['lock','wrong','otherRule','dynRot']:a[y]=base
                else:
                    alt=rot(term[0]-term[j('off')])
                    for y,w in enumerate(arms):
                        op=A[w].get('action')
                        if not (A[w].get('bits',0)&(1 if h==24 else 2)):continue
                        a[y]-=term[y]
                        if op=='lock':a[y]+=term[0]
                        if op in ['cross','otherRule']:a[y]+=term[0,r^2]
                        if op=='sameOutput':a[y]+=term[0,r^3]
                        if op=='wrong':a[y]+=term[0,r^1]
                        if op=='dynRot':a[y]+=term[y]+alt
                v[:,:,h]=a
                hist['act'+tag].append(a)
            return (v.reshape_as(args[0]),)
        def intervene(mod,args):
            x=args[0].reshape(N,n,-1).clone()
            u=pre['up'].reshape(N,n,-1)[:,:,10857];g=pre['gate'].reshape(N,n,-1)[:,:,10857]
            z=x[:,:,10857].clone();orig=buf['M'][ids,10857]
            hist['gate'].append(g.clone());hist['up'].append(u.clone());hist['before'].append(z)
            x[j('fix'),:,10857]=orig
            x[j('opposite'),:,10857]=buf['M'][ids^1,10857]
            peer=x[j('peer'),:,2496]
            add=t.where(buf['M'][ids,2496]>=peer,1.,-1.)*(orig-z[j('peer')]).abs()*ratio
            peer+=add;hist['peer'].append(add[None])
            hist['applied'].append(x[:,:,10857].clone())
            return (x.reshape_as(args[0]),)
        if heads:
            for k in 'qkv':handles.append(getattr(b.self_attn,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.self_attn.o_proj.register_forward_pre_hook(route))
        if l==18:
            for k in ['gate','up']:handles.append(getattr(b.mlp,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.mlp.down_proj.register_forward_pre_hook(intervene))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(v[ii]for v in kv),d.p[ii]).reshape(N,n,-1)
        finally:
            for h in handles:h.remove()
    for k,z in hist.items():pack[k]=cpu(t.cat(z,1))
    if heads:
        for h in heads:
            assert pack['replay'+str(h)].max()<.001,(l,h,pack['replay'+str(h)].max())
            norm=pack['amp'+str(h)];assert np.allclose(norm[:,:,0],norm[:,:,1],rtol=.001,atol=.001)
def run(doc):
    write(M/'arms.json',A);n=256
    for start in range(0,len(doc['seq']),n):
        check_write(R,4<<30);d=Data(doc,start,n);d.units=anchor;pack={}
        vec=s.load('model.layers.18.mlp.up_proj.weight',t.tensor([10857]))[0]*s.load('model.layers.18.post_attention_layernorm.weight')
        start_trace(d,vec)
        for l in range(32):
            if l==15:d.last=d.get()[None].repeat(N,1,1)
            with s.layers(l)as(b,):
                if l==15:d.inv=t.rsqrt(d.x[d.q[:,None],d.cue].square().mean(-1,keepdim=True)+b.input_layernorm.variance_epsilon)
                kv,info,buf=trace(b,d,l) if l<15 else record_layer(b,l,d)
                if l==15:save_trace(d,kv,pack)
                if l>=15:measure(b,l,d,kv,buf,pack,vec)
                del kv,buf
            if l%4==3:s.log(f'{start}+{n} B{l}',int(100*(start+n*(l+1)/34)/len(doc['seq'])))
        t.cuda.empty_cache()
        w=s.load('lm_head.weight');ref=score(d.get(),w);out=[score(y,w)for y in d.last];del w
        for k in ref:
            pack['orig_'+k]=ref[k]
            pack[k]=np.stack([z[k]for z in out],1)
        assert abs(pack['option'][:,:2]-ref['option'][:,None]).max()<.03
        assert abs(pack['before']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
        assert abs(pack['origZ']-pack['before'][0]).max()<.002
        bad=np.where((pack['ids'][:,:2,0]!=ref['ids'][:,0,None]).any(1))[0]
        pack['bad']=bad
        np.savez(M/f'part{start}.npz',**pack)
        del d,pack,out
        t.cuda.empty_cache()
        s.log(f'batch {start+n} verified, quarantine {start+bad}',int(100*(start+n)/len(doc['seq'])))
if __name__=='__main__':runtime.run(run,'main')
