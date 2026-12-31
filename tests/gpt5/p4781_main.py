"""Frozen last query factorial at B15. Clamp or remove B17 demo contributions downstream."""
from p4781_panel import *
from p4776_main import Data,lib,s,t,score,runtime,record_layer,ar,cpu,last
from p4772_main import apply_rotary_pos_emb
runtime.R=lib.R=R;lib.G8=anchor
A={'clean':{},'replay':{}}
for mask in range(16):A[f'h{mask}']=dict(mask=mask)
for k in ['fullH','fullF','altQ','altK','altV','altC','altAll','wrong','rotH','off','rotOff','rescue8','fix','opposite','peer']:A[k]={}
for op in ['drop','cut','lock','restore','wrongDemo','rotDemo']:
    for tag,bits in [('24',1),('27',2),('both',3)]:
        A[op+tag]=dict(action=op,bits=bits)
arms=list(A);N=len(A);j=arms.index
def measure(b,l,d,kv,buf,pack,vec):
    hist=collections.defaultdict(list)
    heads={15:[8],17:[24,27]}.get(l,[])
    if l==18:
        W=b.mlp.down_proj.weight
        ratio=W[:,10857].norm()/W[:,2496].norm();pack['ratio']=cpu(ratio.reshape(1))
        pack['origZ']=cpu(buf['M'][:,10857])
    for ids in d.q.split(8):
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
                    q=Q[:n,h];k=key[:n];u=value[:n];flag=reg[:n]
                    h0=r^d.jump;other=r^2 if d.jump==4 else r
                    valid=ar(s.W)[None,None,:]<=p[:n,None,None]
                    # Low four bits independently replace Q, cue K, cue V and noncue K.
                    masks=list(range(16))+[1,2,4,8,15]
                    bits=t.tensor(masks,device='cuda')[:,None]
                    donor=t.stack([h0]*16+[other]*5)
                    qq,kk,vv,cc=[t.where(bits&b!=0,donor,r[None])for b in (1,2,4,8)]
                    keys=t.where(flag.transpose(1,2),k[kk],k[cc])
                    raw2=(q[qq]@keys.transpose(-2,-1))*b.self_attn.scaling
                    raw2=raw2.masked_fill(~valid,-t.inf)
                    beta=raw2.softmax(-1)
                    cue=((beta*flag)@u[vv]).squeeze(-2)
                    hist['mix'].append(cue)
                    hist['share'].append((beta*flag).sum(-1).squeeze(-1))
                    hist['logs'].append(t.stack([raw2.masked_fill(~f,-t.inf).logsumexp(-1).squeeze(-1)for f in [flag,~flag]],-1))
                    hist['neg'].append(t.stack([(k[other]-k).masked_fill(~flag.transpose(1,2),0).abs().amax((1,2)),
                        (u[other]-u).masked_fill(~flag.transpose(1,2),0).abs().amax((1,2))],-1)[None])
                    base=z[0]-term[0]
                    a[2:18]=base+cue[:16]
                    for y,w in enumerate(['altQ','altK','altV','altC','altAll']):a[j(w)]=base+cue[16+y]
                    a[j('fullH')]=z[0,h0];a[j('fullF')]=z[0,other]
                    a[j('wrong')]=base+term[0,r^1]
                    a[j('rotH')]=z[0]+rot(cue[15]-cue[0])
                    a[j('rotOff')]=z[0]-rot(term[0])
                    for y,w in enumerate(arms):
                        if w in ['off','fix','opposite','peer'] or A[w].get('action') in ['cut','lock','restore','wrongDemo','rotDemo']:a[y]=base
                    a[j('rescue8')]=base+term[0]
                else:
                    alt=rot(term[j('off')])
                    for y,w in enumerate(arms):
                        op=A[w].get('action')
                        if not (A[w].get('bits',0)&(1 if h==24 else 2)):continue
                        a[y]-=term[y]
                        if op=='lock':a[y]+=term[0]
                        if op=='restore':a[y]+=term[j('off')]
                        if op=='wrongDemo':a[y]+=term[0,r^1]
                        if op=='rotDemo':a[y]+=term[y]-alt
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
        check_write(R,4<<30);d=Data(doc,start,n);d.units=anchor;d.jump=4 if start<512 else 2;pack={}
        vec=s.load('model.layers.18.mlp.up_proj.weight',t.tensor([10857]))[0]*s.load('model.layers.18.post_attention_layernorm.weight')
        for l in range(32):
            if l==15:d.last=d.get()[None].repeat(N,1,1)
            with s.layers(l)as(b,):
                kv,info,buf=record_layer(b,l,d)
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
