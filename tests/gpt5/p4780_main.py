"""P4780. Trace real QK by region at three query heads. Intervene before O and Down."""
from p4780_panel import *
from p4776_main import Data,lib,s,t,score,runtime,record_layer,ar,cpu,last
from p4772_main import apply_rotary_pos_emb
runtime.R=lib.R=R;lib.G8=anchor
A={'clean':{},'replay':dict(replay=True)}
for label,parts in [('H',[1]),('D',[2]),('F',[3]),('all',[1,2,3]),('cue',[4]),('quote',[5]),('out',[6]),('suffix',[7])]:
    A[label]=dict(bits=7,parts=parts)
    if label in ['H','D','F','all','cue']:
        A[label+'Equal']=dict(bits=7,parts=parts,equal=True)
        for h,b in [(8,1),(24,2),(27,4)]:A[label+str(h)]=dict(bits=b,parts=parts)
    if label in ['H','D','F','all']:
        A[label+'Drop']=dict(bits=7,parts=parts,drop=True)
for h,b in [(8,6),(24,5),(27,3)]:A['keep'+str(h)]=dict(bits=b,parts=[1,2,3])
for f in ['G','U','GU','peer','opposite']:A['fix'+f]=dict(bits=7,parts=[1,2,3],fix=f)
for b in [1,2,4,7]:A['head'+str(b)]=dict(bits=b,parts=list(range(8)))
A['headGU']=dict(bits=7,parts=list(range(8)),fix='GU')
arms=list(A);N=len(A);j=arms.index
def measure(b,l,d,kv,buf,pack,vec):
    hist=collections.defaultdict(list)
    heads={15:[(8,1)],17:[(24,2),(27,4)]}.get(l,[])
    if heads:
        conf=list(A.values())
        equal=t.tensor([v.get('equal',False)for v in conf],device='cuda')[:,None,None]
        drop=t.tensor([v.get('drop',False)for v in conf],device='cuda')[:,None,None]
        params={}
        for h,bit in heads:
            weight=b.self_attn.o_proj.weight[:,128*h:128*(h+1)]
            use=t.tensor([[float(bool(v.get('bits',0)&bit)and k in v.get('parts',[]))for k in range(8)]for v in conf],device='cuda')
            params[h]=(use,weight.T@weight,vec@weight)
    if l==18:
        W=b.mlp.down_proj.weight
        ratio=W[:,10857].norm()/W[:,2496].norm();pack['ratio']=cpu(ratio.reshape(1))
        pack['origZ']=cpu(buf['M'][:,10857])
    for ids in d.q.split(4):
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
            flags=t.nn.functional.one_hot(d.reg[ii].long(),8).float().transpose(1,2)
            for h,bit in heads:
                use,gram,vecO=params[h];tag=str(h)
                key,value=[x[ii,h//4] for x in kv]
                key[batch,p]=K[:,h//4,0];value[batch,p]=V[:,h//4]
                raw=Q[:,h]@key.transpose(1,2)*b.self_attn.scaling
                att=raw.masked_fill(ar(s.W)[None,None,:]>p[:,None,None],-t.inf).softmax(-1)
                grouped=att*flags
                masses=grouped.sum(-1).reshape(N,n,8)
                terms=(grouped@value).reshape(N,n,8,128)
                z=v[:,:,h].clone()
                rec=terms.sum(2)
                hist['replay'+tag].append((rec-z).abs().amax(-1))
                hist['mass'+tag].append(masses)
                hist['project'+tag].append(terms@vecO)
                hist['term'+tag].append(terms[:1].clone())
                hist['attention'+tag].append(att.reshape(N,n,-1)[:1].clone())
                cut=(use[:,None,:,None]*terms).sum(2)
                m=(use[:,None,:]*masses).sum(2,keepdim=True)
                def norm(w):return ((w@gram)*w).sum(-1,keepdim=True).clamp_min(0).sqrt()
                alt=cut.roll(37,-1)
                amp=norm(cut)
                alt=alt*amp/norm(alt).clamp_min(1e-12)
                hist['amp'+tag].append(t.cat([amp,norm(alt)],-1))
                moved=t.where(drop,(z-cut)/(1-m).clamp_min(1e-8),z-t.where(equal,alt,cut))
                moved[j('replay')]=rec[j('replay')]
                v[:,:,h]=moved
                hist['applied'+tag].append(moved@vecO)
            return (v.reshape_as(args[0]),)
        def intervene(mod,args):
            x=args[0].reshape(N,n,-1).clone()
            u=pre['up'].reshape(N,n,-1)[:,:,10857];g=pre['gate'].reshape(N,n,-1)[:,:,10857]
            z=x[:,:,10857].clone();orig=buf['M'][ids,10857]
            hist['gate'].append(g.clone());hist['up'].append(u.clone());hist['before'].append(z)
            x[j('fixG'),:,10857]=t.nn.functional.silu(g[0])*u[j('fixG')]
            x[j('fixU'),:,10857]=t.nn.functional.silu(g[j('fixU')])*u[0]
            for k in ['fixGU','headGU']:x[j(k),:,10857]=orig
            x[j('fixopposite'),:,10857]=buf['M'][ids^1,10857]
            peer=x[j('fixpeer'),:,2496]
            add=t.where(buf['M'][ids,2496]>=peer,1.,-1.)*(orig-z[j('fixpeer')]).abs()*ratio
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
        for h,_ in heads:
            assert pack['replay'+str(h)].max()<.001,(l,h,pack['replay'+str(h)].max())
            norm=pack['amp'+str(h)];assert np.allclose(norm[:,:,0],norm[:,:,1],rtol=.001,atol=.001)
def run(doc):
    write(M/'arms.json',A);n=256
    for start in range(0,len(doc['seq']),n):
        check_write(R,4<<30);d=Data(doc,start,n);d.units=anchor;pack={}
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
