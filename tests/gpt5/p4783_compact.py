"""Frozen B14 intervention at all 9 question positions. Recompute all suffix positions through B31."""
from p4783_panel import *
M=R/'compact'
from p4776_main import Data,lib,s,t,score,runtime,ar,cpu,last
from p4772_main import apply_rotary_pos_emb,step
runtime.R=lib.R=R;lib.G8=anchor
arms=['clean','replay','H4off','H5match','H4restoreV','H4rotate','H4wrong','H4restoreZ','H4onlyV','H8off','H4H8off',
      'H8speaker','H8selected','H8other','H8rule','H8rot','H8same','rule24','rule27','rulePair','samePair','selectedPair','speakerPair','headerPair','allRule']
N=len(arms);j=arms.index
paths=[1 if a.startswith('H4')and a!='H4onlyV'else 2 if a=='H5match'else 0 for a in arms]
class Suffix:
    def __init__(self,kv,positions):self.kv=kv;self.p=positions
    def update(self,k,v,*args,**kwargs):
        self.full=tuple(a.scatter(2,self.p[:,None,:,None].expand_as(x),x)for a,x in zip(self.kv,(k,v)))
        return self.full
def match(x,w):
    return x*w.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def cut(b,d,pack):
    # Pre-MLP residual = incoming state + attention, clean attention is taken before O.
    hist=[]
    def save(m,args,out):
        v=args[0];i=ar(len(v))+sum(len(u)for u in hist)
        hist.append(v[ar(len(v))[:,None],d.pos[i,:9],512:768].clone())
    h=b.self_attn.o_proj.register_forward_hook(save)
    try:kv=step(b,d.x,s.rot,s.W)
    finally:h.remove()
    raw=t.cat(hist);W=b.self_attn.o_proj.weight
    h4=raw[:,:,:128]@W[:,512:640].T;h5=raw[:,:,128:]@W[:,640:768].T
    peer=match(h5,h4);assert t.allclose(peer.norm(dim=-1),h4.norm(dim=-1),atol=.001,rtol=.001)
    pack.update(native=cpu(raw),matched=cpu(t.stack([x.norm(dim=-1)for x in [h4,h5,peer]])))
    src=d.post;clean=d.x[d.q[:,None],d.pos];out=[]
    for change in [t.zeros_like(h4),h4,peer]:
        pre=src-change
        z=t.cat([v+b.mlp(b.post_attention_layernorm(v))for v in pre.split(32)])
        out.append(t.cat([z,clean[:,9:]],1))
    e=abs(out[0]-clean).max();assert e<.002,e
    pack['check14']=cpu(e[None]);d.suffix=t.stack(out[1:]);d.last=d.get()[None].repeat(N,1,1)
def start(b,d,pack):
    post=[]
    def watch(m,args):
        if hasattr(d,"post"):return
        x=args[0];i=ar(len(x))+sum(len(u)for u in post)
        post.append(x[ar(len(x))[:,None],d.pos[i,:9]].clone())
        if sum(len(u)for u in post)==d.n:d.post=t.cat(post)
    h=b.post_attention_layernorm.register_forward_pre_hook(watch)
    try:cut(b,d,pack)
    finally:h.remove()
    del d.post
def rerun(b,d,kv):
    banks=[]
    for stream in d.suffix:
        slots=[[],[]]
        for ii in d.q.split(48):
            pos=d.pos[ii];cache=Suffix(tuple(v[ii]for v in kv),pos)
            mask=(ar(s.W)[None,None,:]<=pos[:,:,None])[:,None]
            stream[ii]=b(stream[ii],position_embeddings=tuple(o[0,pos]for o in s.rot),
               attention_mask=mask,past_key_values=cache,use_cache=False)
            for v,k in zip(cache.full,slots):k.append(v.gather(2,pos[:,None,:,None].expand(-1,8,-1,128)))
        banks.append(tuple(t.cat(v)for v in slots))
    return banks
def measure(b,l,d,kv,bank,pack):
    hist=collections.defaultdict(list)
    if l==15:
        cue=d.pos[:,:9]
        clean=kv[1][d.q[:,None],2,cue]
        vals=t.stack([clean,bank[0][1][:,2,:9],bank[1][1][:,2,:9]])
        pack['cueV']=cpu(vals)
    for ids in d.q.split(16):
        n=len(ids);ii=ids.repeat(N);hks=[];pre={};r=ar(n)
        keys=[]
        for k,x in enumerate(kv):
            full=x[ii]
            for u in [1,2]:
                which=[p for p,w in enumerate(paths)if w==u]
                z=full.view(N,n,8,s.W,128)
                block=x[ids].scatter(2,d.pos[ids,None,:,None].expand(-1,8,-1,128),bank[u-1][k][ids])
                z[which]=block
            keys.append(full)
        def watch(k):
            def hook(m,args,y):pre[k]=y
            return hook
        def route(m,args):
            v=args[0].reshape(N,n,32,128).clone()
            p=d.p[ii];batch=ar(len(ii));Q=pre['q'].view(-1,32,1,128);K=pre['k'].view(-1,8,1,128)
            Q,K=apply_rotary_pos_emb(Q,K,*[o[0,p,None,:]for o in s.rot])
            V=pre['v'].view(-1,8,128);sel=2<<(r%2);other=6-sel
            for h in ([8]if l==15 else [24,27]):
                tag=str(h);key=keys[0][:,h//4].clone();value=keys[1][:,h//4].clone()
                key[batch,p]=K[:,h//4,0];value[batch,p]=V[:,h//4]
                raw=Q[:,h]@key.transpose(1,2)*b.self_attn.scaling
                att=raw.masked_fill(ar(s.W)[None,None,:]>p[:,None,None],-t.inf).softmax(-1)
                def region(code):
                    w=att*(d.reg[ii]==code)[:,None]
                    return (w@value).reshape(N,n,128),w.sum(-1).reshape(N,n)
                z=v[:,:,h].clone();rec=(att@value).reshape_as(z)
                hist['replay'+tag].append(abs(z-rec).amax(-1))
                term,mass=region(4 if l==15 else 6)
                hist['term'+tag].append(term);hist['mass'+tag].append(mass)
                a=z.clone();a[1]=rec[1]
                if l==15:
                    wt=att[:,0].gather(1,d.pos[ii,:9]).view(N,n,9)
                    hist['attention'].append(wt)
                    def avg(q,x):return (wt[q,:,None]@x)[:,0]
                    def rot(x):
                        W=m.weight[:,1024:1152]
                        def norm(y):return (y@W.T).norm(dim=-1,keepdim=True)
                        w=x.roll(37,-1);y=w*norm(x)/norm(w).clamp_min(1e-12)
                        hist['match8'].append(t.cat([norm(x),norm(y)],1)[None])
                        return y
                    c=vals[0,ids];dam=vals[1,ids];f=j('H4off')
                    gain=avg(f,c-dam)
                    a[j('H4restoreV')]+=gain
                    a[j('H4rotate')]+=rot(gain)
                    a[j('H4wrong')]+=avg(f,c[r^sel]-dam)
                    a[j('H4onlyV')]+=avg(0,dam-c)
                    for b0 in ['H8off','H4H8off']:a[j(b0)]-=term[j(b0)]
                    for op,bit in [('speaker',1),('selected',sel),('other',other),('rule',8),('same',8^sel)]:
                        move=avg(0,c[r^bit]-c);a[j('H8'+op)]+=move
                        if op=='selected':a[j('H8rot')]+=rot(move)
                else:
                    headterm,_=region(1);hist['header'+tag].append(headterm)
                    for op,bit in [('rule24',8),('rule27',8),('rulePair',8),('samePair',8^sel),('selectedPair',sel),('speakerPair',1),('headerPair',8),('allRule',8)]:
                        if op in ['rule24','rule27']and op!='rule'+tag:continue
                        if op!='headerPair':a[j(op)]+=term[0,r^bit]-term[0]
                        if op in ['headerPair','allRule']:a[j(op)]+=headterm[0,r^bit]-headterm[0]
                hist['native'+tag].append(z);hist['applied'+tag].append(a)
                v[:,:,h]=a
            return (v.reshape_as(args[0]),)
        def neuron(m,args):
            x=args[0].reshape(N,n,-1).clone()
            for k in ['gate','up']:hist[k].append(pre[k].reshape(N,n,-1)[:,:,10857].clone())
            hist['before'].append(x[:,:,10857].clone())
            x[j('H4restoreZ'),:,10857]=x[0,:,10857];hist['product'].append(x[:,:,10857].clone())
            return (x.reshape_as(args[0]),)
        if l in [15,17]:
            for k in 'qkv':hks.append(getattr(b.self_attn,k+'_proj').register_forward_hook(watch(k)))
            hks.append(b.self_attn.o_proj.register_forward_pre_hook(route))
        if l==18:
            for k in ['gate','up']:hks.append(getattr(b.mlp,k+'_proj').register_forward_hook(watch(k)))
            hks.append(b.mlp.down_proj.register_forward_pre_hook(neuron))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(keys),d.p[ii]).reshape(N,n,-1)
        finally:
            for h in hks:h.remove()
    for k,z in hist.items():pack[k]=cpu(t.cat(z,1))
    for h in ([8]if l==15 else [24,27]if l==17 else []):
        assert pack['replay'+str(h)].max()<.001
def run(doc):
    write(M/'arms.json',dict(zip(arms,paths)));n=256
    for start0 in range(0,len(doc['seq']),n):
        check_write(R,4<<30);d=Data(doc,start0,n);pack={}
        d.pos=d.p[:,None]-10+ar(11)[None,:]
        for l in range(32):
            with s.layers(l)as(b,):
                if l==14:start(b,d,pack)
                else:
                    kv=step(b,d.x,s.rot,s.W)
                    if l>=15:
                        bank=rerun(b,d,kv);measure(b,l,d,kv,bank,pack)
                        del bank
                if l>=14 and l%4==3:t.cuda.empty_cache()
            if l%4==3:s.log(f'{start0}+{n} B{l}',int(100*(start0+n*(l+1)/34)/len(doc['seq'])))
        t.cuda.empty_cache();w=s.load('lm_head.weight')
        ref=score(d.get(),w);out=[score(y,w)for y in d.last]
        for k in ref:
            pack['orig_'+k]=ref[k];pack[k]=np.stack([z[k]for z in out],1)
        for h in [0,1]:
            ref2=score(d.suffix[h,:,-1],w)
            pack['direct'+str(h)]=ref2['option']
            assert abs(ref2['option']-pack['option'][:,2+h]).max()<.03
            assert np.array_equal(ref2['ids'][:,0],pack['ids'][:,2+h,0])
        assert abs(pack['option'][:,:2]-ref['option'][:,None]).max()<.03
        assert abs(pack['before']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
        bad=np.where((pack['ids'][:,:2,0]!=ref['ids'][:,0,None]).any(1))[0];pack['bad']=bad
        np.savez(M/f'part{start0}.npz',**pack)
        del d,pack,out,kv,w
        t.cuda.empty_cache();s.log(f'batch {start0+n} verified, quarantine {start0+bad}',int(100*(start0+n)/len(doc['seq'])))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'compact_seal.json').exists()
        write(R/'compact_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [src/'p4783_compact.py',R/'retry_seal.json',*(R/'retry').glob('*')]})
    else:runtime.run(run,'compact')
