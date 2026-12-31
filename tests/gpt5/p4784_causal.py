"""Matched singlet and doublet causal trials. No interaction between independent prompts."""
from p4784_gate import *
from p4776_main import Data,lib,s,t,score,runtime,ar,cpu,last
from p4772_main import apply_rotary_pos_emb,step
runtime.R=lib.R=R
arms=['clean','replay','off8','rot8','opposite8','partner8','restore8','rule8',
    'off24','off27','offPair','rotPair','swap24','swap27','swapPair','samePair','wrongPair',
    'lock24','lock27','lockPair','lockRot','lockWrong','lockRule','partnerPair','partnerWrong','partnerRot','restorePair']
N=len(arms);j=arms.index
def measure(b,l,d,kv,pack,unit):
    heads={15:[8],17:[24,27]}.get(l,[]);hist=collections.defaultdict(list)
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
                gram=W.T@W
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
                hist['raw'+tag].append(z)
                a=z.clone();a[1]=rec[1];r=ar(n)
                opp=r^1;partner=r^(unit//2)
                rule=(r^2)if unit==8 else opp
                if l==15:
                    att0=att[:n,0].gather(1,d.cue[ids])
                    val=value[:n][r[:,None],d.cue[ids]]
                    hist['cue'].append(val[None]);hist['alpha'].append(att0[None])
                    for k in ['off8','lock24','lock27','lockPair','lockRot','lockWrong','lockRule']:a[j(k)]-=term[0]
                    a[j('rot8')]-=rot(term[0])
                    a[j('restore8')]=z[0]-term[0]+term[0]
                    for name,idx in [('opposite8',opp),('partner8',partner),('rule8',rule)]:
                        a[j(name)]+=(att0[:,None]@(val[idx]-val))[:,0]
                else:
                    q=term[0];dam=term[j('off8')]
                    for op in ['off'+tag,'offPair']:a[j(op)]-=q
                    a[j('rotPair')]-=rot(q)
                    for op,idx in [('swap'+tag,rule),('swapPair',rule),('samePair',rule^1),('wrongPair',opp),
                            ('partnerPair',partner),('partnerWrong',partner^1)]:
                        a[j(op)]=z[0]-q+q[idx]
                    a[j('partnerRot')]=z[0]-q+rot(q[partner])
                    a[j('restorePair')]=z[0]-q+q
                    for op,idx in [('lock'+tag,r),('lockPair',r),('lockWrong',opp),('lockRule',rule)]:
                        a[j(op)]+=q[idx]-dam
                    a[j('lockRot')]+=rot(q-dam)
                hist['actual'+tag].append(a);v[:,:,h]=a
            return (v.reshape_as(args[0]),)
        def mlp(m,args):
            for k in ['gate','up']:hist[k].append(pre[k].reshape(N,n,-1)[:,:,10857].clone())
            hist['product'].append(args[0].reshape(N,n,-1)[:,:,10857].clone())
        if heads:
            for k in 'qkv':handles.append(getattr(b.self_attn,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.self_attn.o_proj.register_forward_pre_hook(route))
        if l==18:
            for k in ['gate','up']:handles.append(getattr(b.mlp,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.mlp.down_proj.register_forward_pre_hook(mlp))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(x[ii]for x in kv),d.p[ii]).reshape(N,n,-1)
        finally:
            for h in handles:h.remove()
    for k,z in hist.items():pack[k]=cpu(t.cat(z,1))
    for h in heads:
        assert pack['replay'+str(h)].max()<.001
        y=pack['amp'+str(h)];assert np.allclose(y[:,:,0],y[:,:,1],rtol=.001,atol=.001)
def run(doc):
    plan=read(R/'selection.json');ref=original();total=len(plan['rows']);progress=0
    write(C/'arms.json',arms)
    for unit in [4,8]:
        ix=sum([b for b in plan['blocks']if len(b)==unit],[])
        sub={k:[doc[k][u]for u in ix]for k in ['seq','reg']}
        for start in range(0,len(ix),256):
            check_write(R,2<<30)
            take=np.array(ix[start:start+256]);n=len(take);assert n%unit==0
            d=Data(sub,start,n);d.cue=t.where(d.reg==4)[1].view(n,9);pack={'index':take}
            for l in range(32):
                if l==15:d.last=d.get()[None].repeat(N,1,1)
                with s.layers(l)as(b,):
                    kv=step(b,d.x,s.rot,s.W)
                    if l>=15:measure(b,l,d,kv,pack,unit)
                    del kv
                if l%4==3:s.log(f'{unit}/{start}+{n} B{l}',int(100*(progress+n*(l+1)/33)/total))
            t.cuda.empty_cache();w=s.load('lm_head.weight')
            orig=score(d.get(),w);out=[score(y,w)for y in d.last];del w
            for k in orig:
                pack['orig_'+k]=orig[k];pack[k]=np.stack([y[k]for y in out],1)
            assert abs(pack['option'][:,:2]-ref['option'][take,None]).max()<.03
            assert abs(pack['product']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
            pack['bad']=take[(pack['ids'][:,:2,0]!=ref['ids'][take,0,None]).any(1)|(orig['ids'][:,0]!=ref['ids'][take,0])]
            np.savez(C/f'u{unit}_{start:04d}.npz',**pack)
            del d,out,pack;t.cuda.empty_cache();progress+=n
            s.log(f'verified {progress}/{total}',int(100*progress/total))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not(R/'causal_seal.json').exists()
        assert read(R/'selection.json')['rows']
        write(R/'causal_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in [R/'seal.json',src/'p4784_causal.py',R/'selection.json',M/'done.json',R/'causal_pre.json']})
    else:runtime.run(run,'causal')
