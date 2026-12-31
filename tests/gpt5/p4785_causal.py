"""P4785 frozen heads and MLP groups. Edit only the final prompt position."""
from p4785_predict import *
from p4785_main import Batch,runtime,s,t,ar,cpu,last,score,apply_rotary_pos_emb
static=['clean','off8','rot8']
blocks={k:static+['off24','off27','offPair','wrong24','wrong27','wrongPair']+(
 ['swap24','swap27','swapPair','same24','same27','samePair']if k=='code'else [])+
 ['zero1','pred1','mean1','wrong1','true1','zero8','pred8','mean8','wrong8','true8','zeroCtrl',
  'cutPred','cutTrue','cutWrong','cutMean','lockPair','lockWrong']for k in ('word','code')}
blocks['distance']=static
def measure(b,l,d,kv,pack,arms,kind):
    N=len(arms);j=arms.index;heads={15:[8],17:[24,27]}.get(l,[])
    hist=collections.defaultdict(list)
    for ids in d.q.split(12 if N>3 else 48):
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
                tag=str(h);key,value=[x[ii,h//4]for x in kv]
                key[batch,p]=K[:,h//4,0];value[batch,p]=V[:,h//4]
                raw=Q[:,h]@key.transpose(1,2)*b.self_attn.scaling
                att=raw.masked_fill(ar(s.W)[None,None,:]>p[:,None,None],-t.inf).softmax(-1)
                reg=(d.reg[ii]==(4 if l==15 else 6))[:,None,:]
                z=v[:,:,h].clone();rec=(att@value).reshape(N,n,128)
                term=((att*reg)@value).reshape(N,n,128)
                mass=(att*reg).sum(-1).reshape(N,n)
                hist['err'+tag].append((rec-z).abs().amax(-1))
                hist['mass'+tag].append(mass);hist['raw'+tag].append(z[:2]);hist['term'+tag].append(term[:2])
                a=z.clone();r=ar(n);q=term[0]
                if l==15:
                    W=b.self_attn.o_proj.weight[:,128*h:128*(h+1)]
                    def mag(x):return (x@W.T).norm(dim=-1,keepdim=True)
                    u=q.roll(37,-1);u=u*mag(q)/mag(u).clamp_min(1e-12)
                    hist['amp'].append(t.cat([mag(q),mag(u)],-1)[None])
                    a[j('rot8')]-=u
                    for k,name in enumerate(arms):
                        if name=='off8'or name.startswith(('cut','lock')):a[k]-=q
                else:
                    for k in ['off'+tag,'offPair']:a[j(k)]-=q
                    for op,bits in [('wrong',1),('swap',2),('same',3)]:
                        for k in [op+tag,op+'Pair']:
                            if k in arms:a[j(k)]+=q[r^bits]-q
                    for name,srcid in [('lockPair',r),('lockWrong',r^1)]:
                        a[j(name)]+=q[srcid]-term[j(name)]
                        hist['lockerr'+tag].append((term[j(name)]-term[1]).abs().amax(-1)[None])
                hist['change'+tag].append(a-z);v[:,:,h]=a
            return (v.reshape_as(args[0]),)
        def mlp(m,args):
            y=args[0].reshape(N,n,-1).clone();base=y[:,:,units].clone()
            for k in ['gate','up']:hist[k].append(pre[k].reshape(N,n,-1)[:,:,units])
            hist['z'].append(base)
            def assign(k,w,target):
                y[j(k),:,units[:w]]=target[:,:w]
            for w in (1,8):
                for name,val in [('zero',base[0]*0),('pred',d.pred[ids]),('wrong',d.pred[ids^1]),('mean',d.avg[ids]),('true',base[0])]:
                    assign(name+str(w),w,val)
            y[j('zeroCtrl'),:,units[8:]]=0
            for name,val in [('cutPred',d.pred[ids]),('cutTrue',base[0]),('cutWrong',d.pred[ids^1]),('cutMean',d.avg[ids])]:
                assign(name,8,val)
            hist['applied'].append(y[:,:,units])
            return (y.reshape_as(args[0]),)
        if heads and (l==15 or N>3):
            for k in 'qkv':handles.append(getattr(b.self_attn,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.self_attn.o_proj.register_forward_pre_hook(route))
        if l==18 and N>3:
            for k in ['gate','up']:handles.append(getattr(b.mlp,k+'_proj').register_forward_hook(watch(k)))
            handles.append(b.mlp.down_proj.register_forward_pre_hook(mlp))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(x[ii]for x in kv),d.p[ii]).reshape(N,n,-1)
        finally:
            for h in handles:h.remove()
    for k,z in hist.items():pack[k]=cpu(t.cat(z,1))
    for k in hist:
        if 'err'in k:assert pack[k].max()<.001,k
    if l==15:assert abs(pack['amp'][...,0]-pack['amp'][...,1]).max()<.001
def run(doc):
    checkseal(R/'forecast_seal.json')
    plan=read(R/'selection.json')['blocks'];ref=natural();pred=dict(np.load(R/'prediction.npz'))
    write(C/'arms.json',blocks)
    total=sum(map(len,plan.values()));progress=0
    for kind in ['word','code','distance']:
        arms=blocks[kind];step=288 if kind!='distance'else 480
        for start in range(0,len(plan[kind]),step):
            check_write(R,2<<30);take=np.array(plan[kind][start:start+step]);n=len(take)
            d=Batch(doc,take);pack=dict(index=take)
            d.pred=t.tensor(pred['h14'][take],device='cuda');d.avg=t.tensor(pred['mean'][take],device='cuda',dtype=t.float32)
            for l in range(32):
                if l==15:d.last=d.get()[None].repeat(len(arms),1,1)
                with s.layers(l)as(b,):
                    kv=d.advance(b,l>=15)
                    if l>=15:measure(b,l,d,kv,pack,arms,kind)
                    del kv
                if l%4==3:s.log(f'{kind} {start}+{n} B{l}',int(100*(progress+n*(l+1)/33)/total))
            t.cuda.empty_cache();w=s.load('lm_head.weight');out=[score(y,w)for y in d.last];del w
            for k in out[0]:pack[k]=np.stack([y[k]for y in out],1)
            for k in [0]+([arms.index('true1'),arms.index('true8')]if kind!='distance'else []):
                assert abs(pack['option'][:,k]-ref['option'][take]).max()<.03
            if kind!='distance':
                assert abs(pack['z'][0]-ref['z'][take]).max()<.002
                assert abs(pack['z']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
            np.savez(C/f'{kind}{start:04d}.npz',**pack);progress+=n
            del d,out,pack;t.cuda.empty_cache()
            s.log(f'verified {progress}/{total}',int(100*progress/total))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not(R/'forecast_seal.json').exists()
        write(R/'forecast_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in [R/'seal.json',src/'p4785_causal.py',src/'p4785_predict.py']})
    else:runtime.run(run,'causal')
