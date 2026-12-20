"""Same FP32 operations and inputs. Only explicit BF16 residual round-trips vary."""
from p4491_base import *
ROOT=BASE/'round';D=ROOT/'local';PF=ROOT/'preflight.json'
L=sym.L;MODES=['float','attention','mlp','both','late','once']
def prior():prior91()
def design():
    return plan91(__file__,'round','固定注意力实现，仅舍入残差，重检小扰动的双头可加性',
       '在完全相同的 FP32 注意力和评分实现下，每次残差相加后的 BF16 舍入足以显著削弱颜色变化的相加近似。',
       '冻结 P4490 上游 BF16 前缀与两头施加值。在答案位置加入显式 BF16 往返。分别比较注意力后、MLP 后、两次、仅后六块及最后一次。',
       'New arithmetic intervention on exposed P4489 2% inputs. Same explicit FP32 tail B28-39 using original '
       'prefix K/V, rotary factors and applied selected and adjacent head outputs. No SDPA change between '
       'tested arms. Same FP32 readout. Reuse checks: exact native head doses, FP32 max hue difference <1e-4 '
       'vs P4490 tail32. Full odd additivity R>.8 lower>.7 and drop with both casts >=.30 lower>0 and '
       'both-cast R<.80 in every window, metric and wording. Compare once at B39 and after each sublayer. '
       'Separate retention of large change R>.80 vs float. Report relation to original native, no claim '
       'that rounding is the unique error. 4000 family samples seed4475. CUDA 2700s, disk 72 MiB. '
       'Store all 11 scores and layer norms; CPU buffers bounded, no weight edits.',
       dict(modes=MODES,labels=sym.ARMS,ram_gib=12),gpu=True)
def extend(t,net,layer,X,meta,cache,l,mode):
    # Each element at the second index is a separate condition at the same absolute answer position.
    att=layer.self_attn
    keep=[]
    for i,((mask,rot),(k,v,pin)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1)
        z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        out=out.transpose(1,2).reshape(8,L,-1)
        if pin is not None:
            h=128*HEAD[l];out[:,:,h:h+256]=pin.float()
        keep.append(out)
    y=X+att.o_proj(t.cat(keep))
    if mode in ('attention','both') or mode=='late' and l>=34:y=y.bfloat16().float()
    # Fixed row counts per batch, identical arithmetic for every condition.
    z=t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in y.split(80)])
    if mode in ('mlp','both') or mode=='late' and l>=34 or mode=='once' and l==39:z=z.bfloat16().float()
    return z

def getpin(t,net,layer,states,meta,l,reg,q,old):
    # Natural heads from original forward before output projection, with original BF16 perturbation.
    cache=[];dose=[]
    if l in HEAD:
        h0=HEAD[l];sl=slice(h0*128,(h0+1)*128);adj=slice((h0+1)*128,(h0+2)*128)
        factors=fact.prepared(q,l,t);d=t.tensor(np.load(sym.D/f'd{l}.npy'),device='cuda')
    att=layer.self_attn
    for j,(mask,rot) in enumerate(meta):
        raw=states[j];ix=slice(8*j,8*j+8)
        Q,K,V=net.qkv(layer,raw,rot)
        if l in HEAD:
            seen=[]
            def capture(_mod,args):seen.append(args[0][:,-1].clone())
            with att.o_proj.register_forward_pre_hook(capture):
                states[j]=old.apply(layer,raw,mask,rot)
            H=seen[0][:,sl].float()
            tmp=seen[0][None].expand(fact.L,-1,-1).clone()
            fact.intervene(t,tmp,l,ix,factors,K,V,Q,att,reg[ix],lambda *a:None)
            pin=seen[0][None,:,sl.start:adj.stop].expand(L,-1,-1).clone()
            pin[2,:,:128]=tmp[fact.idx('v'),:,sl]
            pin[3:,:,:128]=H-d[:,ix]
            dose.append((pin[:,:,:128].float()-H).square().sum(-1).T)
            pin=pin.transpose(0,1).contiguous()
        else:
            pin=None
            if l<39:states[j]=old.apply(layer,raw,mask,rot)
        cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
    if l in HEAD:need(np.array_equal(t.cat(dose).cpu().numpy(),np.load(sym.D/f'b{l}.npz')['dose']),'dose')
    return cache
@threadpool_limits.wrap(limits=3)
def run(q,s):
    contract(q);save(D/'source.json',dict(source=REF91,grid=digest(q)))
    t,old,log=runner(D)
    need(min(parent.ram())>12*2**30,'host memory')
    rows=q['cases'][DEV:]
    reg=t.tensor(paths.role(rows),device='cuda')
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];trace={}
        for i in range(0,len(rows),8):
            x,mask,rot,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D)
            with net.block(l) as layer:
                if l<28:
                    for j,(mask,rot) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
                    if l==27:
                        seed=t.cat([x[:,-1] for x in states]).float().cpu()[:,None,:].expand(-1,L,-1).contiguous()
                        heads={m:seed for m in MODES}
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                cache=getpin(t,net,layer,states,meta,l,reg,q,old)
                layer.float()
                for mode in MODES:
                    X=extend(t,net,layer,heads[mode].to('cuda'),meta,cache,l,mode)
                    need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self')
                    for i,name in enumerate(FRAMES):trace[f'{name}_{mode}_{l}']=prec.ledgers(t,X[i*HOLD:(i+1)*HOLD])
                    heads[mode]=X.cpu()
                    del X
                cache.clear();log('B'+str(l),l+1,41)
        np.savez(D/'trace.npz',**trace)
        W=net.net.lm_head.weight[sum(net.hues,[])].float();norm=net.net.model.norm.float()
        a={}
        for k,x in heads.items():
            z=norm(x.to('cuda'))@W.T
            a[k]=t.stack([r.logsumexp(-1) for r in z.split(list(map(len,net.hues)),-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',**a);log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a=np.load(D/'scores.npz');prior0=np.load(prec.D/'precision.npz')
    delta=float(np.max(abs(prior0['tail32']-a['float'])))
    need(delta<1e-4,'P4490 parity')
    trc=np.load(D/'trace.npz')
    out={'replay':delta};tab=[];summary=[];f=fam(q)
    for i,name in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD);r=out[name]={}
        ys={k:center(a[k][sl]) for k in MODES}
        ys['native']=center(prior0['native'][sl])
        for j,l in enumerate([5,20]):
            obj=r[str(l)]={}
            for metric,fn in [('record',lambda x:x),('interaction',cross)]:
                vals=obj[metric]={}
                def pieces(y):
                    return {k:tuple(fn(d) for d in p) for k,p in relay.parts2(y,l).items()}
                natural=pieces(ys['float']);native=pieces(ys['native'])
                ref=fn(ys['float'][:,1]-ys['float'][:,2])
                for k,y in ys.items():
                    x=pieces(y);live=x['live'][0]
                    ref0=fn(y[:,1]-y[:,2])
                    z=relay.describe(x,ref0,f)
                    z['loss']=prec.gain(natural,x,f)
                    z['similar']=relay.bounds(relay.cosine(live,native['live'][0],f))
                    z['full']=fitstat(ref,ref0,ref*0,f)['R']
                    vals[k]=z
                    summary.append(dict(frame=name,window=l,metric=metric,mode=k,**{k0:v[0] for k0,v in z.items() if isinstance(v,list)}))
                u=vals['float']['sum_heads'];v=vals['both']
                vals['pass']=bool(u[0]>.8 and u[1]>.7 and v['sum_heads'][0]<.80 and v['loss'][0]>=.3 and v['loss'][1]>0)
                vals['large']=bool(v['full'][0]>.80)
        for k in MODES:
            for l in range(28,40):
                v=trc[f'{name}_{k}_{l}'].astype(float).sum(1)
                for j,w in enumerate([5,20]):
                    for p0,metric in enumerate(['record','interaction']):
                        u0,u1,u2=v[j,p0]
                        tab.append(dict(frame=name,mode=k,layer=l,window=w,metric=metric,odd=float(u0),
                         even=float(u1),error=float(u2),R=float(1-u2/u0)))
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
