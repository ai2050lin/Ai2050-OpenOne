"""Paired precision audit at fixed BF16 prefix, head boundary values and weights."""
from p4490_base import *
import p4490_relay as relay
ROOT=BASE/'precision';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='4dcddd2b2f63ceaafe73e0bddaf3e8fb280c9b15bb9881e36b522d6d0e667ca8'
L=sym.L;ARMS=sym.ARMS
def prior():prior90();checkmod(relay,PAR)
def design():
    return plan90(__file__,'precision','固定上游和两头实际值，只改变末段答案运算精度',
      '两头分开干预之和不能预测联合扰动，主要依赖末段计算精度。',
      '原精度重放核验全臂，分开提升末端评分精度及 B28 起答案位置精度，冻结 BF16 前缀与头值，比较同一正反响应。',
      'P4489 small-signal assay: new access to final residuals and fixed head tensors needed. Replay native '
      'all arms exact 15 saved outputs, exact applied head dose and B34 unit. Compare upcast final norm and '
      'restricted 11-hue logits only vs FP32 terminal B28..39 (manual attention, original BF16 prefix KV, '
      'rotary angles, fixed actual selected and adjacent BF16 outputs, same weights promoted). All arms '
      'pinned for latter incl base. No changes at prefix or full model. Both frames, both windows, both '
      'single and double: if FP32 two single heads summed predict combined odd R>.80 lower>.70 and '
      'gain over native >=.30 lower>0, reject robust nonadditivity for this readout. Separate testing final '
      'scoring only. Original .02 gate on early specific and early minus late, lower>0. Report '
      'numerator and denominator errors, even fraction, cosine, control stability, clean offset. '
      '4000 family resamples seed4475 conditional, no blind trial, no weights written. CUDA 2700s 72MiB.',
      dict(parent=PAR,arms=ARMS,formats=['native','score32','tail32']),['p4490_relay.py'],True)
def ledgers(t,Y):
    # Y = N,L,d. Store odd, even, and separate-head summation errors in both metrics.
    z=[]
    for l in [5,20]:
        def diff(key,sign):return Y[:,sym.idx(key+str(l)+sign)].float()-Y[:,1].float()
        def odd(key):return (diff(key,'+')-diff(key,'-'))*.5
        a=odd('live')
        e=(diff('live','+')+diff('live','-'))*.5
        resid=a-odd('only28')-odd('only30')
        block=[]
        for p in [a,e,resid]:
            v=p.reshape(85,2,2,2,-1)
            I=v[:,0,0]-v[:,0,1]-v[:,1,0]+v[:,1,1]
            block.append(t.stack([v.square().flatten(1).sum(1),I.square().flatten(1).sum(1)],1))
        z.append(t.stack(block,2))
    return t.stack(z).cpu().numpy()
def extend(t,net,layer,X,meta,cache,l):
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
    # Fixed row counts per batch, identical arithmetic for every condition.
    return t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in y.split(80)])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    contract(q);save(D/'source.json',dict(relay=PAR,capture=balanced.PAR,grid=digest(q)))
    t,old,log=runner(D)
    rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=t.tensor(paths.role(rows),device='cuda')
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D);cache=[];att_dose=[];unit=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<28:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                    if l==27:X=t.cat(ends,1).transpose(0,1).float().contiguous()
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    factors=fact.prepared(q,l,t)
                    d=t.tensor(np.load(sym.D/f'd{l}.npy'),device='cuda')
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h0=HEAD[l];sl=slice(h0*128,(h0+1)*128);adj=slice((h0+1)*128,(h0+2)*128)
                        tmp=heads[0:1].expand(fact.L,-1,-1).clone()
                        fact.intervene(t,tmp,l,ix,factors,K,V,Q,att,reg[ix],lambda *a:None)
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H;heads[2,:,sl]=tmp[fact.idx('v'),:,sl]
                        heads[3:,:,sl]=H-d[:,ix]
                        att_dose.append((heads[:,:,sl].float()-H).square().sum(2).T)
                        pin=heads[:,:,sl.start:adj.stop].transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998]);M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l in HEAD:
                    need(np.array_equal(t.cat(att_dose).cpu().numpy(),np.load(sym.D/f'b{l}.npz')['dose']),'actual dose')
                if l==34:need(np.array_equal(old.bits(t.cat(unit)),np.load(sym.D/'b34.npz')['z']),'unit')
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l)
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                for i,frame in enumerate(FRAMES):
                    sl=slice(i*HOLD,(i+1)*HOLD)
                    for key,u in [('native',native),('tail32',X)]:
                        trace[f'{frame}_{key}_{l}']=ledgers(t,u[sl])
                cache.clear();log('B'+str(l),l+1,41)
        np.savez(D/'trace.npz',**trace)
        raw=base.util.logits(t,net,native.contiguous())
        old0=np.load(sym.D/'scores.npy')
        need(np.array_equal(raw[:,:,:15],old0[:,:,:15]),'native scores')
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'precision.npz',native=raw,score32=readout(native),tail32=readout(X))
        log('done',41,41)
def gain(z,old0,f):
    return upstream.improvement(args_generic(old0),args_generic(z),f)
def args_generic(x):return x['live'][0],x['only28'][0]+x['only30'][0]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a=np.load(D/'precision.npz');trace=np.load(D/'trace.npz')
    need(np.array_equal(a['native'][:,:,:15],np.load(sym.D/'scores.npy')[:,:,:15]),'old')
    f=fam(q);report={};table=[];summary=[]
    for i,name in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD);r=report[name]={}
        for mode in ['native','score32','tail32']:
            y=center(a[mode][sl]);orig=center(a['native'][sl])
            ref=y[:,1]-y[:,2]
            item=r[mode]=dict(clean=float(np.sqrt(np.mean((y[:,1]-orig[:,1])**2))),
                    reference=stats(orig[:,1]-orig[:,2],ref,ref*0,f))
            nets=[]
            for j,l in enumerate([5,20]):
                v=relay.parts2(y,l);u=relay.parts2(orig,l);nets.append(v['live'][0]-v['wrong'][0])
                z=item[str(l)]={}
                for metric,fn in [('single',lambda x:x),('interaction',cross)]:
                    cv=lambda h0:{k:tuple(fn(d) for d in t0) for k,t0 in h0.items()}
                    x=cv(v);w=cv(u)
                    h0=relay.describe(x,fn(ref),f);z[metric]=h0
                    h0.update(gain=gain(x,w,f),vs_native=relay.bounds(relay.cosine(x['live'][0],w['live'][0],f)))
                    h0['passed']=bool(h0['sum_heads'][0]>.8 and h0['sum_heads'][1]>.7 and h0['gain'][0]>=.3 and h0['gain'][1]>0)
                    summary.append(dict(frame=name,mode=mode,window=l,metric=metric,**{k:v0[0] for k,v0 in h0.items() if isinstance(v0,list)}))
                if mode!='score32':
                    for layer in range(28,40):
                        for m,key in enumerate(['single','interaction']):
                            xx=trace[f'{name}_{mode}_{layer}'][j,:,m].astype(float)
                            totals=xx.sum(0)
                            table.append(dict(frame=name,mode=mode,window=l,metric=key,layer=layer,
                               odd=float(totals[0]),even=float(totals[1]),error=float(totals[2]),
                               R=float(1-totals[2]/totals[0]),even_ratio=float(totals[1]/(totals[0]+totals[1]))))
            item['diff']=projection(ref,nets[0]-nets[1],f)
            item['early']=bool(all(z[0]>=.02 and z[1]>0 for z in [*item['diff'].values(),item['5']['single']['net'],item['5']['interaction']['net']]))
    return report,table,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
