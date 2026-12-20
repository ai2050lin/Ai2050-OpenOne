"""Independent path interventions at name tokens in the actual BF16 model, then terminal causal replay."""
from p4495_base import *
from contextlib import ExitStack
import p4495_stream as trace95
ROOT=BASE/'paths';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='452145da8b920c0e0de8004c9365f46e68d9a463dad8874c7de51abe29040537'
CUT={'all':'','noW':'qk','noV':'v','noGate':'g','noUp':'u','noMLP':'gu','noAtt':'qkv','spin':'','frozen':'qkvgu',
     'stop13':'','stop20':'','start13':'','start20':''}
BAD='09a0e2889cc22478a5646d3bcc549f64d0e1662c4b582a910d27f265245374e9'
LEVELS=[.125,.25,.5,1.]
STEPS={f'step{i}':a for i,a in enumerate([.125,-.125,.25,-.25,.5,-.5,1.,-1.]) if a!=1.}
BR=list(CUT)+list(STEPS);ARMS=['base','self']+BR
L=len(ARMS);idx=ARMS.index
def prior():
    prior95();checkmod(trace95,PAR)
    d=BASE/'clamp'/'local'
    need(file_sha(d/'index.json')==BAD and read(d/'index.json')['state']=='failed' and src.inventory(d)==read(d/'index.json')['files'],'failure')
def design():
    return plan95(__file__,'paths','在真实物名位置分别固定注意力和 MLP 的响应',
       '早段写入的作用需要多次重算，冻结某一路后，颜色交叉效应的改变量可由事前的局部导数独立预测。',
       '每处只用物名的自然分支固定指定投影，保持同剂量外源写入。用未干预末位权重读取两处 V，实跑至答案。',
       'Qwen3-14B. Identical large B5..12 perturbation as P4489. Independent BF16 clamps at name '
       'positions B6..29: QK, V, gate, up, QKV, gate+up, both, and time splits at 13 and 20. '
       'Spin source control. Baseline nominal 256 and scores for self, all and spin agree with P4489 '
       'relative <1e-5. Crossed and single V and 10-score vectors. Compare trace predicted clamp minus '
       'all to real changes vs zero and rolled final channels, R>.10 gain>=.05 lower>0 each form. '
       'Causal truncation fidelity to full perturbation higher than frozen if R>.1 gain>=.05 lower>0 '
       'in both forms, also record relative energy and projection, no necessity inferred. '
       'Family 4000 seed4475. Exposed. CUDA 2700 s, disk 72 MiB. Retry name collision. Added same-source curve, '
       'Qwen3-14B old P4489 B5..12 only. Nominal (before head addition) and applied (pinned BF16) V, '
       'native and FP32 terminal B28..39 with identical pins, nominal first-order d from stream. '
       'Endpoint full subtraction: reproduce V and first 15 scores exactly vs P4489 all (here shared with full clamp condition). Require aggregate '
       'realized/requested RMS ratios .95..1.05 each sign and dose for mechanistic comparison. '
       'Primary smaller 1/4 vs full dose: judge earlier tangent improvement in V using R gain>=.2 lower>0, '
       'R>.50 on 1/4, one-sided and odd, single and species-part both frames. Precision effect at '
       '1/4 if tail32 vs native R gain>=.2 lower>0 and R>.50 for species-part on both forms. '
       'Uniform direct linear accumulation and rotated controls R gain>=.05 lower>0. Other doses '
       'descriptive. Report each. Family bootstrap4000 seed4475. 72 MiB CUDA 2700s.',
       dict(parent_trace=PAR,arms=ARMS,cut=CUT,steps=STEPS,failed=BAD),['p4495_trace.py','p4495_stream.py','p4495_clamp.py'],True)
def tags(key,l):
    if key.startswith('start') and l<int(key[5:]):return 'qkvgu'
    if key.startswith('stop') and l>=int(key[4:]):return 'qkvgu'
    return CUT.get(key,'')
def branch(t,old,layer,l,states,meta,row,col,valid,bins,mat,devpos,br):
    # Every variant feeds only changed name tokens into an otherwise clean row.
    # Later tokens cannot affect these queries. Pre-name states are unaffected by construction.
    m=layer.mlp;a=layer.self_attn
    doses=[]
    mods=dict(q=a.q_proj,k=a.k_proj,v=a.v_proj,g=m.gate_proj,u=m.up_proj)
    if l<13:
        dev=[]
        def capture(_,args,out):dev.append(out)
        with m.register_forward_hook(capture):
            for j,(mask,rot) in enumerate(meta[:DEV//8]):
                states[j]=old.apply(layer,states[j],mask,rot)
        mu=mat@t.cat(dev)[devpos].float()
        del dev
    clean=t.cat(states[DEV//8:])
    masks=t.cat([mm[0] for mm in meta[DEV//8:]])
    ang=tuple(t.cat([mm[1][u] for mm in meta[DEV//8:]]) for u in range(2))
    for j in range(DEV//8,len(meta)):states[j]=old.apply(layer,states[j],*meta[j])
    after=t.cat(states[DEV//8:])
    for start in range(0,len(row),8):
        sl=slice(start,start+8)
        ids=row[sl]-DEV
        r,j=t.where(valid[sl]);c=col[sl][r,j]
        x=clean[ids];mask=masks[ids];rot=tuple(h[ids] for h in ang)
        backup={}
        def keep(name):
            def grab(_,args,out):backup[name]=out[r,c]
            return grab
        def pin(name):
            def clamp(_,args,out):out[r,c]=backup[name]
            return clamp
        with ExitStack() as ctx:
            for k,obj in mods.items():ctx.enter_context(obj.register_forward_hook(keep(k)))
            if l<13:ctx.enter_context(m.register_forward_hook(keep('m')))
            clean0=old.apply(layer,x,mask,rot)
        if start==0:need(t.equal(clean0,after[ids]),'packed native')
        if l<13:sub=.5*(backup['m'].float()-mu[bins[sl][r,j]])
        for i,key in enumerate(BR):
            if l==5 and key not in ('all','spin') and key not in STEPS:
                br[i,sl]=br[0,sl]
                continue
            change=x.clone()
            if l>5:change[r,c]=br[i,sl][r,j]
            with ExitStack() as ctx:
                for k in tags(key,l):ctx.enter_context(mods[k].register_forward_hook(pin(k)))
                if l<13:
                    def inject(_,args,out):
                        value=out[r,c].float()
                        move=sub.roll(1,-1) if key=='spin' else sub*STEPS.get(key,1.)
                        out[r,c]=(value-move).to(out.dtype)
                        if key=='all' or key in STEPS:
                            real=value-out[r,c].float()
                            doses.append(t.stack([real.square().sum(),move.square().sum()]))
                    ctx.enter_context(m.register_forward_hook(inject))
                trial0=old.apply(layer,change,mask,rot)
            br[i,sl][r,j]=trial0[r,c]
    if doses:return t.stack(doses).reshape(85,8,2).cpu().numpy()
def value_heads(t,net,layer,l,q,row,valid,br):
    a=layer.self_attn;p=128*(HEAD[l]//net.G)
    old0=t.tensor(packet(l,q)[2],device='cuda',dtype=t.float32)[row]
    live=[]
    for x in br:
        v=a.v_proj(layer.input_layernorm(x))[...,p:p+128].float()-old0
        live.append(v*valid[:,:,None])
    return merge(t,q,l,t.stack(live,2))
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
    t,old,log=runner(D)
    save(D/'source.json',dict(parent=PAR,grid=digest(q)))
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states,meta,row,col,valid,bins,angles,mat,devpos,h=trace95.setup(t,old,net,q)
        br=t.zeros((len(BR),680,10,5120),dtype=t.bfloat16,device='cuda')
        doses=[];logs=[];devcnt=DEV//8
        for l in range(40):
            cache=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<5:trace95.clean(t,old,layer,states,meta,False)
                if l in HEAD:
                    d0=value_heads(t,net,layer,l,q,row,valid,br)
                    np.save(D/f'd{l}.npy',d0)
                    d=t.tensor(d0,device='cuda')
                if l>=28:rawStates=states[devcnt:]
                if 5<=l<30:
                    ratio0=branch(t,old,layer,l,states,meta,row,col,valid,bins,mat,devpos,br)
                    if l<13:doses.append(ratio0)
                    natural=t.cat(states[devcnt:])[row[:,None]-DEV,col]
                    logs.append(t.stack([((v0.float()-natural.float())*valid[...,None]).square().sum((1,2)) for v0 in br]).cpu().numpy())
                    if l in (6,13,20,27,28,29):t.cuda.empty_cache()
                if l==27:
                    ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states[devcnt:]]
                    X=t.cat(ends,1).transpose(0,1).float().contiguous()
                if l<28:
                    log('path'+str(l),l+1,41)
                    continue
                for j,(mask,rot) in enumerate(meta[devcnt:]):
                    ix=slice(j*8,8*j+8);raw=rawStates[j]
                    if 30<=l<39:states[j+devcnt]=old.apply(layer,raw,mask,rot)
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
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H
                        heads[2:,:,sl]=(H[:,None]+d[ix]).transpose(0,1)
                        pin=heads[:,:,sl.start:adj.stop].transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads))
                    ends[j]=unpack(pre0+ml(layer.post_attention_layernorm(pre0)))
                    if l<39:need(t.equal(ends[j][0],states[j+devcnt][:,-1]),'base')
                if l in (28,29):t.cuda.empty_cache()
                X=extend(t,net,layer.float(),X,meta[devcnt:],cache,l)
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                cache.clear()
                del rawStates
                t.cuda.empty_cache()
            log('read'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'doses.npy',np.stack(doses))
        np.save(D/'energy.npy',np.stack(logs))
        raw=upstream.base.util.logits(t,net,out)
        np.save(D/'scores.npy',raw)
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'precision.npz',score32=readout(out),tail32=readout(X))
        log('done',41,41)
def observations():
    z=np.load(D/'scores.npy')
    y=np.load(upstream.D/'scores.npy')
    e=rel(z[:,[0,1,idx('all'),idx('spin')]],y[:,[0,1,upstream.idx('live5'),upstream.idx('wrong5')]])
    t0=np.concatenate([np.load(D/f'd{l}.npy') for l in HEAD],-1).astype(float)
    ref,d,ctrl=trace95.reference('large',5)
    need(np.array_equal(z[:,[0,1,idx('all'),idx('spin')],:15],y[:,[0,1,upstream.idx('live5'),upstream.idx('wrong5')],:15]),'first15')
    need(np.array_equal(t0[:,0],ref),'exact V')
    errors=[e,rel(t0[:,0],ref),rel(t0[:,BR.index('spin')],ctrl)]
    need(max(errors)<1e-5,'dose parity '+str(errors))
    col=ten(center(z))
    return errors,t0,col[:,2:]-col[:,1:2]
def report0(y,p,c,f):
    a=fitstat(y,p,c,f)
    a['projection']=align(p,y,f)
    a['energy']=ratio((flat(p)**2).sum(1),(flat(y)**2).sum(1),f)
    return a
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    errors,v,col=observations()
    result={'errors':errors};rows=crosscheck(q);tab=[];out=[];f=fam(q)
    v0=np.load(trace95.D/'trace.npy').astype(float)
    def slope(k):return v0[:,trace95.idx(k if k!='all' else 'large5')]
    for mode,x in [('V',v),('native',col)]:
        z=result[mode]={}
        pr={k:slope(k) if mode=='V' else deriv(slope(k)) for k in trace95.VARS}
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);p=z[frame]={}
            for name,fn in [('single',lambda v:v),('interaction',cross)]:
                part=p[name]={}
                y=fn(x[sl,0]);base0=fn(x[sl,BR.index('frozen')])
                for k in list(CUT)[1:]:
                    a=fn(x[sl,BR.index(k)])
                    r=part[k]=report0(y,a,base0,f)
                    stat={}
                    if k in pr:
                        pred=fn((pr[k]-pr['all'])[sl])
                        stat=r['forecast']=armscore(a-y,pred,pred*0,np.roll(pred,1,axis=-1),f)
                    out.append(dict(mode=mode,frame=frame,metric=name,arm=k,
                       R=r['R'][0],gain=r['gain'][0],projection=r['projection'][0],energy=r['energy'][0],
                       passes=r['passed'],deltaR=stat['R'][0] if stat else '',deltaPass=stat['joint'] if stat else ''))
        for i,row0 in enumerate(rows):
            tab.append(dict(case=row0['case_id'],mode=mode,norm=float(np.linalg.norm(x[i,0])),
                   **{k:float(np.linalg.norm(x[i,BR.index(k)]-x[i,0])) for k in list(CUT)[1:]}))
        log('clamps',1 if mode=='V' else 2,2)
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
