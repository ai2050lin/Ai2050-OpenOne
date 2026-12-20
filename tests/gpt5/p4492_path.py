"""Fixed name write: factorial path clamps on terminal attention, gate, up and remaining MLP."""
from p4492_base import *
import p4492_predict as pred
import math
ROOT=BASE/'path';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='95a05ceb0e4cebc63a8aa61a3a641bda4b97d266f72d2930cdac8da5036c7d08'
ARMS=['base','self']+['c'+str(v) for v in range(16)]+['unit','sham','slope','active','restore']
L=len(ARMS);idx=ARMS.index
need(L==prec.L,'precision layout')
def prior():prior92();checkmod(pred,PAR)
def design():
    return plan92(__file__,'path','固定物名内容后拆分门控、上投影、注意力及剩余 MLP 响应',
      'B31–33 对固定物名信号的乘积响应会影响物种和部位双差，B34/9998 参与其中。',
      '自然值钳制，四因素十六格，乘积两支独立，删斜率组、活跃组、只留斜率组，钳制9998及等幅邻列对照。原生和高精度并报。',
      'Exposed P4491 devNoPart D fixed by developer length weights, pin H-D or H and adjacent H. '
      'Causal measurement distinct from individual predictions. 16 conditions allow responsive (1) or natural '
      '(0) terminal suboperations A=unfixed attention B28..39, G=SiLU gates B31..33, U=up B31..33, '
      'O=other MLP B28..30,34..39. Preserve skip path. Shapley shares plus frozen response. '
      'Primary remove G+U response loss projection >=.10 lower>0 on flower-fruit and genus interaction '
      'both frames and precisions. Secondary frozen slope64/block removal and restore gain >=.05 each '
      'lower>0 and slope loss beats active by .05 lower>0. B34/9998 clamped to self vs matched '
      'same delta on neighbor 9999 scaled by down norms, RMS ratio .95..1.05, '
      'loss and excess >=.05 lower>0 both contrasts both forms both precisions. Native z and first 15 '
      'scores exact for baseline and fixed, FP32 terminal max drift <1e-4 vs P4491. Report actual '
      'applied BF16 head mismatch across parts (<.05 relative aggregate). Seed4475 family 4000. '
      'No parameter changes. CUDA 2700s 72MiB.',
      dict(parent=PAR,arms=ARMS),['p4492_predict.py'],True)
def attcut(x,l):
    # x=[batch,arm,hidden], before O. Leave only the fixed head intervention.
    if l in HEAD:
        k=128*HEAD[l];s=x[:,2:18:2,k:k+256].clone()
    x[:,2:18:2]=x[:,0:1].clone()
    if l in HEAD:x[:,2:18:2,k:k+256]=s
    return x
def slopes(t,ml,l):
    if l in (31,32,33):
        ids=np.load(field.D/f'unit{l}.npz')['ids']
        return t.tensor(ids[:2],device='cuda',dtype=t.long)
    if l==34:return ml.down_proj.weight[:,9998:10000].float().norm(dim=0)
def product(t,ml,x,l,sel,unit,amp):
    a=ml.act_fn(ml.gate_proj(x));u=ml.up_proj(x)
    if l in (31,32,33):
        # G frozen where bit 2 absent. U frozen where bit 4 absent.
        for off in [2,6,10,14]:a[:,off:off+2]=a[:,:1].clone()
        for off in [2,10]:u[:,off:off+4]=u[:,:1].clone()
    z=a*u
    if l in (31,32,33):
        for r,s0 in zip([idx('slope'),idx('active')],sel):
            z[:,r,s0]=z[:,0,s0]
        r=idx('restore');s0=sel[0]
        keep=z[:,r,s0].clone()
        z[:,r]=z[:,0];z[:,r,s0]=keep
    else:
        z[:,2:10]=z[:,:1].clone()
    if l==34:
        # Only the two single-unit interventions start here.
        r,w=idx('unit'),idx('sham')
        diff=z[:,0,9998].float()-z[:,r,9998].float()
        z[:,r,9998]=z[:,0,9998]
        old=z[:,w,9999].float().clone()
        z[:,w,9999]=old+diff*sel[0]/sel[1]
        amp.append(t.stack([diff*sel[0],(z[:,w,9999].float()-old)*sel[1]],1))
        unit.append(z[:,:L,9998].clone())
    return ml.down_proj(z)
def extend(t,net,layer,X,meta,cache,l,unit,amp):
    att=layer.self_attn;keep=[]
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
    y=X+att.o_proj(attcut(t.cat(keep),l))
    sel=slopes(t,layer.mlp,l)
    return t.cat([r+product(t,layer.mlp,layer.post_attention_layernorm(r),l,sel,unit,amp) for r in y.split(80)])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    cases92(q);wrt=fixed(q);save(D/'source.json',dict(prediction=PAR,ref=REF92,grid=digest(q)))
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
            disk(D);cache=[];att_dose=[];unit=[];amp=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<28:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                    if l==27:X=t.cat(ends,1).transpose(0,1).float().contiguous()
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                sel=slopes(t,ml,l)
                if l in HEAD:
                    d=t.tensor(np.split(wrt,2,axis=1)[int(l==30)],dtype=t.float32,device='cuda')
                actual_head=[]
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
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H
                        heads[2:,:,sl]=(H-d[ix])[None]
                        actual_head.append(H-heads[2,:,sl].float())
                        att_dose.append((heads[:,:,sl].float()-H).square().sum(2).T)
                        pin=heads[:,:,sl.start:adj.stop].transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(attcut(pack(heads),l));mid=layer.post_attention_layernorm(pre0)
                    M=product(t,ml,mid,l,sel,unit,amp)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l in HEAD:
                    actual0=t.cat(att_dose).cpu().numpy()
                    np.save(D/f'applied{l}.npy',t.cat(actual_head).cpu().numpy())
                    np.save(D/f'dose{l}.npy',actual0)
                if l==34:
                    np.save(D/'unit.npy',old.bits(t.cat(unit)));np.save(D/'amp.npy',t.cat(amp).cpu().numpy())
                unit=[];amp=[]
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,unit,amp)
                if l==34:
                    np.save(D/'unit32.npy',t.cat(unit).cpu().numpy());np.save(D/'amp32.npy',t.cat(amp).cpu().numpy())
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                cache.clear();log('B'+str(l),l+1,41)
        raw=base.util.logits(t,net,native.contiguous())
        need(np.isfinite(raw[:,:,:11]).all(),'scores')
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)

def decompose(x):
    d={'skip':x[0]}
    for j,name in enumerate(['att','gate','up','rest']):
        b0=1<<j
        d[name]=sum((x[k+b0]-x[k])/(4*math.comb(3,k.bit_count())) for k in range(16) if not k&b0)
    need(np.allclose(sum(d.values()),x[15]),'sum')
    d['mlp31']=d['gate']+d['up']
    return d
def readout92(mode):
    y=center(np.load(D/'scores.npz')[mode])
    return {k:y[:,1]-y[:,i] for i,k in enumerate(ARMS)}
def qc(q):
    x=fixed(q);z=np.hstack([np.load(D/f'applied{l}.npy') for l in HEAD]).astype(float)
    need(all(np.all(d[:,2:]==d[:,2:3]) and np.array_equal(d[:,2],np.load(fac.D/f'dose{l}.npy')[:,fac.idx('devNoPart')])
             for l in HEAD for d in [np.load(D/f'dose{l}.npy')]),'actual intervention')
    rms=lambda a:float(np.linalg.norm(a)/np.linalg.norm(x))
    mismatch=rms(z-z[np.arange(len(x))^4])
    need(mismatch<.05,'paired dose')
    a=np.load(D/'scores.npz');ref=np.load(fac.D/'scores.npz')
    new=[0,1,idx('c15')];old=[0,1,fac.idx('devNoPart')]
    need(np.array_equal(a['native'][:,new,:15],ref['native'][:,old,:15]),'bf16')
    drift=float(np.max(abs(a['tail32'][:,new]-ref['tail32'][:,old])))
    need(drift<1e-4,'float32')
    u=np.load(D/'unit.npy')
    need(np.array_equal(u[:,new],np.load(fac.D/'unit.npy')[:,old]),'unit')
    for v in [u,np.load(D/'unit32.npy')]:
        need(np.array_equal(v[:,0],v[:,idx('unit')]) and np.array_equal(v[:,idx('sham')],v[:,idx('c15')]),'clamps')
    return dict(mismatch=mismatch,relative=rms(z-x),drift=drift)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=cases92(q);out={'qc':qc(q)};f=fam(q)
    summary=[];tab=[];raw=np.load(D/'scores.npz')['native']
    votes=b.color(raw.reshape(-1,16),q).reshape(-1,L)
    for j,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],field=r['field'],**{k:int(votes[j,u]) for u,k in enumerate(ARMS)}))
    for mode,tag in [('native',''),('tail32','32')]:
        z=out[mode]={};v=readout92(mode);amp=np.load(D/f'amp{tag}.npy').astype(float)
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);r=z[frame]={}
            dose=float(np.linalg.norm(amp[sl,1])/np.linalg.norm(amp[sl,0]))
            r['rms']=dose
            for name,fn in [('record',lambda x:x),('part',bypart),('interaction',cross)]:
                d={k:fn(x[sl]) for k,x in v.items()};target=d['c15']
                P=lambda x:align(x,target,f)
                shares={k:P(x) for k,x in decompose([d['c'+str(c)] for c in range(16)]).items()}
                results={k:dict(loss=P(target-x),R=fitstat(target,x,target*0,f)['R']) for k,x in d.items()}
                tests=dict(middle=P(target-d['c9']),slope=P(target-d['slope']),better=P(d['active']-d['slope']),
                           restore=P(d['restore']-d['c9']),unit=P(target-d['unit']),matched=P(d['sham']-d['unit']))
                ok=lambda k,level:tests[k][0]>=level and tests[k][1]>0
                passes=dict(middle=ok('middle',.1),slope=all(ok(k,.05) for k in ['slope','better','restore']),
                         unit=.95<=dose<=1.05 and ok('unit',.05) and ok('matched',.05))
                r[name]=dict(share=shares,arms=results,tests=tests,passed=passes)
                summary.append(dict(frame=frame,mode=mode,metric=name,dose=dose,
                        **{k:p[0] for k,p in shares.items()},**{k:p[0] for k,p in tests.items()}))
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
