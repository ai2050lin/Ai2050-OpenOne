"""P4493. Conditional rescue and removal of native B34 groups, source-specific terminal attention."""
from p4493_base import *
import p4493_trace as tr
ROOT=BASE/'trial';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='fa21774afd8ada7bcbfb53ca51d050ddcd4d871ea6700d4cb5636c25a331f56c'
ARMS=['base','self','full','b34','unit']+tr.CAND+['rotate','noColour','joint']+tr.POS+['eqPrev','noN']
L=len(ARMS);idx=ARMS.index
need(L==23,'layout')
def prior():tr.prior();checkmod(tr,PAR)
def design():
    return plan93(__file__,'trial','B34 单元群交叉救援与同剂量的末位自注意力检验',
       '开发属确定的 64 个单元可恢复十色差异，非物名响应包含末位自注意力。',
       '同题只留和只去指定单元，旋转同幅对照。钳制末位或前缀项，拆开 V 和注意力权重，匹配紧邻单位置的干预强度。',
       'P4493 trace predictions frozen. yB-yU excluding 9998. B34 remove and rescue '
       'colour group require .10 attenuation and recovery, gain>=.05 lower>0 over max controls tested separately '
       '(active, tangent energy, random and rotated down response) for recovery. 10 centered scores. '
       'Terminal self contribution relative to previous nonname yOnlyN-yFull: projection>=.5 lower>.4 '
       'and attenuation gap>=.10 lower>0 over previous position with same pre-O RMS. '
       'Report actual per-token RMS match and require [.95,1.05] aggregate including rotated MLP. '
       'Primary part and genus interaction and both wordings. Precision-specific claim requires original '
       'corresponding trace qualification. Additional controls and native consistency descriptive. '
       'Per-arm precomputed JVP R>.1 lower>0 vs zero part and interaction for predictive test. '
       'Exact first 15 BF16, tail32 drift<1e-4. Family 4000 seed4475. CUDA 2700s 72MiB.',
       dict(trace=PAR,arms=ARMS),['p4493_predict.py','p4493_trace.py'],True)
def regions(t,rows):
    return t.tensor(tr.regions(rows),device='cuda',dtype=t.float32)
def attcut(t,x,q,k,v,last,val,mask,reg,l,scale,doses):
    # Only terminal source changes. No attention redistribution. The two pin pairs remain unchanged.
    h=len(x);start=idx('onlyN')
    choose=[0]+list(range(start,L))
    q=q[:,:,choose].float();last=last[:,:,choose].float();val=val[:,:,choose].float()
    scores=q@k.float().transpose(-2,-1)
    scores[:,:,:,-1]=(q*last).sum(-1)
    w=(scores*scale).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
    dv=w[:,:,:,-1:]*val
    ds=dv[:,:,1:]-dv[:,:,:1]
    delta=w[:,:,1:]-w[:,:,:1]
    bypos=(delta*reg[:,None,[0,4,2,3,1,5,4,4,4,5,0]])@v.float()
    remove=bypos.clone()
    remove[:,:,0]=((delta[:,:,:1]*(1-reg[:,None,0:1]))@v.float()+ds[:,:,:1]-delta[:,:,:1,-1:]*v[:,:,-1:].float()).squeeze(2)
    remove[:,:,1]=ds[:,:,1]
    remove[:,:,6]=w[:,:,7,-1:]*(val[:,:,7]-val[:,:,0])
    remove[:,:,7]=delta[:,:,7,-1:]*val[:,:,0]
    remove[:,:,8]=ds[:,:,8].roll(1,-1)
    # Previous-position direction from same noS pre-clamp state. Match aggregate head-space norm per row.
    remove[:,:,9:10]=(delta[:,:,1:2]*reg[:,None,5:6])@v.float()
    if l in HEAD:remove[:,HEAD[l]:HEAD[l]+2]=0
    remove=remove.transpose(1,2).reshape(h,L-start,-1)
    n=lambda x:x.norm(dim=-1,keepdim=True)
    remove[:,9]*=n(remove[:,1])/n(remove[:,9]).clamp_min(1e-16)
    orig=x[:,start:].float().clone()
    x[:,start:]=orig-remove
    doses.append(t.stack([n(remove),n(orig-x[:,start:].float())],-1).squeeze(-2))
    return x
def product(t,ml,x,l,sel,unit,amp):
    if l!=34:return ml(x)
    z=ml.act_fn(ml.gate_proj(x))*ml.up_proj(x)
    z[:,3]=z[:,0]
    z[:,4,9998]=z[:,0,9998]
    for j,u in enumerate(sel):
        z[:,5+j]=z[:,0];z[:,5+j,u]=z[:,2,u]
    z[:,10,9998]=z[:,0,9998];z[:,10,sel[0]]=z[:,0,sel[0]]
    z[:,11]=z[:,5];z[:,11,9998]=z[:,2,9998]
    unit.append(z[:,:L,9998].clone())
    M=ml.down_proj(z)
    base=M[:,0].float();d=M[:,5].float()-base
    M[:,9]=base+d.roll(1,-1)
    amp.append((M[:,5:10].float()-base[:,None]).norm(dim=-1))
    return M
def slopes(t,ml,l):
    if l==34:return t.tensor(np.load(tr.D/'ranking.npz')['ids'],device='cuda')
def extend(t,net,layer,X,meta,cache,l,unit,amp,reg,d,doses):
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
        keep.append(attcut(t,out,q0,k,v,k0,v0,mask,reg[8*i:8*i+8],l,att.scaling,doses))
    y=X+att.o_proj(t.cat(keep))
    sel=slopes(t,layer.mlp,l)
    return t.cat([r+product(t,layer.mlp,layer.post_attention_layernorm(r),l,sel,unit,amp) for r in y.split(80)])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    cases92(q);wrt=fixed(q);save(D/'source.json',dict(path=PAR,ref=REF92,grid=digest(q)))
    t,old,log=runner(D)
    rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=regions(t,rows)
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D);cache=[];att_dose=[];unit=[];amp=[];doses=[]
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
                    heads=attcut(t,heads.transpose(0,1).contiguous(),q1.permute(1,2,0,3),K,V,k1.permute(1,2,0,3),v1.permute(1,2,0,3),mask,reg[ix],l,att.scaling,doses).transpose(0,1)
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    M=product(t,ml,mid,l,sel,unit,amp)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l in HEAD:
                    actual0=t.cat(att_dose).cpu().numpy()
                    np.save(D/f'applied{l}.npy',t.cat(actual_head).cpu().numpy())
                    np.save(D/f'dose{l}.npy',actual0)
                if l==34:
                    np.save(D/'unit.npy',old.bits(t.cat(unit)));np.save(D/'amp.npy',t.cat(amp).cpu().numpy())
                np.save(D/f'at{l}.npy',t.cat(doses).cpu().numpy());doses=[];unit=[];amp=[]
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,unit,amp,reg,d,doses)
                np.save(D/f'fp{l}.npy',t.cat(doses).cpu().numpy())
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

def verify(q):
    a=np.load(D/'scores.npz');b0=np.load(link.D/'scores.npz')
    new=[0,1,2,3,4];old=[0,1,2,13,6]
    need(np.array_equal(a['native'][:,new,:15],b0['native'][:,old,:15]),'native')
    drift=float(np.max(abs(a['tail32'][:,new]-b0['tail32'][:,old])))
    need(drift<1e-4,'tail')
    for l in HEAD:need(np.array_equal(np.load(D/f'applied{l}.npy'),np.load(link.D/f'applied{l}.npy')),'head')
    for tag in ['','32']:
        unit=np.load(D/f'unit{tag}.npy')
        need(np.array_equal(unit[:,new],np.load(link.D/f'unit{tag}.npy')[:,old]),'base34')
        need(np.array_equal(unit[:,11],unit[:,2]) and np.all(unit[:,3:9]==unit[:,0:1]),'group exclusivity')
    return drift
def effects(v):
    col=lambda k:v[:,idx(k)]
    z=dict(remaining=col('b34')-col('unit'),delete=col('noColour')-col('unit'),
           synergy=col('unit')-col('full')-col('colour')+col('joint'))
    for k in tr.CAND+['rotate']:z[k]=col('b34')-col(k)
    for k in tr.POS+['eqPrev','noN']:z[k]=col(k)-col('full')
    return z
def table(d,p,f,fn):
    x={k:fn(ten(v)) for k,v in d.items()}
    preds={k:fn(ten(v)) for k,v in p.items()}
    a=x['remaining'];u=x['onlyN']
    rescue={k:align(x[k],a,f) for k in tr.CAND+['delete','rotate','synergy']}
    gains={k:align(x['colour']-x[k],a,f) for k in tr.CAND[1:]+['rotate']}
    att={k:align(x[k],u,f) for k in tr.POS+['eqPrev','noN']}
    margin=align(x['noS']-x['eqPrev'],u,f)
    forecasts={k:fitstat(x[k],v,x[k]*0,f)['R'] for k,v in preds.items()}
    def ok(v,a0,b0=0):return v[0]>=a0 and v[1]>b0
    passed=dict(mlp=ok(rescue['colour'],.1) and ok(rescue['delete'],.1) and all(ok(v,.05) for v in gains.values()),
         terminal=ok(att['noS'],.5,.4) and ok(margin,.1),forecast={k:ok(v,.1) for k,v in forecasts.items()})
    return dict(rescue=rescue,gains=gains,positions=att,margin=margin,forecasts=forecasts,passed=passed)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=cases92(q);f=fam(q)
    a=np.load(D/'scores.npz');o=dict(drift=verify(q));tab=[];summary=[]
    votes=b.color(a['native'].reshape(-1,16),q).reshape(-1,L)
    for j,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],field=r['field'],**{k:int(votes[j,u]) for u,k in enumerate(ARMS)}))
    p=tr.loadterms()
    pred={k:p[k] for k in tr.CAND};pred.update({k:p['all']-p[k] for k in tr.POS if k!='spin'})
    parent=read(tr.D/'conclusion.json')
    for key,tag,prefix in [('native','','at'),('tail32','32','fp')]:
        y=center(a[key]);amp=np.load(D/f'amp{tag}.npy').astype(float)
        dose=np.stack([np.load(D/f'{prefix}{l}.npy') for l in range(28,40)]).astype(float)
        qualification={k:all(parent[k][key][v]['passed'] for v in FRAMES) for k in ['remaining','nonname']}
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);r=o.setdefault(key,{})[frame]={}
            amp0=np.linalg.norm(amp[sl],axis=0)
            norm0=np.sqrt((dose[:,sl]**2).sum((0,1)))
            r['amp']=(amp0/amp0[0]).tolist()
            r['positions']=(norm0/norm0[1]).tolist()
            doseok=dict(mlp=bool(.95<=r['amp'][-1]<=1.05),terminal=bool(.95<=r['positions'][9][1]<=1.05))
            r['doseok']=doseok
            r['qualified']=qualification
            d=effects(y[sl])
            for name,fn in [('record',lambda z:z),('part',bypart),('interaction',cross)]:
                z=r[name]=table(d,{k:v[sl] for k,v in pred.items()},f,fn)
                summary.append(dict(frame=frame,mode=key,metric=name,**{k:v[0] for k,v in z['rescue'].items()},
                     **{k:v[0] for k,v in z['positions'].items()},**{'R'+k:v[0] for k,v in z['forecasts'].items()}))
            for t0,k in [('mlp','remaining'),('terminal','nonname')]:
                r[t0+'_pass']=doseok[t0] and qualification[k] and all(r[v]['passed'][t0] for v in ['part','interaction'])
    return o,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
