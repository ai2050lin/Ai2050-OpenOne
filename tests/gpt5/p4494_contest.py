"""Prospective frozen O-normalized 170-way name competition and matched causal ablations."""
from p4494_base import *
import p4494_pool as pool,p4494_reverse as mat
ROOT=BASE/'contest';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='43321cd4ee32c23366d2fc29d0e2b4c37f035f7eb4690d1b8e59380ac3a8936f'
ARMS=['base','self','fixed','own','true','sibling']+pool.KEYS+['sOwn','sLocal','sMean','bOwn','bLocal','bMean']
L=len(ARMS);idx=ARMS.index
need(L==23,'layout')
def prior():pool.prior();checkmod(pool,PAR)
def design():
    return plan94(__file__,'contest','等 O 剂量下一百七十选一的异名响应与末位及 B34 因果复核',
       '预测最像本人的物名在实际干预下比共享映射、其他题映射和物名向量更接近本人，且移去特定导数路径可预报真实钳制损失。',
       '同一接收题全部候选先按两头各自 O 后配平。冻结首选才干预。另测真实异名与同属误配，钳制末位自身项或 B34 乘积。',
       'New GPU interventions after frozen local-ten nearest vs meanPart, otherState, afterO and prefix V. '
       'Ten centered scores. Compare squared errors vs own in same recipient. Require >=.60 paired wins '
       'and >=.10 pooled error reduction lower>0 vs each, both wordings and precisions. No inference on '
       'unmeasured full pool. Identity from pool separately. Test true vs opposite-name congener after O '
       'alignment: local accuracy >=.75 gain>=.05 lower>0 over meanPart and always. '
       'Causal component pretest: remove last self value*weight change B28..39, or B34 MLP changes, '
       'all while holding both pins and adjacent controls. Predict 10-vector change of each donor-minus-own '
       'for fixed local and mean selections in aggregate by ablated J minus J, R>.10 lower>0 both frames '
       'and precisions per component. Also save BF16 clean target heads for old upstream rounding audit. Actual O RMS per arm/head vs own [.95,1.05], exact first 15 native '
       'fields and max tail32 drift <1e-4 on 3 fixed common arms. Family4000 seed4475 CUDA 2700s 72MiB.',
       dict(arms=ARMS,pool=PAR),['p4494_margin.py','p4494_contrast.py','p4494_matrix.py','p4494_reverse.py','p4494_pool.py'],True)
def prepare(q):
    crosscheck(q)
    p=np.load(pool.D/'choices.npz')
    v=vectors(q)[:,0]
    ids=np.arange(N)
    # Truth and sibling interventions are evaluation-only comparators.
    columns=[ids,ids^1,ids^3]+[p[k] for k in pool.KEYS]+[ids,p['local'],p['meanPart']]*2
    own=pool.normed(v[:,None],v[np.stack(columns,axis=1)],pool.gram())
    return np.concatenate([fixed(q)[:,None],own],axis=1).astype('f')
def product(t,ml,x,l,sel,unit,amp):
    if l!=34:return ml(x)
    z=ml.act_fn(ml.gate_proj(x))*ml.up_proj(x)
    z[:,20:23]=z[:,:1].clone()
    unit.append(z[:,:L,9998].clone())
    return ml.down_proj(z)
def attcut(t,x,q,k,v,last,val,mask,reg,l,scale,doses):
    group=[0,17,18,19]
    q=q[:,:,group].float();last=last[:,:,group].float();val=val[:,:,group].float()
    scores=q@k.float().transpose(-2,-1)
    scores[:,:,:,-1]=(q*last).sum(-1)
    w=(scores*scale).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
    v0=w[:,:,:,-1:]*val
    delta=v0[:,:,1:]-v0[:,:,:1]
    if l in HEAD:delta[:,HEAD[l]:HEAD[l]+2]=0
    delta=delta.transpose(1,2).reshape(len(x),3,-1)
    old=x[:,17:20].float().clone()
    x[:,17:20]=old-delta
    doses.append((old-x[:,17:20].float()).norm(dim=2))
    return x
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
    sel=None
    return t.cat([r+product(t,layer.mlp,layer.post_attention_layernorm(r),l,sel,unit,amp) for r in y.split(80)])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    crosscheck(q);wrt=prepare(q);save(D/'source.json',dict(path=PAR,ref=REF92,grid=digest(q)))
    np.save(D/"vectors.npy",wrt)
    t,old,log=runner(D)
    rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=[None]*len(rows)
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
                sel=None
                if l in HEAD:
                    d=t.tensor(np.split(wrt,2,axis=2)[int(l==30)],dtype=t.float32,device='cuda')
                actual_head=[];origin=[]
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
                        origin.append(H.clone())
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H
                        heads[2:,:,sl]=(H[:,None]-d[ix]).transpose(0,1)
                        actual_head.append(H[:,None]-heads[2:,:,sl].transpose(0,1).float())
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
                    np.save(D/f'H{l}.npy',t.cat(origin).cpu().numpy())
                    actual0=t.cat(att_dose).cpu().numpy()
                    np.save(D/f'applied{l}.npy',t.cat(actual_head).cpu().numpy())
                    np.save(D/f'dose{l}.npy',actual0)
                if l==34:
                    np.save(D/'unit.npy',old.bits(t.cat(unit)))
                np.save(D/f'at{l}.npy',t.cat(doses).cpu().numpy());doses=[];unit=[];amp=[]
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,unit,amp,reg,d,doses)
                np.save(D/f'fp{l}.npy',t.cat(doses).cpu().numpy())
                if l==34:
                    np.save(D/'unit32.npy',t.cat(unit).cpu().numpy())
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

def forecast(q,d):
    maps={k:np.load(mat.D/(k+'.npy')).astype(float) for k in ['full','noS','no34']}
    J=maps['full']
    A=np.stack([J[:DEV][np.arange(DEV)//4%2==p].mean(0) for p in range(2)])
    v={k:ten(applyJ(y[DEV:],d)) for k,y in maps.items()}
    v['shared']=ten(applyJ(A[np.arange(N)//4%2],d))
    # Inputs are subtracted from each natural head. Score change is negative J times dose.
    return {k:-a for k,a in v.items()}
def errors(v):
    return ((v[:,1:]-v[:,:1])**2).sum(-1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=crosscheck(q);f=fam(q);raw=np.load(D/'scores.npz')
    ref=np.load(trial.D/'scores.npz')
    need(np.array_equal(raw['native'][:,:3,:15],ref['native'][:,:3,:15]),'fixed arm')
    drift=float(abs(raw['tail32'][:,:3]-ref['tail32'][:,:3]).max())
    need(drift<1e-4,'precision')
    G=pool.gram()
    d=np.load(D/'vectors.npy')
    need(np.allclose(d,prepare(q),atol=1e-8,rtol=1e-6),'inputs')
    # Skip first fixed signal. Columns 0,1,2 here are own, true and other.
    d=d[:,1:].astype(float)
    for suff in ['','32']:
        u=np.load(D/f'unit{suff}.npy')
        need((u[:,20:23]==u[:,:1]).all(),'clamp')
    stats0=dict(drift=drift);doses=[]
    for j,l in enumerate(HEAD):
        x=np.load(D/f'applied{l}.npy')[:,1:].astype(float);a=pool.normO(x,G[j])[:,:,0]
        actual=np.sqrt((a*a).sum(0));doses.append((actual/actual[0]).tolist())
        need(np.allclose(x[:,[0,3,4]],x[:,14:17],atol=0,rtol=0) and np.array_equal(x[:,14:17],x[:,17:]),'matched')
    need(np.abs(np.array(doses)-1).max()<=.05,'O norm')
    stats0['dose']=doses
    pre=forecast(q,d);tab=[];summary=[]
    votes=b.color(raw['native'].reshape(-1,16),q).reshape(-1,L)
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],noun=row['noun'],**{k:int(votes[i,j]) for j,k in enumerate(ARMS)}))
    for mode in MODES:
        actual=ten(center(raw[mode][:,3:]))
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i)
            r=stats0.setdefault(mode,{})[frame]={}
            y=actual[sl]
            a=errors(y);label=a[:,1]-a[:,0]
            own=hit(gap(pre['full'][sl,:3]),label)
            r['binary']=dict(local=aggregate(own,f))
            for k,w in [('always',np.ones(HOLD)),('shared',gap(pre['shared'][sl,:3]))]:
                v=hit(w,label)
                r['binary'][k]=aggregate(v,f);r['binary'][k+'Gain']=aggregate(own-v,f)
            r['binary_pass']=r['binary']['local'][0]>=.75 and all(r['binary'][k+'Gain'][0]>=.05 and
                     r['binary'][k+'Gain'][1]>0 for k in ['always','shared'])
            live=a[:,2]
            for j,k in enumerate(ARMS[4:17]):
                loss=a[:,j]
                paired=aggregate((match.signs(loss-live)+1)*.5,f)
                gain=ratio((loss-live).reshape(85,8).sum(1),loss.reshape(85,8).sum(1),f)
                w=r[k]=dict(mean=float(loss.mean()),win=paired,gain=gain,
                      passed=bool(paired[0]>=.6 and gain[0]>=.10 and gain[1]>0))
                summary.append(dict(mode=mode,frame=frame,candidate=k,mse=w['mean'],win=paired[0],gain=gain[0],low=gain[1]))
            r['main_pass']=all(r[k]['passed'] for k in ['meanPart','otherState','afterO','V'])
            w=r['causal']={}
            ix=[0,3,4]
            def diff(v):return v[:,1:]-v[:,:1]
            for k,start in [('noS',14),('no34',17)]:
                delta=diff(y[:,start:start+3])-diff(y[:,ix])
                pred0=diff(pre[k][sl][:,ix])-diff(pre['full'][sl][:,ix])
                rr=fitstat(delta,pred0,delta*0,f)['R']
                w[k]=dict(R=rr,passed=bool(rr[0]>.1 and rr[1]>0),
                    ablated=fitstat(diff(y[:,start:start+3]),diff(pre[k][sl][:,ix]),diff(pre['full'][sl][:,ix]),f))
            r['vectors']=fitstat(diff(y[:,:14]),diff(pre['full'][sl,:14]),diff(pre['shared'][sl,:14]),f)
    return stats0,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
