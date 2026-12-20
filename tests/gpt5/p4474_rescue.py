"""P4474. End-of-prompt factorial clamps. Inject equal projected norm, opposing signs across name types."""
import p4474_forecast as f
from p4474_forecast import (m,np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
    natural,make,threadpool_limits,delta,floats,check_write,parent,HUES)
ROOT=BASE/'rescue';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='fb660abd8f019b3321647c08d15a9dc79d5cc0ecf700471880e90847dc58aef0'
ARMS=['base']+[j+'_'+mode for j in ['A','M','AM','energy','random'] for mode in ['mid','alias','wrong']]
ARMS+=['AM_peer','AM_self','AM_unscaled','AM_midZ','AM_aliasZ','AM_wrongZ','AM_peerZ']
RULE=('Exposed same-colour 40 dyads. Frozen cross-family 8 heads A or 1024 MLP units M, joint AM vs energy joint '
 'and random joint. Clamp at query last pre-O and pre-down only to natural pair midpoint per name type '
 'or add true or inverted other-name species half difference scaled separately per layer/branch to match '
 'W-projected own half-gap norm (zero if donor zero). Actual BF16 clamp minus rounded midpoint in FP32 W norm '
 'RMS within 5% each of own dose and alias vs wrong. Full same-script peer swap and exact self control, '
 'unscaled alias, reset native B34 U9998 alone after AM. Base, self historical state and scores parity. '
 'Primary joint R=1-sum squared centered 11-logit deviation from natural / midpoint deviation. Need midpoint '
 'RMS L2>.5, R(alias)>=.20, paired lower95 >0 for saving vs midpoint and wrong, both transfer directions '
 'positive vs midpoint. Report gain vs energy, no superiority unless paired lower>0. Same tests on hs33, '
 'gap and U9998 secondary. Track full-vocab first change, not durable edit. Compare reset, do not conflate '
 'surviving original answer with unchanged scores. 4000 dyad resamples 4474 fixed folds. '
 'Qwen3 CUDA BF16 11GiB, host 9GiB, disk 3GiB, 2400s.')
def design():
    _,q,s=late.design()
    return make(__file__,'rescue','P4474 跨名称同色物种的原生连接扣除、反向及等剂量复原',
        '跨名称的物种差可恢复由移除物种差而受损的原生颜色分数。',
        '同色二物先取同类名称的中点，再写入另一类名称区分二物的分量，对比等长反向。',RULE,q,
        dict(ref=REF,ids=s['ids'],seed=4440,arms=ARMS),['p4474_native.py','p4474_forecast.py'],True,
        list(range(12,41)),'Saved hs12, clamp O/down input native heads/units, last prompt only, U9998 and logits.')
def prior():
    need(file_sha(f.D/'index.json')==REF,'forecasts')
    b.prior(f);f.prior()
def memberships(ix,l,j):
    w=40 if j=='A' else 17408
    out={}
    for kind,ext in [('AM',''),('energy','Energy'),('random','Random')]:
        key=ix[j+ext]
        r,c=np.where((key//w+12)==l)
        if not len(r):continue
        mask=np.zeros((40,w),bool);mask[r,key[r,c]%w]=True
        mask=np.repeat(mask,4,axis=0)
        if j=='A':mask=np.repeat(mask,128,axis=1)
        out[kind]=mask
    return out
def addresses(t,device,projection,l,j,ix,ids,dose):
    selections=memberships(ix,l,j)
    edits={}
    if not selections:return edits
    x0=np.load(m.D/f'{l}{j}.npz')['x'][ids]
    x=t.from_numpy(floats(x0)).to(device)
    w=projection.weight.float()
    idx=t.arange(len(ids),device=device)
    mid=(x+x[idx^2])*.5;d=x-mid
    for name,v in selections.items():
        mask=t.from_numpy(v).to(device)
        def norm(z):return ((z*mask)@w.T).norm(dim=1,keepdim=True)
        target=norm(d)
        other=target[idx^1]
        coef=t.where(other>0,target/other,0)
        plus=d[idx^1]*coef
        dtype=t.bfloat16
        values=dict(mid=mid.to(dtype),alias=(mid+plus).to(dtype),wrong=(mid-plus).to(dtype),
            self=x.to(dtype),peer=x[idx^2].to(dtype),unscaled=(mid+d[idx^1]).to(dtype))
        stats=t.cat([norm(values[g].float()-values['mid'].float()) for g in ['self','alias','wrong']]+
                       [target,other,coef],1)
        dose[str(l)+j+'_'+name]=stats.cpu().numpy()
        need(t.isfinite(stats).all().item(),'dose finite')
        for a in ARMS[1:]:
            tag,mode=a.split('_')
            if (tag==name or (name=='AM' and tag==j)):
                edits[a]=(mask,values[mode.rstrip('Z')])
    return edits
def logits(t,net,hs):
    vals=[]
    for x in hs.transpose(0,1):
        out=[]
        for v in x.split(64):
            y=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float()
            z,idx=y.topk(2,1)
            grp=t.stack([t.logsumexp(y[:,j],1) for j in net.hues],1)
            out.append(t.cat([grp,idx,z,t.logsumexp(y,1,keepdim=True)],1))
        vals.append(t.cat(out).cpu().numpy())
    return np.stack(vals,1)
def run(q,s):
    t,old,log=m.n.runner(D,2400,11)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];ids=s['ids'];size=len(rows)
    need(size==160 and s['arms']==ARMS,'alignment')
    save(D/'questions.json',q)
    ix=dict(np.load(f.D/'index.npz'));dose={}
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        h=t.from_numpy(np.load(m.D/'prefix12.npy',mmap_mode='r')[ids]).view(t.bfloat16).cuda()
        fields=[[v] for v in h.split(8)]
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,size,8)]
        for l in range(12,40):
            hs=[];units=[]
            if l%5==2:check_write(D,2**30)
            with net.block(l) as layer:
                handles=[]
                def pre(edits):
                    def hook(_,args):
                        z=args[0]
                        if a in edits:
                            mask,v=edits[a]
                            z[:,-1]=t.where(mask[cut],v[cut],z[:,-1])
                        return (z,)
                    return hook
                def track(_,args):
                    v=args[0][:,-1,9998]
                    if a.endswith('Z'):v.copy_(tr[0])
                    tr.append(v.clone())
                    return args
                if l in LS:
                    for key,mod in [('A',layer.self_attn.o_proj),('M',layer.mlp.down_proj)]:
                        patch=addresses(t,'cuda',mod,l,key,ix,ids,dose)
                        if patch:handles.append(mod.register_forward_pre_hook(pre(patch)))
                if l==34:handles.append(layer.mlp.down_proj.register_forward_pre_hook(track))
                for j,(mask,rot) in enumerate(meta):
                    cut=slice(j*8,j*8+8);X=fields[j];tr=[]
                    if l==12:X=X*len(ARMS)
                    for i,a in enumerate(ARMS):X[i]=old.apply(layer,X[i],mask,rot)
                    fields[j]=X
                    if tr:units.append(t.stack(tr,1))
                    if l in [24,28,29,30,31,32,33,34,39]:hs.append(t.stack([x[:,-1] for x in X],1))
                for handle in handles:handle.remove()
            if hs:np.save(D/f'last{l+1}.npy',old.bits(t.cat(hs)))
            if units:np.save(D/'units.npy',old.bits(t.cat(units)))
            log('B'+str(l),l-11,29)
        np.savez(D/'dose.npz',**dose)
        del fields
        np.save(D/'scores.npy',logits(t,net,t.cat(hs)));log('done',29,29)
def doses():
    out={}
    with np.load(D/'dose.npz') as archive:
        for name in ['A','M','AM','energy','random']:
            keep=[x.astype(float) for key,x in archive.items() if (
                key.endswith(name+'_AM') if name in ('A','M') else key.endswith('_'+name))]
            z=np.stack(keep);rms=np.sqrt((z[:,:,:3]**2).sum(0).mean(0))
            ratios=[rms[1]/rms[0],rms[2]/rms[0],rms[1]/rms[2]]
            out[name]=dict(rms=rms.tolist(),ratios=ratios,max_coef=float(z[:,:,5].max()),
                            zero=int(((z[:,:,3]>0)&(z[:,:,4]==0)).sum()),ok=bool(max(abs(x-1) for x in ratios)<=.05))
    return out
def evaluate(x):
    err=((x-x[:,0:1])**2).sum(2)
    summary={};pairs=[]
    for label in ['A','M','AM','energy','random']:
        mid,right,wrong=[err[:,ARMS.index(label+'_'+mode)] for mode in ['mid','alias','wrong']]
        r=1-right.sum()/mid.sum() if mid.sum() else 0
        rmse=np.sqrt(mid.mean());gain=ci(mid-right);anti=ci(wrong-right)
        sub=[float(1-right[i::2].sum()/mid[i::2].sum()) if mid[i::2].sum() else None for i in range(2)]
        summary[label]=dict(mid=float(rmse),R=float(r),Rwrong=float(1-wrong.sum()/mid.sum()) if mid.sum() else None,
          gain=gain,anti=anti,by_name=sub,
          passes=bool(rmse>.5 and r>=.2 and gain[1]>0 and anti[1]>0 and all(v is not None and v>0 for v in sub)))
    summary['adv']=ci(err[:,ARMS.index('energy_alias')]-err[:,ARMS.index('AM_alias')])
    summary['residual_rms']={a:float(np.sqrt(err[:,i].mean())) for i,a in enumerate(ARMS)}
    return summary
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];raw=np.load(D/'scores.npy');z=floats(np.load(D/'units.npy')).astype(float)
    need(raw.shape==(160,len(ARMS),16) and np.isfinite(raw).all() and read(D/'questions.json')==q,'shape')
    for i in [0,ARMS.index('AM_self')]:
        need(np.array_equal(raw[:,i,:15],natural(rows)[:,:15]),'base')
        for l in [25,29,30,31,32,33,34,35,40]:
            need(np.array_equal(np.load(D/f'last{l}.npy',mmap_mode='r')[:,i],natural(rows,l)[:,3]),'endpoint')
    for i,a in enumerate(ARMS):
        if i==0 or a.endswith('Z') or a.endswith('_self'):
            need(np.array_equal(z[:,i],floats(np.load(unit.D/'units.npy'))[:,0,-1,0]),'9998')
    y=np.array([r['gold'] for r in rows]);margin=late.g.margins(raw,y)
    pred=b.color(raw.reshape(-1,16),q).reshape(len(y),-1)
    need((pred[:,0]==y).all(),'gold')
    x=raw[:,:,:11].astype(float);x-=x.mean(2,keepdims=True)
    dev=np.linalg.norm(x-x[:,0:1],axis=2);ds=doses()
    rep=dict(dose=ds,hue=evaluate(x),z=evaluate(z[:,:,None]),gap=evaluate(margin[:,:,None]),
       hs33=evaluate(floats(np.load(D/'last33.npy')).astype(float)))
    rep['passed']=bool(rep['hue']['AM']['passes'] and ds['AM']['ok'])
    stats=[];tab=[]
    for j,name in enumerate(ARMS):
        v=dict(arm=name,changes=int(sum(pred[:,j]!=y)),invalid=int(sum(pred[:,j]<0)),mean_gap_loss=float((margin[:,0]-margin[:,j]).mean()),
               mae=float(abs(margin[:,0]-margin[:,j]).mean()),rms=float(np.sqrt(np.mean(dev[:,j]**2))))
        stats.append(v)
    rep['arms']=stats
    for i,r in enumerate(rows):
        tab.append(dict(case_id=r['case_id'],noun=r['noun'],pair=i//4,gold=int(y[i]),first=pred[i].tolist(),
            margin=margin[i].tolist(),z=z[i].tolist(),distance=dev[i].tolist()))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
