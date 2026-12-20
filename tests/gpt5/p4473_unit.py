"""B34 U9998 position, strength controls and reference-value tests on matched same-color quadruples."""
import p4473_late as l
from p4473_late import (alias,g,ky,BASE,read,save,need,src,execute,make,b,parent,file_sha,LS,np,
        n,check_write,interval,lines,threadpool_limits,floats,identities,natural,HUES)
ROOT=BASE/'unit';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='51f2e1d73dddd2ae13abbbc7c0c5a3cac0ecc174844a5da2a7e2ca37c79f95ec'
ARMS=['base','all','last','prefix','half','mean','peer','alias','adjacent','rolled']
RULE=('After observing 63/160 global U9998 losses. Same 40 matched flower dyads, no retuning. '
 'Zero U9998 all (replay), final query only, all except final. At final alone halve, set to constant mean '
 'of fitFamily anchor and alias from saved B34 products, or transfer same-type same-color other species or '
 'same-species other name. Instead of zero perturb U9999 scaled by Wdown column norm, or roll the true '
 'last residual write delta by one at equal norm. RMS actual injected strengths within 5% of true delta. '
 'Base/all endpoint parity with late. First step, margin and invalids. Dominant query if final loss >=.75 '
 'all mean margin loss and prefix <=.25 absolute relative to all, >.5 above both controls with paired lower '
 'bound >0, positive all. Interchangeability screen mean and peer each <=.25 absolute of last mean margin '
 'loss and <=5% failures, report abs margin shifts and RMS not hidden by cancellation. Separately report '
 'four-way crossing and color breakdown. No proof of necessity, and no equivalence test for identity. '
 'Paired by dyad, 4000 draws seed4473. One Qwen3-14B CUDA, host 9GiB GPU11GiB disk 2GiB 1800s.')
def design():
    _,q,s=l.design()
    return make(__file__,'unit','P4473 B34 第 9998 号的末位、前文和典型值复原',
        '整句移除的损失主要在答题末位，平均活动能保留大部分作用。',
        '同色四名称上钳制单一原生乘积，配平单列剂量，比较个体值和公共均值。',RULE,q,
        dict(early=REF,ids=s['ids'],arms=ARMS,seed=4440),
        ['p4473_material.py','p4473_keys.py','p4473_alias.py','p4473_knock.py','p4473_late.py'],True,list(range(41)),
        'B34 down-projection input U9998 vs adjacent and down-output control, all or final or prefix.')
def prior():
    need(file_sha(BASE/'verification.json')==REF and read(BASE/'verification.json')['stages']['late']['index']==file_sha(l.D/'index.json'),'receipt')
    b.prior(l);l.prior()
def reference(s):
    rows=ky.data()['cases'];z=alias.saved(rows)[:,9998]
    fit=np.array([x['subset']=='fitFamily' and x['role'] in ('anchor','alias') for x in rows])
    return dict(mean=float(z[fit].mean()),sd=float(z[fit].std()),n=int(fit.sum()),source=z[s['ids']].tolist())
def run(q,s):
    t,old,log=n.runner(D,1800,11)
    rows=q['cases'];size=len(rows);ref=reference(s);save(D/'reference.json',ref)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,size,8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for block in range(40):
            if block%6==0:check_write(D,2**29)
            hs=[];dose=[];units=[]
            with net.block(block) as layer:
                if block==34:
                    columns=layer.mlp.down_proj.weight[:,9998:10000].float()
                    ratio=columns[:,0].norm()/columns[:,1].norm()
                    np.save(D/'columns.npy',columns.cpu().numpy())
                for j,(mask,rot) in enumerate(meta):
                    X=fields[j];tracking=[];record=[];out={}
                    if block==34:X=[X[0]]*len(ARMS)
                    def patch(_,args):
                        x=args[0];a=ARMS[k0];v=x[:,-1,9998]
                        if a=='base':out['ref']=v.clone()
                        if a=='all':x[:,:,9998]=0
                        if a=='last':v.zero_()
                        if a=='prefix':x[:,:-1,9998]=0
                        if a=='half':v.mul_(.5)
                        if a=='mean':v.fill_(ref['mean'])
                        if a in ('peer','alias'):
                            v.copy_(out['ref'][t.arange(8,device='cuda')^(2 if a=='peer' else 1)])
                        if a=='adjacent':x[:,-1,9999]=x[:,-1,9999].float()-ratio*v.float()
                        tracking.append(x[:,:,9998:10000].clone())
                        return (x,)
                    def compare(_,args,y):
                        a=ARMS[k0]
                        if a=='base':out['base']=y[:,-1].float()
                        if a=='rolled':
                            y=y.clone();y[:,-1]=(y[:,-1].float()+out['delta'].roll(1,-1)).to(y.dtype)
                        delta=y[:,-1].float()-out['base']
                        if a=='last':out['delta']=delta
                        record.append(delta.norm(dim=-1))
                        return y
                    if block==34:
                        hook=layer.mlp.down_proj.register_forward_pre_hook(patch)
                        check=layer.mlp.down_proj.register_forward_hook(compare)
                    for k0,x in enumerate(X):X[k0]=old.apply(layer,x,mask,rot)
                    if block==34:
                        check.remove();hook.remove()
                        dose.append(t.stack(record,1));units.append(t.stack(tracking,1))
                    fields[j]=X
                    if block in (34,39):hs.append(t.stack([x[:,-1] for x in X],1))
            if hs:np.save(D/f'last{block+1}.npy',old.bits(t.cat(hs)))
            if units:
                np.save(D/'dose.npy',t.cat(dose).cpu().numpy())
                np.save(D/'units.npy',old.bits(t.cat(units)))
            log('B'+str(block),block+1,41)
        allout=[]
        for x in t.cat(hs).transpose(0,1):
            vals=[]
            for v in x.split(64):
                y=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float()
                m,ix=y.topk(2,1)
                colors=t.stack([t.logsumexp(y[:,j],1) for j in q['design']['choices']],1)
                vals.append(t.cat([colors,ix,m,t.logsumexp(y,1,keepdim=True)],1))
            allout.append(t.cat(vals).cpu().numpy())
        np.save(D/'scores.npy',np.stack(allout,1));log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];L=len(rows);idx=np.arange(L)
    ref=read(D/'reference.json');need(ref==reference(s),'reference')
    raw=np.load(D/'scores.npy')
    need(np.isfinite(raw).all() and np.array_equal(raw[:,:2,:15],np.load(l.D/'scores.npy')[:,[0,18],:15]),'replay')
    for block in (35,40):
        need(np.array_equal(np.load(D/f'last{block}.npy')[:,:2],np.load(l.D/f'last{block}.npy')[:,[0,18]]),'state')
    units=floats(np.load(D/'units.npy'))
    z=units[:,:,:,0];last=z[:,:,-1]
    need(np.array_equal(last[:,0],ref['source']) and not z[:,1].any() and not z[:,2,-1].any() and not z[:,3,:-1].any(),'ablation')
    need((z[:,[0,2,4,5,6,7,8,9],:-1]==z[:,0:1,:-1]).all(),'prefix')
    need(np.array_equal(last[:,3],last[:,0]) and np.array_equal(last[:,4],last[:,0]/2)
         and len(set(last[:,5]))==1 and abs(float(last[0,5])-ref['mean'])<=.005*max(abs(ref['mean']),1e-3)
         and np.array_equal(last[:,6],last[idx^2,0]) and np.array_equal(last[:,7],last[idx^1,0]),'transfer')
    a=np.load(D/'dose.npy').astype(float)
    rms=np.linalg.norm(a,axis=0);ratios=rms/rms[2]
    need(np.max(np.abs(ratios[[8,9]]-1))<=.05,'dose')
    y=np.array([x['gold'] for x in rows]);pred=b.color(raw.reshape(-1,16),q).reshape(L,-1)
    margin=g.margins(raw,y);loss=margin[:,:1]-margin;bad=pred!=y[:,None]
    stats=[];report=dict(dose=ratios.tolist(),mu=float(last[0,5]),mean=float(last[:,0].mean()),sd=float(last[:,0].std()))
    labels={'all':idx>=0,'common':idx%2==0,'scientific':idx%2==1}
    labels.update({HUES[i]:y==i for i in np.unique(y)})
    for group,mask in labels.items():
        dest=report[group]={}
        for i,k0 in enumerate(ARMS):
            x=loss[mask,i];mean,lo,hi=interval(x,idx[mask]//4)
            row=dest[k0]=dict(group=group,arm=k0,n=int(mask.sum()),damage=int(bad[mask,i].sum()),
                 invalid=int((pred[mask,i]<0).sum()),loss=mean,lo=lo,hi=hi,abs=float(abs(x).mean()),
                 rms=float(np.sqrt((x*x).mean())))
            stats.append(row)
    report['controls']=[interval(loss[:,2]-loss[:,i],idx//4) for i in (8,9)]
    report['interaction']=interval(loss[:,1]-loss[:,2]-loss[:,3],idx//4)
    t=report['all'];base=t['all']['loss'];value=t['last']['loss']
    report['last_dominates']=bool(base>0 and value>=.75*base and abs(t['prefix']['loss'])<=.25*base and
            all(u[0]>.5 and u[1]>0 for u in report['controls']))
    report['mean_peer']=bool(all(abs(t[i]['loss'])<=.25*value and t[i]['damage']<=.05*L for i in ('mean','peer')))
    table=[dict(case_id=x['case_id'],origin=s['ids'][i],gold=x['gold'],first=pred[i].tolist(),
            margin=margin[i].tolist(),z=last[i].tolist()) for i,x in enumerate(rows)]
    return report,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
