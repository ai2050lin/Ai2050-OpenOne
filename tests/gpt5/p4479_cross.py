"""Out-of-intervention transfer of a repair vector. Prior subjects and aggregate results exposed."""
import p4479_joint as joint,p4476_readout as lens
from p4479_joint import (flow,gpu,I,ARMS,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,
    check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,total)
old=flow.prev
ROOT=BASE/'cross';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='6d03753a75395f3ef1f8168e3f82597fe12005ae9214689bfb9b87eeaabc9482'
TARGET='6dbd54be964e4490ee42bcceb5b35798682f528432cc65baf8d43abfc0324573'
RULE=('Transfer only. P4479 N->NZ fit within 4/5 family folds and old P4477 H->HZ all 1360 scored; primary '
 '85 different-reference genera disjoint P4479 interventions. Same genera contrast descriptive only. No P4477 '
 'response fit. Compare constant white shift, mean, dz x white and dz x 11-vector using measured H delta or '
 'strictly older P4477 pre-H forecasts. Compare pure B34 column read through true final H state assuming no '
 'later adjustment, rolled column and white component. Require continuous lens actual R>.95 before interpretation. '
 'Success as transferable repair if R>.50, lower>0 over constant; require >=.05 gain with lower>0 vs white '
 'for extra nonwhite predictive value. Report 11-way unique winner, prior strict and white subsets. '
 'Already exposed data, no blind confirmation. 4k resamples by family seed4475. CPU 1200s 1GiB.')
def design():
    q=p.data()
    return make(__file__,'cross','P4479 整句阻断学到的 9998 颜色规律能否迁移到旧异色物种与双头置均值',
        '按单元实际变化调制的共享方向在异色异属和不同干预下仍能预报多色响应。',
        '只用 P4479 同色整句训练，排除旧评估科，比较已实测与事前估计变化量、单列、白色和常量。',
        RULE,q,dict(parent=REF,target=TARGET,seed=4475,old_prediction=file_sha(p.D/'locked.npz')),
        pred.EXTRA+['p4479_predict.py','p4479_cuda.py','p4479_causal.py','p4479_joint.py','p4476_readout.py'],
        False,[34,35,40],'Exposed P4477 causal outcomes, CPU scoring only.')
def prior():
    need(file_sha(BASE/'verification.json')==REF and file_sha(old.D/'index.json')==TARGET,'reference')
    for m in [joint,old,p]:b.prior(m)
    q=p.data();need(q['snapshot']==dataset(sent)['snapshot'],'snapshot')
    for k in ['model.safetensors.index.json','config.json','model-00008-of-00008.safetensors']:
        need(file_sha(parent.MDL/k)==q['snapshot']['hashes'][k],'model')
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('source',0,3)
    rows=q['cases'];training=dataset(sent)['cases'];repair=np.load(joint.D/'repair.npz')
    df=np.array([t0.fold(u['family']) for u in rows]);fold=np.array([t0.fold(u['family']) for u in training])
    need({u['genus'] for u in rows if u['panel']=='diff'}.isdisjoint(u['genus'] for u in training),'unseen genus')
    z=f64(np.load(old.D/'block34.npz')['z']);H=old.I['H'];HZ=old.I['HZ']
    dz=z[:,HZ]-z[:,H];need(np.array_equal(z[:,HZ],z[:,0]),'restore')
    before=-np.load(p.D/'locked.npz')['prediction'][:,11]
    means=np.zeros((len(rows),11));slope=np.zeros_like(means)
    for k in np.unique(df):
        take=fold!=k;v=repair['dz'][take];y=repair['R'][take]
        means[df==k]=y.mean(0);slope[df==k]=v@y/(v@v)
    log('linear',1,3)
    g,W=lens.parameters(q);eps=read(parent.MDL/'config.json')['rms_norm_eps']
    split=np.cumsum([len(a) for a in q['design']['choices']])[:-1]
    def calc(x):
        y=(x*g/np.sqrt((x*x).mean(1,keepdims=True)+eps))@W.T
        return center(np.stack([np.logaddexp.reduce(v,axis=1) for v in np.split(y,split,axis=1)],1))
    down=f64(np.load(n.D/'main_address.npz')['down']);write=dz[:,None]*down
    xx=np.load(old.D/'last40.npy',mmap_mode='r')
    x=f64(xx[:,H]);base0=calc(x);full=calc(f64(xx[:,HZ]))-base0
    direct=calc(x+write)-base0
    out=dict(mean=means,vector=slope*dz[:,None],ahead=slope*before[:,None],column=direct,
        rolled=calc(x+np.roll(write,1,axis=1))-base0,replay=full)
    for k in ['mean','vector','ahead','column']:out[k+'White']=lens.project_white(out[k])
    log('lens',2,3)
    np.savez(D/'forecast.npz',**out,dz=dz,prior=before);log('done',3,3)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];f=np.array([u['family'] for u in rows]);same=np.array([v['panel']=='same' for v in rows])
    strict=np.array([u['strict'] for u in lines(old.D)])
    white=np.array([u['gold']==HUES.index('white') for u in rows])
    x=dict(np.load(D/'forecast.npz'))
    raw=center(np.load(old.D/'scores.npy'))
    base0=raw[:,old.I['H']];after=raw[:,old.I['HZ']];change=after-base0;den=total(change)
    truth=after.argmax(1);unique=(after==after.max(1,keepdims=True)).sum(1)==1
    stats=[];tab=[];result={}
    for tag,m in dict(diff=~same,same=same,diffKnown=(~same)&strict,diffKnownWhite=(~same)&strict&white,
                      diffKnownOther=(~same)&strict&~white).items():
        if not m.any():continue
        ratio=lambda v:old.ratio(v[m],den[m],f[m])
        olderr=total(change-x['vectorWhite']);bias=total(change-x['meanWhite'])
        res=result[tag]=dict(n=int(m.sum()),families=len(np.unique(f[m])))
        for k,v in dict(zero=change*0,**x).items():
            if v.ndim!=2:continue
            err=total(change-v);R=ratio(den-err);delta=ratio(olderr-err);diff=ratio(bias-err)
            out=base0+v
            win=(out.argmax(1)==truth)&unique&((out==out.max(1,keepdims=True)).sum(1)==1)
            info=dict(group=tag,method=k,n=int(m.sum()),R=R[0],low=R[1],high=R[2],gain=delta[0],lower=delta[1],upper=delta[2],
                 biasgain=diff[0],biaslow=diff[1],unique=int((m&unique).sum()),correct=int(win[m].sum()))
            stats.append(info);res[k]=info
        z=res['vector'];res['lens_ok']=bool(res['replay']['R']>.95)
        res['transfer']=bool(z['R']>.50 and z['biaslow']>0);res['beyond_white']=bool(z['gain']>=.05 and z['lower']>0)
    for i,u in enumerate(rows):
        tab.append(dict(id=u['case_id'],taxon=u['taxon'],family=u['family'],panel=u['panel'],strict=bool(strict[i]),
            dz=float(x['dz'][i]),pred_dz=float(x['prior'][i]),actual=change[i].tolist(),vector=x['vector'][i].tolist()))
    return result,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
