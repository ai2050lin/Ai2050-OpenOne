"""P4473 post-hoc falsification of a uniform white readout under query-only U9998 removal."""
import p4473_unit as u
from p4473_unit import (l,ky,BASE,read,save,need,src,execute,make,b,parent,file_sha,LS,np,
        n,check_write,interval,lines,threadpool_limits,floats,identities,natural,HUES)
from p4467_shared import logger
ROOT=BASE/'bias';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='caf5d82b0befba7cf3373e79105695d9ed84ed955d0d91017969b87663f36f92'
RULE=('After white damage 62/84 seen. Diagnostic, no fresh inference or independent validation. '
 'For each 4-query dyad remove both botanical families and any dyad touching them from all fitting. '
 'Predict centered change in 11 color group logits from last-position knockout. Zero, uniform white-only, '
 'single coefficient white-only times clean final U9998 activation, constant 11-vector and vector times '
 'activation. Through origin for amplitude models. No answer used as predictor. Report squared error '
 'reduction over zero, RMSE, 11-way forced winner fidelity incl ties separate from full vocabulary; '
 'margin MAE overall and for white, white contrast residual. A simple shared scalar mechanism candidate '
 'needs >=.75 energy recovered and >=.10 improvement over uniform with positive paired lower bound '
 'on per-dyad squared loss improvement and >=.85 restricted-winner fidelity. 4000 dyad bootstrap '
 'seed4473 fixed forecasts (fold dependence, not a population CI). No selective editing claim. CPU 600s 1GiB.')
def design():
    _,q,s=u.design()
    return make(__file__,'bias','P4473 末位 9998 损伤的跨科白色统一调分基线',
        '统一白色方向乘以原单元活动可预测末位清零后的相对颜色分数。',
        '每次留出一对及其两科的所有相关配对，比较常数、按活动缩放和全色向量。',RULE,q,
        dict(unit=REF,seed=4473,ids=s['ids']),['p4473_material.py','p4473_keys.py','p4473_knock.py','p4473_late.py','p4473_unit.py'],
        False,[34,40],'Saved U9998 and first-step color scores before and after final-only zero.')
def prior():
    need(file_sha(BASE/'verified_all.json')==REF and read(BASE/'verified_all.json')['unit']['index']==file_sha(u.D/'index.json'),'source')
    b.prior(u)
def arrays(q):
    rows=q['cases'];raw=np.load(u.D/'scores.npy').astype(float)
    z=floats(np.load(u.D/'units.npy'))[:,0,-1,0].astype(float)
    pre=raw[:,0,:11];post=raw[:,2,:11]
    d=post-pre;d-=d.mean(1,keepdims=True)
    return pre,post,d,z
def run(q,s):
    rows=q['cases'];log=logger(D,600);log('start',0,40)
    pre,post,d,z=arrays(q);W=np.eye(11)[HUES.index('white')]-1/11
    fam=np.array([x['family'] for x in rows]).reshape(-1,4)
    scores={key:np.zeros_like(d) for key in ['none','constant','white_z','constant11','vector_z']}
    folds=[]
    for i,group in enumerate(fam):
        use=np.repeat(~np.isin(fam,group).any(1),4)
        target=slice(i*4,i*4+4)
        need(use.sum()>=80 and not use[target].any(),'fold')
        mean=d[use].mean(0)
        slope=z[use]@d[use]/(z[use]@z[use])
        def whiten(x):return (x@W)/(W@W)*W
        scores['constant'][target]=whiten(mean)
        scores['white_z'][target]=z[target,None]*whiten(slope)
        scores['constant11'][target]=mean
        scores['vector_z'][target]=z[target,None]*slope
        folds.append(dict(dyad=i,exclude=sorted(set(group.tolist())),train=np.where(use)[0].tolist(),
            white_constant=float((mean@W)/(W@W)),coefficient=float((slope@W)/(W@W))))
    save(D/'folds.json',folds)
    np.savez(D/'predictions.npz',**scores)
    log('done',len(fam),len(fam))
def winner(x):
    return np.where((x==x.max(1)[:,None]).sum(1)==1,x.argmax(1),-1)
def score(q,s,first):
    rows=q['cases'];idx=np.arange(len(rows));gold=np.array([x['gold'] for x in rows])
    pre,post,d,z=arrays(q);tab=[];stats=[];report={};loss={}
    white=gold==HUES.index('white')
    with np.load(D/'predictions.npz') as f:
        for name,x in f.items():
            p=pre+x
            sq=((x-d)**2).sum(1);loss[name]=sq
            def margin(t):
                other=t.copy();other[idx,gold]=-np.inf
                return t[idx,gold]-other.max(1)
            error=abs(margin(p)-margin(post))
            hit=(winner(p)==winner(post))&(winner(post)>=0)
            for label,mask in [('all',idx>=0),('white',white),('others',~white)]:
                v=dict(method=name,group=label,n=int(mask.sum()),recovery=float(1-sq[mask].sum()/(d[mask]**2).sum()),
                       rmse=float(np.sqrt(sq[mask].mean()/11)),mae=float(error[mask].mean()),
                       hit=int(hit[mask].sum()),ties=int(sum(winner(post)[mask]<0)),
                       white_contrast_mae=float(np.mean(abs((x-d)[mask,HUES.index('white')])*1.1)))
                stats.append(v);report[name+'_'+label]=v
            for j,row in enumerate(rows):
                tab.append(dict(case_id=row['case_id'],method=name,dyad=j//4,pre=pre[j].tolist(),post=post[j].tolist(),
                                 predicted=p[j].tolist(),square=float(sq[j]),z=float(z[j]),margin_error=float(error[j])))
    gain=interval(loss['constant']-loss['white_z'],idx//4)
    r=report['white_z_all']
    report['gain']=gain
    report['threshold']=bool(r['recovery']>=.75 and r['recovery']-report['constant_all']['recovery']>=.10
                            and gain[1]>0 and r['hit']>=.85*len(rows))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
