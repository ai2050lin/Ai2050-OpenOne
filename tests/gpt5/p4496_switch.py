"""Can continuous ten-color fidelity predict categorical changes including white? No label used for selection."""
from p4496_base import *
import p4496_finite2 as ft
ROOT=BASE/'switch';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='082c9d0e620eeb6130239735076090656d62516b817f310ad2073d820aa6be5a'
RULES=['unchanged','margin','linear','R','A','M','RA','RM','AM','early','mid','late','to20','from13','joint','spin','given']
def prior():ft.prior();checkmod(ft,PAR)
def design():
    return plan96(__file__,'switch','在原始十一色候选中预报首位及花果共同变化',
       '物名非线性与末位局部导数结合，可以预警同物不同部位同时变色，但不能由总拟合度直接推出这种预警可靠。',
       '全量减法。基线十一色分数加预报改变量。比较一阶、只对部分计算做非线性修正、完整前缀参考和已知实际头值的诊断。',
       'Exposed P4495. Eleven colors incl white; argmax with first index tie break. Read-out forecast from '
       'pinned baseline plus clean J times estimated d, no altered signals except given comparator. Actual '
       'BF16 switches. Report exact winner, switch and same-name flower and fruit co-switch. Margin control '
       'uses only baseline top-two gap <=.25. Require >=20 observed positives each form, precision and recall '
       'both >=.70, F1 gain >=.05 lower>0 vs linear and margin on both wordings for risk calls. No fitting. Exclude complete rules declared numerically invalid. '
       'For full panel and separately the baseline-correct flower subset. Predictions of color not truth. '
       'Profile 304/305 preselected. 4000 family bootstrap seed 4475. CPU 900s 72 MiB.',
       dict(parent_finite=PAR,rules=RULES),['p4496_energy.py','p4496_field.py','p4496_finite.py','p4496_record.py','p4496_finite2.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def predict(q):
    rows=crosscheck(q)
    x=np.load(ft.D/'estimate.npy').astype(float)
    scores=np.load(pp.D/'scores.npy')[:,:,:11].astype(float)
    base0=scores[:,1]
    y=scores[:,pp.idx('all')]
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    given=ds.data(q)[0]['applied'][:,ds.BR.index(1.)]
    pred={}
    invalid=read(ft.D/'source.json')['invalid']
    for rule in RULES:
        if rule in invalid:continue
        if rule in ('unchanged','margin'):continue
        v=given if rule=='given' else x[:,ft.idx(rule)]
        pred[rule]=np.einsum('nij,nj->ni',J,v)
    b0=base0.argmax(1);z=y.argmax(1)
    rival=np.argsort(-base0,axis=1,kind='stable')[:,1]
    gap=base0.max(1)-base0[np.arange(N),rival]
    calls=dict(unchanged=b0,margin=np.where(gap<=.25,rival,b0))
    calls.update({k:(base0+v).argmax(1) for k,v in pred.items()})
    return rows,base0,y,pred,b0,z,calls
def binary(truth,calls,mask,f):
    rows={};samples={}
    names0,idx0=np.unique(f,return_inverse=True)
    draw=np.random.default_rng(4475).integers(len(names0),size=(4000,len(names0)))
    def agg(x):
        sums=(mask*x).reshape(85,-1).sum(1)
        return np.r_[sums.sum(),np.bincount(idx0,weights=sums)[draw].sum(1)]
    den=agg(truth)
    for k,p in calls.items():
        num=agg(p);tp=agg(p&truth)
        samples[k]=2*tp/np.maximum(1,den+num)
        rows[k]=dict(positive=int(den[0]),called=int(num[0]),hits=int(tp[0]),
             precision=float(tp[0]/num[0]) if num[0] else None,recall=float(tp[0]/den[0]) if den[0] else None,
             f1=float(samples[k][0]))
    for k,p in rows.items():
        p['gain']={}
        for ref in ['linear','margin']:
            diff=samples[k]-samples[ref]
            p['gain'][ref]=[float(diff[0]),*np.quantile(diff[1:],[.025,.975]).tolist()]
        p['passed']=bool(p['positive']>=20 and (p['precision'] or 0)>=.70 and (p['recall'] or 0)>=.70
                     and all(v[0]>=.05 and v[1]>0 for v in p['gain'].values()))
    return rows
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('init',0,2)
    rows,base0,y,pred,b0,z,calls=predict(q)
    f=fam(q);r={};tab=[];out=[]
    for i,fr in enumerate(FRAMES):
        sl=rowslice(i);truth=z[sl]!=b0[sl]
        flip={k:v[sl]!=b0[sl] for k,v in calls.items()}
        def both(v):
            u=v.reshape(85,2,4)
            return (u[:,0]&u[:,1]).ravel()
        a=np.arange(N)[sl].reshape(85,8)[:,:4].ravel()
        correct=b0[a]==np.array([rows[j]['gold'] for j in a])
        t0=r[fr]=dict(exact={k:int((v[sl]==z[sl]).sum()) for k,v in calls.items()},
               single=binary(truth,flip,np.ones_like(truth),f),
               flower=binary((b0[a]!=z[a]),{k:v[a]!=b0[a] for k,v in calls.items()},correct,f),
               pair=binary(both(truth),{k:both(v) for k,v in flip.items()},np.ones_like(correct),f),
               correctPair=binary(both(truth),{k:both(v) for k,v in flip.items()},correct,f),
               correct=int(correct.sum()))
        for k in calls:
            for m in ['single','flower','pair','correctPair']:
                w=t0[m][k]
                out.append(dict(frame=fr,mode=m,rule=k,correctWinner=t0['exact'][k],count=w['positive'],
                      hits=w['hits'],calls=w['called'],precision=w['precision'],recall=w['recall'],f1=w['f1'],passed=w['passed']))
        log('read',i+1,2)
    colors=q['design']['colors']
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],name=row['noun'],before=colors[b0[i]],actual=colors[z[i]],
                 **{k:colors[v[i]] for k,v in calls.items()}))
    r['example']={}
    for i in [1281,1283,1285,1287]:
        a=r['example'][rows[i]['case_id']]=dict(answer=tab[i],green={})
        for k,v in dict(pred,observed=y-base0).items():a['green'][k]=float(ten(v[i])[4])
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
