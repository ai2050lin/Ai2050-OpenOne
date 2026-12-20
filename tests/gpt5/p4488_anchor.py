"""Peer-free causal endpoint: replace only name content under clean, fixed selection."""
from p4488_common import *
import p4488_record as rec,p4488_aligned as pre,p4488_factor as factor,p4488_reference as ref
ROOT=BASE/'anchor';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='22c5fc061335f7a83de9c04aab5250b90c8fd5b9df25a82b3dc8f3572d1b69b3';RF='84d99b33f50993a4ec41cb192253110f8ac231d14822b3b793528e3b6c611341'
def prior():
    factor.prior();checkmod(factor,PAR);checkmod(ref,RF)
def design():
    return protocol(__file__,'anchor','把有固定参照的单题因果响应从同属配对中分离',
      '固定内容替换的响应可以跨问法预报，但跨名称还需要单独验证其身份特异性。',
      '单题终点为把两个头的物名 V 换开发常数前后的色差，保持本题注意力。按科留一，旧问法训练，双问法检验，另与别名和近邻混配比较。',
      'Exploratory old data. 44 leave-family-out folds: for each held family, fit only other families in '
      'the 85-genus card, with cross-form testing including profile. Kernel ridge .25 per part with intercept, '
      'center inputs using training mean then unit-normalize. No true partner at inference. Target natural '
      'minus V template 11-color centered response. Actual head terms R>.10 gain>=.05 lower>0 vs zero, '
      'spelling, mean embedding, length, selected adjacent and meanV on single AND species x part joint '
      'effect both forms. Separate alias test on centered species contrast: hidden assignment accuracy '
      '>=.75 and +.10 vs spelling lower>0. Report cross-frame direct single replay, alias and wrong within '
      'same genus, stable groups with all flower answers matching in both forms separately. '
      'Bootstrap by family conditional on fits. No new blind species. CPU 900s.',
      dict(factor=PAR,reference=RF),['p4488_single.py','p4488_record.py','p4488_predict.py','p4488_aligned.py',
            'p4488_read.py','p4488_factor.py','p4488_reference.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),factor=PAR,reference=RF))
def forecast_y(features,y,f):
    # For speed center each kernel by its training population, not the test set.
    X=features[DEV:];n=len(X);out=np.zeros((n,11))
    family=np.tile(np.repeat(f,8),2)
    is_card=np.arange(n)<HOLD
    for p in [0,1]:
        loc=np.where(((np.arange(n)//4)%2)==p)[0]
        Z=X[loc];M=Z@Z.T
        for label in np.unique(f):
            learn=np.flatnonzero((family[loc]!=label)&is_card[loc]);test=np.flatnonzero(family[loc]==label)
            iv=loc[learn];ix=loc[test]
            need(max(iv)<HOLD and label not in family[iv],'training')
            a=M[:,learn].mean(1)
            K=M-a[:,None]-a[None,:]+a[learn].mean()
            scale=np.sqrt(np.maximum(K.diagonal(),1e-12));K=K/scale[:,None]/scale[None,:]
            T=y[iv];m=T.mean(0)
            alpha=np.linalg.solve(K[np.ix_(learn,learn)]+np.eye(len(learn))*.25,T-m)
            out[ix]=K[np.ix_(test,learn)]@alpha+m
    return out
def matches(x):
    v=x.reshape(-1,2,2,2,11);d=v[:,:,0]-v[:,:,1]
    return (1+np.sign((d[:,:,0]*d[:,:,1]).sum((1,2))))*.5
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('load',0,14);f=fam(q)
    x=np.load(factor.D/'scores.npy')
    y=center(x[:,0])-center(x[:,factor.idx('v')])
    pred={};report={};stats=[];tab=[]
    for j,(k,v) in enumerate(pre.features(q)):
        pred[k]=forecast_y(v,y,f)
        log(k,j+1,14)
    ok=b.color(x[:,0],q)
    refs=np.array([r['gold'] if r['field']=='flower' else -2 for r in q['cases'][DEV:]])
    good=(ok==refs).reshape(2,-1,2,2,2)[:,:,0].all((0,2,3))
    need(good.sum()==read(ref.D/'conclusion.json')['stable_pairs'],'stable')
    spell=lines(pre.D)
    for j,k in enumerate(['card','profile']):
        ix=slice(j*HOLD,(j+1)*HOLD);a=y[ix]
        controls={name:x0[ix] for name,x0 in pred.items()}
        ii=np.arange(HOLD);controls.update(zero=a*0,peer=a[ii^2],alias=a[ii^1],wrong=a[ii^3],
             otherframe=y[(1-j)*HOLD+ii])
        r={};report[k]=r
        for measure,op in [('single',lambda v:v),('interaction',cross)]:
            val={key:fitstat(op(a),op(controls['actual']),op(u),f) for key,u in controls.items()}
            r[measure]=dict(tests=val,passed=all(val[key]['passed'] for key in ['zero','embed','meanV','length','spell','adjacent']))
            for key,b0 in val.items():
                t=b0['simple'];stats.append(dict(frame=k,task=measure,method=key,R=t[0],low=t[1],high=t[2],gain=b0['gain'][0]))
        choose=matches(a)
        baseline=np.array([u['spell'] for u in spell if u['frame']==k])
        gain=ratio(choose-baseline,np.ones(len(f)),f)
        r['pairing']=dict(correct=float(choose.sum()),n=len(f),spell=float(baseline.sum()),gain=gain,
                passed=bool(choose.mean()>=.75 and gain[0]>=.10 and gain[1]>0))
        for tag,mask in [('stable',good),('others',~good)]:
            keep=np.repeat(mask,8);u=a[keep]
            leg=lambda name:controls[name][keep]
            r[tag]=dict(n=int(mask.sum()),correct=float(choose[mask].sum()),
              transfer=flow.prev.test_forecast(u.reshape(len(u)//8,-1),leg('alias').reshape(len(u)//8,-1),
                    leg('wrong').reshape(len(u)//8,-1),f[mask]),
              prediction=flow.prev.test_forecast(u.reshape(len(u)//8,-1),leg('actual').reshape(len(u)//8,-1),
                    leg('adjacent').reshape(len(u)//8,-1),f[mask]))
        for h in range(len(f)):
            tab.append(dict(frame=k,genus=q['cases'][DEV+8*h]['genus'],family=str(f[h]),stable=int(good[h]),
                 true_pair=float(choose[h]),spelling=float(baseline[h])))
    if first:np.savez(D/'oof.npz',**pred)
    lock=np.load(D/'oof.npz');need(all(np.array_equal(lock[k],p) for k,p in pred.items()),'replay')
    log('done',14,14)
    return report,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
