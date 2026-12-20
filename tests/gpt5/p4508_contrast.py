"""Exploration after P4508. Use the same early observations, score double differences directly."""
from p4508_local import *
from p4496_verify import eq,score0
DEST=OUT/'direct'
MAIN=['read','all','EN','E27','spelling','embedding']
def proposal():
    return dict(scope=SCOPE,offline=True,receipt=None,engine=file_sha(HERE/'p4508_local.py'),code=file_sha(Path(__file__)),
        parent=file_sha(OUT/'audit.json'),question='Is prediction error amplified by subtracting independently trained part models? Does learning the part contrast require part-specific input?',
        hypothesis='A direct contrast predictor from changes in reading with part should beat the previous difference of two predictors AND a part-independent input.',
        method='Inputs are four natural states for two species and two parts. Unit-normalized species-difference Gram after adding or subtracting the two parts. Fixed ridge .25 on actual double contrast. Fit other families card only, two name types. Zero input maps to zero. Same materials and targets. No later test features.',
        criterion='Post hoc. Primary read on both heads and ten colors, both frames: R>.10, gain>=.05 and family bootstrap lower>0 against both the old read and sum-feature ridge, independently. Also report E27, spelling, embedding, EN and all. This is a quartet task, not a usable address in a single question.',
        diagnosis='For strict alias lookup, decompose margins by genus into paired advantage and the two competing row/column biases. No labels used for correction. Report flower and flower minus fruit. Controls descriptive. No new holdout.',
        resource='CPU 300s 16 MiB, 4000 draws by 44 families, seed 4475. No GPU.')
def diff(x,sign=-1):
    i=np.arange(1360);i=i[(i&6)==0]
    return x[i]-x[i^2]+sign*(x[i^4]-x[i^6])
def fit(K,sign,y,f):
    gram=diff(diff(K,sign).T,sign)
    sd=np.sqrt(np.maximum(0,gram.diagonal()));sel=sd>1e-6
    Z=np.zeros_like(gram)
    Z[np.ix_(sel,sel)]=gram[np.ix_(sel,sel)]/np.outer(sd[sel],sd[sel])
    W=np.zeros((340,170))
    for h in np.unique(f):
        a=np.flatnonzero(f[:170]!=h);b0=np.flatnonzero(f==h)
        W[np.ix_(b0,a)]=np.linalg.solve(Z[np.ix_(a,a)]+.25*np.eye(a.size),Z[np.ix_(a,b0)]).T
    need(not np.any(W[f[:,None]==f[None,:170]]),'family leakage')
    return W@y[:170]
def addresses(q):
    # Given the 2 by 2 score matrix [AA, AB; BA, BB], four margins are
    # [AA-AB, AA-BA, BB-BA, BB-AB]. Equality of the two opposite sums is a check.
    z=read(identity.D/'conclusion.json');records=lines(identity.D)
    report={};detail=[]
    for group in z:
        if group.endswith('_fruit'):continue
        subset=[row for row in records if row['case'].startswith(group+'_')]
        report[group]={}
        for k in MAIN:
            m=np.array([v[k] for v in subset]).reshape(85,4)
            eq(m[:,0]+m[:,2],m[:,1]+m[:,3])
            A=m.mean(1);B=np.maximum(abs(m[:,0]-m[:,2]),abs(m[:,1]-m[:,3]))/2
            eq(m.min(1),A-B)
            passed=m.min(1)>1e-9
            need(passed.sum()==z[group][k]['strict'],'identity check')
            # Reproduce legacy tolerance on the sum of all four directions.
            good=m.sum(1)>1e-9
            eq(good.sum()+.5*(abs(m.sum(1))<=1e-9).sum(),z[group][k]['paired'])
            report[group][k]=dict(positive=int(good.sum()),strict=int(passed.sum()),blocked=int((good&~passed).sum()),
                ties=int((abs(m.sum(1))<=1e-9).sum()))
            for i in range(85):
                detail.append(dict(target=group,genus=subset[4*i]['genus'],method=k,advantage=float(A[i]),bias=float(B[i]),minimum=float(m[i].min()),strict=bool(passed[i])))
    return report,detail
@threadpool_limits.wrap(limits=3)
def evaluate(q,d,first):
    log=cpu_log(d) if first else lambda *args:None
    f=np.tile(fam(q).repeat(2),2)
    old=np.load(predict.D/'oof.npz');prev=read(predict.D/'conclusion.json')
    y=diff(predict.targets());truth=predict.unpack(y)
    aliases,diagnoses=addresses(q)
    output={};checks=0;summary=[];estimates={}
    for k,K in predict.kernels(q,log):
        if k not in MAIN:continue
        results={'separate':diff(old[k].astype(float)),'sum':fit(K,1,y,f),'interaction':fit(K,-1,y,f)}
        if k in ('spelling','embedding'):need(np.max(abs(results['interaction']))==0,'lexical interaction')
        for w,yhat in results.items():estimates[k+'_'+w]=yhat
        for j,fr in enumerate(FRAMES):
            for key in ['heads','ten','unit','eleven']:
                label=key+'_'+fr+'_double'
                sl=slice(170*j,170*j+170)
                t=truth[key][sl];s={w:predict.unpack(v)[key][sl] for w,v in results.items()}
                oldR=score0(t,s['separate']);eq(prev[label][k]['R'][0],oldR);checks+=1
                comp=stats99(q,t,s['interaction'],s['separate'])
                ctrl=stats99(q,t,s['interaction'],s['sum'])
                eq(score0(t,s['interaction']),comp['R'][0]);eq(score0(t,s['sum']),ctrl['simple'][0]);checks+=2
                ok=bool(comp['R'][0]>.10 and all(r['gain'][0]>=.05 and r['gain'][1]>0 for r in (comp,ctrl)))
                output.setdefault(label,{})[k]=dict(old=comp,control=ctrl,qualified=ok)
                summary.append(dict(target=label,method=k,separate=oldR,common=ctrl['simple'][0],direct=comp['R'][0],gainLow=comp['gain'][1],vsCommonLow=ctrl['gain'][1],passed=ok))
    if first:np.savez(d/'estimates.npz',**estimates)
    with np.load(d/'estimates.npz') as cache:
        for k,v in estimates.items():need(np.array_equal(cache[k],v),'predictions')
    need(checks==len(MAIN)*len(FRAMES)*4*3,'coverage')
    return dict(scores=output,lookup=aliases,checks=checks),diagnoses,summary
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run','verify']);action=p.parse_args().action
    bind();budget07(DEST);plan=proposal();start=parent.now()
    if action=='freeze':
        DEST.mkdir(exist_ok=True);b.host.freeze(DEST/'offline_plan.json',plan)
        print(start,'frozen',digest(plan),flush=True);return
    need(plan==read(DEST/'offline_plan.json'),'plan')
    for m in STAGES:check07(m,read(OUT/'audit.json')['stages'][m.ROOT.name]['index'])
    _,q,_,_=protocol(probe)
    d=DEST/'local';first=action=='run'
    if first:d.mkdir()
    report,rows,table=evaluate(q,d,first);b.host.write(d,report,rows,table,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(d)))
    r=read(d/'index.json')
    need(r['files']==src.inventory(d) and r['plan']==digest(plan),'manifest')
    print(parent.now(),'verified',report['checks'],file_sha(d/'index.json'),flush=True)
if __name__=='__main__':main()
