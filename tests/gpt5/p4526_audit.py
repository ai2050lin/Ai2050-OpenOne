"""Independent arithmetic checks of P4526. Local process, no new acquisition."""
import p4524_base
from p4526_frontier import *
from p4526_separation import *
from p4526_trace import CUT26
from p4526_forecast import TAGS26

def costs26(scores,truth,each):
    # Derive attainable hits from costs of individual true-positive ranks, including entire tie groups.
    pools={0:0}
    if not each:scores=scores.reshape(1,-1);truth=truth.reshape(1,-1)
    for s,v in zip(scores,truth):
        menus={0:0}
        for t in np.unique(s[v]):
            mask=s>=t;menus[int((mask&v).sum())]=int(mask.sum())
        D={}
        for h,x in pools.items():
            for j,y in menus.items():D[h+j]=min(D.get(h+j,scores.size+1),x+y)
        pools=D
    return np.array([pools.get(h,np.inf) for h in range(int(truth.sum())+1)])
def audit26():
    print(parent.now(),'parents',flush=True)
    q=prior26()
    roots=[P26,T26,F26,W26,U26,B26,J26]
    stages={r.name:check26(r)for r in roots}
    for r in roots:
        plan=read(r/'offline_plan.json')
        need(plan['snapshot']==q['snapshot'] and plan['design']==q['design'] and all(stages[k]==v for k,v in plan['inputs'].items()),'input')
    m,u,z,y,f,sub=data26(q)
    tr,te=sub['development'],sub['held']
    def panel(path):return np.load(path/'local/panel.npz')
    A=panel(T26);P=panel(F26);W=panel(W26);B=panel(B26);U=panel(U26);S=panel(J26)
    checks={}
    for r in readcsv16(P26,'pairs.csv'):
        scope=r['scope'];V=[]
        for _,ids in bygen17(m,sub[scope]):
            if len(ids)<2:continue
            X=z[ids];x=X-X.mean(0)
            V.append([np.sum(x*x)/(len(ids)-1),np.sum(x*x[:,::-1,::-1])/(len(ids)-1)])
        den,num=np.mean(V,0)
        need(abs(num/den-float(r['bothSwitch']))<1.e-10,'covariance')
        null=(1+float(r['sameName']))/4
        need(abs(float(r['mean'])-null-(float(r['nameSwitch'])+float(r['bothSwitch']))/4)<1.e-9,'mean null')
        checks[scope]=dict(nullMean=null,excessMean=float(r['mean'])-null)
    print(parent.now(),'within-genus identity',flush=True)
    # Independent ridge via explicit genus-balanced pair list and augmented least squares.
    pairs=pairing21(m,tr);i,j=pairs.T
    sizes=Counter(group16(m,r) for r in i)
    scale=np.array([1/np.sqrt(2*sizes[group16(m,r)])for r in i])
    lens=A['lens'];maxErr=0.
    for a,source in enumerate(('science','alias')):
        for o in (0,1):
            answer=lens[CUT26,1,:,a,o]
            name=lens[CUT26,0,:,a,o]
            X=np.stack([answer[t+1]-answer[t]for t in range(9)]+[name[0]]+[name[t+1]-name[t]for t in range(9)],axis=-1)
            X0=((X[i]-X[j])*scale[:,None,None]).reshape(-1,19)
            for change in (0,1):
                label=source+('_cross'if change else '_same')
                Y=z[:,a^change,1-o]
                Y0=((Y[i]-Y[j])*scale[:,None]).ravel()
                ridge=np.diag(np.maximum(np.linalg.norm(X0,axis=0),np.sqrt(1.e-15))*np.sqrt(.10))
                beta=np.linalg.lstsq(np.vstack([X0,ridge]),np.r_[Y0,np.zeros(19)],rcond=None)[0]
                pred=X[te]@beta+(Y[tr]-X[tr]@beta).mean(0)
                diff=abs(pred-P[label][:,o,:,TAGS26.index('timeline')]).max()
                maxErr=max(maxErr,float(diff))
                need(np.array_equal(Y[te],P[label+'_'+str(o)+'_target']),'direction')
    need(maxErr<1.e-9,'ridge refit')
    print(parent.now(),'regression',maxErr,flush=True)

    actual=np.load(F25/'local/panel.npz')['product'][:,te]
    need(np.array_equal(abs(actual).max((2,3)),W['all_actual']),'original guard')
    peaks=(abs(actual).max(3)>.10)
    need([int(i)for i in peaks.sum((0,1))]==[14,39] and not peaks.all(2).any(),'name disagreement')
    for cohort,truth,source,prefix in [('held',W['all_actual'],W,'all_'),('old',U['trueRisk'],U,'')]:
        for k in ('direct27','ridge27','direct33','ridge33'):
            for each,rule in enumerate(('uniform','bySelector')):
                test=costs26(source[prefix+k],truth>.10,each)
                need(np.array_equal(test,B[cohort+'_'+k+'_'+rule]),'prefix optimum')
    print(parent.now(),'score prefixes',flush=True)
    selected=book(J26)['selected']
    i,j=S['pairs'].T
    err={}
    for site,pos in [('name',0),('answer',3)]:
        tag=selected[site];l=int(tag[len(site):])
        H=unit23(B17(np.load(D25/f'hs{l}.npy')[:,pos]).reshape(583,2,2,-1).astype(float))
        delta=H[i]-H[j]
        D=(delta[:,0]*delta[:,1,::-1]).sum(-1)
        table=S['table'][:,book(J26)['methods'].index(tag)]
        err[site]=float(abs(D.mean(1)-table[:,4]).max())
        need(err[site]<1.e-10 and np.array_equal(np.where(abs(D)<=1.e-7,.5,D>0).mean(1),table[:,0]),'dot differences')
    need(S['matched'].sum()==312 and (y[i[S['matched']]]==y[j[S['matched']]]).all(),'same color')
    out=dict(phase=4526,scope=MODE15,receipt=None,parent=H25,stages=stages,
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4526_*.py'))},
        snapshot=q['snapshot']['model_snapshot'],maxErr=maxErr,checks=checks,
        assignmentError=err,exactFrontiers=16,selected=selected,heldViolations=int(peaks.sum()),
        limit='Local arithmetic rechecks on the same host and previously viewed cohorts. No model intervention, fresh blind test or capacity estimate. Agreement of external risk scores is not edit protection.')
    p=R26/'audit.json'
    if not p.exists():save(p,out)
    need(read(p)==out,'audit')
    print(parent.now(),file_sha(p),err,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):audit26()
