"""Do the newly successful interaction scores require this particular biological-name representation?
Compare matched nonlinear kernels and forecast donor risks without donor interventions in training.
"""
from p4492_base import *
import p4492_predict as pred
ROOT=BASE/'stress';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='95a05ceb0e4cebc63a8aa61a3a641bda4b97d266f72d2930cdac8da5036c7d08'
MAIN='tensor'
VS=['add','self2','polynomial','active','x31','x33','query','z','word','name2']
def prior():prior92();checkmod(pred,PAR)
def design():
    return plan92(__file__,'stress','区分特定门控和一般非线性预测，预测同属异名的干扰',
       '特定单元斜率与读入量的交乘具额外信息，能预报真实异名干预及同属误配。',
       '同折同正则检验自乘、全二阶、活跃组和全维状态。另用自身 V 效应训练，在同一接收态代入两种等幅候选，不读异名标签拟合。',
       'Exposed P4492 predict, no new species. Fixed D: original tensor must beat matched '
       'separate self-squares, combined polynomial and other context controls by .05 lower>0, R>.1 '
       'on genus interaction in both frames and native and FP32 tail. Card only leave one family out, '
       'per part. Second task: train solely on original P4491 v effects (own D) from other families; '
       'use own recipient state with aliasN and otherN D. No matched interventions in training. '
       'Predict signs of which donor yields smaller squared residual relative to own response. '
       'Require .60 and gains >=.05 lower>0 vs always, V, projected and additive. '
       'Report held donor record R and sibling interaction R as separate fidelity tests. No measured edit. '
       'Same conditional 4000 family bootstrap seed4475. CPU 900s 72MiB.',
       dict(parent=PAR,controls=VS),['p4492_predict.py'])
def targets(key):
    return np.hstack([theta(mode,key) for mode in ['native','tail32']])
def donor_vectors(q):
    ids=np.load(match.D/'donors.npy')
    x=np.load(joint.D/'pred.npz')['full'][DEV:]
    a=[x]
    for j,key in [(0,'aliasN'),(2,'otherN')]:
        blocks=[]
        for l,u in zip(HEAD,np.split(x,2,axis=1)):
            v=pair.unit(u[ids[:,j]])*pair.mag(u)
            z=np.load(fac.D/f'd{l}.npy')[fac.idx(key)-3]
            need(np.allclose(z,v,atol=1e-7,rtol=1e-6),'donor')
            blocks.append(z)
        a.append(np.hstack(blocks))
    return np.vstack(a)
def fit(q,donor,log):
    f=np.tile(np.repeat(fam(q),8),2)
    n=len(f);ids0=np.arange(n);features=pred.tensors(q)
    if donor:features['name']=donor_vectors(q)
    y=targets('v' if donor else 'devNoPart')
    out={}
    for part in range(2):
        loc=ids0[(ids0//4%2)==part]
        m=HOLD//2
        def index(x):return np.concatenate([loc+i*n for i in range(len(x)//n)])
        M={k:x[index(x)]@x[loc[:m]].T for k,x in features.items()}
        diag={k:(x[index(x)]**2).sum(1) for k,x in features.items()}
        for h0,label in enumerate(np.unique(f)):
            a=np.where(f[loc[:m]]!=label)[0];b0=np.where(f[loc]==label)[0]
            K={};p=len(a)
            for k,x in M.items():
                rows=np.r_[a,np.concatenate([b0+i*len(loc) for i in range(len(x)//len(loc))])]
                T=x[np.ix_(rows,a)];mu=T.mean(1);base=mu[:p].mean()
                d=np.sqrt(np.maximum(diag[k][rows]-2*mu+base,1e-12))
                A=(T-mu[:,None]-mu[:p][None]+base)/d[:,None]/d[:p]
                if donor and k!='name':A=np.vstack([A,A[p:],A[p:]])
                K[k]=A
            A=K['name'];B=K['slopes'];avg=(A+B)/2
            models=dict(add=avg,tensor=(A+B+A*B)/3,self2=(A+B+.5*(A*A+B*B))/3,
                        polynomial=(A+B+avg*avg)/3,name2=(2*A+A*A)/3)
            for k in ['active','x31','x33','query','z','word']:
                models[k]=(A+K[k]+A*K[k])/3
            ix=loc[a];test=loc[b0]
            if donor:test=np.r_[test,test+n,test+2*n]
            need(max(ix)<680 and label not in f[ix],'train')
            z=y[ix];u=z.mean(0)
            for k,T in models.items():
                if k not in out:out[k]=np.zeros((n*(3 if donor else 1),22))
                out[k][test]=u+T[p:]@np.linalg.solve(T[:p]+np.eye(p)*.25,z-u)
            if h0%15==0:log('fit',int(donor)*88+44*part+h0+1,176)
    return out
def run(q,s):
    rows=cases92(q)
    save(D/'source.json',dict(grid=digest(q),predict=PAR))
def gap(x):
    a,b0,c=np.split(x,3)
    return ((a-c)**2).sum(1)-((a-b0)**2).sum(1)
@threadpool_limits.wrap(limits=2)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('start',0,176)
    f=fam(q);rows=cases92(q);pr=fit(q,False,log);d=fit(q,True,log)
    a=np.load(pred.D/'pred.npz')
    need(all(np.allclose(pr[k],a[k],atol=1e-6,rtol=1e-6) for k in ['tensor','add']),'parity')
    for tag,x in [('fixed',pr),('donor',d)]:
        path=D/(tag+'.npz')
        if first:np.savez(path,**x)
        full=np.load(path);need(all(np.allclose(full[k],v,atol=1e-7,rtol=1e-7) for k,v in x.items()),'fit')
    out={};tab=[];summary=[]
    saved=np.load(match.orig.D/'forecasts.npz');old=lines(match.D)
    for j,key in enumerate(['native','tail32']):
        y=theta(key);actual=np.vstack([theta(key,k) for k in ['v','aliasN','otherN']])
        adv=gap(actual);sign=match.signs
        need(np.allclose(adv,[v[key] for v in old],atol=1e-8,rtol=1e-7),'donor score')
        sl=slice(j*11,j*11+11)
        guesses={k:gap(z[:,sl]) for k,z in d.items()}
        guesses.update({k:saved[k] for k in ['projected','V','always']})
        wins={k:(1+sign(adv)*sign(z))/2 for k,z in guesses.items()}
        for j0,r in enumerate(rows):
            tab.append(dict(case=r['case_id'],mode=key,noun=r['noun'],truth=float(adv[j0]),
                            **{k:float(v[j0]) for k,v in guesses.items()}))
        rep=out[key]={}
        for i,frame in enumerate(FRAMES):
            ix=rowslice(i);ref=y[ix]
            main=pr[MAIN][ix,sl];r=rep[frame]={}
            t0=r['fixed']={k:fitstat(cross(ref),cross(main),cross(z[ix,sl]),f) for k,z in pr.items()}
            r['fixed_pass']=all(t0[k]['passed'] for k in VS)
            r['win']={k:aggregate(v[ix],f) for k,v in wins.items()}
            gains=r['gain']={k:aggregate(wins[MAIN][ix]-wins[k][ix],f) for k in ['projected','V','always','add']}
            r['donor_pass']=r['win'][MAIN][0]>=.6 and all(v[0]>=.05 and v[1]>0 for v in gains.values())
            r['arms']={}
            for k,z in d.items():
                a0=r['arms'][k]={}
                for arm,T,U in zip(['own','same','other'],np.split(actual,3),np.split(z[:,sl],3)):
                    r0=stats(T[ix],U[ix],T[ix]*0,f)
                    a0[arm]=r0['record']['R'][0];a0[arm+'_I']=r0['interaction']['R'][0]
                summary.append(dict(frame=frame,mode=key,method=k,fixed_I=t0[k]['simple'][0],
                   wins=r['win'][k][0],**a0))
    log('end',176,176)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
