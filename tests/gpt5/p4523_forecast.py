"""Evaluate the frozen predictors on the 38 evaluation families. No tuning here."""
from p4523_base import *

def reference23(m,te,X,seed):
    # Permute the individual color assignments within each genus, preserving multiplicity.
    rng=np.random.default_rng(seed);vals=[];fam=[]
    for (family,_),g in bygen17(m,te):
        y=m['y'][g];n=len(g)
        if len(set(y))==1:continue
        W=X[[te.index(i)for i in g]]
        i,j=np.array(list(itertools.combinations(range(n),2))).T
        ids=y[np.vstack([np.arange(n),rng.random((4096,n)).argsort(1)])]
        u,v=ids[:,i],ids[:,j];d=W[i]-W[j];t=np.arange(len(i))
        hit=np.sign(d[t,u]-d[t,v])
        r=.5+.5*hit.sum(1)/(u!=v).sum(1)
        vals.append(r);fam.append(family)
    M=np.stack(vals);avg=M.mean(0)
    B=draw14(fam);D=(B@M[:,0])/B.sum(1)
    return dict(permutationP=float(((avg[1:]>=avg[0]-1e-12).sum()+1)/4097),
        reference=ci17(D),genera=len(fam),families=len(set(fam)))

def forecast23(q,log):
    m,z,f,p,h,tr,te=data21()
    cv=book(D23);g=np.load(D23/'local/panel.npz')
    need(np.array_equal(te,g['test']) and np.array_equal(tr,g['train']),'roster')
    prior=readcsv16(V21);rows=[];summary=[];report={};save0={}
    y=m['y'];models=cv['models']
    for a,s in enumerate(SOURCES):
        K={t[len(s)+1:]:g[t] for t in g.files if t.startswith(s+'_') and not t.endswith('_oof')}
        chosen=cv['chosen'][s];c=chosen['candidate'];b0=chosen['simple']
        for target in [1-a,a]:
            tag=s+'_'+SOURCES[target]
            truth=zero16(z[f[:,target][:,[0,2,3]],:11].astype(float))
            pred=fit23(m,K,truth.mean(1),tr,te,models)
            pred['wrong']=fit23(m,K,truth.mean(1),tr,te,[c],True)[c]
            pairs,loss=errors23(m,te,truth,pred)
            i,j=pairs.T
            need(len(i)==len(prior)==2110 and all(m['a'][u]['taxon']==r['A'] and m['a'][v]['taxon']==r['B']for (u,v),r in zip(pairs,prior)),'paired species')
            names=list(pred);save0[tag]=np.stack(list(pred.values()),-1)
            t=names.index(c);b=names.index(b0)
            diff=y[i]!=y[j]
            for label,mask in [('all',np.ones(len(i),bool)),('noOverlap',np.array([x['noOverlap']=='True'for x in prior])),
                    ('strict',np.array([x['strict']=='True'for x in prior])),('different',diff),('same',~diff)]:
                R,num=points23(m,pairs[mask],loss[mask])
                for j0,name in enumerate(names):
                    row=dict(direction=tag,scope=label,model=name,**num)
                    for key,points in [('R',R[:,j0]),('vsSimple',R[:,j0]-R[:,b]),('vsWrong',R[:,j0]-R[:,-1]),('vsScalar',R[:,j0]-R[:,names.index('sourceScalar')])]:
                        ci21(row,key,points)
                    summary.append(row)
                if label=='all':
                    result=summary[-len(names)+t]
            refs={key:reference23(m,te,x,4523) for key,x in [('candidate',pred[c]),('baseline',pred[b0]),('actual',truth[te].mean(1))]}
            ref=refs['candidate']
            gate=bool(result['R']>.1 and result['vsSimple']>.05 and min(result[k+'Lo']for k in ('R','vsSimple','vsWrong','vsScalar'))>0 and ref['reference'][0]>.5 and ref['permutationP']<.025)
            report[tag]=dict(candidate=c,baseline=b0,result=result,reference=refs,passed=gate,primary=target!=a)
            u=np.array([te.index(k)for k in i]);v=np.array([te.index(k)for k in j]);d=pred[c][u]-pred[c][v]
            for j1,(j2,j3)in enumerate(pairs):
                rows.append(dict(direction=tag,A=m['a'][j2]['taxon'],B=m['a'][j3]['taxon'],family=m['a'][j2]['family'],genus=m['a'][j2]['genus'],
                    different=bool(diff[j1]),referenceMargin=float(d[j1,y[j2]]-d[j1,y[j3]]),den=loss[j1,0],
                    candidate=loss[j1,1+t],baseline=loss[j1,1+b],wrong=loss[j1,-1]))
            log(tag,len(report),4)
    archive20(F23,**save0,pairs=pairs)
    return dict(report=report,order=names,passed=all(v['passed']for v in report.values()if v['primary']),
        limit='Same-name results positive controls only, using the same frozen predictors. R uses each of 3 target frames; reference tests orient the three-frame mean. Reference labels score within-genus differences; ties count half. All other rows diagnostic only. No new blind set.'),rows,summary

if __name__=='__main__':
    stage23(F23,forecast23,'Keep P4522 .10 and .05 gates as development criteria. 38 evaluation families below estimated detection requirements for .05. Primary discovery choices are frozen in development. Controls rotate labels on training genera only, same-name and actual model reference direction are controls. Both cross-name directions required.',[D23])
