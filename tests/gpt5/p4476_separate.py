"""P4476. Post-hoc challenge of cross-name transfer by the role mean and by input order."""
import p4476_forecast as fc
from p4476_forecast import (np,read,save,BASE,need,src,execute,file_sha,logger,lines,make,
   nat,b,loss,threadpool_limits,HUES,Counter)
ROOT=BASE/'separate';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f12a6e35daadc5cb51755896dd45ddbfb5dd397db2dcdb4df98f608f8a3521e8'
RULE=('After P4476 forecast: raw cross-name and cross-order prediction differs between same-entity flower/fruit '
 'and same genus flowers. Challenge role prior. No new forwards. Same 208 development dyads. Separate changing '
 'one or both of name and order. Predict natural 11 centered score contrast, hs28, hs32 and Z from mean of '
 'other genera in same panel (omit whole family and both 5-letter roots); compare to using the paired name '
 'raw, then train scalar shrinkage of centered residual on those same other genera in each view. No labels as '
 'continuous features. Also measure match vs reversed sign in congeneric dyads. 4000 genus bootstrap seed4475 '
 'conditional on fitted estimates. Require gain R>=.05 vs mean and lower>0, >=30 genera. Descriptive post-hoc. '
 'Check closed organ answers vs fixed white flower/red fruit shortcut, count prevalence across species. '
 'No inference of biology, no authorisation for editing. CPU 900s disk1GiB.')
def design():
    return make(__file__,'separate','P4476 分离字段顺序、名称替换和花果平均反应',
        '花果反应跨名称可预测性的一部分来自共同的部位均值。','只用同组其他科估计部位均值和缩放，比较同一名称与另一名称。',
        RULE,fc.data(),dict(ref=REF,seed=4475),['p4476_natural.py','p4476_forecast.py'],False,[0,28,32,34,40],
        'Saved baseline states. Natural dyad contrast only.')
def prior():
    need(file_sha(fc.D/'index.json')==REF,'forecasts')
    b.prior(fc);b.prior(nat)
def split(rows):
    units=rows[::8]
    return [[j for j,x in enumerate(units) if x['panel']==v['panel'] and v['family']!=x['family'] and
         not set(v['roots'])&set(x['roots'])] for v in units]
def fit(x,folds):
    y=x.reshape(len(folds),4,-1)
    estimates={k:np.zeros_like(y) for k in ['mean','order','name','both']}
    for j,ids in enumerate(folds):
        train=y[ids];mean=train.mean(0)
        need(len(ids)>=12,'coverage')
        estimates['mean'][j]=mean
        z=train-mean
        den=(z*z).sum((0,2))
        for mask,tag in [(1,'order'),(2,'name'),(3,'both')]:
            src=np.arange(4)^mask
            scale=(z*z[:,src]).sum((0,2))/np.maximum(1e-12,den[src])
            estimates[tag][j]=mean+(y[j,src]-mean[src])*scale[:,None]
    def error(t):return ((t-y)**2).sum((1,2))
    vals={tag:error(v) for tag,v in estimates.items()}
    for mask,tag in [(1,'order'),(2,'name'),(3,'both')]:
        alt=y[:,np.arange(4)^mask]
        vals['raw_'+tag]=error(alt)
        vals['positive_'+tag]=(alt*y).sum((1,2))
    return dict(**vals,energy=(y**2).sum((1,2)))
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,5);rows=q['cases'];folds=split(rows)
    save(D/'folds.json',folds)
    v=fc.native(nat,rows)
    for j,key in enumerate(['x','z','hs28','hs32']):
        np.savez(D/(key+'.npz'),**fit(v[key],folds));log(key,j+1,5)
    log('done',5,5)
def score(q,s,first):
    rows=q['cases'];folds=read(D/'folds.json')
    need(folds==split(rows),'split')
    report={};stats=[];tab=[]
    for group,mask in fc.masks(rows).items():
        n=int(sum(mask));out=report[group]=dict(genera=n)
        ix=np.random.default_rng(4475).integers(n,size=(4000,n))
        for key in ['x','z','hs28','hs32']:
            values={k:v[mask] for k,v in dict(np.load(D/(key+'.npz'))).items()}
            target=values['energy']
            def rate(x):
                u=x[ix].sum(1)/np.maximum(1.e-12,target[ix].sum(1))
                return [float(x.sum()/max(target.sum(),1.e-12)),*np.quantile(u,[.025,.975]).tolist()]
            z=out[key]=dict(mean=rate(target-values['mean']))
            for name in ('order','name','both'):
                x=rate(values['mean']-values[name])
                z[name]=dict(gain=x,raw=rate(target-values['raw_'+name]),R=rate(target-values[name]),
                    npos=int(sum(values['positive_'+name]>0)),passed=bool(n>=30 and x[0]>=.05 and x[1]>0))
                stats.append(dict(group=group,key=key,cue=name,n=n,mean=z['mean'][0],raw=z[name]['raw'][0],R=z[name]['R'][0],
                   gain=x[0],low=x[1],high=x[2],positive=z[name]['npos']))
        if group=='organ':
            t=[v for v in lines(nat.D) if v['stage']=='main' and v['panel']==group]
            shortcut=np.array([HUES.index('white'),HUES.index('red')])
            y=np.array([v['gold'] for v in t]).reshape(-1,4,2)
            w=np.array([v['word'] if v['first']==v['word'] else -1 for v in t]).reshape(-1,4,2)
            out['shortcut']=dict(formats=len(t)//2,prediction=int((w==shortcut).all(2).sum()),
                exact=int((w==y).all(2).sum()),reference=int((y[:,0]==shortcut).all(1).sum()),
                all8=int((w==y).all((1,2)).sum()),all8shortcut=int((w==shortcut).all((1,2)).sum()),
                all8both=int(((w==shortcut)&(w==y)).all((1,2)).sum()))
    v=np.load(D/'x.npz')
    for j,r in enumerate(rows[::8]):
        tab.append(dict(genus=r['genus'],panel=r['panel'],pair=r['pair'],train=len(folds[j]),**{k:float(x[j]) for k,x in v.items()}))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
