"""Class-weighted finite difference and prediction scores."""
from p4659_geometry import *
import csv
def subsets(items):
    both=np.array([o['both']for o in items])
    out={'strict':both,'all':np.ones(len(items),bool)}
    if 'distinct'in items[0]:
        out['distinct']=both&np.array([o['distinct']for o in items])
    return out

def report(items,metrics):
    groups=np.array([o['group']for o in items])
    fields=np.array([[np.broadcast_to(x,(len(items),))for x in value]for value in metrics.values()])
    answer={}
    for label,mask in subsets(items).items():
        classes=np.unique(groups[mask])
        k=len(classes)
        if k==0:continue
        basis=(groups[None,:]==classes[:,None])&mask
        weights=basis/basis.sum(1,keepdims=True)
        means=weights@fields.reshape(-1,len(items)).T
        resamples=np.random.default_rng(4659).multinomial(k,np.full(k,1/k),5000)
        sums=np.vstack([np.ones(k),resamples])@means
        assert (sums[:,1::2]>1e-20).all()
        values=sums[:,::2]/sums[:,1::2]
        est=np.vstack([values[0],np.quantile(values,[.025,.975],axis=0)]).T.tolist()
        answer[label]=dict(zip(metrics,est))
    return answer
def gram(d,v):
    return np.stack([energy(d),np.sqrt(2)*dot(d,v),energy(v)],-1)
def cosine(a,b):
    return np.sum(unit(a)*unit(b),-1)
def add_geometry(metrics,raw,j,test):
    x0,d0,v0=[z[j]for z in local(raw,'open')]
    g0=gram(d0,v0)
    for mode in modes:
        x,d,v=[z[j]for z in local(raw,mode)]
        e=energy(x)
        g=gram(d,v)
        local_ab=geometric(x,v)
        def add(k,n,den=1):metrics[mode+'_'+k]=(n,den)
        add('A',dot(x,v),e)
        add('B',energy(v),e)
        add('star',local_ab[:,2]*e,e)
        add('dx',energy(x-d),e)
        add('align',cosine(d,v))
        add('psd',np.maximum(0,1-cosine(d,v)**2))
        if test:
            _,dh,vh=[z[j]for z in local(raw,mode,True)]
            add('stepD',energy(d-dh),energy(dh))
            add('stepV',energy(v-vh),energy(vh))
        if mode!='open':
            add('base',energy(raw[mode+'_native'][j]-raw['open_native'][j]))
            for name,ref,target in [('D',d0,d),('V',v0,v),('G',g0,g)]:
                err=energy(target-ref)
                alt=energy(target-np.roll(ref,2,axis=0))
                add(name+'reuse',energy(target)-err,energy(target))
                add(name+'interaction',err,energy(ref))
                add(name+'cos',cosine(target,ref))
                add(name+'vsRoll',alt-err,energy(target))
            add('angleDrift',abs(cosine(d,v)-cosine(d0,v0)))
            add('gainDrift',abs(np.log(energy(v)/energy(d))-np.log(energy(v0)/energy(d0)))/2)
            add('ownVsAlias',energy(v-d0)-energy(v-v0),energy(v))
            add('driftCost',abs(local_ab[:,1]-geometric(x0,v0)[:,1])*e,e)
def compare(metrics,raw,forecast,j):
    for i,mode in enumerate(modes):
        x,d,v=[z[j]for z in local(raw,mode)]
        e=energy(x)
        actual=geometric(x,v)
        for k,estimate in zip(methods,forecast[i,:,j]):
            for p,term in enumerate(['A','B','star']):
                diff=abs(estimate[:,p]-actual[:,p])
                metrics[f'{mode}_{term}err_{k}']=(diff*e,e)
                metrics[f'{mode}_{term}hat_{k}']=(estimate[:,p]*e,e)
            metrics[mode+'_sat_'+k]=(((estimate[:,2]==0)|(estimate[:,2]==1)).astype(float),1)
        for term in ['A','B','star']:
            for key in ['mean','form','E','h4','vector']:
                a=metrics[f'{mode}_{term}err_{key}'][0]
                b=metrics[f'{mode}_{term}err_h8'][0]
                metrics[f'{mode}_{term}gain_{key}']=(a-b,e)
    y={k[5:]:a[j]for k,a in raw.items()if k.startswith('open_')}
    loss={k:energy(z-y['native'])for k,z in y.items()}
    e=loss['erase']
    grid=['erase','quarter','half','full']
    best=np.argmin([loss[k]for k in grid],axis=0)
    metrics['grid']=(e-np.min([loss[k]for k in grid],axis=0),e)
    metrics['quarterVsNeg']=(loss['negative']-loss['quarter'],e)
    metrics['damage']=(e,1)
    for key,z in loss.items():
        metrics['R_'+key]=(e-z,e)
        metrics['flip_'+key]=((y[key].argmax(-1)!=y['native'].argmax(-1)).astype(float),1)
        metrics['vs_'+key]=(z-loss['h8'],e)
    x,_,v=[z[j]for z in local(raw,'open')]
    for key,dose in zip(methods,forecast[0,:,j,:,2]):
        metrics['cal_'+key]=(abs(loss[key]-energy(x-v*dose[:,None])),e)
    return geometric(x,v),np.array([0,.25,.5,1])[best],loss
def analyze(tag,step):
    test=step==3
    items=read((B if test else O58)/'pairs.json')
    raw=measured(tag,step)
    result=[]
    records=[]
    if test:forecast=np.load(B/(tag+'_modes.npy'))
    for j in [0,1]:
        metrics={}
        add_geometry(metrics,raw,j,test)
        if test:
            actual,grid,loss=compare(metrics,raw,forecast,j)
            for i,a in enumerate(items):
                r=dict(i=i,name=a['names'][j],other=items[i^1]['names'][j],alias=a['names'][1-j],group=a['group'],
                       side=j,both=a['both'],distinct=a['distinct'],gold=colors[a['gold']],A=actual[i,0],B=actual[i,1],
                       star=actual[i,2],grid=grid[i])
                for method,vals in zip(methods,forecast[0,:,j,i]):
                    for key,z in zip(['A','B','dose'],vals):r[method+'_'+key]=z
                r.update({'loss_'+k:v[i]for k,v in loss.items()})
                records.append(r)
        result.append(report(items,metrics))
    kind='new' if test else 'old'
    write(B/(tag+'_'+kind+'.json'),result)
    if test:
        with (B/(tag+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    print(tag,kind,time.strftime('%T'))
if __name__=='__main__':
    check_write(B,256<<20)
    for tag in sys.argv[2:]or tags:analyze(tag,int(sys.argv[1]))
