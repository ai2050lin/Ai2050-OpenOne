"""Family exclusion for the P4464 predeclared USDA comparison. No GPU."""
import csv,time,re
from collections import Counter
from wordfreq import zipf_frequency
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits
from p4464_decode import (r,m,D,src,host,need,np,read,save,check_write,f64,HUES,LAYERS,parent)
from p4462_run import maxima,center,rival,gap

def mat(x):
    norm=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
    return x/norm
def gram(x):return x@x.T
def block(k,train):
    t=k[:,train].mean(1)
    c=k-t[:,None]-t[None,:]+t[train].mean()
    return c/max(1e-12,c.diagonal()[train].mean())
def fixed(q):
    rows=q['cases'][::8]
    with np.load(r.D/'embeddings.npz') as f:
        vocab=f['keys'];vectors=f64(f['vectors'])
    ind={int(v):i for i,v in enumerate(vocab)}
    seq=[[ind[x['ids'][j]] for j in x['spans']['N']] for x in rows]
    rand=np.random.default_rng(4464).standard_normal(vectors.shape)
    def mean(X):return mat(np.stack([X[i].mean(0) for i in seq]))
    def end(X):return mat(np.stack([X[i[-1]] for i in seq]))
    grams=dict(mean=gram(mean(vectors)),last=gram(end(vectors)),random=(gram(mean(rand))+gram(end(rand)))/2)
    text=[v['noun'].lower() for v in rows]
    counts=CountVectorizer(analyzer='char_wb',ngram_range=(2,4),binary=True,dtype=np.float64).fit_transform(text)
    grams['char']=gram(mat(counts.toarray()))
    nums=np.array([[len(t),len(t.split()),len(seq[i]),zipf_frequency(t,'en'),np.mean([zipf_frequency(w,'en') for w in t.split()]),i%2]
                   for i,t in enumerate(text)])
    grams['frequency']=gram(nums/np.array([25,3,6,5,5,1]))
    with (m.SOURCE/'plants.csv').open(encoding='utf-8-sig',newline='') as f:names={z['symbol']:z for z in csv.DictReader(f)}
    groups=[]
    for x in rows:
        fields=names[x['symbol']]
        groups.append(' '.join([k+'_'+v.strip().replace(' ','_') for k in ['group','growth_habits','durations'] for v in fields[k].split(';')]))
    grams['category']=gram(mat(CountVectorizer(binary=True,dtype=np.float64).fit_transform(groups).toarray()))
    return grams
def targets(q):
    raw=[];z=[]
    for key in ['pilot','main']:
        with np.load(r.D/(key+'_base.npz')) as f:raw.append(f['raw'].astype(float))
        with np.load(r.D/(key+'_B34.npz')) as f:z.append(f64(f['product'][:,9998]))
    values=maxima(np.concatenate(raw),q)[0]
    full=np.column_stack([center(values),gap(values),np.concatenate(z)])
    return full.reshape(256,4,2,13).mean(1)
def contextual(grams,log):
    for idx,l in enumerate(LAYERS):
        v=np.concatenate([np.load(r.D/f'{x}_hs{l:02d}.npy',mmap_mode='r')[:,[0,3]] for x in ['pilot','main']])
        v=f64(v).reshape(256,4,2,2,5120).mean(1)
        for j in range(2):
            grams[j]['hs'+str(l)]=np.mean([gram(mat(v[:,j,i])) for i in [0,1]],axis=0)
        log(idx+2)
def metrics(truth,target,pred,ia):
    y=truth[ia]
    v=pred[ia]
    p=v[:,:11]
    cls=p.argmax(1)
    per=[(cls[y==x]==x).mean() for x in np.unique(y)]
    rmse=lambda a:float(np.sqrt(np.mean(a*a)))
    return dict(n=len(y),loss=float(-np.log(p[np.arange(len(y)),y]).mean()),correct=int((y==cls).sum()),
        accuracy=float((y==cls).mean()),macro=float(np.mean(per)),
        vector=rmse(v[:,11:22]-target[ia,:11]),white=rmse(v[:,22]-target[ia,11]),
        unit=rmse(v[:,23]-target[ia,12]),rival=int((rival(v[:,11:22])==rival(target[ia,:11])).sum()))
def forecast(k,y,t,tr,te):
    # One pseudocount per colour, one vote per species over both aliases.
    Y=np.eye(11)[y]
    prior=(Y[tr].sum(0)/2+1)/(len(tr)/2+11)
    a=np.column_stack([Y,t]);avg=a[tr].mean(0)
    if k is None:inc=np.zeros((len(te),24))
    else:
        z=k[np.ix_(tr,tr)].copy()
        z.flat[::len(z)+1]+=max(1e-8,.10*z.diagonal().mean())
        inc=k[np.ix_(te,tr)]@np.linalg.solve(z,a[tr]-avg)
    pred=inc+avg
    ln=np.log(prior)[None,:]+3*inc[:,:11]
    exp=np.exp(ln-ln.max(1,keepdims=True))
    pred[:,:11]=exp/exp.sum(1,keepdims=True)
    return pred
@threadpool_limits.wrap(limits=2)
def compute(q,split,first):
    start=time.monotonic()
    def log(i):
        sec=time.monotonic()-start
        check_write(D,2**28)
        need(sec<900,'budget')
        if first:
            line=f'{parent.now()} CPU {i}/17 elapsed={sec:.2f}s ETA={sec*(17-i)/max(1,i):.1f}s'
            with (D/'output.log').open('a',encoding='utf8') as f:print(line,file=f)
            print(line,flush=True)
    log(0)
    rows=q['cases'][::8]
    labels=np.array([x['gold'] for x in q['cases']]).reshape(256,4,2)
    need(np.array_equal(labels[:,0],labels[:,3]),'stable reference')
    y=labels[:,0]
    t=targets(q)
    family=np.array([x['family'] for x in rows])
    folds=np.repeat(split,2)
    features=fixed(q)
    grams=[features.copy(),features.copy()]
    log(1)
    contextual(grams,log)
    preds={};minor=np.zeros((256,2),bool)
    for j in range(2):
        for f in range(5):
            tr=np.flatnonzero(folds!=f);te=np.flatnonzero(folds==f)
            need(not set(family[tr])&set(family[te]),'family')
            minor[te,j]=y[te,j]!=np.bincount(y[tr,j]).argmax()
            ks={k:block(x,tr) for k,x in grams[j].items()}
            ks['surface']=(ks['char']+ks['frequency']+ks['category'])/3
            ks['embed']=(ks['mean']+ks['last'])/2
            ks['primary']=(ks['surface']+ks['embed'])/2
            ks['sham']=(ks['surface']+ks['random'])/2
            ks['prior']=None
            for name,k in ks.items():
                preds.setdefault(name,np.zeros((256,2,24)))[:,j][te]=forecast(k,y[:,j],t[:,j],tr,te)
            log(7+j*5+f)
    table=[];losses={};detail=[]
    names=np.arange(256)
    filters=dict(all_rows=np.ones(256,bool),common=names%2==0,scientific=names%2==1,
        without_hint=np.array([not x['hint'] for x in rows]),unseen_genus=np.array([x['newgenus'] for x in rows]),
        main=np.array([x['stage']=='main' for x in rows]))
    def flatten(mat):return mat.reshape(512,-1)
    for method,data in preds.items():
        p=flatten(data)
        need(np.isfinite(data).all() and np.allclose(p[:,:11].sum(1),1),'valid')
        loss=-np.log(p[np.arange(512),y.ravel()]).reshape(256,2)
        losses[method]=loss
        masks={k:np.repeat(a,2) for k,a in filters.items()}
        masks.update(exception=minor.ravel(),flower=np.arange(512)%2==0,fruitseed=np.arange(512)%2==1)
        err=data[:,:,22]-t[:,:,11]
        for group,ix in masks.items():
            if not ix.any():continue
            z=metrics(y.ravel(),flatten(t),p,ix)
            valid=ix.reshape(256,2).all(1)
            diff=err[valid,0]-err[valid,1]
            table.append(dict(method=method,group=group,**z,paired_rmse=float(np.sqrt(np.mean(diff**2))) if len(diff) else None))
        for i,row in enumerate(rows):
            for j in [0,1]:
                detail.append(dict(case_id=row['case_id']+'_'+str(j)+'_'+method,symbol=row['symbol'],fold=int(folds[i]),
                    family=row['family'],name=row['name'],field=['flower','fruitseed'][j],method=method,
                    truth=HUES[y[i,j]],guess=HUES[data[i,j,:11].argmax()],loss=float(loss[i,j]),
                    exception=bool(minor[i,j]),M=float(t[i,j,11]),predicted=float(data[i,j,22])))
    best=min(['prior','char','frequency','category','surface','random','sham'],key=lambda key:losses[key].mean())
    families,inv=np.unique(family,return_inverse=True)
    n=len(families)
    w=np.random.default_rng(4464).multinomial(n,np.full(n,1/n),size=2000)
    def family_values(k):return np.bincount(inv,weights=losses[k].mean(1))
    delta=1-(w@family_values('primary'))/(w@family_values(best))
    improvement=float(1-losses['primary'].mean()/losses[best].mean())
    lo,hi=np.quantile(delta,[.025,.975]).tolist()
    exception=float(1-losses['primary'][minor].mean()/losses[best][minor].mean())
    gate=read(r.D/'main_gate.json')['passed']
    out=dict(best=best,folds=Counter(str(x) for x in split),families=n,improvement=improvement,lo=lo,hi=hi,
             exception=exception,criterion=bool(gate and improvement>=.10 and lo>0 and exception>0))
    path=D/'predictions.npz'
    if first:np.savez(path,truth=y,target=t,nonmodal=minor,**preds)
    with np.load(path) as f:
        need(all(np.array_equal(x,f[k]) for k,x in preds.items()),'predictions')
    src.write_csv(D/'metrics.csv',table)
    host.write(D,out,detail,[],first)
    log(17)
    print(out)
