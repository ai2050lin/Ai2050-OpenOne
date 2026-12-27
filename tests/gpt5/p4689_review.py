"""All predictions are verified before outcomes are read. Groups are the resampling units."""
from p4689_predict import *
import itertools
methods=['old','mean','raw','0','8','14']
def ci(val,groups):
    val=np.asarray(val,float)
    ids,ix=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(4689)
    w=rng.integers(len(ids),size=(4000,len(ids)))
    totals=np.bincount(ix,weights=val)[w].sum(1)
    counts=np.bincount(ix)[w].sum(1)
    return [val.mean(),*np.quantile(totals/counts,[.025,.975])]
def flip(y,a,Y,A):
    first,last,est0,est1=[z.argmax(-1)for z in [y,a,Y,A]]
    yes=first!=last
    pred=est0!=est1
    tp,fp,fn,tn=[int(q.sum())for q in [yes&pred,~yes&pred,yes&~pred,~yes&~pred]]
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,tn=tn,exact=int(((first==est0)&(last==est1)).sum()),
                exactFlip=int(((first==est0)&(last==est1)&yes).sum()),
                FPR=fp/(fp+tn)if fp+tn else None,recall=tp/(tp+fn)if tp+fn else None,
                gainOverStable=tp-fp)
def gap(y,order):
    return y[np.arange(len(y)),order[:,-1]]-y[np.arange(len(y)),order[:,-2]]
def errors(y,p,groups):
    order=y.argsort(-1)
    top=order[:,-1]
    actual=gap(y,order)
    left,right=np.triu_indices(11,1)
    res={}
    details={}
    for k,a in p.items():
        e=a-y
        r=a.argsort(-1)
        signed=np.abs(gap(a,order)-actual)
        hits=top==r[:,-1]
        res[k]=dict(n=len(a),mae=signed.mean(),hits=int(hits.sum()),gapMAE=np.abs(gap(a,r)-actual).mean(),
                    pairMAE=np.abs(e[:,left]-e[:,right]).mean(),both=int((order[:,-2:]==r[:,-2:]).all(1).sum()),
                    reverse=int((gap(a,order)<0).sum()),rms=np.sqrt((e*e).mean()))
        details[k]=signed,hits.astype(float)
    return dict(metrics=res,groups=len(set(groups)),
        gain={k:dict(error=ci(details[k][0]-details['14'][0],groups),winner=ci(details['14'][1]-details[k][1],groups))
              for k in ['old','mean','raw','8']})
def split_error(y,a,group):
    e=a-y
    offset=np.empty_like(e)
    true=np.empty_like(e)
    for j in set(group):
        i=group==j
        offset[i]=e[i].mean(0)
        true[i]=y[i].mean(0)
    return dict(total=(e**2).mean(),shared=(offset**2).mean(),individual=((e-offset)**2).mean(),
                truthShared=(true**2).mean(),truthIndividual=((y-true)**2).mean())
def load(tag,field):
    d=B/tag[0]
    lock=read(d/'lock.json')
    assert sha(d/'forecast.npz')==lock['digest'] and sha(ROOT/'tests/gpt5/p4689_predict.py')==lock['code']
    assert (d/'lock.json').stat().st_mtime<(d/'arms.npz').stat().st_mtime
    data=read(B/f'{tag}_test.json')
    f=dict(np.load(d/'forecast.npz'))
    ids=f[field+'_ids']
    rows=[data[i]for i in ids]
    assert all(not r['dev']and ((r['category']=='plant')==(field=='plant'))for r in rows)
    z=dict(np.load(d/'arms.npz'))
    a=arms if field=='food'else arms[:1]
    truth=center(np.stack([z[k][ids]for k in a],1))
    pred={k:f[field+'_'+k]for k in methods}
    assert all(truth.shape==v.shape for v in pred.values())
    return rows,truth,pred
def analyze(tag,field):
    rows,y,p=load(tag,field)
    out={}
    for f in range(3):
        i=np.array([j for j,r in enumerate(rows)if r['frame']==f])
        start=np.array([j for j,r in enumerate(rows)if r['frame']==0])
        assert all([(rows[j][k]==rows[l][k])for j,l in zip(i,start)for k in ['obj','role','version']])
        groups=np.array([rows[j]['family'if field=='plant'else 'obj']for j in i])
        group=np.array([2*rows[j]['version']+rows[j]['role']for j in i])
        base=y[i,0]
        a={k:v[i,0]for k,v in p.items()}
        ans=errors(base,a,groups)
        ans['classes']={}
        for cat in set(r['category']for r in rows):
            sel=np.array([rows[j]['category']==cat for j in i])
            ans['classes'][cat]=errors(base[sel],{k:v[sel]for k,v in a.items()},groups[sel])['metrics']
        ans['mse']={k:split_error(base,v,group)for k,v in a.items()}
        changes={'role':(i[::2],i[1::2],0)}
        if f:
            changes['wording']=(start,i,0)
            ans['shiftMSE']={k:split_error(base-y[start,0],v[i,0]-v[start,0],group)for k,v in p.items()}
        for l in range(1,y.shape[1]):changes[arms[l]]=(i,i,l)
        ans['flips']={key:{k:flip(y[u,0],y[v,j],w[u,0],w[v,j])for k,w in p.items()}for key,(u,v,j)in changes.items()}
        out[str(f)]=ans
    write(B/f'{tag}_{field}.json',out)
    for k,j in out.items():
        if k=='0':continue
        print(tag,field,k,'mae,hit',[(l,round(v['mae'],3),v['hits'])for l,v in j['metrics'].items()])
        print('word',j['flips']['wording']['14'])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:
        for field in ['food','plant']:analyze(tag,field)
