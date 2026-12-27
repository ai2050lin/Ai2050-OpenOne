"""Paired comparisons on the same 96 held objects. No repetition over packs or prompts."""
from p4691_geometry import *
from p4690_stats import mse,flips
def inputs(tag):
    tr=B/(tag[0]+'t')
    te=B/tag[0]
    lock=read(te/'lock.json')
    assert lock['digest']==sha(te/'forecast.npz') and lock['train']==sha(tr/'done.json')
    assert lock['code']==sha(ROOT/'tests/gpt5/p4691_predict.py')
    assert (te/'lock.json').stat().st_mtime<(te/'arms.npz').stat().st_mtime
    a=dict(np.load(te/'forecast.npz'))
    z=dict(np.load(te/'arms.npz'))
    ref=center(np.load(tr/'arms.npz')['base']).reshape(3,8,3,2,11).mean(2)
    y=center(z['base']).reshape(96,2,11)
    estimates={'given':ref[:,test_labels]}
    for name in ['mean','direct','shared','joint','0','4','8']:
        k,method=(int(name),'joint') if name.isdigit()else (14,name)
        estimates[name]=np.stack([[a[f'{k}_{r}_{f}_{method}']for f in [0,1]]for r in range(3)]).transpose(0,2,1,3)
    return y,ref,z,estimates
def boundary(y,estimates):
    left,right=np.triu_indices(11,1)
    order=y[:,0].argsort(-1)[:,-2:]
    def scores(p):
        err=p[:,0]-y[:,0]
        gap=np.take_along_axis(err,order,axis=1)
        return dict(mse=mse(err),gap=abs(gap[:,1]-gap[:,0]),all55=np.abs(err[:,left]-err[:,right]).mean(1),
            accuracy=(p[:,0].argmax(-1)==order[:,1]).astype(float),
            both=(p[:,0].argsort(-1)[:,-2:]==order).all(-1).astype(float),
            third=((p[:,0].argmax(1)[:,None]!=order).all(1)).astype(float),
            shift=mse(p[:,1]-p[:,0]-y[:,1]+y[:,0]))
    primary=scores(estimates['joint'].mean(0))
    results={}
    for name,banks in estimates.items():
        a=banks.mean(0)
        current=scores(a)
        gains={k:ci((v-primary[k])*(-1 if k in ['accuracy','both']else 1)) for k,v in current.items()}
        results[name]=dict(metrics={k:v.mean()for k,v in current.items()},gain=gains,
            packs=[{k:v.mean()for k,v in scores(p).items()}for p in banks],
            flips=flips(y[:,0],y[:,1],a[:,0],a[:,1]),
            realStart=flips(y[:,0],y[:,1],y[:,0],y[:,0]+a[:,1]-a[:,0]),
            perClass={k:v.reshape(4,8,3).mean((0,2)).tolist()for k,v in current.items()})
    return results
def effect(tag,y,ref,z,k):
    def arm(key):
        return center(np.stack([z[f'{k}_{r}_{key}']for r in range(3)])).reshape(3,96,2,11)
    axis=unit(ref-ref.mean(1,keepdims=True))[:,test_labels]
    def average(v):
        return dict(value=ci(v.mean((0,2))),classCI=ci(v.mean((0,2)),test_labels),
            packs=v.mean((1,2)).tolist(),prompt=v.mean((0,1)).tolist(),
            byClass=v.reshape(3,4,8,3,2).mean((0,1,3,4)).tolist())
    errors={};projection={};hits={};risk={}
    for key in ['noC','noD','neither','random','half','ownC','otherC','ownD','wrongD','otherD']:
        value=arm(key)
        err=y-value
        errors[key]=(err**2).mean(-1)
        projection[key]=(err*axis).sum(-1)
        hits[key]=(value.argmax(-1)==y.argmax(-1)).astype(float)
        risk[key]=average(errors[key])
    score=dict(risk=risk,agreement={a:average(v)for a,v in hits.items()},
          projection={a:average(v)for a,v in projection.items()})
    gains={'category':average(projection['noC']-projection['random'])}
    for arm0,arm1,label in [('noC','ownC','C'),('otherC','ownC','CvsOther'),('noD','ownD','D'),
                            ('wrongD','ownD','DvsWrong'),('otherD','ownD','DvsOther')]:
        gains[label]=average(errors[arm0]-errors[arm1])
    score['gain']=gains
    # Exact decomposition on output scores around the joint removal condition.
    interaction=y-arm('noC')-arm('noD')+arm('neither')
    score['interaction']=average((interaction**2).mean(-1))
    score['interactionFraction']=float(np.sqrt((interaction**2).mean()/errors['neither'].mean()))
    s=np.load(B/tag[0]/f'summary{k}.npy')
    score['energy']=average((s[...,0]/s[...,2])**2)
    score['Ccos']=average(s[...,3]);score['Dcos']=average(s[...,4])
    return score
def main(tag):
    y,ref,z,estimates=inputs(tag)
    result=dict(prediction=boundary(y,estimates))
    for k in (8,14):result[k]=effect(tag,y,ref,z,k)
    write(B/f'{tag}_score.json',result)
    for key,r in result['prediction'].items():print(tag,key,np.round(list(r['metrics'].values()),3))
    for k in [8,14]:
        print(tag,k,'interaction',round(result[k]['interactionFraction'],3))
        for key,r in result[k]['gain'].items():print(key,np.round(r['value'],4),np.round(r['packs'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or models:main(tag)
