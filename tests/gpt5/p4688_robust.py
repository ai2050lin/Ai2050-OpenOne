"""Post hoc alias-only donors and reversed-pair check. Independent bootstrap via counts."""
from p4688_metrics import *
from collections import defaultdict
def verify_boot(x,d=None):
    if d is None:d=np.ones_like(x)
    rng=np.random.default_rng(4688)
    w=np.array([np.bincount(rng.integers(len(x),size=len(x)),minlength=len(x))for _ in range(2000)])
    estimates=(w@x)/(w@d)
    return np.stack([x.sum(0)/d.sum(0),*np.percentile(estimates,[2.5,97.5],axis=0)],-1)
def compute(tag):
    p=read(B/'pairs.json')
    rows=read(B/f'{tag}_test.json')
    d=B/tag[0]
    z=np.load(d/'arms.npz')
    panel=p['strict_A_diff']
    cohort={i for i,_ in panel}
    mask=np.arange(1152)%12//2==2
    y=truth(d)[mask]
    pred=np.load(d/'forecast.npz')['14'][mask]
    def var(a):
        r=a.reshape(96,2,len(KIND),11)
        return ((r-r.mean(0))**2).mean((1,3))
    actual=var(y)
    interval=verify_boot(actual-var(y-pred),actual)
    report=read(B/f'{tag}_metrics.json')['newFrame']['14']['metrics']
    assert np.allclose(interval,[report[k]['gain'] for k in KIND],atol=1e-7)
    g=(z['on'].astype(float)-z['self'])
    assert all((rows[i]['source'],rows[i]['goal'])==(4,9)for i in cohort)
    def distance(x,i,j):
        v=x[i:i+2]-x[j:j+2]
        return np.std(np.delete(v,[4,9],axis=1),1).mean()
    result={}
    for key in ['all','otherAlias','symmetric']:
        bucket=defaultdict(list)
        records=[]
        for i,controls in panel:
            ds=defaultdict(list)
            for j in controls:
                if key!='all' and (j%12<6 or rows[j]['kind']!='A'):continue
                if key=='symmetric'and j-6 not in cohort:continue
                ds[j//12].append(distance(g,i,j))
            if not ds:continue
            wrong=np.array([np.mean(v) for v in ds.values()])
            alt=distance(g,i,i+6)
            bucket[i//12].append([wrong.mean()-alt,float(alt<wrong.min()),np.mean(alt<wrong)])
            records.append([int(i),int(len(ds)),float(alt),float(wrong.mean())])
        if bucket:
            u=np.array([np.mean(v,0)for v in bucket.values()])
            vals=verify_boot(u)
            if key=='all':assert np.allclose(vals[0],read(B/f'{tag}_aliases.json')['strict_A_diff']['gain'],atol=1e-6)
            result[key]=dict(n=len(u),k=len(records),difference=vals[0].tolist(),best=vals[1].tolist(),win=vals[2].tolist(),records=records)
            print(tag,key,len(u),len(records),vals[:,0],vals[0])
    write(B/f'{tag}_robust.json',result)
if __name__=='__main__':
    for tag in models:compute(tag)
