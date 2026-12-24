from p4592_completion import *
def analyze(z,base,mat,models,n,stage):
    y=z[:,n:,n:]
    wt=weights9(np.arange(24));perm=np.random.default_rng(4592).choice([-1.,1.],(100000,24))
    loss=lambda x:(x*x).reshape(24,-1).mean(1)
    methods={};gains={}
    for k,v in models.items():
        e=v-y;gains[k]={'total':loss(e),'inter':loss(dc(e))}
        a=base.argmax(-1)[:,None,None];b0=y.argmax(-1);c=v.argmax(-1)
        methods[k]=dict(changed=int((a!=b0).sum()),recovered=int(((a!=b0)&(c==b0)).sum()),mislead=int(((a==b0)&(c!=b0)).sum()),correct=int((b0==c).sum()))
    tests={};simple=['add','zero','form','copy','col']
    for task in ['total','inter']:
        baseline=np.stack([wt@gains[k][task]for k in simple])
        for k,l in gains.items():
            v=l[task];desc=dict(best=simple[int(baseline[:,0].argmin())],vsBest=ci(1-(wt@v)/baseline.min(0)),vsAdd=ci(1-(wt@v)/baseline[0]),vsZero=ci(1-(wt@v)/baseline[1]))
            methods[k][task]=desc
            if k=='low':
                diffs=np.stack([gains[a][task]-v for a in simple]).T
                p=(1+(np.abs(perm@diffs)>=np.abs(diffs.sum(0))-1e-10).sum(0))/100001
                tests[task]=dict(p=float(p.max()),lo=desc['vsBest'][1])
    adj=0
    for i,k in enumerate(sorted(tests,key=lambda t0:tests[t0]['p'])):
        a=tests[k];a['holm']=adj=max(adj,min(1.,(2-i)*a['p']));a['pass']=a['lo']>0 and adj<.05
    print(stage,n,tests)
    for k in models:
        if k in ['low','low1','add','form','copy','col','unregularized']:
            print(k,*(np.round(methods[k][task]['vsBest'],3)for task in ['total','inter']),methods[k]['correct'])
    return dict(tests=tests,methods=methods)
def score():
    z,base=anchor_mat('anchor1');y,other=anchor_mat('rest1')
    check(D/'anchorSeal.json',jsonread(D/'rest1/offline_plan.json')['design']['seal'])
    a=jsonread(D/'anchorSeal.json')
    check(D/'anchorPred.npz',a['pred']);check(Path(__file__).with_name('p4592_completion.py'),a['code'])
    need(a['time']<jsonread(D/'rest1/local/index.json')['start'] and abs(base-other).max()<.0002,'seal')
    z[:,2:,2:]=y[:,2:,2:];need(np.isfinite(z).all(),'grid')
    data={};t=np.load(D/'anchorPred.npz');dev=cent(tables('dev')[0])
    for n in [2,3]:
        if n==2:models=dict(t)
        else:
            models=controls(z,n,base)
            for r,k in [(1,'low1'),(2,'low')]:
                lam,_=select(dev,n,r);models[k]=estimate(z,n,lam,r)
        for m,sl0 in [('held',slice(48,None)),('other',slice(0,48))]:
            data[m+str(n)]=analyze(z[sl0],base[sl0],y[sl0],{k:v[sl0]for k,v in models.items()},n,m)
    save(D/'anchorResults.json',data)
    np.savez(D/'anchorGrid.npz',centered=z,natural=base)
if __name__=='__main__':score()
