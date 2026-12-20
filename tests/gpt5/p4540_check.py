"""Measure the registered estimands without promoting reused items to blind evidence."""
from p4540_base import *
from statistics import NormalDist
from threadpoolctl import threadpool_limits
from scipy.stats import binomtest
def getdata(run):
    root=R/run;d=root/'local';p=read(root/'offline_plan.json');ix=read(d/'index.json')
    require(ix['state']=='completed'and ix['plan']==sha(root/'offline_plan.json') and p['parent']==sha(OUT)==PARENT,'complete')
    require(all(sha(d/k)==v for k,v in ix['files'].items()),'files')
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'versions')
    require(p['items']==arrange(p['mode'])[0]and p['arms']==ARMS,'matches')
    r=p['items'];meta={k:np.array([v[k]for v in r]) for k in r[0]}
    detail=dict(np.load(d/'detail.npz'));scores=np.load(d/'scores.npz')
    V=scores['scores'].astype(float);L=V[:,:,:11]
    require(np.isfinite(V).all()and np.isfinite(scores['kl']).all()and all(np.isfinite(x).all()for x in detail.values()),'finite')
    require(np.array_equal(V[:,0],V[:,31]) and np.array_equal(V[:,0],V[:,18]),'reinsert')
    hist=np.load(source(4534,'behavior','panel.npz'))['obs']
    use=meta['register']<2
    expected=hist[meta['subject'][use],meta['register'][use],meta['order'][use]]
    err=np.max(abs(expected[:,:11]-V[use,0,:11]))
    require(err<1.e-4,'old group score '+str(err))
    raw=np.where(V[:,:,13]>V[:,:,14],V[:,:,11],-1).astype(int)
    token=np.full_like(raw,-1)
    for j,colors in enumerate(p['choices']):token[np.isin(raw,colors)]=j
    win=np.where((L==L.max(2,keepdims=True)).sum(2)==1,L.argmax(2),-1)
    C=L-L.mean(2,keepdims=True);D=np.linalg.norm(C-C[:,:1],axis=2)
    return dict(p=p,ix=ix,r=r,d=d,meta=meta,detail=detail,V=V,L=L,kl=scores['kl'],D=D,win=win,
        ok=win==meta['gold'][:,None],raw=raw,token=token,err=float(err))
def boot(x,f,g=None):
    f=np.array(f);x=np.asarray(x,float).reshape(len(f),-1)
    if g is not None:
        key,ii,inv,n=np.unique(g,return_index=True,return_inverse=True,return_counts=True)
        x=np.stack([np.bincount(inv,weights=k)for k in x.T],1)/n[:,None];f=f[ii]
    fam,idx,cnt=np.unique(f,return_inverse=True,return_counts=True)
    summed=np.stack([np.bincount(idx,weights=k)for k in x.T],1)
    w=np.random.default_rng(4540).multinomial(len(fam),np.ones(len(fam))/len(fam),size=4000)
    samples=(w@summed)/(w@cnt)[:,None]
    return np.stack([x.mean(0),*np.quantile(samples,[.025,.975],axis=0),samples.std(0,ddof=1)],1)
def same(X):
    return (np.array(X['p']['donors'])[:,2]>=0)
def interaction(X):
    D=X['D']
    return D[:,15]-D[:,14]-D[:,20]+D[:,19]
def prep(run):
    X=getdata(run);m=X['meta'];s=(np.arange(len(X['r']))>=12)&(m['register']==0)
    y=X['ok'][s].astype(int);delta=y[:,0]-y[:,1];flip=float(abs(delta).mean())
    require(len(y)==736,'pilot')
    se=boot(delta,m['family'][s])[0,3];ss=same(X)&(np.arange(len(X['r']))>=12)
    a=interaction(X);med=boot(a[ss],m['family'][ss],m['genus'][ss])[0]
    def power(effect,sigma):
        return float(NormalDist().cdf(effect/max(sigma,1.e-12)-NormalDist().inv_cdf(.975)))
    # Family count scaling, assumes future between-family variance like pilot. Sensitivity only.
    e=se*np.sqrt(len(set(m['family'][s]))/33)
    ev,don=arrange('eval')
    fm=len(set(v['family']for i,v in enumerate(ev)if don[i][2]>=0))
    z=med[3]*np.sqrt(len(set(m['family'][ss]))/fm)
    report=dict(provenance=X['p']['provenance'],pilot=run,control=PARENT,code=sha(Path(__file__)),cuda=sha(HERE/'p4540_cuda.py'),
        scoringError=X['err'],binary=dict(n=len(delta),flip=flip,drop=float(delta.mean()),se=float(se),
            nominal=check_phase(.05,796,flip or .10),planned=check_phase(.05,796,.10),estimatedClusterPower=power(.05,e),
            projectedSE=float(e),mde80=float(e*2.802)),
        rescue=dict(rows=int(ss.sum()),families=fm,dev=float(med[0]),projectedSE=float(z),mde80=float(2.802*z),estimatedClusterPower=power(.10,z)),
        scope='No held evaluation labels used. Report design sensitivity without equating the finite panel to population generalization. Repeated subjects and overlapping genera are not additional independent samples.',
        runEval=bool(check_phase(.05,796,.10)['pass'] and power(.10,z)>=.8))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if (R/'advance.json').exists():require(report==read(R/'advance.json'),'unchanged')
    else:save(R/'advance.json',report)
if __name__=='__main__':
    with threadpool_limits(limits=3):prep(sys.argv[1])
