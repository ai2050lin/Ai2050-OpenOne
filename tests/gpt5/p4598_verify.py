"""Repeat sealed fit and recompute raw effects without the original reducers."""
from p4598_relay import *
def refit():
    checkseal()
    pred=generate98(False);signed=np.load(D/'pred.npz')
    err=max(float(abs(pred[k]-signed[k]).max()) for k in pred)
    need(err<1.e-6,'refit')
    save(D/'refit.json',dict(time=clock(),err=err,seal=sha(D/'seal.json')))
    print('max refit delta',err)
def audit():
    dr,rr,c,aliases,a,h,u,v,w,fam,gold,z=read98('test1')
    relayreport(False)
    check(D/'seal.json',jsonread(D/'refit.json')['seal'])
    need(jsonread(D/'refit.json')['err']<1.e-6,'refit')
    r=jsonread(D/'result.json');t0=jsonread(D/'startpoints.json')
    for k,digest in t0['source'].items():check(dr/k,digest)
    base=np.load(dr/'effects.npz')
    def avg(z,f):
        return np.mean([np.mean(z[f==tag],dtype=float) for tag in set(f)])
    def match(x,y):need(abs(x-y)<1.e-8,'raw: '+str((x,y)))
    F=fam[a]
    def rawloss(X,Y):
        e=X.astype(float)-Y.astype(float)
        e-=e.sum(-1,keepdims=True)/11
        return (e**2).mean(-1)
    target=base['nat40'][:,np.stack([a,h],axis=1)]
    X=base['cross40']
    norm0=avg(rawloss(X[:,1],target).transpose(1,0,2),F)
    match(r['main']['baseline'],norm0)
    for k,V in zip(arms98,X.transpose(1,0,2,3,4)):
        info=r['main']['methods'][k]
        delta=rawloss(V,target).transpose(1,0,2)
        match(info['gain'][0],1-avg(delta,F)/norm0)
        match(info['top'][0],avg((target.argmax(-1)==V.argmax(-1)).transpose(1,0,2),F))
    Y=base['alias40'];source=base['nat40'][:,u]
    for key,m in [('all',np.ones(len(u),bool)),('genus',np.array([v['genus']for v in aliases])),('equal',np.array([v['equal']for v in aliases]))]:
        ls=[avg(rawloss(row,source).T[m],fam[u[m]]) for row in Y.transpose(1,0,2,3)]
        match(1-ls[1]/ls[0],r['alias'][key]['partial'][0])
    S=np.load(dr/'h20.npy');U=np.load(D97/'grad1/local/basis.npz')['active'][:,:64]
    truth=S@U;pred=dict(np.load(D/'pred.npz'))
    G=np.load(D/'gates.npz')
    for k in ['global','plain','dynamic']:
        weights=G[k]
        match0=sum(weights[:,j,None]*pred[model]for j,model in enumerate(methods[:4]))
        need(abs(match0-pred[k]).max()<1.e-5 and abs(weights.sum(1)-1).max()<1.e-6,'gates')
    pred.update(dict(np.load(D/'teacher.npz')))
    pred.update({f'copy{s}':np.load(dr/f'h{s}.npy')@U for s in (8,14)})
    ix=np.r_[0,[len(v['token']) for v in rr]].cumsum()
    def paired(s):
        return [s[ix[j]:ix[j+1]].astype(float)-s[ix[k]:ix[k+1]].astype(float)for j,k in zip(a,h)]
    d=paired(truth);den=avg(np.array([np.mean(m*m)for m in d]),F)
    for k,y in pred.items():
        e=np.array([((l-p)**2).mean() for l,p in zip(d,paired(y))])
        gain=1-avg(e,F)/den
        match(gain,t0['metrics']['methods'][k]['gain'][0])
        if k in methods:match(gain,r['coeff']['methods'][k]['gain'][0])
    pr=jsonread(D/'prefix.json')
    for k in methods:
        match(pr['first']['models'][k]['contribution']+pr['rest']['models'][k]['contribution'],r['coeff']['methods'][k]['gain'][0])
    print('self, aliases, gates, starts, projections and sealed fit OK')
def manifest():
    paths=sorted(v for v in D.rglob('*') if v.is_file()and v!=D/'final.json')+sorted(Path(__file__).parent.glob('p4598_*.py'))
    files={p.resolve().relative_to(ROOT).as_posix():sha(p) for p in paths}
    if (D/'final.json').exists():need(jsonread(D/'final.json')['files']==files,'hashes')
    else:save(D/'final.json',dict(time=clock(),phase=4598,files=files,parent=prior,offline=True))
    print(len(files),sum(p.stat().st_size for p in paths),sha(D/'final.json'))
if __name__=='__main__':
    if sys.argv[-1]=='refit':refit()
    else:
        audit()
        if sys.argv[-1]=='final':manifest()
