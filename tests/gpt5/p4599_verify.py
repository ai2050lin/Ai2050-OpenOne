"""Local audit. Recompute paired MSE from raw scores and path averages over all 24 orders."""
from p4599_score import *
from p4599_account import compute99,getlaw
import itertools
def refit():
    sealed()
    p=estimate99(material());err=max(float(abs(x-np.load(D/(k+'.npy'))).max())for k,x in p.items())
    need(err<1e-6,'refit')
    save(D/'refit.json',dict(time=clock(),seal=sha(D/'seal.json'),maxError=err))
    print('forecast reconstruction',err)
def close(x,y):
    need(abs(x-y)<1e-7,'recompute '+str((x,y)))
def audit(tag):
    dr,z,rr,f,gold=read(tag)
    need(jsonread(D/'refit.json')['maxError']<1e-6,'predict')
    check(D/'seal.json',jsonread(D/'refit.json')['seal'])
    note=jsonread(D/'result.json')
    def mse0(X,Y):
        d=X.astype(float)-Y.astype(float)
        return ((d-d.sum(-1,keepdims=True)/11)**2).mean((1,2))
    ln=np.load(D/'errors.npz')
    def score(x,f):
        return float(np.mean([np.mean(x[f==v])for v in sorted(set(f))]))
    E={}
    for name,u in zip(arms,z['y40']):
        E[name]=mse0(u,z['nat40'])
        need(np.max(np.abs(E[name]-ln[name]))<1e-9,'loss file')
    for k in [20,26,32,40]:
        y=z['y'+str(k)];base=z['nat'+str(k)]
        need(y.shape==(len(arms),425,2,11)and np.isfinite(y).all()and np.max(abs(y[15]-base))<.0005,'saved checkpoint')
    for key,mask in [('main',np.arange(len(f))<345),('same',np.arange(len(f))>=345)]:
        A=note[key];avg0=lambda x:score(x[mask],f[mask])
        den=avg0(E['f0'])
        for name in arms:
            loss=avg0(E[name]);close(loss,A['arms'][name]['mse'])
            close(1-loss/den,A['arms'][name]['recovery'][0])
        by={k:[]for k in bits}
        for order in itertools.permutations(bits):
            acc=0
            for term in order:
                prev=acc;acc+=bits[term]
                by[term].append((E[f'f{prev}']-E[f'f{acc}'])/den)
        for term,v in by.items():close(avg0(np.mean(v,axis=0)),A['tests']['phi'][term]['gain'][0])
        for name in A['prediction']:close(1-avg0(E[name])/avg0(E['avgName']),A['prediction'][name][0])
    X=np.load(dr/'n14.npy').astype(float)-np.load(dr/'n8.npy')
    I=np.r_[0,[v['end']-5 for v in rr]].cumsum()
    def cd(x,sign):
        return [(x[I[k]:I[k+1]]+sign*x[I[k+1]:I[k+2]])/2 for k in range(0,690,2)]
    settings=jsonread(D/'state.json')['predict']
    for name in ['local','fixed','dynamic','shuffled']:
        y=np.load(D/(name+'.npy')).astype(float)
        for mode,sgn in [('S',1),('D',-1)]:
            Y=cd(X,sgn);p0=cd(y,sgn)
            den=score(np.array([np.mean(x*x)for x in Y]),f[:345])
            err=score(np.array([np.mean((x-y)**2)for x,y in zip(Y,p0)]),f[:345])
            close(1-err/den,settings[name][mode+'full']['gain'][0])
    print('raw scores, controls, 24-order contributions, S/D verified')
def checklaw():
    dr,z,errors=getlaw()
    data=compute99(saveout=False);q=np.load(dr/'decomposition.npz')
    f=np.array([x['family']for x in material()[::2]])[:345]
    tg=q['den'].astype(float)[:345]
    total=q['dot'].astype(float)[:,:345].sum((0,2))
    need(float((abs(total-tg).sum((0,))/tg.sum(0)).max())<.0005,'component identity')
    y=z['y'].astype(float)
    def err(x):
        s=x[:345]-y[0,:345];v=((s-s.mean(-1,keepdims=True))**2).mean((1,2))
        return np.mean([v[f==j].mean() for j in set(f)])
    for k,v in zip(z['arms'].tolist(),y):
        close(1-err(v)/err(y[1]),data['main']['recovery'][k]['gain'][0])
    print('natural write sources, JVP and recovery checked')
def manifest():
    files=sorted(v for v in D.rglob('*')if v.is_file()and v!=D/'final.json')+sorted(Path(__file__).parent.glob('p4599_*.py'))
    meta={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in files}
    if (D/'final.json').exists():need(jsonread(D/'final.json')['files']==meta,'manifest')
    else:save(D/'final.json',dict(time=clock(),phase=4599,parent=prior99,offline=True,files=meta))
    print(len(files),sum(v.stat().st_size for v in files),sha(D/'final.json'))
def review99():
    d=valid99('factor1')
    for k,v in jsonread(d.parent/'offline_plan.json')['design']['extra'].items():check(D/k,v)
    z=np.load(d/'terms.npz')
    den=np.load(D/'law1/local/decomposition.npz')['den'].astype(float)[:,:,0]
    fam=np.array([x['family']for x in material()[::2]])
    for group,mask in [('main',np.arange(len(fam))<345),('same',np.arange(len(fam))>=345)]:
        def avg99(x):return np.mean([x[mask&(fam==v)].astype(float).mean() for v in set(fam[mask])])
        for j,part in enumerate(['name','question']):
            a=jsonread(D/'factors.json')[group][part]
            ref=avg99(den[:,j])
            for i,v in enumerate(z['errors']):
                close(1-avg99(v[:,j])/ref,a['gain'][i][0])
                close(avg99(z['common'][i,:,j])/ref,a['meanDrift'][i][0])
        for key,row in jsonread(D/'sensitivity.json')[group]['models'].items():
            close(row['gain'][0],jsonread(D/'account.json')[group]['recovery'][key]['gain'][0])
    print('16 terms, both strata and sensitivity verified')
if __name__=='__main__':
    if sys.argv[-1]=='refit':refit()
    else:
        audit('test1')
        if sys.argv[-1]=='final':checklaw();review99();manifest()
