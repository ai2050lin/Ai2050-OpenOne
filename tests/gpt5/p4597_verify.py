"""Local recomputation including direct contrasts from raw scores."""
from p4597_score import *
from p4597_predict import generate97
def audit(refit):
    rr,c,z,p,en=get97()
    r=jsonread(D/'result.json')['main']
    families=np.array([rr[v['a']]['family'] for v in c[:330]])
    sets=[np.flatnonzero(families==s)for s in np.unique(families)]
    need(len(sets)==33,'family')
    def avg(x):return np.mean([x[v].mean() for v in sets])
    def match(x,y):need(abs(x-y)<2e-9,'recompute')
    def centered(x):return x.astype(float)-x.astype(float).sum(-1,keepdims=True)/11
    def cm(x):return np.einsum('ijk,lj->ilk',x,np.array([[1,1,1,1],[1,-1,1,-1]])*.25)
    F= centered(z['y40'][:330]);target=cm(F)
    gold=F[:,[0,3]]
    base=avg((gold-F[:,[1,2]])**2)
    match(base,r['switch'])
    err=mse(gold-F[:,[1,2]])
    res=mse(gold-centered(z['cut40'][0][:,[1,2]]))
    print('larger residual',np.flatnonzero(res>=err),'families improved',sum(res[v].mean()<err[v].mean() for v in sets),'pair gain',1-res.mean()/err.mean())
    for k in p.files:
        for j,s in enumerate('CM'):
            e=avg((target[:,j]-p[k][:330,j])**2)
            match(e,r['forecast'][k][s]['mse'])
    for i,k in enumerate(arms):
        u=centered(z['cut40'][i]);info=r['scores'][k]
        if i<4:
            match(avg((u[:,[0,3]]-gold)**2)/base,info['damage'][0])
            match(1-avg((u[:,[1,2]]-gold)**2)/base,info['rescue'][0])
        else:
            match(avg(u.argmax(-1)==F.argmax(-1)),info['top']['ci'][0])
            for j,h in enumerate('CM'):
                match(1-avg((cm(u)[:,j]-target[:,j])**2)/r['forecast']['mean'][h]['mse'],info[h]['ci'][0])
    grad=D/'grad1/local'
    G=np.load(grad/'grad.npy',mmap_mode='r').reshape(-1,5120)
    basis=np.load(grad/'basis.npz')
    V=basis['active']
    gap=float(np.abs(V.T@V-np.eye(256)).max())
    e=((G@V).astype(float)**2).sum(0);eig=basis['eig']
    fraction=[float(e[:k].sum()/eig.sum())for k in (16,64,256)]
    need(gap<1e-4 and np.allclose(e,eig[:256],rtol=.0001),'gradient spectrum')
    amp=float(np.max(abs(en[3,:,1]-en[0,:,1])/np.maximum(1e-10,en[0,:,1])))
    need(amp<1.e-4,'amplitude')
    if refit:
        pred=generate97(lambda m:print(clock(),m,flush=True),False)
        err=max(float(abs(pred[k]-p[k]).max())for k in p.files)
        need(err<1e-6,'repeat')
        save(D/'audit.json',dict(time=clock(),gap=gap,fraction=fraction,energyError=amp,refit=err,prior=prior96))
        print(err,fraction,amp)
def manifest():
    files=sorted([u for u in D.rglob('*') if u.is_file() and u!=D/'final.json'])+sorted(Path(__file__).parent.glob('p4597_*.py'))
    data={u.resolve().relative_to(ROOT).as_posix():sha(u)for u in files}
    if (D/'final.json').exists():need(jsonread(D/'final.json')['files']==data,'manifest')
    else:save(D/'final.json',dict(phase=4597,time=clock(),offline=True,parent=prior96,files=data))
    print(len(files),sha(D/'final.json'),sum(v.stat().st_size for v in files))
if __name__=='__main__':
    audit(sys.argv[-1]!='final')
    if sys.argv[-1]=='final':
        from p4597_compare import compare97
        compare97();manifest()
