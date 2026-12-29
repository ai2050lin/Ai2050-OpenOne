"""Local CPU recomputation from the sealed train set. No test activation for prediction."""
from p4732_panel import *
def audit(tag):
    d=R/tag
    doc=read(R/(tag+'.json'))
    tr=doc['rows'][:256];te=doc['rows'][256:]
    T=np.load(d/'train.npz');F=np.load(d/'forecast.npz')
    D=np.load(d/'discover.npz');S=np.load(d/'scores.npz');U=np.load(d/'units.npz')
    ix=D['ix'];a=read(d/'arms.json')
    assert len(te)==460 and len(a)==len(set(a))==len(S['tokens'])
    assert not set(v['name'] for v in tr)&set(v['name'] for v in te)
    assert all(set(r['R']).isdisjoint(r['N']) for r in tr+te)
    assert all(te[j]['name']==te[j^1]['name']and te[j]['role']!=te[j^1]['role']for j in range(380))
    assert all(len(set(r['text'] for r in b))==len(b) for b in (tr,te))
    assert all(sha(ROOT/f)==h for f,h in read(R/'seal.json').items())
    z=D['trainZ'][:,ix].astype('float64');zs=z.mean(0)
    dev={}
    for k in [0,8,14]:
        hs='hs'+str(k)
        Y=np.concatenate([T[hs],F[hs]],1).astype('float64')
        Y-=Y[:,:256].mean(1,keepdims=True)
        Y/=np.maximum(1e-12,np.linalg.norm(Y,axis=-1,keepdims=True))
        n,r,l=Y@Y.transpose(0,2,1)
        K=.25*(n+r+l+n*r)
        pred=zs+K[256:,:256]@np.linalg.solve(K[:256,:256]+.5*np.eye(256),z-zs)
        dev[hs]=float(abs(pred-F['h'+str(k)]).max())
    dev['GU']=float(abs(U['z'][:,ix]-U['g'][0]*U['u'][0]).max())
    dev['path']=float(abs(np.load(d/'path.npz')['logits'][-1]-S['logits']).max())
    dev['fill']=float(abs(S['logits'][0]-S['logits'][a.index('true')]).max())
    dev['arm1']=float(abs(S['logits'][a.index('anchor')]-S['logits'][a.index('off1')]).max()) if ix[0]==int(D['anchor']) else 0.
    assert max(dev.values())<.01,dev
    assert (d/'forecast.json').stat().st_mtime<=(d/'units.npz').stat().st_mtime
    report=read(R/f'{tag}_report.json')
    sel=np.array([r['split']=='new' for r in te])
    # Independent 55-pair difference identity
    def err(name):
        x=S['logits'][a.index(name),sel].astype(float)-S['logits'][0,sel]
        return np.mean(np.sum((x[:,:,None]-x[:,None,:])**2,axis=(1,2))/22)
    for arm in a:assert abs(err(arm)-report['new'][arm]['err'])<1e-5
    dev.update(read(d/'audit.json'))
    write(R/f'{tag}_audit.json',dev);print(tag,dev)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
