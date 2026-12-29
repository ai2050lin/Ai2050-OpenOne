"""Recompute features, dose, calibration, sign and error independently on CPU."""
from p4734_panel import *
def audit(tag):
    d=R/tag
    for p,h in read(R/'seal.json').items():assert sha(ROOT/p)==h
    doc=read(R/f'{tag}.json');a=read(d/'arms.json');rs=doc['rows']
    assert sha(d/'forecast.npz')==read(d/'forecast.json')['sha']and (d/'forecast.npz').stat().st_mtime<(d/'map.npz').stat().st_mtime
    u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    o=np.load(old33/tag/'routes.npz');base=np.load(old33/tag/'forecast.npz')
    audit=read(d/'audit.json')
    def check(k,x):audit[k]=float(abs(x).max())
    y=o['prod'][:,:1056]
    train=np.hstack([y[0],y[0]-y[3],o['gu'][0,:1056]]).astype(float)
    for key in (0,8,14):
        x=np.concatenate([base['hs'+str(key)][:,:1056],f['hs'+str(key)]],axis=1).astype(float)
        x-=x[:,:1056].mean(axis=1,keepdims=True)
        x/=np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))
        v,b,c=x@x[:,:1056].transpose(0,2,1)
        K=(v+b+c+v*b)/4
        mean=train.mean(0)
        check('kernel'+str(key),mean+K[1056:]@np.linalg.solve(K[:1056]+np.eye(1056)*.5,train-mean)-f[str(key)])
    g=u['gu'].astype(float)
    check('natural_projection',(u['H'].sum((0,2),dtype=float)+u['M'].sum(0,dtype=float)+u['emb'])/u['rms'][0]-g[0])
    check('silu',g[:,:,:3]/(1+np.exp(-g[:,:,:3]))*g[:,:,3:]-u['z'][:,:,:3])
    check('freezeMLP_writes',u['T'][:,1,6]-u['T'][:,1,0])
    check('doses',np.array([np.linalg.norm(w.astype(float)*u['scale']/np.linalg.norm(w))/u['scale']-1 for w in u['W'][:,:3].T]))
    ss=np.load(d/'scores.npz');L=ss['logits'].astype(float)
    anchors=[187,1057,1059]
    oldL=np.load(old33/tag/'scores.npz')['logits']
    check('anchors',L[0,-3:]-oldL[0,anchors])
    check('NR_anchor',L[3,-3:]-oldL[read(old33/tag/'arms.json').index('NR'),anchors])
    check('z_anchor',u['z'][0,-3:]-o['prod'][0,anchors])
    check('unit0_anchor',L[a.index('clean0zero'),-3:]-oldL[1,anchors])
    check('lens',np.load(d/'lens.npz')['score'][-1]-L)
    check('repaired',L[a.index('freezeSelected')]-L[0])
    assert all(rs[i]['group']==rs[i^2]['group']and rs[i]['name']==rs[i^2]['name']and rs[i]['gold']!=rs[i^1]['gold'] for i in range(740))
    assert len(set(r['group']for r in rs[:740]))==185
    rec=read(R/f'{tag}_results.json')
    for i,k in enumerate(a):
        x=L[i,:740]-L[0,:740]
        assert abs(((x[:,:,None]-x[:,None,:])**2).sum()/22/740-rec['strata']['plant']['arms'][k]['E'])<1e-6
    write(R/f'{tag}_audit.json',audit);print(tag,audit)
    assert max(audit.values())<.01
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
