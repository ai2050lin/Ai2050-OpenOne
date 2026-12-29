"""Exploratory orthogonal design contrasts, not an internal feature identification."""
from p4714_score import *
from p4714_disjoint import L
labels=['bias','assignment','reference','literal','relation','assignment_relation','reference_relation','target']
idx=np.arange(8)
H=np.array([[(-1)**((i&j).bit_count())for j in idx] for i in idx],float)
assert np.array_equal(H@H.T,8*np.eye(8))
assert np.array_equal(H[7],[1,-1,-1,1,-1,1,1,-1])
def fit(x):
    n=len(x);a=x.reshape(n,8,-1)
    u=np.einsum('ij,njk->nik',H/8,a)
    E=(u*u).sum(-1)
    assert np.max(abs(E.sum(1)-np.square(a).sum((1,2))/8))<1.e-7
    assert np.max(abs(np.einsum('ij,njk->nik',H,u)-a))<1.e-7
    wt=boot(n);delta=wt@E[:,1:].sum(-1)
    out={k:{'share':ci((wt@E[:,i])/delta)}for i,k in enumerate(labels)if i>0}
    out['bias']={'totalFraction':ci(wt@E[:,0]/(wt@E.sum(-1)))}
    if a.shape[2]==1:
        for j,k in enumerate(labels):out[k]['signed']=agg(u[:,j,0])
        for rel,id1 in [('same',1),('other',-1)]:
            t=((u[:,7]+id1*u[:,3])[:,0])
            direct=H[7]*a[:,:,0]
            check=direct[:,:4] if rel=='same'else direct[:,4:]
            assert np.allclose(t,check.mean(1))
            out[rel]=agg(t)
    out['literalMinusTarget']=ci(wt@(E[:,3]-E[:,7])/delta)
    return out
def analyze(base,tag):
    same=base==R
    root=base/tag[0]
    c=dict(np.load(root/'control.npz'))
    t=dict(np.load(root/'test.npz'))
    n=24 if same else 8
    stable=c['single'].reshape(NT,2,2,11).argmax(-1)
    ok=(stable[:,:,0]==stable[:,:,1]).all(1)&(stable[:,0,0]!=stable[:,1,0])
    def calc(m,y):
        m=m.astype(float)
        a=centered(y.reshape(NT,8,11))
        h=np.arange(NT)
        f=a[h,:,stable[:,0,0]]-a[h,:,stable[:,1,0]]
        return dict(name=fit(m[...,0]-m[...,1]),score=fit(a),color=fit(f[ok])if ok.sum()>1 else None)
    name=c['name'][:NT*n].reshape(NT,n,2)[:,:8]
    result={'test':calc(name,t['000'])}
    if same:
        for j,k in enumerate(['ABold','XYold','ABnew']):
            result[k]=calc(c['name'][NT*n:].reshape(NT,3,8,2)[:,j],c['bridge'].reshape(NT,3,8,11)[:,j])
    result['paths']={k:fit(v.reshape(NT,8,11))for k,v in effects(t).items() if k!='peer'}
    write(base/f'{tag}_factor.json',result)
    for k in ['name','score','color']:
        x=result['test'][k]
        if x:print(base.name,tag,k,[(v,round(x[v]['share'][0],3),round(x[v].get('signed',[0])[0],3))for v in ('literal','target')])
if __name__=='__main__':
    check_write(R,1<<28)
    for base in [R,L]:
        for tag in MODELS:
            if (base/f'{tag}_summary.json').exists():analyze(base,tag)
