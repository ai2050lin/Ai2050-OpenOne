"""Exploratory only. Reconcile six locked contrasts with a unique zero-main-effect 12-edge vector."""
from p4694_score import *
def inv(tag):
    doc,z,p,_=load(tag)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    u=center(z['dynamic'])
    L=contrast(np.eye(12),cells(1))
    pinv=np.linalg.pinv(L)
    assert np.linalg.matrix_rank(L)==5
    def reconstruct(v):
        return (pinv@v.reshape(-1,6,11)).reshape(-1,11)
    real=split(u)
    assert np.allclose(reconstruct(contrast(u,cells(len(y)//4))),real)
    assert np.allclose(reconstruct(p['four']),p['interaction'])
    a=reconstruct(p['kernel'])
    r=contrast(a,cells(len(y)//4))
    info=dict(rank=5,unrealizable=float(np.sum((r-p['kernel'])**2)/np.sum(p['kernel']**2)))
    for k,mask in [('all',i>=0),('low',gap(y[j])<=1)]:
        d=measure(real[mask],a[mask],i[mask]//8)
        for base in ['add','donor']:
            v=p[base]+a
            d[base]=assessment(y[i],y[j],u,p['natural'][i],p['donor'],v,mask)
            d[base]['changedVsBase']=int(((win(v)!=win(p[base]))&mask).sum())
        info[k]=d
    print(tag,info['unrealizable'],info['low'],info['all']['add'])
    write(B/f'{tag}_inverse.json',info)
if __name__=='__main__':
    for tag in models:inv(tag)
