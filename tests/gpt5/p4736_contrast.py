"""Exploratory paired dissociation, not equal energy except random vs axis."""
from p4736_predict import *
def contrast():
    ci={};figdata=[]
    for tag in MODELS:
        d=R/tag;a=read(d/'arms.json');p=np.load(d/'project.npz');h=np.load(R/f'{tag}_read.npz')
        u=h['up'];E=h['E'];y=u[0];e=(u-y)**2
        q=p['alpha']**2;tot=p['norm']**2
        new=h['new'];ok=h['both'];sign=(u*y<0).astype(float);ci[tag]={}
        for name,mask in [('new',new),('near',new&h['near']),('far',new&~h['near']),('correct',new&ok)]:
            m=np.where(mask)[0];idx,ids=np.unique(m//3,return_inverse=True)
            boot=np.random.default_rng(4736).integers(len(idx),size=(10000,len(idx)))
            def est(v):
                num=np.bincount(ids,weights=v[m]);den=np.bincount(ids)
                z=num[boot].sum(1)/den[boot].sum(1)
                return [float(num.sum()/len(m)),*np.quantile(z,[.025,.975]).tolist()]
            A,B,C=[a.index(k) for k in ['axis','perp','rand']]
            V=dict(n=len(m),units=len(idx),energy=float(q[m].sum()/tot[m].sum()),sign=est(sign[B]-sign[A]),output=est(E[A]-E[B]),
                signRandom=est(sign[C]-sign[A]),gain={k:[float(1-z[a.index(k),m].sum()/z[1,m].sum())for z in [e,E]]for k in ['axis','perp','rand','whole','both']})
            ci[tag][name]=V
        print(tag,ci[tag]['near'])
    write(R/'contrast.json',ci)
if __name__=='__main__':contrast()
