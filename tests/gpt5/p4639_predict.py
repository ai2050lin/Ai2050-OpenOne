from p4639_base import *
from sklearn.feature_extraction.text import TfidfVectorizer
def cross(x,tr):
    z=flat(x);k=z@z[tr].T
    return .5*(k+k*k)
def weights(k,tr):
    a=np.linalg.solve(k[tr]+.1*np.eye(len(tr)),k.T).T
    return a+(1-a.sum(1,keepdims=True))/len(tr)
def main():
    check_write(M,1<<28)
    assert not (M/'lock.json').exists() and not (M/'hold1').exists()
    r=read(M/'design.json')['rows'];fit=valid39('fit1');early=valid39('early1')
    tr=np.array(read(fit/'audit.json')['ix']);N=len(r)
    fam=np.array([x['group']for x in r])
    assert tr.tolist()==[j for j,v in enumerate(r)if v['train'] and not v['q']]
    y,z=np.load(fit/'y.npy').astype(float)
    y=np.stack([y,z-y],1);y-=y.mean(-1,keepdims=True)
    common=(y+y[np.arange(len(y))^1])/2
    assert all(r[j]['id']==r[k]['id'] for j,k in tr.reshape(-1,2))
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in r])
    c=(char@char[tr].T).toarray()
    keys={'char':(c+c*c)*.5}
    feat=np.load(early/'feat.npz')
    for key in feat.files:
        x=feat[key].astype(float)
        h=(cross(x[:,0],tr)+cross(x[:,1],tr))/2
        if key=='x14':keys['name']=h
        if key=='x0':keys[key]=h
        else:
            for q in (0,1):x[q::2,2]-=x[tr+q,2].mean(0)
            keys[key]=(2*h+cross(x[:,2],tr))/3
        print(time.strftime('%T'),key,flush=True)
    keys['multi']=sum(keys[k] for k in ['x8','x14','x20'])/3
    def pred(w,v):return (w@v.reshape(len(v),-1)).reshape(len(w),2,11)
    out={'mean':np.broadcast_to(y.mean(0),(N,2,11))}
    for k,v in keys.items():out[k]=pred(weights(v,tr),y)
    # Fit two training targets from single names. No alias at prediction.
    w=weights(keys['multi'],tr);u=np.zeros((len(tr),len(tr)))
    for group in np.unique(fam[tr]):
        m=fam[tr]!=group
        order=np.r_[tr[m],tr[~m]]
        u[np.ix_(~m,m)]=weights(keys['multi'][order][:,m],np.arange(m.sum()))[m.sum():]
    assert np.max(abs(u[fam[tr,None]==fam[tr][None]]))==0
    x=np.stack([pred(u,v)for v in [common,y-common]],-1)
    h=np.stack([pred(w,v)for v in [common,y-common]],-1)
    np.savez(M/'components.npz',parts=h,oof=x)
    xm=x.mean(0);ym=y.mean(0)
    coeff=[]
    for j in [0,1]:
        t0=(x-xm)[:,j].reshape(-1,2)
        w0=np.linalg.solve(t0.T@t0+.1*np.eye(2),t0.T@(y-ym)[:,j].ravel())
        coeff.append(w0.tolist())
    out['joint']=ym+np.einsum('nmck,mk->nmc',h-xm,coeff)
    assert all(np.isfinite(v).all()for v in out.values())
    np.savez(M/'pred.npz',**out)
    files=[M/f for f in ['design.json','seal.json','forecast.md','protocol.md','pred.npz','components.npz','fit1/done.json','early1/done.json']]
    files+=[Path(__file__),Path(__file__).with_name('p4639_matrix.py')]
    write(M/'lock.json',dict(coeff=coeff,time=time.strftime('%F %T'),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
    print(coeff)
if __name__=='__main__':main()
