"""Prospective interference diagnostic using the other training direction's genuine gradient."""
from p4651_audit import *
def ci(x):
    s=x.reshape(32,2).mean(1);ix=np.random.default_rng(4651).integers(32,size=(5000,32))
    return np.round([s.mean(),*np.quantile(s[ix].mean(-1),[.025,.975])],6).tolist()
def predict(tag):
    p=L/tag
    out=L/(tag+'_transfer.npz')
    assert not out.exists() and not (p/'plantscores.npz').exists()
    check_write(L,10<<20)
    w=np.load(p/'plantsteps.npz');d=np.load(p/'plantgrad.npz')
    ids=d['ids'];other=np.arange(64)^1
    assert (d['pos'][:,4]==d['pos'][other,0]).all()
    assert (w['targets']==w['targets'][other]).all()
    g=d['z'][:,0].sum(1)
    e=w['e1']
    pe=np.zeros(64);valid=np.ones(64,bool)
    for i,j in enumerate(other):
        for h,k in enumerate(ids[i]):
            if k<0:continue
            if k in ids[j]:pe[i]+=e[i,h]@g[j,np.where(ids[j]==k)[0][0]]
            elif k in d['pos'][j,0]:valid[i]=False
    u=w['uj'];dy=w['dj'];m=u.shape[1]//2
    u=u[:,:m].astype('d');dy=dy[:,:m].astype('d')
    delta=w['norms'][2,:,1].astype('d')
    W=d['wgram'][:,0,0].astype('d')
    ug=u@u[other].transpose(0,2,1)
    pw=[]
    for b in np.split(dy,[u.shape[-1],(u.shape[-1]+dy.shape[-1])//2],axis=2):
        z=(ug*(b@b[other].transpose(0,2,1))).sum((1,2))
        pw.append(z/delta[other]*np.sqrt(W[other]))
    pw=np.array(pw).T
    cos=pw.sum(1)/np.sqrt(W[other])/delta
    assert np.max(abs(cos-cos[other]))<1e-4 and np.max(abs(cos))<=1.0001
    path={}
    for k in ['emb','norm','q','k','v','attention']:
        a=d[k].astype(float)
        path[k]=ci(cosine(a[:,0],a[:,2])-cosine(a[:,0],a[other,2]))
    np.savez(out,e=pe,w=pw,valid=valid,cos=cos)
    assert not (p/'plantscores.npz').exists()
    data=dict(tag=tag,stamp=time.strftime('%F %T'),hash=sha(out),script=sha(Path(__file__)),protocol=sha(L/'analysis-plan.md'),valid=int(valid.sum()),cos=ci(cos),E=ci(pe),proj=[ci(c)for c in pw.T],trueMinusWrong=path)
    write(L/(tag+'_forecast.json'),data);print(data)
def score(tag):
    z=L/(tag+'_transfer.npz')
    assert sha(z)==read(L/(tag+'_forecast.json'))['hash']
    v=np.load(z);p=L/tag
    w=np.load(p/'plantsteps.npz');y=np.load(p/'plantscores.npz')['scores']
    M={a:f(b.astype('d'),w['targets'])[:,4] for a,b in zip(w['names'],y)}
    data={}
    for key,est in [('E1',v['e']),('W1',v['w'].sum(1)),('J1',v['e']+v['w'].sum(1))]:
        act=M[key]-M['base'];mask=v['valid'] if key!='W1' else np.ones(64,bool)
        idx=np.arange(64)//2
        base=np.array([act[(idx!=g)&mask].mean()for g in idx])
        def err(pred):return ((pred-act)**2)[mask].mean()
        data[key]=dict(n=int(mask.sum()),mean=float(act[mask].mean()),pred=float(est[mask].mean()),zero=float(1-err(est)/err(0)),other=float(1-err(est)/err(base)),rmse=float(err(est)**.5),corr=float(np.corrcoef(est[mask],act[mask])[0,1]),
            gainCI=ci(((act-base)**2-(act-est)**2)) if mask.all() else None)
    write(L/(tag+'_transfer.json'),data);print(data)
if __name__=='__main__':globals()[sys.argv[2]](sys.argv[1])
