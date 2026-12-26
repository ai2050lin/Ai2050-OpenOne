from p4625_score import *
def main():
    check_write(Y,1<<22)
    d=read(Y/'design.json');tr=d['fit'];te=d['test']
    assert len(set(i for r in tr+te for i in r['ids']))==2*len(tr+te)
    assert not set(i for r in tr for i in r['names'])&set(i for r in te for i in r['names'])
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    zz=np.load(V/'screen1/scores.npy')
    for r in tr+te:
        assert (zz[r['ids'],:,:11].argmax(-1)==9).all()
        for i,w in enumerate(r['names']):
            assert tok.encode(prefix+w+r['tail']).ids==r['tokens'][i]
    for ss in ['early1','route2','fit2','test1']:
        src=valid25(ss)
        for k,h in read(src/'plan.json')['code25'].items():
            if sha(Y.parent.parent/k)!=h:assert sha(Y/'fit1'/(k[6:-3]+'.txt'))==h,(ss,k)
    l=read(Y/'lock.json')
    assert read(Y/'test1/plan.json')['start']>l['time'] and sha(Y/'forecast.npz')==l['file'] and sha(Y.parent.parent/'p4625_forecast.py')==l['code']
    f=np.load(Y/'forecast.npz')
    # Reconstruct separate name-class kernel rows and the source-to-target permutation.
    feats=np.load(Y/'early1/features.npy',mmap_mode='r')[2].astype(float)
    feats/=np.sqrt((feats**2).sum(2,keepdims=True)*3)
    x=feats.reshape(len(tr+te),2,2,-1)
    n=len(tr)
    def kernel(i,j):
        z=x[:,:,i].reshape(len(x)*2,-1)@x[:n,:,j].reshape(2*n,-1).T
        return z*(1+z)/2
    K=kernel(0,0)-kernel(1,0)-kernel(0,1)+kernel(1,1)
    err=np.zeros(3)
    y=np.load(Y/'fit2/y.npy')
    raw=np.load(Y/'fit2/d.npy',mmap_mode='r')
    lab=(y[:,:,::2]-y[:,:,1::2]).reshape(len(arms),2*n,-1).astype(float)
    lab-=lab.mean(-1,keepdims=True)
    idx=[0,2,191,731,5118]
    sl=np.take(raw[:,:,::2,:,:],idx,axis=-1)-np.take(raw[:,:,1::2,:,:],idx,axis=-1)
    sl=sl.reshape(len(arms),2*n,-1)
    dy=f['predD'][...,idx].reshape(len(arms),2*len(te),-1)
    yf=f['pred11']
    for i,r in enumerate(te):
        ix=np.array([2*j+h for j,q in enumerate(tr)if q['family']!=r['family']for h in (0,1)])
        a=K[np.ix_(ix,ix)]
        for source in (0,1):
            row=2*i+source
            w=f['hs14'][row]
            assert not w[np.setdiff1d(np.arange(2*n),ix)].any()
            b=np.linalg.lstsq(a+np.eye(len(ix))*.1*a.diagonal().mean(),K[2*n+row,ix],rcond=None)[0]
            def replay(label):
                return np.einsum('i,aij->aj',b,label[:,ix^1])
            err=np.maximum(err,[abs(b-w[ix]).max(),abs(replay(lab)-yf[:,row^1]).max(),abs(replay(sl)-dy[:,row^1]).max()])
    assert err.max()<1e-5,err
    # Directly recompute key scores from raw arrays with scalar family loops.
    report=read(Y/'summary.json')
    rd=np.load(Y/'test1/d.npy',mmap_mode='r')
    orig=f['predD'][0].reshape(len(te),2,15,-1)
    for reg,slc in [('prefix',slice(0,9)),('query',slice(9,None))]:
        vals=[]
        for family in set(r['family']for r in te):
            jj=[i for i,r in enumerate(te)if r['family']==family]
            def vec(m):return rd[m,jj,::2,slc,:].astype(float)-rd[m,jj,1::2,slc,:]
            z=vec(0)
            vals.append([((z-orig[jj,:,slc])**2).mean(),(z*z).mean(),((z-vec(9))**2).mean(),((z-vec(7))**2).mean()])
        a,b,c0,d0=np.mean(vals,0)
        assert abs(1-a/b-report['scores'][reg]['all']['gain']['hs14'][0])<1e-5
        assert abs(1-c0/d0-report['routes'][reg]['all']['alias']['recover'][0])<1e-5
    print('audit',err)
    write(Y/'audit.json',dict(errors=err.tolist(),coordinates=idx,verified=4))
if __name__=='__main__':main()
