from p4657_base import *
def audit(tag):
    m=read(B/'meta.json');test=m['test'];n=len(test);l=len(m['train'])
    a,b,c=[B/(tag[0]+str(i))for i in range(1,4)]
    for p in [a,b,c]:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h
    rows=read(B/(tag+'.json'))
    for lang in range(2):
        for i in range(38,n,2):
            u,v=test[i:i+2]
            assert (u['group'],u['gold'])==(v['group'],v['gold'])
            assert not set(u['names'])&set(v['names'])
            for f in range(2):
                j=8*l+2*(n*lang+i)+f
                A,C=rows[j],rows[j+2];s=A['start'];e=A['end']
                assert s==C['start'] and e==C['end']
                assert A['ids'][:s]==C['ids'][:s] and A['ids'][e:]==C['ids'][e:]
                assert A['ids'][s:e]!=C['ids'][s:e]
    raw=np.load(b/'write.npy',mmap_mode='r')
    vals=np.load(c/'components.npz');U=np.load(c/'bases.npz')
    bank=raw[:8*l].reshape(2,l,4,-1).astype(float)
    W=np.load(B/(tag+'_W.npy'))
    assert np.isfinite(raw).all()
    errors={}
    for pl in (0,1):
        ix=[k for k,h in enumerate(test)if (h['panel']=='plant')==pl]
        t0=[k for k,h in enumerate(m['train'])if (h['panel']=='plant')==pl]
        T=bank[:,t0]
        M=T.mean(1)
        V=np.linalg.svd((M[:,1:]-M[:,0:1]).reshape(6,-1),full_matrices=False)[2]
        errors['subspace'+str(pl)]=float(np.max(abs(V-(V@U[str(pl)])@U[str(pl)].T)))
        for k in [0,1]:
            x=raw[8*l+4*n*k:].reshape(-1,2,V.shape[-1])[:2*n].astype(float)
            d=np.diff(x,axis=1).reshape(2,n,-1)[:,ix]
            est=d-(d@V.T)@V
            errors['project'+str(pl)+str(k)]=float(np.max(abs(est-vals[['r','mix'][k]][:,ix])))
        for lang in [0,1]:
            assert abs(W[:,lang,ix][:,:,np.setdiff1d(range(l),t0)]).max()==0.
            change=T[lang,:,1]-T[lang,:,0]
            zz=W[:,lang,ix][:,:,t0]@change
            errors['predict'+str(pl)+str(lang)]=float(np.max(abs(zz-(zz@V.T)@V-vals['pred'][:,lang,ix])))
    y=np.load(b/'y.npy')[0,:,:,1].astype(float);out=np.load(c/'scores.npy').astype(float)
    assert np.isfinite(out).all()
    stats=read(B/(tag+'_stats.json'));spec=read(c/'spec.json')
    for key,info in stats.items():
        pp,j,part=key.split('_')
        if part!='all':continue
        groups=sorted(set(o['group'] for o in test if o['panel']==pp));j=int(j)
        def mse(label):
            x=out[spec.index(label),j]-y[j]
            # Mean of all ordered pairwise color-margin errors divided by two.
            err=((x[:,:,None]-x[:,None,:])**2).mean((1,2))/2
            return np.mean([err[[o['group']==g for o in test]].mean()for g in groups])
        for k in ['alias','wrong','matched','pairAlias','pairWrong','joint','pairJoint']:
            R=1-mse(k)/mse('pairErase'if k.startswith('pair')else 'erase')
            errors[key+k]=abs(float(R)-info['metrics'][k][0])
        for p in ['r','y']:
            errors[key+p]=abs(sum(info['metrics'][p+'_'+a][0]for a in ['name','tail','inter'])-1)
    print(tag,len(errors),max(errors.values()))
    assert max(errors.values())<.002
    write(B/(tag+'_audit.json'),errors)
if __name__=='__main__':
    for tg in sys.argv[1:]or tags:audit(tg)
