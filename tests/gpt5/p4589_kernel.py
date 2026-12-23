from p4589_score import *
def kernels_post(d):
    validate(d)
    tr,te=doc['rows'];a=kernels(tr);u=kernels(te[::2])
    train=goals(TR,tr);truth=goals(d,te);pred=np.load(D/'pred.npz')
    keys=[k for k in train if k[0].isupper()]
    y=np.concatenate([train[k] for k in keys],axis=1);offset=np.cumsum([train[k].shape[1] for k in keys])[:-1]
    m=y.mean(0);r,p=np.where(valid(te));lens=u['lens'];token=np.array([t for x in te[::2] for t in x['ids'][x['start']:x['end']]])
    seen=np.isin(token,[t for x in tr for t in x['ids'][x['start']:x['end']]])
    def create(l,r):
        g=sim(l,r,True)['pos']
        x=l['tok']@r['tok'].T
        c=l['h']@r['h'].T+((l['pos'][:,None]==0)&(r['pos'][None,:]==0))
        return dict(omit=g+.5*x+.25*c,balanced=g+(2*x+c)/3,interaction=g+.5*x+.25*c+.25*x*c)
    def permute(l):
        rng=np.random.default_rng(4589);h=l['h'].copy()
        for i in np.unique(l['pos']):
            which=np.where(l['pos']==i)[0];h[which]=h[rng.permutation(which)]
        return dict(l,h=h)
    k=create(a,a);q=create(u,a);ap=permute(a);up=permute(u)
    k['shuffled']=create(ap,ap)['interaction'];q['shuffled']=create(up,ap)['interaction']
    out={};err={}
    for name in k:
        coeff=la.solve(k[name]+np.eye(len(y),dtype='f4'),q[name].T,assume_a='pos')
        guess=coeff.T@(y-m)+m
        for key,v in zip(keys,np.split(guess,offset,axis=1)):
            if name=='interaction':need(np.allclose(v,pred[name+'_'+key],atol=1e-4),'replay')
            loss=((v-truth[key][r%2==1])**2).mean(1)
            err[name+key]=loss
        print(clock(),name,flush=True)
    w=weights9(fam9)
    for scope in ['all','seen','new']:
        which={'all':np.ones_like(seen),'seen':seen,'new':~seen}[scope]
        counts=np.bincount(u['row']//2,weights=which,minlength=len(test))
        w0=w*(counts>0)[None,:]
        ss=out[scope]=dict(pieces=int(which.sum()),species=int((counts>0).sum()))
        for key in ['A','V']:
            mse=[]
            for name in k:
                loss=np.mean([err[name+key+str(l)]for l in layers],0)
                per=np.bincount(u['row']//2,weights=loss*which,minlength=len(test))/np.maximum(counts,1)
                mse.append(w0@per)
            ss[key]={name:ci(1-mse[2]/np.maximum(mse[j],1.e-20))for j,name in enumerate(k)if j!=2}
        print(scope,ss['pieces'],[(key,np.round(list(ss[key].values()),4))for key in ['V','A']])
    np.savez(D/'kernel.npz',**err,seen=seen);save(D/'kernel.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=4):kernels_post(D/sys.argv[-1]/'local')
