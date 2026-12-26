"""Fixed feature maps, no test gradient or response reads until all predictions are sealed."""
from p4653_geometry import *
def inputs(tag,ii,test):
    rr=read(B/(tag+'.json'))
    def parts(i):
        a=rr[6*i];return a['ids'][a['start']:a['end']]
    both=np.r_[ii,test]
    tokens=[parts(i)for i in both]
    T=sorted(set(sum(tokens,[])))
    bag=np.array([[r.count(k)for k in T]for r in tokens],float)
    length=np.eye(max(map(len,tokens)))[[len(k)-1 for k in tokens]]
    first=np.array([[r[0]==k for k in T]for r in tokens],float)
    form=np.concatenate([normalized(bag),first,length],1)
    kernels={'mean':None,'form':normalized(form)@normalized(form).T}
    for h in [0,4,8]:
        x=np.load(root(tag)/('h%d.npy'%h),mmap_mode='r')[both*6,0].astype(float)
        x=normalized(x-x[:len(ii)].mean(0))
        kernels['h'+str(h)]=x@x.T
    return kernels
def labels(p,r):
    v=np.load(p/'learn.npz');out={}
    for name in 'gvqk':
        a=normalized(v[name+'0'].astype(float));b=normalized(v[name+'1'].astype(float))
        out[name+'0']=a
        out[name+'1']=b
        out[name+'delta']=b-a
        out[name+'turn']=(a*b).sum(1)[:,None]
        out[name+'log']=np.log(np.linalg.norm(v[name+'1'],axis=1)/np.linalg.norm(v[name+'0'],axis=1))[:,None]
    data=np.load(p/'effects.npz')['y']
    assert data.shape[2]==r
    y=data[:,:,[0,1 if r==2 else 2],:].transpose(1,0,2,3).astype('d')
    out['trajectory']=y-y.mean(-1,keepdims=True)
    return out
def predict(tag,q):
    p=B/(tag[0]+'2b')
    for n,h in read(p/'done.json').items():assert sha(p/n)==h
    ii=np.load(p/'learn.npz')['ii'];test=np.array([o['a']for o in q['dirs']])
    n=len(ii);assert all(not q['items'][j]['heldout']for j in ii)
    assert all(q['items'][j]['heldout']for j in test)
    answers=labels(p,2);yhat={}
    for key,K in inputs(tag,ii,test).items():
        if K is None:W=np.ones((len(test),n))/n
        else:
            W=np.linalg.solve(K[:n,:n]+np.eye(n)*.5,K[n:,:n].T).T
            W+=(1-W.sum(1,keepdims=True))/n
        for name,Y in answers.items():
            assert np.isfinite(Y).all()
            value=(W@Y.reshape(n,-1)).reshape(len(test),*Y.shape[1:])
            yhat[key+'_'+name]=value.astype('f')
    np.savez(B/(tag+'_pred.npz'),ii=ii,test=test,**yhat)
    return [p/'done.json',B/(tag+'_pred.npz')]
if __name__=='__main__':
    check_write(B,200<<20)
    assert not (B/'prediction.json').exists()and not (B/'q3').exists()and not (B/'g3').exists()
    files=[B/f for f in ['qualification.json','learn.md','protocol.md','seal.json']]
    for tag in tags:files+=predict(tag,read(B/'qualification.json'))
    files+=[Path(__file__).with_name('p4653_'+k+'.py')for k in ['panel','screen','select','learn','predict','geometry','bind']]
    write(B/'prediction.json',{str(p.relative_to(B)if p.is_relative_to(B)else Path('../..')/p.name):sha(p)for p in files})
    print(time.strftime('%F %T'),sha(B/'prediction.json'))
