from p4590_base import *
def seal():
    check90()
    need(not (D/'seal.json').exists(),'already frozen')
    a,b0=doc['rows'];b1=b0[::2];train=kernels(a);te=kernels(b1);target=goals(TR,a)
    def sim0(x,y):
        g=(x['pos'][:,None]==y['pos']).astype('f4')
        own=x['tok']@y['tok'].T
        past=x['h']@y['h'].T+((x['pos'][:,None]==0)&(y['pos'][None,:]==0))
        return dict(pos=g,tok=g+own,omit=g+.5*own+.25*past,balanced=g+2*own/3+past/3,cross=g+.5*own+.25*past+.25*own*past)
    def pooled(x,y,k):
        out={}
        lx=x['lens'];ly=y['lens']
        for key,val in k.items():
            q=np.add.reduceat(val,np.r_[0,lx.cumsum()[:-1]],axis=0)
            q=np.add.reduceat(q,np.r_[0,ly.cumsum()[:-1]],axis=1)
            out[key]=q/(lx[:,None]*ly[None,:])
        out.update(avg=x['bag']@y['bag'].T,last=x['last']@y['last'].T,zero=np.zeros_like(out['cross']))
        return out
    k=sim0(train,train);q=sim0(te,train)
    estimates={}
    for piece in [True,False]:
        if not piece:k=pooled(train,train,k);q=pooled(te,train,q)
        keys=[u for u in target if u[0].isupper()==piece]
        y=np.concatenate([target[u]for u in keys],axis=1)
        mean=y.mean(0);split=np.cumsum([target[u].shape[1]for u in keys])[:-1]
        for key,val in k.items():
            coeff=la.solve(val.astype('f8')+np.eye(len(y)),q[key].T,assume_a='pos')
            result=coeff.T@(y-mean)+mean
            for u,x in zip(keys,np.split(result,split,axis=1)):estimates[key+'_'+u]=x.astype('f4')
        print(clock(),piece,flush=True)
    np.savez(D/'pred.npz',**estimates)
    save(D/'seal.json',dict(time=clock(),code=sha(Path(__file__)),panel=sha(D/'panel.json'),pred=sha(D/'pred.npz'),formula=sha(D/'formula.md'),source=sha(TR/'index.json')))
    print(sha(D/'seal.json'))
if __name__=='__main__':
    with threadpool_limits(limits=4):seal()
