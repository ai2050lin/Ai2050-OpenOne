from p4589_score import *
def visible(d):
    validate(d);rr,other=doc['rows'];a=kernels(rr);b=kernels(other[::2])
    tr,te=goals(TR,rr),goals(d,other);r,c=np.where(valid(other));p=b['pos'];s=a['pos']
    need(len({x['start']for x in rr+other})==1,'absolute positions')
    def prefix(v):
        t=v['tok'];out=t.copy()
        for i in range(1,11):
            k=v['pos']==i
            out[k]+=out[np.flatnonzero(k)-1]
        return unit(out)
    def sim0(a,b):
        g=(a['pos'][:,None]==b['pos']).astype('f4')
        x=a['tok']@b['tok'].T
        y=a['h']@b['h'].T+((a['pos'][:,None]==0)&(b['pos'][None,:]==0))
        return dict(pos=g,tok=g+x,prefix=g+prefix(a)@prefix(b).T,add=g+.75*x+.25*y,balanced=g+(2*x+y)/3,omit=g+.5*x+.25*y,interaction=g+.5*x+.25*y+.25*x*y)
    K=sim0(a,a);Q=sim0(b,a)
    keys=[k for k in tr if k[0].isupper()];y=np.concatenate([tr[k] for k in keys],axis=1)
    cut=np.cumsum([tr[k].shape[1]for k in keys])[:-1];avg=y.mean(0)
    err={};seen=np.load(D/'kernel.npz')['seen'];pred={}
    for name,k in K.items():
        v=la.solve(k+np.eye(len(k),dtype='f4'),Q[name].T,assume_a='pos').T@(y-avg)+avg
        for key,x in zip(keys,np.split(v,cut,axis=1)):
            if name=='interaction':pred[key]=x
            err[name+key]=np.mean((x-te[key][r%2==1])**2,1)
        print(clock(),name,flush=True)
    out={};w=weights9(fam9)
    for scope,mask in dict(all=np.ones_like(seen),new=~seen,seen=seen).items():
        ids=b['row']//2
        den=np.bincount(ids,weights=mask,minlength=len(test))
        wt=w*(den>0)[None,:]
        ss=out[scope]={}
        for ch in ['V','A','V8','V12','V19','A8','A12','A19']:
            loss={}
            for name in K:
                m=np.mean([err[name+key] for key in keys if key.startswith(ch)],0)
                loss[name]=wt@(np.bincount(ids,weights=m*mask,minlength=len(test))/np.maximum(den,1))
            simple=[k for k in K if k!='interaction']
            best=min(simple,key=lambda k:loss[k][0])
            loss['adaptive']=np.min([loss[k] for k in simple],0)
            res=ss[ch]={k:ci(1-loss['interaction']/x)for k,x in loss.items() if k!='interaction'}
            res['best']=best
            if len(ch)==1:print(scope,ch,best,np.round([res[k]for k in [best,'omit','pos']],4))
    np.savez(D/'visible.npz',**pred,**err);save(D/'visible.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=4):visible(D/sys.argv[-1]/'local')
