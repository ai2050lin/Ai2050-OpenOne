from p4623_score import *
def check():
    f=np.load(checked23('predict1')/'forecast.npz')
    w=f['W'];K=f['K']
    gram=np.einsum('nckil,nlm,nckjm->nckij',w,K,w)
    rho=gram[:,0,:,0,1]/.64
    assert abs(rho).max()<1
    assert abs(gram[:,1,:,0,1]/.64+rho).max()<1.e-7
    lam=np.sqrt((1+rho)/(1-rho))
    scale=np.stack([lam,1/lam],-1)
    # Linear response of the two common names for each work point and edit.
    def signed(u):
        return np.einsum('nkl,nckil->ncki',u,w)
    errors=[];summary={}
    for q in range(2):
        ix=np.array([0,1,2,1])*8+q*4
        y=srpair(signed(K[:,ix+2]-K[:,ix+3]))
        errors.append(abs(y[:,0]*scale-y[:,1]).max())
        pred=srpair(f['pred'][q])
        errors.append(abs(y-y[:,:,:1]-pred).max())
    err=max(errors);assert err<1.e-6
    summary.update(maxerr=err,cos=ci23(rho[:,0]),cosAfter=ci23(rho[:,3]),scale=np.quantile(lam[:,0],[0,.1,.5,.9,1]).tolist(),
      target=np.quantile(np.sqrt(1-rho[:,0]**2),[.1,.5,.9]).tolist(),positive=count(rho[:,0]>0))
    print(summary)
    write(V/'identity.json',summary)
    return scale
def audit():
    check_write(V,1<<22)
    scale=check()
    v=panel()
    a=np.load(checked23('core1')/'out.npz');ed=a['edits'].astype(float);b=a['base'].astype(float)
    results={}
    for q,k in enumerate(['q13','q14','micro']):
        y=ed[:,:,:,:,4*q:4*q+4]
        raw=b[:,:,16:20]if q==1 else b[:,:,12:16]
        h,diff=h_effect(y,raw,v)
        r=srpair(diff[...,2]-diff[...,3])
        pred=r[:,0]*scale;pred-=pred[:,:1].copy()
        obs=srpair(h)
        tab=results[k]={}
        for j in [1,3]:
            flag=tab[states[j]]={}
            for t,lab in enumerate(['S','R']):
                same=obs[:,0,j,t];actual=obs[:,1,j,t];p=pred[:,j,t]
                base=(actual-same)**2;error=(actual-p)**2
                flag[lab]=dict(unscaled=float(base.mean()**.5),scaled=float(error.mean()**.5),
                   larger=count(abs(actual)>abs(same)),absDiff=ci23(abs(actual)-abs(same)),adv=ci23(base-error))
            print(k,states[j],flag)
    write(V/'geometry.json',results)
if __name__=='__main__':
    check_write(V,1<<23)
    if len(sys.argv)>1:check()
    else:audit()
