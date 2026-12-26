from p4620_solve import *
def summary20(x):
    return ci(np.asarray(x).reshape(51,-1).mean(1),test)
def main():
    check_write(B,1<<24)
    d=checked('geometry1')
    r=read(d/'sensitivity.json')
    fields={k:np.array([v[k]for v in r])for k in r[0]}
    K=np.load(d/'k.npz')['K']
    norm=np.sqrt(np.maximum(1e-12,np.diagonal(K,axis1=1,axis2=2)))
    rho=K/norm[:,:,None]/norm[:,None]
    a={}
    for k,i,j in [('flowerLeafSame',0,5),('flowerLeafNatural',2,3),('flowerOrder',2,4),('leafOrder',3,4),('flowerRival',0,1),('sameColorWrite',0,6),('flower',0,0),('order',4,4)]:
        ii=4*i+np.arange(4);jj=4*j+np.arange(4)
        h=rho[:,ii,jj];n=rho[:,ii,jj^1]
        a[k]=dict(full=summary20(fields['cos'][:,i,j]),last=summary20(fields['last'][:,i,j]),wrong=summary20(fields['other'][:,i,j]),contrast=summary20(fields['last'][:,i,j]-fields['other'][:,i,j]),param=summary20(h),paramWrong=summary20(n),paramGap=summary20(h-n))
        print(k,*[round(a[k][z][0],3)for z in ['full','last','wrong','param','paramWrong']],np.round(a[k]['paramGap'],3))
    a['shares']=[summary20(col) for col in fields['mass'].T]
    a['fullDifference']=summary20(fields['cos'][:,0,5]-fields['cos'][:,2,3])
    print(np.round(a['shares'],4),a['fullDifference'])
    x=np.load(B/'solver.npz');coef=x['coeff']
    ips=np.einsum('mzri,zij,mzsj->mzrs',coef,K,coef)
    a['common']=[ci((.5+u[:,0,1]/u.trace(axis1=1,axis2=2)),test)for u in ips]
    assert np.max(abs(np.diagonal(ips,axis1=2,axis2=3)-x['norm']**2))<1e-5
    diff=coef[2]-coef[1]
    a['deltaNorm']=np.sqrt(np.maximum(0,np.einsum('zri,zij,zrj->zr',diff,K,diff))).tolist()
    print('common',a['common'],'changed',(np.array(a['deltaNorm'])>.001).sum())
    write(B/'sensitivity.json',a)
if __name__=='__main__':main()
