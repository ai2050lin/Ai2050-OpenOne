"""P4616, exploratory only. Separate scale from angle after opening M."""
from p4616_analysis import *
def exact(k):
    u=np.sqrt(k[:,:2,:2].mean((1,2)))[:,None,None]
    a=np.sqrt(k.diagonal(axis1=1,axis2=2)[:,2:10]).reshape(-1,2,2,2)
    l=k[:,:2,2:10].mean(1).reshape(-1,2,2,2)
    z=l/(a*u[...,None])
    assert abs(z).max()<1.00001
    scale=u*(a[...,0]-a[...,1])*z.mean(-1)/2
    angle=u*(z[...,0]-z[...,1])*a.mean(-1)/2
    signed=(l[...,0]-l[...,1])/2
    assert abs(scale+angle-signed).max()<1e-7
    return signed,scale,angle
def main():
    check_write(Z,1<<24)
    k=np.load(valid('capture1')/'kernel.npy')
    slots=[0,6,1,7,4,10,12,14,13,15,2,8,5,11]
    k0=np.load(A/'grad1/local/kernel.npy')[:,slots][:,:,slots].astype(float)
    y,r,a=exact(k);y0,r0,a0=exact(k0)
    assert np.allclose(y,np.load(Z/'true_M.npy')) and np.allclose(y0,np.load(Z/'pred.npz')['old'])
    assert np.linalg.eigvalsh(k).min()>-1e-4
    q0=((k[:,0,0]-k[:,1,1])/4)[:,None,None]
    for i in test:
        assert orig['pairs'][i]['family']==fam[families[i]]
    doc={}
    for key,mask in strata().items():
        idx=test[mask]
        def stat(v):
            return np.sqrt(np.array(summary((v[idx]**2).mean(1),idx))).tolist()
        def ci_2(v):
            return ci(v[idx].mean(1),idx)
        doc[key]=dict(rms=stat(y),scale=stat(r),angle=stat(a),cross2=ci_2(2*r*a),drift=stat(y-y0),driftScale=stat(r-r0),driftAngle=stat(a-a0),
             oldSign=ci_2((y0*y>0).astype(float)),teacherDiff=stat(q0-y),
             qSign=ci((y[idx,0]*y[idx,1]>0).astype(float),idx),
             formSign=ci((y[idx,...,0]*y[idx,...,1]>0).astype(float).mean(1),idx),
             angularShare=ci_2((np.abs(a)>np.abs(r)).astype(float)))
    print(doc['all']);print(doc['matched']);write(Z/'diagnostic.json',doc)
    np.savez(Z/'terms.npz',scale=r,angle=a,oldScale=r0,oldAngle=a0)
if __name__=='__main__':main()
