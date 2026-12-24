"""Check the intervened contrast directly in absolute row order before closing the local manifest."""
from p4603_audit import finalize
from p4603_forecast import *
def check_clamp(tag):
    d=valid63(tag);check(E/'clamp.md',jsonread(d.parent/'offline_plan.json')['design']['clamp'])
    pairs=material62()['pairs'];s=np.load(d/'scores.npy').astype(float)
    rows=[];direct=np.empty((4,len(pairs),2))
    for i,pair in enumerate(pairs):
        z=pair['new']
        u=s[:,i];f=u[...,z]-np.log(np.exp(np.delete(u,z,axis=-1)).sum(-1))
        for j in range(2):
            diff=f[0,j]-f[1,j]
            direct[:,i,j]=(1-2*j)*(diff[:,0]+diff[:,2]-diff[:,1]-diff[:,3])/2
    v=np.load(E/'clamp.npy')
    err=float(abs(v[0]-v[1]-direct).max())
    need(err<1e-9,'absolute ordering')
    print('clamp independent formula',err)
    save(E/'clamp-check.json',dict(maxAbs=err))
if __name__=='__main__':
    check_clamp(sys.argv[-1])
    if 'final' in sys.argv:finalize()
