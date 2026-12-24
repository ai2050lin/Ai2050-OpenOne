"""CPU comparison of two conditional derivative predictions for the same endpoint."""
from p4606_train import *
def paths(tag):
    ld=ok6(tag);p=jsonread(ld.parent/'offline_plan.json')['design'];sd=ok6(p['seed'])
    check(sd/'index.json',p['source'])
    ix,z,bd=design6()
    h=jsonread(ld/'progress.json');pts=np.load(ld/'points.npz')
    D=np.load(sd/'d.npy',mmap_mode='r').reshape(2,N*33,-1)
    A=np.load(LD/'a0.npy',mmap_mode='r')
    K=A@A.T
    res={};matrix={};rms=lambda u:float(np.mean(u**2)**.5)
    y=np.load(sd/'scores.npy')
    for key,v in h.items():
        print('path',key,flush=True)
        j=int(key[-1]);T,P0,sub=split6(j)
        x=K@np.load(ld/(key+'.npy'),mmap_mode='r')
        frozen=(x[None]*D).reshape(2*N,-1).sum(-1,dtype=float)
        true=margins6(pts['3_'+key+'_end'],z)-margins6(y,z)
        dynamic=np.zeros(len(frozen));stats=[]
        for it,r in enumerate(v['visits']):
            k=f'{it}_{key}_';H=pts[k+'H']
            stats.append(dict(meanTeacherGradientNorm=float(np.sqrt(H.diagonal()[T]).mean()),
                            acceptedGain=r['trials'][r['choice']]['gain']if r['choice']>=0 else None))
            if r['choice']>=0:dynamic+=H@pts[k+'alpha']*r['trials'][r['choice']]['length']
        matrix[key]=np.stack([true,frozen,dynamic])[:,np.r_[T,P0,P0+N]]
        res[key]=dict(steps=stats)
        for label,a in [('teacher',T),('assigned',P0),('other',P0+N)]:
            res[key][label]=[rms(q[a]) for q in (true,frozen-true,dynamic-true)]
    for k in steps6():
        x=np.concatenate([matrix[k+str(j)]for j in range(2)],axis=1).reshape(3,2,-1)
        v=np.stack([x[0],x[1]-x[0],x[2]-x[0]])
        med=np.stack([(w*w).mean((1,2))**.5 for w in (v[:,:,:32],v[:,:,32:])])
        print(k,med.round(4).tolist());res[k]=med.tolist()
    np.savez(V6/'derivatives.npz',**matrix);save(V6/'path.json',res)
if __name__=='__main__':paths(sys.argv[1])
