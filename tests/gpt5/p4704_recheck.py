from p4704_panel import *
import json
def main():
    old.verify(R/'pair_lock.json')
    old.verify(R/'offset_lock.json')
    for t in MODELS:
        ar=dict(np.load(R/t[0]/'arms.npz'))
        def arr(k):return center(ar[k])
        z=np.stack([arr(a)-arr(b)for a,b in [('F100','F000'),('X110','X010'),('X101','X001'),('X111','X011')]])
        pair=read(R/f'{t}_pair.json')
        dot=np.einsum('jbc,bc->jb',z,arr('target')-arr('F000'))
        assert np.sum((np.sign(dot)==np.array([1,-1,-1,1])[:,None]).all(0))==pair['rows']
        loss=lambda a:np.sum(a*a)
        c=z[[1,2]].sum(0)-z[[0,3]].sum(0)
        assert abs(loss(c)/4/loss(z)-pair['E'][0])<1e-8
        assert abs(1-loss((c+4*z[3])/3)/loss(z[3])-pair['R'][0])<1e-8
        base=np.load(R/f'{t}_pred.npz')['frame']
        a=np.load(R/t[0]/'trace.npz')['obs'][15:].astype(float)
        other=read(R/f'{t}_offset.json')
        for key,y in np.load(R/f'{t}_offset.npz').items():
            assert abs((y-base).reshape(32,32,-1).mean(0)).max()<1e-6
            for j,(idx,u) in enumerate(zip([0,3,8],['A','dA','dV'])):
                norm=np.linalg.norm(a[:,:,:,idx],axis=-1).T
                scale=(norm[:1024]**2).mean(0)
                def err(p):return (((p.reshape(1024,6,-1)[:,j]-norm[1024:])**2).sum(0)/scale).sum()
                assert abs(1-err(y)/err(base)-other[u][key]['R'][0])<1e-8
        print(t,'supplementary check OK')
if __name__=='__main__':main()
