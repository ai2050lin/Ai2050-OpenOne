"""Row kernels over aligned token states. The candidate donor is given, no held-out endpoint."""
import numpy as np
import torch as t
import torch.nn.functional as F
from p4750_predict import join,targets
def kernels(a,b,lens,n):
    x=t.from_numpy(np.concatenate([a,b])).cuda()
    pos=t.arange(12,device='cuda')[None]
    length=t.as_tensor(lens,device='cuda')[:,None]
    mask=(pos<length)[:,:,None]
    pool=x.sum(1)/length
    center=pool[:n].mean(0)
    vec=(x-center)*mask
    ix=t.arange(len(x),device='cuda')^2
    def pair(z):
        def dot(v):
            u=F.normalize(v.flatten(1))
            return u@u[:n].T
        g=dot(z)
        return ((g+g[ix][:,ix[:n]]+dot(z[ix]-z))/3).cpu().numpy()
    mean=pair(pool-center)
    direct=pair(vec)
    backward=pair(vec[t.arange(len(x),device='cuda')[:,None],(length-1-pos).clamp_min(0)]*mask)
    return mean,(direct+backward)/2
def predict(folder,doc):
    n=len(doc['train']);m=len(doc['test'])
    lens=np.array([len(x['N'])for part in ['train','test']for x in doc[part]])
    ix=np.arange(n+m)^2
    distance=((lens[:,None]-lens[:n])**2+(lens[ix,None]-lens[ix[:n]])**2)
    gs={'length':np.exp(-distance/4)}
    for l in [0,8,14]:
        mean,slots=kernels(*[np.load(folder/f'{part}H{l}.npy',mmap_mode='r')for part in ('train','test')],lens,n)
        gs['mean'+str(l)]=mean
        gs['slots'+str(l)]=slots
    # Same base information with or without slots, plus the same length kernel.
    for kind in ('mean','slots'):
        mix=sum(gs[kind+str(l)]for l in [0,8,14])/3
        gs[kind+'All']=(mix+mix*mix+gs['length'])/3
    weights={}
    for name,g in gs.items():
        weights[name]=np.linalg.solve(g[:n].astype(float)+.6*np.eye(n),g[n:].T).T.astype('f')
    np.savez(folder/'kernels.npz',**weights)
    a,v=[np.load(folder/('train'+f+'.npy'))for f in ('A','V')]
    labels={'a':a,'v':v,'j':join(a,v),'y':targets(np.load(folder/'train.npz')['logits'].reshape(2,5,n,15))[:,:,2]}
    for kind,z in labels.items():
        mu=z.mean(0);tgt=t.from_numpy((z-mu).reshape(n,-1)).cuda()
        pred={'constant':mu}
        for name,w in weights.items():
            val=(t.from_numpy(w).cuda()@tgt).cpu().numpy().reshape((m,)+z.shape[1:])+mu
            pred[name]=val
        np.savez(folder/('forecast_'+kind+'.npz'),**pred)
        del pred,tgt,val
