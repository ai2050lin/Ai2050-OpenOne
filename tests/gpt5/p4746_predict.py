"""Fit P4745 terminal writes, no post-hs14 P4746 input."""
from p4746_panel import *
import torch as t
from torch.nn.functional import normalize
def within(x):
    a=x.reshape(-1,4,2,x.shape[-1])
    return (a-a.mean(1,keepdim=True)).reshape_as(x)
def train(tag,rows,fs):
    d=old45/tag;old=read(old45/f'{tag}.json')['rows'][:491*8]
    dev=lambda v:t.as_tensor(v,device='cuda')
    e=np.load(d/'early.npz');h=np.load(d/'track.npz')['late']
    ids=windows[tag][0]
    y=t.stack([within(dev(h[j-13,:len(old)]-h[j-14,:len(old)]))for j in ids])
    del h
    o=len(old);n=len(rows)
    masks=[];samples=[]
    for fold in range(4):
        test=np.array([r['group']%4==fold for r in rows])
        blocked={r['name'].casefold()for r,v in zip(rows,test)if v}
        use=np.array([r['name'].casefold()not in blocked for r in old]).reshape(-1,8).all(1).repeat(8)
        assert use.sum()>=8*300
        masks.append(use);samples.append(test)
    gram=t.zeros((o+n,o),device='cuda');out={}
    for k in [0,8,14]:
        f=e['h'+str(k)]
        for j in ([0]if k==0 else [0,2]):
            xx=normalize(within(dev(np.concatenate((f[j,:o],fs['h'+str(k)][j])))),dim=-1)
            gram.addmm_(xx,xx[:o].T)
        pred=t.zeros((len(ids),n,y.shape[-1]),device='cuda')
        for use,test in zip(masks,samples):
            it=dev(np.where(use)[0]);iq=dev(np.where(test)[0])
            G=gram[it][:,it]/(1 if k==0 else 3 if k==8 else 5)
            Q=gram[iq+o][:,it]/(1 if k==0 else 3 if k==8 else 5)
            G.diagonal().add_(.6)
            # Positive definite kernel ridge. Factor on CPU and apply on CUDA.
            weights=dev(np.linalg.solve(G.cpu().numpy().astype(float),Q.T.cpu().numpy().astype(float)).T.astype('float32'))
            pred[:,iq]=weights@y[:,it]
        out['p'+str(k)]=pred.cpu().numpy()
    return dict(**out,masks=np.stack(masks),folds=np.stack(samples))
