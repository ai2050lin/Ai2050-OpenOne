"""Post hoc diagnosis only. Keep preregistered predictions unchanged."""
from p4609_panel import *
import numpy as np
B=P/'p4611'
def run():
    check_write(B,1<<20)
    f=np.load(B/'early1/prediction.npz');Y=f['Y']
    truth=np.load(B/'paired.npz')['truth'].reshape(64,4)
    u=f['X'];train=u[f['train']]
    fit=train.mean(0);sd=train.std(0)
    x=np.clip((u-fit)/np.where(sd>1e-7,sd,1),-4,4)
    x[:,sd<=1e-7]=0
    center=Y.mean(0)
    def score(p):
        return [np.sqrt(((truth[sl]-p[sl])**2).mean(0)).tolist()for sl in [slice(0,48),slice(48,None)]]
    ans=dict(lengths=[np.unique(m[:,2]).tolist()for m in (train,u[-64:-16],u[-16:])],
             reference=score(np.tile(center,(64,1))),locked=score(f['pred'][3]))
    for name,mask in [('dropLength',[i for i in range(33)if i not in (2,3)]),
                      ('relative',[0,1,4,5,6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31])]:
        tr=x[f['train']][:,mask]
        C=np.linalg.solve(tr.T@tr+10*np.eye(len(mask)),tr.T@(Y-center))
        ans[name]=score(x[-64:,mask]@C+center)
    write(B/'shift.json',ans)
    print(ans)
if __name__=='__main__':run()
