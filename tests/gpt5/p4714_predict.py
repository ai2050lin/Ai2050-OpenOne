"""Training-case centering and early, same-operation prediction."""
from p4714_panel import *
from p4709_predict import lock
import torch as t
cells=[format(i,'03b')for i in range(8)]
arms=cells+['sFree','pFree','bothFree','mid','back','peer','noise','prior','early']
def centered(x):
    x=x.astype(float)
    return x-x.mean(axis=-1,keepdims=True)
def effects(y):
    d={k:centered(y[k])-centered(y['000'])for k in arms}
    sp=d['110']-d['100']-d['010']
    v=d['111']-d['110']-d['101']-d['011']+d['100']+d['010']+d['001']
    return {'full':d['111'],'S':d['100'],'P':d['010'],'Q':d['001'],'SP':sp,'SPQ':v,
            'onTop':d['111']-d['100']-d['010']-d['001'],'dynamic':d['bothFree'],
            'feedback':d['bothFree']-d['110'],'peer':d['peer']-d['mid'],'early':d['early']}
def maps14(x):
    # Input batches of 8 per pair. Treat each operating condition identically.
    x=x[:,-42:]
    def sim(z):
        h=t.nn.functional.normalize(z,dim=-1).view(-1,8,z.shape[1],z.shape[2]).permute(1,2,0,3)
        return (h[:,:,:NF]@h.transpose(-1,-2)).mean(1)
    other=t.arange(len(x),device=x.device)^1
    a=sim(x[:,[4,5,14,15]])
    s=sim(x[:,:20]);q=sim(x[:,20:32]);tail=sim(x[:,32:])
    delta=x[other]-x
    ds=sim(delta[:,2:20]);dq=sim(delta[:,20:32]);dt=sim(delta[:,32:])
    mix=(a+s+q+tail+ds+dq+dt+a*(dq+dt)*.5+ds*dq)/9.
    return t.stack([a,mix]).cpu().numpy()
def design(g):
    # Penalized fit in training-centered feature space with a separate intercept for each operation.
    mu=g[:,:NF].mean(1,keepdims=True)
    a=g[:,:NF]-mu
    h=a-a.mean(0,keepdims=True)
    v=g[:,NF:]-mu
    v=v-v.mean(0,keepdims=True)
    return np.linalg.solve(h+np.eye(NF)*.08,v).T
def seal14(maps,y,folder):
    tar=effects(y)
    lbl=list(tar)
    truth=np.stack(list(tar.values()),axis=1).reshape(NF,8,len(lbl),11)
    avg=truth.mean(0,keepdims=True)
    pred=[];names=[]
    for tag,k in [('name',maps['0'][0]),('e0',maps['0'][1]),('h8',maps['8'][1]),('h14',maps['14'][1])]:
        W=np.stack([design(v.astype(float))for v in k])
        pred.append(avg+np.einsum('ctn,ncij->tcij',W,truth-avg))
        names.append(tag)
    write(folder/'labels.json',dict(measures=lbl,methods=names))
    lock(folder,'forecast',dict(**{'G'+k:v for k,v in maps.items()},pred=np.stack(pred),avg=avg),[folder/'train.npz',folder/'labels.json',folder/'plan.json'])
