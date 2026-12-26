"""Exploratory moving reference layer, family-level rescue and pooled two-name contrasts."""
from p4669_eval import *
def contrast_id(x):
    labels=[v['truth'][0] for v in tasks if v['role']==2 and v['kind']=='latin']
    keep=np.array(labels)[::2]==np.array(labels)[1::2]
    def residual(key):
        v=x[masks[key]].astype(float)
        return unit(v-v.mean(0)).mean(1)
    a,b=residual('latin2'),residual('common2')
    d=np.sum(a*(b-b[np.arange(80)^1]),axis=-1)
    delta=d.reshape(40,2).mean(1)[keep]
    return ci(delta,np.arange(len(delta)))
def summarize(tag):
    path=verify(tag)
    arr=np.load(path/'formation.npz')['axes'][:,plant]
    changes={}
    for k in range(20,35):
        h=arr[39-k]
        changes[k]=[project(h-arr[39-k-j],h)for j in [1,3,5]]
    raw=np.load(path/'scores.npz')
    idx={name:i for i,name in enumerate(raw['names'])}
    result=dict(moving=changes)
    keep=plant&np.array([t['truth'][0]!=None for t in tasks])
    truth=np.array([t['truth'][:2]for t,v in zip(tasks,keep)if v])
    for k in layers:
        scores=raw['b'+str(k)].astype(float).reshape(-1,n,2,2,2,17)
        g=np.load(path/f'gradient{k}.npy').reshape(n,2,2,2,-1)
        action=np.concatenate([split(scores[idx[z]]-scores[idx['mid']])for z in
                             ['role0','role1','role2','role3','role4','broad','active']],-1)
        def correct(key):
            return scores[idx[key],keep,:,:,:,:11].argmax(-1)==truth[:,None,None,:]
        good=correct('natural')
        lost=good&~correct('mid')
        repaired=lost&correct('joint')
        controls=np.mean([lost&correct(f'shuffle{i}')for i in range(3)],0)
        across=lambda v:int(v.any((1,2,3)).sum())
        net=(repaired-controls).mean((1,2,3))
        result[k]=dict(gradient=contrast_id(focus(g)),response=contrast_id(focus(action)),
                       lost=across(lost),saved=across(repaired),net=ci(net,family[keep]))
    write(B/(tag+'_robust.json'),result)
if __name__=='__main__':
    check_write(B,1<<25)
    for tag in sys.argv[1:]:summarize(tag)
