"""Exploratory two observed probes -> four withheld probes, all 15 splits."""
from p4660_metrics import *
from itertools import combinations

def fit(train,goal,given):
    # Same fixed ratio for each feature dimension. Training scale only.
    gram=train.T@train
    lam=np.trace(gram)/len(gram)
    coef=np.linalg.solve(gram+lam*np.eye(len(gram)),train.T@goal)
    return given@coef

def partial(tag):
    data=measurements(tag,True)
    prior=measurements(tag,False)
    items=read(B/'pairs.json')
    complete=(np.load(B/'test_refs.npy')>=0).all((0,2))
    results=[]
    for j in [0,1]:
        old=(prior[2][1,j]-prior[2][0,j])[prior[3][j]]
        H=data[2][1,j]-data[2][0,j]
        basis=subspace(old)
        records=[]
        splits=[]
        for pair in combinations(range(6),2):
            hidden=sorted(set(range(6))-set(pair))
            support=H[:,pair,:]
            target=H[:,hidden,:]
            U=np.linalg.svd(support,full_matrices=False)[2].transpose(0,2,1)
            available=(target@U)@U.transpose(0,2,1)
            common=project(target,basis,2)
            wrong=np.zeros(len(H))
            pool=np.flatnonzero(complete)
            for i in pool:
                others=pool[pool//2!=i//2]
                wrong[i]=np.mean((target[i]@U[others])**2)*2/11
            old_given=old[:,pair,:]
            old_y=old[:,hidden,:]
            weights=fit(old_given.transpose(0,2,1).reshape(-1,2),
                  old_y.transpose(0,2,1).reshape(-1,4),support.transpose(0,2,1))
            fixed=weights.transpose(0,2,1)
            flexible=fit(old_given.reshape(len(old),-1),old_y.reshape(len(old),-1),
                         support.reshape(len(H),-1)).reshape(target.shape)
            total=squared(target)
            term=dict(energy=total,own=squared(available),shared=squared(common),wrong=wrong,
                fixed=total-squared(target-fixed),flexible=total-squared(target-flexible),
                mean=total-squared(target-old_y.mean(0)))
            records.append(term)
            splits.append(pair)
        avg={k:np.mean([r[k]for r in records],axis=0)for k in records[0]}
        avg['ownMinusShared']=avg['own']-avg['shared']
        avg['ownMinusWrong']=avg['own']-avg['wrong']
        stats={k:(v,avg['energy'])for k,v in avg.items()if k!='energy'}
        for idx,pair in enumerate(splits):
            for key in ['own','fixed','flexible']:
                stats[f'{key}_{pair[0]}_{pair[1]}']=(records[idx][key],records[idx]['energy'])
        result=summarize(items,complete,stats)
        results.append(result)
        print(tag,j,' '.join(k+' %.3f[%.3f,%.3f]'%tuple(result[k])for k in list(stats)[:8]))
    write(B/(tag+'_partial.json'),results)
if __name__=='__main__':
    check_write(B,64<<20)
    with threadpool_limits(limits=4):
        for tag in tags:partial(tag)
