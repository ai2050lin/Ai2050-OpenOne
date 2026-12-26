"""Class-level comparisons for response, competition margins and K/V effects."""
from p4660_response import *
from threadpoolctl import threadpool_limits
import csv
methods=['mean','scalar','form','E','h4','rank1','rank2','rank4','h8']
paths=['K','V','KV']
roles=['pair','same','other']

def summarize(items,mask,stats):
    labels=np.array([a['group']for a in items])
    classes=np.unique(labels[mask])
    n=len(classes)
    if n==0:return {}
    groups=(labels==classes[:,None])&mask
    weight=groups/groups.sum(1,keepdims=True)
    vals=np.array([[np.broadcast_to(x,len(items))for x in row]for row in stats.values()])
    groupvals=weight@vals.reshape(-1,len(items)).T
    bootstrap=np.random.default_rng(4660).multinomial(n,np.ones(n)/n,5000)
    sums=np.vstack((np.ones(n),bootstrap))@groupvals
    if np.any(sums[:,1::2]<=0):raise ArithmeticError('empty denominator')
    estimates=sums[:,0::2]/sums[:,1::2]
    ci=np.quantile(estimates[1:],[.025,.975],axis=0)
    return dict(zip(stats,np.vstack((estimates[0],ci)).T.tolist()))

def squared(a):
    return np.mean(a.reshape(len(a),-1)**2,axis=1)

def inner(a,b):
    return np.mean((a*b).reshape(len(a),-1),axis=1)

def decompose(stats,delta):
    for r,name in enumerate(roles):
        for q,label in enumerate(['y','x','j']):
            k,v,total=delta[:,r,:,q].transpose(1,0,2)
            interaction=total-k-v
            denom=squared(total)
            for path,effect in zip(['K','V','int'],[k,v,interaction]):
                stats[f'{name}_{label}_{path}']=(squared(effect),denom)
            stats[f'{name}_{label}_Kshare']=(inner(k+interaction/2,total),denom)
            stats[f'{name}_{label}_Vshare']=(inner(v+interaction/2,total),denom)
            stats[f'{name}_{label}_VminusK']=(inner(v-k,total),denom)
            stats[f'{name}_{label}_power']=(denom,1)
    for q,label in enumerate(['y','x','j']):
        same=squared(delta[:,1,2,q])
        other=squared(delta[:,2,2,q])
        stats[label+'_colorRatio']=(other,same)
        stats[label+'_colorGap']=(other-same,same)

def svd_test(stats,train,test):
    for name,source,X in [('base',train[0],test[0]),('shift',train[1]-train[0],test[1]-test[0])]:
        U=subspace(source)
        right=np.linalg.eigh(
            np.einsum('nij,nkj->ik',source,source))[1][:,::-1]
        total=squared(X)
        eig=np.linalg.svd(X,compute_uv=False)**2
        # 11 colors after centering have 10 independent coordinates.
        random=np.random.default_rng(4660).normal(size=(256,11,4))
        Q=np.linalg.qr(random-random.mean(1,keepdims=True))[0]
        for rank in [1,2,4]:
            leftpower=squared(project(X,U,rank))
            rightpower=squared(project(X.transpose(0,2,1),right,rank))
            random_projector=np.einsum('bij,bkj->ik',Q[:,:,:rank],Q[:,:,:rank])/len(Q)
            control=inner(X@random_projector,X)
            best=eig[:,:rank].sum(1)/66
            for k,a in [('shared',leftpower),('input',rightpower),('oracle',best),
                        ('random',control),('gain',leftpower-control),('gap',best-leftpower)]:
                stats[f'{name}_{k}{rank}']=(a,total)
        stats[name+'_energy']=(total,1)

def score_predictions(stats,base,delta,pred,side):
    for q,label in enumerate(['y','x','j']):
        y=base[:,q]
        for key in ['mean','form','E','h4','h8']:
            z=pred['base_'+key][side,:,q]
            stats[f'open_{label}_{key}']=(squared(y)-squared(y-z),squared(y))
        for k,name in enumerate(paths):
            y=delta[:,:,k,q]
            denom=squared(y)
            loss={}
            for key in methods:
                z=pred[key][side,:,:,k,q]
                loss[key]=squared(y-z)
                stats[f'{name}_{label}_R_{key}']=(denom-loss[key],denom)
                if name=='KV' and label=='j':
                    stats[f'cos_{key}']=((units(y)*units(z)).sum(-1).mean(-1),1)
                    yz=y-y.mean(1,keepdims=True)
                    zz=z-z.mean(1,keepdims=True)
                    stats[f'within_{key}']=(squared(yz)-squared(yz-zz),squared(yz))
            for key in methods:
                if key!='rank2':
                    stats[f'{name}_{label}_vs_{key}']=(loss[key]-loss['rank2'],denom)

def rivals(y):
    order=np.argsort(y,axis=-1)
    return order[...,-1],order[...,-2]

def margins(v,first):
    return np.take_along_axis(v,first[...,None],axis=-1)-v

def extreme(v):
    k=np.argmax(np.abs(v),axis=-1)
    return k,np.take_along_axis(v,k[...,None],axis=-1)[...,0]

def competition(stats,base,delta,pred,side):
    first,second=rivals(base[:,0])
    init=first[:,None]
    observed=base[:,None,0]+delta[:,:,2,0]
    win,rival=rivals(observed)
    real=margins(delta[:,:,2,2],init)
    strongest,change=extreme(real)
    for i,name in enumerate(roles):
        stats[name+'_winnerFlip']=(win[:,i]!=first,1)
        stats[name+'_rivalFlip']=(rival[:,i]!=second,1)
        stats[name+'_weak']=(change[:,i]<0,1)
    for method in methods:
        main=method if method in ['mean','form','E','h4']else 'h8'
        bh=pred['base_'+main][side,:,0]
        dh=pred[method][side,:,:,2]
        prime,runner=rivals(bh)
        top,nextcolor=rivals(bh[:,None]+dh[:,:,0])
        est=margins(dh[:,:,2],prime[:,None])
        largest,size=extreme(est)
        for key,hit in [('winner',top==win),('runner',nextcolor==rival),
                ('change',largest==strongest),('risk',(size<0)==(change<0)),
                ('signed',(largest==strongest)&((size<0)==(change<0)))]:
            stats[key+'_'+method]=(hit.mean(1),1)
        stats['initialWinner_'+method]=(prime==first,1)
        stats['initialRunner_'+method]=(runner==second,1)
        # Diagnostic using observed original winner only as the evaluation axis.
        actual_axis=margins(dh[:,:,2],init)
        stats['marginR_'+method]=(squared(real)-squared(real-actual_axis),squared(real))
    stats['riskRate']=((change<0).mean(1),1)
    stats['holdRunner']=((second[:,None]==rival).mean(1),1)

def analyze(tag):
    items=read(B/'pairs.json')
    pred=np.load(B/(tag+'_prediction.npz'))
    base,delta,jac,valid=measurements(tag,True)
    _,_,old,ok=measurements(tag,False)
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    masks=dict(main=complete,new=complete&np.array([a['fresh']for a in items]),
               distinct=complete&np.array([a['distinct']for a in items]),
               repeat=complete&np.array([not a['fresh']for a in items]))
    scope={k:dict(targets=int(v.sum()),groups=len(set(a['group']for a,take in zip(items,v)if take)))
           for k,v in masks.items()}
    result=[]
    for j in [0,1]:
        stats={}
        decompose(stats,delta[j])
        svd_test(stats,old[:,j,ok[j]],jac[:,j])
        score_predictions(stats,base[j],delta[j],pred,j)
        competition(stats,base[j],delta[j],pred,j)
        result.append({k:summarize(items,mask,stats)for k,mask in masks.items()})
    write(B/(tag+'_metrics.json'),result)
    write(B/(tag+'_scope.json'),scope)
    print(tag,scope)
if __name__=='__main__':
    check_write(B,256<<20)
    with threadpool_limits(limits=4):
        for tag in sys.argv[1:]or tags:analyze(tag)
