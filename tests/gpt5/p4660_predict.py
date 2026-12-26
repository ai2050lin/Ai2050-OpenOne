from p4660_features import *
from threadpoolctl import threadpool_limits

def ridge(K,Y,valid):
    n=len(Y)
    Z=Y[valid]
    mean=Z.mean(0)
    mat=K[:n][valid][:,valid]+np.eye(len(Z))
    coef=np.linalg.solve(mat,(Z-mean).reshape(len(Z),-1))
    return mean+(K[n:,valid]@coef).reshape(-1,*mean.shape)

def predict(tag):
    base,delta,_,_=measurements(tag,False)
    refs=np.load(B/'train_refs.npy')
    size=len(read(B/'pairs.json'))
    methods=['form','E','h4','h8']
    result={}
    for key in methods+['mean']:
        result['base_'+key]=np.zeros((2,size,3,11))
    for key in methods+['mean','scalar','rank1','rank2','rank4']:
        result[key]=np.zeros((2,size,3,3,3,11))
    result['subspace']=np.zeros((2,3,3,3,11,11))
    for j,depth,kernel in kernels(tag):
        key=methods[depth]
        result['base_mean'][j]=base[j].mean(0)
        result['base_'+key][j]=ridge(kernel[0],base[j],np.ones(len(base[j]),bool))
        for r in range(3):
            ok=refs[j,:,r]>=0
            train=delta[j,:,r]
            yhat=ridge(kernel[r+1],train,ok)
            result[key][j,:,r]=yhat
            if key!='h8':continue
            result['mean'][j,:,r]=train[ok].mean(0)
            for k in range(3):
                for f in range(3):
                    response=train[ok,k,f]
                    U=subspace(response)
                    result['subspace'][j,r,k,f]=U
                    target=base[j,ok,f]
                    beta=(response*target).sum()/(target*target).sum()
                    result['scalar'][j,:,r,k,f]=beta*result['base_h8'][j,:,f]
                    for rank in [1,2,4]:
                        result[f'rank{rank}'][j,:,r,k,f]=project(yhat[:,k,f],U,rank)
        print(time.strftime('%T'),tag,j,depth,flush=True)
    assert all(np.isfinite(x).all()for x in result.values())
    file=B/(tag+'_prediction.npz')
    np.savez(file,**result)
    return file
if __name__=='__main__':
    check_write(B,1<<30)
    assert not (B/'forecast.json').exists()
    files=[B/k for k in ['seal.json','material.json','pairs.json','counts.json','test_refs.npy']]
    files.extend(code/('p4660_'+k+'.py')for k in ('response','features','predict'))
    with threadpool_limits(limits=4):
        for tag in tags:
            assert not folder(tag,3).exists()
            files.append(predict(tag))
            files.extend(folder(tag,i)/'done.json'for i in (1,2))
    write(B/'forecast.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    print(time.strftime('%F %T'),sha(B/'forecast.json'))
