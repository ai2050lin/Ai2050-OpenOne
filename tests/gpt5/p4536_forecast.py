"""Single-view forecasts. Prior pooled candidate plus an explicit within-genus residual fit."""
import p4524_base
from p4536_base import *
from p4534_prediction import scores34,center34
FORE36=dict(rule='Freeze all 11 outputs without using reference hues or partners in prediction. Old pooled remains primary. Additional centered kernel is a new exploratory candidate. Use P4534 same 8 cosines or letters alone, lambda=1, no layer search. Only train-family and same-genus memberships to center features and labels during training. At inference only one name in both orders, no center needed since only differences scored. Old output controls use visible full scores. No tuning on held. Evaluate only P4534 held families.',
 formula='M = I - training genus block means. B=M (I+M Ktrain M)^(-1) M Ytrain. Predict Ksource B. A singleton contributes zero. This is fit to within-genus differences, not an estimate of the original level. Also fit the centered two-order visible 11 scores as a linear control. Primary against zero is error only, ties never count as joint successes.')
def centered36(K,tr,T,gen):
    n=len(tr);groups,index,size=np.unique(gen,return_inverse=True,return_counts=True)
    M=np.eye(n)-(index[:,None]==index[None,:])/size[index,None]
    z=T.reshape(n,-1);A=M@K[tr]@M
    B=M@np.linalg.solve(np.eye(n)+A,M@z)
    need(np.max(abs(B-M@B))<1e-8,'centering')
    return (K@B).reshape(len(K),2,11)
def forecast36(q,log):
    m=panel28(M34);dev=m['eligible'];tr=np.flatnonzero(dev);gen=m['gen'][tr];U=m['U']
    Y=center34(scores34(U[tr]));K=panel28(K34);keys=book(K34)['keys']
    train=gen;need(len(tr)==856 and np.array_equal(dev,m['dev'])and len(keys)==8,'design')
    anew=sum(K[k]for k in keys)/len(keys)
    pan={};rows=[];cases=[]
    for h,key in enumerate(['centered','centeredLetters','centeredOutput']):
        by=[]
        for t in (0,1):
            s=1-t
            if key=='centeredOutput':
                X=center34(scores34(U[:,s])).reshape(len(U),-1)
                X-=X[tr].mean(0)
                gram=X@X[tr].T/(X[tr]**2).sum(1).mean()
            else:gram=anew[s]if key=='centered'else K['letters'][s]
            P=centered36(gram,tr,Y[:,t],train);by.append(P)
            rows.append(dict(held=t,key=key,train=len(tr),genera=len(set(train)),eligible=int((np.unique(train,return_counts=True)[1]>1).sum())))
        pan[key]=np.stack(by,1)
        log(key,h+1,3)
    old=panel28(F34)
    for key in ['pooled','carry','letters','embed','output','constant','h12','h20','last28','last34','heads','z33']:
        pan[key]=old[key][:,:,0]
    for k,a in pan.items():
        need(a.shape==(1931,2,2,11) and np.isfinite(a).all(),'shape')
        cases.append(dict(method=k,spread=float(a[~dev].std())))
    archive20(F36,**pan)
    return dict(methods=list(pan),kernels=keys,original=check34(F34),discovery=len(tr),rule=FORE36),cases,rows
if __name__=='__main__':stage36(F36,forecast36,FORE36,[],['p4534_prediction.py','p4534_features.py'])
