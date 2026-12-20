"""Single-position CPU readouts. No new states or model modifications."""
import p4524_base
from p4526_base import *
CUT26=[0,5,12,20,27,30,33,34,36,39]

def trace26(q,log):
    m,questions,z,y,f,sub=data26(q)
    lens,shard=lens14.native_weights(q)
    n=len(m['a']);arr=np.empty((41,2,n,2,2,11))
    A=np.load(AUX23/'local/panel.npz')
    probes=np.empty((35,len(A['ids']),n,2,2))
    for it,l in enumerate([40,*range(40)]):
        raw=np.load(D25/f'hs{l}.npy',mmap_mode='r')
        X=B17(raw[:,[0,3]])
        if l==12:
            name=unit23(X[:,0].astype(float))
            key=(A['name12_W']@name.T).reshape(64,n,2,2)
        if l<=34:
            probes[l]=(A['answer34_W']@unit23(X[:,1].astype(float)).T).reshape(64,n,2,2)
        if l==0:need(np.all(X[:,1]==X[0,1]),'answer embedding')
        for pos in (0,1):
            V=lens(X[:,pos]).astype(float).reshape(n,2,2,11)
            if l==40 and pos==1:
                target=np.load(D25/'scores.npy')[:,:11].reshape(n,2,2,11)
                # A unique group maximum must agree, ties may not be resolved by vocabulary order.
                def winner(x):
                    t=np.sort(x,-1)
                    return np.where(t[...,10]>t[...,9],x.argmax(-1),-1)
                anchor=dict(max=float(abs(V-target).max()),agree=float((winner(V)==winner(target)).mean()))
                need(anchor['max']<=.15 and anchor['agree']>=.995,'lens anchor '+str(anchor))
            arr[l,pos]=clr26(V)
        if it%5==0:log('read hs'+str(l),it+1,44)
    control=np.load(F25/'local/panel.npz')
    need(abs(key-control['name12']).max()<1.e-10 and abs(probes[34]-control['answer34']).max()<1.e-10,'fixed probes')
    summary=[];rows=[];pan={}
    for group in ('development','held','clean'):
        pairs=pairing21(m,sub[group]);i,j=pairs.T
        T=z[i]-z[j];agg,counts=draws26(m,pairs)
        groups=groups20(m,pairs)
        def average(X):return np.stack([X[g].mean(0) for _,g in groups]).mean(0)
        scale=average((T*T).mean((1,2,3)))
        for p0,site in enumerate(['name','answer']):
            old=np.zeros((len(pairs),3));series=[]
            for l in range(41):
                Y=arr[l,p0];d=Y[i]-Y[j]
                scores=np.column_stack([(d*B).mean((1,2,3))/scale for B in [T,T[:,:,::-1],T[:,::-1,::-1]]])
                series.append(scores)
                delta=scores-old;old=scores
                avg=average(scores);inc=average(delta);ener=average((d*d).mean((1,2,3)))/scale
                rows.append(dict(scope=group,site=site,layer=l,own=avg[0],same=avg[1],cross=avg[2],energy=ener,
                        cosineCross=avg[2]/np.sqrt(ener)if ener>1.e-15 else None,ownAdd=inc[0],sameAdd=inc[1],crossAdd=inc[2]))
            series=np.stack(series)
            for left,right in zip(CUT26,[*CUT26[1:],40]):
                gain=agg(series[right]-series[left]);row=dict(scope=group,site=site,start=left,end=right,**counts)
                for k,tag in enumerate(['own','same','cross']):ci21(row,tag,gain[:,k])
                summary.append(row)
            if site=='answer':pan[group+'_products']=series
    log('covariance',43,44)
    archive20(T26,lens=arr,answer=probes,name=key,**pan)
    return dict(anchor=anchor,shard=shard,shape=list(arr.shape),limit='Natural lens (final norm, grouped unembedding) at saved positions, early applications diagnostic. Signed product with actual final score difference divided by mean squared final score difference. Increment is telescoping across adjacent states, not a causal block or unit effect. hs40 used only for validation and accounting. Raw projections of fixed selectors are separate.'),rows,summary
if __name__=='__main__':
    stage26(T26,trace26,'Read physical unembedding as in P4514. At hs40 require max absolute error <=.15 and group argmax including ties >=.995. Answer and last name both sites at 41 boundaries. Fixed P4523 probes: name12 and answer0..34, require consistency <1e-10. Report full descriptive products, no layer choice on this plot. Name NP before part, PN after part; final input sees both. No new model inference.',[P26])
