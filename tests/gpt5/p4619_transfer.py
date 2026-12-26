"""Post hoc. Predict labels in held out genera from prompt encodings."""
from p4619_solve import *
import hashlib
def transfer():
    d=verified19('capture1')
    check_write(N,1<<24)
    r=read(N/'rows.json')[408:]
    h=[np.load(d/f'attr{i}.npy').astype(float)for i in (8,19)]
    log=np.load(d/'scores.npy')[408:]
    res={}
    for kind,k,offset in [('flowering_time',4,11),('leaf_phyllotaxis',2,15)]:
        ids=np.array([i for i,a in enumerate(r)if a['kind']==kind])
        ids=ids.reshape(-1,2)
        rows=[r[i]for i in ids[1:,0]]
        n=len(rows)
        gen=np.array([x['name'].split()[0]for x in rows])
        y=np.array([x['answer'] for x in rows]);truth=np.eye(k)[y]
        fold=np.array([int(hashlib.sha256(('4619/'+g).encode()).hexdigest()[:8],16)%4 for g in gen])
        names,inv=np.unique(gen,return_inverse=True)
        keys=[x['ids']for x in rows];vocab=sorted(set(sum(keys,[])))
        tokens=np.array([[x.count(c)for c in vocab]for x in keys],float)
        def kernel(x):
            x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
            return x@x.T
        K=[kernel(tokens)]+[np.mean([kernel(x[ix[1:]]-x[ix[0]])for ix in ids.T],0)for x in h]
        p=[fit(a,a,truth,fold)for a in K]
        z=log[ids,offset:offset+k].astype(float)
        groups=[z[1:],z[1:]-z[0],*[v[:,None]for v in p]]
        rowscore=[];stat={}
        B=boot(len(names));W=np.zeros((len(B),len(names)))
        np.add.at(W,(np.arange(len(B))[:,None],B),1)
        C=np.eye(len(names))[inv].T
        for method,w in zip(['raw','minus_unknown','tokens','hs8','hs19'],groups):
            correct=(w.argmax(-1)==y[:,None]).mean(1)
            arr=((W@(C@(truth*correct[:,None])))/(W@(C@truth))).mean(1)
            point=np.mean([correct[y==j].mean() for j in range(k)])
            gap=arr-rowscore[2]if len(rowscore)>2 else arr-1/k
            vals=[point,*np.quantile(arr,[.025,.975]),*np.quantile(gap,[.025,.975])]
            rowscore.append(arr)
            stat[method]=vals
            print(kind,method,np.round(vals,3))
        np.savez(N/(kind+'.npz'),fold=fold,ids=ids,p=p,y=y)
        res[kind]=stat
    write(N/'transfer.json',res)
if __name__=='__main__':transfer()
