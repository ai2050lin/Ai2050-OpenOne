"""Freeze V and QK forecasts before running held-out routes or colour teaching."""
from p4604_base import *
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def solve(tag):
    doc,panel=get64();sel,pairs,Z=groups64();n=len(sel)
    d=valid(tag);need(not (O/'pred.json').exists(),'already sealed')
    neutral=np.load(d/'assoc.npz')['neutral'].astype(float).reshape(101,2,4,4,-1)
    contrast=lambda z:z[:,:,0]-z[:,:,2]
    ca=(unit(contrast(neutral))*unit(neutral[:,:,1]-neutral[:,:,3])).sum(-1)
    trn=np.load(d/'train.npz')
    arr=[np.load(d/f'x{l}.npy').astype(float)for l in [0,8]]
    pick=np.r_[np.arange(82*4),82*4+(np.arange(n)[:,None]*16+np.arange(12,16)).ravel()]
    x0,x8=[w[pick]for w in arr]
    family=np.repeat([q['family'] for q in doc['pairs'][:82]+pairs],4)
    # Two forms per training plant pair in each role; include both A and B, separate updated arms.
    hset={}
    for j in (1,2,3):
        X=dict(role=np.ones((len(pick),1)),emb=unit(x0).reshape(len(pick),-1),
            hs8=np.concatenate([unit(x8[:,0]),unit(x8[:,j]-x8[:,0])],axis=1).reshape(len(pick),-1))
        for k,x in X.items():
            h=np.zeros((n*4,82*4))
            for form in [0,1]:
                train=np.arange(form,328,2);ev=np.arange(form,n*4,2)
                ex=x[train];test=x[328+ev];G0=ex@ex.T;C=test@ex.T
                for i in range(n):
                    keep=family[train]!=pairs[i]['family']
                    I=np.flatnonzero(keep);J=np.array([2*i,2*i+1])
                    G=G0[np.ix_(I,I)];Q=C[np.ix_(J,I)]
                    Q-=G.mean(0);Q-=Q.mean(1,keepdims=True)
                    G-=G.mean(0);G-=G.mean(1,keepdims=True)
                    h[np.ix_(ev[J],train[I])]=np.linalg.solve(G+np.eye(len(G)),Q.T).T+1/len(G)
            need(abs(h.sum(1)-1).max()<1e-6 and np.all(h[family[328:,None]==family[None,:328]]==0),'leak')
            hset[k+str(j)]=h
    out={}
    for field in ('V','M'):
        v=trn[field].astype(float).reshape(328,4,6,-1)
        for k in ['role','emb','hs8']:
            out[field+k]=np.stack([hset[k+str(j)]@(v[:,j]-v[:,0]).reshape(328,-1)for j in range(1,4)],axis=1).reshape(n,4,3,6,-1)
    np.savez(O/'pred.npz',**out)
    np.savez(O/'weights.npz',**hset,cos=ca)
    save(O/'pred.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),assoc=tag,index=sha(d/'index.json'),pred=sha(O/'pred.npz'),weights=sha(O/'weights.npz'),code=sha(Path(__file__))))
    for i in [np.arange(101),sel]:
        print(len(i),ca[i,1].mean(0),(ca[i,1]>0).mean(0))
def prev():
    z=jsonread(O/'pred.json');check(O/'pred.npz',z['pred']);check(O/'weights.npz',z['weights']);check(Path(__file__),z['code'])
    d=valid(z['assoc']);check(d/'index.json',z['index']);return d
if __name__=='__main__':solve(sys.argv[-1])
