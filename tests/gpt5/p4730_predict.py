"""Held-out predictions of half contrasts for four P4729 fixed axes."""
from p4730_panel import *
def targets30(tag):
    d=prev29/tag
    tr=np.load(d/'trace.npy',mmap_mode='r')[-1]
    keys=read(d/'arms.json')
    def y(k):return tr[keys.index('fixed'+str(k)+'+')].astype(float)-tr[keys.index('fixed'+str(k)+'-')]
    a=center(np.stack([y(k)[::2,words]for k in range(4)],1)*.5)
    a=a.reshape(-1,2,2,4,15)
    return ((a[:,0]-a[:,1])*.5).reshape(-1,60)
def lex(doc):
    import re
    vocab0={}
    seq=[]
    for u in doc['rows']:
        name=u['text'].splitlines()[2].lower()
        a=['^'+name+'$']
        items=[a[0][i:i+k] for k in (2,3,4) for i in range(len(a[0])-k+1)]
        items+=['len'+str(u['end']-u['lo'])]+['tok'+str(v)for v in u['ids'][u['lo']:u['end']]]
        seq.append([vocab0.setdefault(v,len(vocab0))for v in items])
    from scipy.sparse import csr_matrix
    m=csr_matrix((np.ones(sum(map(len,seq))),list(itertools.chain.from_iterable(seq)),np.cumsum([0]+list(map(len,seq)))),shape=(len(seq),len(vocab0)))
    return m
def kernel30(a,b,tr):
    # Each pair has adjacent A,B rows
    y=a-b
    if isinstance(y,np.ndarray):
        y=unit(y.astype(float))
        return y@y[:tr].T
    y=y.multiply(1/np.maximum(np.sqrt(np.asarray(y.multiply(y).sum(1))),1e-12)).tocsr()
    return (y@y[:tr].T).toarray()
class Prediction:
    def __init__(self,tag,doc):
        self.y=targets30(tag)
        self.n=len(self.y)
        ti=np.array(doc['train']).reshape(-1,2,2).transpose(0,2,1).reshape(-1,2)
        vi=np.array(doc['idx']).reshape(-1,2)
        self.a,self.b=np.vstack([ti,vi]).T
        self.out={}
        a=lex(doc)
        self.fit('lex',kernel30(a[self.a],a[self.b],self.n))
    def fit(self,l,K):
        self.out[l]=(K[self.n:]@np.linalg.solve(K[:self.n]+.75*np.eye(self.n),self.y)).reshape(-1,2,2,4,15)
    def layer(self,k,pool,h):
        n=self.n
        def parts(x):
            p=x[self.a];q=x[self.b]
            return kernel30(p,q,n),kernel30(p,-q,n)
        a,c=parts(pool);b,d=parts(h)
        for nm,K in [('pool',a),('last',b),('both',(a+b)/2),('cross',(a*(1+d)+b*(1+c))/4)]:
            self.fit(nm+str(k),K)
