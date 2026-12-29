"""Post hoc change the h8 name of the target or of its three references independently.
All scores here are against the actual centered and raw window change; no new model injections."""
from p4747_predict import *
def test(tag):
    d=R/tag
    s1=np.load(old45/tag/'early.npz');s2=np.load(prev/tag/'early.npz')
    track=np.load(old45/tag/'track.npz')['late'];o=491*8
    y=np.stack([track[j-13,:o]-track[j-14,:o]for j in windows[tag][0]])
    a=y.reshape(len(y),-1,4,2,y.shape[-1]);y=(a-a.mean(2,keepdims=True)).reshape(y.shape)
    del a,track
    x,z,_=np.load(prev/tag/'history.npz')['trace'][-1,:,:N].copy()
    def cent(u):
        s=u.reshape(-1,4,2,u.shape[-1]);return (s-s.mean(1,keepdims=True)).reshape(u.shape)
    def nr(v):return v/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))
    a=s1['h8'];u=unit(a[0,:o]);G=u@u.T
    for v in [s1['h0'][0,:o],a[2,:o]]:
        k=unit(v);G+=k@k.T
    G/=3
    A=cent(x);B=cent(z)
    own=A+.75*(z-x)
    donors=B-.75*(z-x)
    cross=(nr(A)-nr(np.stack([own,donors,B])))@u.T/3
    pp=np.zeros((3,len(y),N,y.shape[-1]),dtype=np.float32)
    for mask,val in zip(s2['masks'],s2['folds'][:,:N]):
        q=cross[:,val][:,:,mask].reshape(-1,mask.sum())
        h=G[mask][:,mask].astype(float);h.flat[::len(h)+1]+=.6
        weights=np.linalg.solve(h,q.T.astype(float)).T.astype('float32')
        for j in range(len(y)):
            pp[:,j][:,val]=(weights@y[j,mask]).reshape(3,-1,y.shape[-1])
    pred=np.load(d/'pred.npy',mmap_mode='r')
    audit=float(np.max(abs(pp[2]-(pred[0]-pred[1]))))
    assert audit<.001,audit
    r=np.load(d/'energy.npz')
    def diff(name):
        v=r[name];return v[::2]-v[1::2]
    raw=diff('changes');goal=diff('delta')
    own,donors,both=pp
    def ips(a,b):return np.einsum('ijk,ijk->j',a,b,dtype=float)
    masks={'all':np.ones(N,bool),'single':np.array([len(x['N'])==1 for x in read(prev/f'{tag}.json')['rows'][:N]])}
    masks['multi']=~masks['single']
    series={}
    for i,t in [('centered',goal),('raw',raw)]:
        a=ips(t,t)
        for k,w in [('self',own),('others',donors),('joint',both),('interaction',both-own-donors)]:
            b=ips(w,w);c=ips(t,w)
            for key,f in masks.items():
                A,B,C=a[f].sum(),b[f].sum(),c[f].sum()
                series[i+'_'+k+'_'+key]=dict(n=int(f.sum()),normRMS=float(np.sqrt(B/f.sum())),gain=C/A,relative=1-(A+B-2*C)/A,cos=C/np.sqrt(A*B))
    write(R/f'{tag}_refs.json',dict(replay=audit,tests=series))
    print(tag,[round(series['centered_'+n+'_all']['relative'],4)for n in ('self','others','joint')],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:test(tag)
