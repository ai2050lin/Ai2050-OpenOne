"""Independent checks of angular contrasts, physical logits, forecasts and causal comparisons."""
from p4746_score import *
def du(v):
    a=v.astype('float64')
    idx=np.arange(len(a))
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return (unit(a-a[idx^2])*(unit(a[idx^1]-a[idx^7])-unit(a[idx^5]-a[idx^7]))).sum(1)
def residual(a):
    return (a-a.reshape(-1,4,2,a.shape[-1]).mean(1).repeat(4,axis=0).reshape(a.shape))
def verify(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows'];w,nwin=doc['windows']
    e=np.load(d/'early.npz');m=np.load(d/'metrics.npz');a=np.load(d/'cut.npz');l=np.load(d/'live.npz');s=np.load(d/'main.npz')
    errors=read(d/'audit.json')
    def cmp(name,x,y):
        v=float(np.max(abs(x-y)));assert np.isfinite(v)and v<.01,(name,v)
        errors[name]=max(v,errors.get(name,0))
    c=s['logits'].astype(float);t=s['tokens'];v=s['values'];y=m['labels'];cost=m['costs']
    for p,q in [(0,11),(11,15)]:
        rowsel=np.where((y>=p)&(y<q))[0]
        z=c[:,rowsel,p:q];i,j=np.triu_indices(q-p,1);z=z[:,:,i]-z[:,:,j]
        cmp('pairs',cost[:,rowsel],np.mean((z-z[0])**2,2))
    for j,col in enumerate(doc['cols']):
        same=t==col[0]
        if same.any():cmp('top2',v[same],np.broadcast_to(c[:,:,j,None],v.shape)[same])
    cmp('restore',c[0],c[3])
    for b in [0,8]:
        cmp('U',du(e['h'+str(b)][0]),m['embed' if b==0 else 'natural8'][:,0])
    for j,arm in enumerate(a['interventions']):
        if j in [0,1,2,3,4,5]:cmp('armU',du(arm),m['arm'+str(j)][:,0])
    z=l['stages'];blocks=l['blocks'];delta=l['delta']
    for j,x in zip(blocks,delta):
        k=j-int(min(blocks))
        if k>0:cmp('delta',residual(z[k]-z[k-1]),x)
    cmp('native',z[-6],a['native'])
    del z
    # Reconstruct all three forecasts on two rows per fold incl. held-out season, CPU only.
    old=read(old45/f'{tag}.json')['rows'][:491*8];o=len(old)
    he=np.load(old45/tag/'early.npz');tr=np.load(old45/tag/'track.npz')['late']
    Y=np.stack([residual(tr[j-13,:o]-tr[j-14,:o]) for j in w])
    del tr
    idx=[];train=[]
    for f in range(4):
        test=np.array([r['group']%4==f for r in rows]);vv=np.flatnonzero(test)
        idx.extend([vv[0],vv[-1]])
        names={rows[j]['name'].casefold() for j in vv}
        use=np.array([r['name'].casefold()not in names for r in old]).reshape(-1,8).all(1).repeat(8)
        assert np.array_equal(use,e['masks'][f])and np.array_equal(test,e['folds'][f])
        train.append(np.flatnonzero(use))
    gram=0;count=0
    for depth in ['0','8','14']:
        source=he['h'+depth];dest=e['h'+depth]
        for q in [0] if depth=='0' else [0,2]:
            x=np.concatenate([residual(source[q,:o]),residual(dest[q])[idx]])
            x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
            gram=gram+x@x[:o].T;count+=1
        pred=e['p'+depth]
        for f,b in enumerate(train):
            K=gram[np.ix_(b,b)].astype(float)/count
            K.flat[::len(b)+1]+=.6
            dual=np.linalg.solve(K,gram[o+2*f:o+2*f+2,b].T.astype(float)/count)
            anew=dual.T@Y[:,b].astype(float)
            cmp('p'+depth,anew,pred[:,idx[2*f:2*f+2]])
    write(R/f'{tag}_verify.json',errors)
    print(tag,errors,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verify(tag)
