"""Exploratory. Can a within-color pair difference predict the difference under the OTHER names?
The dot compares the correct matching with exchanging names. No group means enter the score."""
from p4748_panel import *
def evaluate(k):
    rows=read(prev/(k+'.json'))['rows'][:N]
    token=[{v['ids'][i]for i in v['N']}for v in rows]
    # use disjoint pairs per group as in the shuffle arm
    a=np.arange(0,N,2).reshape(-1,4)[:,:2].ravel()
    b=a^4
    pair=lambda p,q:np.array([rows[i]['family']==rows[j]['family']for i,j in zip(p,q)])
    assert all(rows[i]['gold']==rows[j]['gold']and rows[i]['group']==rows[j]['group'] for i,j in zip(a,b))
    clean=np.array([not ((token[i]|token[j])&(token[i+1]|token[j+1]))for i,j in zip(a,b)])
    length=np.array([len(r['N'])for r in rows])
    lenmatch=(length[a]==length[b])|(length[a+1]==length[b+1])
    eq=(length[a]==length[b])&(length[a+1]==length[b+1])
    family=pair(a,b)
    gr=dict(all=np.ones(len(a),bool),clean=clean,match=clean&lenmatch,exact=clean&eq,
           family=clean&family,matchedFamily=clean&family&lenmatch,day=clean&(np.array([rows[i]['domain']=='object'for i in a])))
    d=np.load(prior/k/'energy.npz')['changes']
    m,e,c,i,z=np.load(R/k/'pred.npy',mmap_mode='r')
    def unit(x):
        v=x.transpose(1,0,2).reshape(len(a),-1)
        return v/np.maximum(1e-9,np.linalg.norm(v,axis=1,keepdims=True))
    def diff(x,h):return unit(x[:,a+h]-x[:,b+h])
    w=d[::2]
    w1=diff(w,0);w2=diff(w,1)
    def dot(x,y):return np.einsum('ij,ij->i',x,y,dtype=float)
    stats={'actual':dot(w1,w2)}
    for label,y in [('blocked',d[1::2]),('embed',e),('common',c),('individual',i),('X',c+i),('Z',z)]:
        x1=diff(y,0);x2=diff(y,1)
        stats[label]=dot(x1,x2)
        stats[label+'_to_alt']=.5*(dot(x1,w2)+dot(x2,w1))
        stats[label+'_to_self']=.5*(dot(x1,w1)+dot(x2,w2))
    stats['read']=stats['actual']-stats['blocked']
    stats['lift']=stats['X_to_alt']-stats['embed_to_alt']
    stats['input']=stats['X_to_alt']-stats['Z_to_alt']
    def sub(mask):
        groups=np.where(mask.reshape(-1,2).any(1))[0];ng=len(groups)
        if not ng:return {'n':0}
        vals=np.stack([s for s in stats.values()],axis=1)
        raw=(vals*mask[:,None]).reshape(-1,2,vals.shape[1]).sum(1)[groups];num=mask.reshape(-1,2).sum(1)[groups]
        rng=np.random.default_rng(4748)
        bs=[]
        for _ in range(20):
            idx=rng.integers(0,ng,(100,ng))
            bs.append(raw[idx].sum(1)/num[idx].sum(1,keepdims=True))
        u=np.concatenate(bs)
        return dict(n=int(mask.sum()),groups=ng,tests=dict(zip(stats,np.stack([vals[mask].mean(0),*np.quantile(u,[.025,.975],axis=0),(vals[mask]>0).mean(0)],1).tolist())))
    res={name:sub(mask)for name,mask in gr.items()}
    np.savez(R/f'{k}_pairs.npz',a=a,b=b,**gr,**stats)
    write(R/f'{k}_pairs.json',res)
    print(k,[(name,v['n'],[round(v['tests'][q][0],4)for q in ('actual','blocked','embed_to_alt','X_to_alt','X_to_self')])for name,v in res.items()if v['n']],flush=True)
if __name__=='__main__':
    for k in MODELS:evaluate(k)
