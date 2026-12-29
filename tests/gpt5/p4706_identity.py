from p4706_score import *
def controls(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    z=targets(dict(np.load(root/'test.npz')))
    pred=predict(dict(np.load(root/'pred.npz')))
    rng=np.random.default_rng(47060)
    ix=np.arange(32)
    perms=np.vstack([np.stack((rng.permutation(ix[::2]),rng.permutation(ix[1::2])),axis=1).flatten()for _ in range(4000)])
    def residual(x):
        x=x.reshape(16,2,-1)
        return (x-x.mean(0)).reshape(32,-1)
    def perm(y,x):
        a,b=residual(y),residual(x)
        m=(a@b.T)/(np.linalg.norm(a)*np.linalg.norm(b))
        ref=m.trace();null=m[ix,perms].sum(1)
        return dict(cos=float(ref),p=(int((null>=ref-1e-13).sum())+1)/4001,
              centeredR=float(1-np.sum((a-b)**2)/np.sum(a*a)))
    permuted={}
    for key in ['J','u','a','b','g','r','d','rebuild']:
        permuted[key]={k:perm(z['J'if key=='rebuild'else key],pred[k][key]) for k in ['h0','h8','h14']}
    sign=np.array([1 if r['chosen']else -1 for r in doc['rows']])[:,None]
    stable={}
    for key in ['J','d']:
        x=(z[key]*sign).reshape(32,4,4,11)
        others=(x.sum((1,2),keepdims=True)-x.sum(2,keepdims=True))/12
        others=np.broadcast_to(others,x.shape)
        wrong=(x.reshape(16,2,4,4,11).sum(0,keepdims=True)-x.reshape(16,2,4,4,11)).reshape(x.shape)/15
        stable[key]=dict(same=cos(x,others),wrong=cos(x,wrong))
    def ids(a):return [tuple(row['ids'][row[j]:row[j]+2])for row in a for j in ('lo','reflo')]
    seen=set(ids(doc['train']));test=set(ids(doc['rows']))
    assert len(test)==len(seen)==64 and not test&seen
    pieces={p for a in seen for p in a}
    counts=np.bincount([sum(p in pieces for p in a)for a in test],minlength=3)
    out=dict(permutation=permuted,stable=stable,overlap=counts.tolist())
    write(R/f'{tag}_identity.json',out)
    print(tag,counts,stable)
    for key,a in permuted.items():print(key,[(round(x['cos'],3),round(x['p'],4),round(x['centeredR'],3))for x in a.values()])
    return out
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:controls(tag)
