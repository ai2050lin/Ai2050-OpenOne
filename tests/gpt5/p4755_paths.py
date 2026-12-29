"""Post-hoc oriented check on an identical 109-token vocabulary per model. No new selection."""
from p4755_score import *
def paths(k):
    y=np.load(R/k/'output.npz')['logits'].astype(float)[:,:E]
    y-=y.mean(-1,keepdims=True)
    z=y-y[:1]
    def dot(a,b):return (a*b).sum(-1)
    def norm(a):return np.linalg.norm(a,axis=-1)
    def piece(ref,change):
        # A negative dot only certifies opposition. Squared norm changes include quadratic cost.
        scale=dot(ref,ref)
        return dict(dot=ci(dot(ref,change)),cost=ci(dot(change,change)),
            saved=ci(scale-dot(ref+change,ref+change)),
            opposed=int((dot(ref,change)<0).sum()),improved=int((norm(ref+change)<norm(ref)).sum()),
            ratio=float((dot(ref,change).sum()/scale.sum())))
    fixed=z[7];att=z[6]-fixed;mlp=z[5]-fixed;interaction=z[3]-z[5]-z[6]+fixed
    assert abs(fixed+att+mlp+interaction-z[3]).max()<1e-8
    res=dict(columns=y.shape[-1],attWithMLP=piece(z[5],z[3]-z[5]),mlpWithAtt=piece(z[6],z[3]-z[6]),
         attOnly=piece(fixed,att),mlpOnly=piece(fixed,mlp),joint=piece(fixed,z[3]-fixed),
         repair=piece(z[3],z[15]-z[3]),clampInteraction=ci(norm(interaction)),headInteraction=ci(norm(z[3]-z[1]-z[2])),
         loss=ci(norm(z[3])))
    doc=read(R/(k+'.json'));mapping={v[0]:i for i,v in enumerate(doc['cols'])}
    m=np.arange(E)
    fst=lambda j:np.array([mapping[doc['rows'][i+j]['suffix'][0]] for i in m])
    a,b=fst(0),fst(N)
    h=(y[:,m,a]-y[:,m,b])*(1-2*(m%2))
    res.update(equalFirst=int((a==b).sum()),tokenRole=ci(h[0]),attRole=ci(h[3]-h[5]),
        mlpRole=ci(h[3]-h[6]),repairRole=ci(h[15]-h[3]),lossRole=ci(h[0]-h[3]))
    write(R/(k+'_paths.json'),res)
    print(k,[(h,res[h]['saved'],res[h]['opposed'])for h in ('attWithMLP','mlpWithAtt')],res['attRole'])
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:paths(k)
