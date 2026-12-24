"""Descriptive error identities only. Do not fit a new actuator on held responses."""
from p4598_score import *
def geometry(tag):
    dr,rr,c,aliases,a,h,u,v,w,fam,gold,z=read98(tag)
    X=center(z['cross40']).transpose(2,1,0,3,4)
    g=Family(fam[a])
    def diag(delta,target,dot):
        d,r,c=[g.C@dot(x,y)for x,y in [(delta,delta),(target,target),(delta,target)]]
        def f(d,r,c):
            return dict(relativeNorm=np.sqrt(d/r),cos=c/np.sqrt(d*r),aligned=2*c/r,cost=d/r,gain=(2*c-d)/r)
        mid=f(d.mean(),r.mean(),c.mean());boot=f(g.T@d,g.T@r,g.T@c)
        return {k:[float(y),*np.quantile(boot[k],[.025,.975]).tolist()]for k,y in mid.items()}
    t0=X[:,0]-X[:,1]
    def dot(x,y):return (x*y).reshape(len(x),-1).mean(1)
    answer={}
    for name in ['actual','reverse',*methods]:
        z0=X[:,arms98.index(name)]-X[:,1]
        answer[name]=diag(z0,t0,dot)
    pred=np.load(D/'pred.npz');Y=raw(dr,20)@np.load(D97/'grad1/local/basis.npz')['active'][:,:64]
    x,y,starts,L=parts(rr,a,h)
    def ip0(v,q):return np.add.reduceat((v*q).mean(1),starts[:-1])/L
    def diff(v):return v[x].astype(float)-v[y].astype(float)
    state={k:diag(diff(pred[k]),diff(Y),ip0)for k in methods}
    check0=jsonread(D/'result.json')
    for s in methods:
        need(abs(state[s]['gain'][0]-check0['coeff']['methods'][s]['gain'][0])<1e-7 and abs(answer[s]['gain'][0]-check0['main']['methods'][s]['gain'][0])<1e-8,'algebra')
    # Cross-name decomposition by same-genus match and equal lengths, no re-selection.
    aux={}
    source=center(z['nat40'])[:,u].transpose(1,0,2);als=center(z['alias40']).transpose(2,1,0,3)
    gen=np.array([v['genus']for v in aliases]);equal=np.array([v['equal']for v in aliases])
    for tag,mask in [('other',~gen),('equalOther',~gen&equal),('shiftOther',~gen&~equal)]:
        g0=Family(fam[u[mask]])
        e=[mse(als[mask,j]-source[mask])for j in range(3)]
        aux[tag]=dict(n=int(mask.sum()),families=g0.n,partial=reg(g0,e[1],e[0]),full=reg(g0,e[2],e[0]))
    save(D/'geometry.json',dict(state=state,output=answer,aliases=aux))
    print(answersummary(answer),aux)
def answersummary(answer):
    return {k:np.round([v['cos'][0],v['aligned'][0],v['cost'][0],v['gain'][0]],4).tolist()for k,v in answer.items()}
if __name__=='__main__':geometry('test1')
