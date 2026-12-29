"""Evidence about names, matched by genus and catalogue colour, clustered by genus."""
from p4720_panel import *
from functools import lru_cache
meta=read(R/'roster.json');plants=meta['plants'];edges=meta['edges']
ids=[p['obj']for p in plants];D=len(ids)
g=np.array([p['genus']for p in plants]);u,v=np.array([[ids.index(i)for i in e['ab']]for e in edges]).T
gold=np.array([p['gold'][0]for p in plants])
def hit(a):
    z=a['behavior'].argmax(-1)
    solo=z[4*D:].reshape(2,D);ask=z[:4*D:2].reshape(2,D)
    return np.stack([solo,ask])
def select(flag):
    f=np.flatnonzero(flag);out=[];used=set()
    for i in sorted(f,key=lambda i:(not edges[i]['clean'],sum(edges[i]['gap']),not edges[i]['balanced'],i)):
        if u[i]in used or v[i]in used:continue
        used.update([u[i],v[i]]);out.append(i)
    return np.array(out,dtype=int)
def behavior(a):
    seen=hit(a);strong=(seen==gold).all((0,1));flag=strong[u]&strong[v]
    rows=select(flag)
    cnt=collections.Counter(map(int,gold))
    return dict(stable=int(strong.sum()),edges=int(flag.sum()),genus=len(set(g[u[flag]])),independent=len(rows),
        equal=int(sum(edges[i]['gap'][1]==0 for i in rows)),clean=int(sum(edges[i]['clean'] for i in rows)),ids=rows.tolist(),
        chanceConstant=max(cnt.values()),wins=(seen==gold).sum(2).tolist(),byColor={colors[y]:[int(((gold==y)&strong).sum()),count]for y,count in cnt.items()})
@lru_cache(None)
def boot(n,seed=0):
    r=np.random.default_rng(4720+seed)
    return np.vstack([np.ones(n),r.multinomial(n,[1./n]*n,size=4000)])/n
def ci(z):
    assert np.isfinite(z).all()
    return np.r_[z[0],np.quantile(z[1:],[.025/3,1-.025/3])].tolist()
def group(x,gen):
    return np.stack([x[:,gen==i].mean(1) for i in np.unique(gen)],axis=1)
def joint(x):
    return np.einsum('ij,ij->i',boot(len(x))@x,boot(x.shape[1],117))
def cos(x,y):
    return (x*y).sum(-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1.e-20)
def relation(y):
    # per receiver, order, naming, donor, response
    a,b=y[:,:,0],y[:,:,1]
    true=.5*(cos(a[:,:,u],b[:,:,u])+cos(a[:,:,v],b[:,:,v]))
    wrong=.5*(cos(a[:,:,u],b[:,:,v])+cos(a[:,:,v],b[:,:,u]))
    delta=cos(a[:,:,u]-a[:,:,v],b[:,:,u]-b[:,:,v])
    return np.stack([true,wrong,true-wrong,delta],-1).mean(1)
def masks(a):
    ok=(hit(a)==gold).all((0,1))
    yes=np.ones(len(u),bool)
    ind=np.zeros_like(yes);ind[select(yes)]=True
    d=dict(all=yes,strict=ok[u]&ok[v],disjoint=ind,common=np.array([plants[i]['type']=='common'for i in u]))
    d.update({key:np.array([e[key]for e in edges])for key in ['clean','balanced','prior']})
    d['new']=~d['prior'];d['equal']=np.array([e['gap'][1]==0 for e in edges])
    d['tight']=d['equal']&d['balanced']&d['clean']&d['new']
    return d
def summarize(z,mask):
    if not mask.any():return dict(pairs=0)
    keys=g[u[mask]]
    vals={k:ci(joint(group(z[:,mask,i],keys)))for i,k in enumerate(['true','wrong','adv','contrast'])}
    return dict(pairs=int(mask.sum()),genus=len(set(keys)),independent=len(select(mask)),**vals)
if __name__=='__main__':
    both=[]
    for tag in MODELS:
        path=R/'basis'/tag[0]
        if not (path/'done.json').exists():continue
        a=np.load(path/'test.npz');print(tag,behavior(a));both.append((hit(a)==gold).all((0,1)))
    if both:
        ok=np.stack(both).all(0)
        print('overlap',ok.sum(),(ok[u]&ok[v]).sum(),select(ok[u]&ok[v]))
