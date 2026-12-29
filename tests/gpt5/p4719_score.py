"""Receiver-wise paired bootstrap for the balanced crossed design."""
from p4719_panel import *
from functools import lru_cache
from p4719_predict import response,methods
@lru_cache(None)
def W(n=N):
    rng=np.random.default_rng(4719);w=np.ones((4001,n));w[1:]=0
    np.add.at(w[1:],(np.arange(4000)[:,None],rng.integers(n,size=(4000,n))),1)
    return w
def ci(x):
    assert np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025/3,1-.025/3]).tolist()]
def sq(x):
    a=x.reshape(N,-1)
    return W()@(a*a).sum(1)
def dc(x):
    v=x-x.mean(2,keepdims=True)
    return v-v.mean(0)
def energy(x):
    a=(x-x.mean(2,keepdims=True)).reshape(N,-1)
    g=a@a.T;w=W()
    return w@g.diagonal()-((w@g)*w).sum(1)/N
def cosine(a,b):
    return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
def verify(tag):
    old.verify(R/'seal.json')
    path=R/'cross'/tag[0]
    assert read(path/'plan.json')['seal']==sha(R/'seal.json')
    for manifest in ['done.json','forecast.json']:
        for k,h in read(path/manifest).items():assert sha(path/k)==h
    assert max(read(path/'audit.json').values())<.005
    return path
def norm(a):return np.linalg.norm(a,axis=-1)
def cos(a,b):
    return (a*b).sum(-1)/np.maximum(norm(a)*norm(b),1.e-20)
def avg(x):return W()@x.reshape(N,-1).mean(1)/N
def swt(a,idx):
    data={}
    for j,name in enumerate(['K','V','Q','reverse','noise','small']):
        d=a[j];z=a[idx]
        r=dict(error=ci(np.sqrt(sq(d-z)/sq(z))),gain=ci(np.sqrt(sq(d)/sq(z))),direction=ci(avg(cos(d,z))))
        if j==5:r['double']=ci(np.sqrt(sq(2*d-z)/sq(z)))
        data[name]=r
    return data
def weights(n):
    return np.repeat(W(n//2),2,axis=1)/n
def joint(a,v=None):
    # receivers x order x donors; paired sampling of both axes
    w=W()/N
    if v is None:v=weights(a.shape[2])
    return ((w@a.mean(1))*v).sum(1)
def crossE(x):
    # double-centering is recalculated in every bootstrap draw
    a=x.transpose(0,2,1,3).reshape(N,x.shape[2],-1)
    w=W()/N;v=weights(a.shape[1])
    h=((w@(a*a).sum(2))*v).sum(1)
    for b in a.transpose(2,0,1):
        u=w@b;t=v@b.T
        h-=((u*u)*v).sum(1)+((t*t)*w).sum(1)-(u*v).sum(1)**2
    return h/2
def alignment(x,keep):
    a,b=x[:,:,0],x[:,:,1]
    w=weights(b.shape[2]);v=w*keep;v=v/np.maximum(v.sum(1,keepdims=True),1.e-10)
    ids=np.arange(len(keep))^1
    y=cos(a,b);z=(cos(a,b[:,:,ids])+cos(b,a[:,:,ids]))*.5
    return dict(true=ci(joint(y)),wrong=ci(joint(z)),diff=ci(joint(y-z)),other=ci(joint(y-z,v)),
        familyPair=(y-z).mean((0,1)).reshape(-1,2).mean(1).tolist())
def prediction(y,p,base,base_vec):
    vals={};result={}
    den=joint((norm(y)-base)**2)
    for k,v in zip(methods,p):
        vals[k]=dict(direction=joint(cos(v,y)),strength=1-joint((norm(y)-norm(v))**2)/den)
    vals['mean']=dict(direction=joint(cos(y,base_vec)),strength=den*0)
    for m in ['direction','strength']:
        obs=vals['h14'][m]
        diff={k:ci(obs-t[m])for k,t in vals.items()if k not in ['h14','h8']}
        result[m+'Pass']=bool(min([ci(obs)[1]]+[v[1] for v in diff.values()])>0)
        result[m+'Adv']=diff
    result.update({k:{j:ci(z)for j,z in v.items()}for k,v in vals.items()})
    h=p[methods.index('h14')]
    result.update(interaction=ci(1-crossE(y-h)/crossE(y)),actual=float(norm(y).mean()),predicted=float(norm(h).mean()),vector=ci(1-joint(norm(h-y)**2)/joint(norm(y)**2)))
    return result
def score(tag):
    path=verify(tag)
    a=dict(np.load(path/'test.npz'));p=np.load(path/'forecast.npz')['pred']
    pairs=read(R/'pairs.json');n=len(pairs)*2
    doc=read(R/f'{tag}.json')
    gold=np.array([r['gold']for r in doc['aux']]).reshape(2,n)
    z=a['donorScores'].argmax(-1);solo=z[-2*n:].reshape(2,n)
    ask=z[:4*n:2].reshape(2,n)
    ok=((solo==gold)&(ask==gold))
    strict=ok.all(0).reshape(-1,2).all(1)
    keep=np.array([s['family']!='Rosaceae'for p0 in pairs for s in p0])
    g=response(a['grid'])-response(a['common'])[None,None,:,:,:,None]
    d=response(a['plant'])-response(a['common'][0])[:,:,None,None]
    out=dict(solo=(solo==gold).sum(1).tolist(),ask=(ask==gold).sum(1).tolist(),strict=int(strict.sum()),byname=ok.sum(1).tolist(),
        match=alignment(d,keep),routes={},angle={},pred={},sample={},power=float(a['total']))
    with np.load(p17/'cross'/tag[0]/'frame0.npz')as oldz:
        y=response(oldz['V'])-response(oldz['common'])[:,:,:,None]
    mu=y.mean((0,2,3))[None,:,None,:];gain=norm(y).mean((0,2,3))[None,:,None]
    for j,typ in enumerate(['latin','alias']):
        out['pred'][typ]=prediction(d[:,:,j],p[:,:,:,j*n:(j+1)*n],gain,mu)
    rv=a['donorV'].astype(float).transpose(1,0,2).reshape(2,n,-1)
    rv-=rv.mean(1,keepdims=True)
    out['offsetPair']=(cos(rv[0],rv[1])-cos(rv[0],rv[1,np.arange(n)^1])).reshape(-1,2).mean(1).tolist()
    for r,route in enumerate(['K','V','Q']):
        out['routes'][route]=[swt(g[r,:,j],r)for j in range(3)]
        out['angle'][route]=[]
        for i in range(4):
            h=a['depth'][:,r,i].astype(float)
            angles=[]
            for j,(l,b)in enumerate([(0,1),(1,2),(0,2)]):
                c=h[:,j+3]/np.maximum(np.sqrt(h[:,l]*h[:,b]),1.e-20)
                assert np.abs(c).max()<=1.0001
                angles.append(dict(depth=[ci(avg(v.T))for v in c],output=ci(avg(cos(g[r,i,l],g[r,i,b])))))
            out['angle'][route].append(angles)
    out['sample']=dict(scores=a['grid'][1,:,0,0,0,0].tolist(),common=a['common'][0,0,0].tolist(),alias=d[0,0,:,:2].tolist(),forecast=p[3,0,0,n:n+2].tolist())
    write(R/f'{tag}_score.json',out)
    print(tag,out['strict'],out['match']['diff'],out['pred']['alias']['h14'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:score(tag)
