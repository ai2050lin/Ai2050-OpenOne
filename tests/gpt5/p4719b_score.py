from p4719_score import *
from p4719b_panel import R,first,material,doc19
def verify_b(tag):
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
def score(tag):
    path=verify_b(tag)
    a=dict(np.load(path/'test.npz'));p=np.load(path/'forecast.npz')['pred']
    pairs=read(R/'pairs.json');n=len(pairs)*2
    doc=read(R/f'{tag}.json')
    gold=np.array([r['gold']for r in doc['aux']]).reshape(2,n)
    z=a['donorScores'].argmax(-1);solo=z[-2*n:].reshape(2,n)
    ask=z[:4*n:2].reshape(2,n)
    ok=((solo==gold)&(ask==gold))
    strict=ok.all(0).reshape(-1,2).all(1)
    keep=np.array([s['family']!='Rosaceae'for p0 in pairs for s in p0])

    d=response(a['plant'])-response(a['common'][0])[:,:,None,None]
    out=dict(solo=(solo==gold).sum(1).tolist(),ask=(ask==gold).sum(1).tolist(),strict=int(strict.sum()),byname=ok.sum(1).tolist(),
        match=alignment(d,keep),routes={},angle={},pred={},sample={},status="prospective")
    with np.load(p17/'cross'/tag[0]/'frame0.npz')as oldz:
        y=response(oldz['V'])-response(oldz['common'])[:,:,:,None]
    mu=y.mean((0,2,3))[None,:,None,:];gain=norm(y).mean((0,2,3))[None,:,None]
    for j,typ in enumerate(['latin','alias']):
        out['pred'][typ]=prediction(d[:,:,j],p[:,:,:,j*n:(j+1)*n],gain,mu)
    rv=a['donorV'].astype(float).transpose(1,0,2).reshape(2,n,-1)
    rv-=rv.mean(1,keepdims=True)
    out['offsetPair']=(cos(rv[0],rv[1])-cos(rv[0],rv[1,np.arange(n)^1])).reshape(-1,2).mean(1).tolist()

    write(R/f'{tag}_score.json',out)
    orig=verify(tag);a0=dict(np.load(orig/'test.npz'));d0=response(a0['plant'])-response(a0['common'][0])[:,:,None,None]
    p0=np.load(path/'repaired.npz')['pred']
    n=d0.shape[3]
    rep={typ:prediction(d0[:,:,j],p0[:,:,:,j*n:(j+1)*n],gain,mu)for j,typ in enumerate(['latin','alias'])}
    write(R/f'{tag}_retrospective.json',dict(pred=rep,status='post hoc only'))
    print(tag,out['strict'],out['match']['diff'],out['pred']['alias']['h14'])
if __name__=='__main__':
    check_write(R,1<<27)
    for tag in sys.argv[1:]or MODELS:score(tag)
