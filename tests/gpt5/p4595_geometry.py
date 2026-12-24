"""Secondary conditional predictions. Only clean diagonal scores can enter."""
from p4595_score import *
layers=(26,32,40)
def fit():
    tr=validate95('dev1')
    rr,cc=read95('dev')
    j=np.array([i for i,v in enumerate(cc) if v['kind']=='color'])
    g=Family(np.array([rr[cc[i]['a']]['family']for i in j]))
    weights=g.C.mean(0);data=np.load(tr/'trace.npz')
    params={}
    for l in layers:
        y=center(data[f'y{l}'][j])
        a,b=y[:,0],y[:,3]
        da=b-a;dm=(y[:,1]-a+b-y[:,2])*.5
        w=float(g.avg((dm*da).mean(1))/g.avg(mse(da)))
        bias=weights@(-inter(y)*.5)
        params[str(l)]=dict(w=w,bias=bias.tolist())
    return params
def forecast(y,w):
    a,b=y[:,0],y[:,3]
    vec=((1-w)*np.array(q95[:9])+w*np.array(m95[:9]))
    return a[:,None]+vec[None,:,None]*(b-a)[:,None]
def freeze():
    need(not (D/'conditional.json').exists(),'prior')
    p=fit()
    print([round(s['w'],5)for s in p.values()])
    save(D/'conditional.json',dict(model=p,stamp=clock(),code=sha(Path(__file__)),plan=sha(D/'geometry-plan.md')))
def measure(y,g,param):
    w=param['w'];pred=forecast(y,w)
    target=y[:,1:3]
    def loss(u):return mse(u[:,1:3]-target)
    e=target-pred[:,1:3]
    f=e.mean(1);r=e-f[:,None]
    direction=norm(y[:,3]-y[:,0])
    u=(e*direction[:,None]).sum(-1,keepdims=True)*direction[:,None]
    err=mse(e);pwr=g.avg(err)
    need(abs(pwr-g.avg(mse(f))-g.avg(mse(r)))<1e-8,'energy')
    raw={name:forecast(y,z)for name,z in [('q',0),('m',1),('mean',.5)]}
    out=dict(w=w,diag=g.avg(mse(y[:,3]-y[:,0])),mse=pwr,
      baselines={name:[g.avg(loss(v)),g.compare(err,loss(v))['gain']] for name,v in raw.items()},
      commonBiasMSE=g.avg(mse(e-np.array(param['bias']))),
      off=g.ci(mse(e-u)),offFraction=g.avg(mse(e-u))/pwr,symmetricFraction=g.avg(mse(f))/pwr,
      doseMSE=g.avg(mse(pred[:,4:9]-y[:,4:9])),
      sameTop=g.avg((pred[:,1:3].argmax(-1)==target.argmax(-1)).mean(1)),
      bothTop=g.avg((pred[:,1:3].argmax(-1)==target.argmax(-1)).all(1)),
      midpointVsCorners=g.avg(mse(y[:,8]-y[:,:4].mean(1))))
    return out
def score():
    frozen=jsonread(D/'conditional.json');check(Path(__file__),frozen['code']);check(D/'geometry-plan.md',frozen['plan'])
    need(frozen['stamp']<jsonread(D/'test1/local/index.json')['end'],'time')
    rows,cc,a,b0,k,f,fr,z,p=read()
    out={}
    for name,mask0 in [('main',(k=='color')&(fr==1)),('random',(k=='random')&(fr==1)),('common',(k=='color')&(fr==0))]:
        g=Family(f[mask0]);out[name]={}
        for l in layers:
            y=center(z[f'y{l}'][mask0])
            out[name][str(l)]=measure(y,g,frozen['model'][str(l)])
    save(D/'conditional-score.json',out)
if __name__=='__main__':
    if sys.argv[-1]=='freeze':freeze()
    else:score()
