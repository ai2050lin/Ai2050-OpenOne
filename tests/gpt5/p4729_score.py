"""Use four-plant groups throughout. y axes are group,plant,form,question,reference,axis,word."""
from p4729_model import *
gs=read(R/'groups.json');N=len(gs);fresh=np.array(read(R/'fresh.json'))
def boot(mask):
    n=mask.sum()
    b=np.zeros((20001,N))
    b[0,mask]=1
    b[1:,mask]=np.random.default_rng(4729).multinomial(n,np.full(n,1/n),20000)
    return b
allw=boot(np.ones(N,bool));new=boot(fresh)
def ci(v):
    return [float(v[0]),*np.quantile(v[1:],[1/120,119/120]).tolist()]
def ss(x):return (x*x).reshape(N,-1).sum(1)
def ratio(a,b,wt=allw):return ci((wt@a)/(wt@b))
def rec(y,z,wt=allw):return ratio(ss(y)-ss(y-z),ss(y),wt)
def split(y,z,w):
    out={k:rec(y,z[k],w) for k in z}
    out['advE']=ratio(ss(y-z['fake'])-ss(y-z['proj']),ss(y),w)
    out['advR']=ratio(ss(y-z['rest'])-ss(y-z['left']),ss(y),w)
    out['nonlinear']=ratio(ss(y-z['proj']-z['rest']),ss(y),w)
    out['energyR']=ratio(ss(z['rest']),ss(y),w)
    return out
def estimate(tag):
    d=R/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert sha(d/'forecast.npy')==read(d/'forecast_hash.json')['sha']
    frozen=np.load(R/f'{tag}_W.npz')
    src=np.load(d/'source.npz');L=float(src['L'])
    true=src['Y'].reshape(N,4,4,30)
    pred=np.load(d/'forecast.npy').reshape(-1,N,4,4,30)
    assert np.isfinite(pred).all()
    err=np.array([ss(true-y)for y in pred])
    zero=ss(true);mu=ss(true-frozen['train'].mean(0))
    forecast_results={}
    for label,w in [('new',new),('all',allw)]:
        mat=w@err.T
        denom=w@zero
        curve=1-mat/denom[:,None]
        out=dict(curve=[ci(x) for x in curve.T],
                 vs_mean=ci(1-mat[:,14]/(w@mu)),vs_h0=ci(1-mat[:,14]/mat[:,0]),
                 axes=[rec(true[:,:,i],pred[14,:,:,i],w)for i in range(4)])
        forecast_results[label]=out
    keys=read(d/'arms.json')
    tr=np.load(d/'trace.npy')
    def odd(k):return center(((tr[-1,keys.index(k+'+')].astype(float)-tr[-1,keys.index(k+'-')])*.5/L)[:,words]).reshape(N,4,2,2,15)
    def cell(j,typ):
        y=np.stack([odd(f'{j}{i}{k}'+typ) for i in range(2)for k in range(4)],-2)
        return y.reshape(N,4,2,2,2,4,15)
    F=cell(0,'full')
    parts={t:cell(0,t)for t in ['proj','rest','fake','left']}
    out=dict(energy=float(src['alpha'].mean()),main=split(F,parts,allw),new=split(F,parts,new))
    for k,fn in [('color',lambda a:center(a[:,:,:,0,...,:11])),('season',lambda a:center(a[:,:,:,1,...,11:])),('scientific',lambda a:a[:,:,0]),('alias',lambda a:a[:,:,1])]:
        out[k]=split(fn(F),{t:fn(v) for t,v in parts.items()},allw)
    def expand(y):
        v=y.reshape(N,4,4,2,15)
        v=np.stack([v[:,[0,0,1,1]],v[:,[2,3,3,2]]],2)
        return v.transpose(0,1,4,2,3,5)[:,:,None]*np.array([1,-1,1,-1])[None,:,None,None,None,None,None]
    wt={}
    for lab,mat in [('true',true),('hs0',pred[0]),('hs8',pred[8]),('hs14',pred[14]),('late',pred[-1])]:
        v=expand(mat)
        wt[lab]=[rec(F,v),rec(F,v,new),rec(parts['proj'],v)]
    for j in [0,4]:
        y=np.stack([odd('fixed'+str(k))for k in range(j,j+4)],-2)
        v=(frozen['fixed'][j:j+4]@frozen['W']/L).reshape(4,2,15).transpose(1,0,2)
        wt['fixed'+str(j)]=rec(y,v)
    # Walsh contrasts of the eight cells, treating matched plant responses as repeated measures.
    def cube(j,i,k):return (cell(j,'half' if k else 'full')*(2 if k else 1))[:,:,:,:,i]
    table=np.stack([cube(*ix)for ix in itertools.product(range(2),repeat=3)],0)
    had=np.array([[(-1)**((a&b).bit_count())for a in range(8)]for b in range(8)])
    u=(had@table.reshape(8,-1)/8).reshape(table.shape)
    assert abs(np.square(u).sum()-np.square(table).sum()/8)<1e-6
    energy=np.array([ss(v)for v in u]);tot=energy[1:].sum(0)
    factorial={label:ratio(v,tot) for label,v in zip(['dose','dir','dir*dose','mid','mid*dose','mid*dir','all'],energy[1:])}
    factorial['varying']=ratio(tot,tot+energy[0])
    # Decompose shared output vs actual recipient differences, identical oriented direction across two sides.
    aligned=F*np.array([1,-1,1,-1])[None,:,None,None,None,None,None]
    delt=aligned-aligned[:,:,::-1]
    swap=np.stack([aligned[:,[1,0,3,2]][:,:,:,:,0],aligned[:,[3,2,1,0]][:,:,:,:,1]],4)
    gap=aligned-swap
    specific=dict(alias=ratio(ss(delt*.5),ss(F)),side=ratio(ss(gap*.5),ss(F)),
        namediff=rec(gap[:,:,0,: ,0],gap[:,:,1,:,0]))
    base=np.load(d/'base.npy').reshape(N,4,2,2,-1)
    gold=np.array([[vocab.index(x['gold'])for x in g]for g in gs])
    hit=base[:,:,:,0,:11].argmax(-1)==gold[:,:,None]
    np.save(d/'correct.npy',hit)
    out2=dict(predict=forecast_results,physical=out,readout=wt,factor=factorial,recipient=specific,
              n_correct=hit.sum((0,1)).tolist(),both=int(hit.all(-1).sum()))
    write(d/'stats.json',out2)
    print(tag,'hs0/8/14/end',*[round(out2['predict']['new']['curve'][k][0],4)for k in [0,8,14,-1]],'rec',*[round(a[0],4)for a in out['main'].values()])
    return out2
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:estimate(tag)
