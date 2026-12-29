"""Registered within-identity contrasts, reweight by quartet rather than by token or colour."""
from p4698_predict import *
from p4694_mechanism import assessment,gap,win
groups=read(R/'groups.json')
n=sum(q['new'] for q in groups)
assert n==40 and len(groups)==56
wgt=np.vstack([np.ones(n),np.random.default_rng(4698).multinomial(n,np.ones(n)/n,size=4000)])
def ci(x,p=.025):
    return [float(x[0]),*np.quantile(x[1:],[p,1-p]).tolist()]
def agg(x):
    return wgt@x.reshape(n,-1)/n
def cmp(x,y):
    return ci(agg(x-y).mean(1))
def sq(x):return (x*x).sum(-1)
def windows(a,pfx=''):
    nat,y,u,v=[center(a[pfx+k])for k in ('base','dynamic','end12','end6')]
    stats=np.stack([sq(y-nat),sq(y-u),sq(y-v)],-1).reshape(len(groups),-1,4,3)[:n].mean(2)
    den,e12,e6=agg(stats).reshape(len(wgt),-1,3).transpose(2,0,1)
    assert np.min(den)>0
    return (e12-e6)/den,1-e12/den,1-e6/den,den,e12,e6
def contrasts(a,out):
    w,r12,r6,den,e12,e6=windows(a)
    s=windows(a,'swap')[0]
    rows=[dict(frame=f,W=ci(w[:,f]),r12=r12[0,f],r6=r6[0,f],energy=den[0,f],err12=e12[0,f],err6=e6[0,f])for f in range(24)]
    factors={}
    for mask in range(1,16):
        sign=np.array([(-1)**((mask & ~f).bit_count()) for f in range(16)])
        factors[format(mask,'04b')]=ci(w[:,:16]@sign/8,.00625 if mask.bit_count()==1 else .025)
    pair=lambda left,right:w[:,left].mean(1)-w[:,right].mean(1)
    match=pair([19,23],[16,20])
    swapped=(s[:,1::2]-s[:,::2]).mean(1)
    # Rows ordered by cache, columns indexed by the origin of the query state
    ab=w[:,[16,20]].mean(1);ba=w[:,[19,23]].mean(1)
    ax=s[:,::2].mean(1);bx=s[:,1::2].mean(1)
    bridge=dict(diagonal=ci(w[:,22]-w[:,16]),prefix=ci(pair([20,22],[16,18])),
      suffix=ci(pair([18,22],[16,20])),distance=ci(pair([19,23],[18,22])),
      matched=ci(match),swapped=ci(swapped),swapChange=ci(swapped-match),
      state=ci((match-swapped)/2),cache=ci((match+swapped)/2),interaction=ci(ba+ab-ax-bx),
      cells=[ci(z)for z in [ab,ax,bx,ba]])
    pred=np.load(out/'window.npy').reshape(len(groups),24,4,2)[:n].mean((0,2))
    z=np.load(base97/out.name/'arms.npz')
    en=lambda key:sq(center(z[key])-center(z['dynamic'])).reshape(-1,2,12).mean((0,2))
    ref=sq(center(z['dynamic'])-center(z['base']).repeat(3,0)).reshape(-1,2,12).mean((0,2))
    prior=((en('end12')-en('end6'))/ref).mean()
    wf=dict(mean=prior,estimate=pred.tolist(),positive=bool((pred[:,1]>0).all()))
    if wf['positive']:
        guess=pred[:,0]/pred[:,1]
        wf.update(mae=abs(guess[:16]-w[0,:16]).mean(),constant=abs(prior-w[0,:16]).mean(),winner=int((guess[:16]*w[0,:16]>0).sum()))
    return dict(rows=rows,factors=factors,bridge=bridge,forecast=wf)
def repeat(a,out):
    oldarm=np.load(base97/out.name/'arms.npz')
    oldidx=np.array([g['prior_id']for g in groups[n:]])
    errors={}
    for key in ('base','dynamic','end6','end12'):
        rows=4 if key=='base' else 12
        x=oldarm[key].reshape(-1,2,rows,11)[oldidx]
        if rows==12:x=x[:,:,[0,3,8,11]]
        y=a[key].reshape(-1,24,4,11)[n:][:,[16,22]]
        errors[key]=float(abs(x-y).max())
    return errors
def evaluation(a,b,which='dynamic',start=0,end=16):
    cut=lambda v:v.reshape(len(groups),24,4,11)[:n,start:end].reshape(-1,11)
    i=np.arange(n*(end-start)*4);j=i^(1 if which=='dynamic' else 2)
    x=cut(center(a['base']));y=x[j];z=cut(center(a[which]))
    h=cut(b['jointBase']);d=h[j];target=cut(b['joint' if which=='dynamic' else 'alt'])
    candidate={'donor':d,'joint':target}
    if which=='dynamic':
        candidate.update(common=d+cut(b['jointCommon']),add=cut(b['add']),embedding=cut(b['e']),h8=cut(b['h8']))
    def avg(v):
        return v.reshape(n,end-start,4,11).mean((0,2),keepdims=True).repeat(n,0).repeat(4,2).reshape(-1,11)
    def err(v):return abs(margins(v)).mean(1)
    def report(v):
        return dict(mae=err(v).mean(),shared=err(avg(v)).mean(),individual=err(v-avg(v)).mean())
    def score(v):
        m=gap(y)<=1
        return dict(**report(z-v),all=assessment(x,y,z,h,d,v,i>=0),low=assessment(x,y,z,h,d,v,m))
    results={k:score(v)for k,v in candidate.items()}
    for k in ('donor','add'):
        if k not in candidate:continue
        e=z-candidate[k];f=z-target
        results[k]['increase']=cmp(err(e),err(f))
        results[k]['centeredIncrease']=cmp(err(e-avg(e)),err(f-avg(f)))
    residual=z-y
    est=target-d
    m=gap(y)<=1
    correction=dict(zero=report(residual),predict=report(residual-est),delta=cmp(err(residual),err(residual-est)),
        individual=cmp(err(residual-avg(residual)),err(residual-est-avg(residual-est))),
        sharedEnergy=float(sq(avg(residual)).sum()/sq(residual).sum()),observedDonorOnly=int((win(y)==win(z)).sum()))
    return dict(N=len(x),low=int(m.sum()),models=results,correction=correction,natural=report(x-h))
def validate(out):
    for k,v in read(out/'done.json').items():assert sha(out/k)==v
    for k,v in read(out/'sealed.json')['hashes'].items():assert sha(out/k)==v
    log=(out/'progress.log').read_text('utf8')
    assert log.index(' locked ')<log.index(' B14 ')
    assert read(out/'plan.json')['seal']==sha(R/'seal.json')
    assert max(read(out/'audit.json')['errors'].values())<.005
def score(tag):
    out=R/tag[0];validate(out)
    a=np.load(out/'arms.npz');b=np.load(out/'blind.npz')
    result=dict(controls=repeat(a,out),window=contrasts(a,out),main=evaluation(a,b),alt=evaluation(a,b,'alt'),bridge=evaluation(a,b,'dynamic',16,24))
    write(R/f'{tag}_stats.json',result)
    print(tag,result['controls'])
    print('W%',[(f,np.round(np.array(row['W'])*100,1))for f,row in enumerate(result['window']['rows'])if f in (16,22)])
    print('bridge',np.round(np.array([result['window']['bridge'][k]for k in ('prefix','suffix','distance','matched','swapped','state','cache')])*100,2))
    print('factors',np.round(np.array([result['window']['factors'][k] for k in ('1000','0100','0010','0001')])*100,2))
    print(result['main']['low'],result['main']['correction'])
    for key,stats in result['main']['models'].items():print(key,round(stats['mae'],4),round(stats['individual'],4),stats['low'])
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:score(tag)
