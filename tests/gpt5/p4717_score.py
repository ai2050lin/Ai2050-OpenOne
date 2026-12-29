"""Receiver-wise paired bootstrap for the balanced crossed design."""
from p4717_panel import *
from functools import lru_cache
from p4717_predict import response,methods
@lru_cache(None)
def W(n=N):
    rng=np.random.default_rng(4717);w=np.ones((4001,n));w[1:]=0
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
def analyze(a,p,bank):
    z={k:response(a[k])[:,:,bank] for k in ['full','half','wrong','reverse','V','QK','noise','anchor']}
    y=z['full'];m=response(a['common'])[:,:,bank,None]
    delta=y-m
    den=sq(delta)
    r={k:1-sq(y-t)/den for k,t in z.items()}
    r['additive']=1-sq(y-z['V']-z['QK']+m)/den
    r['doubleHalf']=1-sq(y-2*z['half']+m)/den
    r['noiseAdv']=r['half']-r['noise'];r['wrongAdv']=r['half']-r['wrong']
    r['VAdv']=r['V']-r['QK']
    rescue={k:ci(v)for k,v in r.items()}
    rescue.update(passed=bool(min(rescue[k][1]for k in ['half','noiseAdv','wrongAdv'])>0),
        den=float(den[0]),num=float(sq(y-z['half'])[0]),commonErrorRatio=ci(den/sq(y)),
        commonR=ci(1-den/sq(y)))
    base=energy(y)
    pred={};rr=[]
    for k,v in zip(methods,p):
        f=v[:,:,bank];e=energy(y-f)
        rr.append(1-e/base);pred[k]=ci(rr[-1])
    for k,j in [('wordAdv',0),('embedAdv',1),('rawAdv',4),('shiftAdv',5)]:pred[k]=ci(rr[3]-rr[j])
    yh=dc(p[3,:,:,bank]);real=dc(y)
    pred.update(passed=bool(min(pred[k][1]for k in ['h14','wordAdv','embedAdv','rawAdv','shiftAdv'])>0),
        sst=float(base[0]),sse=float(energy(y-p[3,:,:,bank])[0]),cos=cosine(yh,real),scale=float(np.linalg.norm(yh)/np.linalg.norm(real)),
        interactionShare=ci(base/sq(y)),interactionInRemainder=ci(base/den))
    # Evaluate residual geometry after removing the common response.
    diag={k:ci(1-energy(y-t)/base)for k,t in z.items()if k!='full'}
    diag['additive']=ci(1-energy(y-z['V']-z['QK']+m)/base)
    diag['doubleHalf']=ci(1-energy(y-2*z['half']+m)/base)
    diag['slopeRatio']=ci(sq(z['anchor']-response(a['common'])[:,:,0,None])/den)
    u=a['offsets'][:,bank].astype(float)
    mu=u.mean(1,keepdims=True)
    share=((mu*mu).sum(-1).ravel()/(u*u).sum(-1).mean(1))
    return dict(rescue=rescue,pred=pred,interaction=diag,commonByBlock=share.tolist(),commonEnergy=float(4*(mu*mu).sum()/(u*u).sum())),rr[3],r['half']
def four(z):
    return dict(donorOldFrame=ci(z[0,1]-z[0,0]),donorNewFrame=ci(z[1,1]-z[1,0]),
         sentenceOld=ci(z[1,0]-z[0,0]),sentenceNew=ci(z[1,1]-z[0,1]),
         did=ci(z[1,1]-z[1,0]-z[0,1]+z[0,0]))
def score(tag):
    path=verify(tag)
    p=dict(np.load(path/'forecast.npz'))
    data=[dict(np.load(path/f'frame{j}.npz'))for j in range(2)]
    ans=data[0]['single'].argmax(-1)
    ok=(ans[:,:,0]==ans[:,:,1]).all(1)&(ans[:,0,0]!=ans[:,1,0])
    targets=ans[:,np.array([[0,1],[1,0]]),0]
    res=dict(stable=int(ok.sum()),cells=[],natural=[],sample=[],run=read(path/'audit.json'))
    logs=np.zeros((2,3,4001));rec=logs.copy()
    for frame,a in enumerate(data):
        hit=a['natural'].argmax(-1)==targets
        res['natural'].append([int(hit[ok].sum()),int(hit[ok].all((1,2)).sum())])
        cols=[]
        for j in range(3):
            val,logs[frame,j],rec[frame,j]=analyze(a,p['pred'][:,frame],j)
            cols.append(val)
            print(tag,frame,j,'commonE,commonR,half,V,QK,sum,interaction%,h14',np.round([val['commonEnergy'],*[val['rescue'][k][0]for k in ['commonR','half','V','QK','additive']],val['pred']['interactionShare'][0],*val['pred']['h14']],5))
        res['cells'].append(cols)
        res['sample'].append({k:(a[k][0,0,2] if k=='common' else a[k][0,0,2,0]).tolist() for k in ['full','half','common','reverse','wrong','V','QK','noise']})
    res.update(predContrast=four(logs),rescueContrast=four(rec))
    write(R/f'{tag}_score.json',res)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:score(tag)
