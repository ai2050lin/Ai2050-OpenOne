"""Receiver-wise paired bootstrap for the balanced crossed design."""
from p4718_panel import *
from functools import lru_cache
from p4718_predict import response,methods
@lru_cache(None)
def W(n=N):
    rng=np.random.default_rng(4718);w=np.ones((4001,n));w[1:]=0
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
def pc(x):
    assert np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025/6,1-.025/6]).tolist()]
def avg(x):return W()@x.reshape(N,-1).mean(1)/N
def norm(x):return np.linalg.norm(x,axis=-1)
def cos(x,y):
    return (x*y).sum(-1)/np.maximum(1.e-18,norm(x)*norm(y))
def estimate(y,p):
    out={};data={}
    base=sq(norm(y)-p[0,...,11])
    vec=sq(y-p[0,...,:11])
    inter=energy(y)
    for m,v in zip(methods,p):
        h=v[...,:11];mag=v[...,11]
        score=dict(direction=avg(cos(h,y)),gain=1-sq(mag-norm(y))/base,
            vector=1-sq(h-y)/vec,interaction=1-energy(h-y)/inter,scale=np.sqrt(sq(h)/sq(y)))
        data[m]=score;out[m]={k:pc(z)for k,z in score.items()}
    for key in ['gain','direction','interaction','vector']:
        diffs={m:pc(data['h14'][key]-data[m][key])for m in ['mean','names','embed','wrong','noReceiver']}
        out[key+'Adv']=diffs
        out[key+'Pass']=bool(min([out['h14'][key][1]]+[v[1]for v in diffs.values()])>0)
    out.update(denGain=float(base[0]),denInter=float(inter[0]),denVector=float(vec[0]),observedGain=float(norm(y).mean()),predGain=float(p[4,...,11].mean()))
    return out
def causal(g):
    y=g['QKV'];den=sq(y)
    d={k:1-sq(y-g[k])/den for k in ['K','V','Q','KV','QV','QK','half','noise','wrong']}
    for k,j in [('K','QV'),('V','QK'),('Q','KV')]:
        d[k+'Drop']=1-d[j]
    d.update(add=1-sq(y-g['Q']-g['K']-g['V'])/den,
        interactionAdd=1-energy(y-g['Q']-g['K']-g['V'])/energy(y),
        VAdv=d['V']-d['QK'],wrongAdv=d['half']-d['wrong'],noiseAdv=d['half']-d['noise'],
        naturalV=1-sq(g['nativeFull']-g['nativeV'])/sq(g['nativeFull']),
        naturalQK=1-sq(g['nativeFull']-g['nativeQK'])/sq(g['nativeFull']))
    for k in ['Q','K','V','QK','QKV']:
        d['rms'+k]=np.sqrt(sq(g[k])/(N*2*4))
    for k,v in [('QK','QK'),('KV','KV'),('QV','QV')]:
        d['int'+k]=np.sqrt(sq(g[v]-g[k[0]]-g[k[1]])/den)
    d['triple']=np.sqrt(sq(y-g['QK']-g['KV']-g['QV']+g['Q']+g['K']+g['V'])/den)
    a={k:ci(x)for k,x in d.items()}
    a.update(passed=bool(min(a[k][1]for k in ['half','wrongAdv','noiseAdv'])>0),den=float(den[0]),num=float(sq(y-g['half'])[0]))
    return a
def score(tag):
    path=verify(tag);meta=read(path/'arms.json')
    a=dict(np.load(path/'test.npz'))
    p=np.load(path/'forecast.npz')['pred']
    g={k:response(a[k])-response(a['common'])[:,:,:,None]for k in meta['arms']}
    ans=a['single'].argmax(-1)
    ok=(ans[:,:,0]==ans[:,:,1]).all(1)&(ans[:,0,0]!=ans[:,1,0])
    target=ans[:,np.array([[0,1],[1,0]]),0]
    res=dict(stable=int(ok.sum()),cells=[],angle={},sample={},armCount=meta['L'])
    for j in range(3):
        h={k:d[j]for k,d in g.items()}
        hit=a['natural'][j].argmax(-1)==target
        cell=dict(hits=int(hit[ok].sum()),all4=int(hit[ok].all((1,2)).sum()),causal=causal(h))
        for b,k in enumerate(['V','QK']):
            cell[k]=estimate(h['native'+k],p[:,j,:,:,:,b,:])
        res['cells'].append(cell)
        print(tag,j,cell['hits'],cell['all4'],np.round([cell['causal'][k][0]for k in ('half','K','V','Q','QK','add')],4))
    for i,k in enumerate(meta['depthRoutes']):
        d=a['depth'][:,i].astype(float)
        vals=[]
        for u,(l,r)in enumerate([(0,1),(1,2),(0,2)]):
            x=d[:,u+3]/np.maximum(np.sqrt(d[:,l]*d[:,r]),1.e-24)
            assert abs(x).max()<1.0001
            vals.append(dict(depth=[ci(avg(z)) for z in x],output=ci(avg(cos(g[k][l],g[k][r]))),
                gain=ci(np.sqrt(sq(g[k][r])/sq(g[k][l])))))
        res['angle'][k]=vals
    res['sample']={k:(a[k][:,0,0]if k in ['natural','common']else a[k][:,0,0,0]).tolist()for k in ['natural','common']+meta['arms']}
    res['examplePrediction']=p[:,0,0,0,0].tolist()
    write(R/f'{tag}_score.json',res)
if __name__=='__main__':
    check_write(R,1<<27)
    for tag in sys.argv[1:] or MODELS:score(tag)
