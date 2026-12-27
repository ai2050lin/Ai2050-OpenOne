"""Exploratory matching calipers, correct subset, and rare event checks."""
from p4683_atlas import *
for tag in models:
    fit=np.load(B/f'{tag}_fit.npz')
    data=read(B/f'{tag}.json');rows=data['rows'][:data['n']]
    g,s,t=labels(rows);ix=np.arange(len(s))
    site=np.load(B/tag[0]/'site.npz')
    devsite=np.load(dev/(tag[0]+'t')/'site.npz')
    ids=fit['sel']
    rms=devsite['activity'][ids]/fit['norm']
    ratio=np.array([v[0]/v[1] for v in (rms,fit['norm'])])
    equal=(abs(np.log(ratio))<=np.log(1.2)).all(0)
    d={'caliper':int(equal.sum()),'ratio':np.quantile(ratio,[0,.5,1],axis=1).tolist()}
    x=np.load(B/tag[0]/'delta.npy',mmap_mode='r')[:,ids]
    other=np.array([i+(8 if r['b']<2 else -16) if not r['inner'] else i+(24 if r['a']<2 else -48) for i,r in enumerate(rows)])
    pool=Group(g,g>=0)
    for th in [.0,.1,.25]:
        mask=(x*x[other]<0)&(abs(x)>=th*fit['scale'])&(abs(x[other])>=th*fit['scale'])
        rates=mask[:,:,equal].mean(2)
        d[str(th)]=pool.stat(rates[:,0]-rates[:,1])
    z=np.load(B/tag[0]/'scores.npy')
    ok=z[ix].argmax(1)==s
    anon=z[[r['anon'] for r in rows]].argmax(1)==s
    full=ok&~(anon&anon[ix^1])
    valid=np.all(full.reshape(-1,8),axis=1).repeat(8)&(s!=t)
    qual=Group(g,valid)
    y=dict(np.load(B/tag[0]/'arms.npz'))
    d['full']=dict(n=int(valid.sum()),groups=qual.n)
    margin=lambda k:endpoint(y[k].astype(float),s,t)['margin']
    for k in ['bodyKV','shift','align','tailKV']:
        d['full'][k]=qual.stat(margin(k)-margin('order'))
    for label in ['bodyKV','tailKV','shift','align','order','J']:
        d[label]=int((margin(label)[valid]>0).sum())
    d['layer_min']={}
    for k in ['legacy','new']:
        d['layer_min'][k]=min(read(B/f'{tag}_{k}.json')['hs'][1:],key=lambda a:a[4])
    q=read(B/f'{tag}_summary.json')
    d['strictProtection']=strict_ratio=None
    mask=g>=0;teach=ok&(s!=t);keep=ok&(s==t)
    rates=[]
    for k in ['R','J']:
        win=y[k].argmax(1)==t
        rates.append((pool.samples(teach&win)/pool.samples(teach),pool.samples(keep&~win)/pool.samples(keep)))
    rate=np.minimum(rates[0][0],rates[1][0])
    diff=rate*(rates[1][1]/rates[1][0]-rates[0][1]/rates[0][0])
    d['strictProtection']=np.quantile(diff[1:],[.004,.996]).tolist()
    print(tag,d)
    write(B/f'{tag}_robust.json',d)
