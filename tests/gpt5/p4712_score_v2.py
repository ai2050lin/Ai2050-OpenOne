from p4712_panel import *
import json
def ci(x,y=None,alpha=.05):
    x=np.array(x,float)
    if len(x)<2:return None
    if y is None:y=np.ones_like(x)
    y=np.asarray(y,float)
    if y.sum()<1e-18:return None
    assert x.ndim==1
    g=np.random.default_rng(4712).integers(len(x),size=(4000,len(x)))
    d=x[g].sum(1)/y[g].sum(1).clip(1e-18)
    return [float(x.sum()/y.sum()),*np.quantile(d,[alpha/2,1-alpha/2]).tolist()]
def diff(a,b):return a-b
def cen(a):return a-a.mean(-1,keepdims=True)
def block(a):
    # Same-lex donors 20 apart and new-lex donors paired by low bit.
    return a.reshape(2,10,2,-1).sum((0,2,3))
def sq(a):return np.square(a,dtype=float).reshape(TEST,-1).sum(1)
def call(tag):
    f=R/tag[0];y=np.load(f/'test.npz');p=np.load(f/'sealed.npz')
    a=np.load(f/'arms.npz')
    doc=read(R/f'{tag}.json')
    rows=doc['rows'][FIT:]
    z=y['B'].astype(float)
    cal=np.load(f/'single.npy').reshape(TRAIN+TEST,3,2,11)[TRAIN:]
    pref=cal.argmax(-1)
    u,v,w=pref[:,:,0].T
    ok=u!=w
    fixed=(pref[:,:,0]==pref[:,:,1])
    stable=ok&fixed[:,0]&fixed[:,2]
    def margins(z,j,k):
        arr=z.reshape(TEST,-1,11);idx=np.arange(TEST)
        return arr[idx,:,j]-arr[idx,:,k]
    def net(z,j,k):
        t=z.reshape(TEST,-1,11).argmax(-1)
        return (t==j[:,None])*1.-(t==k[:,None])
    out={}
    for prefix,fn in [('diff',margins),('net',net)]:
        y0=fn(z,u,w).reshape(TEST,2,2,2,2,2)
        focus=fn(z,u,v).reshape(TEST,2,2,2,2,2)
        gap=y0[:,:,0]-y0[:,:,1]
        did=gap[:,:,1]-gap[:,:,0]
        primary=did[:,:,1,0].mean(1)
        alt=did[:,:,0,0].mean(1)
        eff=(focus[:,:,:,:,:,0]-focus[:,:,:,:,:,1])/2
        out[prefix]=dict(n=int(ok.sum()),stableN=int(stable.sum()),
            main=ci(primary[ok],alpha=.05/3),stable=ci(primary[stable]),
            pos=[ci(q[ok])for q in did[:,:,1,0].T],posDelta=ci((did[:,0,1,0]-did[:,1,1,0])[ok]),
            raw=ci(alt[ok]),nearMinusRaw=ci((primary-alt)[ok]),
            conflict=ci(y0[ok,:,0,1,1,0].mean(1)),same=ci(y0[ok,:,1,1,1,0].mean(1)),
            cells=[ci(q[ok]) for q in y0[:,:,:,:,:,0].mean(1).reshape(TEST,8).T],
            refN=int((u!=v).sum()),clean=[ci(q[u!=v]) for q in eff[:,:,:,0].mean((1,2)).T],
            families=[ci(primary[ok&(np.arange(TEST)%4==j)])for j in range(4)])
    out['conflictCounts']=[]
    for active in [0,1]:
        winner=z.reshape(TEST,2,2,2,2,2,11).argmax(-1)[ok,:,active,1,1,0]
        out['conflictCounts'].append([int((winner==j[ok,None]).sum())for j in (u,w)])
    out['gate']=bool(out['diff']['main'][1]>0 and out['net']['conflict'][1]>0 and ok.sum()>=20)
    sel=np.where((np.arange(N)&4)>0)[0]
    sub=cen(y['route'][sel].astype(float))
    def projected(vt):
        mm=margins(vt,u,v).reshape(TEST,2,2,2,2)
        adv=(mm[:,:,:, :,0]-mm[:,:,:, :,1])*.5
        return adv.mean(1)
    diffColor=u!=v
    out['routeN']=int(diffColor.sum())
    out['route']={}
    def route(vt):
        b=projected(vt)[diffColor]
        return dict(cells=[ci(q)for q in b.reshape(len(b),4).T],
                    delta=[ci(q)for q in (b[:,1]-b[:,0]).T])
    out['route']['native']=route(sub)
    keys=['swap','clamp','mid','same','lex','frame','joint','noise','from8','from14','mark','back']
    variants={k:cen(a[k+'H'].astype(float)-a[k+'V'].astype(float)) for k in keys}
    def pair(x):
        h=x.reshape(TEST,2,2,2,2,11)
        return h[:,:,1]-h[:,:,0]
    errors={k:sq(blockv-sub) for k,blockv in variants.items()}
    den=block(errors['mid'])
    out['rescue']={}
    for key,h in variants.items():
        out['route'][key]=route(h)
        cost=block(errors[key])
        out['rescue'][key]=dict(R=ci(den-cost,den),overNoise=ci(block(errors['noise'])-cost,den),
            rms=float(np.sqrt(errors[key].sum()/sub.size)),
            corr=ci(block((h-sub)*(variants['swap']-sub)),block((variants['swap']-sub)**2)))
    out['swapB']=int((a['swapB'].argmax(-1)!=z[sel].argmax(-1)).sum())
    out['clampRatio']=ci(sq(variants['swap']-variants['clamp']),sq(variants['swap']-sub))
    out['midScale']=ci(errors['mid'],sq(sub))
    out['formation']={}
    for j,key in enumerate(['same','lex','frame','joint','noise','from8','mark','from14']):
        h=a['trace'][:,:,j,:].reshape(TEST,16,12,3).astype(float)
        x0,x1,xy=np.moveaxis(h,-1,0)
        agg=block if j<5 else lambda a:a.reshape(TEST,-1).sum(1)
        out['formation'][key]=dict(proj=ci(agg(xy),agg(x1**2)),frac=ci(agg(2*xy-x0**2),agg(x1**2)),
            cos=ci(agg(xy),agg(x0*x1)),layers=(xy.sum((0,1))/(x1**2).sum((0,1))).tolist())
    # Preserve cases with all 11 outputs in row and all intervention branches in indexed source.
    names=read(f/'labels.json');i14=names.index('early14')
    yp=p['B'][i14];ap=p['route'][i14]
    yH,yV=y['H'],y['V']
    with (R/(tag+'_cases.jsonl')).open('w',encoding='utf8') as fp:
        for i,r in enumerate(rows):
            probe=sel.searchsorted(i)
            rec=dict(row=i,paired=i^8,reverse=i^1,text=r['text'],single=pref[i//32].tolist(),native=z[i].tolist(),
                     H=yH[i].tolist(),V=yV[i].tolist(),forecast=yp[i].tolist(),forecastA=ap[i].tolist(),
                     armsRow=int(probe) if i&4 else None)
            fp.write(json.dumps(rec,ensure_ascii=False)+'\n')
    out["formation"]["old_noop"]=out["formation"].pop("mark")
    out["rescue"]["old_noop"]=out["rescue"].pop("mark")
    out["route"]["old_noop"]=out["route"].pop("mark")
    return out
def score(tag):
    f=R/tag[0];y=np.load(f/'test.npz');p=np.load(f/'sealed.npz');names=read(f/'labels.json')
    res={}
    def analyze(actual,pred):
        def within(a):
            h=a.reshape(TEST,32,-1)
            return h-h.mean(0,keepdims=True)
        e={name:sq(actual-vv) for name,vv in zip(names,pred)}
        dev={name:sq(within(actual-vv)) for name,vv in zip(names,pred)}
        stats={name:dict(R=ci(e['mean']-v,e['mean']),inner=ci(dev['mean']-dev[name],dev['mean']),
                   rmse=float(np.sqrt(v.sum()/actual.size)),edges=ci(v-e['early14'],e['mean']))for name,v in e.items()}
        passed=stats['early14']['R'][1]>0 and all(stats[name]['edges'][1]>0 for name in ('early0','lex14','cell'))
        return dict(passAll=bool(passed),by=stats)
    for field in y.files:
        x=y[field].astype(float);scores=p[field]
        if field in ['route','H','V','B']:
            x=cen(x);scores=cen(scores.astype(float))
            res[field]=analyze(x,scores)
            if field=='B':
                res['winner']={k:int((x.argmax(-1)==v.argmax(-1)).sum())for k,v in zip(names,scores)}
        else:
            res[field]=analyze(x[:,1:],scores[:,:,1:])
            res[field]['entrance']=analyze(x[:,0],scores[:,:,0])
        print(tag,field,res[field]['passAll'],[round(res[field]['by'][n]['R'][0]*100,2)for n in names],flush=True)
    res['passAll']=all(res[k]['passAll']for k in ('S','W','signed','route'))
    write(R/(tag+'_predict.json'),res)
if __name__=='__main__':
    check_write(R,1<<30)
    for tag in sys.argv[1:] or MODELS:
        f=R/tag[0]
        assert (f/'done.json').exists()
        out=call(tag)
        write(R/(tag+'_causal.json'),out)
        print(tag,out['diff']['main'],out['net']['conflict'],out['rescue']['joint'],flush=True)
        score(tag)
