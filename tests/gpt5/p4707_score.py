from p4707_math import *
boot=np.vstack([np.ones(32),np.random.default_rng(4707).multinomial(32,np.ones(32)/32,4000)])
def total(x):return boot@x.reshape(32,-1).sum(1)
def ci(v):
    assert np.isfinite(v).all()
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def metrics(z):
    a=z['base'];b=z['drop'];c=z['rescue']
    return dict(base=a,drop=b,rescue=c,wrong=z['wrong'],flip=z['flip'],noise=z['noise'],twice=z['twice'],whole=z['whole'],
        loss=a-b,net=z['noise']-b,recover=c-b,specific=c-z['wrong'],reverse=z['twice']-z['flip'],rawReverse=a-z['flip'],control=a-z['whole'])
def examine(doc,root,ep,cal,layer,tri):
    rows=doc['three'if tri else 'binary'];idx=slice(256,None)if tri else slice(256)
    z={'base':ep['base'][idx]}
    for key in ARMS:z[key]=ep[str(layer)+key][idx]
    sensor=np.load(root/(('three' if tri else 'binary')+str(layer)+'.npz'))
    slot=np.array([v['slot']for v in rows]);i=np.arange(len(rows))
    if tri:
        order=np.array([v['order']for v in rows])
        masks={m:np.array([v['mode']==m for v in rows])for m in ('near','exact','null','letters')}
        for f in range(3):
            for m in ('near','exact','null'):masks[m+str(f)]=np.array([v['fam']==f for v in rows])&masks[m]
    else:
        order=np.array([[2,0]if v['lo']>v['reflo']else[0,2]for v in rows])
        masks={'binary':np.ones(len(rows),bool)}
        for c in [0,1]:masks['verb'+str(c)]=np.array([v['context']==c for v in rows])
    choices=cal.argmax(1).reshape(32,3)[np.array([v['g']for v in rows])[:,None],order]
    valid=choices.min(1)!=choices.max(1)
    wanted=choices[i,slot]
    def one(scores,as_hit):
        if as_hit:scores=np.eye(11)[scores.argmax(1)]
        own=scores[i,wanted]
        return own-(scores[i[:,None],choices].sum(1)-own)/(choices.shape[1]-1)
    raw=metrics({k:one(v,False)for k,v in z.items()})
    hit=metrics({k:one(v,True)for k,v in z.items()})
    selected=sensor['score'].argmax(1)
    relabel=np.argmax(sensor['drop'],1)
    amp=np.sqrt((sensor['dropRatio']**2).mean((1,2)))
    retained=np.sqrt(np.sum(sensor['drop']**2,1)/np.sum(sensor['score']**2,1).clip(1.e-14))
    pool={};out={}
    for name,m in masks.items():
        take=m&valid
        den=total(take);assert den.min()>0
        def mean(x):return ci(total(m*x)/total(m))
        vals={k:total(v*take)/den for k,v in raw.items()};pool[name]=vals
        counts=dict(n=int(m.sum()),nValid=int(take.sum()),nGroup=int(take.reshape(32,-1).any(1).sum()))
        decoding={k:mean(sensor[k].argmax(1)==slot)for k in ['score','drop','rescue','wrong','flip','noise']}
        if tri:
            edges=m&(slot!=1)
            decoding['binaryEdges']=ci(total(edges*(sensor['binary'].argmax(1)==(slot==2)))/total(edges))
        hv={k:ci(total(v*take)/den)for k,v in hit.items()}
        out[name]=dict(**counts,decode=decoding,amp=mean(amp),retained=mean(retained),margin={k:ci(v)for k,v in vals.items()},
            hit=hv,passed=bool(hv['base'][1]>0 and min(ci(vals[t])[1]for t in ['control','loss','net','recover','specific','reverse','rawReverse'])>0))
    if tri:
        for suf in ['','0','1','2']:
            v=out['near'+suf]
            v['versusNull']=ci(pool['near'+suf]['net']-pool['null'+suf]['net'])
            v['semanticPass']=bool(v['passed']and v['versusNull'][1]>0)
    same=~valid;active=(z['base'].argmax(1)==wanted)&same
    out['sameColor']=dict(n=int(same.sum()),valid=int(active.sum()),groups=int(active.reshape(32,-1).any(1).sum()))
    for k,y in z.items():
        wrong=(y.argmax(1)!=wanted)&active
        out['sameColor'][k]=int(wrong.sum())
        if not tri:
            both=active[::2]&active[1::2]
            out['sameColor'][k+'pair']=[int((both&~(wrong[::2]|wrong[1::2])).sum()),int(both.sum())]
    return out
def predictive(doc,root):
    z=effects(dict(np.load(root/'dynamic.npz')))
    pre=dict(np.load(root/'pred.npz'))
    code=np.array([v['frame']for i,v in enumerate(doc['binary'])if not i&2])
    def sub(x):
        y=x.copy()
        for f in np.unique(code):
            y[code==f]-=x[code==f].mean(0)
        return y
    out={}
    for name,sl in ranges.items():
        for suffix,transform in [('',lambda x:x),('_individual',sub)]:
            y=transform(z[:,sl]);mu=transform(pre['mean'][:,sl])
            den=total(sq(y-mu))
            pred={k:1-total(sq(y-transform(p[:,sl])))/den for k,p in pre.items()}
            comparisons={}
            for k in ['h8','h14']:
                gain={q:ci(pred[k]-pred[q])for q in ['template','h0','plain'+k[1:]]}
                gain['pass']=bool(pred[k][0]>0 and min(gain[q][1]for q in ['template','h0'])>0)
                comparisons[k]=gain
            out[name+suffix]=dict(R={k:ci(a)for k,a in pred.items()},tests=comparisons,den=float(den[0]))
    out['composition']={key:ci(total(sq(z[:,sl]))/total(sq(z[:,11:22])+sq(z[:,24:35])+sq(z[:,35:46]))) for key,sl in ranges.items() if key in ('receiver','input','joint')}
    return out
def score(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    ep=dict(np.load(root/'endpoints.npz'));cal=np.load(root/'cal.npy')
    out=dict(pred=predictive(doc,root))
    for l in [8,14]:
        results={str(t):examine(doc,root,ep,cal,l,t)for t in (False,True)}
        out[str(l)]=results
        for section,key in [('False','binary'),('True','near'),('True','exact')]:
            x=results[section][key]
            print(tag,l,key,'acc/drop',*[round(x['decode'][k][0],3)for k in ('score','drop')],'effects',*[round(x['margin'][k][0],4)for k in ('loss','net','recover','specific','reverse','control')],x['passed'])
    for k in ['common','receiver','gain','gainDelta','receiver_individual','gainDelta_individual']:
        q=out['pred'][k]
        print(k,[round(q['R'][u][0],4)for u in ['template','h0','h8','h14']],q['tests']['h14']['pass'])
    write(R/(tag+'_stats.json'),out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
