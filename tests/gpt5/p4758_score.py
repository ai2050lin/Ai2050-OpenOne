from p4758_predict import *
def ci(x):
    a=np.asarray(x,dtype=float).reshape(-1,4).mean(1)
    return [float(a.mean()),*np.quantile(np.random.default_rng(4758).choice(a,(2000,len(a))).mean(-1),[.025,.975]).tolist()]
def ratio(x,keep):
    if not keep.any():return None
    return float(x[keep].mean())
def cos(x,y):
    return (x*y).sum(-1)/np.maximum(1.e-15,np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))
def rel(x):
    y=x.reshape(F,2,2,2,-1).astype(float)
    return (y[:,:,0,0]-y[:,:,0,1]-y[:,:,1,0]+y[:,:,1,1])/4
def align(x):
    a,b=rel(x)[16:].transpose(1,0,2)
    if max(np.linalg.norm(a),np.linalg.norm(b))<1e-8:return None
    match=cos(a,b);wrong=cos(a,np.roll(b,1,0))
    return dict(same=ci(np.repeat(match,4)),other=ci(np.repeat(wrong,4)),gap=ci(np.repeat(match-wrong,4)),rms=float(np.sqrt(np.mean(a*a))))
def candidate(doc):
    lut={c[0]:i for i,c in enumerate(doc['cols'])}
    return np.array([[lut[c]for c in r['target']]for r in doc['rows']])
def val(y,c):
    ii=np.arange(N)
    return np.stack([y[...,ii[:,None],c[ii^j]].max(-1)for j in range(4)],-1)
def metrics(a,raw,pick,rows):
    m=raw['margin'].astype(float);ys=a[:,:,0]-a[:,:,1];yw=a[:,:,0]-a[:,:,2]
    i=rows;win=m>0
    def take(ids):return np.array(ids)[pick[i]]
    chosen=take(choices)
    v=m[chosen,i]
    act=win[0,i];hurt=act&~win[3,i];safe=act&win[3,i]
    stats={}
    for j,n in enumerate(A):
        stats[n]=dict(m=ci(m[j,i]),sense=ci(ys[j,i]),word=ci(yw[j,i]),loss=ci(m[0,i]-m[j,i]),
            win=int(win[j,i].sum()),lost=int((act&~win[j,i]).sum()),added=int((~act&win[j,i]).sum()),
            changed=int((raw['ids'][j,i,0]!=raw['ids'][0,i,0]).sum()),kl=ci(raw['kl'][j,i]))
    loss=m[0,i]-m[3,i]
    tests=dict(loss=loss,sense=ys[0,i]-ys[3,i],word=yw[0,i]-yw[3,i],active=m[4,i]-m[3,i],new=m[5,i]-m[3,i],
        nonadd=m[1,i]+m[2,i]-m[0,i]-m[3,i],gain=v-m[3,i],shift=v-m[take(shifts),i],random=v-m[take(noise),i],
        vsFixed=v-m[13,i],vsDouble=v-m[15,i],senseGain=ys[chosen,i]-ys[3,i])
    split={}
    for q,mask in [('out',~act),('close',act&(m[0,i]<=.5)),('far',m[0,i]>.5)]:
        split[q]=dict(n=int(mask.sum()),loss=ratio(loss,mask),gain=ratio(tests['gain'],mask),lost=int((hurt&mask).sum()),other=int(((v<=0)&safe&mask).sum()))
    intervals={k:ci(z)for k,z in tests.items()}
    gate=lambda keys:all(intervals[k][1]>0 for k in keys)
    return dict(n=len(i),arms=stats,ci=intervals,split=split,picks=np.bincount(pick[i],minlength=5).tolist(),
        numberOfLossFamilies=len(np.unique(i[hurt]//8)),restored=int((hurt&(v>0)).sum()),newHarm=int((safe&(v<=0)).sum()),
        selected=int((v>0).sum()),continuousDamage=gate(['loss','sense','active']),continuousRepair=gate(['gain','shift','random']))
def directions(k,j):
    d=R/k
    g=np.load(d/f'gram{j}.npz')['gram'][test].astype(float)
    h=np.load(d/f'forecast{j}.npz')
    target=g[:,0,0]
    out={}
    for t,name in enumerate(['hs0','hs8','hs14','receiver','wrong','random'],5):
        cost=g[:,t,t];product=g[:,t,0]
        out[name]=dict(direction=ci(product/np.sqrt(np.maximum(1e-22,cost*target))),
            strength=ci(np.sqrt(cost/np.maximum(target,1e-20))),sseGain=float((2*product-cost).sum()/target.sum()),
            gain=ci(2*product-cost))
    z=np.load(d/f'z{j}.npy',mmap_mode='r')
    return dict(projection=out,interaction={n:align(z[:,h[n]])for n in ['chosen','active','new']})

def evaluate(k,stream):
    d=R/k;tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    doc=read(R/f'{k}.json');r=read(R/'rows.json');c=candidate(doc)
    g=read(d/'free.json');out=dict(np.load(d/'output.npz'))
    ids=out['ids'];l=val(out['logits'].astype(float),c)
    policy_result=np.load(d/'selection.npz');p=policy_result['pick']
    res={name:metrics(l,out,p,i)for name,i in [('primary',test),('previous',test[:128]),('expanded',test[128:]),('frame0',test-4)]}
    labs={int(i):[]for i in test}
    for i,v in zip(g['rows'],g['tokens']):labs[i].append(tok.decode(v,skip_special_tokens=False))
    for i,row in enumerate(r):
        item=dict(model=k,id=i,**row,split='oof'if i in tr else 'primary'if i in labs else 'other',tokens=doc['rows'][i],
            margin=out['margin'][:,i].tolist(),first=ids[:,i,0].tolist(),rank=out['rank'][:,i].tolist(),
            top12=ids[0,i].tolist(),topScores=out['top'][0,i].tolist(),classes=l[:,i].tolist(),
            chosen=A[choices[p[i]]],free=labs.get(i))
        stream.write(json.dumps(item,ensure_ascii=False)+'\n')
    curves={}
    for j in read(d/'audit.json')['points']:
        h=np.load(d/f'h{j}.npy')
        a=val(np.load(d/f'lens{j}.npy').astype(float),c)
        curves[j]=dict(state=[align(q)for q in h],sense=ci((a[:,0]-a[:,1])[test]),word=ci((a[:,0]-a[:,2])[test]))
    res['trace']=curves
    res['units']={j:directions(k,j)for j in doc['layers']}
    y=policy_result['estimated'][test]
    actual=(out['margin'][choices][:,test]-out['margin'][3,test]).T
    mean=(policy_result['training'][choices]-policy_result['training'][3]).mean(1)
    res['prediction']=dict(mean=mean.tolist(),pred=y.mean(0).tolist(),actual=actual.mean(0).tolist(),vsMean=ci((abs(actual-mean)-abs(actual-y))[:,1:].mean(1)))
    write(R/f'{k}_summary.json',res)
    m=res['primary'];print(k,m['arms']['clean']['win'],m['arms']['both']['lost'],m['ci']['loss'],m['picks'],m['ci']['gain'])
    return res
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for k in MODELS:evaluate(k,f)
