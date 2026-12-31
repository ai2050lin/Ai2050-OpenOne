from p4759_panel import *
from p4759_blind import fragments
def ci(x):
    a=np.array(x,dtype=float).reshape(32,-1).mean(1)
    boot=np.random.default_rng(4759).choice(a,(2000,32)).mean(1)
    return [float(a.mean()),*np.quantile(boot,[.025,.975]).tolist()]
def norm(v):return np.sqrt((v*v).sum(-1))
def cos(a,b):return (a*b).sum(-1)/np.maximum(norm(a)*norm(b),1.e-18)
def geometry(x):
    y=interaction(x[T:]).reshape(32,2,4,-1).astype(float)
    a,b=y[:,0,0],y[:,1,0]
    if np.max(norm(a))<1e-6 or np.max(norm(b))<1e-6:return None
    good=cos(a,b);bad=cos(a,np.roll(b,1,axis=0))
    return dict(same=ci(good),wrong=ci(bad),gap=ci(good-bad),rms=float(np.sqrt(np.mean(b*b))))
def atlas(d,at):
    points=read(d/'audit.json')['points']
    traces={}
    for j in points:
        v=np.load(d/f'h{j}.npy',mmap_mode='r')
        traces[j]=[geometry(x)for x in v]
    y=interaction(np.load(d/f'h{at}.npy')[-1,T:])[test].astype(float)
    result={}
    for layer,pred in zip([0,8,14],np.load(d/'pred.npz')['y']):
        v=pred[:,test].astype(float)
        d2=((v-y)**2).sum(-1);y2=(y*y).sum(-1)
        vals=cos(v,y)
        record={}
        for i,name in enumerate(['single','four','projected']):
            ratio=norm(v[i])/norm(y)
            record[name]=dict(cos=ci(vals[i])if ratio.mean()>1e-5 else None,ratio=ci(ratio),sseGain=float(1-d2[i].sum()/y2.sum()),vsZero=ci(y2-d2[i]))
        record['vSingle']=ci(d2[0]-d2[1]);record['angleGain']=ci(vals[1]-vals[0])if layer else None
        result[layer]=record
    return traces,result
def logits(k):
    f=dict(np.load(R/k/'phrases.npz'))
    lp=f['lp'].reshape(len(A),N,4,-1).astype(float)
    count=f['mask'].reshape(N,4,-1).sum(-1)
    full=lp.sum(-1);mean=full/count
    dot=np.take_along_axis(lp,(count-1)[None,:,:,None],axis=-1)[:,:,:,0]
    return f,lp,full,mean,full-dot
def diff(scores):
    return scores[:,:,:2].max(2)-scores[:,:,2:].max(2)
def measure(m,ii):
    x=m[:,ii]
    good=x[0]>0;lost=good&(x[2]<=0);safe=good&~lost
    def arm(u):
        v=x[u]
        return dict(m=ci(v),loss=ci(x[0]-v),gain=ci(v-x[2]),win=int((v>0).sum()),lost=int((good&(v<=0)).sum()),new=int((~good&(v>0)).sum()),restored=int((lost&(v>0)).sum()),harm=int((safe&(v<=0)).sum()))
    comparisons=dict(damage=x[0]-x[2],rescue=x[6]-x[2],vsSingle=x[6]-x[5],vsShift=x[6]-x[8],vsRandom=x[6]-x[9],
        vsProjection=x[6]-x[7],vsReverse=x[6]-x[10],unscaled=x[13]-x[2],coupling=x[2]+x[3]-x[0]-x[4])
    groups={}
    for title,ids in [('small',good&(x[0]<=.5)),('large',x[0]>.5),('invalid',~good)]:
        groups[title]=dict(n=int(ids.sum()),lost=int(lost[ids].sum()),restored=int((lost[ids]&(x[6,ids]>0)).sum()),
            gain=float((x[6,ids]-x[2,ids]).mean())if ids.any()else None)
    return dict(arms={n:arm(i)for i,n in enumerate(A)},ci={n:ci(v)for n,v in comparisons.items()},groups=groups,
        families=int(lost.reshape(-1,4).any(-1).sum()),allGood=int(good.reshape(-1,4).all(-1).sum()))
def evaluate(k,fp):
    d=R/k;doc=read(R/f'{k}.json')
    f,lp,a,b,c=logits(k);m=diff(a)
    result={n:measure(y,t)for n,y,t in [('primary',m,test),('frameA',m,test-4),('norm',diff(b),test),('content',diff(c),test)]}
    traces,p=atlas(d,doc['at'])
    result.update(traces=traces,forecast=p)
    result['changedMean']=int(((m[0,test]>0)!=(diff(b)[0,test]>0)).sum())
    result['changedDot']=int(((m[0,test]>0)!=(diff(c)[0,test]>0)).sum())
    greedy=fragments(k);idx={i:j for j,i in enumerate(test)}
    for i,row in enumerate(read(R/'rows.json')):
        item=dict(**row,model=k,tokens=doc['rows'][i],split='fit'if i<T else 'main' if i-T in idx else 'transfer')
        if i>=T:
            j=i-T
            item.update(lp=lp[:,j].tolist(),margin=m[:,j].tolist(),first=f['first'][:,j].tolist(),
                        free=greedy[:,idx[j]].tolist()if j in idx else None)
        fp.write(json.dumps(item,ensure_ascii=False)+'\n')
    write(R/f'{k}_scores.json',result)
    q=result['primary']
    print(k,'primary',q['arms']['clean']['win'],q['arms']['flip']['lost'],q['arms']['four']['restored'],q['ci']['damage'],q['ci']['rescue'])
    return result
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for k in MODELS:evaluate(k,f)
