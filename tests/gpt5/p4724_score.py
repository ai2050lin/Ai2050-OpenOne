"""Held-out scoring, equal-weight pair bootstrap. No parameter tuning."""
from p4724_predict import *
import json
pairs=read(R/'pairs.json')
limits=[(0,11),(13,17)]
def weights(n):
    return np.random.default_rng(4724).multinomial(n,np.ones(n)/n,20000).astype(float)
def interval(point,vals):
    return np.stack([point,*np.quantile(vals,[.025/9,1-.025/9],axis=0)],axis=-1).tolist()
def center(x):return x-x.mean(-1,keepdims=True)
def recovery(y,sel,primary=False):
    # arms x record x side x ending x query x candidate
    z=y[:,sel]
    sq=np.stack([(center(z[:,:,:,:,b,l:h]-z[:1,:,:,:,b,l:h])**2).sum((2,4))for b,(l,h) in enumerate(limits)],-1)
    pt=1-sq.sum(1)/sq[1].sum(0)
    avg=pt.mean((1,2))
    out=dict(R=avg.tolist(),cells=pt.tolist(),n=int(sum(sel)))
    if primary:
        n=sum(sel);w=weights(n)
        s=sq[[1,2,4,10]].transpose(1,0,2,3)
        a=(w@s.reshape(n,-1)).reshape(-1,4,2,2)
        score=(1-a[:,1:]/a[:,:1]).mean((2,3))
        diff=lambda x:np.stack([x[...,0]-x[...,2],x[...,1]-x[...,2],x[...,0]-x[...,1]],-1)
        out['interval']=interval(diff(avg[[2,4,10]]),diff(score))
        out['positive']=interval(avg[[2,4]],score[:,:2])
    return out
def target(ds,y):
    # one fixed linear readout per question, defined only for evaluation
    w=np.zeros_like(y[0])
    for i,r in enumerate(ds):
        for j,obj in enumerate(pairs[r['i']]['pair']):
            for b,(l,h) in enumerate(limits):
                gold=[vocab.index(c)for c in obj['gold'][3*b]]
                rivals=[c for c in range(l,h)if c not in gold]
                for f in range(2):
                    x=w[i,j,f,b]
                    x[gold]=1/len(gold)
                    x[max(rivals,key=lambda c:y[0,i,j,f,b,c])]=-1
    return w
def evaluate_forecasts(y,fore,ds,sel):
    yy=y[:,sel]
    sub=[r for r,s in zip(ds,sel)if s]
    w=target(sub,yy)
    def contrast(x):
        return (((x[[2,4]]-x[[3,5]])*.5)*w).sum(-1)
    def winner(x):
        return np.stack([x[:,:,:,:,b,l:h].argmax(-1)+l for b,(l,h)in enumerate(limits)],-1)
    truth=contrast(yy)
    pr={k:v[:,sel]for k,v in fore.items()}
    pr['shuffled']=np.roll(pr['h14'],1,axis=1)
    actual=winner(yy)
    vi=[2,3,4,5]
    flips=actual[vi]!=actual[:1]
    def confusion(u,v):
        tp=int((u&v).sum());fp=int((~u&v).sum());fn=int((u&~v).sum())
        return dict(total=u.size,changed=tp+fn,tp=tp,fp=fp,fn=fn,recall=tp/max(1,tp+fn),precision=tp/(tp+fp)if tp+fp else None,f1=2*tp/max(1,2*tp+fp+fn))
    out={};loss={};n=len(sub)
    for k,v in pr.items():
        yh=contrast(v)
        err=(yh-truth)**2
        loss[k]=err.mean((0,2,3,4))
        ww=winner(v)
        predicted=ww[vi]!=ww[:1]
        def metrics(a,b):
            return dict(rmse=float(np.sqrt(np.mean((a-b)**2))),sign=float(np.mean((a*b)>0)),cor=float(np.corrcoef(a.flatten(),b.flatten())[0,1]))
        out[k]=dict(**metrics(truth,yh),paths=[metrics(u,vv)for u,vv in zip(truth,yh)],
                    flips=confusion(flips,predicted),correct_destination=int(((ww[vi]==actual[vi])&flips&predicted).sum()),
                    init=float((ww[0]==actual[0]).mean()),rate=float(predicted.mean()))
    diff=np.stack([loss[u]-loss['h14']for u in ['fixed','lex','shuffled']],-1)
    out['interval']=interval(diff.mean(0),weights(n)@diff/n)
    out['never']=confusion(flips,np.zeros_like(flips))
    return out
def behavior(tag,doc):
    base=np.load(R/tag/'base.npy')
    flags={};lines=doc['rows']
    with (R/tag/'case_results.jsonl').open('w',encoding='utf8') as stream:
        for i,r in enumerate(lines):
            p,j,f,b,typ=(r[k]for k in ['i','side','fmt','q','form'])
            lo,hi=limits[b];pred=vocab[lo+int(base[i,lo:hi].argmax())]
            gold=pairs[p]['pair'][j]['gold'][3*b]
            flags[p,typ,j,f,b]=pred in gold
            stream.write(json.dumps(dict(row=i,model=tag,pair=p,pred=pred,gold=gold,correct=pred in gold,raw=base[i].tolist()))+'\n')
    data={};good=[]
    for i,p in enumerate(pairs):
        if p['split']!='test':continue
        b=int(p['kind']=='season')
        for group,q in [('different',b),('matched',1-b)]:
            rec=data.setdefault(group+'_'+str(q),collections.Counter())
            rec['pairs']+=1
            passed={}
            for typ in ('n','genus','blank','alias'):
                if typ=='alias' and not p['dual']:continue
                val=[flags[i,typ,j,f,q]for j in [0,1]for f in [0,1]]
                rec[typ+'_correct']+=sum(val);rec[typ+'_total']+=4
                rec[typ+'_four']+=int(all(val));passed[typ]=all(val)
            if p['dual']:
                rec['dual']+=1;rec['eight']+=int(passed['n'] and passed['alias'])
            if group=='different'and passed['n']:good.append([i,passed['genus'],passed.get('alias')])
    return dict(groups=data,eligible=good)
def subsets(tag,doc):
    ds=[r for r in doc['records'] if r['split']=='test']
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def ids(v):return set(tok.encode(v,add_special_tokens=False).ids)
    latin=np.array([r['form']=='n'for r in ds])
    dual=np.array([pairs[r['i']]['dual']for r in ds])
    free=np.array([x and all(not ids(z['n'])&ids(z['alias'])for z in pairs[r['i']]['pair'])for x,r in zip(dual,ds)])
    season=np.array([pairs[r['i']]['kind']=='season'for r in ds])
    return ds,dict(latin=latin,season=latin&season,flower=latin&~season,dual=dual&latin,alias=~latin,clean=free&latin,clean_alias=free&~latin)
def score(tag):
    path=R/tag
    for f,h in read(path/'done.json').items():assert sha(path/f)==h
    doc=read(R/(tag+'.json'));ds,selectors=subsets(tag,doc)
    y=np.load(path/'test.npy').astype(float)
    x=np.load(path/'forecast.npz')
    assert sha(path/'forecast.npz')==read(path/'forecast.json')['digest']
    rec={k:recovery(y,v,k=='latin')for k,v in selectors.items()}
    for k in ['latin','alias','clean','clean_alias']:
        if k=='latin':
            rec[k]['R'][13]=None;rec[k]['cells'][13]=None
    for k in ['season','flower']:
        rec[k]['R'][13]=None;rec[k]['cells'][13]=None
    pred={k:evaluate_forecasts(y,x,ds,selectors[k])for k in ['latin','alias']}
    curve=np.load(path/'trace.npy')[:,-len(ds):]
    assert np.isfinite(curve).all()
    trace=curve[:,selectors['latin']].mean(1)
    out=dict(behavior=behavior(tag,doc),recovery=rec,predictions=pred,trace=trace.tolist(),audit=read(path/'audit.json'))
    write(path/'results.json',out)
    print(tag,'R',rec['latin']['R'],rec['latin']['interval'])
    print('h14',pred['latin']['h14'],pred['latin']['interval'])
    print(out['behavior'])
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:score(tag)
