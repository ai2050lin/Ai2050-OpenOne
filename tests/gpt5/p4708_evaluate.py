"""Score paired responses and top-two competition without using test predictions as labels."""
from p4708_causal import *
def stats(y,models,mu,ind=None):
    def sub(z):
        z=z.astype(float).copy()
        if ind is not None:
            for u in np.unique(ind):
                mask=ind==u
                z[mask]-=z[mask].mean(0)
        return z
    true=sub(y)
    denom=total(sq(true-sub(mu)))
    r={k:1-div(total(sq(true-sub(x))),denom)for k,x in models.items()}
    ans={'R':{k:ci(a)for k,a in r.items()},'gap':{},'pass':{},'den':float(denom[0])}
    for k in ['ctx14','mix14','ctx8','mix8']:
        diff={q:ci(r[k]-r[q])for q in ['ctx0','mix0','template','ctx14','mix14']}
        ans['gap'][k]=diff
        ans['pass'][k]=bool(r[k][0]>0 and min(diff[q][1]for q in ['template',k[:3]+'0'])>0)
    return ans
def third(x,y,rank=None):
    ii=np.arange(len(x))
    if rank is None:rank=np.argsort(-x,axis=1)
    winner=y.argmax(1);ranked=y[ii[:,None],rank]
    return dict(base=x.argmax(1),winner=winner,out=(rank[:,:2]!=winner[:,None]).all(1),
         boundary=ranked[:,2:].max(1)-ranked[:,:2].max(1),outside=rank[ii,2+ranked[:,2:].argmax(1)],
         flip=x.argmax(1)!=winner,lead=np.sort(x,axis=1)[:,-1]-np.sort(x,axis=1)[:,-2])
def detect(truth,pred,mask):
    t=truth['out']&mask;q=pred['out']&mask
    yy=pred['winner']==truth['winner']
    tp,fp,fn=[int(x.sum())for x in [q&t,q&~t,t&~q]]
    return dict(tp=tp,fp=fp,fn=fn,n=int(mask.sum()),positive=counts(t),idCorrect=int((t&q&yy).sum()),
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),F1=2*tp/max(2*tp+fp+fn,1),
        initialWinner=float((pred['base']==truth['base'])[mask].mean())if mask.any()else None,
        winner=float(yy[mask].mean())if mask.any()else None,flipCount=int((truth['flip']&mask).sum()),
        flipTP=int((truth['flip']&pred['flip']&mask).sum()),flipFP=int((~truth['flip']&pred['flip']&mask).sum()))
def evaluate(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    e=np.load(root/'endpoints.npz');out={}
    fit=dict(np.load(root/'pred.npz'))
    dyn=effects(np.load(root/'dynamic.npz'))
    code=np.array([r['frame']for i,r in enumerate(doc['binary'])if i%4<2])
    models={k[3:]:v for k,v in fit.items()if k.startswith('256')}
    for k,sl in ranges.items():
        for ind in [False,True]:
            out[k+('_ind'if ind else '')]=stats(dyn[:,sl],{n:v[:,sl]for n,v in models.items()},models['mean'][:,sl],code if ind else None)
    x=center(e['base'][256:].astype(float));y=center(e['14oF'][256:].astype(float))
    dx=center(e['14oP'][256:].astype(float))-x
    dr=center(e['14oR'][256:].astype(float))-x
    out['tri']={}
    t=third(x,y);ran=np.argsort(-x,axis=1)
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    a,b=pair(doc,cal,True)
    for lab in ['main','free']:
        w={k[3:]:v for k,v in fit.items()if k.startswith('288')}
        if lab=='free':w.update(dict(np.load(R/f'{tag}_free.npz')))
        pred={k:third(v[:,:11],v[:,11:22])for k,v in w.items()}
        aux={k:third(v[:,:11],v[:,11:22],ran)for k,v in w.items()}
        scores=out['tri'][lab]={}
        for key,true,method in [('base',x,lambda v:v[:,:11]),('full',y,lambda v:v[:,11:22]),
                                ('P',dx,lambda v:v[:,22:]),('R',dr,lambda v:v[:,11:22]-v[:,:11]-v[:,22:]),
                                ('shift',y-x,lambda v:v[:,11:22]-v[:,:11])]:
            forecasts={q:method(v)for q,v in w.items()}
            scores[key]=stats(true,forecasts,forecasts['mean'])
            i=np.arange(len(x));valid=a!=b
            def dist(z):return (z[i,a]-z[i,b])[...,None]*valid[:,None]
            scores[key]['signed']=stats(dist(true),{k:dist(v)for k,v in forecasts.items()},dist(forecasts['mean']))
        for label,candidates in [('boundary',pred),('oracle',aux)]:
            arr={n:val['boundary'][:,None]for n,val in candidates.items()}
            scores[label]=stats(t['boundary'][:,None],arr,arr['mean'])
        for label,mask in [('all',np.ones(len(x),bool)),('low',t['lead']<=1)]:
            scores[label]={k:detect(t,v,mask)for k,v in pred.items()}
        q=scores['all']['ctx14']
        scores['passes']=bool(q['positive'][0]>=20 and q['positive'][1]>=10 and min(q['precision'],q['recall'])>=.5 and scores['boundary']['pass']['ctx14'])
        if lab=='main':
            with (R/f'{tag}_events.jsonl').open('w',encoding='utf8')as f:
                for j in range(len(x)):
                    rec={key:dict(base=colors[v['base'][j]],winner=colors[v['winner'][j]],event=bool(v['out'][j]),gap=float(v['boundary'][j]))for key,v in [('actual',t),('main',pred['ctx14']),('mix',pred['mix14'])]}
                    print(json.dumps(dict(i=j+256,lead=float(t['lead'][j]),**rec)),file=f)
    write(R/f'{tag}_predicted.json',out)
    for name in ['common','receiver','gainDelta','gainDelta_ind']:
        s=out[name];print(tag,name,[round(s['R'][k][0],4)for k in ['template','ctx0','ctx8','ctx14','mix14']],s['pass']['ctx14'])
    for lab,s in out['tri'].items():
        print(tag,lab,[round(s[k]['R']['ctx14'][0],4)for k in ['base','full','P','R','shift','boundary']],s['all']['ctx14'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
