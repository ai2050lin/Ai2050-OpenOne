"""Exploration added after Qwen training examples. Do not promote to confirmatory gates."""
from p4749_score import *
def extras(k):
    d=read(R/(k+'.json'));n=len(d['test'])//2
    score=np.load(R/k/'test.npz')['logits'][:,n:].astype(float)
    z=score[1:17];base=e55(z[0]-score[0]).mean()
    pred=np.load(R/k/'forecast.npz')
    def compare(a,b,u):
        real=z[a+b+u];add=z[a+u]+z[b+u]-z[u]
        J=real-add
        eco=e55(add-score[0]);actual=e55(real-score[0])
        ef=e55(J)
        def p(f):
            def val(j):return f[n:,j-1] if j else 0
            return val(a+b+u)-val(a+u)-val(b+u)+val(u)
        risk={key:float(e55(J-p(pred[key])).mean())for key in pred.files}
        return dict(actual=100*(1-actual.mean()/base),added=100*(1-eco.mean()/base),ratio=100*ef.mean()/base,
          effect=interval(100*(eco-actual)/base),forecast={key:100*(1-x/risk['mean'])for key,x in risk.items()},zero=100*(1-risk['global']/ef.mean()))
    summary={name:compare(*params)for name,params in dict(name=(1,2,0),nameAfterTail=(1,2,12),question=(4,8,0),
        questionAfterName=(4,8,3),acrossZones=(3,12,0),bothV=(2,8,0),bothK=(1,4,0)).items()}
    clean=flags(d)[n:]
    label=np.array([r['gold']for r in d['test'][n:]])
    h=score.argmax(2)==label
    # Remove every pairwise contrast involving the target colour, not only its own logit.
    rem=score[:,np.arange(n)[:,None],np.argsort(np.arange(11)[None,:]==label[:,None])[:,:10]]
    nongold=(center(rem-rem[0])**2).sum(2)*2/9
    idx=np.arange(n)
    alias={}
    for i in [17,19,21,25]:
        diff=e55(score[i+1]-score[0])-e55(score[i]-score[0])
        pick=h[0]&~h[1]
        alias[i]=dict(trueOnly=int(sum(pick&h[i]&~h[i+1])),otherOnly=int(sum(pick&~h[i]&h[i+1])),cleanGap=float(diff[clean].mean()),excludingGold=interval(nongold[i+1]-nongold[i]))
    summary['alias']=alias
    # Outcome under matched family and less frequent colours. No adaptive retraining.
    items=read(R/'items.json')['test']
    group={}
    for tag,cond in [('minority',lambda x,y:x['color']not in ('yellow','white')),('genus',lambda x,y:x['g']==y['g']),
                  ('family',lambda x,y:x['f']==y['f']),('outside',lambda x,y:x['f']!=y['f'])]:
        ids=np.repeat([cond(v,items[i^1])for i,v in enumerate(items)],2)
        E=e55(score[:,ids]-score[0,ids]).mean(1)
        g=target(score[:,ids])
        risks={key:float(e55(g-pred[key][n:][ids]).mean()) for key in pred.files}
        group[tag]=dict(n=int(ids.sum()),removed=(100*(1-E/E[1])).tolist(),forecast={key:100*(1-u/risks['mean'])for key,u in risks.items()})
    summary['groups']=group
    write(R/(k+'_explore.json'),summary)
    return summary
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:
        d=extras(k);print(k,d['name'],d['alias'][21])
