"""Can geometry before B20 anticipate downstream alias specificity? Held-family models on exposed interventions."""
from p4558_base import *
from p4558_measure import split
def run(d,store):
    pairs=read(D/'materials/local/pairs.json');sub=doc()['subjects'];rows=frames()
    score=field('depth','scores');error=field('owner','truth')['error']
    family=np.array([p['family']for p in pairs]);core=np.array([p['part']=='old'for p in pairs])
    def spelling(p):
        a,b=p['ids']
        def span(i,j):
            s=rows[i*4+j];return s['ids'][s['pos'][4]:s['pos'][6]]
        def same(j):
            s,t=map(set,(span(a,j),span(b,j)))
            return len(s&t)/len(s|t)
        return [len(span(a,0)),len(span(a,1)),same(0),same(1)]
    def align(h,j):return score['h'+str(h)][j].mean(1)
    raw=np.array([spelling(p)for p in pairs])
    baseline=np.column_stack([raw,align(0,1)])
    conds=dict(embedding=baseline,early=np.column_stack([baseline,align(8,2)]),
        middle=np.column_stack([baseline,align(16,2)]),
        clean16=np.column_stack([baseline,align(16,1)]),
        change=np.column_stack([baseline,align(16,2)-align(16,0)]))
    groups=np.array([p['genus']for p in pairs])
    def weights(ix):
        ctr=Counter(groups[ix]);return np.array([1/ctr[x]for x in groups[ix]])
    rec=[];data={}
    for label,j in [('alias',3),('cross',5)]:
        e=error[:,j];bad=error[:,j+1];prefer=(bad-e)/(bad+e).clip(1.e-16)
        data[label+'Target']=prefer
        for key,x in conds.items():
            predicted=np.zeros_like(prefer);base=np.zeros_like(prefer)
            for f in sorted(set(family)):
                tr=core&(family!=f);te=family==f
                assert not set(family[tr])&set(family[te])
                X=x[tr];w=weights(tr)
                def norm(a):return (a-X.mean(0))/X.std(0).clip(1.e-8)
                X0=norm(X);avg=w@prefer[tr]/w.sum()
                coef=np.linalg.solve((X0.T*w)@X0+np.eye(X.shape[1]),(X0.T*w)@(prefer[tr]-avg))
                predicted[te]=avg+norm(x[te])@coef;base[te]=avg
            data[label+key]=predicted
            if key=='embedding':simple=predicted.copy()
            for g,i,agg in split(pairs,np.ones(len(pairs),bool)):
                err=(predicted[i]-prefer[i])**2
                old=(simple[i]-prefer[i])**2
                ref=(base[i]-prefer[i])**2
                rec.append(add(dict(**g,donor=label,method=key),agg,dict(mse=err,
                    winner=score49(prefer[i]*predicted[i]),always=score49(prefer[i])),
                    dict(vsBase=(ref-err,ref),gain=(old-err,old))))
    pack(d,'forecast.npz',data,store)
    check41(d,'performance.csv',rec,store)
if __name__=='__main__':
    spec=dict(SPEC,question="Exploratory held-family prediction, no independent blind claim. For 396 matched pairs use (wrong-own)/(wrong+own) on R-contrast squared errors pooled across both prompts/forms. Predict preference before B20, using token lengths/Jaccards, hs0, plus mean cross-register A-B cosine. Fixed ridge 1, genus weighting, leave a family out of old to predict old, all old to predict ext. Compare constant and spelling/embedding. 16 F diagnostic only. Require positive predictive gain and better than constant in both panels. CIs conditional on fitted outputs.")
    calc(protocol('forecast',spec,['forecast','measure','joint'],['depth','owner','materials']),run)
