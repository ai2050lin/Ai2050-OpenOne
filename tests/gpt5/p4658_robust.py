"""Secondary robustness across same-language lexical overlap and held-out groups."""
from p4658_stats import *
def distinct():
    unique=both.copy()
    for tag in tags:
        rr=read(B/(tag+'.json'))[376::2]
        for j in range(2):
            words=[]
            for a in objects:
                r=rr[j*(len(rr)//2)+a['index']]
                words.append(set(r['ids'][r['start']:r['end']]))
            unique&=np.array([not w&words[i^1]for i,w in enumerate(words)])
    return unique
def robustness(tag):
    result=[]
    unique=distinct()
    p=stage(tag,2)
    y=dict(zip(read(p/'spec.json'),np.load(p/'y.npy').astype(float)))
    for j in range(2):
        loss={k:square(center(v[j]-y['native'][j]))for k,v in y.items()}
        e=loss['erase']
        actual=components(y['erase'][j],y['native'][j],y['plus'][j],y['minus'][j])
        observed=actual[:,1:]/e[:,None]
        forecasts=np.load(B/(tag+'_forecast.npy'))
        pred=forecasts[methods.index('h8'),j]
        terms={'R_quarter':(e-loss['quarter'],e),'vs_neg':(loss['negative']-loss['quarter'],e),
               'R_h8':(e-loss['h8'],e),'win_quarter':((e>loss['quarter']).astype(float),1),
               'win_h8_quarter':((loss['quarter']>loss['h8']).astype(float),1)}
        for i,k in enumerate(['A','B']):
            terms['pred_'+k]=(e*pred[:,i],e)
            terms['actual_'+k]=(e*observed[:,i],e)
        jackknife=[]
        for g in np.unique(groups[both]):
            keep=both&(groups!=g)
            def mean(v):return np.mean([v[keep&(groups==c)].mean() for c in set(groups[keep])])
            jackknife.append(1-mean(loss['quarter'])/mean(e))
        subsets['distinct']=unique
        result.append(dict(n=int(unique.sum()),cats=len(set(groups[unique])),omitRange=[min(jackknife),max(jackknife)],data=intervals(terms)))
    write(B/(tag+'_robust.json'),result)
if __name__=='__main__':
    for tag in tags:robustness(tag)
