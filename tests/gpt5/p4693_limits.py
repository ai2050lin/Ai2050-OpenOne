"""Secondary oracle diagnostics. Use observed outcomes only to localize prediction error."""
from p4693_score import *
def diagnose(tag):
    path,doc,z,p=load_data(tag)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    patched=center(z['dynamic'])
    eps=patched-y[j]
    results={}
    for name,sel in [('all',i>=0),('low',gap(y[j])<=1),('high',gap(y[j])>3)]:
        res={}
        for mode,natural,adjust in [('locked',p['natural'],p['epsilon']),('trueEps',p['natural'],eps),
            ('trueScores',y,p['epsilon']),('donor',y,0),('oracle',y,eps)]:
            estimate=natural[j]+adjust
            counts=assessment(y[i],y[j],patched,natural[i],natural[j],estimate,sel)
            counts['mae']=float(error(patched,estimate)[sel].mean())
            res[mode]=counts
        results[name]=res
        print(tag,name,[(k,a['strict'],a['hit'],a['thirdTP'],a['thirdFP'])for k,a in res.items()])
    # Fix donor and question, vary receiver over all three others.
    def by_donor(v):
        order=np.lexsort((i,j))
        return v[order].reshape(-1,3)
    follows=by_donor(win(patched)==win(y[j])).sum(1)
    distinct=by_donor(win(patched))
    noptions=np.array([len(set(row))for row in distinct])
    for key,sel in [('all',gap(y)>=0),('low',gap(y)<=1),('high',gap(y)>3)]:
        results[key]['donorCases']=dict(n=int(sel.sum()),variable=int((noptions[sel]>1).sum()),
            distribution=np.bincount(follows[sel],minlength=4).tolist())
    focus=z['focus']
    different=win(y[i[focus]])!=win(y[j[focus]])
    other=win(y[j[focus]])
    context=win(y[i[focus]])
    def effect(u):
        k=np.arange(len(focus))
        return u[k,other]-u[k,context]
    base=effect(y[i[focus]])
    modes={'dynamic':patched[focus],**{k:center(z[k])for k in ['fixed','input','equal','other','near']}}
    stats={}
    for mode,values in modes.items():
        diff=effect(values)-base
        stats[mode]=ci(diff[different],i[focus][different]//8)
    results['movement']=stats
    print('mixed',results['low']['donorCases'],results['high']['donorCases'])
    write(B/f'{tag}_limits.json',results)
if __name__=='__main__':diagnose(sys.argv[1])
