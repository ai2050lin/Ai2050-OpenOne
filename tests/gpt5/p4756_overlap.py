"""Additional sensitivity checks for exact cue repeats and previous vocabulary."""
from p4756_score import *
def overlap(k):
    d=read(R/(k+'.json'))['rows'];r=read(R/'rows.json')
    seen={x.get('name') for p in [old,prev,prior,prior55]for x in read(p/'rows.json')if x.get('task')==4}
    ids=np.arange(TRAIN,N,2)
    def fresh(i):
        cue={t for j in [i,i+1]for t in d[j]['ids'][-11:-9]}
        return not cue&{v for j in [i,i+N]for v in d[j]['suffix'][:2]}
    clean=np.array([fresh(i)for i in ids])
    unseen=np.array([r[i]['word'] not in seen for i in ids])
    z=np.load(R/(k+'_matrix.npz'))
    x=z['original'];a=z['axes']
    def subset(sel):
        family=ids//8
        g=np.unique(family[sel])
        def avg(v):
            m=np.array([v[sel&(family==h)].mean()for h in g])
            q=np.random.default_rng(4756).choice(m,(2000,len(m))).mean(1)
            return [float(m.mean()),*np.quantile(q,[.025,.975]).tolist()]
        return dict(n=int(sel.sum()),families=len(g),rows=ids[sel].tolist(),
           double=[int(((y[0]>abs(y[1]))&sel).sum())for y in x],
           **{s:avg(z[s])for s in ['realVsWrong','realVsIt','damage','vsControl','moreWrong','moreIt','rescue','shuffle']})
    out=dict(nonoverlap=subset(clean),overlap=subset(~clean),unseen=subset(unseen),freshClean=subset(clean&unseen))
    write(R/(k+'_overlap.json'),out)
    print(k,[(tag,v['n'],v['families'],v['double'],np.round(v['realVsWrong'],3))for tag,v in out.items()])
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:overlap(k)
