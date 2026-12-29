"""Post-hoc paired check: cross the two questions within the very same sets of items."""
from p4697_alignment import *
def run(tag):
    doc,z,p=get(tag)
    i,j=np.array(doc['edges']).T
    g=i//8
    y=center(z['base'])
    ref=center(z['dynamic'])-y[i]
    def sq(x):return (x*x).sum(1)
    den=sq(ref)
    score={k:den-sq(center(z[k])-y[i]-ref)for k in windows}
    out={}
    def totals(v):
        return v.reshape(-1,2,12).sum(2)
    w=totals(den)
    a=np.arange(len(w))
    sample=np.random.default_rng(4697).integers(len(a),size=(4000,len(a)))
    for key,value in score.items():
        x=totals(value)
        block={}
        for name,take in [('discovery',a%3==0),('held',a%3!=0),('all',a>=0)]:
            block[name]=(x[take].sum(0)/w[take].sum(0)).tolist()
        out[key]=block
    contrast=totals(score['end6']-score['end12'])
    point=contrast.sum(0)/w.sum(0)
    boot=contrast[sample].sum(1)/w[sample].sum(1)
    out['withinDelta']=[float(point[1]-point[0]),*np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist()]
    out['withinSignChange']=[int(np.sum(contrast[:,k]>0))for k in (0,1)]
    # Remove common shifts in each frame. Never count this as a forecast.
    def demean(x):
        v=x.reshape(-1,2,4,11)
        return (v-v.mean((0,2),keepdims=True)).reshape(-1,11)
    out['demeaned']={k:float(error(demean(p[k]),demean(y)).mean())for k in ['h0natural','h14natural','plainnatural','natural']}
    assert abs(out['demeaned']['plainnatural']-out['demeaned']['natural'])<1e-9
    out['byframe']={k:[float(error(p[k],y).reshape(-1,2,4)[:,n].mean())for n in (0,1)]for k in ['natural','h14natural','plainnatural']}
    out['energyRatio']=float(w[:,1].sum()/w[:,0].sum())
    write(R/f'{tag}_paired.json',out)
    print(tag,out)
if __name__=='__main__':
    for tag in MODELS:run(tag)
