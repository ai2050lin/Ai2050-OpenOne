"""Post hoc follow-up after the first long-template result.
Distinguish a smaller delivered displacement from less remaining error after A.
"""
from p4579_stats import *
def supplemental(x,ids):
    y=center11(x)
    def bs(v):return boot(v.reshape(N,4,-1).sum(1),ids)
    result={}
    for j in (0,2):
        def energy(t):return bs(mse(t))
        base=y[:,j,0];goal=y[:,2-j,0]
        scale=energy(goal-base)
        def comparison(idx):
            kv=y[:,idx,6];delta=y[:,idx,7]-kv;missing=goal-kv
            size=energy(delta);den=energy(missing)
            G=1-energy(delta-missing)/den
            cos=bs((delta*missing).mean(-1))/np.sqrt(size*den)
            return delta,dict(norm=np.sqrt(size/scale),resG=G,cos=cos,gain=G*den/scale)
        u,a=comparison(j);v,b=comparison(j+1)
        # At common KV, can forcing full-reference Q imitate the effect of changing A?
        h=y[:,j+1,6]-y[:,j,6]
        est=1-energy(h-u)/energy(h)
        align=bs((u*h).mean(-1))/np.sqrt(energy(u)*energy(h))
        stats=dict(beforeNorm=a['norm'],afterNorm=b['norm'],ratio=b['norm']/a['norm'],
           beforeRelG=a['resG'],afterRelG=b['resG'],relGdiff=a['resG']-b['resG'],
           beforeCos=a['cos'],afterCos=b['cos'],diffG=a['gain']-b['gain'],
           matchHistory=est,alignedToHistory=align,
           guideQ=1-energy(v-u)/energy(v))
        result[groups[j]]={k:ci(val)[0]for k,val in stats.items()}
    return result
def report79(f):
    x=scores79(f)
    out={k:supplemental(x,i)for k,i in splits.items()}
    save(O/f'contrast{f}.json',dict(data=out,code=sha(Path(__file__))))
    print(clock(),f,{g:{k:round(v[0],4) for k,v in d.items()}for g,d in out['all'].items()})
if __name__=='__main__':
    with threadpool_limits(limits=4):report79(int(sys.argv[-1]))
