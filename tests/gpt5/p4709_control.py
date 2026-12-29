"""Post-hoc controls for weak natural reference and comparing the three models on the same items."""
from p4709_score import *
def extract(tag):
    rows,A,pref,y,init,sur=load(tag)
    x=center(A['y'])
    idx=np.arange(len(pref));other=idx^1
    nat=x[0];opp=nat[other]
    eligible=pref!=pref[other]
    diff=opp-nat;den=(diff**2).sum(-1)
    dot=lambda a:((a-nat)*diff).sum(-1)
    correct=nat.argmax(-1)==pref
    g=eligible.reshape(48,8)[:,0]
    def pooled(v):
        def cluster(h):return h.reshape(48,4,2).sum(-1)[g]
        a=cluster(v);b=cluster(den)
        return [ci(i,j)for i,j in zip(a.T,b.T)]
    u=dot(x[6]);v=dot(x[2])
    obs=dict(throughH=pooled(u),throughV=pooled(v),VoverH=pooled(v-u),
        throughBoth=pooled(dot(x[8])),remain=pooled(((x[8]-opp)**2).sum(-1)),
        groups=int(g.sum()),eligible=eligible,correct=correct&correct[other]&eligible,
        raw=margins(x[6],pref)-margins(x[2],pref),redirection=x[8].argmax(-1)==pref[other])
    return obs
if __name__=='__main__':
    p={t:extract(t)for t in MODELS}
    allDiff=np.logical_and.reduce([v['eligible']for v in p.values()])
    allNatural=np.logical_and.reduce([v['correct']for v in p.values()])
    result={}
    for t,e in p.items():
        z={k:v for k,v in e.items()if not isinstance(v,np.ndarray)}
        z['common']=[]
        for k in range(4):
            mask=allDiff&(np.arange(384)//2%4==k)
            matched=allNatural&mask
            z['common'].append(dict(n=int(mask.sum()),agreement=int(matched.sum()),advantage=ci(e['raw'][mask].reshape(-1,2).mean(1)),redirect=int(e['redirection'][matched].sum())))
        result[t]=z
        print(t,'V-H shared cohort',[round(d['advantage'][0],2)for d in z['common']],'normalised',[round(c[0],3)for c in z['VoverH']])
        print('both',[round(c[0],3)for c in z['throughBoth']],'remaining SSE',[round(c[0],3)for c in z['remain']])
    write(R/'common.json',result)
    print('shared n',allDiff.sum(),'agreement',allNatural.sum())
