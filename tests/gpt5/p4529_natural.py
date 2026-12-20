"""Can stable flower answers be attributed to genus alone? Exact conditional permutation null."""
import p4524_base
from p4529_bounds import *
N29=R29/'natural'
def law29(y,z):
    # Species with a valid stable answer only. Draw from the full set of labels
    # without replacement for those positions. Other positions need not be enumerated.
    from collections import Counter
    hist=Counter(y);labels=sorted(hist);start=tuple(hist[k] for k in labels)
    states={(start,0):1.};s=0
    for b in z:
        if b<0:continue
        nxt=defaultdict(float)
        for (left,hits),prob in states.items():
            for k,val in enumerate(left):
                if val:
                    after=list(left);after[k]-=1
                    nxt[(tuple(after),hits+int(labels[k]==b))]+=prob*val/(len(y)-s)
        s+=1;states=nxt
    f=np.zeros(s+1)
    for (_,hits),p in states.items():f[hits]+=p
    return f
def natural29(q,log):
    r,m=samples29();s=panel28(S29)
    raw=m['top'];y=m['gold'][:164];t=raw[:164]
    owner=s['owner'];first=t[:,0,0]
    agree=np.where((t==first[:,None,None]).all((1,2)),first,-1)
    allagree=np.array([first[j] if (raw[owner==j]==first[j]).all()else -1 for j in range(164)])
    need(np.array_equal(m['six'][:164],agree==y),'primary')
    family=np.array([x['family'] for x in r[:164]])
    genus=np.array([x['family']+'_'+x['genus']for x in r[:164]])
    strong=np.array([v['strong']=='True'for v in r[:164]])
    mixed=np.array([len(set(y[genus==g]))>1 for g in genus]);repeated=np.bincount(owner)>1
    scores=s['product_pass'];cases=[];rows=[];data=dict(mixed=mixed,stable=agree,full=allagree,repeat=repeated)
    for j,v in enumerate(r[:164]):
        own=y[genus==genus[j]];hist=np.bincount(own,minlength=11);rest=hist.copy();rest[y[j]]-=1
        cases.append(dict(code=v['code'],species=v['taxon'],genus=v['genus'],family=v['family'],reference=v['color'],
          stable=names16(agree[j:j+1]),six=agree[j]==y[j],allNames=allagree[j]==y[j],multiple=repeated[j],
          distinct=len(set(own)),same=int(rest[y[j]]),other=int(len(own)-hist[y[j]]),strong=strong[j],
          isolatedMinority=bool(hist[y[j]]<hist.max()),guard=scores[j]))
    for name,mask in dict(primary=np.ones(164,bool),multiColor=mixed,oneColor=~mixed,strongMixed=strong&mixed,
            multiple=repeated).items():
        for k,z in [('six',agree),('all',allagree)]:
            prob=np.array([1.]);expect=0.;classes=0;distinct=0;variable=[]
            for g in np.unique(genus[mask]):
                take=mask&(genus==g)
                law=law29(y[take],z[take])
                prob=np.convolve(prob,law)
                expect+=float((y[take,None]==z[None,take]).sum()/take.sum())
                classes+=int(len(set(y[take]))>1)
                if np.count_nonzero(law)>1:variable.append(g)
                distinct+=1
            hits=int((mask&(z==y)).sum());ix=np.arange(len(prob));err=abs(float(ix@prob)-expect)
            need(err<1.e-10 and abs(float(prob.sum())-1)<1.e-10,'law')
            name0=name+'_'+k;data[name0]=prob
            rows.append(dict(scope=name,condition=k,n=int(mask.sum()),genera=distinct,diverse=classes,
               families=len(set(family[mask])),informative=len(variable),stable=int((mask&(z>=0)).sum()),
               hits=hits,expected=expect,excess=hits-expect,upperTail=float(prob[hits:].sum()),
               referenceAndGuard=int((mask&(z==y)&scores).sum())))
        log(name,len(rows)//2,5)
    archive20(N29,**data)
    return dict(limit='Post hoc conditional exchangeability within family and genus. Exact by dynamic programming, not a causal test. StrongMixed restricts labels before permutation. Each owner counted once. All requires all available synonyms. Species, naming, token and source quality not exchangeable by design.'),cases,rows
if __name__=='__main__':
    stage29(N29,natural29,'Given no two six-correct species with different reference colors in the same genus, compare their count to the exact upper tail of within-genus shuffling with all logits held fixed. Include nonunique/unknown in denominator as failures. Repeat requiring all recorded aliases rather than one. Primary 164, genus mixed, same-reference-only, stronger mixed and repeated. No substitution for original gates.',[M29,S29,O29],['p4529_selectors.py','p4529_bounds.py'])
