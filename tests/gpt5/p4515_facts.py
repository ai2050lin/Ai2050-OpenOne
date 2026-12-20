"""Eligibility, per-species coverage, external controls, held family and completeness."""
from p4515_comparators import *
from p4515_screen import load15
from p4515_references import caps15
F15=R15/'facts'
FACTSPEC=dict(controls=BASELINE15,helper={k:file_sha(HERE/k) for k in ['p4515_comparators.py','p4515_references.py']},
  question='Which observations can support an individual-color test? Stable if all four full top-1 colors uniquely equal reference, including both forms x both names. Report species and genus counts before and after. Never deduct uncertain labels from the full sample. Also report mere repeated identical answer independently of truth. Group by reference and visibility. Leave an entire species panel of 2055 out when building priors; ties unresolved.',
  exception='Operational exception if >=3 same genus external neighbors, >50% share one different hue, excluding the entire screen and observed USDA conflicts. Same definition within family with >=10 members. Descriptive only. Count same and different-color genus eligibility on all stable species and separately on strict references. Require 20 genera >=10 families in each direction before moving beyond observation. No edit. Species weighted, bootstrap families.')
def panels15(q):
    stageindex15(G15,False);files15(DG,['questions.json','scores.npy'])
    items=[v for v in ref15() if v['screen']]
    questions=read(DG/'questions.json')
    need(len(questions)==len(items)*4 and all(r['code']==v['code'] and r['gold']==v['gold'] and r['name']==['taxon','common'][k%2] and
        r['form']==k//2 for i,v in enumerate(items) for k,r in enumerate(questions[4*i:4*i+4])),'layout')
    a=load15(questions).reshape(len(items),2,2,16)
    full=winner15(a,q);truth=np.array([v['gold']for v in items])
    return items,questions,a,full,truth
def facts15(q,log):
    items,qs,raw,full,y=panels15(q);n=len(items);f=np.array([v['family']for v in items])
    library=[v for v in ref15() if not v['screen'] and not v['clash']]
    ctrl,sup,n0=baselines15(items)
    need(n0==len(library),'scope')
    log('controls',1,3)
    yes=full==y[:,None,None];ok=yes.all((1,2))
    consistent=(full==full[:,:1,:1]).all((1,2))&(full[:,0,0]>=0)
    ties=(raw[...,13]==raw[...,14])
    keys=['multi','cross','strict','dominant','weak','clash','unasked']
    groups={key:np.array([bool(v[key]) for v in items]) for key in keys}
    groups['all']=np.ones(n,bool)
    groups['strictUnused']=groups['unasked']&groups['strict']
    groups['strictCross']=groups['strict']&groups['cross']
    groups['strictNonWhiteYellow']=groups['strict']&~np.isin(y,[9,10])
    groups['notStrict']=~groups['strict']
    groups['nonWhiteYellow']=~np.isin(y,[9,10])
    groups['history']=np.array([len(v['past'])>0 for v in items])
    for i in np.unique(y):groups['hue_'+inv.HUES[i]]=y==i
    # Empirical reference majority (no shrinkage for exception definition).
    flags={}
    for key,limit in [('genus',3),('family',10)]:
        h=defaultdict(Counter)
        for v in library:h[tuple(v[a] for a in (['family'] if key=='family' else ['family','genus']))][v['gold']]+=1
        def classify(v):
            c=h[tuple(v[a] for a in (['family'] if key=='family' else ['family','genus']))]
            if sum(c.values())<limit:return -1
            label,count=c.most_common(1)[0]
            return label if count*2>sum(c.values()) else -1
        a=flags[key]=np.array(list(map(classify,items)))
        groups[key+'Exception']=(a>=0)&(a!=y)
        groups[key+'Expected']=a==y
        groups[key+'StrictException']=groups['strict']&groups[key+'Exception']
    result={};summary=[];table=[];base={k:peak15(v) for k,v in ctrl.items()}
    log('classes',2,3)
    for k,sel in groups.items():
        size=int(sel.sum());ff=f[sel];s=sel&ok
        def cap(mask):return caps15([items[i] for i in np.flatnonzero(mask)])
        c0=cap(sel);c1=cap(s)
        score=ci15(ok[sel],ff);acc=ci15(average15(yes[sel]),ff) if size else None
        r=result[k]=dict(before=c0,after=c1,rate=score,acc=acc,consistent=int(consistent[sel].sum()),ties=int(ties[sel].sum()),
            stableByColor=dict(Counter(inv.HUES[a] for a in y[s])),byRegister=([int(x) for x in yes[sel].all(1).sum(0)] if size else []))
        c={}
        for z,hat in base.items():
            good=(hat[sel]==y[sel,None]).all(1)
            c[z]=dict(n=int(good.sum()),gain=ci15(ok[sel].astype(float)-good,ff))
        r['controls']=c
        summary.append(dict(group=k,n=size,stable=int(s.sum()),identical=r['consistent'],correct=int(yes[sel].sum()),ties=r['ties'],
            pairDiff=c0['diff'][0],stableDiff=c1['diff'][0],diffFamilies=c1['diff'][1],pairSame=c0['same'][0],stableSame=c1['same'][0],
            sameFamilies=c1['same'][1],**{z:a['n'] for z,a in c.items()}))
    for i,v in enumerate(items):
        def show(a):return ' '.join(inv.HUES[j] if j>=0 else '?' for j in a.ravel())
        table.append(dict(case=v['code'],family=f[i],genus=v['genus'],taxon=v['taxon'],common=v['common'],ref=inv.HUES[y[i]],
          labels=' '.join(k for k,sel in groups.items() if sel[i]),full=show(full[i]),stable=bool(ok[i]),ties=int(ties[i].sum()),
          peers=int(sup[i,1]),peerMode=show(flags['genus'][i:i+1]),familyMode=show(flags['family'][i:i+1]),
          **{'pred_'+k:show(a[i]) for k,a in base.items()}))
    allow=all(result['strict']['after'][k][0]>=20 and result['strict']['after'][k][1]>=10 for k in ['diff','same'])
    log('complete',3,3)
    return dict(nReference=n0,groups=result,eligible=allow),table,summary
if __name__=='__main__':stage15(F15,facts15,FACTSPEC,[A15,G15])
