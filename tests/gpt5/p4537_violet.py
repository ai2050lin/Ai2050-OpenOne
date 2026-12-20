"""Calibration from exposed development completions only. Held v is not observed to finish as violet."""
import p4524_base
from p4537_bound import *
V37=R37/'violet'
VIO37=dict(rule='Frozen 11-color pass unchanged. Separate hypothetical 12th label. Only v is given a hypothetical violet continuation. Score as distinct, folded to purple, folded to blue, or each prompt may choose either. Development actual observed completion separately. Preserve every tie and exposure. No chemical or botanical equivalence. No new execution.',
 aim='How much of the old first-token ceiling is a vocabulary artifact? Keep all allowed reference colors fixed. Distinct = own label, never accepted as a gold. OR folding is deliberately optimistic. Other nonmatching prefixes do not gain credit.')
def violet37(q,log):
    tokens=readcsv16(T37);dev=readcsv16(C35);m=panel28(M34);y=m['gold'];train=m['dev'];s=1<<y
    hu=bit37('purple');bl=bit37('blue');sep=2048
    sub=[v for v in tokens if v['dev']=='True']
    need(all(a['code']==b['code']and a['target']==b['label']for a,b in zip(sub,dev))and len(dev)==len(sub),'identity')
    selected=[r for r in dev if r['first']=='v']
    observed=Counter(v['word']for v in selected)
    v0=np.array(['v'in v['prefix'].split('|') for v in tokens]).reshape(-1,4)
    exact=np.array([v['prefix']=='v' for v in tokens]).reshape(-1,4)
    P=panel28(T37)['bound'];labels=dict(distinct=sep,purple=hu,blue=bl,either=hu|bl)
    rows=[];cases=[];bundle={}
    # Use prior canonical index for accepted words, including grey converted to gray.
    original=np.array([1<<int(v['full']) if int(v['full'])>=0 else 0 for v in dev])
    need(np.array_equal((original.reshape(-1,4)&s[train,None])>0,panel28(B35)['clean'].reshape(-1,4)[train]),'words')
    f=m['family'];g=m['gen'];view=frames37()
    for h,(key,add)in enumerate(labels.items()):
        A=P|(v0*add);bundle[key]=A
        Q=np.zeros_like(A)
        Q[train]=(original|(np.array([v['word']=='violet'for v in dev])*add)).reshape(-1,4)
        for name,z in [('prefix',A),('devWords',Q)]:
            good=(z&s[:,None])!=0
            for scope,(a,l)in view.items():
                if name=='devWords'and not scope.startswith('dev'):continue
                mask=train if scope.startswith('dev')else ~train
                hit=good[a].all((1,2))
                rows.append(dict(rule=key,source=name,scope=scope,total=len(hit),hits=int(hit.sum()),genera=len(set(g[a[hit,0]])),
                    families=len(set(f[a[hit,0]])),species=int(good[mask].all(1).sum()),questions=int(good[mask].sum())))
        log(key,h+1,len(labels))
    for loc,r in enumerate(tokens):
        if v0.ravel()[loc]:
            h,j=divmod(loc,4);nameIndex=4*int(train[:h].sum())+j
            cases.append(dict(index=loc,code=r['code'],view=r['view'],order=r['order'],dev=r['dev'],target=r['target'],prefix=r['prefix'],
                word=dev[nameIndex]['word']if train[h]else '',unique=bool(exact[h,j])))
    archive20(V37,**bundle)
    return dict(rule=VIO37,actual=dict(observed),devFirst=len(selected),heldUnique=int(exact[~train].sum()),
        heldIncludingTie=int(v0[~train].sum()),heldColour=Counter(r['target']for r in cases if r['dev']=='False')),cases,rows
if __name__=='__main__':stage37(V37,violet37,VIO37,[B37,T37],['p4537_bound.py','p4537_tokens.py','p4535_calibration.py'])
