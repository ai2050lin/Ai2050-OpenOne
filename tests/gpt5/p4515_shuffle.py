"""Fixed genus effects and complete within-genus reference-label permutations."""
from p4515_facts import *
PERM=R15/'shuffle'
PSPEC=dict(reason='After the 419 strict screen was inspected. A stable blue response can be a shared genus error. Hold all answers and the entire color histogram inside each genus fixed, reassign annotations among species in that genus. No new model evaluation or independent evidence.',
 primary='Among genera having >=2 reference colors, equally average percentage of species with all 4 unique full-vocabulary tops correct within a genus. Difference to exact expected value under every within-genus reassignment. Also per-question success. Keep invalid tops as misses. Main strata screen without ambiguous USDA codes and strict. Diagnostic single-grade-filter, unused and complete. No new threshold selection.',
 comparisons='Do same for hard local spelling, outside-family spelling, genus reference and an optimistic constant genus majority oracle (descriptive, cannot predict with held-out answers). Use top as earlier definition. Alternative known-color two-species assignment averaged over distinct-color pairs within genus. 4000 paired family cluster bootstrap on differences, seed4475. Label-permutation diagnostic uses 10000 within-genus shuffles seed4515, conditioned on exchangeability, not a randomized experiment. Require >=20 eligible genera and >=10 families, stable excess >=.05 with lower>0 above both shuffle and lexical excess, and p<.025 in both main strata for a strong item-level effect.',
 helpers={k:file_sha(HERE/k) for k in ['p4515_facts.py','p4515_comparators.py']})
def sets15(items):
    clean=np.array([not r['clash'] for r in items])
    return dict(clean=clean,strict=np.array([r['strict']for r in items]),all=np.ones(len(items),bool),
         unused=clean&np.array([r['unasked'] for r in items]),dominant=clean&np.array([r['dominant']for r in items]),
         multi=clean&np.array([r['multi']for r in items]))
def genus15(items,y,mask,diff=True):
    by=defaultdict(list)
    for i in np.flatnonzero(mask):
        v=items[i];by[v['family'],v['genus']].append(i)
    return [(k,np.array(a))for k,a in by.items() if len(a)>1 and ((len(set(y[a]))>1)==diff)]
def itemscore(a):
    # item x all response slots -> success for every possible reference in one pass
    return (a.reshape(len(a),-1,1)==np.arange(11))
def pairscore(z,labels):
    a,b0=np.triu_indices(len(z),1);keep=labels[a]!=labels[b0];a=a[keep];b0=b0[keep]
    return float(flips15(pairMargin15(z[np.stack([a,b0],1).ravel()],labels[np.stack([a,b0],1).ravel()])).mean())
def shuffle15(q,log):
    items,qs,raw,full,y=panels15(q);ctrl,_,_=baselines15(items)
    models=dict(stable=itemscore(full).all(1),single=itemscore(full).mean(1))
    models.update({k:itemscore(peak15(z)).all(1) for k,z in ctrl.items()})
    log('answers',1,7);rows=[];table=[];out={}
    for part,(name,ok) in enumerate(sets15(items).items()):
        sets=genus15(items,y,ok);g=len(sets);fam=np.array([k[0]for k,a in sets])
        rng=np.random.default_rng(4515)
        null=np.zeros((10000,2));results=[];nall=0
        for (family,genus),ix in sets:
            n=len(ix);nall+=n;z=y[ix];a=np.arange(n)
            perm=z[np.argsort(rng.random((10000,n)),axis=1)]
            one=dict(case=name+'_'+genus+'_'+family,family=family,genus=genus,n=n,
                oracle=float(np.bincount(z).max()/n),rank=pairscore(raw[ix,:,:,:11].astype(float),z))
            for j,(tag,x) in enumerate(models.items()):
                v=x[ix]
                obs=float(v[a,z].mean());chance=float(v[:,z].mean())
                if j<2:null[:,j]+=v[a[None,:],perm].mean(1)/g
                one[tag]=obs;one[tag+'Expected']=chance;one[tag+'Lift']=obs-chance
            results.append(one);rows.append(one)
        def arr(k):return np.array([v[k]for v in results],float)
        data=out[name]=dict(genera=g,n=nall,families=len(set(fam)),oracle=ci15(arr('oracle'),fam),rank=ci15(arr('rank'),fam))
        for j,k in enumerate(models):
            obs=ci15(arr(k),fam);gain=ci15(arr(k+'Lift'),fam)
            pv=float((1+(null[:,j]>=obs[0]-1.e-12).sum())/10001) if j<2 else None
            r=data[k]=dict(rate=obs,expect=float(arr(k+'Expected').mean()),gain=gain,p=pv,
                over=ci15(arr('stableLift')-arr(k+'Lift'),fam),rawDifference=ci15(arr('stable')-arr(k),fam))
            table.append(dict(scope=name,test=k,species=nall,genera=g,families=len(set(fam)),actual=obs[0],
                expected=r['expect'],gain=gain[0],low=gain[1],high=gain[2],p=pv))
        data['passed']=bool(g>=20 and data['families']>=10 and data['stable']['p']<.025 and
            all(a[0]>=.05 and a[1]>0 for a in [data['stable']['gain'],data['spelling']['over'],data['heldSpell']['over']]))
        log(name,part+2,7)
    return dict(results=out,passed=all(out[k]['passed'] for k in ['clean','strict'])),rows,table
if __name__=='__main__':stage15(PERM,shuffle15,PSPEC,[A15,G15,F15])
