"""Fresh species behavior. Score absolute references with the same unique-token rule as P4524."""
from p4525_capture import *

def data25(q):
    need(book(G25)['scopePass'],'format')
    refs=members25();m=dict(a=refs);n=len(refs)
    fields=read(D25/'questions.json')
    z=np.load(D25/'scores.npy').reshape(n,2,2,16)
    y=np.array([inv.HUES.index(v['color']) for v in refs])
    w=winner15(z,q)
    need(all(v['i']==k//4 and v['code']==refs[k//4]['code'] and v['gold']==y[k//4] and v['order']==['NP','PN'][k%2] for k,v in enumerate(fields)),'alignment')
    old=readcsv16(M21)
    prior={v['family']for v in old if v['scope']=='discovery'}
    need(len({v['code']for v in old if v['scope']=='discovery'})==163,'discovery')
    f=np.array([v['family']for v in refs])
    held=~np.isin(f,list(prior))
    flags={k:np.array([v[k]=='True'for v in refs])for k in ['strong','strict','disjoint','cross','newFamily','outside5653']}
    common=np.array([v['kind']=='common'for v in refs]);rare=np.array([v['color']not in ('white','yellow')for v in refs])
    masks=dict(all=np.ones(n,dtype=bool),held=held,**flags,heldDisjoint=held&flags['disjoint'],strongDisjoint=flags['strong']&flags['disjoint'],
         common=common,disjointCommon=common&flags['disjoint'],syn=~common,nonWhiteYellow=rare)
    return m,fields,z,y,w,f,masks

def behavior25(q,log):
    m,fields,z,y,w,f,masks=data25(q);n=len(y)
    ok=w==y[:,None,None];correct=ok.all((1,2))
    stable=(w==w[:,:1,:1]).all((1,2))&(w[:,0,0]>=0)
    pairs=pairing21(m,range(n));a,b=pairs.T;diff=y[a]!=y[b];joint=correct[a]&correct[b]
    stats=[];cases=[];controls={}
    def word(i):return inv.HUES[i]if i>=0 else '?'
    for i,v in enumerate(m['a']):
        row={k:v[k] for k in ['code','family','genus','taxon','alias','color','kind','strong','disjoint']}
        cases.append(dict(**row,held=bool(masks['held'][i]),stable=bool(stable[i]),right=bool(correct[i]),
            sciNP=word(w[i,0,0]),sciPN=word(w[i,0,1]),aliasNP=word(w[i,1,0]),aliasPN=word(w[i,1,1])))
    log('absolute answers',1,3)
    strictPass=True
    for k,mask in masks.items():
        idx=np.flatnonzero(mask);N=len(idx)
        if not N:continue
        hit=mask&correct
        mixed=stats25([m['a'][i]for i in idx])
        supporting=stats25([m['a'][i]for i in np.flatnonzero(hit)])
        if k in ['strong','strongDisjoint','held']:
            strictPass &= supporting['mixedGenera']>=20 and supporting['mixedFamilies']>=10
        orient=mask[a]&mask[b]&diff
        nconst=sum(max(Counter(y[g]).values())for fam,g in bygen17(m,idx))
        nc=set()
        for _,g in bygen17(m,idx):
            if len(set(y[g]))>1:nc.update(g.tolist())
        eq=np.where(stable,w[:,0,0],-1)
        permutation=shuffled24(mask,y,eq,[group16(m,i)for i in range(n)])
        controls[k]=permutation
        r=dict(scope=k,**mixed,stable=int((stable&mask).sum()),correct=int(hit.sum()),uniqueCorrectGroups=int(len(set(y[hit]))),
               genusOracle=nconst,commonest=max(Counter(y[idx]).values()),bothScience=int(ok[idx,0].all(1).sum()),bothAlias=int(ok[idx,1].all(1).sum()),
               agreeScience=int(((w[idx,0,0]==w[idx,0,1])&(w[idx,0,0]>=0)).sum()),agreeAlias=int(((w[idx,1,0]==w[idx,1,1])&(w[idx,1,0]>=0)).sum()),
               namesNP=int(ok[idx,:,0].all(1).sum()),namesPN=int(ok[idx,:,1].all(1).sum()),
               matchedSpecies=len(nc),matchedCorrect=int(hit[list(nc)].sum())if nc else 0,
               differentPass=int((orient&joint).sum()),differentPassGenera=supporting['mixedGenera'],differentPassFamilies=supporting['mixedFamilies'],
               samePass=supporting['same'],samePassGenera=supporting['sameGenera'],mixedMDE=2.802/np.sqrt(mixed['mixedFamilies'])if mixed['mixedFamilies']else None)
        r['rate'],r['lo'],r['hi']=confidence24(correct[idx],f[idx])
        if nc:need(r['matchedCorrect']==permutation['right'],'subset shuffle')
        stats.append(r)
    log('conditional labels',2,3)
    archive20(V25,y=y,w=w,correct=correct,stable=stable,pairs=pairs,**masks)
    colors={}
    for c in sorted(set(y)):
        ix=y==c
        colors[word(c)]=dict(total=int(ix.sum()),correct=int((ix&correct).sum()),allPredicted=int(((w==c).all((1,2))).sum()))
    out=dict(correct=int(correct.sum()),perCell=ok.sum(0).tolist(),permutation=controls,colors=colors,gate=bool(strictPass),
        references=Counter(v['kind']for v in m['a']),different=int(diff.sum()),same=int((~diff).sum()),
        limit='Class priors are oracle counts on this cohort. Conditional label shuffle restricted to variable genera, species-weighted. NR top token or ties fail. No full completion or evidence of causal storage.')
    log('subsets',3,3)
    return out,cases,stats
if __name__=='__main__':
    stage25(V25,behavior25,'All species in measured mixed genera, report subsets including genera that stop being variable on restriction. Conditional permutation excludes constant genera. Compare original answer stability across names and orders, absolute and pair success. Prior 163 development families identified by P4521 materials. No threshold search.',[G25,N25],['p4525_capture.py'])
