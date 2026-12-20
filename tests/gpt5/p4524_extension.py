"""Previously unmeasured queries: 2055-way alias identification, behavior scored separately."""
from p4524_identity import *

def selections24():
    refs=[r for r in readcsv16(N24)if r['selected']=='True']
    rows=read(D24/'questions.json')
    need(all(r['synonym']==v['noun']==w['noun'] and r['code']==v['code']==w['code'] and seq24(v)==seq24(w)
             for r,v,w in zip(refs,rows[::2],rows[1::2])),'N24 vs capture')
    owner=np.array([int(v['i'])for v in refs])
    return refs,rows,owner

def masks24(ref):
    def flag(k):return np.array([r[k]=='True'for r in ref])
    dis=flag('disjoint');fresh=flag('newFamily');same=flag('sameLast')
    return dict(all=np.ones(len(ref),bool),disjoint=dis,overlap=~dis,newFamily=fresh,both=dis&fresh,
                sameLast=same,differentLast=~same,sameEpithet=flag('sameEpithet'),strict=flag('strict'),
                rare=np.array([r['color']not in ('white','yellow')for r in ref]),anchor64=flag('target64'))

def extension24(q,log):
    need(book(G24)['scopePass'],'answer scope')
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    refs,probes,owner=selections24()
    r=len(refs);n=len(items)
    oldseq=[seq24(qs[4*j+k])for j in range(n)for k in (0,1)]
    newseq=[seq24(v) for v in probes[::2]]
    oldnames=[v[k]for v in items for k in ('taxon','common')]
    newnames=[v['noun']for v in probes[::2]]
    E={}
    E['terminal']=np.equal.outer([v[-1]for v in newseq],[v[-1]for v in oldseq]).reshape(r,1,n,2).max(3).astype(float)
    for label,U,V in [('chars',list(map(grams24,newnames)),list(map(grams24,oldnames))),('tokens',newseq,oldseq)]:
        E[label]=binary24(U,V).reshape(r,1,n,2).max(3)
    log('lexical',1,5)
    for j,(label,l,pos) in enumerate([('static',0,0),('name12',12,0),('answer34',34,3)]):
        name=f'hs{l}.npy'
        X=old_pos24(qs,l,pos)
        training=X[lookup[tr]].mean((0,2))
        Y=unit23(X-training[None,:,None,:]).mean(1)
        H=join16(m,l);anchor=B17(H[f[tr][:,:,[1,4]],pos]).astype(float)
        need(np.array_equal(anchor[:,:,0],X[lookup[tr],1]),'matched register')
        center=anchor.mean((0,1))
        V=unit23(B17(np.load(D24/name)[:,pos]).reshape(r,2,-1).astype(float)-center)
        E[label]=(V@Y.reshape(-1,5120).T).reshape(r,2,n,2).max(3)
        log(label,2+j,5)
    gold=np.array([items[j]['gold']for j in owner])
    score=np.load(D24/'scores.npy').reshape(r,2,16)
    observed=winner15(score,q)
    raw=po.load15(qs).reshape(n,2,2,16)
    known=winner15(raw[owner,1],q)
    correct=(observed==gold[:,None]).all(1)
    repeat=(known==gold[:,None]).all(1)
    NAMES=list(E);hits={};values={};cases=[];summary=[]
    fam=np.array([v['family']for v in refs])
    rivals=np.array([[b['genus']==v['genus']and b['family']==v['family'] for b in items]for v in refs])
    need(rivals[np.arange(r),owner].all(),'genus')
    has=rivals.sum(1)>1
    for label,T in E.items():
        ok,rank,selfv,other=trial24(T,owner);hits[label]=ok
        consistent=trial24(np.where(rivals[:,None],T,-np.inf),owner)[0]
        values[label]=(rank,selfv,other,consistent)
    for j,v in enumerate(refs):
        def lab(k):return inv.HUES[int(k)]if k>=0 else '?'
        row=dict(taxon=v['taxon'],synonym=v['synonym'],family=v['family'],genus=v['genus'],disjoint=v['disjoint'],sameLast=v['sameLast'],newFamily=v['newFamily'],
            gold=v['color'],science=lab(known[j,0]),common=lab(known[j,1]),NP=lab(observed[j,0]),PN=lab(observed[j,1]),oldRight=bool(repeat[j]),
            bothRight=bool(correct[j]),genusRival=bool(has[j]))
        for label in NAMES:
            V=values[label]
            row.update({label+'Rank':int(V[0][j]),label+'Gap':float(V[1][j]-V[2][j]),label+'SameGenus':bool(V[3][j])if has[j]else ''})
        cases.append(row)
    stats={};pass24=True
    for scope,mask in masks24(refs).items():
        families=fam[mask];num=len(set(families));U=mask&has
        stats[scope]=dict(n=int(mask.sum()),families=num,genera=len({(x['family'],x['genus'])for x,b in zip(refs,mask)if b}),
            approximateMDE=2.802/np.sqrt(num)if num else None,oldBoth=int(repeat[mask].sum()),newBoth=int(correct[mask].sum()),
            allFour=int((repeat&correct&mask).sum()),uniformYellow=int(((gold==inv.HUES.index('yellow'))&mask).sum()),
            uniformWhite=int(((gold==inv.HUES.index('white'))&mask).sum()),topConsistency=int(((observed[:,0]==observed[:,1])&(observed[:,0]>=0)&mask).sum()),
            rankAndColor=int((hits['name12']&correct&mask).sum()),colorDistribution=dict(Counter(inv.HUES[k]for k in gold[mask])))
        for label,ok in hits.items():
            row=dict(scope=scope,method=label,n=int(mask.sum()),hits=int(ok[mask].sum()),congeners=int(U.sum()),within=int((U&values[label][3]).sum()),families=num)
            for key,X in [('rate',ok),('vsChars',ok.astype(float)-hits['chars']),('vsTokens',ok.astype(float)-hits['tokens'])]:
                row[key],row[key+'Lo'],row[key+'Hi']=confidence24(X[mask],families)
            summary.append(row)
            if label=='name12'and scope in ('disjoint','newFamily'):
                pass24 &= bool(num>=10 and stats[scope]['genera']>=20 and all(row[k]>.05 and row[k+'Lo']>0 for k in ['vsChars','vsTokens']))
    archive20(E24,**E,owner=owner,observed=observed,known=known,gold=gold)
    log('evaluation',5,5)
    return dict(groups=stats,passed=pass24,limit='Gallery images are always old names in name-first layouts, each query is an additional synonym. No target name used at test except as a candidate in a fixed, uniformly scored gallery. NP/PN answers are first-token groups not full completions. Official aliases may be rare or historical. No measurement of editing.'),cases,summary

if __name__=='__main__':
    stage24(E24,extension24,'Frozen prior local USDA roster, disjoint and new family primary per plan. Same-genus contrast is scored only when an actual rival exists, not a conditional feature. Uniform white and yellow are score controls. Full bank versus spelling under identical prompts. Additional measures descriptive.',[N24,G24],['p4524_identity.py'])
