"""Same-machine audit using raw score columns, alternative score equations and stored inventories."""
from p4524_mixed import *

def audit24():
    q=prior24()
    roots=[N24,G24,I24,E24,S24,J24,P24,MIX24]
    stages={k.name:check24(k)for k in roots}
    for r in roots:
        p=read(r/'offline_plan.json')
        need(p['snapshot']==q['snapshot'] and p['design']==q['design'] and all(stages[k]==v for k,v in p['inputs'].items()),'lineage')
    failures={}
    for tag in ['spill','spill_checked']:
        d=R24/tag/'local';v=read(d/'index.json')
        need(v['state']=='failed' and v['files']==src.inventory(d) and v['plan']==file_sha(d.parent/'offline_plan.json'),'unresolved')
        failures[tag]=[v['plan'],file_sha(d/'index.json')]
    print(parent.now(),'stages',len(stages),flush=True)
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    refs,probes,owner=selections24()
    E=np.load(E24/'local/panel.npz');A=np.load(AUX23/'local/panel.npz')
    V=np.load(S24/'local/panel.npz');F=np.load(A23/'local/panel.npz')
    T=np.load(P24/'local/panel.npz');M=np.load(MIX24/'local/panel.npz')
    need(len(refs)==len(set(owner))==480 and np.array_equal(E['owner'],owner) and np.array_equal(ids,V['ids']) and np.array_equal(ids,A['ids']),'order')
    def right(raw,y):
        return np.array([all(int(t[11])in q['design']['choices'][c] and t[13]>t[14] for t in line)for line,c in zip(raw,y)])
    def first(M,idx):
        target=M[np.arange(len(idx)),:,idx]
        return ((M>=target[:,:,None]-1.e-7).sum(-1)==1).all(1)
    hits={k:first(E[k],owner)for k in ['name12','answer34','static','terminal','chars','tokens']}
    ok=right(np.load(D24/'scores.npy').reshape(-1,2,16),E['gold'])
    need(np.array_equal(ok,(E['observed']==E['gold'][:,None]).all(1)),'score')
    for row in readcsv16(E24,'pairs.csv'):
        U=masks24(refs)[row['scope']]
        need(int(row['hits'])==hits[row['method']][U].sum(),'rank')
    for name,mask in masks24(refs).items():
        k=book(E24)['groups'][name]
        need(int(ok[mask].sum())==k['newBoth'] and int((hits['name12']&ok&mask).sum())==k['rankAndColor'],'answers')
    print(parent.now(),'rank and color',int(ok.sum()),flush=True)
    # Reconstruct each response with unnormalized fields, divide by length only after projection.
    old=[];fresh=[]
    for tag,l,pos in [('name12',12,0),('answer34',34,3)]:
        W=A[tag+'_W']
        def projection(Y):
            X=B17(Y).reshape(-1,5120).astype(float)
            return (X@W.T/np.sqrt((X**2).sum(1,keepdims=True))).T
        fresh.append(projection(np.load(D24/f'hs{l}.npy')[:,pos]).reshape(64,480,2))
        old.append(projection(join16(m,l)[f[tr][:,:,[2,3,4]],pos]).reshape(64,-1))
    product=fresh[0]*fresh[1];err=float(abs(product-V['product']).max());need(err<1.e-8,'raw projection')
    answers=[];covered=[];selected=[]
    table=[v for v in readcsv16(S24)if v['method']=='product']
    for i,j in enumerate(ids):
        own=owner==j;covered.append(bool(own.any()))
        peak=max(A['product_other'][i],abs(old[0][i]*old[1][i]).max(),abs(product[i,~own]).max())
        minval=min(A['product_target'][i],product[i,own].min(initial=np.inf))
        accepted=bool(peak<=.10 and minval>=.50);selected.append(accepted)
        need(table[i]['taxon']==items[j]['taxon'] and abs(peak-float(table[i]['totalMax']))<1.e-8 and str(accepted)==table[i]['availablePass'],'selector')
        if accepted:answers.append([items[j]['taxon'],covered[-1]])
    a,b=F['pairs'][F['stable']].T;test=np.array(covered);yes=np.array(selected)
    coverage=dict(withAlias=sum(covered),withAliasPass=int((test&yes).sum()),eligiblePairs=int((test[a]&test[b]).sum()),
        bothAliasPass=int((test[a]&test[b]&yes[a]&yes[b]).sum()),tested64=int((yes[a]&yes[b]).sum()))
    v=next(r for r in readcsv16(S24,'pairs.csv')if r['method']=='product')
    need(all(int(v[k])==c for k,c in coverage.items()),'pair protection')
    print(parent.now(),'protection',coverage,flush=True)
    i,j=T['pairs'].T;same=np.array([items[u]['gold']==items[v]['gold'] for u,v in T['pairs']])
    need(not (T['exists']&~same).any(),'new mixed references')
    stable=T['correct'][i]&T['correct'][j];last=np.array([seq24(qs[4*u+1])[-1]==seq24(qs[4*v+1])[-1]for u,v in T['pairs']])
    strict=np.array([items[u]['strict'] and items[v]['strict'] for u,v in T['pairs']])
    conditions=dict(same=same,different=~same,sameAllCorrect=same&stable,sameAllOldCorrect=same&stable,
        sameNoTokens=same&T['no'],sameNoTokensAndCommonLast=same&T['no']&last,sameStrict=same&strict)
    for row in readcsv16(P24,'pairs.csv'):
        isnew=row['origin']=='new';mask=conditions[row['scope']]
        if isnew:mask=mask[T['exists']]
        scores=T[('alias_'if isnew else '')+row['model']][mask]
        diff=scores[:,:,:2,None]-scores[:,:,None,2:]
        need(int(row['strictN'])==(diff>1.e-7).all((1,2,3)).sum() and int(row['reverseN'])==(diff< -1.e-7).all((1,2,3)).sum(),'matching')
    y=M['labels'];a,b=M['pairs'].T;diff=y[a]!=y[b]
    good={k:right(M[k],y)for k in ['science','common','alias']}
    good['six']=np.logical_and.reduce(list(good.values()))
    mixed=next(r for r in readcsv16(MIX24,'pairs.csv')if r['scope']=='different')
    check={k:int((ok0[a]&ok0[b]&diff).sum())for k,ok0 in good.items()}
    need(all(int(mixed[k+'Right'])==h for k,h in check.items()) and int(mixed['pairs'])==diff.sum(),'old mixed')
    for k,h in book(MIX24)['hits'].items():need(int(first(M[k],M['owner']).sum())==h,'reused ranks')
    out=dict(phase=4524,scope=MODE15,receipt=None,parent=H23,stages=stages,failures=failures,snapshot=q['snapshot']['model_snapshot'],
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4524_*.py'))},newBoth=int(ok.sum()),hits={k:int(v.sum())for k,v in hits.items()},
        productError=err,availablePassAndAliasSeen=answers,protection=coverage,matchingRows=len(readcsv16(P24,'pairs.csv')),oldDifferent=check,
        limit='Same machine. Supplementary natural questions, previously exposed species. No cross-node replication, interventions or claims about editing or capacity. No new differing-color congeneric pair.')
    p=R24/'audit.json'
    if not p.exists():save(p,out)
    need(read(p)==out,'audit')
    print(parent.now(),file_sha(p),err,answers,check,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):audit24()
