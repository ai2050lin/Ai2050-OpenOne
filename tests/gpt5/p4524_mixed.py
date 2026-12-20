"""Matched-name contrast on pre-existing P4516 unseen-to-discovery families, already exposed in P4521/23."""
from p4524_matched import *
MIX24=R24/'mixed'

def mixed24(q,log):
    items,qs,rows,ids,aux,m,f,tr,te,lookup,extra,tok=prefix24(q)
    pool=defaultdict(list)
    for k,v in enumerate(m['alt']):
        if v['kind']=='syn' and v['j'] in te:pool[v['j']].append(k)
    def priority(k):
        v=m['alt'][k];i=lookup[v['j']];seq=tok.encode(v['name'],add_special_tokens=False).ids
        a,b=[seq24(qs[4*i+t]) for t in range(2)]
        return bool(set(seq)&set(a+b)),seq[-1] in (a[-1],b[-1]),digest([4524,items[i]['code'],v['name']])
    ix=sorted(pool);sel=[min(pool[j],key=priority)for j in ix]
    alias=[m['alt'][k]['name']for k in sel];dis=np.array([not priority(k)[0] for k in sel])
    n=len(ix);owner=lookup[ix];y=m['y'][ix]
    need(n==164 and sum(map(len,pool.values()))==242 and all(items[a]['gold']==b for a,b in zip(owner,y)),'mixed names')
    alts=channels16(m)[2][sel][:,[1,4]]
    z=join16(m)
    tests={'alias':z[alts],'science':z[f[ix,0][:,[1,4]]],'common':z[f[ix,1][:,[1,4]]]}
    pred={k:winner15(v,q)for k,v in tests.items()}
    agree={k:np.where(w[:,0]==w[:,1],w[:,0],-1)for k,w in pred.items()}
    pairs=pairing21(dict(a=[items[i]for i in owner]),range(n));a,b=pairs.T
    need(len(pairs)>0,'within genus')
    x=alias;names=[v[k]for v in items for k in ('taxon','common')]
    rank={'chars':binary24(list(map(grams24,x)),list(map(grams24,names))).reshape(n,1,-1,2).max(3)}
    rank['tokens']=binary24([tok.encode(t,add_special_tokens=False).ids for t in x],[seq24(qs[4*i+t])for i in range(len(items))for t in (0,1)]).reshape(n,1,-1,2).max(3)
    log('old aliases',1,4)
    for h,(tag,l,pos)in enumerate([('name12',12,0),('answer34',34,3)]):
        X=old_pos24(qs,l,pos);Y=unit23(X-X[lookup[tr]].mean((0,2))[None,:,None,:]).mean(1)
        H=join16(m,l);center=B17(H[f[tr][:,:,[1,4]],pos]).astype(float).mean((0,1))
        V=unit23(B17(H[alts,pos]).astype(float)-center)
        rank[tag]=(V@Y.reshape(-1,5120).T).reshape(n,2,-1,2).max(3)
        log(tag,h+2,4)
    group=[group16(m,j) for j in ix]
    perm={k:shuffled24(np.ones(n,bool),y,v,group) for k,v in agree.items()}
    good={k:v==y for k,v in agree.items()};good['six']=np.logical_and.reduce(list(good.values()))
    hits={k:trial24(M,owner)[0]for k,M in rank.items()}
    summary=[];cases=[];different=y[a]!=y[b]
    for scope,mask in [('same',~different),('different',different),('differentNoTokens',different&dis[a]&dis[b])]:
        if not mask.any():continue
        i,j=a[mask],b[mask]
        row=dict(scope=scope,pairs=len(i),genera=len({group[r] for r in i}),families=len({group[r][0] for r in i}))
        ok=good['alias'][i]&good['alias'][j]
        for k,g in good.items():row[k+'Right']=int((g[i]&g[j]).sum())
        for k,v in tests.items():
            u=v[i,:,:11].astype(float)-v[j,:,:11].astype(float)
            contrast=u[np.arange(len(i)),:,y[i]]-u[np.arange(len(i)),:,y[j]]
            row[k+'Forward']=int((contrast>0).all(1).sum()) if scope!='same'else None
            row[k+'Backward']=int((contrast<0).all(1).sum()) if scope!='same'else None
        for k,h in hits.items():
            both=h[i]&h[j]
            row[k+'Top']=int(both.sum());row[k+'WithRight']=int((both&ok).sum())
        summary.append(row)
    for h,i in enumerate(owner):
        cases.append(dict(taxon=items[i]['taxon'],alias=x[h],genus=group[h][1],family=group[h][0],gold=inv.HUES[y[h]],disjoint=bool(dis[h]),
            **{k+'Top':bool(v[h])for k,v in hits.items()},**{k+'Right':bool(v[h])for k,v in good.items()},
            **{k+str(t):inv.HUES[w[h,t]]if w[h,t]>=0 else '?'for k,w in pred.items()for t in (0,1)}))
    archive20(MIX24,**rank,owner=owner,labels=y,pairs=pairs,**tests)
    log('old color contrast',4,4)
    return dict(n=n,disjoint=int(dis.sum()),perm=perm,hits={k:int(v.sum())for k,v in hits.items()},right={k:int(v.sum())for k,v in good.items()},
        limit='Reused 164 of 453, no new blind test. One old P4516 synonym per species. Dependent pairs, within-genus permutation only in variable genera. Primary purpose is to check testability of individual knowledge, not to qualify a probe.'),cases,summary

if __name__=='__main__':
    stage24(MIX24,mixed24,'After discovering 0 differing-color pairs in the 480, separately estimate available support from 242 old P4516 synonym rows on 164 of 453. Use same disjoint/last/hash priority, forms 1 and 4, same gallery, strict reference top and swapped pair contrast. Compare to 4096 within-variable-genus label permutations. Descriptive, no fitting or pooling.',[P24,J24,E24],['p4524_matched.py','p4524_joint.py','p4524_spill.py','p4524_extension.py','p4524_identity.py'])
