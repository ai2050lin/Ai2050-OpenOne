"""Keep catalogue contrasts distinct from verified multi-name behavior."""
from p4730_score import *
screen=read(R/'screen.json')
cats=np.array([vocab.index(u['gold'])for u in screen])
bygenus=collections.defaultdict(list)
for i,u in enumerate(screen):bygenus[u['n'].split()[0]].append(i)
def majority():
    out={}
    for ids in bygenus.values():
        if len(ids)<4:continue
        for i in ids:
            c=collections.Counter(cats[j]for j in ids if i!=j)
            other,n=c.most_common(1)[0]
            if other!=cats[i] and n*3>=2*(len(ids)-1):
                out[i]=[j for j in ids if cats[j]==other]
    return out
def eligible(hit,nolex):
    ex=majority()
    contrast={}
    for g,ids in bygenus.items():
        vs=[i for i in ids if hit[i]]
        c=[[i,j]for i,j in itertools.combinations(vs,2)if cats[i]!=cats[j]]
        if c:contrast[g]=c
    good=[[i,j]for i,k in ex.items()if hit[i] for j in k if hit[j]]
    unchanged=[p for p in good if nolex[p].all()]
    return dict(pass_species=int(hit.sum()),pass_no_tokens=int((hit&nolex).sum()),pass_genera=len(contrast),
                pass_pairs=sum(len(z)for z in contrast.values()),n_exception=int(hit[list(ex)].sum()),
                confirmed_species=len(set(q[0]for q in good)),confirmed_genera=len(set(screen[q[0]]['n'].split()[0]for q in good)),
                examples=good,confirmed_no_tokens=unchanged,contrasts=contrast)
def assess(tag):
    doc=read(R/f'{tag}.json')
    d=R/tag
    z=np.load(d/'base.npy')[:,:11].astype(float)
    rows=doc['rows'][:len(z)]
    ids=[set(x['ids'][x['lo']:x['end']])for x in rows]
    idx=np.array(doc['screen']).reshape(-1,2,2)
    nolex=np.array([ids[u].isdisjoint(ids[v])for u,v in idx[:,:,0]])
    y=z[idx];top=y.argmax(-1)
    hit=top==cats[:,None,None]
    gold=y[np.arange(len(y)),:,:,cats]
    alt=y.copy()
    alt[np.arange(len(y)),:,:,cats]=-np.inf
    margin=gold-alt.max(-1)
    passes=(margin>0).all((1,2))
    res=eligible(passes,nolex)
    res['all_four_by_format']=hit.sum(0).tolist()
    res['n_species_eligible_catalogue']=len(majority())
    a=np.array(doc['idx']).reshape(N,2,2,2)
    g=np.array([[vocab.index(x['gold'])for x in p['pair']]for p in pairs])
    hits=z[a].argmax(-1)==g[:,None,None,:]
    distinct=np.array([[ids[u].isdisjoint(ids[v])for u,v in zip(m[0,0],m[1,0])]for m in a])
    same=np.isin(np.arange(N*4),coord(doc)).reshape(N,2,2).all((1,2))
    strict=hits.all((1,2,3))&distinct.all(1)&same&~diff
    raw=data(d,'own')
    gap=((raw[0,:,:,0]-raw[0,:,:,1])*.5).reshape(5,N,2,2,4,15)
    def compare(mask):
        if not mask.any():return dict(pairs=0)
        v=gap[:,mask].reshape(5,mask.sum(),2,-1)
        cs=(unit(v[:,:,0])*unit(v[:,:,1])).sum(-1)
        nm=['full','E','R','random1','random2']
        metrics={lab:(k,np.ones_like(k))for lab,k in zip(nm,cs)}
        for i in [3,4]:metrics['over_'+nm[i]]=(cs[0]-cs[i],np.ones_like(cs[0]))
        return dict(pairs=int(mask.sum()),genera=len(set(genus[mask])),score=stats(genus[mask],metrics))
    res['paired']={lab:compare(m)for lab,m in [('strict',strict),('fresh_strict',strict&fresh),('same',~diff),('same_equal',same&~diff),('diff',diff),('qualified_diff',diff&hits.all((1,2,3)))]}
    np.savez(d/'qualify.npz',passed=passes,top=top,margin=margin,nolex=nolex,pairs=hits,strict=strict,equal=same,noshare=distinct)
    write(d/'identity.json',res)
    print(tag,'species, genera, pairs, minority, corroborated, strict same',res['pass_species'],res['pass_genera'],res['pass_pairs'],res['n_exception'],res['confirmed_species'],strict.sum())
def joint():
    a=[np.load(R/tag/'qualify.npz')for tag in MODELS]
    out={}
    for size in (2,3):
        for combo in itertools.combinations(range(3),size):
            get=lambda nm:np.logical_and.reduce([a[k][nm]for k in combo])
            name='_'.join(list(MODELS)[k]for k in combo)
            b=eligible(get('passed'),get('nolex'))
            b['strict_same']=np.where(get('strict'))[0].tolist()
            b['qualified_diff']=np.where(get('pairs').all((1,2,3))&diff)[0].tolist()
            print(name,b['pass_species'],b['pass_genera'],b['pass_pairs'],b['n_exception'],b['confirmed_species'],len(b['strict_same']))
            out[name]=b
    write(R/'joint.json',out)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:assess(tag)
    if not sys.argv[1:]:joint()
