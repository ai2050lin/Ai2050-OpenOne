"""Cross-check data, attach row controls, evaluate a fixed cross-name selector against lexical baselines."""
from p4563_measure import *
def examine(d,store):
    doc=read(D/'view/local/atlas.json');rows=doc['rows']
    dose=field('dose');snap=field('capture');X=snap['score'];power=dose['power'].astype(float)
    Z=dose['score'];hues=classify(Z[...,:11])
    require(np.array_equal(X[:,0],Z[:,0])and np.array_equal(X[:1336,0],field('window')['score'][:,0]),'bitwise')
    for term in ['invisible','replay']:require(not field('window')[term].any(),'window control')
    require(np.isfinite(snap['route']).all(),'route')
    for r in table('measure','paths'):
        if r['C']:require(abs(float(r['G'])-2*float(r['B'])+float(r['C']))<1e-8,'G')
    lookup={x['key']:x for x in table('measure','controls')}
    cases=defaultdict(list)
    for j,r in enumerate(rows):
        require(r['scores']==X[j].tolist(),'index alignment')
        s=power[j,0]
        err=float(abs(power[j,4:]/s-1).max())if s else None
        if not s:require(np.array_equal(X[j],np.repeat(X[j,:1],3,axis=0))and r['pos'][5]==r['pos'][4],'single')
        v=lookup.get(r['key'])
        if v:require(r['pred'][0]==int(v['actual']),'label')
        r.update(dose=hues[j,1:].tolist(),err=err,prior=int(v['prior'])if v else None,word=int(v['word'])if v else None)
        cases[panel(r)].append(r)
    totals=[]
    for name,lst in cases.items():
        valid=[r for r in lst if r['prior']is not None]
        totals.append(dict(panel=name,n=len(lst),coverage=len(valid),prior=sum(r['pred'][0]==r['prior']for r in valid),word=sum(r['pred'][0]==r['word']for r in valid)))
    doc.update(controlResult=sha(D/'dose/local/index.json'),measureResult=sha(D/'measure/local/index.json'))
    if store:save(d/'atlas.json',doc)
    else:require(read(d/'atlas.json')==doc,'derived data')
    # Prior = chance in the forced choice between same-genus same-color alternatives.
    k=kernel();w=k['wrong'];good=k['good'];ok=k['ok']&good&good[w]
    src=D/'capture/local'
    def native(stem):
        z=np.load(src/(stem+'.npy'),mmap_mode='r')[:1336,0]
        return (z.view(np.uint16).astype(np.uint32)<<16).view(np.float32)
    def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
    rep={'embedding':unit(np.load(src/'embedding.npy')[:1336]),'B0':unit(native('z0')),'L8':unit(native('hs8')),'L20':unit(native('hs20'))}
    out=[]
    for tag,mask in [('available',ok),('matched',ok&k['equal']),('strict',ok&k['strict'])]:
        i=np.flatnonzero(mask);fam=[rows[4*j]['family']for j in i]
        if not len(i):continue
        for a in [0,2]:
            for change in [0,1]:
                A=4*i[:,None]+a+np.arange(2)
                B=4*i[:,None]+(2-a)+(np.arange(2)^change)
                W=4*w[i,None]+(2-a)+(np.arange(2)^change)
                def lexical(j):
                    t=' '+rows[j]['label'].lower()+' '
                    return set(t[o:o+3]for o in range(len(t)-2))
                def sim(j,h):
                    l,r=lexical(j),lexical(h)
                    return len(l&r)/len(l|r)
                def win(v):return (v>0).astype(float)+.5*(v==0)
                word=win(np.array([sim(j,h)-sim(j,m)for j,h,m in zip(A[:,0],B[:,0],W[:,0])]))
                for key,x in rep.items():
                    def sim2(Y):return (x[A]*x[Y]).sum(-1,dtype=float).mean(-1)
                    margin=sim2(B)-sim2(W);hit=win(margin)
                    if key=='embedding':emb=hit
                    out.append(dict(scope=tag,n=len(i),anchor=['taxon','alias'][a//2],change=change,feature=key,
                        **intervals(fam,dict(hit=hit,margin=margin,word=word,overWord=hit-word,overEmb=hit-emb))))
    report(d,store,dict(baselines=totals,identity=out))
if __name__=='__main__':
    calc(protocol('audit',dict(SPEC,method='Technical self-check. Fixed nearest cosine over mean input embeddings, B0 z, L8 and L20 name end. Two-focus averaged similarities. Ties split. Same genus/color distractor P4560 assignment. Both directions same and changed focus; require beats both baselines and chance across directions and exact lengths to pursue. Observational only.'),['audit','measure'],['material','capture','view','dose','window','measure']),examine)
