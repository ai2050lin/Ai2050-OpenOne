"""Two other attributes. No missing comparator contributes to identity evidence."""
from p4748_panel import *
from p4747_score import fate,mse
def arg(y,lab):return np.where(lab<11,y[...,:11].argmax(-1),11+y[...,11:].argmax(-1))
def score(k):
    it=read(R/'items.json');n=len(it);m=2*n;d=R/k
    doc=read(R/(k+'.json'));rows=doc['rows'];cols=np.array(doc['cols'])[:,0]
    ids=np.array([r['source']for r in it])
    lab=np.array([r['gold'] for r in rows[:m]])
    z=np.load(d/'natural.npz');y=z['logits'][0].reshape(2,m,-1)
    cur=arg(y,lab);exact=z['tokens'][0,:,0].reshape(2,m)==cols[lab]
    good=(cur==lab).reshape(2,n,2).all((0,2))
    a=np.load(prior/k/'qualified.npz');both=a['both'][ids]
    free=a['vocabHit'].all((0,1,3))[ids]&exact.reshape(2,n,2).all((0,2))
    x=np.load(d/'identity.npz');raw=x['logits'].astype(float)
    pred=arg(raw,lab);hit=pred==lab;top=x['tokens'][:,:,0]==cols[lab]
    s=np.load(d/'match.npz');pair=s['pairs'];r,w=pair.T
    assert np.array_equal(cur[1],pred[0]) and np.max(abs(y[1]-raw[0]))<.01
    assert max(max(Counter(v[v>=0]).values())for v in (r,w))<=3
    third=good&both
    tokens=[set(row['ids'][j]for j in row['N'])for row in rows[m:]]
    clean=np.array([not(tokens[j]&tokens[j+1])for j in range(0,m,2)])
    fam=np.array([v['family']for v in it])
    # Explicit name cues and source labels are for reporting only.
    cue=np.array([bool(re.search(r'\b(tree|bush|shrub|herb|vine)\b',v['names'][1].lower()))for v in it])
    def pairOK(b):return (r>=0)&b&b[r]
    def three(b):return pairOK(b)&(w>=0)&b[w]
    strict=three(third)
    sets=dict(assigned=r>=0,matched=(r>=0)&(w>=0),bothNames=good,allFacts=third,qualifiedPair=pairOK(good),calibratedTriple=three(s['score']==3),
        strictPair=pairOK(third),sameFamilyPair=pairOK(third)&(fam==fam[r]),thirdOnly=three(good),
        strict=strict,noOverlap=strict&clean,sameFamily=strict&(fam==fam[w])&(fam==fam[r]),free=three(free),
        noCue=strict&~cue&~cue[w]&~cue[r])
    E=np.where(lab[None]<11,mse(raw[:,:,:11]),mse(raw[:,:,11:]))
    unq=np.array([a['q']for a in it])
    def detail(mask):
        q=mask.repeat(2)
        if not q.any():return dict(n=0)
        if not (mask & (r>=0)).any():return dict(n=int(mask.sum()))
        if (mask & (r<0)).any():return dict(n=int(mask.sum()))
        t=fate(hit,1,q);b=fate(top,1,q);lost=q&hit[0]&~hit[1]
        win=np.flatnonzero(mask);seasons=Counter(vocab[it[j]['season']]for j in win)
        valid=q&(w>=0).repeat(2)
        j=valid&lost
        errors=E[:,q].mean(1).tolist()
        if (mask & (w<0)).any():
            for i in (4,8):
                errors[i]=None
                for obj in (t,b):
                    for label in ['rescued','added','total']:obj[label][i]=None
        return dict(n=len(win),season=seasons,recipients=win.tolist(),candidate=t,full=b,E=errors,
            lostRows=np.where(lost)[0].tolist(),trueOnly=np.where(j&hit[3]&~hit[4])[0].tolist(),otherOnly=np.where(j&~hit[3]&hit[4])[0].tolist(),
            stress=len(set(r[mask])-{ -1}),control=len(set(w[mask])-{-1}))
    result={}
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    for kind in ('fruit','habit'):
        a=unq==kind;v=a.repeat(2)
        detailsets={q:detail(a&b) for q,b in sets.items()}
        result[kind]=dict(n=int(a.sum()),sets=detailsets,correct=(cur[:,v]==lab[v]).sum(1).tolist(),free=exact[:,v].sum(1).tolist(),
             winners=[Counter(answers[j]for j in v0[v])for v0 in cur],gold=Counter(answers[j]for j in lab[v]),
             first=[Counter(tok.decode([int(j)],skip_special_tokens=False)for j in row[v]).most_common(10)for row in z['tokens'][0,:,0].reshape(2,m)])
        print(k,kind,[(q,h['n'])for q,h in detailsets.items()],flush=True)
    np.savez(R/(k+'_alias.npz'),hit=hit,top=top,lab=lab,pred=pred,E=E,caltest=cur,exact=exact,**sets)
    write(R/(k+'_identity.json'),result)
def joint():
    packs={k:np.load(R/(k+'_alias.npz')) for k in MODELS}
    items=read(R/'items.json')
    pairs=np.stack([np.load(R/k/'match.npz')['pairs']for k in MODELS])
    same=(pairs==pairs[:1]).all((0,2))
    facts={}
    for q in ['fruit','habit']:
        g=np.array([v['q']==q for v in items]);res={}
        for label in ['bothNames','allFacts','qualifiedPair','strictPair','thirdOnly','strict','free']:
            a=g&np.logical_and.reduce([p[label]for p in packs.values()])
            res[label]=dict(n=int(a.sum()),matched=int((a&same).sum()),ids=np.flatnonzero(a).tolist())
        facts[q]=res
    write(R/'joint.json',facts)
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:score(k)
    if all((R/(k+'_alias.npz')).exists() for k in MODELS):joint()
