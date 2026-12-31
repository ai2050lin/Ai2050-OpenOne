"""Local read-back and recomputation from saved inputs and arms. No model forward."""
from p4762_atlas import *
from p4762_community import discover
def audit(k,rows,cases):
    d=R/k;doc=read(R/f'{k}.json');D=doc['model']['blocks'];a=doc['anchor']
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    fr=read(d/'freeze.json');assert fr['rank']==sha(d/'attribution.npz') and fr['graph']==sha(d/'communities.json')
    v=dict(np.load(d/'attribution.npz'));g=read(d/'communities.json')
    assert discover(v['unit'],v['score'],{j:v['m'+str(j)]for j in range(D-7,D)},D,int(v['width']),a)==g
    db=read(release/f'{k}.json');assert db['coAttribution']==g['edges'] and db['evidence']['scores']==sha(d/'scores.npz')
    assert set(db['groups']['P4762.C01']['ids'])==set(g['communities'][0]['members'])
    f=dict(np.load(d/'scores.npz'));nat=np.load(d/'natural.npz')
    assert (nat['ids'][:,0]==f['target']).all() and np.array_equal(f['ids'][:,0],f['ids'][:,1])
    assert np.max(np.abs(f['lp'][:,0]-f['lp'][:,1]))<1e-4
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    for i,r in enumerate(rows):
        c=json.loads(next(cases));assert c['row']==i and c['model']==k and c['source']==r and doc['seq'][i]==tk.encode(r['text']).ids
        if i<M:assert r['nextToken'][k]==f['reference'][i]
        for j,b in enumerate(A):
            tid,word,lp,kl=c['arms'][b]
            assert tid==f['ids'][i,j,0] and lp==f['lp'][i,j] and kl==f['kl'][i,j] and word==tk.decode([tid],skip_special_tokens=False)
    tri=np.load(d/f'B{D-6}.npz')
    gate=tri['gate'].astype(float);z=gate/(1+np.exp(-gate))*tri['up']
    np.testing.assert_allclose(z,tri['z'],atol=1e-4,rtol=1e-4)
    for j,m in g['group'].items():
        assert not set(m)&set(g['ctrl'][j]) and len(m)==len(g['ctrl'][j])
        h=np.load(d/f'B{j}.npz')
        for col,u in enumerate(m):
            a0=db['nodes'][f'B{j}/U{u}']['column']
            assert np.array_equal(h['members'][:,:,a0],h['community'][[0,5,6],:,col])
    rep=read(R/'conclusion.json')[k];p=f['lp'].astype(float)
    selectIDs=[];dif=[]
    for i in range(T,M):
        if i in read(d/'audit.json')['topChanges']:continue
        y=dict(zip(doc['arms'],p[i]))
        e=y['clean']-y['groupOff'];s=y['clean']-y['layerOff'];u=y['groupOnly']-y['layerOff']
        if e>.1 and y['groupCtrl']>y['groupOff'] and s>.1 and u>=.5*s and y['groupOnly']>y['ctrlOnly']:selectIDs.append(i)
        dif.append([e,s,u,y['groupCtrl']-y['groupOff'],y['groupOnly']-y['ctrlOnly'],y['routeGroup']-y['routeOff']])
    assert selectIDs==rep['covered'] and len(dif)==rep['n']
    for j,key in enumerate(['necessary','layer','recovery','vsControl','suffAdv','medGroup']):
        col=np.array(dif)[:,j]
        boot=np.random.default_rng(4762).integers(len(col),size=(4000,len(col)))
        np.testing.assert_allclose([np.mean(col),*np.percentile(col[boot].mean(1),[2.5,97.5])],rep['ci'][key],atol=1e-6)
    return dict(rows=N,contacts=len(g['edges']),nativeNodes=len(db['nodes']),newCandidates=len(g['communities']),
        covered=len(selectIDs),productMaxAbs=float(abs(z-tri['z']).max()),passReadback=True)
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    rows=read(R/'rows.json');assert len(rows)==N and len(set(r['text']for r in rows))==N
    assert len(set(tuple(r['text'].casefold().split()[:5]) for r in rows[:M]))==M
    with (R/'case_results.jsonl').open(encoding='utf8') as cases:
        result={k:audit(k,rows,cases) for k in MODELS};assert not cases.read()
    print(result);write(R/'audit.json',result)
