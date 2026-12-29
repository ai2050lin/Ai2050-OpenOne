"""Matched name pairs, fixed-format crossover, two independent question families."""
from p4740_panel import *
old40=R; R=P/'p4741'
def build():
    toks={tag:Tokenizer.from_file(str(folder/'tokenizer.json'))for tag,folder in MODELS.items()}
    def row(tag,r,j,k):
        a,b,c=[('Record: ','\nWhat is the typical color of this ','? Write one word: '),('Example: ','\nIn one word, give this ',"'s usual hue. Response: ")][k//2]
        n=r['name'];literal=a+n+b+'object'+c+['"',"'"][k%2]
        enc=toks[tag].encode(literal)
        def span(l,u):return [i for i,(x,y)in enumerate(enc.offsets)if x<u and y>l]
        return dict(name=n,family=r['family'],gold=r['gold'],group=j,frame=k,ids=enc.ids,text=literal,N=span(len(a),len(a+n)),R=span(len(a+n+b),len(a+n+b)+6))
    hist=read(old40/'qwen.json');cal=hist['cal'][::16]
    taken={r['name'].casefold() for r in hist['rows']+cal}
    cand=[]
    for k,n in [(4736,320),(4737,288),(4738,288)]:
        base=P/f'p{k}';rr=read(base/'qwen.json')['rows']
        risk=[]; stride=3 if k==4736 else 2
        for tag in MODELS:
            x=np.load(base/tag/'scores.npz')['logits'][0,:stride*n].reshape(n,stride,11)[:,:2].reshape(-1,11)
            risk.append(np.diff(np.sort(x)[:,-2:]).reshape(n,2).min(1))
        for j in range(n):
            r=rr[stride*j]
            assert r['name']==rr[stride*j+1]['name']
            name=r['name'].casefold()
            if name not in taken and not any(c in name for c in vocab[:11]):
                cand.append((np.mean(risk,0)[j],r,k));taken.add(name)
    groups={}
    for risk,r,k in sorted(cand,key=lambda x:x[0]):
        key=tuple((len(v['ids']),tuple(v['N']),tuple(v['R'])) for tag in MODELS for f in [0,2] for v in [row(tag,r,0,f)])
        groups.setdefault(key,[]).append((risk,r,k))
    pairs=[(a,b)for bucket in groups.values()for a,b in zip(bucket[::2],bucket[1::2])]
    print(len(cand),len(pairs)); pairs=sorted(pairs,key=lambda ab:ab[0][0]+ab[1][0])[:320]
    assert len(pairs)==320
    rng=np.random.default_rng(4741);rng.shuffle(pairs)
    for tag in MODELS:
        cc=[row(tag,r,j,k)for j,r in enumerate(cal)for k in range(4)]
        rows=[dict(row(tag,r,j*2+u,2*(j%2)+f),phase=phase,screen=float(risk)) for j,pair in enumerate(pairs)for u,(risk,r,phase)in enumerate(pair)for f in [0,1]]
        for rr in [cc,rows]:
            for i,r in enumerate(rr):
                assert r['N']and r['R']and r['N'][-1]<r['R'][0]<len(r['ids'])-1
                assert r['ids'][:-1]==rr[i^1]['ids'][:-1]and r['ids'][-1]!=rr[i^1]['ids'][-1]
                if rr is rows:
                    b=rr[i^2]
                    assert (len(r['ids']),r['N'],r['R'],r['frame'])==(len(b['ids']),b['N'],b['R'],b['frame'])
        print(tag,len(rows),max(len(r['ids']) for r in rows),Counter(r['phase']for r in rows))
        write(R/(tag+'.json'),dict(model=describe(tag),cal=cc,rows=rows,cols=hist['cols']if tag=='qwen'else read(old40/(tag+'.json'))['cols']))
if __name__=='__main__':
    check_write(R,8<<30);assert not(R/'seal.json').exists()
    build()
    if 'seal'in sys.argv:
        hashes={}
        def add(p):
            k=str(p.relative_to(ROOT));h=sha(p)
            if k in hashes:assert hashes[k]==h
            hashes[k]=h
        for phase in [4736,4737,4738,4740]:
            d=P/('p'+str(phase));meta=read(d/'final.json')['sha256']
            for key,h in meta.items():
                p=ROOT/key
                if p.name in ['scores.npz','qwen.json','rows_map.npz','rows_early.npz','rows_arms.json'] or phase==4740 and p.suffix=='.py':
                    if p.parent.name=='reference':continue
                    assert sha(p)==h,key
                    hashes[key]=h
        for key,h in read(old40/'seal.json').items():
            if key.endswith('.py'):assert sha(ROOT/key)==h;hashes[key]=h
        assert read(R/'verified.json')==read(old40/'verified.json')
        for p in [*src.glob('p4741*.py'),*R.glob('*.json'),R/'protocol.md']:add(p)
        write(R/'seal.json',hashes)
