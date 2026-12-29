"""P4738 held-out names and prompts, train only on P4737."""
from p4737_forecast import *
old37=R; extra=materials
R=P/'p4738'
materials=src/'p4738_material.txt'
def pool():
    prior=read(old33/'qwen.json')
    avoid={r['name'].casefold() for r in prior['train']+prior['rows']+read(old34/'glm.json')['rows']+read(old35/'glm.json')['rows']+read(old36/'glm.json')['rows']}
    pool={}
    avoid.update(r['name'].casefold() for r in read(old37/'glm.json')['rows'])
    for path in [materials,extra,mat]:
        for line in path.read_text('utf8').splitlines():
            c,f,*names=line.split('|')
            for n in names:
                if n.casefold()not in avoid and not any(w in n.lower() for w in vocab[:11]):
                    pool.setdefault(n.casefold(),(n,f,vocab.index(c),path.stem))
    print(len(pool));assert len(pool)>=288
    return [list(pool.values())[i] for i in np.random.default_rng(4738).permutation(len(pool))[:288]]
def panel7(tag,items):
    d=read(old37/f'{tag}.json');rows=[];tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for i,(name,family,gold,source) in enumerate(items):
        for f,(a,b,c) in enumerate([('Color index. Sample: ','\nThe usual hue of that ',' is "'),('Consider the following item: ','. What color is this ',' normally? Reply: "')]):
            text=a+name+b+'object'+c
            en=tok.encode(text)
            def span(l,r):return [j for j,(x,y)in enumerate(en.offsets)if l<y and r>x]
            N=span(len(a),len(a+name));role=span(len(a+name+b),len(text)-len(c))
            assert N and role and N[-1]<role[0]and role[-1]<len(en.ids)-1
            rows.append(dict(name=name,text=text,N=N,R=role,ids=en.ids,gold=gold,frame=f,family=family,group=i,source=source))
    print(tag,len(rows),Counter(r['source'] for r in rows),max(len(r['ids'])for r in rows))
    return dict(d,rows=rows,train=read(old37/f'{tag}.json')['rows'][:576])
if __name__=='__main__':
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    v=pool()
    for tag in MODELS:write(R/f'{tag}.json',panel7(tag,v))
    if 'seal'in sys.argv:
        files=[materials,extra,mat,objects,old33/'qwen.json',old34/'glm.json',old35/'glm.json',old37/'final.json',old37/'seal.json']
        assert read(R/'verified.json')==read(old37/'verified.json')
        hashes=read(old37/'final.json')['sha256']
        for tag in MODELS:
            for p in [old37/f'{tag}.json',*[old37/tag/f for f in ['forecast.npz','map.npz','meta.json','scores.npz','arms.json','project.npz']]]:
                assert sha(p)==hashes[str(p.relative_to(ROOT))];files.append(p)
            p=P/'p4732'/tag/'discover.npz'
            assert sha(p)==read(P/'p4732/final.json')['sha256'][str(p.relative_to(ROOT))]
            files.append(p)
        for f,v in {**hashes,**read(old37/'seal.json')}.items():
            if f.endswith('.py'):
                assert sha(ROOT/f)==v;files.append(ROOT/f)
        files.extend([R/'protocol.md',*R.glob('*.json'),*src.glob('p4738*.py')])
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
