"""P4737 held-out names and prompts, train only on P4736."""
from p4736_predict import *
old36=R
R=P/'p4737'
materials=src/'p4737_material.txt'
def pool():
    prior=read(old33/'qwen.json')
    avoid={r['name'].casefold() for r in prior['train']+prior['rows']+read(old34/'glm.json')['rows']+read(old35/'glm.json')['rows']+read(old36/'glm.json')['rows']}
    pool={}
    for path in [materials,mat]:
        for line in path.read_text('utf8').splitlines():
            c,f,*names=line.split('|')
            for n in names:
                if n.casefold()not in avoid and not set(n.lower().split())&set(vocab[:11]):
                    pool.setdefault(n.casefold(),(n,f,vocab.index(c),path.stem))
    for v in read(objects):
        n=v['names'][0]
        if v['domain']=='object' and n.casefold() not in avoid:pool.setdefault(n.casefold(),(n,v['family'],v['gold'],'4671'))
    print(len(pool));assert len(pool)>=288
    return [list(pool.values())[i] for i in np.random.default_rng(4737).permutation(len(pool))[:288]]
def panel7(tag,items):
    d=read(old36/f'{tag}.json');rows=[];tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for i,(name,family,gold,source) in enumerate(items):
        for f,(a,b,c) in enumerate([('Visual glossary.\nEntry: ','\nGive the usual color of this ',' in one word. Answer: "'),('Picture a normal ','. The typical color of that ',' is "')]):
            text=a+name+b+'object'+c
            en=tok.encode(text)
            def span(l,r):return [j for j,(x,y)in enumerate(en.offsets)if l<y and r>x]
            N=span(len(a),len(a+name));role=span(len(a+name+b),len(text)-len(c))
            assert N and role and N[-1]<role[0]and role[-1]<len(en.ids)-1
            rows.append(dict(name=name,text=text,N=N,R=role,ids=en.ids,gold=gold,frame=f,family=family,group=i,source=source))
    for i in [8,292,961,962]:rows.append(dict(d['rows'][i],old=i,source='replay'))
    print(tag,len(rows),Counter(r['source'] for r in rows),max(len(r['ids'])for r in rows))
    return dict(d,rows=rows)
if __name__=='__main__':
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    v=pool()
    for tag in MODELS:write(R/f'{tag}.json',panel7(tag,v))
    if 'seal'in sys.argv:
        files=[materials,mat,objects,old33/'qwen.json',old34/'glm.json',old35/'glm.json',old36/'final.json',old36/'seal.json']
        assert read(R/'verified.json')==read(old36/'verified.json')
        hashes=read(old36/'final.json')['sha256']
        for tag in MODELS:
            for p in [old36/f'{tag}.json',*[old36/tag/f for f in ['forecast.npz','map.npz','meta.json','scores.npz','arms.json','project.npz']]]:
                assert sha(p)==hashes[str(p.relative_to(ROOT))];files.append(p)
            p=P/'p4732'/tag/'discover.npz'
            assert sha(p)==read(P/'p4732/final.json')['sha256'][str(p.relative_to(ROOT))]
            files.append(p)
        for f,v in {**hashes,**read(old36/'seal.json')}.items():
            if f.endswith('.py'):
                assert sha(ROOT/f)==v;files.append(ROOT/f)
        files.extend([R/'protocol.md',*R.glob('*.json'),*src.glob('p4737*.py')])
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
