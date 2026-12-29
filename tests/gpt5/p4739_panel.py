"""P4739. English objects and a separate plant stress test."""
from p4738_panel import *
old38=R; R=P/'p4739'; materials=src/'p4739_material.txt'
def panel9():
    avoid=set()
    for k in range(4732,4739):
        d=read(P/f'p{k}/qwen.json')
        avoid.update(r['name'].casefold()for r in d['rows']+d.get('train',[]))
    everyday={};flowers={}
    for line in materials.read_text('utf8').splitlines():
        c,f,*names=line.split('|')
        for n in names:
            if n.casefold()not in avoid and not any(w in n.lower() for w in vocab[:11]):
                everyday[n.casefold()]=(n,f,vocab.index(c),'everyday')
    rng=np.random.default_rng(4739)
    obj=read(objects)
    for i in rng.permutation(len(obj)):
        r=obj[i];n=r['names'][0]
        if r['domain']=='flower' and n.casefold()not in avoid and not any(w in n.lower()for w in vocab[:11]):
            flowers.setdefault(r['genus'],(n,r['family'],r['gold'],'flower'))
    print(len(everyday),len(flowers))
    assert len(everyday)>=384 and len(flowers)>=128
    return [list(everyday.values())[i] for i in rng.permutation(len(everyday))[:384]]+list(flowers.values())[:128]
def panel9tag(tag,items):
    d=read(old38/f'{tag}.json');rows=[];tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for i,(name,family,gold,source) in enumerate(items):
        part='object' if source=='everyday' else 'flowers'
        for f,(a,b,c) in enumerate([('Name: ','\nTypical color of the ',' in one word: "'),('Reference: ','. Which color best describes the ','? Answer: "')]):
            text=a+name+b+part+c
            en=tok.encode(text)
            def span(l,r):return [j for j,(x,y)in enumerate(en.offsets)if l<y and r>x]
            N=span(len(a),len(a+name));role=span(len(a+name+b),len(text)-len(c))
            assert N and role and N[-1]<role[0]and role[-1]<len(en.ids)-1
            rows.append(dict(name=name,text=text,N=N,R=role,ids=en.ids,gold=gold,frame=f,family=family,group=i,source=source))
    print(tag,len(rows),Counter(r['source'] for r in rows),max(len(r['ids'])for r in rows))
    return dict(d,rows=rows,train=read(old38/f'{tag}.json')['rows'][:576])
if __name__=='__main__':
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    v=panel9()
    for tag in MODELS:write(R/f'{tag}.json',panel9tag(tag,v))
    if 'seal'in sys.argv:
        files=[materials,objects,*[P/f'p{k}/qwen.json'for k in range(4732,4739)],old38/'final.json',old38/'seal.json']
        assert read(R/'verified.json')==read(old38/'verified.json')
        hashes=read(old38/'final.json')['sha256']
        for tag in MODELS:
            for p in [old38/f'{tag}.json',*[old38/tag/f for f in ['early.npz','map.npz','axes.npz','scores.npz','arms.json']]]:
                assert sha(p)==hashes[str(p.relative_to(ROOT))];files.append(p)
            p=P/'p4732'/tag/'discover.npz'
            assert sha(p)==read(P/'p4732/final.json')['sha256'][str(p.relative_to(ROOT))]
            files.append(p)
        for f,v in {**hashes,**read(old38/'seal.json')}.items():
            if f.endswith('.py'):
                assert sha(ROOT/f)==v;files.append(ROOT/f)
        files.extend([R/'protocol.md',*R.glob('*.json'),*src.glob('p4739*.py')])
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
