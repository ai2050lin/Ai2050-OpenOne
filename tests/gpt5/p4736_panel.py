"""P4736. Fixed natural questions; read-only P4735 training bank."""
from p4735_panel import *
from collections import Counter
old35=R
R=P/'p4736'
mat=src/'p4736_material.txt'
def select6():
    prior=read(old33/'qwen.json')
    avoid={r['name'].casefold() for r in prior['train']+prior['rows']+read(old34/'glm.json')['rows']+read(old35/'glm.json')['rows']}
    pool={}
    for v in read(objects):
        n=v['names'][0]
        if v['domain']=='object'and n.casefold()not in avoid:
            pool[n.casefold()]=(n,v['family'],v['gold'],'4671')
    for line in mat.read_text('utf8').splitlines():
        c,f,*names=line.split('|')
        for n in names:
            if n.casefold() not in avoid and not set(n.lower().split())&set(vocab[:11]):
                pool.setdefault(n.casefold(),(n,f,vocab.index(c),'4736'))
    print(len(pool))
    rng=np.random.default_rng(4736)
    group=list(pool.values());assert len(group)>=320
    return [group[j] for j in rng.permutation(len(group))[:320]]
def build(tag,group):
    doc=read(old35/f'{tag}.json')
    train=doc['rows'];tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[]
    for i,(name,family,gold,source) in enumerate(group):
        for j,(pre,mid,tail)in enumerate([
            ('Field notes.\nSubject: ','\nTypical color of the ',' in one word: "'),
            ('Imagine a typical ','. What color is this ','? Answer with one word: "'),
            ('Inventory entry: ','\nFor this ',' record the most usual color. Color: "')]):
            text=pre+name+mid+'object'+tail
            enc=tok.encode(text)
            def span(a,b):return [j for j,(l,r)in enumerate(enc.offsets)if l<b and r>a]
            N=span(len(pre),len(pre+name));role=span(len(pre+name+mid),len(text)-len(tail))
            assert N and role and N[-1]<role[0] and role[-1]<len(enc.ids)-1
            rows.append(dict(text=text,ids=enc.ids,N=N,R=role,name=name,group=i,frame=j,source=source,family=family,gold=gold))
    assert len(set(v['text']for v in rows))==960
    for j in [0,1284,1287]:
        rows.append(dict(train[j],source='replay',old=j))
    print(tag,len(rows),Counter(v['source']for v in rows),max(len(r['ids']) for r in rows))
    return dict(doc,rows=rows)
if __name__=='__main__':
    check_write(R,6<<30)
    assert not (R/'seal.json').exists()
    group=select6()
    files=[objects,mat,old35/'final.json',old35/'seal.json',old33/'qwen.json',old34/'glm.json']
    for tag in MODELS:
        write(R/f'{tag}.json',build(tag,group))
        files.extend([old35/f'{tag}.json',*[old35/tag/k for k in ['map.npz','forecast.npz','scores.npz','arms.json']]])
    if 'seal'in sys.argv:
        assert read(R/'verified.json')==read(old35/'verified.json')
        for f,h in read(old35/'final.json')['sha256'].items():
            if f.endswith('.py')or ROOT/f in files or f.endswith('factor.npz'):
                assert sha(ROOT/f)==h;files.append(ROOT/f)
        for f,h in read(old35/'seal.json').items():
            if f.endswith('.py') or ROOT/f in files:
                assert sha(ROOT/f)==h;files.append(ROOT/f)
        files+=[R/'protocol.md',*R.glob('*.json'),*src.glob('p4736*.py')]
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
