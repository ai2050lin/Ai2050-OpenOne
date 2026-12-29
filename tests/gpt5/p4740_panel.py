"""P4740: matched terminal format, balanced 2^4 template design."""
from p4739_panel import *
old39=R;R=P/'p4740';materials=src/'p4740_material.txt'
def items():
    rng=np.random.default_rng(4740)
    avoid=set()
    for k in range(4732,4740):
        d=read(P/f'p{k}/qwen.json')
        avoid.update(r['name'].casefold()for r in d['rows']+d.get('train',[]))
    oldrows=read(old39/'qwen.json')['rows'][:768:2]
    prev=[(r['name'],r['family'],r['gold'],'screen')for r in oldrows]
    new={}
    for line in materials.read_text('utf8').splitlines():
        c,f,*names=line.split('|')
        for n in names:
            if n.casefold()not in avoid and not any(w in n.lower() for w in vocab[:11]):
                new.setdefault(n.casefold(),(n,f,vocab.index(c),'new'))
    assert len(new)>=64
    dev=rng.permutation(384)
    margins=[]
    for tag in MODELS:
        scores=np.load(old39/tag/'scores.npz')['logits'][2,:768]
        margins.append(np.diff(np.sort(scores)[:,-2:]).reshape(-1,2).min(1))
    rank=np.mean(np.argsort(np.argsort(margins,axis=1),axis=1),axis=0)
    idx=sorted(dev[32:],key=lambda j:rank[j])[:320]
    test=[prev[i]for i in rng.permutation(idx)]+[list(new.values())[j]for j in rng.permutation(len(new))[:64]]
    cal=[prev[i]for i in dev[:32]]
    assert len({r[0].casefold()for r in cal+test})==416
    return cal,test
def panel(tag,cal,test):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def data(group,all16):
        out=[]
        for i,(name,family,gold,src0) in enumerate(group):
            for f in range(16):
                l,o,d,e=[(f>>j)&1 for j in [3,2,1,0]]
                if not all16 and (l^o^d)!=(i%2):continue
                word=['color','hue'][l]
                clause='One word only.\n'
                a=clause*(1-d)+'Item: '
                b='\n'+clause*d+['State the '+word+' of this ','For this '][o]
                c=['.',', state the '+word+'.'][o]+'\nAnswer: '+['"',"'"][e]
                text=a+name+b+'object'+c
                enc=tok.encode(text)
                def span(l,r):return [j for j,(x,y)in enumerate(enc.offsets)if l<y and r>x]
                N=span(len(a),len(a+name));role=span(len(a+name+b),len(text)-len(c))
                assert N and role and N[-1]<role[0]and role[-1]<len(enc.ids)-1
                out.append(dict(name=name,text=text,N=N,R=role,ids=enc.ids,gold=gold,frame=f,family=family,group=i,source=src0))
        for a,b in zip(out[::2],out[1::2]):
            assert a['ids'][:-1]==b['ids'][:-1]and a['ids'][-1]!=b['ids'][-1],(a,b)
        return out
    c=data(cal,True);t=data(test,False)
    print(tag,len(c),len(t),max(len(r['ids'])for r in t),Counter(r['frame']for r in t),[r['ids'][-1]for r in t[:2]])
    doc=read(old39/(tag+'.json'))
    return dict(rows=t,cal=c,model=doc['model'],cols=doc['cols'])
if __name__=='__main__':
    check_write(R,10<<30);assert not (R/'seal.json').exists()
    c,r=items()
    for tag in MODELS:write(R/f'{tag}.json',panel(tag,c,r))
    if 'seal'in sys.argv:
        files=[materials,old39/'final.json',old39/'seal.json',*[P/f'p{k}/qwen.json'for k in range(4732,4740)]]
        assert read(R/'verified.json')==read(old39/'verified.json')
        for base,inputs in [(old39,['train.npz','map.npz','scores.npz','arms.json']),(old38,['early.npz'])]:
            hashes=read(base/'final.json')['sha256']
            for tag in MODELS:
                for x in inputs:
                    q=base/tag/x
                    assert sha(q)==hashes[str(q.relative_to(ROOT))];files.append(q)
            for f,v in {**hashes,**read(base/'seal.json')}.items():
                if f.endswith('.py'):
                    assert sha(ROOT/f)==v;files.append(ROOT/f)
        files.extend([R/'protocol.md',*R.glob('*.json'),*src.glob('p4740*.py')])
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
