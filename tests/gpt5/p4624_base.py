from p4623_predict import *
Z=P/'p4624'
def seal24():
    check_write(Z,12<<30)
    assert not (Z/'seal.json').exists()
    assert sha(V/'final.json')=='30cf1eb715f8a5cf0ac3c6c5bcf97af8d69fa07b208fd098f1c24e897160ee73'
    files={**read(V/'seal.json'),**read(V/'final.json')['files']}
    for k,h in files.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda x:tok.encode(x).ids
    v=panel();rows=[]
    ids=sorted(range(len(v)),key=lambda i:hashlib.sha256(('4624/'+v[i]['family']).encode()).hexdigest())
    for j,p in enumerate(v):
        own=ids[:16]if j in ids[:16]else ids[16:]
        ext=min([i for i in own if i!=j],key=lambda i:(v[i]['gold']!=p['gold'],key((j,i))))
        for pre in [prefix,prefix.replace('Guide\nRecord','Record\nGuide')]:
            for gap in ['','Record:\n']:
                for name in p['names']:
                    text=pre+name+'\n'+gap+'Blossom color: "'
                    assert enc(text)==enc(pre)+enc(name)+enc('\n'+gap+'Blossom color: "')
                    rows.append(dict(text=text,ids=enc(text),name=name,end=8+len(enc(name)),ext=ext))
    print(ids,max(len(r['ids']) for r in rows))
    write(Z/'design.json',dict(ids=ids,rows=rows))
    for f in [Z/'protocol.md',Z/'design.json',V/'final.json',Path(__file__)]:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(Z/'seal.json',files)
def start24(fn):
    def wrap():
        d=read(s.out/'plan.json')
        d['code24']={p.name:sha(p)for p in Z.parent.parent.glob('p4624_*.py')}
        write(s.out/'plan.json',d)
        s.cols+=read(N/'words.json')['ids'][-2:];s.init_scores()
        assert sha(Z/'design.json')==read(Z/'seal.json')[str((Z/'design.json').relative_to(ROOT))]
        fn()
    engine.B=Z;engine.start(wrap)
def done(k):
    d=Z/k
    assert read(d/'plan.json')['seal']==sha(Z/'seal.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    return d
if __name__=='__main__':seal24()
