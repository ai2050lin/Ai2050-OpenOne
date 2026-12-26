from p4636_review import *
I=P/'p4637'
def seal37():
    check_write(I,12<<30)
    assert not (I/'seal.json').exists() and sha(H/'final.json')=='262172325c7bff7c5c60c0fa175b5ed5f2b97c390ccd0ae0bf929a08c739162b'
    for k,h in read(H/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(H/'seal.json')
    for k,h in files.items():
        if 'model-' in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    d=read(H/'design.json');rr=d['rows'];p=read(D/'pool.json')
    old={r['id']for r in rr};fam={r['group']:r['train']for r in rr}
    count=Counter()
    for i,o in enumerate(p):
        if o['k']or o['id']in old:continue
        g=o['family'];train=fam.get(g,False);tag='extra'if g in fam else 'fresh'
        key=train,o['gold']
        if tag=='extra':
            if count[key]>=24:continue
            count[key]+=1
        for j,name in enumerate(o['names'][:1 if tag=='extra'else 2]):
            rr.append(dict(i=i,id=o['id'],name=name,genus=o['genus'],group=g,form=j,gold=o['gold'],origin=tag,train=train))
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    for o in rr:
        a,b='Species record\n','\nTypical bloom colour is'
        o['text']=a+o['name']+b;o['ids']=enc(o['text']);o['n']=len(enc(o['name']))
        assert o['ids']==enc(a)+enc(o['name'])+enc(b)and len(o['ids'])==o['n']+9 and o['n']<=11
    assert not set(o['group']for o in rr if o['train'])&set(o['group']for o in rr if not o['train'])
    print(Counter((r['origin'],r['train'])for r in rr))
    write(I/'design.json',d)
    for path in [I/'protocol.md',I/'design.json',H/'final.json',Path(__file__),*I.parent.parent.glob('p4636*.py')]:files[str(path.relative_to(ROOT))]=sha(path)
    write(I/'seal.json',files)
def launch(fn):
    def run():
        for k,h in read(I/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in I.parent.parent.glob('p4637*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn(read(I/'design.json'))
    engine.B=I;engine.start(run)
def valid(stage):
    p=I/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    return p
if __name__=='__main__':seal37()
