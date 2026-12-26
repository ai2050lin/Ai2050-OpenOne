from p4635_predict import *
from p4635_early import aligned,restore
H=P/'p4636'
def key36(x):return hashlib.sha256(('4636/'+str(x)).encode()).hexdigest()
def seal():
    check_write(H,12<<30)
    assert not (H/'seal.json').exists()
    assert sha(J/'final.json')=='71731d22c3b095eccee629c955922aceb18c68a3bd3f2ce2983f6508d86b9a02'
    for k,h in read(J/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    doc=read(J/'design.json');pool=read(D/'pool.json')
    rr=doc['rows'];old={r['genus'] for r in rr}
    by={r['group']:r['train']for r in rr}
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    for o in rr:o['origin']='old'
    for c in range(11):
        opt=[i for i,o in enumerate(pool)if not o['k'] and o['genus']not in old and o['gold']==c]
        for i in sorted(opt,key=key36)[:48]:
            o=pool[i];g=o['family']
            rr.append(dict(group=g,genus=o['genus'],id=o['id'],i=i,form=0,name=o['names'][0],train=by.get(g,int(key36(g)[:8],16)%2==0),origin='new',gold=c))
    for o in rr:
        name=o['name'];o['text']='Species card\n'+name+'\nFlower colour usually is';o['ids']=enc(o['text']);o['n']=len(enc(name))
        assert o['ids']==enc('Species card\n')+enc(name)+enc('\nFlower colour usually is')and len(o['ids'])<=22
    assert not set(o['group']for o in rr if o['train'])&set(o['group']for o in rr if not o['train'])
    print(len(rr),Counter(r['train']for r in rr),max(o['n']for o in rr))
    write(H/'design.json',dict(rows=rr,pairs=doc['pairs'],colors=hues))
    files=read(J/'seal.json')
    for path in [H/'design.json',H/'protocol.md',Path(__file__),J/'final.json',J/'seal.json',J/'design.json',*[Path(__file__).with_name('p4635_'+a+'.py')for a in ['base','predict','early']]]:
        files[str(path.relative_to(ROOT))]=sha(path)
    for k,h in files.items():
        if 'model-' in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    write(H/'seal.json',files)
def launch36(fn):
    def run():
        for k,h in read(H/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in H.parent.parent.glob('p4636*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn(read(H/'design.json'))
    engine.B=H;engine.start(run)
def valid36(stage):
    p=H/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return p
def chosen(rr,tr):return [j for j,o in enumerate(rr)if o['train']==tr]
if __name__=='__main__':seal()
