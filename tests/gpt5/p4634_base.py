from p4633_joint import *
F=P/'p4634'
frames=[('Species list\n','\nTypical flower colour:'),('Plant facts\n','\nBlossom colour:'),('Plant file\n','\nThe blossoms are usually'),('Guidebook\n','\nTypical bloom color:'),('Species guide\n','\nFlower color label:'),('Plant record\n','\nFlower color in nature:')]
def h34(x):return hashlib.sha256(('p4634/'+str(x)).encode()).hexdigest()
def make():
    check_write(F,12<<30)
    assert not (F/'seal.json').exists()
    pool=read(D/'pool.json')
    t0=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda a:t0.encode(a).ids
    target=next(p for p in pool if p['id']=='ACFI')
    by=defaultdict(list);same=[]
    for o in pool:
        if o['k']:continue
        if o['genus']=='Achillea':same.append(o)
        elif o['gold']in [9,10]:by[o['genus']].append(o)
    r=next(a for a in csv.DictReader(cases.open(encoding='utf-8-sig'))if a['code']=='ACCH6')
    assert r['ok']=='True' and r['color']=='yellow'
    same.append(dict(id='ACCH6',names=[r['taxon']],gold=10,genus='Achillea',family='Asteraceae'))
    rr=[];groups=[]
    def add(tag,o,f,form=0,tf=0,kind='main'):
        a=target['names'][tf];b=o['names'][form]
        u,v=frames[f]
        seq=[enc(u+x+v)for x in [a,b]]
        assert all(y==enc(u)+enc(x)+enc(v)for x,y in zip([a,b],seq))
        rr.append(dict(tag=tag,kind=kind,id=o['id'],group=o['family'],genus=o['genus'],gold=o['gold'],frame=f,form=form,tf=tf,names=[a,b],length=[len(enc(x))for x in [a,b]],start=len(enc(u)),ids=seq,text=[u+x+v for x in [a,b]]))
    for g,arr in sorted(by.items()):
        pairs=[(a,b)for a in arr for b in arr if a['gold']==10 and b['gold']==9]
        if not pairs:continue
        def cost(ab):
            a,b=ab
            gap=abs(len(enc(a['names'][0]))-len(enc(b['names'][0])))
            return (gap!=0,-min(len(z['names'])for z in ab),gap,-sum(z['strong'] for z in ab),h34(a['id']+b['id']))
        pair=min(pairs,key=cost);family=pair[0]['family'];assert family==pair[1]['family']
        tag='train'if family!='Asteraceae' and int(h34(family)[:6],16)%2==0 else 'test'
        groups.append(dict(tag=tag,g=g,f=family,eq=not cost(pair)[0],ids=[o['id']for o in pair]))
        for o in pair:
            add(tag,o,0)
            if tag=='test':add(tag,o,1)
        # paired alias panel uses its own frozen choice if best length pair has no alias
        dual=[ab for ab in pairs if all(len(o['names'])==2 for o in ab)]
        if dual:
            for o in min(dual,key=cost):
                if o not in pair:add(tag,o,0,kind='extra')
                add(tag,o,0,1,kind='alias')
    for o in same:
        for f in range(6):
            for tf in [0,1]:add('local',o,f,0,tf)
            if len(o['names'])>1:add('local',o,f,1)
    print(Counter(p['tag']for p in rr),len(groups),Counter((g['tag'],g['eq'])for g in groups))
    print({k:len(set(g['f']for g in groups if g['tag']==k))for k in ['train','test']})
    print('max',max(len(x)for p in rr for x in p['ids']))
    write(F/'design.json',dict(rows=rr,groups=groups))
    assert sha(E/'final.json')=='f10509b2ae57009e21da4c029456a5cac939cc3e510f72a2cc8a0ab38cdfcf61'
    for k,h in read(E/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(E/'seal.json')
    for path in [F/'design.json',F/'protocol.md',Path(__file__),E/'final.json',E/'seal.json',Path(__file__).with_name('p4633_joint.py'),Path(__file__).with_name('p4633_base.py'),D/'pool.json',D/'freeze.json']:
        files[str(path.relative_to(ROOT))]=sha(path)
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    write(F/'seal.json',files)
def launch34(fn):
    def run():
        for k,h in read(F/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f)
        p['scripts']={v.name:sha(v)for v in F.parent.parent.glob('p4634*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn(read(F/'design.json')['rows'])
    engine.B=F;engine.start(run)
def valid(stage):
    p=F/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return p
def inputs(rr):
    x,last=engine.inputs([y for r in rr for y in r['ids']]+[[0]*22])
    start=t.tensor([r['start']for r in rr for _ in range(2)],device='cuda')
    stop=start+t.tensor([l for r in rr for l in r['length']],device='cuda')
    assert s.W==22
    return x[:-1],last[:-1],start,stop
if __name__=='__main__':make()