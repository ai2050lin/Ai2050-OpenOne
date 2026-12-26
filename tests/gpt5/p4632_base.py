from p4631_base import *
D=P/'p4632'
def key(x):return hashlib.sha256(('4632/'+str(x)).encode()).hexdigest()
def build():
    check_write(D,12<<30)
    assert not (D/'seal.json').exists()
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda x:tok.encode(x).ids
    severe=ban+'|rhod|lemmon|frost|ashy|marron|plum|ginger|cherry'
    def safe(x):return not re.search(severe,x.lower())and 2<=len(enc(x))<=11
    fam=defaultdict(set)
    rs=list(csv.DictReader(cases.open(encoding='utf-8-sig')))
    for r in rs:
        for z in [r['taxon']]+[a[0] for a in json.loads(r['aliases'])]:fam[z.lower().strip()].add(r['code'])
    pool=[]
    for r in rs:
        a=r['taxon'];g=a.split()[0]
        if not(re.fullmatch('[A-Z][a-z]+ [a-z-]+',a)and len(fam[a.lower()])==1 and safe(a)and not reserved(g)):continue
        if r['ok']!='True'or r['color']not in hues or r['partConflict']!='False' or r['altConflict']!='False':continue
        if r['family']in 'Pinaceae Cupressaceae Osmundaceae Thelypteridaceae Parkeriaceae Dicksoniaceae Taxaceae'.split():continue
        alt=sorted({z for z,k,*_ in json.loads(r['aliases'])if k in ('common','vern')and re.fullmatch("[A-Za-z][A-Za-z .'-]{3,}",z)and z==z.strip()and safe(z)and len(fam[z.lower()])==1 and not set(enc(z))&set(enc(a))},key=key)
        pool.append(dict(names=[a]+alt[:1],gold=hues.index(r['color']),id=r['code'],family=r['family'],genus=g,k=0,strong=r['strong']=='True'))
    original=read(B/'design.json')
    for j,k in [('order',1),('type',2)]:
        for p in original['pairs']:
            if p['panel']!=j:continue
            for o in p['objects']:
                pool.append(dict(names=o['names'],gold=o['truth'],id=o['names'][0],family=p['group'],genus=p['genus'],k=k,strong=True))
    vals=defaultdict(set)
    for p in pool:vals[p['k'],p['genus']].add(p['gold'])
    pool=sorted([p for p in pool if len(vals[p['k'],p['genus']])>1],key=lambda p:key(p['id']))
    frames=[['Plant:\n',['\nFlower colour:','\nLeaf arrangement:','\nLeaf type:']],['Name:\n',['\nBloom color:','\nLeaf arrangement:','\nLeaf type:']],['Botanical entry\n',['\nTypical blossom color:','\nThe leaf arrangement is','\nThe leaf type is']],['Species\n',['\nThe flowers are usually','\nLeaves are typically','\nThe leaves are usually']]]
    def texts(p):
        for a,b in frames:
            for z in p['names']:
                y=b[p['k']];x=enc(a+z+y)
                assert x==enc(a)+enc(z)+enc(y)
                yield dict(ids=x,text=a+z+y)
    for p in pool:p['rows']=list(texts(p))
    print('pool',Counter((p['k'],len(p['names']))for p in pool),'rows',sum(len(p['names'])for p in pool))
    write(D/'pool.json',pool)
    if len(sys.argv)==1:return
    assert sha(B/'final.json')=='28af41aa5590b5ba56de3a1475d1516795e13ee28a4122495dea46cb3af60d14'
    for k,h in read(B/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    seal={k:h for k,h in read(B/'seal.json').items()if 'Qwen3-14B'in k or 'cases.csv'in k or 'p4609'in k}
    for f in [D/'protocol.md',D/'pool.json',Path(__file__),Path(engine.__file__),Path(s.__file__),B/'design.json',B/'final.json',B/'seal.json',Path(__file__).with_name('p4631_base.py')]:seal[str(f.relative_to(ROOT))]=sha(f)
    for k,h in seal.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    write(D/'seal.json',seal)
def launch32(fn):
    def run():
        for k,h in read(D/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        p=s.out/'plan.json';plan=read(p);plan['scripts']={f.name:sha(f) for f in D.parent.parent.glob('p4632*.py')};write(p,plan)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn()
    engine.B=D;engine.start(run)
def done32(stage):
    path=D/stage
    for k,h in read(path/'done.json').items():assert sha(path/k)==h
    return path
def ranges(k):return [slice(0,11),slice(11,13),slice(13,15)][k]
@t.no_grad()
def behavior():
    data=read(D/'pool.json');screen=sys.argv[3]=='screen'
    ids=list(range(len(data))) if screen else read(D/'freeze.json')['ids']
    if not screen:assert read(D/'freeze.json')['screen']==sha(done32('screen1')/'done.json')
    rr=[r for i in ids for r in (data[i]['rows'][:2*len(data[i]['names'])] if screen else data[i]['rows'][2*len(data[i]['names']):])]
    n=len(rr);print('rows',n)
    parts=[]
    for k in range(0,n,3000):
        x,last=engine.inputs([r['ids']for r in rr[k:k+3000]])
        for i in range(40):
            s.fwd(x,i,48)
            if i%2==0:s.log(f'behavior {k} B{i}',1+int(97*(k+(i+1)/40*len(x))/n))
        parts.append(s.score(x,last).cpu().numpy())
        del x,last
    y=np.concatenate(parts)
    assert np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'idx.json',ids)
if __name__=='__main__':
    if len(sys.argv)<3:build()
    else:launch32(behavior)
