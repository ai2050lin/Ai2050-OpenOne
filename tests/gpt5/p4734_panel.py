"""P4734 coverage, identifiers and preregistration. Run once without seal, then with seal."""
from p4733_panel import *
old33=R
R=P/'p4734'
objfile=P/'p4672/panel.json'
def make(tag):
    old=read(old33/f'{tag}.json');train=old['rows'][:1056]
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[];excluded={r['name'].casefold() for r in train+old['train']}
    def add(name,part,domain,group,frame,side,gold,family):
        if frame==0:a,b,c='Field notes.\nSubject: ','\nTypical color of the ',' in one word: "'
        else:a,b,c='Describe the following in one word.\nFor ',' the usual color of the ',' is "'
        text=a+name+b+part+c
        enc=tok.encode(text)
        def span(start,end):return [j for j,(l,r)in enumerate(enc.offsets)if r>start and l<end]
        n=span(len(a),len(a+name));q=span(len(a+name+b),len(text)-len(c))
        assert n and q and n[-1]<q[0]and q[-1]<len(enc.ids)-1 and n[0]>=len(q)
        rows.append(dict(name=name,part=part,N=n,R=q,frame=frame,side=side,group=group,family=family,split=domain,gold=gold,text=text,ids=enc.ids))
    seen={r['kind']for r in train[:800]}
    for pair in read(plants):
        gen=pair['genus']
        if not pair['diff'] or gen in seen:continue
        if any(x['n'].casefold() in excluded for x in pair['pair']):continue
        seen.add(gen)
        for k,part in enumerate(['blooms','blossoms']):
            for j,x in enumerate(pair['pair']):add(x['n'],part,'plant',gen,k,j,vocab.index(x['gold']),x['family'])
    for x in read(objfile):
        if x['domain']!='new' or x['names'][0].casefold()in excluded:continue
        n=x['names'][0]
        for k in (0,1):add(n,'object','object',n,k,0,x['gold'],x['family'])
    for r in train[800::4]:
        for j,part in enumerate(['outer covering','edible core']):
            add(r['name'],part,'food',str(r['group']),0,j,int(train[800+4*r['group']+j]['gold']),r['kind'])
    for i in (187,1057,1059):
        rows.append(dict(old['rows'][i],split='anchor',old=i,frame=0))
    assert len({r['text']for r in rows})==len(rows)
    assert all(0<=r['gold']<11 for r in rows)
    n=sum(r['split']=='plant'for r in rows)
    assert n%4==0 and n>=176*4
    with (prev/f'{tag}_units.csv').open(encoding='utf8')as f:cols=list(csv.DictReader(f))[:3]
    print(tag,len(rows),n,max(len(r['ids'])for r in rows),[v['min_column']for v in cols])
    return dict(model=describe(tag),rows=rows,cols=old['cols'],n=n,units=[int(v['unit']) for v in cols],target=[vocab.index(v['min_column'])for v in cols])
if __name__=='__main__':
    check_write(R,6<<30)
    assert not (R/'seal.json').exists()
    for tag in MODELS:write(R/f'{tag}.json',make(tag))
    if 'seal'in sys.argv:
        assert read(R/'verified.json')==read(old33/'verified.json')
        files=[plants,objfile,*src.glob('p4734*.py'),R/'protocol.md',*R.glob('*.json')]
        for folder in (old33,prev):
            h=read(folder/'final.json')['sha256']
            needed=([folder/f'{tag}_units.csv' for tag in MODELS] if folder==prev else
                    [folder/tag/f for tag in MODELS for f in ['forecast.npz','routes.npz','scores.npz']]+[folder/f'{tag}.json'for tag in MODELS]+[src/'p4733_stream.py',src/'p4733_panel.py'])
            for p in needed:
                assert sha(p)==h[str(p.relative_to(ROOT))];files.append(p)
        for f,h in read(old33/'seal.json').items():
            if f.endswith('.py'):assert sha(ROOT/f)==h;files.append(ROOT/f)
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
