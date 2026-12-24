from p4592_completion import *
D92=D
D=P/'p4593'
sha92='96547147dbb2de81ec32b41406940039ee792b3b72ad2a880efd7d76d9935909'
def guard93():
    guard();check(D92/'final.json',sha92)
    for k,v in jsonread(D92/'final.json')['files'].items():
        if k.endswith('.py') or k.endswith(('panel.json','robust.json')):check(ROOT/k,v)
def mk():
    guard93();e=jsonread(D92/'panel.json');groups=e['groups']
    used={i for g in groups for i in g['ids']}
    fam={g['family'] for g in groups if g['split']=='dev'}
    gen=defaultdict(list);fg=defaultdict(list)
    for v in jsonread(P89/'pool.json')['rows']:
        if v['clean']and v['id']not in used and v['family']not in fam and all(2<=len(a)<=11 for a in v['token']):gen[v['genus']].append(v)
    for g,v in gen.items():
        if len(v)>=3:fg[v[0]['family']].append(g)
    key93=lambda v:hashlib.sha256(('P4593/'+v).encode()).hexdigest()
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    rows=e['rows'][156:300];cases=[];info=[]
    for g in range(24):
        for j in (0,1):cases.append(donors(g,j).tolist())
    for f in sorted(fg,key=key93):
        a=min(fg[f],key=key93);pool0=sorted(gen[a],key=lambda x:key93(x['id']))[:3]
        info.append(dict(family=f,genus=a,items=[v['id']for v in pool0]))
        for pre,post in [('Plant register','Usual flower hue'),('Plant index','Typical bloom hue')]:
            offset=len(rows)
            for v in pool0:
                for j,name in enumerate(v['names']):
                    text=pre+'.\nSpecies\n'+name+'\n'+post+': "'
                    ids=tk.encode(text).ids
                    need(ids[5:-7]==v['token'][j] and v['family']==f,'token')
                    rows.append(dict(id=v['id'],form=j,text=text,ids=ids,start=5,end=len(ids)-7))
            for k in range(3):
                for j in (0,1):
                    cases.append([offset+((2*k+x)%6)for x in donors(0,j).tolist()])
    need(len(fg)==30 and len(cases)==408 and len(rows)==504,'sample')
    save(D/'panel.json',dict(rows=rows,cases=cases,sets=info,design=sha(D/'protocol.md')))
    print(info[:1],len(rows),len(cases),clock())
def stage93(tag,run):
    guard93();p=initial82(tag)
    need(p['snapshot']==ix['snapshot']and p['choices']==ix['choices'],'model')
    docs=['panel.json','protocol.md']
    if tag.startswith('test'):
        docs+=['seal.json','formula.md','pred.npz']
        seal=jsonread(D/'seal.json');check(D/'pred.npz',seal['pred'])
        check(D/'panel.json',seal['panel']);check(D/'formula.md',seal['formula'])
    p.update(phase=4593,parent=sha92,design=dict(docs={k:sha(D/k)for k in docs},offline=True,precision='FP32'))
    for f in Path(__file__).parent.glob('p4593_*.py'):p['code'][f.name]=sha(f)
    for f in ['p4592_completion.py','p4592_base.py','p4592_tables.py']:p['code'][f]=sha(Path(__file__).with_name(f))
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,run)
def verified(tag):
    d=D/tag/'local';j=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(p['phase']==4593 and p['parent']==sha92 and p['offline']and j['state']=='completed' and p['snapshot']==ix['snapshot'],'source')
    check(d.parent/'offline_plan.json',j['plan'])
    for k,v in j['files'].items():check(d/k,v)
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in p['design']['docs'].items():check(D/k,v)
    return d
if __name__=='__main__':mk()
