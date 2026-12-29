"""Fixed old rosters, no selections on outputs. One scientific binomial per accepted species."""
from p4719b_panel import *
prev=R
R=P/'p4720'
mat=P/'p4531/material/local'
sources=[mat/'questions.json',mat/'cases.csv',P/'p4464/source/plants.csv',first/'pairs.json',prev/'pairs.json',p17/'groups.json']
def roster():
    q=read(sources[0])
    db={};bad=set()
    seen={s['obj'] for r in (first,prev)for p in read(r/'pairs.json')for s in p}
    def add(code,a,b,family,y,source):
        if code in db and (db[code]['names'][0]!=a or db[code]['gold']!=[colors.index(y)]):
            bad.add(code)
        db[code]=dict(obj=code,names=[a,b],family=family,genus=a.split()[0],gold=[colors.index(y)],src=source,prior=code in seen)
    for i,r in enumerate(csv.DictReader(sources[1].open(encoding='utf-8-sig'))):
        j=(6932+i*4 if i<164 else (484+(i-164)*4 if i<1776 else 7588+(i-1776)*4))
        assert q[j]['name']==r['taxon'] and all(z['code']==r['code'] for z in q[j:j+4])
        add(r['code'],q[j]['name'],q[j+2]['name'],r['family'],r['color'],'P4531')
    for r in csv.DictReader(sources[2].open(encoding='utf-8-sig')):
        if r['rank']=='Species' and r['Flower Color'].lower() in colors and r['common_name'].strip():
            add(r['symbol'],' '.join(r['scientific_name'].split()[:2]),r['common_name'].lower().strip(),r['family'],r['Flower Color'].lower(),'P4464')
    counts=collections.Counter(n.lower()for x in db.values()for n in x['names'])
    ts=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in MODELS.values()]
    def tk(w):return [t.encode(' '+w,add_special_tokens=False).ids for t in ts]
    def dis(a,b):return all(set(i).isdisjoint(j) for i,j in zip(a,b))
    def tri(n):
        w=re.sub('[^a-z]','',n.lower())
        return set(w[i:i+3]for i in range(len(w)-2))
    groups=collections.defaultdict(list)
    for k,r in sorted(db.items()):
        a,b=r['names']
        if k in bad or not r['family'] or r['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        if any(not w.isascii() or counts[w.lower()]!=1 for w in (a,b)) or not re.fullmatch('[A-Z][a-z]+ [a-z-]+',a):continue
        if any(h in (a+' '+b).lower()for h in colors+['violet','grey','cream','scarlet','lavender','gold','crimson','silver','rose']):continue
        u,v=tk(a),tk(b)
        if not dis(u,v) or max(map(len,u+v))>13:continue
        r['type']='synonym' if re.fullmatch('[A-Z][a-z]+ [a-z-]+',b) else 'common'
        r['length']=[list(map(len,u)),list(map(len,v))]
        groups[r['family'],r['genus'],r['gold'][0],r['type']].append((r,u,v))
    edges=[];plants={}
    for group,items in sorted(groups.items()):
        for (a,u,v),(b,s,z) in itertools.combinations(items,2):
            if not(dis(u,z)and dis(s,v)and dis(v,z)):continue
            # Latin genus within a pair is shared by construction
            names=[*a['names'],*b['names']]
            gap=np.abs(np.array(a['length'])-b['length'])
            same=lambda i,j:names[i][0].lower()==names[j][0].lower()
            bal=int(same(0,1))+int(same(2,3))==int(same(0,3))+int(same(2,1))
            clean=all(not tri(names[i])&tri(names[j])for i,j in [(0,1),(2,3),(0,3),(2,1),(1,3)])
            edges.append(dict(ab=[a['obj'],b['obj']],genus=group[1],gap=gap.sum(1).tolist(),balanced=bal,clean=clean,prior=a['prior']or b['prior']))
            for p in (a,b):plants[p['obj']]=p
    return list(plants.values()),edges
def receivers():
    # Fresh item frame on disjoint P4717 nouns in the second half
    g=read(p18/'groups.json')[:80]+read(p17/'groups.json')[:80]
    assert len(set(sum(g,[])))==320
    return g
def document(tag,plants):
    t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    e=doc19(tag,[plants])
    rows=[]
    for i,p in enumerate(receivers()):
        for rev in [0,1]:
            a,b=p[::1-2*rev]
            for j,c in enumerate('AB'):
                text=f'Item A: {a}. Item B: {b}. The normal color of item {c} is'
                ids=t.encode(text).ids
                assert len(ids)==len(e['rows'][0]['ids'])
                for pos,w in [(-14,a),(-9,b)]:assert [ids[pos]]==t.encode(' '+w,add_special_tokens=False).ids
                rows.append(dict(text=text,ids=ids,i=i,rev=rev,q=j))
    assert [z['ids']for z in rows[:320]]==[z['ids']for z in e['rows']]
    e['rows']=rows
    for z in e['aux']:
        assert z['ids'][-1:]==t.encode(' is',add_special_tokens=False).ids
    return e
if __name__=='__main__':
    check_write(R,7<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    old.verify(first/'final.json')
    plants,edges=roster()
    print(len(plants),len(edges),len(set(e['genus']for e in edges)),sum(e['clean']for e in edges),sum(e['gap'][1]==0 for e in edges),collections.Counter(p['type'] for p in plants))
    write(R/'roster.json',dict(plants=plants,edges=edges,receivers=receivers()))
    for tag in MODELS:
        doc=document(tag,plants);write(R/f'{tag}.json',doc);print(tag,len(doc['donors']),max(len(z['ids'])for z in doc['donors']))
