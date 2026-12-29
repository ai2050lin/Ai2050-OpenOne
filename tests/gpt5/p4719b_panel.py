from p4718_panel import *
from p4689_panel import plants,source
import itertools,collections
p18=R
first=P/'p4719'
R=first/'replication'
import csv,re
def fresh():
    with open(P/'p4464/source/plants.csv',encoding='utf-8-sig')as f:data=list(csv.DictReader(f))
    seen={s['obj'] for p in read(first/'pairs.json') for s in p}
    seenNames={n.lower() for p in read(first/'pairs.json')for s in p for n in s['names']}
    counts=collections.Counter(r['common_name'].lower().strip() for r in data if r['rank']=='Species')
    out=[]
    for r in data:
        a=' '.join(r['scientific_name'].split()[:2]);b=r['common_name'].lower().strip()
        y=r['Flower Color'].lower()
        if r['symbol']in seen or a.lower()in seenNames or b in seenNames or y not in colors:continue
        if not r['family'] or r['rank']!='Species'or not re.fullmatch('[A-Z][a-z]+ [a-z-]+',a)or not b or not b.isascii()or counts[b]!=1:continue
        if any(w in b for w in colors+['grey']):continue
        out.append(dict(obj=r['symbol'],names=[a,b],family=r['family'],gold=[colors.index(y)]))
    return out
def material():
    T=[Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json')) for tag in MODELS]
    def tk(w):return [t.encode(' '+w,add_special_tokens=False).ids for t in T]
    def ok(a,b):return all(not set(i)&set(j) for i,j in zip(a,b))
    c=[(i,tk(i['names'][0]),tk(i['names'][1]))for i in fresh()]
    c=[v for v in c if ok(v[1],v[2]) and not any('rose' in x.lower() for x in v[0]['names'])]
    edges=[]
    for a,b in itertools.combinations(c,2):
        if a[0]['family']!=b[0]['family'] or a[0]['gold'][0]!=b[0]['gold'][0] or not ok(a[1],b[2]) or not ok(b[1],a[2]):continue
        if list(map(len,a[2]))!=list(map(len,b[2])):continue
        if not ok(a[2],b[2]):continue
        edges.append((sum(abs(len(i)-len(j))for i,j in zip(a[1],b[1])),a[0],b[0]))
    used=set();groups=[]
    for dist,a,b in sorted(edges,key=lambda v:v[0]):
        if a['obj']in used or b['obj']in used:continue
        used.update([a['obj'],b['obj']]);groups.append([a,b])
    return groups
def doc19(tag,g):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    prev=read(p18/f'{tag}.json')
    assert prev['model']==describe(tag)
    row=[];aux=[]
    for j in range(2):
        for pair in g:
            for a in pair:
                w=a['names'][j];name=tok.encode(' '+w,add_special_tokens=False).ids
                for q,letter in enumerate('AB'):
                    txt=f'Item A: {w}. Item B: rose. The normal flower color of item {letter} is'
                    ids=tok.encode(txt).ids
                    start=len(tok.encode('Item A:').ids)
                    assert ids[start:start+len(name)]==name
                    assert ids[-10]==tok.encode(' rose',add_special_tokens=False).ids[0]
                    if q:assert ids[:-2]==row[-1]['ids'][:-2]and ids[-1]==row[-1]['ids'][-1]
                    row.append(dict(text=txt,ids=ids,name=name,i=a['obj'],q=q,latin=j==0,start=start))
                txt=f'The normal flower color of {w} is'
                aux.append(dict(text=txt,ids=tok.encode(txt).ids,i=a['obj'],gold=a['gold'][0]))
    return dict(rows=prev['rows'][:320],donors=row,aux=aux,colors=prev['colors'],model=prev['model'])

if __name__=='__main__':
    check_write(R,3<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    g=material();write(R/'pairs.json',g)
    print(len(g),collections.Counter(x['gold'][0]for p in g for x in p))
    for tag in MODELS:
        d=doc19(tag,g);write(R/f'{tag}.json',d);print(tag,d['donors'][0])
