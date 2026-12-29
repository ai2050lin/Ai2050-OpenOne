from p4718_panel import *
from p4689_panel import plants,source
import itertools,collections
p18=R
R=P/'p4719'
def material():
    T=[Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json')) for tag in MODELS]
    def tk(w):return [t.encode(' '+w,add_special_tokens=False).ids for t in T]
    def ok(a,b):return all(not set(i)&set(j) for i,j in zip(a,b))
    c=[(i,tk(i['names'][0]),tk(i['names'][1]))for i in plants()]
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
    return dict(rows=prev['rows'][:320]+prev['rows'][328:],donors=row,aux=aux,colors=prev['colors'],model=prev['model'])
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    g=material();print(len(g),collections.Counter(a['family']for a,b in g),g[0])
    write(R/'pairs.json',g)
    for tag in MODELS:
        d=doc19(tag,g);write(R/f'{tag}.json',d);print(tag,d['donors'][0])
    for f in [p18/'final.json',p18/'seal.json',p17/'final.json',P/'p4697/snapshots.json']:old.verify(f);print('verified',f)
