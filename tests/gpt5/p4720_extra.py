"""Independent material extension after learning the small size of the first qualification set. Local only."""
from p4720_panel import *
import json
primary=R
R=R/'extension'
source35=P/'p4535/sources/local/cases.csv'
archive=P/'flower_species_colour_v1/congeneric-alias-card/plantlst.txt'
def expand():
    prior=read(primary/'roster.json')['plants']+[p for path in (first,prev)for pair in read(path/'pairs.json')for p in pair]
    ban={p['obj']for p in prior};seen={s.lower()for p in prior for s in p['names']}
    ts=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in MODELS.values()]
    def tk(w):return [t.encode(' '+w,add_special_tokens=False).ids for t in ts]
    def ok(u,v):return all(set(i).isdisjoint(j)for i,j in zip(u,v))
    def tri(n):
        w=re.sub('[^a-z]','',n.lower())
        return set(w[i:i+3]for i in range(len(w)-2))
    groups=collections.defaultdict(list)
    raw={r['Symbol']:r for r in csv.DictReader(archive.open(encoding='cp1252',errors='replace')) if not r['Synonym Symbol']}
    for x in csv.DictReader(source35.open(encoding='utf-8-sig')):
        if x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae')or x['color']not in colors or x['code']in ban:continue
        a=x['taxon'];m=tk(a)
        for b,k,i in json.loads(x['aliases']):
            if k!='common' or not b.isascii() or a.lower()in seen or b.lower()in seen or any(h in (a+' '+b).lower() for h in colors+['violet','grey','cream','scarlet','lavender','gold','crimson','silver','rose']):continue
            n=tk(b)
            if not ok(m,n)or max(map(len,m+n))>13:continue
            r=raw[x['code']]
            if r['Common Name']!=b or ' '.join(r['Scientific Name with Author'].split()[:2])!=a:continue
            z=dict(obj=x['code'],names=[a,b],family=x['family'],genus=x['genus'],gold=[colors.index(x['color'])],strong=x['strong']=='True',tables=x['tables'],line=i)
            groups[x['family'],x['genus'],x['color']].append((z,m,n))
    plants={};edges=[]
    for key,l in sorted(groups.items()):
        for (a,m,n),(b,s,z) in itertools.combinations(l,2):
            if not(ok(m,z)and ok(s,n)and ok(n,z)):continue
            names=[*a['names'],*b['names']]
            clean=all(not tri(names[i])&tri(names[j])for i,j in [(0,1),(2,3),(0,3),(2,1),(1,3)])
            gap=[sum(abs(len(x)-len(y))for x,y in zip(u,v))for u,v in [(m,s),(n,z)]]
            edges.append(dict(ab=[a['obj'],b['obj']],genus=key[1],gap=gap,clean=clean,strong=a['strong']and b['strong']))
            for p in (a,b):plants[p['obj']]=p
    assert len({n.lower()for a in plants.values()for n in a['names']})==2*len(plants)
    return list(plants.values()),edges
if __name__=='__main__':
    check_write(R,4<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    p,e=expand();print(len(p),len(e),len(set(a['genus'] for a in p)),sum(a['strong']for a in e))
    write(R/'roster.json',dict(plants=p,edges=e))
    for tag in MODELS:
        a=doc19(tag,[p]);a['rows']=read(primary/f'{tag}.json')['rows'][320:368];write(R/f'{tag}.json',a)
        print(tag,len(a['aux']),max(len(z['ids'])for z in a['donors']))
