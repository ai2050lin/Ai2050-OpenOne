from p4609_panel import *
import re,csv
from collections import Counter,defaultdict
V=P/'p4623';U=P/'p4622'
source=P/'p4535/sources/local/cases.csv'
old=P/'p4602/panel.json'
def key(x):return hashlib.sha256(('4623/'+str(x)).encode()).hexdigest()
def build():
    check_write(V,14<<30);V.mkdir(exist_ok=True)
    assert not (V/'seal.json').exists()
    assert sha(source)=='274071d21803b8173d088a777e0accfcf265dc29b5fca0a40b21ba0651560b64'
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    hues='black blue brown gray green orange pink purple red white yellow'.split()
    exclude=set(q['family']for q in read(old)['pairs'])
    ban=exclude|set('Pinaceae Cupressaceae Osmundaceae Thelypteridaceae Parkeriaceae Dicksoniaceae Taxaceae'.split())
    rows=list(csv.DictReader(source.open(encoding='utf-8-sig')))
    idx=defaultdict(set)
    for r in rows:
        for name in [r['taxon']]+[v[0]for v in json.loads(r['aliases'])]:idx[name.strip().lower()].add(r['code'])
    items=[]
    for r in rows:
        if r['family']in ban or r['color']not in hues or r['ok']!='True'or r['altConflict']!='False'or r['partConflict']!='False':continue
        if int(hashlib.sha256(('4582/'+r['genus']).encode()).hexdigest()[:8],16)%5==0:continue
        def ok(v):
            return len(idx[v.lower()])==1 and re.fullmatch(r"[A-Za-z][A-Za-z .'-]{3,}",v) and v==v.strip() and not any(w in v.lower() for w in hues+'violet grey cream scarlet lavender gold crimson silver azure indigo coral ivory'.split()) and 2<=len(tok.encode(v).ids)<=11
        a=r['taxon']
        if not ok(a):continue
        bs=[v for v,k,*_ in json.loads(r['aliases'])if k=='common' and ok(v)and not set(tok.encode(a).ids)&set(tok.encode(v).ids)]
        if not bs:continue
        items.append(dict(id=r['code'],names=[a,min(bs,key=key)],gold=hues.index(r['color']),family=r['family'],genus=r['genus'],strong=r['strong'],line=r['line']))
    n=Counter((r['family'],r['gold'])for r in items)
    pool=[r for r in items if n[r['family'],r['gold']]>=2]
    assert len(set(x['id'] for x in pool))==len(pool)
    print(len(pool),len(set(r['family']for r in pool)),Counter(r['gold']for r in pool))
    write(V/'pool.json',pool)
if __name__=='__main__':build()
