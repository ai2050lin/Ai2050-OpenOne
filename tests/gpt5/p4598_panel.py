"""Source labels only. Do not select pairs by model success."""
from p4597_predict import *
from p4589_pool import candidates,SOURCE,R82
import csv,re
D97=D
D=P/'p4598'
prior='27499eb9d49a3344f52c97b9323cf35e5f64f8f379c3429d39d67b9372903d65'
frames=['Usual flower tint','Common petal color']
def guard98():
    check_write(D,10*2**30)
    check(D97/'final.json',prior)
    for k,v in jsonread(D97/'final.json')['files'].items():check(ROOT/k,v)
    check(SOURCE,'274071d21803b8173d088a777e0accfcf265dc29b5fca0a40b21ba0651560b64')
    check(R82/'panel.json','4b9174a7ddcff27c11d973803e5cd45152d04c2b8eceb9b8870da0d37bf606b9')
    check(R82/'quick.json','d084cece7120ce610b4d4d3e1d8f7d057577d1756c3812c5d0e4312a995561cf')
    for k in ['tokenizer.json','model.safetensors.index.json']:check(b.MODEL/k,ix['snapshot']['hashes'][k])
def key(v):return hashlib.sha256(('4598/'+str(v)).encode()).hexdigest()
def build():
    guard98()
    D.mkdir(exist_ok=True)
    need(not (D/'panel.json').exists(),'sealed')
    old=panel96('dev')[0]+panel96('test')[0]
    families={v['family']for v in old};oldnames={v['text'].split('\n')[2].casefold()for v in old}
    seen={v['id']for v in jsonread(P89/'pool.json')['rows']}|{v['id']for v in jsonread(R82/'panel.json')['plants']}
    q,ex=candidates();q=[v for p in q for v in p]+ex
    order=lambda v:hashlib.sha256(('4582/'+v).encode()).hexdigest()
    reserve={v['id']for v in q if not v['old']and int(order(v['genus'])[:8],16)%5==0}
    need(len(reserve)==41 and order('|'.join(sorted(reserve)))==jsonread(R82/'panel.json')['reserve'],'reserved')
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    R=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    def allnames(row):return [(row['taxon'],'taxon')]+[(x[0],x[1])for x in json.loads(row['aliases'])]
    idx=defaultdict(set)
    for r in R:
        for s,j in allnames(r):idx[s.strip().casefold()].add(r['code'])
    by=defaultdict(list);lookup=defaultdict(list);items=[]
    banned='Pinaceae Cupressaceae Osmundaceae Thelypteridaceae Parkeriaceae Dicksoniaceae Taxaceae'.split()
    for z in R:
        if z['ok']!='True' or z['altConflict']!='False' or z['partConflict']!='False' or z['color']not in HUES:continue
        if z['family'] in families|set(banned) or z['code'] in reserve:continue
        used=set()
        for name,src in allnames(z):
            lo=name.strip().casefold()
            if src not in ('taxon','common','vern','syn') or len(idx[lo])>1 or lo in oldnames or lo in used:continue
            if len(lo)<4 or name.strip()!=name or not re.fullmatch(r"[A-Za-z][A-Za-z .'-]+",name):continue
            if any(v in lo for v in HUES+['violet','grey','cream','scarlet','lavender','gold','crimson','silver','azure','indigo','coral','ivory']):continue
            tokens=tk.encode(name).ids
            if not 2<=len(tokens)<=11:continue
            if src not in ('taxon','common'):continue
            used.add(lo)
            u=dict(id=z['code'],family=z['family'],genus=z['genus'],name=name,form=int(src!='taxon'),token=tokens,gold=HUES.index(z['color']),source=z['line'],old=z['code']in seen,strong=z['strong']=='True')
            items.append(u);by[(z['family'],len(tokens),u['form'])].append(u);lookup[u['id']].append(u)
    def rank(u):return (u['old'],not u['strong'],key(u['name']))
    main=[];aliases=[]
    for k in sorted(by):
        vv=sorted(by[k],key=rank)
        pool=vv.copy()
        while pool:
            a=pool.pop(0)
            opts=[v for v in pool if v['gold']!=a['gold']and a['id']!=v['id']]
            if not opts:continue
            h=min(opts,key=lambda v:(a['genus']!=v['genus'],rank(v)))
            pool.remove(h)
            if key(a['name'])>key(h['name']):a,h=h,a
            main.append((a,h))
        for h in vv:
            for a in lookup[h['id']]:
                if a['form']==h['form'] or set(a['token'])&set(h['token']):continue
                opts=[w for w in vv if w['id']!=a['id'] and w['gold']==a['gold'] and not (set(w['token'])&set(a['token']))]
                if not opts:continue
                w=min(opts,key=lambda v:(a['genus']!=v['genus'],rank(v)))
                aliases.append((a,h,w))
    chosen={};rr=[]
    def add(u):
        k=u['name']
        if k not in chosen:
            chosen[k]=len(rr);rr.append(u)
        return chosen[k]
    cc=[dict(a=add(a),b=add(h))for a,h in main]
    triples=[dict(a=add(a),t=add(h),w=add(w),equal=len(a['token'])==len(h['token']),genus=a['genus']==w['genus'])for a,h,w in aliases]
    for v in rr:
        v['start']=5;v['end']=5+len(v['token'])
        v['texts']=['Plant catalog.\nSpecies\n'+v['name']+'\n'+frame+': "'for frame in frames]
        v['inputs']=[tk.encode(s).ids for s in v['texts']]
        need(all(j[5:-7]==v['token'] and j[:5]==old[0]['ids'][:5] for j in v['inputs']),'context')
    need(not {v['id'] for v in rr}&({v['id']for v in old}|reserve),'contamination')
    for fr in range(2):need(len({tuple(u['inputs'][fr][-7:]) for u in rr})==1,'suffix')
    for tag,ss in [('main',cc),('alias',triples),('equal',[v for v in triples if v['equal']]),('genus',[v for v in triples if v['genus']])]:
        print(tag,len(ss),len({rr[z['a']]['family']for z in ss}))
    print(len(rr),len(set(v['id']for v in rr)),len(families),sum(v['old']for v in rr))
    save(D/'panel.json',dict(rows=rr,main=cc,aliases=triples,frames=frames,oldFamilies=sorted(families),source=sha(SOURCE),reserve=41,code=sha(Path(__file__))))
if __name__=='__main__':build()
