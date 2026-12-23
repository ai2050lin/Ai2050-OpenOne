from p4588_material import *
from p4582_quick import candidates, R82, SOURCE, HUES
D=P/'p4589'
BE=P/'p4534/behavior/local/panel.npz'
def setup():
    check88()
    check(BE,'d21301d554b04ae8f35a6a9bb355eccb85f5b0b6fbcfc18dae7f5da2347fd16b')
    check(P/'p4588/final.json','a0c49fd3fe6094c0db4a2809f0cffad0791951c04bcfd8f0f90a21f94b269657')
    check(R82/'panel.json','4b9174a7ddcff27c11d973803e5cd45152d04c2b8eceb9b8870da0d37bf606b9')
    check(R82/'quick.json','d084cece7120ce610b4d4d3e1d8f7d057577d1756c3812c5d0e4312a995561cf')
    check(SOURCE,'274071d21803b8173d088a777e0accfcf265dc29b5fca0a40b21ba0651560b64')
def majority(c):
    count=Counter(c)
    if len(c)<3:return -1
    i,n=count.most_common(1)[0]
    return int(i) if n*2>len(c)else -1
def pool():
    setup()
    order=lambda v:hashlib.sha256(('4582/'+v).encode()).hexdigest()
    x,ex=candidates();q=[a for pair in x for a in pair]+ex
    reserve=[a for a in q if not a['old'] and int(order(a['genus'])[:8],16)%5==0]
    ids={a['id']for a in reserve}
    need(len(ids)==41 and order('|'.join(sorted(ids)))==jsonread(R82/'panel.json')['reserve'],'reserve')
    source=defaultdict(list)
    for z in csv.DictReader(SOURCE.open(encoding='utf-8-sig')):
        if z['code']not in ids and z['ok']=='True'and z['altConflict']==z['partConflict']=='False'and z['color']in HUES:source[(z['family'],z['genus'])].append(HUES.index(z['color']))
    h=[majority(source[a['family'],a['genus']])for a in reserve]
    rm=dict(n=len(ids),genus=len(set(a['genus']for a in reserve)),reference=sum(v>=0 for v in h),exception=sum(v>=0 and v!=a['gold']for v,a in zip(h,reserve)))
    r=catalog();need(not ids.intersection(a['id']for a in r),'reserve overlap')
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    m=np.load(PP);v=np.load(BE);top=v['obs'][...,:11].argmax(-1);natural=v['top']
    out=[]
    for i,a in enumerate(r):
        tokens=[tk.encode(w).ids for w in a['names']]
        ref=[u['gold']for u in r if u['genus']==a['genus']and u['id']!=a['id']]
        alt=majority(ref)
        out.append(dict(**a,token=tokens,ref=alt,hist=dict(Counter(ref)),exception=bool(alt>=0 and alt!=a['gold']),strong=bool(m['strongFlag'][i]),hits=int((top[i]==a['gold']).sum()),original=int((natural[i]==a['gold']).sum()),clean=not(a['cue'] or m['possible'][i] or set(tokens[0])&set(tokens[1]))))
    print('reserve',rm)
    for clean in [False,True]:
        y=[a for a in out if a['clean'] or not clean]
        ee=[a for a in y if a['exception']]
        good=[a for a in y if a['hits']==4]
        print(clean,len(y),len(ee),Counter(a['hits']for a in ee),len(good),Counter(a['gold']for a in good))
        for a in ee:
            if a['hits']==4:print(a['id'],a['names'],a['gold'],a['ref'],a['original'],a['clean'],sum(b['gold']==a['ref']and b['genus']==a['genus']for b in good))
    save(D/'pool.json',dict(reserve=rm,rows=out))
if __name__=='__main__':pool()
