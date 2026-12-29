"""Main: same-color, re-paired, alternate wording. Extra: two colors held equal, seasons crossed."""
from p4745_panel import *
import csv,re
old45=R;R=P/'p4746';US=P/'p4464/source/plants.csv'
vocab=vocab[:11]+vocab[13:]
windows={'qwen':([24,25,26,27,28],[19,20,21,22,23]),'glm':([22,23,24],[19,20,21]),'llama':([15,16,21],[17,18,19])}
def build():
    rng=np.random.default_rng(4746);old=read(old45/'groups.json')[:491]
    used={n.casefold()for g in old for r in g for n in r['names']}
    rows=list(csv.DictReader(US.open(encoding='utf8')))
    freq=Counter(x['common_name'].strip().casefold()for x in rows)
    bins=defaultdict(list)
    for i,x in enumerate(rows,2):
        a=' '.join(x['scientific_name'].split()[:2]);b=x['common_name'].strip()
        f=x['Flower Color'].lower();s=x['Bloom Period'].lower().split(' ')[-1]
        if x['rank']!='Species'or f not in vocab[:11] or s not in vocab[11:]or freq[b.casefold()]!=1:continue
        if not b or not b.isascii()or not re.fullmatch('[A-Z][a-z]+ [a-z-]+',a):continue
        if {a.casefold(),b.casefold()}&used or any(re.search(r'\b'+c+r'\b',b.lower())for c in vocab+['autumn','gray','grey','gold','scarlet','violet']):continue
        used.update([a.casefold(),b.casefold()])
        bins[(f,s)].append(dict(names=[a,b],sub=a.split()[0],id='US'+str(i),family=x['family'],domain='plant',gold=vocab.index(f),season=vocab.index(s),bloom=x['Bloom Period']))
    extra=[]
    for f in vocab[:11]:
        binsF=[bins[f,s]for s in vocab[11:]]
        for b in binsF:rng.shuffle(b)
        while sum(len(b)>=2 for b in binsF)>=2:
            u,v=sorted(binsF,key=len,reverse=True)[:2]
            if rng.random()<.5:u,v=v,u
            extra.append([u.pop(),v.pop(),v.pop(),u.pop()])
    rng.shuffle(extra)
    primary=[]
    for fold in range(4):
        pool=defaultdict(list)
        for j,g in enumerate(old):
            if j%4!=fold:continue
            for r in g:pool[r['domain'],r['gold']].append(dict(r,source=j,fold=fold))
        groups=[]
        for vs in pool.values():
            rng.shuffle(vs)
            while len(vs)>=4:
                a=vs.pop();grp=[a]
                for _ in range(3):
                    def cost(x):
                        return (x['source']in [y['source']for y in grp],x['family']!=a['family'],abs(len(x['names'][0])-len(a['names'][0])))
                    z=min(vs,key=cost);grp.append(z);vs.remove(z)
                groups.append(grp)
        rng.shuffle(groups)
        primary.append(groups[:96])
    assert all(len(b)==96 for b in primary)
    g=[b[j]for j in range(96)for b in primary]+extra
    assert len({n.casefold()for v in g for r in v for n in r['names']})==8*len(g)
    print(len(g),len(extra),Counter(g[0]['domain']for g in g[:384]),Counter(g[0]['gold']for g in extra))
    return g
def make(tag,groups):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'));out=[]
    cols=[tok.encode(c,add_special_tokens=False).ids for c in vocab]
    assert all(len(c)==1 for c in cols) and cols[:11]==read(old45/f'{tag}.json')['cols']
    for ix,group in enumerate(groups+groups[384:]):
        j=ix if ix<len(groups)else 384+ix-len(groups)
        for n,o in enumerate(group):
            for form,name in enumerate(o['names']):
                q='season' if ix>=len(groups)else 'color'
                want=o['season'] if q=='season'else o['gold']
                attr='flowering season' if q=='season'else 'flower color' if o['domain']=='plant'else 'object color'
                left,mid,end=[('Name: ','\nThe standard ',' is "'),('Record: ','\nUsual ',': "')][j//4%2]
                text=left+name+mid+attr+end;t=tok.encode(text)
                def span(l,r):return [i for i,(a,b) in enumerate(t.offsets) if l<b and r>a]
                lo=len(left);h=lo+len(name)+len(mid)
                N=span(lo,lo+len(name));role=span(h,h+len(attr))
                assert N[-1]<role[0]and N==list(range(N[0],N[-1]+1))
                out.append(dict(group=j,side=n,form=form,name=name,text=text,ids=t.ids,N=N,R=role,q=q,gold=want,family=o['family'],domain=o['domain']))
    print(tag,len(out),max(len(r['ids'])for r in out),out[0],out[-1])
    write(R/f'{tag}.json',dict(model=describe(tag),rows=out,cols=cols,windows=windows[tag]))
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    g=build();write(R/'groups.json',g)
    for k in MODELS:make(k,g)
    if 'seal'in sys.argv:
        files=[*src.glob('p4746*.py'),*R.glob('*.json'),R/'protocol.md',US,old45/'final.json',old44/'verified.json']
        h={str(p.relative_to(ROOT)):sha(p)for p in files}
        for k,v in {**read(old45/'seal.json'),**read(old45/'final.json')['sha256']}.items():
            if k.endswith('.py')or 'p4745\\'in k and Path(k).name in ['track.npz','groups.json','early.npz','qwen.json','llama.json','glm.json']:
                assert sha(ROOT/k)==v,k
                h[k]=v
        write(R/'seal.json',h)
