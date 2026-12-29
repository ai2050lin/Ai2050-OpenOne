"""Eligibility, semantic labels and lexical competitors under position reversal."""
from p4710_panel import *
prev10=R
R=P/'p4712'
TRAIN=24
TEST=40
FIT=TRAIN*32
N=TEST*32
# Third item can repeat the query verbatim while being outside the requested set.
learn=[('happy glad','quiet silent','quick'),('angry mad','rich wealthy','cold'),('big large','sad unhappy','short')]
hold=[('wide broad','lucky fortunate','dirty'),('round circular','scary frightening','fresh'),
      ('easy simple','dark dim','young'),('high tall','intelligent smart','wet')]
extra={'baked':('pineapple cinnamon butter orange oat honey apple peach blueberry sugar ginger cheese rice corn potato', 'cake cookie bread roll muffin pie'),
 'wear':('cotton silk leather linen rubber plastic nylon wool denim','hat boot glove jacket strap shirt skirt sock dress'),
 'metal':('copper steel brass iron aluminum gold bronze','ring coin statue bell chain key watch button'),
 'forest':('apple pine oak peach lemon cherry pear maple mango palm', 'tree leaf bark root twig wood'),
 'building':('wooden brick glass concrete stone granite marble steel','wall fence pillar gate floor tile bridge bench post'),
 'paper':('paper cardboard plastic glass rubber','cup bag plate tube box cover sheet bottle ball'),
 'animal2':('fox dog cat goat bear horse wolf mouse sheep rabbit tiger lion','coat nose hair tail ear fur tooth'),
 'food':('bean tomato carrot potato onion garlic pepper cheese chicken mushroom','soup sauce powder paste slice')}
def groups():
    used={w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']]}
    for f in (prev06,prev07,prev08,prev09,prev10):
        used.update(w for x in read(f/'groups.json') for w in x['names'])
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    pool=[]
    for theme,(a,b) in extra.items():
        for l,r in product(a.split(),b.split()):
            w=l+' '+r
            ids=[tok.encode(' '+w,add_special_tokens=False).ids for tok in toks]
            if w not in used and l not in colors and r not in colors and all(len(z)==2 for z in ids):
                pool.append((w,theme,{(i,y) for i,q in enumerate(ids) for y in q}))
    rng=np.random.default_rng(4712)
    result=read(prev10/'groups.json')[:TRAIN]
    print('new pool',len(pool))
    for g in range(TEST):
        rng.shuffle(pool)
        names=[];cats=[];u=set()
        for w,c,v in pool:
            if c not in cats and u.isdisjoint(v) and w not in used:
                names.append(w);cats.append(c);u|=v;used.add(w)
                if len(names)==3:break
        assert len(names)==3
        result.append(dict(names=names,categories=cats))
    return result
def make(tag,gs):
    rows=[];cal=[]
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def ids(w):return tok.encode(' '+w,add_special_tokens=False).ids
    for g,x in enumerate(gs):
        train=g<TRAIN
        fs=learn if train else hold
        fam=g%len(fs)
        u,v,d=fs[fam]
        pair=[u.split(),v.split()]
        pat=g if train else (g-TRAIN)%20
        if pat//(2*len(fs))%2:pair.reverse()
        letter=(pat//len(fs))%2
        group='AB'[letter]
        word='Group' if train else 'Set'
        ask=('In group '+group+', find the ' if train else 'From set '+group+', choose the ')
        names=x['names']
        for w in names:
            for frame in ['Here is the {}. What color is it? The answer:','Here is the {}. Its usual color is:']:
                cal.append(encode(tok,frame,w))
        for pos,active,match,near,focus in product(range(2),repeat=5):
            def clause(b,a,w):return word+' '+b+': The '+a+' object is the '+w+'.'
            head=clause(group if active else 'BA'[letter],pair[0][1] if match else d,names[2])
            parts=[clause(group,pair[i][0],names[i]) for i in (pos,1-pos)]
            cue=pair[focus][near]
            text=' '.join([head,*parts,ask+cue+' object. What color is it? The answer:'])
            z=tok.encode(text).ids
            off=len(z)-50
            assert off==dict(qwen=0,glm=2,llama=1)[tag] and z[-11:][:1]==ids(cue),(tag,text,tok.encode(text).tokens)
            for j,idx in enumerate([2,pos,1-pos]):
                assert z[off+8+11*j:off+10+11*j]==ids(names[idx])
            rows.append(dict(g=g,fam=fam,group=group,pos=pos,active=active,match=match,near=near,focus=focus,text=text,ids=z))
    for i,r in enumerate(rows):
        for flip,at in [(1,39),(2,39),(4,4),(8,1)]:
            assert [j for j,(u,v)in enumerate(zip(r['ids'][-50:],rows[i^flip]['ids'][-50:]))if u!=v]==[at]
    assert len(set(a['text']for a in rows))==len(rows)
    bridge=[]
    for r in rows[FIT:]:
        if r['match']:
            a=r['text'].replace('Set ','Group ').replace('From set ','In group ').replace(', choose the ',', find the ')
            z=tok.encode(a).ids
            assert len(z)==len(r['ids']) and z[-11:]==r['ids'][-11:]
            bridge.append(dict(text=a,ids=z))
    return dict(model=describe(tag),colors=read(prev10/f'{tag}.json')['colors'],cal=cal,rows=rows,bridge=bridge)
if __name__=='__main__':
    check_write(R,8<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    g=groups()
    write(R/'groups.json',g)
    for tag in MODELS:
        m=make(tag,g);write(R/f'{tag}.json',m);print(tag,len(m['rows']),m['rows'][FIT+6]['text'])
