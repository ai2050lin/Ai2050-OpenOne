from p4709_panel import *
prev09=R
R=P/'p4710'
families10=[('quick quiet happy','fast silent glad'),('angry rich cold','mad wealthy cool'),('sad short big','unhappy brief large')]
def collect():
    used={w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']]}
    used.update(w for x in read(prev06/'groups.json')for w in x['names'])
    used.update(w for x in read(prev07/'groups.json')for w in x['names'])
    used.update(w for x in read(prev08/'groups.json')for w in x['names'])
    used.update(w for x in read(prev09/'groups.json')for w in x['names'])
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    pool=[]
    for theme,(a,b)in sets.items():
        for l,r in product(a.split(),b.split()):
            if theme=='animal' and r=='paw' or theme=='preserves' and r=='jam' or l in colors or r in colors or l+' '+r in used:continue
            if (l,r) in [('wooden','cable'),('wooden','pipe')] or l=='silver' or (theme=='utensils' and r in ('wire','cable')):continue
            ids=[z.encode(' '+l+' '+r,add_special_tokens=False).ids for z in toks]
            if all(len(x)==2 for x in ids):pool.append((l+' '+r,theme,{(i,y)for i,x in enumerate(ids)for y in x}))
    print('pool',len(pool))
    rng=np.random.default_rng(4710)
    out=[]
    for g in range(36):
        words=[];cats=[];taken=set()
        rng.shuffle(pool)
        for w,cat,u in pool:
            if cat not in cats and taken.isdisjoint(u) and w not in used:
                words.append(w);cats.append(cat);taken|=u;used.add(w)
                if len(words)==3:break
        assert len(words)==3,g
        if words[0]=='ceramic wire':
            words[0],words[1]=words[1],words[0]
            cats[0],cats[1]=cats[1],cats[0]
        out.append(dict(names=words,categories=cats))
    return out

from itertools import product
bases=['This is a description of some objects.','Here is a short list of objects.']
doses=[(1.,0.),(0.,1.),(1.,1.),(.25,.75),(.75,.25),(.5,.5),(-.5,.5),(.5,-.5),(.75,.75),(.25,.25),(.75,.5),(.5,.75)]
windows=[(14,20),(20,26),(26,32),(32,40)]
def make(tag,groups):
    prior=read(prev09/f'{tag}.json')
    train=prior['rows']
    oldgroups=read(prev09/'groups.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    n=len(train[0]['ids'])
    def ids(w):return tok.encode(' '+w,add_special_tokens=False).ids
    def build(g,item,lex,verb,conditions):
        order=np.random.default_rng(4710+g).permutation(3).tolist()
        labels=list(itertools.permutations(range(3)))[(g//3+g%3)%6]
        a,b=[s.split()for s in lex]
        names=item['names']
        parts=['The '+a[labels[j]]+' object is the '+names[order[j]]+'.'for j in range(3)]
        for c,mode,slot in product(conditions,[0,1],[1,2]):
            start=(bases+[parts[0],parts[0].replace(' object ',' item ')])[c]
            cue=(b if mode else a)[labels[slot]]
            prompt=' '.join([start,*parts[1:],verb+' the '+cue+' object. What color is it? The answer:'])
            z=tok.encode(prompt).ids
            assert len(z)==n and z[-11:-10]==ids(cue),(tag,prompt,z,n)
            assert (z[-11]in z[:-11])==bool(mode==0)
            for j in [1,2]:assert z[-33+j*8:-31+j*8]==ids(names[order[j]])
            yield dict(g=g,fam=g%3,order=order,slot=slot,c=c,mode=mode,text=prompt,ids=z)
    cal=[];rows=[];oldverb=[];oldname=[];oldlex=[]
    for g,item in enumerate(groups):
        for name in item['names']:
            for frame0 in ['Here is the {}. What color is it? The answer:','Here is the {}. Its usual color is:']:
                cal.append(encode(tok,frame0,name))
        lex=families10[g%3]
        rows.extend(build(g,item,lex,'Look at',range(4)))
        oldverb.extend(build(g,item,lex,'Point at',[2]))
        oldlex.extend(build(g,item,families09[g%6],'Look at',[2]))
        oldname.extend(build(g,oldgroups[g],lex,'Look at',[2]))
    for i,r in enumerate(rows):
        z=r['ids']
        assert z[-30:]==rows[i^8]['ids'][-30:]==rows[i^4]['ids'][-30:]
        assert [j-n for j,(x,y)in enumerate(zip(z,rows[i^1]['ids']))if x!=y]==[-11]
        if r['c']==2:assert [j-n for j,(x,y)in enumerate(zip(z,rows[i^4]['ids']))if x!=y]==[-36]
    return dict(model=describe(tag),colors=prior['colors'],train=train,rows=rows,oldverb=oldverb,oldlex=oldlex,oldname=oldname,cal=cal)
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    groups=collect();write(R/'groups.json',groups)
    for tag in MODELS:
        d=make(tag,groups)
        print(tag,len(d['rows']),d['rows'][8]['text'])
        write(R/f'{tag}.json',d)
