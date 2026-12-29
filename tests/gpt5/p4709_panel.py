from p4708_panel import *
prev08=R
R=P/'p4709'
families09=relations+[('ill noisy tiny','sick loud little'),('close slim bright','near thin shiny'),('brave afraid tough','bold scared hard')]
def collect():
    used={w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']]}
    used.update(w for x in read(prev06/'groups.json')for w in x['names'])
    used.update(w for x in read(prev07/'groups.json')for w in x['names'])
    used.update(w for x in read(prev08/'groups.json')for w in x['names'])
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    pool=[]
    for theme,(a,b)in sets.items():
        for l,r in product(a.split(),b.split()):
            if theme=='animal' and r=='paw' or theme=='preserves' and r=='jam' or l in colors or r in colors or l+' '+r in used:continue
            if (l,r) in [('wooden','cable'),('wooden','pipe')] or l=='silver' or (theme=='utensils' and r in ('wire','cable')):continue
            ids=[z.encode(' '+l+' '+r,add_special_tokens=False).ids for z in toks]
            if all(len(x)==2 for x in ids):pool.append((l+' '+r,theme,{(i,y)for i,x in enumerate(ids)for y in x}))
    print('pool',len(pool))
    rng=np.random.default_rng(4709)
    out=[]
    for g in range(48):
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
levels=[-.5,0.,.25,.5,.75,1.]
axis=[0.,.5,1.]
anchor=list(product(axis,repeat=2))
hold=[z for z in product(levels,repeat=2)if z not in anchor]
def make(tag,groups):
    prev=read(prev08/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    n=len(prev['near'][0]['ids'])
    def ids(w):return tok.encode(' '+w,add_special_tokens=False).ids
    rng=np.random.default_rng(4709)
    panel=[];oldverb=[];oldname=[];cal=[]
    for g,item in enumerate(groups):
        names=item['names']
        for name in names:cal.append(encode(tok,'Here is the {}. What color is it? The answer:',name))
        fam=g%6
        src,syn=[s.split()for s in families09[fam]]
        labs=np.array(list(itertools.permutations(range(3))))[(g//6+fam)%6].tolist()
        order=rng.permutation(3).tolist()
        parts=['The '+src[labs[j]]+' object is the '+names[order[j]]+'.'for j in range(3)]
        filler=['This is a description of some objects.','Here is a short list of objects.'][(g//6+fam)%2]
        for count,mode,slot in product([2,3],['exact','near'],[1,2]):
            prefix=' '.join([parts[0]if count==3 else filler]+parts[1:])
            cue=(src if mode=='exact'else syn)[labs[slot]]
            for target,verb in [(panel,'Point at'),(oldverb,'Refer to')]:
                text=prefix+' '+verb+' the '+cue+' object. What color is it? The answer:'
                z=tok.encode(text).ids
                assert len(z)==n and z[-11:-10]==ids(cue),(tag,text,z,n)
                assert all(z[-33+8*j:-31+8*j]==ids(names[order[j]])for j in range(3-count,3))
                assert (z[-11] in z[:-11])==(mode=='exact')
                target.append(dict(g=g,fam=fam,count=count,mode=mode,slot=slot,order=order,labels=labs,text=text,ids=z))
    train=prev['exact']+prev['near']
    for r in train:
        text=r['text'].replace(' Refer to the ',' Point at the ')
        z=tok.encode(text).ids
        assert len(z)==n and z[:-14]==r['ids'][:-14] and z[-12:]==r['ids'][-12:]
        oldname.append(dict(r,text=text,ids=z))
    for i,r in enumerate(panel):
        z=r['ids']
        for j in [i^1,i^2]:
            assert [k for k,(x,y)in enumerate(zip(z,panel[j]['ids']))if x!=y]==[n-11]
        assert z[-30:]==panel[i^4]['ids'][-30:]
    return dict(model=describe(tag),colors=prev['colors'],rows=panel,oldverb=oldverb,oldname=oldname,train=train,cal=cal)
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    groups=collect();write(R/'groups.json',groups)
    for tag in MODELS:
        d=make(tag,groups)
        print(tag,len(d['rows']),d['rows'][6]['text'])
        write(R/f'{tag}.json',d)
