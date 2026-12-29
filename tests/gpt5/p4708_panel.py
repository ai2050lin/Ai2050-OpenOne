from p4707_math import *
prev07=R
R=P/'p4708'
relations=[('clever strange costly','smart odd expensive'),('powerful beautiful usual','strong pretty normal'),('false distant rare','fake far unusual')]
def collect():
    used={w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']]}
    used.update(w for x in read(prev06/'groups.json')for w in x['names'])
    used.update(w for x in read(prev07/'groups.json')for w in x['names'])
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    pool=[]
    for theme,(a,b)in sets.items():
        for l,r in product(a.split(),b.split()):
            if theme=='animal' and r=='paw' or theme=='preserves' and r=='jam' or l in colors or r in colors or l+' '+r in used:continue
            if (l,r) in [('wooden','cable'),('wooden','pipe')] or l=='silver' or (theme=='utensils' and r in ('wire','cable')):continue
            ids=[z.encode(' '+l+' '+r,add_special_tokens=False).ids for z in toks]
            if all(len(x)==2 for x in ids):pool.append((l+' '+r,theme,{(i,y)for i,x in enumerate(ids)for y in x}))
    print('pool',len(pool))
    rng=np.random.default_rng(4708)
    out=[]
    for g in range(32):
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
def make(tag,groups):
    doc=read(prev07/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    train=doc['binary'];dyn=train
    tr3=[r for r in doc['three'] if r['mode']=='near']
    n=len(train[0]['ids'])
    def tokens(w):return tok.encode(' '+w,add_special_tokens=False).ids
    binary=[];three=[];cal=[]
    rng=np.random.default_rng(4708)
    for g,q in enumerate(groups):
        names=q['names']
        for w in names:cal.append(encode(tok,'Here is the {}. What color is it? The answer:',w))
        for u in [g%4,4+((g+1)%4)]:
            for c,verb in enumerate(['Turn to','Look for']):
                for bit in range(2):
                    f=frames[2*u+bit]
                    row=encode(tok,frame(f,'{}',names[2]).replace('Focus on',verb),names[0])
                    lo=row['lo'];other=lo+(-8 if f&4 else 8)
                    assert row['ids'][other:other+2]==tokens(names[2]) and len(row['ids'])==n
                    binary.append(dict(row,g=g,context=c,frame=f,reflo=other,chosen=(f>>1)%2==bit,slot=(f>>2&1)^((f>>1&1)^bit)))
        for fam,(base,near)in enumerate(relations):
            order=rng.permutation(3).tolist();labs=rng.permutation(3).tolist()
            options=[('exact',base,base),('near',base,near),('null',base,'X Y Z')]

            for mode,labels1,cues in options:
                prefix=' '.join('The '+labels1.split()[labs[j]]+' object is the '+names[order[j]]+'.'for j in range(3))
                for j in range(3):
                    text=prefix+' Refer to the '+cues.split()[labs[j]]+' object. What color is it? The answer:'
                    ids=tok.encode(text).ids
                    assert len(ids)==n and all(ids[n-33+i*8:n-31+i*8]==tokens(names[order[i]])for i in range(3))
                    if mode in ['near','null']:assert ids[-11]not in ids[:-11]
                    three.append(dict(g=g,fam=fam,mode=mode,slot=j,order=order,cue=labs[j],ids=ids,text=text))
    for i,r in enumerate(binary):
        assert [j for j,(a,b)in enumerate(zip(r['ids'],binary[i^1]['ids']))if a!=b]==[n-11]
        assert int(r['ids'][-11]!=r['ids'][min(r['lo'],r['reflo'])-4])==r['slot']
    for i,r in enumerate(three):
        assert [j for j,(a,b)in enumerate(zip(r['ids'],three[i//3*3+(i+1)%3]['ids']))if a!=b]==[n-11]
    return dict(model=describe(tag),colors=doc['colors'],dyn=dyn,old=tr3,binary=binary,near=[r for r in three if r['mode']=='near'],exact=[r for r in three if r['mode']=='exact'],null=[r for r in three if r['mode']=='null'],cal=cal)

if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    groups=collect()
    write(R/'groups.json',groups)
    for tag in MODELS:
        d=make(tag,groups)
        print(tag,d['binary'][0]['text'],d['near'][0]['text'],{k:len(v)for k,v in d.items()})
        write(R/f'{tag}.json',d)
