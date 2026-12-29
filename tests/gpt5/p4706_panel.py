from p4705_panel import *
import itertools
prev05=R
R=P/'p4706'
families=[('small medium large','tiny average big'),('cold warm hot','chilly mild heated'),('happy sad angry','glad unhappy mad')]
def collect():
    used={w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']]}
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    pool=[]
    for theme,(a,b)in sets.items():
        for l,r in product(a.split(),b.split()):
            if theme=='animal' and r=='paw' or theme=='preserves' and r=='jam' or l in colors or r in colors or l+' '+r in used:continue
            if l=='silver' or (theme=='utensils' and r in ('wire','cable')):continue
            ids=[z.encode(' '+l+' '+r,add_special_tokens=False).ids for z in toks]
            if all(len(x)==2 for x in ids):pool.append((l+' '+r,theme,{(i,y)for i,x in enumerate(ids)for y in x}))
    print('pool',len(pool))
    rng=np.random.default_rng(4706)
    out=[]
    for g in range(32):
        words=[];cats=[];taken=set()
        rng.shuffle(pool)
        for w,cat,u in pool:
            if cat not in cats and taken.isdisjoint(u) and w not in used:
                words.append(w);cats.append(cat);taken|=u;used.add(w)
                if len(words)==3:break
        assert len(words)==3,g
        out.append(dict(names=words,categories=cats))
    return out
def build(tag,groups):
    source=read(prev05/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    oldrows=source['rows'][:512]
    n=len(oldrows[0]['ids'])
    rows=[];three=[];cal=[]
    def single(w):return tok.encode(' '+w,add_special_tokens=False).ids
    rng=np.random.default_rng(47061)
    for g,q in enumerate(groups):
        names=q['names']
        for w in names:cal.append(encode(tok,'Here is the {}. What color is it? The answer:',w))
        # Four orthogonal base cells and their two new verbs, paired by xor 2.
        for u in [0,2,4,6] if g%2==0 else [1,3,5,7]:
            for c,verb in enumerate(['Think about','Point to']):
                for bit in range(2):
                    f=frames[2*u+bit]
                    template=frame(f,'{}',names[2]).replace('Focus on',verb)
                    row=encode(tok,template,names[0]);lo=row['lo'];other=lo+(-8 if f&4 else 8)
                    assert row['ids'][other:other+2]==single(names[2]) and len(row['ids'])==n
                    rows.append(dict(row,g=g,context=c,frame=f,reflo=other,chosen=(f>>1)%2==bit))
        order=rng.permutation(3)
        orient=rng.permutation(3)
        for fam,(labels0,near) in enumerate(families):
            assert not set(sum(map(single,labels0.split()),[]))&set(sum(map(single,near.split()),[]))
            for mode,(labels1,cues) in enumerate([(labels0,labels0),(labels0,near),('A B C','A B C'),(labels0,'X Y Z')]):
                for rot in range(3):
                    # Slots have a constant name order within group, independent of label assignment.
                    lab=[int((int(z)+rot)%3)for z in orient]
                    lab=[(z+fam)%3 for z in lab]
                    if mode==2:labels1=cues=['A B C','D E F','G H I'][fam]
                    prefix=' '.join('The '+labels1.split()[lab[j]]+' object is the '+names[order[j]]+'.'for j in range(3))
                    for j in range(3):
                        text=prefix+' Look at the '+cues.split()[lab[j]]+' object. What color is it? The answer:'
                        ids=tok.encode(text).ids;loc=[n-33+i*8 for i in range(3)]
                        assert len(ids)==n and all(ids[pos:pos+2]==single(names[order[i]])for i,pos in enumerate(loc))
                        three.append(dict(text=text,ids=ids,loc=loc,g=g,fam=fam,mode=mode,rot=rot,slot=j,order=order.tolist(),cue=lab[j]))
    for i,x in enumerate(rows):
        assert [j for j,(u,v)in enumerate(zip(x['ids'],rows[i^1]['ids']))if u!=v]==[n-11]
        assert x['ids'][-11:]==rows[i^2]['ids'][-11:]
    assert len(rows)==512
    return dict(train=oldrows,rows=rows,cal=cal,three=three,model=describe(tag),colors=source['colors'])
if __name__=='__main__':
    check_write(R,5<<30)
    R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    groups=collect();write(R/'groups.json',groups)
    for tag in MODELS:
        doc=build(tag,groups);write(R/f'{tag}.json',doc)
        print(tag,len(doc['three']),doc['rows'][0]['text'])
