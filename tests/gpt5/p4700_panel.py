from p4698_panel import *
from pathlib import Path
old98=R
R=P/'p4700'
sets={
'bakery':('chocolate strawberry vanilla carrot lemon coffee pumpkin coconut banana raspberry almond cherry','cake muffin cookie pudding donut pie'),
'textile':('cotton linen silk satin wool velvet canvas denim leather suede','bag shoe sock uniform blouse ribbon tie belt towel coat'),
'plant':('maple pine bamboo oak cedar willow palm elm chestnut cherry apple peach plum birch','branch wood leaf trunk bark root seed'),
'utensils':('steel brass copper silver iron bamboo plastic glass porcelain wooden ceramic','fork bowl spoon plate knife lid kettle pan'),
'drinks':('peach mango grape cranberry pear tomato cherry coconut strawberry apple raspberry watermelon pineapple','juice smoothie milkshake drink sorbet'),
'preserves':('apricot raspberry strawberry almond cocoa ginger peach peanut apple banana pumpkin plum garlic sesame','paste jam butter sauce powder'),
'stone':('stone granite concrete marble limestone brick clay sandstone slate glass','path tower bridge statue bench road wall building floor step'),
'fabrication':('rubber copper iron steel brass plastic aluminum metal wooden ceramic','tube bolt rod chain cable wire pipe screw cap'),
'feathers':('duck chicken goose hawk pigeon owl eagle crow raven parrot robin sparrow turkey penguin swan','wing tail feather beak egg'),
'animal':('dog cat rabbit bear sheep wolf horse goat fox mouse lion tiger cow deer pig','paw tail fur ear eye nose hair'),
'produce':('carrot tomato cucumber pumpkin onion mango peach plum banana grape apple pear potato avocado cherry','slice peel skin flesh seed juice'),
'blossom':('tulip iris sunflower lily orchid poppy lotus daisy clover lavender jasmine','petal flower stem leaf bud pollen')
}
def make():
    check_write(R,4<<30)
    assert not (R/'seal.json').exists()
    blocked={a['word']for f in [old98,base97,history,prev,train]for a in read(f/'qwen.json')['rows']}
    blocked.update(a['word'] for f in ['known','new'] for a in read(prior/f'qwen_{f}.json'))
    toks={k:Tokenizer.from_file(str(path/'tokenizer.json')) for k,path in MODELS.items()}
    rng=np.random.default_rng(4700)
    panels=[]
    for name,(lh,rh) in sets.items():
        bag=[]
        if name=='textile':rh='bag shoe blouse ribbon tie belt coat jacket glove hat shirt dress purse'
        if name=='fabrication':rh='tube bolt rod chain pipe screw cap plate sheet handle rail'
        for word in [u+' '+v for u,v in product(lh.split(),rh.split())]:
            if word.endswith(' paw') and word.split()[0] in 'sheep horse goat deer pig cow'.split():continue
            if word in ['almond jam','peanut jam','sesame jam','plastic pan']:continue
            if word in blocked or any(a in word.split() for a in colors):continue
            ids=[tok.encode(' '+word,add_special_tokens=False).ids for tok in toks.values()]
            if set(map(len,ids))=={2}:bag.append((word,{(k,u)for k,row in enumerate(ids)for u in row}))
        rng.shuffle(bag)
        for ix in range(4):
            selected=[];used=set()
            for w,ids in bag:
                if w not in blocked and used.isdisjoint(ids):
                    selected.append(w);used.update(ids)
                if len(selected)==4:break
            if len(selected)<4:break
            blocked.update(selected)
            anchor=['lemon','snow','coal','grass'][(ix+len(panels)//4)%4]
            panels.append(dict(group=name,words=selected,anchor=anchor))
    print(len(panels),collections.Counter(p['group']for p in panels))
    assert len(panels)>=36
    for tag,tok in toks.items():
        rows=[];cal=[];edges=[]
        for g,p in enumerate(panels):
            for f,(a,b,c)in enumerate(product(range(2),repeat=3)):
                left=['left','right'];verb=['Focus on','Look at'][c]
                temp='On the '+left[a]+' is the {}. On the '+left[1-a]+' is the '+p['anchor']+'. '+verb+' the '+left[b]+' object. What color is it? The answer:'
                for h,w in enumerate(p['words']):
                    r=encode(tok,temp,w)
                    assert r['hi']-r['lo']==2
                    rows.append(dict(r,frame=f,quartet=g,obj=4*g+h,first=a==b))
                    edges.append([len(rows)-1,(len(rows)-1)^1])
            for w in p['words']+[p['anchor']]:cal.append(encode(tok,'Here is the {}. What color is it? The answer:',w))
            assert len(set(len(v['ids'])for v in rows[-32:]))==1
        assert len({tuple(v['ids'][-4:]) for v in rows+cal})==1
        print(tag,rows[0],len(rows),len(cal))
        write(R/f'{tag}.json',dict(rows=rows,cal=cal,edges=edges,colors=read(old98/f'{tag}.json')['colors'],model=describe(tag)))
    write(R/'groups.json',panels)
if __name__=='__main__':make()
