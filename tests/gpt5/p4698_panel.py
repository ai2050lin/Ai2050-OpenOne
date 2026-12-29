from p4697_panel import *
from itertools import product
base97=R
R=P/'p4698'
starts=['Here is the {}.', 'Think about the {}.']
tails=[' In ordinary lighting, what is the typical color?', ' What is the typical color, in ordinary lighting?']
ends=[' The answer:', ' The answer is']
spec=[(starts[a]+tails[b]+ends[c],2*d)for a,b,c,d in product(range(2),repeat=4)]
spec+=[(starts[a]+frames[b].split('}.')[1],2*d)for a,b,d in product(range(2),repeat=3)]
pools={
'fabric':('linen wool silk velvet cotton satin leather denim','napkin mitten glove scarf sweater jacket blouse curtain blanket cushion cap wallet skirt vest'),
'wood':('pine walnut oak maple cedar bamboo birch cherry','chair door panel shelf table desk spoon bowl bench cabinet frame'),
'vessel':('bronze brass ceramic copper steel glass stone clay porcelain','cup bell jar ring plate kettle pot handle mug vase lamp bowl'),
'juice':('peach mango guava pineapple pear raspberry grape plum apple cranberry apricot banana cherry tomato','nectar jam pulp juice jelly puree syrup smoothie'),
'grain':('barley rice corn rye wheat oat coconut almond','flour bran milk bread cake biscuit cracker cookie'),
'field':('iris daisy lily orchid dahlia sunflower poppy violet tulip lotus clover','leaf stem petal bud seed root blossom'),
'creature':('fox wolf rabbit goat bear cat dog mouse horse pig cow','fur tail ear nose skin hair coat eye'),
'bird':('duck goose eagle sparrow raven pigeon owl swan hawk crow','feather beak wing egg foot tail'),
'rocks':('granite marble sandstone slate limestone basalt quartz','tile wall pillar step slab floor statue block'),
'spice':('ginger cocoa garlic turmeric mint pepper chili sage tea coffee basil','powder paste extract oil stain')
}
allowed={'grain':{'flour','bread','cake','biscuit','cracker','cookie'},'fabric':{'scarf','glove','jacket','skirt','vest','cap','cushion','curtain'},'vessel':{'cup','plate','pot','handle','mug','vase','bowl'}}
fresh={k:' '.join(a+'-'+b for a,b in product(u.split(),v.split()) if k not in allowed or b in allowed[k])for k,(u,v)in pools.items()}
def make():
    from p4696_panel import groups
    check_write(R,8<<30)
    assert not (R/'groups.json').exists()
    excluded={a['word']for f in [base97,history,prev,train]for a in read(f/'qwen.json')['rows']}
    excluded.update(a['word'] for f in ['known','new'] for a in read(prior/f'qwen_{f}.json'))
    toks={k:Tokenizer.from_file(str(path/'tokenizer.json')) for k,path in MODELS.items()}
    rng=np.random.default_rng(4698)
    panels=[]
    for group,pool in list(fresh.items()):
        before=len(panels)
        buckets=collections.defaultdict(list)
        for word in sorted(set(v.replace('-',' ')for v in pool.split())-excluded):
            if any(w in word for w in colors+['grey','carrot potato','teal','violet','lime','rose','tan']):continue
            ids=[tok.encode(' '+word,add_special_tokens=False).ids for tok in toks.values()]
            key=tuple(map(len,ids))
            if max(key)<=4:buckets[key].append((word,{(k,u) for k,row in enumerate(ids)for u in row}))
        for key,bag in sorted(buckets.items()):
            rng.shuffle(bag)
            while len(bag)>=4 and len(panels)-before<4:
                selected=[];used=set()
                for word,ids in bag:
                    if used.isdisjoint(ids):
                        selected.append(word);used.update(ids)
                    if len(selected)==4:break
                if len(selected)<4:break
                panels.append(dict(group=group,new=group in fresh,width=key,words=selected))
                excluded.update(selected)
                bag=[v for v in bag if v[0]not in selected]
    print(len(panels),collections.Counter(g['group']for g in panels))
    assert len(panels)>=30
    prevs=read(base97/'groups.json')
    overlap=list(dict.fromkeys(v['group'] for v in prevs))[:16]
    fixed=[next(i for i,q in enumerate(prevs)if q['group']==k)for k in overlap]
    panels.extend(dict(prevs[i],new=False,prior_id=i)for i in fixed)
    for tag,tok in toks.items():
        rows=[];edges=[];swaps=[]
        for gi,quartet in enumerate(panels):
            off=len(rows)
            for f,(template,gap) in enumerate(spec):
                start=len(rows);seen=set()
                for j,word in enumerate(quartet['words']):
                    row=encode(tok,template,word)
                    ids=row['ids'][row['lo']:row['hi']]
                    assert seen.isdisjoint(ids) and 2*row['hi']-row['lo']<=len(row['ids'])-4
                    seen.update(ids)
                    rows.append(dict(row,frame=f,gap=gap,group=quartet['group'],quartet=gi,obj=4*gi+j))
                    edges.append([start+j,start+(j^1)])
                    if f in (16,19,20,23):swaps.append([start+j,off+4*(f^3)+j])
                assert len({(r['lo'],r['hi'],len(r['ids']))for r in rows[-4:]})==1
            for j in range(4):
                l=[len(r['ids'])for r in rows[off+j::4]]
                assert len(set(l[:16]))==1 and l[16]==l[18]+2==l[20]==l[22]+2
        cols=read(base97/f'{tag}.json')['colors']
        print(tag,len(rows),len(swaps))
        write(R/f'{tag}.json',dict(rows=rows,edges=edges,swaps=swaps,colors=cols,model=describe(tag)))
    write(R/'groups.json',panels)
if __name__=='__main__':make()
