"""New full grids. Slots always refer to the part, independent of narrative order."""
from p4680_panel import *
dev=B
B=P/'p4683'
raw="""table salt/white|charcoal/black|spinach leaves/green
buttermilk/white|paprika/red|turmeric/yellow
sunflower petals/yellow|walnut shell/brown|parsley leaves/green
fresh cucumber skin/green|motor oil after use/black|tangerine skin/orange
buttercup petals/yellow|dried mud/brown|fresh arterial blood/red
sea salt/white|squid ink/black|sulfur/yellow
cheddar cheese/orange|chocolate syrup/brown|basil leaves/green
plain sour cream/white|raspberry jam/red|fresh garden peas/green
wheat flour/white|coffee grounds/brown|broccoli florets/green
zinc oxide/white|bricks of fired terracotta/red|fresh turf/green
denim from indigo jeans/blue|pencil lead/gray|lemon pulp/yellow
sliced beetroot/red|maple bark/brown|mashed pumpkin/orange
cornstarch/white|crushed charcoal/black|beetroot pulp/red
lavender petals/purple|copper oxide after strong heating/black|dandelion petals/yellow
wet tar/black|peanut butter/brown|fresh dill/green
ground limestone/white|brick dust/red|ground slate/gray
ricotta cheese/white|dark roast coffee beans/brown|zucchini skin/green
ground coffee beans/brown|carrot juice/orange|crushed mint/green
freshly fallen snow/white|burnt wood/black|lemon rind/yellow
sliced radish flesh/white|tree bark/brown|clover leaves/green
cooked pumpkin pulp/orange|strawberry syrup/red|fresh lawn clippings/green
potato starch/white|dark chocolate/brown|ripe banana skin/yellow
egg yolk after boiling/yellow|tomato sauce/red|spinach puree/green
fresh cherry juice/red|asphalt/black|brass filings/yellow"""
def make():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    for tag,path in zip(models,[Q,G]):
        tok=Tokenizer.from_file(str(path/'tokenizer.json'))
        encode=lambda x:tok.encode(x).ids
        rows=[]
        pre='Record:\n'
        start=len(encode(pre))
        seen={n for grid in materials(False) for n,c in grid}
        for group,line in enumerate(raw.splitlines()):
            pairs=[v.split('/') for v in line.split('|')]
            assert len(set(c for n,c in pairs))==3 and all(n not in seen for n,c in pairs)
            for a,(outer,x) in enumerate(pairs):
                for b,(core,y) in enumerate(pairs):
                    for frame,tail in enumerate(['Which color best describes the {}? Answer:','Name the color of the {}. Answer:']):
                        for order in range(2):
                            parts=[f'a coating of {outer}',f'a core of {core}'][::1-2*order]
                            name='bead with '+' and '.join(parts)
                            prefix=pre+name
                            end=len(encode(prefix))
                            m=[]
                            for mat,part in zip([outer,core][::1-2*order],parts):
                                off=prefix.index(part)+len(part)-len(mat)-1
                                p0,p1=map(lambda j:len(encode(prefix[:j])),[off,off+1+len(mat)])
                                assert encode(prefix)[:p0]==encode(prefix[:off]) and encode(prefix)[:p1]==encode(prefix[:off+1+len(mat)])
                                m.append([p0,p1])
                            for inner,role in enumerate(['coating','core']):
                                text=prefix+'\n'+tail.format(role)
                                ids=encode(text)
                                assert ids[:end]==encode(prefix)
                                slot=None
                                if inner:
                                    diff=[j for j,(u,v) in enumerate(zip(rows[-1]['ids'],ids,strict=True)) if u!=v]
                                    assert len(diff)==1
                                    rows[-1]['slot']=slot=diff[0]
                                rows.append(dict(group=group,inner=inner,order=order,frame=frame,outer=colors.index(x),
                                      inside=colors.index(y),a=a,b=b,name=name,text=text,ids=ids,start=start,end=end,slot=slot,
                                      mat=m[::1-2*order]))
        n=len(rows)
        anon={}
        for i,r in enumerate(rows[:n]):
            q=rows[i^2]
            assert r['end']==q['end'] and r['ids'][r['end']:]==q['ids'][q['end']:]
            assert sorted(r['ids'])==sorted(q['ids'])
            key=(r['end'],r['frame'],r['inner'])
            if key not in anon:
                text=pre+'Unknown'+' item'*(r['end']-start-1)+'\n'+r['text'].splitlines()[-1]
                ids=encode(text)
                assert ids[r['end']:]==r['ids'][r['end']:]
                anon[key]=len(rows)
                rows.append(dict(text=text,ids=ids))
            r['anon']=anon[key]
        print(tag,n,len(rows),max(len(r['ids']) for r in rows))
        write(B/f'{tag}.json',dict(n=n,rows=rows))
if __name__=='__main__':
    if len(sys.argv)==1:make()
    else:
        old.verify(B/'verified.json')
        assert not (B/'seal.json').exists()
        paths=[B/'protocol.md',*B.glob('*.json'),*B.glob('*fit.npz'),*code.glob('p4683_*.py'),code/'p4680_run.py',code/'p4680_metrics.py',code/'p4680_panel.py',
               *[ROOT/f for f in read(dev/'seal.json') if f.endswith(('.py','operations.npz'))]]
        write(B/'seal.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
