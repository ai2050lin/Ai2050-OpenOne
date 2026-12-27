"""Factorial colour panel with exact length and controlled rotary positions."""
from p4684_panel import *
from p4683_panel import raw as triples
source4=B
B=P/'p4685'
words=[('outside','inside'),('exterior','interior')]
held="""whipped egg whites/white|espresso grounds/brown
whipped coconut cream/white|crushed poppy seeds/black
skim milk foam/white|basil puree/green
plain yogurt frosting/white|strawberry glaze/red
sifted flour/white|crushed corn flakes/yellow
potato puree/white|carrot puree/orange
powdered chalk/white|ground lapis lazuli/blue
white sugar crystals/white|crushed amethyst/purple
burnt charcoal/black|cornmeal/yellow
squid ink paste/black|fresh chives/green
ground ebony/black|cherry sauce/red
crushed coal/black|apricot puree/orange
cocoa icing/brown|crushed peas/green
chocolate spread/brown|lemon frosting/yellow
chocolate crumbs/brown|strawberry preserves/red
roasted almond skin/brown|carrot shavings/orange
crushed mint leaves/green|tomato puree concentrate/red
raspberry jam filling/red|banana rind/yellow
ripe tomato pulp/red|chopped spinach/green
cherry pie filling/red|sapphire dust/blue
sweet pea puree/green|cooked corn kernels/yellow
garden cress/green|pumpkin mash/orange
spinach filling/green|plum peel/purple
dried saffron powder/yellow|charcoal granules/black
heavy cream/white|coconut shavings/white
milk frosting/white|yogurt cream/white
chocolate paste/brown|ground cloves/brown
walnut wood/brown|coffee powder after roasting/brown
soot from a chimney/black|burnt charcoal dust/black
broccoli puree/green|chopped mint/green
cherry syrup concentrate/red|mashed raspberries/red
lemon zest powder/yellow|crushed sunflower petals/yellow""".replace('white sugar crystals','refined sugar crystals').replace('whipped egg whites','whipped dairy cream')
def build(tag,folder,development):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    enc=lambda x:tok.encode(x).ids
    assets=pairs(choices)[:32:2] if development else pairs(held)
    past=pairs(fresh+'\n'+same+'\n'+choices+'\n'+triples)+materials(False)
    names=[x for pair in assets for x,c in pair]
    if not development:
        assert len(set(names))==64 and not set(names)&{n for g in past for n,c in g},set(names)&{n for g in past for n,c in g}
    rows=[]
    objects=[] if development else [tuple(s.split('/')) for s in naturals.splitlines()]
    for j in range(len(assets)+len(objects)):
        real=j>=len(assets)
        order=j%2
        for vocab in range(2):
            for query in range(3):
                for gap in [0,16]:
                    for swap in ([0] if real else [0,1]):
                        if real:
                            name,c0,c1=objects[j-len(assets)]
                            desc='Record:\n'+name+'; parts: '+' and '.join(words[vocab][::1-2*order])
                            spans=[]
                        else:
                            (a,c0),(b,c1)=assets[j][::1-2*swap]
                            parts=[f'{w} of {n}' for w,n in zip(words[vocab],[a,b])]
                            desc='Record:\nbead with '+' and '.join(parts[::1-2*order])
                            spans=[]
                            record=tok.encode(desc)
                            for part,material in zip(parts,[a,b]):
                                lo=desc.index(part)+len(part)-len(material)
                                span=[i for i,(u,v) in enumerate(record.offsets) if u<lo+len(material) and v>lo]
                                assert tok.decode([record.ids[i] for i in span]).strip()==material
                                spans.append(span)
                        for role in range(2):
                            if query<2:
                                tail='What is the color of the '+words[vocab^query][role]+'? Answer:'
                            else:
                                tail='What color is visible '+['before','after'][role]+' cutting it? Answer:'
                            text=desc+'\n'+tail
                            ids=enc(text)
                            prefix=enc(desc)
                            assert ids[:len(prefix)]==prefix and len(ids)-len(prefix)==11,(text,ids)
                            src,goal=[colors.index(c) for c in [c0,c1][::1-2*role]]
                            rows.append(dict(text=text,ids=ids,end=len(prefix),gap=gap,group=j,order=order,
                                vocab=vocab,query=query,swap=swap,role=role,real=real,spans=spans,source=src,goal=goal))
    n=len(assets)*48
    assert len(rows)==(768 if development else 2304)
    for i,r in enumerate(rows):
        step=2 if r['real'] else 4
        other=rows[i^(1 if r['real'] else 2)]
        assert len(other['ids'])==len(r['ids']) and other['end']==r['end'] and other['source']==r['goal']
        if not r['real']:assert sorted(r['ids'])==sorted(other['ids'])
        assert rows[i^step]['ids']==r['ids']
        block=rows[(i//(step*12))*step*12]
        assert len(r['ids'])==len(block['ids'])
    write(B/(tag+('_dev'if development else '_test')+'.json'),rows)
    print(tag,development,n,len(rows),max(len(r['ids'])for r in rows),rows[0])
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):
        for dev in [True,False]:build(tag,folder,dev)
