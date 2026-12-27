"""Balanced exchanges and natural query changes with fixed lengths within each pair."""
from p4682_panel import *
from p4683_panel import raw as prior_sets
previous=B
B=P/'p4684'
choices="""vanilla mousse/white|burnt toast/black
fresh cream cheese/white|roasted coffee beans/brown
coconut flakes/white|spinach paste/green
plain flour/white|cherry glaze/red
white chocolate filling/white|lemon peel/yellow
whipped ricotta/white|pumpkin flesh/orange
snow powder/white|blueberry skin/blue
porcelain chips/white|violet petals/purple
cuttlefish ink powder/black|daffodil petals/yellow
lampblack/black|pea sprouts/green
coal powder/black|strawberry sauce/red
activated charcoal/black|orange rind/orange
brown sugar/brown|chopped parsley/green
coffee powder/brown|sweet corn kernels/yellow
dark cocoa/brown|cherry pulp/red
oak wood/brown|carrot pulp/orange
basil pesto/green|tomato puree/red
strawberry puree/red|lemon juice/yellow
apple peel/red|mint paste/green
raspberry puree/red|sky blue paint/blue
ruby dust/red|lilac petals/purple
pine foliage/green|banana skin/yellow
lettuce leaf/green|pumpkin paste/orange
cucumber peel/green|lapis stone/blue
pea paste/green|plum skin/purple
parsley paste/green|tomato ketchup/red
turmeric powder/yellow|soot powder/black
gold flakes/yellow|steel filings/gray
orange zest/orange|spinach juice/green
sliced carrots/orange|sapphire chips/blue
cinnamon powder/brown|silver foil/gray
pomegranate seeds crushed/red|turmeric paste/yellow
milk foam/white|corn flour/white
plain cream/white|potato flour/white
icing sugar/white|fresh milk/white
vanilla cream/white|coconut pulp/white
cocoa paste/brown|coffee grounds after brewing/brown
cinnamon bark/brown|milk chocolate/brown
black sesame paste/black|ground charcoal/black
fresh dill leaves/green|mint puree/green
spinach pulp/green|parsley juice/green
strawberry syrup diluted/red|raspberry pulp/red
tomato juice concentrate/red|beetroot juice/red
lemon skin/yellow|sunflower petals dried/yellow""".replace('white chocolate filling','yogurt foam').replace('blueberry skin','lapis lazuli chips').replace('violet petals','amethyst dust').replace('brown sugar','cocoa biscuit').replace('sky blue paint','crushed sapphire').replace('orange rind','tangerine rind').replace('orange zest','mandarin zest').replace('black sesame paste','burned paper ash').replace('burned paper ash','charred paper')
def inventory(tok):
    rows=[]
    def item(prefix,question,source,goal,group,spans):
        text=prefix+'\n'+question+' Answer:'
        ids=tok.encode(text).ids
        head=tok.encode(prefix).ids
        assert ids[:len(head)]==head
        rows.append(dict(text=text,ids=ids,end=len(head),spans=spans,group=group,
                         source=colors.index(source),goal=colors.index(goal)))
    names=[n for g in pairs(choices) for n,c in g]
    oldnames={n for g in pairs(fresh+'\n'+same+'\n'+prior_sets)+materials(False) for n,c in g}
    assert len(names)==len(set(names))==88 and not set(names)&oldnames,set(names)&oldnames
    for group,pair in enumerate(pairs(choices)):
        assert (group<32)==(pair[0][1]!=pair[1][1])
        for query in ['What color would you expect the {} to be?', 'Give the typical color of this {}.']:
            for swap in (1,-1):
                (a,x),(b,y)=pair[::swap]
                for order in (1,-1):
                    parts=['a coating of '+a,'a core of '+b]
                    prefix='Record:\nbead with '+' and '.join(parts[::order])
                    spans=[]
                    enc=tok.encode(prefix)
                    for part,material in zip(parts,[a,b]):
                        start=prefix.index(part)+len(part)-len(material)
                        span=[j for j,(u,v) in enumerate(enc.offsets) if u<start+len(material) and v>start]
                        assert tok.decode([enc.ids[j] for j in span]).strip()==material
                        spans.append(span)
                    for role,src,goal in [('coating',x,y),('core',y,x)]:
                        item(prefix,query.format(role),src,goal,group,spans)
    for group,line in enumerate(naturals.splitlines(),44):
        name,x,y=line.split('/')
        for q in ['Which color best describes the {}?', 'Give the typical color of this {}.']:
            for role,src,dst in [('outside',x,y),('inside',y,x)]:
                item('Record:\n'+name,q.format(role),src,dst,group,[])
    assert len(rows)==832
    for i,r in enumerate(rows):
        donor=rows[i^(4 if i<704 else 1)]
        assert len(donor['ids'])==len(r['ids']) and donor['end']==r['end'] and donor['source']==r['goal']
        if i<704:
            assert sorted(r['ids'])==sorted(donor['ids'])
        else:assert donor['ids'][:r['end']]==r['ids'][:r['end']]
    return rows
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):
        panel=inventory(Tokenizer.from_file(str(folder/'tokenizer.json')))
        write(B/f'{tag}.json',panel)
        print(tag,len(panel),max(len(r['ids'])for r in panel),panel[0])
