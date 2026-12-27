"""Real food objects, manually assigned typical colours. One-token role changes."""
from p4685_panel import *
prior85=B
B=P/'p4686'
frames=[
    ('Consider the {}.\nWhat color is its {}? Answer:',('outside','inside')),
    ('Object: {}.\nName the typical color of its {}. Answer:',('exterior','interior')),
    ('For the {}, what color is the {}? Answer:',('skin','flesh')),
    ('Before cutting open the {}, what color is {}? Answer:',('visible','hidden'))]
dev=naturals.splitlines()[:24]+"""ripe peach/orange/yellow
fresh bell pepper/red/red
whole pomegranate/red/red
whole raw beetroot/purple/red
ripe passion fruit/purple/yellow
whole papaya/green/orange
ripe cherry/red/red
fresh strawberry/red/red""".splitlines()
test="""whole rambutan/red/white
whole longan/brown/white
whole durian/green/yellow
whole jackfruit/green/yellow
whole honeydew melon/green/green
whole cantaloupe/brown/orange
ripe plum/purple/yellow
ripe Bartlett pear/yellow/white
ripe common fig/purple/red
ripe feijoa/green/white
ripe blackberry/black/purple
ripe blueberry/blue/green
whole Granny Smith apple/green/white
ripe Concord grape/purple/green
ripe apricot/orange/orange
whole fresh loquat/orange/orange
whole guava/green/pink
unpeeled sapodilla/brown/brown
whole persimmon/orange/orange
ripe soursop/green/white
whole yam tuber/brown/white
whole raw parsnip/white/white
unpeeled jicama/brown/white
whole taro root/brown/white
whole raw ginger root/brown/yellow
whole turmeric root/brown/orange
whole raw turnip/purple/white
unpeeled rutabaga/purple/yellow
whole raw celeriac/brown/white
whole raw horseradish root/brown/white
whole lotus root/brown/white
whole pumpkin/orange/orange
whole zucchini/green/white
whole raw chestnut/brown/yellow
whole tamarind pod/brown/brown
whole fresh edamame pod/green/green
whole fresh fava bean pod/green/green
whole fresh garden pea pod/green/green
whole fresh macadamia nut in husk/green/white
whole hazelnut/brown/white
whole pistachio in shell/white/green
whole hard shell almond/brown/white
whole fresh date/brown/brown
whole ripe medlar/brown/brown
whole fresh cacao pod/yellow/white
whole raw bamboo shoot/brown/yellow
whole unpeeled kohlrabi/green/white
whole fresh burdock root/brown/white""".splitlines()
# Only natural named objects. Natural food names may contain colour morphemes.
def panel(tag,folder,items):
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    rows=[]
    for j,line in enumerate(items):
        obj,outer,inner=line.split('/')
        for k,(template,terms) in enumerate(frames):
            for role,term in enumerate(terms):
                text=template.format(obj,term)
                ids=tokenizer.encode(text).ids
                src,dst=[colors.index(c)for c in [outer,inner][::1-2*role]]
                rows.append(dict(group=j,object=obj,frame=k,role=role,text=text,ids=ids,source=src,goal=dst))
                if role:
                    assert len(ids)==len(rows[-2]['ids']) and [i-len(ids) for i,(u,v) in enumerate(zip(ids,rows[-2]['ids']))if u!=v]==[-4],text
    print(tag,len(items),sum(r['source']!=r['goal']for r in rows)//8,max(len(r['ids'])for r in rows),rows[0],flush=True)
    return rows
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):
        for name,items in [('dev',dev),('test',test)]:
            write(B/f'{tag}_{name}.json',panel(tag,folder,items))
