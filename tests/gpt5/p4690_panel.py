"""P4690. Disjoint reference objects per group, new wording for catalogued plants."""
from p4689_panel import *
prior89=B
B=P/'p4690'
frames=[forms[0],forms[2],'Think about the {}.\nName the typical color of its {}. Answer:']
# Positions 0,4,8,12 are references. Every test object is unseen by this estimator.
groups={
'bakery':'brioche loaf|fresh breadstick|baked Kaiser roll|sourdough boule|toasted crumpet|soft bread roll|French bread loaf|fresh scone|baked baguette roll|Italian ciabatta|baked naan|dinner biscuit|baked bagel|oat bread loaf|baked challah|rustic wheat loaf',
'sweets':'hazelnut praline|vanilla wafer|cream filled chocolate|almond bonbon|caramel truffle|chocolate covered strawberry|chocolate mousse cake|filled wafer bar|chocolate coated peanut|ice cream sandwich|custard doughnut|butter cookie|fudge brownie|jam filled cookie|vanilla cupcake|chocolate lava cake',
'cooked':'roast turkey|fish cake|grilled meatball|fried egg roll|baked potato|roast beef|fried chicken wing|meatloaf|fried shrimp|roast pork loin|salmon steak|pork dumpling|grilled hamburger patty|breaded chicken breast|cheese croquette|deep fried onion ring',
'manufactured':'leather wallet|tennis racket handle|wooden cabinet|plastic bucket|ceramic bowl|steel cooking pot|rubber hose|paper shopping bag|metal lunch box|cotton pillow|porcelain teapot|glass marble|cardboard tube|plastic water bottle|canvas backpack|leather boot',
'nuts':'whole walnut|whole pecan|whole hazelnut|whole pistachio|whole almond|whole chestnut|whole peanut|whole macadamia nut|whole Brazil nut|whole pine nut|whole hickory nut|whole acorn|whole cashew nut|whole beech nut|whole candlenut|whole kola nut',
'shellfish':'raw oyster|fresh clam|cooked lobster|whole shrimp|fresh mussel|raw scallop|cooked crawfish|whole abalone|cooked crab|fresh cockle|raw prawn|whole conch|fresh whelk|cooked langoustine|raw razor clam|cooked king crab leg',
'cheese':'wheel of Brie|wheel of Gouda|wheel of Cheddar|wheel of Gruyere|whole Camembert|wedge of Parmesan|wheel of Edam|whole mozzarella ball|wheel of Manchego|wheel of Stilton|wheel of Roquefort|wedge of Emmental|wheel of Asiago|wheel of Comte|wheel of Raclette|wheel of Havarti',
'stone':'piece of granite|piece of basalt|piece of marble|piece of sandstone|piece of limestone|piece of quartz|piece of slate|piece of obsidian|piece of chalk|piece of flint|piece of coal|piece of shale|piece of jade|piece of lapis lazuli|piece of pumice|piece of alabaster'}
def objects():
    result=[]
    for family,words in groups.items():
        names=words.split('|')
        assert len(names)==16
        for i,name in enumerate(names):
            result.append(dict(obj=name,names=[name],family=family,dev=i%4==0,plant=False))
    assert len({r['obj']for r in result})==128
    assert not {r['obj']for r in result}.intersection(r['obj']for r in material())
    return result+[dict(v,plant=True) for v in plants()]
def plan(tag,folder):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    for dev in [True,False]:
        rows=[]
        for item in objects():
            if item['dev']!=dev:continue
            botanical=item['plant']
            roles=['flowers','leaves']if botanical else ['outside','inside']
            for ver,name in enumerate(item['names']):
                for f in ([2] if botanical else range(3)):
                    start=frames[f].split('{}')[0]
                    before=tok.encode(start.rstrip()).ids
                    prefix=tok.encode(start+name).ids
                    for r,role in enumerate(roles):
                        text=frames[f].format(name,role)
                        tokens=tok.encode(text).ids
                        assert tokens[:len(prefix)]==prefix and prefix[:len(before)]==before
                        if r:
                            other=rows[-1]['ids']
                            assert tokens[:-4]==other[:-4] and tokens[-4]!=other[-4] and tokens[-3:]==other[-3:]
                        rows.append(dict(item,id=len(rows),version=ver,frame=f,role=r,lo=len(before),hi=len(prefix),ids=tokens,text=text))
        print(tag,dev,len(rows),max(len(r['ids'])for r in rows))
        write(B/(tag+('_dev'if dev else '_test')+'.json'),rows)
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):plan(tag,folder)
