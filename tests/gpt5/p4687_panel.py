"""Frozen natural-name contrasts and independent anatomical questions."""
from p4686_panel import *
prior86=B
B=P/'p4687'
# A: lexical alias, S: spelling or near repeat, D: descriptive / variety / proxy. Typical labels only.
alt="""banana/S
litchi/S
watermelon/S
navel orange/S
lime/S
lemon/S
ananas/A
dragon fruit/A
mango/S
alligator pear/A
kiwifruit/S
shaddock/A
mangosteen/S
satsuma mandarin/D
carrot/S
aubergine/A
cucumber/S
spud/A
onion/S
garlic bulb/D
tomato/S
mature coconut/D
yuca/A
acorn squash/S
peach/S
sweet pepper/D
pomegranate/S
beet/S
passionfruit/S
pawpaw/D
cherry/S
strawberry/S
rambutan/S
longan/S
durian/S
jackfruit/S
honeydew/S
rockmelon/A
plum/S
Williams pear/A
fig/S
pineapple guava/A
blackberry/S
blueberry/S
Granny Smith/S
Concord grape/S
apricot/S
Japanese medlar/A
guava/S
chikoo/A
persimmon/S
guanabana/A
yam/S
parsnip/S
Mexican turnip/A
dasheen/A
ginger/S
turmeric/S
turnip/S
swede/A
celery root/A
horseradish/S
lotus rhizome/S
pumpkin/S
courgette/A
chestnut/S
tamarind/S
edamame/S
broad bean pod/A
pea pod/S
macadamia husk/D
filbert/A
pistachio/S
almond/S
date/S
medlar/S
cocoa pod/S
bamboo shoot/S
German turnip/A
gobo/A""".splitlines()
extra="""whole bitter melon/green/white/bitter gourd/A
whole chayote/green/white/mirliton/A
whole bottle gourd/green/white/calabash gourd/A
whole winter melon/green/white/wax gourd/A
whole ridge gourd/green/white/angled luffa/A
whole raw okra pod/green/white/lady's finger pod/A
whole breadfruit/green/white/ulu/A
whole cherimoya/green/white/custard apple/D
whole fresh tomatillo/green/green/Mexican husk tomato/A
whole tamarillo/red/orange/tree tomato/A
whole salak/brown/white/snake fruit/A
whole jabuticaba/purple/white/Brazilian grape/D
whole carambola/yellow/yellow/star fruit/A
whole cape gooseberry/orange/orange/goldenberry/A
whole melon pear/yellow/yellow/pepino dulce/A
whole mamey sapote/brown/orange/mamey/D""".splitlines()
anatomy="""bald eagle/head/white/body/brown
giant panda/ears/black/belly/white
emperor penguin/back/black/belly/white
gentoo penguin/back/black/belly/white
king penguin/head/black/belly/white
Atlantic puffin/back/black/belly/white
common magpie/head/black/belly/white
American robin/breast/orange/back/gray
European robin/breast/orange/back/brown
male mallard/head/green/bill/yellow
male northern cardinal/plumage/red/face mask/black
adult mute swan/feathers/white/bill/orange
adult trumpeter swan/plumage/white/bill/black
adult common raven/feathers/black/beak/black
adult American crow/feathers/black/feet/black
adult snowy egret/feathers/white/feet/yellow
adult great egret/plumage/white/bill/yellow
adult Canada goose/neck/black/cheek patches/white
adult male ostrich/body feathers/black/wing tips/white
scarlet macaw/chest/red/wing tips/blue
adult emperor penguin/head/black/ear patches/yellow
adult orca/back/black/belly/white
adult skunk/fur/black/stripes/white
adult Bengal tiger/stripes/black/belly/white
adult cheetah/spots/black/coat/yellow
adult leopard/spots/black/coat/yellow
adult raccoon/face mask/black/fur/gray
adult polar bear/fur/white/nose/black
adult Arctic fox in winter/fur/white/nose/black
adult Dalmatian with dark spots/coat/white/spots/black
adult harbor seal/eyes/black/coat/gray
adult honeybee/stripes/black/pollen/yellow
common sunflower/petals/yellow/stem/green
common daisy/petals/white/center/yellow
common dandelion/flower/yellow/leaves/green
common poppy/petals/red/leaves/green
common buttercup/flower/yellow/leaves/green
common snowdrop/petals/white/stem/green
common cornflower/petals/blue/stem/green
common lavender/flowers/purple/leaves/green
common hibiscus/flower/red/leaves/green
common marigold/petals/orange/stem/green
common daffodil/petals/yellow/stem/green
ripe strawberry/fruit/red/leaves/green
ripe tomato/fruit/red/leaves/green
ripe raspberry/fruit/red/leaves/green
ripe blueberry/fruit/blue/leaves/green
ripe banana/peel/yellow/flesh/white
ripe watermelon/rind/green/flesh/red
ripe kiwi/skin/brown/flesh/green
ripe pineapple/skin/brown/flesh/yellow
mature coconut/shell/brown/flesh/white
ripe mangosteen/rind/purple/flesh/white
ripe lychee/skin/red/flesh/white
fresh eggplant/skin/purple/flesh/white
ripe avocado/skin/green/pit/brown
fresh carrot/root/orange/leaves/green
ripe cherry/fruit/red/stem/green
fresh radish/skin/red/flesh/white
fresh garlic/skin/white/flesh/white
fresh celery/stalk/green/leaves/green
fresh broccoli/florets/green/leaves/green
hard boiled chicken egg/yolk/yellow/albumen/white
sunny side up egg/yolk/yellow/albumen/white
slice of sandwich bread/crust/brown/crumb/white
standard Oreo cookie/wafers/black/filling/white
standard pencil/graphite/gray/eraser/pink""".replace('adult emperor penguin/head/black/ear patches/yellow\n','').replace('adult honeybee/stripes/black/pollen/yellow\n','').replace('sunny side up egg/yolk/yellow/albumen/white\n','').splitlines()
texts=[frames[0][0],'Picture the {}. What is the usual color of the {}? Answer:']
def make(tok,devset):
    objects=[r+'/'+a for r,a in zip(dev+test,alt,strict=True)]
    objects=objects[:32] if devset else objects[32:]+extra
    rows=[]
    for i,line in enumerate(objects):
        obj,c,d,a,typ=line.split('/')
        for v,name in enumerate([obj,a,'intact '+obj]):
            for f,tmpl in enumerate(texts):
                for r,part in enumerate(['outside','inside']):
                    text=tmpl.format(name,part)
                    ids=tok.encode(text).ids
                    rows.append(dict(group=i,name=name,version=v,kind=typ,frame=f,role=r,text=text,ids=ids,
                                  source=colors.index([c,d][r]),goal=colors.index([d,c][r])))
                    if r:assert ids[:-4]+ids[-3:]==rows[-2]['ids'][:-4]+rows[-2]['ids'][-3:]
    for j,q in enumerate(rows):
        if q['version']:continue
        def donor(target,same=False):
            w=rows[target]
            def score(i):
                a=rows[i]
                return (abs(len(a['ids'])-len(w['ids'])),a['version']!=w['version'],(a['group']-q['group'])%len(objects))
            candidates=[i for i in range(j%4,len(rows),4) if rows[i]['group']!=q['group'] and
                        (not same or rows[i]['goal']==q['goal'] and rows[i]['source']==q['source'])]
            if not candidates:return j
            return min(candidates,key=score)
        q['alias']=j+4
        q['repeat']=j+8
        q['wrong']=donor(j)
        q['control']=donor(j+4)
        q['color']=donor(j+4,True)
        q['matched']={k:q[k]!=j and len(rows[q[k]]['ids'])==len(rows[j if k=='wrong' else j+4]['ids']) for k in ['wrong','control','color']}
        assert all(rows[q[k]]['ids'][-4:]==q['ids'][-4:] for k in ['wrong','control','color','repeat','alias'])
    return rows
def screen(tok):
    data=[]
    for j,item in enumerate(anatomy):
        name,p,c,q,d=item.split('/')
        for f,frame in enumerate(['The typical color of the {1} of the {0} is','Consider the {0}.\nWhat color is its {1}? Answer:']):
            for r,part in enumerate([p,q]):
                text=frame.format(name,part)
                data.append(dict(group=j,name=name,frame=f,role=r,text=text,ids=tok.encode(text).ids,source=colors.index([c,d][r])))
    return data
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        for label,data in [('screen',screen(tok)),('dev',make(tok,True)),('test',make(tok,False))]:
            write(B/f'{tag}_{label}.json',data)
            sub=[q for q in data if q.get('version')==0]
            print(tag,label,len(data),max(len(r['ids'])for r in data),[sum(q['matched'][k] for q in sub)for k in ['wrong','control','color']])
