"""Knowledge-only prompts. Freeze literal reference vocabulary and the preselected 1925 paths."""
from p4791_verify import *
from tools.power_analysis import n_required
from p4789_panel import article
from p4791_verify import R,old
import json
# Name : typical colours (not exclusive); coarse category/use lexicons below.
groups={
'flower':"""daffodil yellow
zinnia pink red orange
pansy purple yellow
alpine aster purple blue
edelweiss white
hollyhock pink
lily of the valley white
black-eyed Susan yellow
sweet william pink red
garden cosmos pink white
pasqueflower purple
Christmas rose white
bird of paradise orange blue
African violet purple violet
hibiscus red
pot marigold orange yellow
pincushion flower purple blue
saffron crocus purple
Oriental poppy orange red
English daisy white pink
Japanese anemone white pink
garden tulip red yellow
California poppy orange yellow
sweet violet purple
corn poppy red
Madonna lily white
oxeye daisy white
tiger lily orange
cranesbill purple pink
foxglove pink purple
petunia purple
bellflower purple blue
balloon flower purple
glory lily red yellow
bachelor's button blue
goldenrod yellow
lilyturf purple
sea thrift pink
dame's rocket purple
hepatica blue purple
marsh marigold yellow
lilac purple
sneezeweed yellow
butterfly bush purple
arctic poppy yellow
larkspur blue
windflower white pink
sweet pea pink
Japanese iris purple
bearded iris purple
wallflower yellow orange
evening primrose yellow
bleeding heart pink
paperwhite white
water hyacinth purple
torenia purple
calibrachoa purple
frangipani white yellow
orchid purple
hollyhock pink
hellebore white purple""",
'leaf':"""Boston fern green
bird's nest fern green
asparagus fern green
rabbit's foot fern green
prayer plant green
cast iron plant green
elephant ear green
Swiss cheese plant green
Chinese evergreen green
money tree green
lucky bamboo green
Boston ivy green
English ivy green
sword fern green
boston lettuce green
romaine lettuce green
butterhead lettuce green
iceberg lettuce green
collard green
Swiss chard green
water spinach green
lemon balm green
spearmint green
Thai basil green
sweet basil green
lemon thyme green
chocolate mint green
apple mint green
summer savory green
sugar cane green
artemisia green
parsley green
curly parsley green
okra green
spring onion green
chinese cabbage green
tulsi green
arugula green
cress green
alfalfa green""",
'fruit':"""blood orange red orange
mandarin orange orange
navel orange orange
granny smith apple green
gala apple red
honeycrisp apple red
dragonfruit pink red
tangerine orange
loquat yellow orange
persimmon orange
guava green
kumquat orange
star fruit yellow
lychee red
damson purple
bilberry blue purple
tamarind brown
plantain green yellow
avocado green
breadfruit green
raspberry red
nectarine red orange
passionfruit purple yellow
blackcurrant black purple
mirabelle yellow
crabapple red
lime green
fig purple
date brown""",
'tool':"""paring knife silver
carving knife silver
utility knife silver
pocket knife silver
paper cutter silver
scalpel silver
rotary cutter silver
box cutter silver
bolt cutters silver
garden shears silver
pruning shears silver
hedge shears silver
tin snips silver
kitchen scissors silver
band saw silver
crosscut saw silver
meat cleaver silver
nail clippers silver
razor blade silver
wire cutters silver
surgical scissors silver
hacksaw blade silver""",
'bird':"""raven black
mute swan white
barn swallow blue
snowy owl white
scarlet macaw red
magpie black white
common kingfisher blue
great egret white
Canada goose brown
puffin black white
robin red brown
European starling black
pigeon grey gray
cockatiel gray grey yellow
blue jay blue
budgerigar green yellow
peafowl blue green
toucan black
roseate spoonbill pink
herring gull gray grey white
black swan black
emperor penguin black white
wood pigeon gray grey"""}
cats=dict(flower='flower bloom blossom flowering plant perennial shrub herb',leaf='plant fern herb vegetable lettuce grass vine crop',fruit='fruit berry citrus apple orange plum',tool='tool knife instrument cutter blade saw scissors shears',bird='bird owl swan parrot penguin goose pigeon')
uses=dict(flower='ornament decorat garden bouquet landscap flower fragrance perfum floral',leaf='ornament decorat garden indoor foliage landscap air cook food eat salad edible flavor herbal teas season',fruit='eat eaten consum food cooking juice jam dessert snack baking fruit',tool='cut slice slicing chop trim prun peel carv shave shaving sever dissect clip split',bird='')
def material():
    seen={x['name'].casefold()for path in [old,P/'p4788',P/'p4789']for x in read(path/'panel.json')}
    out=[]
    for k,v in groups.items():
        count=0
        for line in v.splitlines():
            a=line.split();cols=[]
            while a[-1]in 'orange yellow brown purple red blue white black pink green grey gray silver violet'.split() and len(a)>1 and (not cols or a[-1]!=cols[-1]) and not (a[-1] in ('violet','orange') and cols and (a[-2] in ('African','sweet','navel','mandarin','blood')) ):cols.append(a.pop())
            name=' '.join(a)
            if name.casefold()in seen or 'flower'in name.lower() or 'plant'in name.lower() or count>=dict(flower=36,leaf=32,fruit=18,tool=16,bird=16)[k]:continue
            count+=1;seen.add(name.casefold());out.append(dict(name=name,group=k,colors=cols,split='test'))
    for n in ('dandelion','nasturtium','primrose','anemone','hibiscus','gloxinia','phlox','duck'):
        out.append(dict(name=n,group='bird' if n=='duck'else 'flower',colors=[],split='anchor'))
    for i,r in enumerate(out):
        n=r['name'];h=article(n);h=h[0].upper()+h[1:]
        r.update(id=i,category=cats[r['group']],use=uses[r['group']],prompts=[h+' is a type of','What kind of thing is '+article(n)+'? Answer:', 'What color is '+article(n)+' usually? Answer:', 'What is '+article(n)+' commonly used for? Answer:'])
        if n.endswith(('cutters','shears','snips','scissors','clippers')):
            r['prompts']=[n.capitalize()+' are a type of','What kind of things are '+n+'? Answer:', 'What color are '+n+' usually? Answer:', 'What are '+n+' commonly used for? Answer:']
        if r['group']=='bird':r['prompts'].pop()
    return out
def prepare():
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    rows=material();write(R/'panel.json',rows)
    print(collections.Counter(r['group']for r in rows if r['split']=='test'))
    for k in groups:print(k,', '.join(r['name']for r in rows if r['group']==k))
    write(R/'power.json',dict(paired=n_required(.15,.2,.05,.80)))
if __name__=='__main__':prepare()
