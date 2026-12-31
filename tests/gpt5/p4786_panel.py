"""Standalone factual completions. Human-curated typical associations, not verified exclusivity."""
from p4786_verify import *
import json
new="""fruit blueberry raspberry blackberry lime papaya tangerine/mandarin_orange grapefruit fig nectarine guava cranberry kumquat
vegetable zucchini/courgette arugula/rocket okra/lady's_finger scallion/spring_onion leek kale artichoke rutabaga/swede parsnip yam sweet_potato squash
flower marigold buttercup dandelion hydrangea gardenia chrysanthemum hibiscus begonia magnolia bluebell azalea snowdrop
bird cardinal canary blackbird magpie dove falcon hawk stork vulture puffin toucan woodpecker
mammal cougar/puma hippopotamus/hippo rhinoceros/rhino donkey monkey gorilla camel otter squirrel leopard cheetah panda
mineral coal chalk platinum aluminum/aluminium bronze lead zinc obsidian limestone malachite cinnabar turquoise
tool mallet hatchet spade shears vise/vice handsaw hacksaw crowbar jackhammer sledgehammer pitchfork chainsaw
kitchenware skillet/frying_pan saucer tumbler strainer/sieve chopsticks corkscrew peeler rolling_pin cutting_board/chopping_board grater saucepan cleaver
electronics cellphone/mobile_phone headphones/earphones flashlight/torch copier/photocopier camcorder/video_camera pager loudspeaker television_set/TV earbud walkie-talkie alarm_clock remote_control
clothing overcoat jumper/pullover beanie mittens pajamas/pyjamas swimsuit/bathing_suit hoodie cardigan raincoat slicker tuxedo necktie
vehicle moped electric_scooter sedan lorry pickup_truck garbage_truck caboose locomotive fire_engine/fire_truck minibus streetcar police_car
material charcoal coal_dust beeswax talcum_powder cement brick terracotta porcelain cardboard brass rust steel
food butter honey flour sugar ketchup mayonnaise mustard molasses soy_sauce olive_oil vinegar cornstarch/cornflour
instrument bassoon piccolo mandolin tuba bagpipes double_bass/string_bass viola marimba tambourine fiddle organ xylophone"""
palette="""red ketchup brick cherry strawberry raspberry cranberry ruby cardinal cinnabar
green lime avocado spinach cabbage cucumber broccoli celery lettuce asparagus emerald jade zucchini arugula okra kale malachite leek artichoke
yellow butter honey mustard beeswax brass banana lemon pineapple sunflower daffodil sulfur buttercup dandelion canary
orange terracotta carrot tangerine marigold sweet_potato
blue blueberry sapphire denim bluebell
purple plum eggplant violet lavender
white talcum_powder porcelain flour sugar mayonnaise cornstarch cotton garlic cauliflower jasmine swan salt snow hail frost milk dove gardenia snowdrop chalk
black charcoal coal_dust crow raven graphite coal obsidian blackbird
pink flamingo rose
brown molasses soy_sauce cardboard rust coconut kiwi bear deer eagle copper coffee cocoa brownie chocolate camel otter squirrel bronze
gray cement steel elephant wolf pigeon fog silver platinum aluminum lead zinc hippopotamus rhinoceros"""
uses="""fuel/heat/generate/produce/burn coal charcoal
write/draw/mark chalk graphite
conduct/make/carry copper
make/create/produce brass steel porcelain terracotta bronze cotton silver platinum gold
build/make/construct cement brick
pack/make/protect cardboard
make/seal/polish beeswax
absorb/reduce talcum_powder
sweeten/add sugar honey molasses
thicken/make cornstarch
bake/make/thicken flour
cook/bake/add butter olive_oil
season/flavor/add salt soy_sauce mustard
add/enhance/flavor ketchup mayonnaise
clean/preserve/add vinegar
make/prepare/brew coffee tea
flavor/season/add garlic onion lemon
make/produce/add milk
drive/hit/pound/strike/hammer hammer mallet sledgehammer
cut/trim/prune saw axe knife scissors shears hatchet handsaw hacksaw chainsaw cleaver
drill/make/bore drill
tighten/loosen/turn wrench screwdriver
grip/hold/cut/bend pliers
dig/move shovel spade trowel hoe
carve/cut/shape chisel
hold/secure/clamp clamp vise
break/dig pickaxe jackhammer
rake/gather/collect rake
eat/pick/hold fork spoon chopsticks
drink/hold cup mug tumbler
cook/fry/heat skillet pan pot saucepan
boil/heat kettle
beat/mix/whisk whisk
serve/scoop ladle
flip/turn/lift spatula
drain/strain/filter colander strainer
carry/serve tray
open/remove corkscrew
peel/remove peeler
roll/flatten rolling_pin
cut/chop cutting_board
grate/shred grater
write/draw/mark pencil pen marker crayon
erase/remove eraser
measure/draw ruler
hold/attach/fasten staple stapler paperclip
highlight/mark highlighter
store/organize/hold folder binder box container cabinet wardrobe jar basket crate barrel bag bottle shelf bookcase backpack
sit/rest/relax chair bench stool sofa couch armchair
sleep/rest bed
print/produce printer
copy/make/reproduce copier
type/enter/input keyboard
display/show/view monitor projector
take/capture/record/shoot camera camcorder
call/make/communicate/talk cellphone phone
listen/play/hear headphones earbud speaker radio loudspeaker
watch/display/show television television_set
light/illuminate/see/provide flashlight
calculate/perform/solve calculator
scan/convert/copy scanner
store/preserve/keep/cool refrigerator
freeze/store/keep freezer
bake/cook/heat oven
heat/cook/reheat microwave
toast/brown toaster
mix/blend/combine blender mixer
wash/clean dishwasher washing_machine
dry dryer
cool/circulate fan
heat/warm heater
clean/remove vacuum_cleaner
press/remove/smooth iron
transport/carry/move truck bus van train car taxi ambulance ferry ship airplane helicopter minivan pickup_truck lorry minibus garbage_truck
see/detect eye
hear/listen ear
smell/breathe/detect nose
pump heart
breathe/exchange lung
digest/break stomach
taste/speak tongue
chew/bite/cut tooth"""
cats="""material material
food food condiment ingredient
mammal mammal animal
bird bird
fish fish
insect insect
reptile reptile
mineral mineral metal rock gemstone stone material element
landform landform
weather weather precipitation
clothing clothing garment
footwear footwear shoe
furniture furniture
tool tool
vehicle vehicle transportation transport
vessel vessel boat ship
aircraft aircraft airplane
instrument musical instrument
building building structure
kitchenware utensil kitchenware cookware dish
electronics electronic electrical device
appliance appliance machine
stationery stationery writing
container container
fabric fabric textile material
drink drink beverage
bakery baked bread pastry
sport sport game
body body organ
geometry shape geometric"""
forms=[['The usual color of the @ is','The @ is a type of','The @ is typically used to'],
       ['The typical colour of the @ is','The @ is a kind of','The @ is commonly used to']]
arms='natural color category use active equal reform same different alias shared route mediate peerMed replay'.split()
def panel():
    old=read(P/'p4752/rows.json')[:4096:8]
    items=[dict(cl=r['cl'],name=r['name'],split=r['split'],sid=r['name'])for r in old]
    for row in new.splitlines():
        c,*ns=row.split();assert len(ns)==12
        for n in ns:
            names=n.replace('_',' ').split('/')
            for j,w in enumerate(names):items.append(dict(cl=c,name=w,split='alias' if j else 'new',sid=names[0]))
    assert len(set(r['name']for r in items))==len(items)
    def parse(data):return {w.replace('_',' '):a.split('/')for row in data.splitlines()for a,*xs in [row.split()]for w in xs}
    color=parse(palette);use=parse(uses);cat={c:a for row in cats.splitlines()for c,*a in [row.split()]}
    # Avoid treating near-synonyms split across historical conditions as independent.
    rows=[]
    for obj in items:
        n=obj['sid'];c=obj['cl']
        for t in [0,1,2]:
            ans=[color.get(n,[]),cat.get(c,[c]),use.get(n,[])][t]
            if t==1 and c in 'mineral weather building stationery bakery body'.split():ans=[]
            if t==1 and c=='food':ans=['food','ingredient']+(['condiment'] if n in ['ketchup','mayonnaise','mustard','soy sauce'] else [])
            if t==1 and c=='material' and n in ['steel','brass']:ans=['metal','alloy']
            if t==1 and c=='kitchenware':ans=['kitchenware']+(['cookware'] if n in ['pan','skillet','pot','saucepan'] else ['utensil'] if n in ['spoon','fork','chopsticks','knife','ladle','whisk','spatula','peeler','cleaver'] else [])
            if t==1 and c=='aircraft':ans=['aircraft']
            if t==1 and c=='sport':ans=['sport']
            if t==1 and c=='vessel':ans=['vessel','watercraft']
            if t==1 and c=='geometry':ans=['shape']
            if t==1 and c=='footwear':ans=['footwear']
            if t==1 and c=='electronics':ans=[] if n=='mouse pad' else ['device']
            if t==1 and c=='instrument':ans=['instrument']
            if t==0 and n in ['bear','rose','blackbird','bluebell','blueberry','blackberry','snowdrop']:ans=[]
            if t==1 and c=='fabric':ans=['material','textile']
            if t==1 and c=='vehicle':ans=['vehicle','transportation','transport']
            if t==1 and n in ['tomato','crane','bass','cricket','file','fan','monitor','speaker','iron','stamp','cloth','staple','jet','plane','plain','bow','rocket','fiddle','organ','bassoon reed','jumper','fly','drone','player','chest','can','vice','basketball','football','hockey','baseball','volleyball']:ans=[]
            if t==0 and n in ['deer','wolf','eagle','pigeon','plum','fig','kiwi','fox','fog','squirrel','avocado','apple','onion']:ans=[]
            if not ans or any(w in obj['name'].split() for w in ans):continue
            for f in (0,1):
                a,b=forms[f][t].split('@')
                rows.append(dict(**obj,id=len(rows),task=t,f=f,text=a+obj['name']+b,start=len(a),answers=ans))
    # Counterfactual donors are selected on labels alone. Each is a separate natural sentence.
    for r in rows:
        pool=[q for q in rows if q['f']!=r['f'] and q['task']==r['task'] and q['sid']!=r['sid'] and q['split']!='alias']
        def select(cond,prefer):
            a=[q for q in pool if cond(q)]
            return min(a,key=lambda q:(not prefer(q),abs(len(q['name'])-len(r['name'])),q['id']))['id'] if a else -1
        r['same']=select(lambda q:q['answers']==r['answers'],lambda q:q['cl']!=r['cl'])
        r['different']=select(lambda q:set(q['answers']).isdisjoint(r['answers']),lambda q:q['cl']==r['cl'])
        r['alias']=next((q['id']for q in rows if q['sid']==r['sid'] and q['name']!=r['name'] and q['task']==r['task'] and q['f']!=r['f']),-1)
    write(R/'rows.json',rows)
    print(len(rows),collections.Counter((r['split'],r['task']) for r in rows if not r['f']))
    for tag,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        words=sorted(set(w for r in rows for w in r['answers']))
        labels={w:tok.encode(' '+w,add_special_tokens=False).ids for w in words}
        ids=sorted(set(a[0] for a in labels.values() if len(a)==1))
        data=[]
        for r in rows:
            x=tok.encode(r['text']);l=r['start'];h=l+len(r['name'])
            n=[i for i,(a,b)in enumerate(x.offsets)if l<b and a<h]
            g=[ids.index(labels[w][0]) for w in r['answers'] if len(labels[w])==1]
            assert n and max(n)<len(x.ids)-1
            data.append(dict(ids=x.ids,N=n,R=list(range(max(n)+1,len(x.ids))),gold=g))
        print(tag,len(ids),max(len(i['ids'])for i in data),sum(not i['gold']for i in data))
        write(R/(tag+'.json'),dict(model=describe(tag),rows=data,cols=[[i]for i in ids],labels=labels))
if __name__=='__main__':
    assert not (R/'seal.json').exists()
    if 'seal' in sys.argv:
        files=[*src.glob('p4786*.py'),*R.glob('*.json'),R/'protocol.md']
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:panel()
