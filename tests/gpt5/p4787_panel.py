"""Q-only direct knowledge panel. Alternatives are never sent in a prompt."""
from p4787_verify import *
from tools.power_analysis import n_required,achieved_power
# Left of | discovery, right evaluation. Same names assigned once globally.
bank="""red cherry strawberry ruby raspberry | cranberry brick ketchup blood fire_engine tomato ladybug stop_sign cardinal radish beetroot pomegranate
yellow banana lemon sunflower daffodil | brass butter dandelion buttercup canary mustard corn pollen turmeric saffron school_bus gold
green spinach cucumber emerald celery | zucchini kale broccoli lettuce leek lime cabbage artichoke malachite peas parsley grass
white cauliflower milk chalk garlic | sugar flour salt swan gardenia snow dove porcelain cornstarch jasmine talcum_powder rice
black crow coal graphite raven | charcoal obsidian ink soot charred_wood licorice ebony asphalt
brown coconut cocoa coffee cardboard | cinnamon soil walnut chestnut molasses chocolate soy_sauce cork
gray elephant cement zinc lead | aluminum steel hippopotamus rhinoceros silver platinum concrete ash
orange carrot tangerine pumpkin apricot | sweet_potato marigold persimmon terracotta kumquat papaya mango goldfish
#
fruit cherry banana lemon strawberry | pear apple lime peach grape kiwi fig watermelon plum blueberry cranberry guava nectarine papaya mango
vegetable spinach cucumber celery cauliflower | broccoli lettuce leek cabbage zucchini kale artichoke peas radish asparagus parsnip beetroot
flower sunflower daffodil tulip lily | gardenia dandelion marigold jasmine orchid buttercup bluebell rose magnolia iris poppy daisy
bird crow raven robin parrot | swan dove canary cardinal owl eagle penguin stork magpie falcon ostrich woodpecker flamingo puffin
mammal elephant tiger zebra deer | hippopotamus rhinoceros rabbit horse wolf camel otter leopard sheep dolphin giraffe koala
insect bee ant mosquito wasp | ladybug butterfly hornet beetle grasshopper dragonfly termite flea moth cockroach cricket cicada
tool saw axe screwdriver shovel | wrench mallet shears spade chisel hammer chainsaw hatchet sledgehammer handsaw pliers trowel
instrument guitar violin drum piano | trumpet flute cello harp banjo accordion saxophone trombone harmonica clarinet mandolin oboe
vehicle bus truck car train | minibus taxi lorry motorcycle van bicycle scooter fire_engine ambulance tram tractor limousine
furniture chair sofa wardrobe shelf | cabinet desk bench bed stool bookcase dresser armchair table couch cradle nightstand
#
cut saw axe scissors knife | handsaw shears chainsaw hatchet cleaver hacksaw scalpel razor pruning_shears bread_knife
dig shovel hoe pickaxe garden_fork | spade trowel mattock post_hole_digger excavator trenching_spade digging_bar backhoe
write pencil pen crayon marker | ballpoint chalk_stick fountain_pen quill stylus felt_tip_pen pastel ballpoint_pen
sit chair sofa recliner rocking_chair | bench stool armchair couch loveseat ottoman beanbag folding_chair
transport bus car train truck | minibus van taxi ambulance ferry bicycle lorry airplane helicopter motorcycle
cook oven pot pan microwave | skillet saucepan wok grill pressure_cooker toaster_oven hot_plate slow_cooker
store wardrobe shelf box jar | cabinet bookcase dresser backpack bottle suitcase cupboard container
light lamp lantern oil_lamp candle | flashlight headlamp streetlamp candle_lantern chandelier desk_lamp floodlight searchlight
measure ruler thermometer scale clock | stopwatch barometer measuring_tape speedometer voltmeter protractor yardstick caliper
clean broom mop sponge vacuum_cleaner | toothbrush duster dishwasher washing_machine scrub_brush soap dustpan squeegee"""
# Avoid answer words embedded as explicit labels. 
aliases={'zucchini':'courgette','beetroot':'beet','hippopotamus':'hippo','rhinoceros':'rhino','aluminum':'aluminium',
'fire engine':'fire truck','cornstarch':'cornflour','skillet':'frying pan','flashlight':'electric torch','airplane':'aeroplane',
'grasshopper':'grass hopper','ladybug':'ladybird','dolphin':'common dolphin','eggplant':'aubergine','stopwatch':'stop watch',
'barometer':'air pressure gauge','sledgehammer':'sledge hammer','bicycle':'bike','measuring tape':'flexible ruler'}
# Equivalent lexical realizations, not alternative disjoint categories.
syn="""red red scarlet crimson reddish ruby-red
yellow yellow golden yellowish gold
green green greenish
black black blackish
white white whitish
brown brown brownish tan
orange orange orangish
gray grey gray silvery silver
fruit fruit fruits
vegetable vegetable vegetables veggie
flower flower flowers blossom flowering
bird bird birds avian
mammal mammal mammals mammalian
insect insect insects bug bugs
tool tool tools implement implements
instrument instrument instruments
vehicle vehicle vehicles transportation transport
furniture furniture furnishing furnishings
cut cut slice chop trim prune saw split shave
dig dig excavate scoop loosen trench
write write draw mark sketch
sit sit seat lounge relax rest
transport transport carry travel move commute ride
cook cook fry bake heat roast grill
store store hold contain keep organize carry
light light illuminate provide_light see_in
measure measure determine tell_time check_time
clean clean sweep wash remove wipe scrub brush collect_dust"""
forms=[['Q: What color is {x} usually?\nA:','Q: What kind of thing is {x}?\nA:','Q: What is {x} used for?\nA:'],
       ['What is the typical color of {x}?\nAnswer:','What type of thing is {x}?\nAnswer:','What is the main use of {x}?\nAnswer:']]
arms=['natural','off','equal','rephrase','same','other','promptOnly','old','protect','alias']
def prepare():
    hist=read(old/'rows.json');prev={(r['name'],r['task']):r['id']for r in hist if not r['f']}
    data=[];seen={};unq=set()
    for a,group in enumerate(bank.split('\n#\n')):
        for line in group.splitlines():
            value,*ws=line.split()
            for item in ws:
                if item=='|':continue
                name=item.replace('_',' ');split='fit' if ws.index(item)<ws.index('|')else'test'
                assert (name,a) not in unq
                unq.add((name,a))
                assert seen.setdefault(name,split)==split,name
                data.append(dict(name=name,sid=name,split=split,task=a,value=value,prev=prev.get((name,a))))
                if name in aliases and split=='test' and not (value in aliases[name].split()):
                    data.append(dict(name=aliases[name],sid=name,split='alias',task=a,value=value,prev=prev.get((aliases[name],a))))
    for i,r in enumerate(data):
        r['id']=i;assert r['value'] not in r['name'].split()
        r['alias']=next((j for j,q in enumerate(data)if q['name']!=r['name']and r['sid']==q['sid'] and q['task']==r['task']),-1)
        pool=[j for j,q in enumerate(data)if q['task']==r['task'] and q['sid']!=r['sid'] and q['split']=='test']
        for k in ['same','other']:
            good=[j for j in pool if (r['value']==data[j]['value'])==(k=='same')]
            r[k]=min(good,key=lambda j:(abs(len(data[j]['name'])-len(r['name'])),hashlib.sha256(f'4787/{i}/{j}'.encode()).digest()))
        x=r['name']
        if x not in 'blood ketchup brass butter pollen turmeric saffron gold grass milk chalk sugar flour salt snow porcelain cornstarch jasmine talcum_powder rice coal graphite charcoal obsidian ink soot charred_wood licorice ebony asphalt cocoa coffee cardboard cinnamon soil molasses chocolate soy_sauce cork cement zinc lead aluminum steel silver platinum concrete ash spinach lettuce broccoli kale asparagus parsley scissors shears pruning_shears pliers soap mercury'.replace('_',' ').split() and x not in ['soy sauce','talcum powder','charred wood','pruning shears','aluminium','cornflour']:
            x=('an 'if x[0]in 'aeiou'else 'a ')+x
        r['texts']=[f[r['task']].format(x=x)for f in forms]
    # Every sentence stands alone. Group labels and roles are analyst metadata only.
    write(R/'panel.json',data)
    print('facts',len(data),len(seen),collections.Counter((r['split'],r['task'])for r in data))
    print('overlap',sum(r['prev'] is not None for r in data))
    for k,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'));seq=[];names=[]
        for r in data:
            for text in r['texts']:
                rep=tok.encode(text);s=text.index(r['name']);e=s+len(r['name'])
                ids=[i for i,(a,b)in enumerate(rep.offsets) if a<e and b>s]
                assert ids and max(ids)<len(rep.ids)-1
                seq.append(rep.ids);names.append(ids)
        print(k,len(seq),max(map(len,seq)))
        write(R/f'{k}.json',dict(model=describe(k),seq=seq,spans=names))
    write(R/'power.json',dict(delta=.15,discord=.20,alpha=.05/9,need=n_required(.15,.20,.05/9,.80),primaryNeed=n_required(.15,.20,.05/3,.80)))
if __name__=='__main__':
    assert not (R/'seal.json').exists()
    if 'seal' in sys.argv:
        files=[*src.glob('p4787*.py'),*R.glob('*.json'),R/'protocol.md']
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:prepare()
