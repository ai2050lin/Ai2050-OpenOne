"""P4789. Direct category completions only. Nothing after 'of' is part of the input."""
from p4789_verify import *
from tools.power_analysis import achieved_power,n_required
subjects="""flower petunia begonia freesia amaryllis chrysanthemum aster snapdragon foxglove hyacinth gladiolus primrose hollyhock garden_phlox cosmos delphinium hibiscus
flower crocus narcissus lilac bougainvillea lotus water_lily verbena honeysuckle lupine coneflower cornflower anemone forget-me-not sweet_pea morning_glory nasturtium
furniture futon chaise_longue divan settee daybed bunk_bed coffee_table writing_desk dining_chair bar_stool vanity_table filing_cabinet chest_of_drawers high_chair rocking_stool end_table
furniture folding_table four-poster_bed rolltop_desk rocking_cradle bookshelf china_cabinet corner_desk trestle_table bedside_table kitchen_stool dining_table easy_chair dressing_table wingback_chair console_table chaise_lounge
bird kestrel grouse snipe swallow macaw cockatoo finch parakeet chickadee gannet nightingale condor sandpiper woodcock lark emu
mammal aardvark moose cheetah antelope wildebeest meerkat armadillo baboon porcupine platypus hedgehog panda jaguar lemur ocelot tapir
insect firefly bedbug mayfly lacewing damselfly housefly sandfly cicada_killer dung_beetle lace_bug ladybird fruit_fly leafhopper horsefly blowfly stink_bug
fish salmon tuna sardine mackerel catfish halibut haddock barracuda grouper perch trout tilapia herring carp anchovy cod
fruit durian rambutan passion_fruit boysenberry mangosteen elderberry mulberry blackberry clementine honeydew_melon jackfruit dragon_fruit cherimoya soursop starfruit gooseberry
instrument harpsichord tuba tambourine lute sitar dulcimer euphonium clavichord balafon ocarina balalaika cornet flugelhorn sousaphone bouzouki zither
tool awl vise gimlet machete spanner whetstone adze gouge drawknife hand_plane sander wire_stripper bolt_cutter pipe_wrench nail_puller coping_saw
vehicle pickup_truck tricycle snowmobile forklift minivan hatchback jeep speedboat roadster bulldozer tow_truck go-kart steamroller rickshaw snowplow camper_van
tree sycamore redwood elm birch willow oak sequoia maple spruce eucalyptus baobab cedar pine cypress hemlock larch
garment cardigan overcoat sweatshirt raincoat waistcoat miniskirt sundress sweater poncho blazer hoodie jumpsuit bathrobe kimono nightgown blouse"""
poly="""table|At a dinner party|furniture|In computing|data
bat|Inside a cave|mammal|In a baseball game|gear
crane|In a marsh|bird|At a building site|machine
bass|In a lake|fish|In a rock band|instrument
mouse|In a barn|mammal|At a computer workstation|device
seal|In the Arctic Ocean|mammal|On an envelope|fastener
organ|In the human body|body|In a cathedral choir loft|instrument
bow|On a violin|gear|In archery|weapon
kiwi|In an orchard|fruit|In New Zealand wildlife|bird
swallow|In a nesting colony|bird|During a meal|act
trunk|On an elephant|body|In a luggage collection|container
chip|In a snack bowl|food|Inside a computer|device
sole|At the seafood counter|fish|On a boot|part
palm|On a tropical beach|tree|On the human hand|body
iris|In a garden|flower|In the human eye|body
bulb|In a garden|plant|In a ceiling lamp|device
file|On a computer|data|In a metalworking shop|tool
club|On a golf course|gear|In a medieval battle|weapon
pitcher|On a baseball team|person|On a dinner table|container
fan|In the stadium crowd|person|On a ceiling|device
drum|In a marching band|instrument|In a warehouse of oil|container
mole|In a lawn|mammal|On human skin|mark
plane|At an airport|vehicle|In a woodworking shop|tool
hammer|In a carpenter's workshop|tool|In the middle ear|body
keyboard|In a recording studio|instrument|At a computer desk|device
saw|In a carpentry shop|tool|In traditional folklore|saying
cardinal|In a backyard nest|bird|In the Vatican|person
spring|In a clockwork mechanism|part|In the mountains near a stream|water
chest|In human anatomy|body|In an attic full of antiques|container
pump|In a fashion boutique|shoe|In a plumbing system|machine
horn|In an orchestra|instrument|On a rhinoceros|body
stool|At a breakfast counter|furniture|In a medical laboratory|waste"""
# Additional controls for less frequent meanings. No reference is in the target continuation.
extra="""data spreadsheet dataset
gear tennis_racket baseball_glove
machine winch turbine
device calculator smartphone
fastener clasp buckle
body liver kidney
weapon dagger spear
act sneeze yawn
container jug vase
food sandwich bagel
part wheel hinge
plant fern moss
person dentist baker
mark freckle scar
saying proverb aphorism
water creek brook
shoe sneaker loafer
waste dropping turd"""
anchors='furniture table couch bench\nflower dandelion poppy bluebell'
def article(name):
    return ('an ' if name[0] in 'aeiou' and not name.startswith('eu') else 'a ')+name
def material():
    out=[]
    def put(name,v,kind,cue='',counter=''):
        name=name.replace('_',' ');x=article(name)
        h=(cue+', '+x)if cue else x.capitalize()
        out.append(dict(id=len(out),name=name,group=kind,value=v,cue=cue,counter=counter,
                 prompts=[h+' is a type of',h+' is a kind of']))
    for group,raw in [('fresh',subjects),('supply',extra),('anchor',anchors)]:
        for line in raw.splitlines():
            v,*items=line.split()
            for name in items:put(name,v,group)
    for line in poly.splitlines():
        name,c,v,c2,v2=line.split('|');put(name,v,'poly',c,v2);put(name,v2,'poly',c2,v)
    prev=set(x['name']for x in read(old/'panel.json'))
    pool=[x for x in out if x['group']=='fresh']
    print('overlap',set(x['name']for x in pool)&prev,'n',len(pool))
    assert len(pool)==len(set(x['name']for x in pool))==224 and not set(x['name']for x in pool)&prev
    for x in out:
        x['previous']=x['name'] in prev
        if x['group']=='supply':continue
        i=x['id']
        def choose(equal):
            return min([b for b in out if (b['value']==x['value'])==equal and b['name']!=x['name'] and b['group']in ('fresh','supply')],
               key=lambda b:(abs(len(b['name'])-len(x['name'])),hashlib.sha256(f"4789/{i}/{b['id']}".encode()).hexdigest()))['id']
        x['peer']=choose(True);x['wrong']=choose(False)
        if x['group']=='poly':
            x['flip']=next(b['id']for b in out if b['group']=='poly' and b['name']==x['name'] and b['value']==x['counter'])
        if x['name']in ['table','dandelion'] and x['group']=='anchor':
            for k,v in zip(('peer','wrong'),('couch','poppy')if x['name']=='table'else ('poppy','couch')):
                x[k]=next(y['id']for y in out if y['name']==v and y['group']=='anchor')
    return out
arms=['raw','off','active','self','peer','wrong','flip']
def design(rows):
    d=[]
    for x in rows:
        i=x['id']
        for f in range(2):
            for a in arms[:1 if x['group']=='supply' else 7 if x['group']=='poly' else 6 if not f or x['group']=='anchor' else 3]:
                src=2*x[a]+f if a in ('peer','wrong','flip') else 2*i+1-f if a=='self' else None
                d.append(dict(seq=2*i+f,row=i,arm=a,source=src,form=f,tokens=[],text='',stop=None,logit=[],lp=[],rival=[]))
    return d
def prepare():
    check_write(R,8<<30)
    rows=material();write(R/'panel.json',rows)
    texts=[p for r in rows for p in r['prompts']]
    assert len(set(texts))==len(texts)
    print(len(rows),len(texts),len(design(rows)))
    for tag,folder in MODELS.items():
        tk=Tokenizer.from_file(str(folder/'tokenizer.json'))
        prev=read(old/'bridge'/f'{tag}.json')['groups']
        shared=prev[4];ctrl=prev[8]
        assert len(shared)==len(ctrl)==dict(qwen=13,glm=9,llama=10)[tag]and set(shared)==set(prev[1])&set(prev[3])
        seq=[];spans=[]
        for j,w in enumerate(texts):
            name=rows[j//2]['name'];s=w.lower().rindex(name);e=s+len(name);rep=tk.encode(w)
            span=[v for v,(l,h)in enumerate(rep.offsets)if h>s and l<e]
            assert span;seq.append(rep.ids);spans.append(span)
        assert {a[-1]for a in seq}=={315}
        print(tag,len(seq),max(map(len,seq)),shared)
        terms=sorted(set([r['value']for r in rows]+['piece','plant','animal','food','object','equipment','thing','flowering','living','wild','bird','wood','musical','string','motor','computer','database','structure','material','clothing','device','mammal','tree','furniture']))
        labels={w:tk.encode(' '+w,add_special_tokens=False).ids[0]for w in terms}
        write(R/f'{tag}.json',dict(model=describe(tag),seq=seq,spans=spans,shared=shared,ctrl=ctrl,labels=labels))
    write(R/'power.json',dict(need=n_required(.15,.2,.05/3,.8),alpha=.05/3))
if __name__=='__main__':
    assert not (R/'seal.json').exists()
    if 'seal'in sys.argv:
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [*src.glob('p4789*.py'),*R.glob('*.json'),R/'protocol.md']})
    else:prepare()
