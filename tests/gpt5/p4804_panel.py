"""Direct facts only. Separate lexical families and phrasings."""
from p4803_panel import *
prev83=R;R=P/'p4804';atlas=ROOT/'research/gpt5/native_atlas/p4804'
def data(tag):
    for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h,k
    return read(R/tag/'outputs.json')
# split | category | use | acceptable category stems | use words | item:typical colors
raw="""D|fruit|eat|fruit,berry,citrus|eat,consum,snack,food,juice,cook,bak,dessert|a ripe banana:yellow;a ripe strawberry:red;a ripe lemon:yellow;a ripe lime:green;a ripe orange:orange;a ripe cherry:red;a ripe pineapple:yellow;a ripe fig:purple
D|vegetable|eat|vegetable,root,tuber|eat,consum,cook,food,salad,soup,juice|a carrot:orange;a cucumber:green;spinach:green;celery:green;broccoli:green;an eggplant:purple;a radish:red
D|spice|flavor|spice,seasoning,herb,condiment|season,flavor,flavour,cook,spic,aroma|turmeric:yellow,orange;paprika:red;cinnamon:brown;peppercorns:black;parsley:green;basil:green;saffron:red,orange,yellow
D|vehicle|transport|vehicle,transport,automobile,car,bus|transport,travel,commut,carry,ride,passenger,driv|a school bus:yellow;a taxi:yellow;an ambulance:white;a delivery van:white;a moving van:white;a police van:white
D|tool|cut|tool,utensil,instrument,equipment,cutlery,blade,knife|cut,slic,chop,trim,split,carv|a cleaver:gray,silver;a bread knife:gray,silver;a scalpel:gray,silver;pruning shears:gray,silver;a kitchen knife:gray,silver;a surgical blade:gray,silver
D|furniture|sit|furniture,seat,chair|sit,seat,rest,relax|a wooden bench:brown;a leather armchair:brown;a bamboo chair:brown;a park bench:brown;a wooden stool:brown
D|cookware|cook|cookware,utensil,pan,appliance,kitchenware,equipment,tool|cook,fry,heat,boil,saute,roast|a saucepan:gray,silver;a wok:black;a skillet:black;a cast iron pan:black;a pressure cooker:gray,silver
D|container|store|container,bag,storage,furniture,packaging,box|stor,hold,carry,pack,organiz,organis,collect|a wooden chest:brown;a paper bag:brown;a filing cabinet:gray,silver;a garbage bag:black;a cardboard box:brown
D|supplies|clean|supply,product,tool,agent,clean,soap,equipment,item,sponge|clean,wash,scrub,wip,sanit,remov|a bar of soap:white;a kitchen sponge:yellow;bleach:clear,white
D|instrument|measure|tool,instrument,device,equipment,ruler|measur,length,distance|a metal ruler:gray,silver;a wooden yardstick:brown;a measuring tape:yellow
D|material|write|supply,material,instrument,stationery,tool,medium|writ,draw,mark,sketch|school chalk:white;a chalk stick:white;ink:black;charcoal:black
T|fruit|eat|fruit,berry,citrus|eat,consum,snack,food,juice,cook,bak,dessert|a ripe apple:red;a ripe peach:pink,orange,yellow;a ripe plum:purple;a ripe raspberry:red;a ripe damson:purple;a ripe apricot:orange;a ripe cranberry:red;a ripe mango:yellow,orange;a ripe pear:green,yellow;a ripe tangerine:orange;a ripe starfruit:yellow;a ripe gooseberry:green
T|vegetable|eat|vegetable,root,tuber,legume|eat,consum,cook,food,salad,soup,stew|kale:green;asparagus:green;lettuce:green;a beetroot:red,purple;a pumpkin:orange;a cauliflower:white;peas:green;a sweet potato:orange;a zucchini:green;a turnip:white,purple
T|food|eat|food,dairy,cheese,grain,cereal,pasta,legume,protein,egg|eat,consum,cook,food,meal,sandwich,breakfast,spread,bak,snack,salad|tofu:white;plain yogurt:white;cream cheese:white;cheddar cheese:yellow,orange;steamed rice:white;whole wheat bread:brown;mozzarella:white;an egg yolk:yellow
T|condiment|flavor|condiment,sauce,seasoning,spice,herb,flavor,flavour|season,flavor,flavour,cook,dip,spread,topping,dress,add,marinad|ketchup:red;mustard:yellow;soy sauce:brown,black;tomato paste:red;wasabi:green;chili powder:red;rosemary:green;oregano:green
T|equipment|protect|clothing,gear,equipment,garment,accessory,wear,apparel,safety|protect,safe,visib,prevent,shield,keep,insulat|a safety vest:orange,yellow;a hard hat:yellow;a lab coat:white;a raincoat:yellow;an oven mitt:red;a life jacket:orange;a surgical mask:blue,white;a welding helmet:black;rubber gloves:yellow
T|sign|signal|sign,signal,device,equipment,marker,safety,traffic,control|stop,warn,alert,signal,indicat,traffic,mark,guide,direct,control,visib|a stop sign:red;a traffic cone:orange;a warning triangle:red;a yield sign:red,white;a pedestrian crossing sign:yellow;a school crossing sign:yellow
T|device|light|device,fixture,light,source,lamp,equipment,tool|light,illumin,see,visib|a streetlamp:gray,black;a desk lamp:white,black;a candle:white;a flashlight:black;a headlamp:black;a floodlight:white,black
T|tool|dig|tool,machine,equipment,vehicle,machinery|dig,soil,excavat,trench,hole,earth|a mini excavator:yellow;a backhoe:yellow;a bulldozer:yellow;a garden spade:gray,silver;a garden trowel:gray,silver;a shovel:gray,silver
T|instrument|measure|tool,instrument,equipment,device,gauge|measur,monitor,record,track,check,determin|a thermometer:silver,gray;a stopwatch:black,silver;a barometer:gray,silver;a speedometer:black;a voltmeter:black;a caliper:silver,gray;a protractor:clear,yellow
T|material|build|material,metal,rock,mineral,wood,stone|construct,build,mak,manufactur,floor,decorat,roof,furniture,pav|a clay brick:red;concrete:gray;granite:gray;marble:white;oak wood:brown;pine wood:brown;copper:brown,orange;steel:gray,silver
T|instrument|music|instrument,percussion,string,woodwind,brass|music,play,sound,perform,rhythm|a grand piano:black;a violin:brown;a cello:brown;a trumpet:gold,yellow;a trombone:gold,yellow;a clarinet:black;a bassoon:brown
T|container|store|container,packaging,vessel,bottle,jar,bag,can|stor,hold,carry,pack,contain,transport|a glass jar:clear;a milk carton:white;a wine bottle:green;a tin can:silver,gray;a plastic bottle:clear;a burlap sack:brown
T|tool|fasten|tool,fastener,hardware,supply,material,adhesive,device,stationery|attach,fasten,join,hold,bind,connect,stick,secur,hang,fix|a nail:silver,gray;a screw:silver,gray;a paper clip:silver,gray;a staple:silver,gray;duct tape:gray,silver;wood glue:yellow,white"""
def panel():
    check_write(P,12<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    old92=read(P/'p4792/panel.json')
    oldnames=set(x['det']for x in old92)|set(r['name']for r in read(prev83/'panel.json')['rows'])
    rows=[];spans=[];seq=[];items=[]
    for line in raw.splitlines():
        split,cat,use,ct,ut,ns=line.split('|')
        for nn in ns.split(';'):
            name,col=nn.split(':')
            obj=len(items);items.append(name)
            for form,(fmt,tasks)in enumerate([
                ('Object: {}\n{}:',('Color','Use','Category')),
                ('Item: {}\n{}:',('Typical color','Main use','General category')),
                ('{}\nWhat is its {}?\nShort answer:',('usual color','common use','basic category'))]):
                common=[]
                for ix,title in enumerate(tasks):
                    prompt=fmt.format(name,title)
                    tok=TokenizerCache.encode(prompt);start=prompt.index(name);end=start+len(name)
                    span=[i for i,(l,r)in enumerate(tok.offsets)if l<end and r>start];assert span
                    s=prompt.index(title,end);at=[i for i,(l,r)in enumerate(tok.offsets)if l<s+len(title) and r>s]
                    assert at and span[-1]<at[0]
                    common.append(tok.ids[:span[-1]+1]);spans.append(span)
                    rows.append(dict(obj=obj,seq=len(seq),name=name,form=form,kind=['color','use','category'][ix],value=[col,use,cat][ix],accept=[col,ut,ct][ix],attr=at,split=split,exposed=name in oldnames,prompt=prompt))
                    seq.append(tok.ids)
                assert common.count(common[0])==3
    assert len(items)==len(set(items))
    write(R/'panel.json',dict(model=describe('glm'),codes=read(prev83/'panel.json')['codes'],rows=rows,spans=spans,seq=seq,need=n_required(.15,.25,.05,.8)))
    write(R/'seal.json',links([src/'p4804_panel.py',src/'p4804_scan.py',R/'panel.json',R/'protocol.md',prev83/'final.json',P/'p4792/panel.json']))
    print(len(items),len(seq),max(map(len,seq)),len(set(items)&oldnames))
if __name__=='__main__':panel()
