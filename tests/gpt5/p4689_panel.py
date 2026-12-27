"""Crossed role/template panel. Only the historical anchor in food comes from P4688."""
from p4688_panel import *
import csv,re,collections,hashlib
prior88=B
B=P/'p4689'
source=P/'p4464/source/plants.csv'
forms=[prompts[0],'Focus on the {}.\nWhich color would you expect to see on its {}? Answer:',
       'Here is the {}.\nState the usual color of its {}. Answer:']
# No label assignments for new objects. Evaluate predicted model behaviour.
domains={
'bakery':"""fresh baguette
baked croissant
sourdough loaf
toasted bagel
brioche bun
fresh pretzel
whole wheat roll
pita pocket
crusty dinner roll
baked English muffin
glazed doughnut
rye bread loaf
freshly baked biscuit
hot cross bun
cornbread muffin
baked ciabatta loaf""",
'sweets':"""milk chocolate truffle
chocolate covered marshmallow
chocolate sandwich cookie
vanilla custard tart
jelly doughnut
pistachio macaron
cream puff
chocolate eclair
peanut butter cup
coconut macaroon
strawberry mochi
caramel bonbon
cinnamon roll
chocolate covered ice cream bar
cherry cordial
lemon meringue pie""",
'cooked':"""hard boiled egg
Scotch egg
fried chicken nugget
grilled cheese sandwich
breaded fish stick
seared tuna steak
medium rare steak
spring roll
fried dumpling
roast chicken
baked salmon fillet
fried mozzarella stick
breaded pork cutlet
fried tofu cube
grilled sausage
baked meat pie""",
'manufactured':"""standard wooden pencil
rubber car tire
hollow tennis ball
baseball
traditional cricket ball
paperback book
corrugated cardboard box
ceramic coffee mug
aluminum soda can
standard envelope
steel thermos flask
padded leather glove
wax candle
cast iron frying pan
stainless steel saucepan
wooden matchstick"""}
def plants():
    assert sha(source)=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a'
    with source.open(encoding='utf-8-sig')as f:data=list(csv.DictReader(f))
    counts=collections.Counter(r['common_name'].lower()for r in data if r['rank']=='Species')
    items=[]
    for r in data:
        latin=' '.join(r['scientific_name'].split()[:2])
        common=r['common_name'].lower().strip()
        a,b=r['Flower Color'].lower(),r['Foliage Color'].lower()
        if r['rank']!='Species' or a not in colors or b not in colors or a==b:continue
        if not re.fullmatch('[A-Z][a-z]+ [a-z-]+',latin) or not common or counts[common]!=1:continue
        if not r['family'] or not common.isascii() or any(w in common for w in colors+['grey']):continue
        if common==latin.lower():continue
        fold=int(hashlib.sha256(('P4689/'+r['family']).encode()).hexdigest()[:8],16)%3
        items.append(dict(names=[latin,common],family=r['family'],category='plant',dev=fold==0,
                          obj=r['symbol'],gold=[colors.index(a),colors.index(b)]))
    return items
def material():
    data=read(prior88/'qwen_dev.json')
    items=[dict(names=[r['name']],family='produce',category='produce',dev=True,obj=r['name'],gold=[r['source'],r['goal']])
           for r in data[::12]]
    for group,words in domains.items():
        items.extend(dict(names=[w],family=group,category=group,dev=False,obj=w,gold=None)for w in words.splitlines())
    items+=plants()
    assert len(set(i['obj']for i in items))==len(items)
    return items
def build(tag,folder,items):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    stages={'dev':[],'test':[]}
    oldrows=read(prior88/f'{tag}_dev.json')
    for item in items:
        isplant=item['category']=='plant'
        roles=['flowers','leaves']if isplant else ['outside','inside']
        for v,name in enumerate(item['names']):
            for f,frame in enumerate(forms):
                stage='dev'if item['dev'] and f!=2 else 'test'
                dest=stages[stage]
                # Food dev frame 0 is taken from sealed prior data
                if stage=='dev'and not isplant and f==0:continue
                for r,role in enumerate(roles):
                    text=frame.format(name,role)
                    ids=tok.encode(text).ids
                    start=frame.split('{}')[0]
                    a=tok.encode(start.rstrip()).ids
                    b=tok.encode(start+name).ids
                    assert ids[:len(b)]==b and b[:len(a)]==a
                    if r:
                        prev=dest[-1]['ids']
                        assert prev[:-4]==ids[:-4] and prev[-3:]==ids[-3:] and prev[-4]!=ids[-4]
                    dest.append(dict(item,id=len(dest),version=v,frame=f,role=r,text=text,ids=ids,
                                     lo=len(a),hi=len(b)))
    for stage,rows in stages.items():
        print(tag,stage,len(rows),max(len(r['ids'])for r in rows),sum(r['category']!='plant'for r in rows))
        write(B/f'{tag}_{stage}.json',rows)
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    items=material()
    print(collections.Counter((i['category'],i['dev'])for i in items))
    for tag,folder in zip(models,[Q,G]):build(tag,folder,items)
