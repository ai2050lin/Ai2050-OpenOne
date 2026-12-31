"""Internal factual prompts only. Prior use, ambiguity, and form echo are explicit."""
from p4795_verify import *
from tools.power_analysis import n_required
from tokenizers import Tokenizer
groups={k:v for k,v in read(neur/'glm.json')['groups'].items()if v['task']==0}
palette=list(groups)+['blue','pink','purple']
def colors(text):
    return list(dict.fromkeys(x.lower().replace('grey','gray')for x in re.findall(r'\b('+'|'.join(palette)+r'|grey)\b',text,re.I)))
def findstep(x,tk):
    vs=colors(x['text']);x['colors']=vs
    if x['stop']=='limit' or x['task']=='kind' or len(vs)!=1 or re.search(r'\b(?:not|varies|depend\w*|variety|various|sometimes)\b',x['text'],re.I):return -1
    m=re.search(r'\b('+vs[0]+r'|grey)\b',x['text'],re.I)
    step=next((j for j in range(7)if len(tk.decode(x['tokens'][:j+1]))>m.start()),-1)
    return step
def verified(stage):
    for k,v in read(R/stage/'done.json').items():assert sha(R/stage/k)==v
    return read(R/stage/'outputs.json')
# Candidate typical colors, never ground truth. '-' leaves ambiguous choices open.
fruit="""red:cherry;strawberry;raspberry;cranberry;lingonberry;pomegranate;goji berry;acerola;redcurrant;hawthorn berry;rose hip;mulberry;wild strawberry;blood orange;barberry;lychee;apple;crabapple;wax apple;chokecherry;pitaya
yellow:banana;lemon;quince;plantain;starfruit;pineapple;pomelo;yuzu;citron;loquat;passionfruit;canary melon;Asian pear;muskmelon;jackfruit;golden kiwi;mirabelle plum;durian;sweet lemon
orange:orange;tangerine;apricot;mandarin;clementine;kumquat;persimmon;satsuma;nectarine;papaya;mango;calamansi;mandarin orange;peach;cantaloupe;sea buckthorn;cape gooseberry
green:lime;watermelon;honeydew melon;avocado;gooseberry;kiwi;guava;pear;feijoa;breadfruit;soursop;cherimoya;granny smith apple;greengage;Bosc pear;sugar apple;muscat grape;key lime;kaffir lime
brown:coconut;date;tamarind;sapodilla;longan;kiwifruit;medlar;jujube;salak
black:blackberry;elderberry;blackcurrant;chokeberry
purple:plum;fig;grape;mangosteen;açaí berry;damson;prune;bilberry
blue:blueberry;huckleberry
pink:grapefruit;dragon fruit;rambutan
white:lychee flesh;coconut flesh"""
# explicit part/state, root grouped for leakage
parts="""banana:peel yellow;flesh white
lemon:peel yellow;flesh yellow
orange:peel orange;flesh orange
apple:skin red;flesh white
pear:skin green;flesh white
watermelon:rind green;flesh red
kiwi:skin brown;flesh green
avocado:skin green;flesh green
coconut:husk brown;flesh white
mango:skin yellow;flesh yellow
pineapple:skin brown;flesh yellow
papaya:skin orange;flesh orange
lychee:skin red;flesh white
dragon fruit:skin pink;flesh white
peach:skin pink;flesh yellow
grapefruit:peel yellow;flesh pink
lime:peel green;flesh green
pomegranate:skin red;seeds red
rambutan:skin red;flesh white
plum:skin purple;flesh yellow
passionfruit:skin purple;flesh yellow
mangosteen:rind purple;flesh white
cantaloupe:rind brown;flesh orange
guava:skin green;flesh pink"""
states={'banana':'green yellow','lemon':'green yellow','strawberry':'green red','orange':'green orange','mango':'green yellow','cherry':'green red','papaya':'green orange','pineapple':'green yellow','raspberry':'green red','blackberry':'green black','peach':'green pink','blueberry':'green blue','tangerine':'green orange','plum':'green purple','apricot':'green orange','persimmon':'green orange'}
def make():
    verify(R/'verified.json');check_write(R,8<<30);assert not(R/'seal.json').exists()
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    orig={x['word']:x for x in read(vpath/'glm_known.json')}
    second={x['name']:x['value']for x in read(neur/'panel.json')if x['task']==0}
    fit={s for g in groups.values()for s in g['fit']}
    fruits={w:k for k,items in (l.split(':')for l in fruit.splitlines())for w in items.split(';')if not w.endswith(' flesh')}
    fruits.update({x['word']:fruits.get(x['word'],'-')for x in orig.values()if x['group']=='fruit'})
    other={w:k for w,k in second.items()if w not in fruits and w not in ['tomato','walnut','chestnut']}
    other.update({w:k for k,g in groups.items()for w in g['fit']if w not in fruits})
    rows=[];spans=[];seq=[]
    def put(name,entity,kind,slot,label,form):
        task='kind'if form==3 else 'color'
        text=[f'Consider the {entity}.\nWhat is its usual color? Answer:',f'The typical color of the {entity} is',f'In terms of color, the {entity} is usually',f'The {entity} is a type of'][form]
        q=tok.encode(text);start=text.index(name);ids=[i for i,(a,b)in enumerate(q.offsets)if a<start+len(name)and b>start]
        assert ids and ids[-1]<len(q.ids)-1
        if entity in orig and form==0:assert orig[entity]['ids']==q.ids and orig[entity]['lo']==ids[0]
        rows.append(dict(seq=len(rows),name=name,entity=entity,kind=kind,slot=slot,label=label,form=form,task=task,prompt=text,
             discovery=name in fit,old4692=name in orig,old4792=name in second,echo=bool(colors(name))))
        spans.append(ids);seq.append(q.ids)
    for g,words in [('fruit',fruits),('other',other)]:
        for w,k in words.items():
            for j in range(4):put(w,w,g,'whole',k,j)
    for l in parts.splitlines():
        w,s=l.split(':')
        for e in s.split(';'):
            word,label=e.split()
            for j in range(3):put(w,word+' of the '+w,'fruit',word,label,j)
    for w,s in states.items():
        for state,label in zip(['unripe','ripe'],s.split()):
            for j in range(3):put(w,state+' '+w,'fruit',state,label,j)
    power=dict(delta=.2,pd=.30,alpha=.025,power=.8,need=n_required(.20,.30,.025,.8))
    print(len(fruits),len(other),len(rows),max(map(len,seq)),power,flush=True)
    write(R/'panel.json',dict(model=describe('glm'),rows=rows,spans=spans,seq=seq,power=power))
    write(R/'seal.json',links([src/('p4795_'+n+'.py')for n in ['panel','verify','natural','heads']]+[R/x for x in ['panel.json','protocol.md','verified.json']]))
if __name__=='__main__':make()
