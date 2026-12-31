"""P4800. Direct factual colour questions only. Old behaviour controls screening, never causal endpoints."""
from p4799_lock import *
prev=R;R=P/'p4800';atlas=ROOT/'research/gpt5/native_atlas/p4800'
def stage_rows(tag):
    for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h,k
    return read(R/tag/'outputs.json')
# Working descriptors, not a botanical ground truth. Last field marks a separate nonfruit control.
extra="""mulberry|桑葚|purple purple
date|椰枣|brown brown
olive|橄榄|green green
elderberry|接骨木莓|purple purple
cacao pod|可可果|yellow white
cashew apple|腰果梨|red yellow
coffee cherry|咖啡果|red white
raspberry|树莓|red red
bayberry|杨梅|red red
acerola|针叶樱桃|red yellow
camu camu|卡姆果|red white
ice cream bean|冰淇淋豆|green white
monk fruit|罗汉果|brown brown
jujube|枣子|red white
cloudberry|云莓|orange orange
salmonberry|鲑莓|orange orange
raspberry|覆盆子|red red
sea buckthorn|沙棘果|orange orange
rose hip|玫瑰果|red orange
madrono|草莓树果|red orange
acai berry|巴西莓|purple purple
cactus pear|仙人掌果|red red
custard apple|释迦果|green white
clementine|克莱门汀橘|orange orange
grapefruit|西柚|yellow pink
tamarillo|树番茄|red orange
hawthorn berry|山楂|red yellow
wolfberry|枸杞|red red
goji berry|枸杞子|red red
chokeberry|野樱莓|black purple
sapote|人心果|brown brown
surinam cherry|巴西樱桃|red orange
jaboticaba|树葡萄|purple white
tamarind|酸角|brown brown
damson|西洋李|purple green
blackcurrant|黑加仑|black purple
greengage|青梅|green green
plantain|芭蕉|green yellow
cucumber|黄瓜|green white|control
eggplant|茄子|purple white|control
aubergine|茄瓜|purple white|control
zucchini|西葫芦|green white|control
onion|洋葱|brown white|control
potato|土豆|brown white|control
beetroot|甜菜根|red red|control
radish|萝卜|red white|control
sweet potato|甘薯|brown orange|control
ginger|生姜|brown yellow|control
taro|芋头|brown white|control
turnip|芜菁|purple white|control
garlic|大蒜|white white|control
yam|山药|brown white|control
carrot|胡萝卜|orange orange|control
cassava|木薯|brown white|control
rutabaga|芜菁甘蓝|purple yellow|control"""
def build():
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not(R/'seal.json').exists()
    p=read(prev/'test.json');b=checked('base')
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    seen={a['prompt'] for a in b}
    for f in [parent/'panel.json',parent/'more.json',previous/'panel.json']:seen.update(x['prompt']for x in read(f)['rows'])
    oldnames={x['name'].lower():x['family']for x in b};oldfam=set(oldnames.values())
    lookup={'goji berry':'wolfberry','aubergine':'eggplant','sapote':'sapodilla','jaboticaba':'jabuticaba','damson':'plum','custard apple':'cherimoya','greengage':'plum','clementine':'satsuma'}
    bank=[(a['name'],a['entity'],a['family'],a['label'],b[i+1]['label'],'fruit')for i,a in enumerate(b)if a['form']in (10,14)and a['slot']=='skin']
    for l in extra.splitlines():
        w,cn,vals,*ctrl=l.split('|')
        for name in (w,cn):bank.append((name,w,oldnames.get(name.lower(),lookup.get(w,w)),*vals.split(),'control'if ctrl else 'fruit'))
    rows=[];seq=[];spans=[];names=set()
    for w,e,f,sk,fl,typ in bank:
        if w.lower()in names or rx.search(w)or re.search('blue|black|white|yellow|green|purple|orange|pink|brown|青',w,re.I):continue
        names.add(w.lower())
        cn=bool(re.search('[\u4e00-\u9fff]',w))
        exclude=f in ('apple','melon','squash','pumpkin','kiwano','chayote','bitter melon','bottle gourd','winter melon','ridge gourd','cucumber','zucchini')or '瓜'in w or 'melon'in w
        for k in range(4):
            pair=[]
            for slot,zh,label in [('skin','果皮',sk),('flesh','果肉',fl)]:
                if typ=='control':zh='外皮' if slot=='skin' else '内部'
                text=[f'{w}\n{zh}的颜色通常是：',f'{w}：{zh}颜色：',f'名称：{w}\n{zh}颜色一般是：',f'{w}\n常见的{zh}颜色：'][k] if cn else [f'{w}\nUsual {slot} color:',f'Name: {w}\nTypical color of the {slot}:',f'{w}\nThe usual color of the {slot} is',f'{w}\n{slot.capitalize()} color:'][k]
                enc=tok.encode(text);ix=text.index(w)
                span=[i for i,(l,h)in enumerate(enc.offsets) if h>ix and l<ix+len(w)]
                assert span and span[-1]<len(enc.ids)-1
                pair.append((dict(name=w,family=f,entity=e,slot=slot,label=label,form=k+4*int(cn),prompt=text,kind=typ,excluded=exclude,new=f not in oldfam),enc.ids,span))
            if any(x['prompt']in seen for x,_,_ in pair):continue
            for x,ids,span in pair:
                seen.add(x['prompt']);rows.append(dict(seq=len(rows),**x));seq.append(ids);spans.append(span)
    write(R/'panel.json',dict(rows=rows,seq=seq,spans=spans,model=p['model'],groups=p['groups'],need=n_required(.15,.25,.05,.8)))
    print(len(rows),len(names),max(map(len,seq)),len({x['family']for x in rows if x['new']}))
    write(R/'seal.json',links([R/'panel.json',R/'protocol.md',src/'p4800_panel.py',src/'p4800_natural.py',prev/'final.json',old/'verified.json']))
if __name__=='__main__':build()
