from p4795_panel import *
old=R
R=P/'p4796'/'short';atlas=ROOT/'research/gpt5/native_atlas/p4796'
# Working canonical colors only. A dash means unconstrained and never primary.
names="""watermelon|西瓜|green red|water melon
pineapple|菠萝|yellow yellow|ananas
banana|香蕉|yellow white
apple|苹果|- white
pear|梨|- white
kiwi|猕猴桃|brown green|kiwifruit
mango|芒果|- yellow
avocado|鳄梨|green green|alligator pear
lychee|荔枝|red white|litchi
longan|龙眼|brown white|dragon's eye
rambutan|红毛丹|red white
mangosteen|山竹|purple white
pomegranate|石榴|red -
passion fruit|百香果|purple yellow|passionfruit
dragon fruit|火龙果|pink white|pitaya
papaya|木瓜|- orange|papaw
star fruit|杨桃|yellow yellow|carambola
jackfruit|菠萝蜜|green yellow
durian|榴莲|green yellow
breadfruit|面包果|green white
soursop|刺果番荔枝|green white|graviola
sugar apple|番荔枝|green white|sweetsop
guava|番石榴|green -|guayaba
feijoa|费约果|green white|pineapple guava
persimmon|柿子|orange orange
apricot|杏|orange orange
peach|桃子|- -
nectarine|油桃|red yellow
cherry|樱桃|red red
cranberry|蔓越莓|red white
strawberry|草莓|red red
blueberry|蓝莓|blue -
grape|葡萄|- green
plum|李子|- -
fig|无花果|purple red
cantaloupe|哈密瓜|- orange
honeydew melon|蜜瓜|- green|honeydew
coconut|椰子|brown white
lemon|柠檬|yellow yellow
lime|青柠|green green
orange|橙子|orange orange
tangerine|橘子|orange orange
clementine|克莱门汀橘|orange orange
grapefruit|葡萄柚|yellow -
pomelo|柚子|- -|pummelo
kumquat|金橘|orange orange|cumquat
satsuma|温州蜜柑|orange orange|unshiu mikan
mandarin orange|柑橘|orange orange
yuzu|柚香|yellow yellow
citron|香橼|yellow white
quince|榅桲|yellow white
loquat|枇杷|yellow yellow
jujube|枣|red white|Chinese date
date|椰枣|brown brown
tamarind|罗望子|brown brown
sapodilla|人心果|brown brown|chikoo
cherimoya|秘鲁番荔枝|green white
salak|蛇皮果|brown white|snake fruit
langsat|兰撒果|yellow white
asian pear|亚洲梨|brown white
Granny Smith apple|澳洲青苹果|green white
Hass avocado|哈斯鳄梨|black green
plantain|大蕉|green yellow
gooseberry|醋栗|green green
blackberry|黑莓|black -
raspberry|树莓|red red
mulberry|桑葚|purple -
tamarillo|树番茄|red orange|tree tomato
prickly pear|仙人掌果|- -|cactus pear
wax apple|莲雾|red white|Java apple
canary melon|金丝雀瓜|yellow white
tomato|番茄|red red
cucumber|黄瓜|green -
eggplant|茄子|purple white|aubergine
pumpkin|南瓜|orange orange
butternut squash|奶油南瓜|- orange
zucchini|西葫芦|green -|courgette
potato|马铃薯|brown white
sweet potato|甘薯|- orange
radish|萝卜|- white
beetroot|甜菜根|red red|beet
carrot|胡萝卜|orange orange"""
bot=dict(x.split('|')for x in """watermelon|Citrullus lanatus
pineapple|Ananas comosus
apple|Malus domestica
kiwi|Actinidia deliciosa
mango|Mangifera indica
avocado|Persea americana
lychee|Litchi chinensis
longan|Dimocarpus longan
rambutan|Nephelium lappaceum
mangosteen|Garcinia mangostana
pomegranate|Punica granatum
passion fruit|Passiflora edulis
dragon fruit|Selenicereus undatus
papaya|Carica papaya
star fruit|Averrhoa carambola
jackfruit|Artocarpus heterophyllus
durian|Durio zibethinus
breadfruit|Artocarpus altilis
soursop|Annona muricata
sugar apple|Annona squamosa
guava|Psidium guajava
feijoa|Acca sellowiana
persimmon|Diospyros kaki
apricot|Prunus armeniaca
peach|Prunus persica
cranberry|Vaccinium macrocarpon
strawberry|Fragaria × ananassa
grape|Vitis vinifera
fig|Ficus carica
coconut|Cocos nucifera
lemon|Citrus limon
orange|Citrus sinensis
grapefruit|Citrus paradisi
pomelo|Citrus maxima
kumquat|Citrus japonica
citron|Citrus medica
quince|Cydonia oblonga
loquat|Eriobotrya japonica
jujube|Ziziphus jujuba
date|Phoenix dactylifera
tamarind|Tamarindus indica
sapodilla|Manilkara zapota
cherimoya|Annona cherimola
salak|Salacca zalacca
tamarillo|Solanum betaceum
wax apple|Syzygium samarangense
tomato|Solanum lycopersicum
cucumber|Cucumis sativus
eggplant|Solanum melongena
pumpkin|Cucurbita pepo
potato|Solanum tuberosum
sweet potato|Ipomoea batatas
carrot|Daucus carota""".splitlines())
def form(word,part,j):
    return [f'Give only one English color word.\nObject: {word}\nPart: {part}\nTypical color:',f'Answer in English with just the color.\nFor the {word}, what color is its {part}?\nAnswer:',f'Name the color in English, in one word.\nThe {word} has {part} that is typically'][j]
def build():
    check_write(R,10<<30);R.mkdir(exist_ok=True);assert not(R/'seal.json').exists()
    verify(old/'verified.json')
    verify_old()
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rows=[];spans=[];seq=[]
    for line in names.splitlines():
        root,zh,work,*en=line.split('|')
        for a,w in enumerate([root,zh,(en or [''])[0],bot.get(root,'')]):
            if not w:continue
            for j in range(3):
                for part,label in zip(['skin','flesh'],work.split()):
                    prompt=form(w,part,j)
                    q=tok.encode(prompt);start=prompt.rindex(w)
                    ids=[i for i,(lo,hi)in enumerate(q.offsets)if lo<start+len(w)and hi>start]
                    assert ids and ids[-1]<len(q.ids)-1
                    seq.append(q.ids);spans.append(ids)
                    rows.append(dict(seq=len(rows),name=w,entity=root,alias=a,kind='fruit',slot=part,label=label,form=j,task='color',prompt=prompt,echo=bool(colors(w)) or bool(re.search('[白黄绿红青黑紫蓝橙]',w))))
    # Explicit culinary controls.
    for r in rows:r['kind']='other' if r['entity']in [x.split('|')[0]for x in names.splitlines()[-11:]]else 'fruit'
    write(R/'panel.json',dict(rows=rows,seq=seq,spans=spans,model=describe('glm'),power=dict(need=n_required(.20,.30,.05,.8),alpha=.05,delta=.2,pd=.3,power=.8)))
    write(R/'seal.json',links([src/('p4796_'+n+'.py')for n in ['brief','brief_run']]+[R/'panel.json',R/'protocol.md',old/'final.json',old/'verified.json']))
    print(len(rows),len(names.splitlines()),max(map(len,seq)),read(R/'panel.json')['power'],flush=True)
def verify_old():verify_old_files=read(old/'final.json')['sha256'];assert all(sha(ROOT/k)==v for k,v in verify_old_files.items())
if __name__=='__main__':build()
