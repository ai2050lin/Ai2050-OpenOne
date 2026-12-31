"""P4798. Direct GLM knowledge prompts only. No labels in the prompts."""
from p4797_panel import *
previous=R;R=P/'p4798';atlas=ROOT/'research/gpt5/native_atlas/p4798'
# Additional working labels only. Avoid ambiguity in names and restrict independent evidence by family.
more="""apple|苹果|red white|apple
pear|梨|green white|pear
peach|桃子|red yellow|peach
mango|芒果|green yellow|mango
papaya|木瓜|yellow orange|papaya
plum|李子|purple yellow|plum
pomegranate|石榴|red red|pomegranate
cantaloupe|哈密甜瓜|brown orange|melon
honeydew melon|蜜瓜|green green|melon
grape|葡萄|purple green|grape
blueberry|越橘|blue white|blueberry
passionfruit|西番莲|purple yellow|passion
guava|番石榴|green pink|guava
pomelo|柚子|yellow white|pomelo
yuzu|香柚|yellow yellow|yuzu
loquat|枇杷|orange yellow|loquat
star apple|星苹果|purple white|star apple
star fruit|杨桃|yellow yellow|star fruit
sapodilla|人心果|brown brown|sapodilla
medlar|欧楂|brown brown|medlar
tamarind|罗望子|brown brown|tamarind
bael|木橘|green orange|bael
wood apple|象橘|brown brown|wood apple
santana apple|桑塔纳苹果|red white|apple
McIntosh apple|麦金托什苹果|red white|apple
Empire apple|帝国苹果|red white|apple
Braeburn apple|布瑞本苹果|red white|apple
Kanzi apple|坎兹苹果|red white|apple
Jonagold apple|乔纳金苹果|red white|apple
Cortland apple|科特兰苹果|red white|apple
Spartan apple|斯巴达苹果|red white|apple
Bartlett pear|巴梨|yellow white|pear
Anjou pear|安茹梨|green white|pear
Comice pear|考密斯梨|green white|pear
Ya pear|鸭梨|yellow white|pear
muskmelon|甜瓜|green orange|melon
winter melon|冬瓜|green white|winter melon
bitter melon|苦瓜|green white|bitter melon
bottle gourd|葫芦|green white|bottle gourd
chayote|佛手瓜|green white|chayote
ridge gourd|丝瓜|green white|ridge gourd
acorn squash|橡子南瓜|green orange|squash
butternut squash|奶油南瓜|yellow orange|squash
Delicata squash|甜饺南瓜|yellow orange|squash
calamansi|四季橘|green orange|calamansi
pawpaw|泡泡果|green yellow|pawpaw
cupuaçu|古布阿苏果|brown white|cupuaçu
African horned cucumber|刺角瓜|orange green|kiwano
mamey sapote|马米果|brown orange|mamey
canistel|蛋黄果|yellow yellow|canistel
lucuma|卢库马果|green yellow|lucuma
casaba melon|卡萨巴瓜|yellow white|melon
mangaba|曼加巴果|yellow white|mangaba
miracle fruit|神秘果|red white|miracle fruit
ambrosia apple|安布罗西亚苹果|red white|apple
tangelo|橘柚|orange orange|tangelo
satsuma|温州蜜柑|orange orange|satsuma
kumquat|金桔|orange orange|kumquat
bilberry|欧洲越橘|blue purple|bilberry
damson|西洋李|purple yellow|plum
prune plum|西梅|purple yellow|plum
Mirabelle plum|米拉贝尔李|yellow yellow|plum
gooseberry|醋栗|green green|gooseberry
Fuyu persimmon|富有柿|orange orange|persimmon
Keitt mango|凯特芒|green yellow|mango
Kesar mango|凯萨芒|green orange|mango
Kent mango|肯特芒|green yellow|mango
Ataulfo mango|阿陶尔芒|yellow yellow|mango
Saba banana|萨巴蕉|yellow white|banana
Cavendish banana|香牙蕉|yellow white|banana
Sungold kiwi|佳沛金果|brown yellow|kiwi
Meyer lemon|梅耶柠檬|yellow yellow|lemon
Sicilian lemon|西西里柠檬|yellow yellow|lemon
naranjilla|茄子树果|orange green|naranjilla
peanut|花生|brown white|nut
chestnut|栗子|brown yellow|nut
walnut|核桃|brown white|nut
hazelnut|榛子|brown white|nut
almond|杏仁|brown white|nut"""
def family(w):
    for k in ('melon','apple','pear','kiwi','banana','avocado','passion','squash','pitaya','coconut'):
        if k in w.lower():return k
    return w
def build():
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not(R/'seal.json').exists()
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    prev=read(previous/'panel.json')['rows'];exposed=set(a['root']for a in read(previous/'test.json')['pairs'])
    bank={}
    for i,a in enumerate(prev):
        if a['seq']%8==0 and not a['alias']and '-'not in (a['label'],prev[i+1]['label'])and not(a['food']and not a['fit']):
            bank[a['name']]=(prev[i+8]['name'],a['label'],prev[i+1]['label'],family(a['name']))
    orig=set(bank)
    for line in more.splitlines():
        name,cn,l,f=line.split('|')
        if name not in bank:bank[name]=(cn,*l.split(),f)
    fam={family(w) for w in exposed}
    rows=[];seq=[];spans=[]
    for root,(cn,s,f,cl)in bank.items():
        for j in range(8):
            w=cn if j in (1,3,5) else root
            if rx.search(w)or '青'in w:continue
            for part,eng,zh,label in [('skin','skin','果皮',s),('flesh','flesh','果肉',f)]:
                text=[f'{w}\n{eng.capitalize()} color:',f'{w}\n{zh}颜色：',f'Fruit: {w}\nColor of the {eng}:',f'水果：{w}\n{zh}的颜色是：',f'{w} | {eng} colour:',f'{w}的{zh}一般呈什么颜色？\n答：',f'The {eng} of a {w} is usually',f'{w}\nUsual {eng} color:'][j]
                # Keep the name before the question for a causally fixed prefix.
                if j==6:text=f'{w}: the usual color of the {eng} is'
                x=tk.encode(text);a=text.index(w);ids=[k for k,(lo,hi)in enumerate(x.offsets)if lo<a+len(w) and hi>a]
                assert ids and ids[-1]<len(x.ids)-1
                rows.append(dict(seq=len(rows),name=w,entity=root,slot=part,form=j,label=label,prompt=text,task='color',family=cl,old=root in exposed,seenFamily=cl in fam,fresh=root not in orig,food=cl=='nut'))
                seq.append(x.ids);spans.append(ids)
    assert not set(a['prompt'] for a in prev)&set(a['prompt']for a in rows)
    write(R/'panel.json',dict(model=describe('glm'),rows=rows,spans=spans,seq=seq,power=n_required(.4,.55,.05,.8)))
    print(len(bank),len(rows),max(map(len,seq)),n_required(.4,.55,.05,.8))
    write(R/'seal.json',links([R/'panel.json',R/'protocol.md',previous/'final.json',old/'verified.json']+[src/('p4798_'+n+'.py')for n in ['panel','natural','lock']]))
if __name__=='__main__':build()
