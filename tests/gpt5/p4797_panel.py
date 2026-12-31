"""Direct factual queries. Work labels, not botanical ground truth."""
from p4796_brief import *
import csv,collections,json
prior=P/'p4796';R=P/'p4797';atlas=ROOT/'research/gpt5/native_atlas/p4797'
from p4793_stats import save,paired
fit='pineapple avocado cherry orange lime tangerine apricot lemon strawberry grapefruit tomato cucumber pumpkin zucchini carrot persimmon'.split()
extra="""yellow pitaya|黄皮火龙果|yellow white
purple passion fruit|紫果西番莲|purple yellow
black sapote|黑柿|green brown
yangmei|杨梅|red red
jabuticaba|嘉宝果|purple white
akee|阿基果|red yellow
marang|马朗果|green white
ambarella|金苹果|green yellow
santol|山陀儿|yellow white
rose apple|蒲桃|yellow white
Hami melon|哈密瓜|yellow orange
Galia melon|伽倻蜜瓜|yellow green
Crenshaw melon|克伦肖甜瓜|yellow orange
Santa Claus melon|圣诞瓜|green white
kiwifruit|奇异果|brown green
Fuji apple|富士苹果|red white
Gala apple|嘎啦苹果|red white
Pink Lady apple|粉红佳人苹果|pink white
Honeycrisp apple|蜜脆苹果|red white
Red Delicious apple|红蛇果|red white
Golden Delicious apple|金冠苹果|yellow white
Bosc pear|博斯克梨|brown white
Conference pear|康弗伦斯梨|green white
Nashi pear|砂梨|brown white
blood orange|血橙|orange red
Cara Cara orange|卡拉卡拉橙|orange pink
Kabocha squash|贝贝南瓜|green orange
taro|芋头|brown white"""
syn={'kiwi':'奇异果','pineapple':'凤梨','avocado':'牛油果','passion fruit':'西番莲','longan':'桂圆','pomegranate':'安石榴','guava':'芭乐','plantain':'芭蕉','lychee':'litchi','dragon fruit':'pitaya','sugar apple':'释迦果','sapodilla':'chikoo','wax apple':'洋蒲桃','mangosteen':'山竹果','mandarin orange':'蜜橘','star fruit':'carambola','potato':'土豆','soursop':'graviola','rambutan':'毛荔枝','coconut':'椰子果','watermelon':'water melon','banana':'banana fruit','eggplant':'aubergine'}
zh={'红':'red','橙':'orange','橘':'orange','黄':'yellow','绿':'green','青色':'green','白':'white','棕':'brown','褐':'brown','黑':'black','紫':'purple','蓝':'blue','灰':'gray','粉':'pink'}
rx=re.compile('青色|[红橙橘黄绿白棕褐黑紫蓝灰粉]|'+r'\b(?:'+'|'.join(palette)+r'|grey)\b',re.I)
def parse(s,stop):
    ms=list(rx.finditer(s));vs=list(dict.fromkeys(zh.get(m[0],m[0].lower().replace('grey','gray'))for m in ms))
    if stop=='limit':return vs,-1,'limit'
    if not ms:return vs,-1,'missing'
    if len(vs)!=1 or re.search(r'\b(not|varies|depends?|or|sometimes|various)\b|或者|不一定|并非|不是|可能|也有|取决',s,re.I):return vs,-1,'unclear'
    if ms[0].start()>8 or re.search('[果瓜蕉梨桃子皮肉]',s[:ms[0].start()]):return vs,-1,'late'
    return vs,ms[0].start(),'single'
def findstep(x,tk):
    vs,offset,state=parse(x['text'],x['stop']);x.update(colors=vs,state=state)
    if offset<0:return -1
    return next((j for j in range(min(len(x['tokens']),7))if len(tk.decode(x['tokens'][:j+1]))>offset),-1)
def verified(stage):
    for k,v in read(R/stage/'done.json').items():assert sha(R/stage/k)==v
    return read(R/stage/'outputs.json')
def build():
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rows=[];seq=[];spans=[]
    for line in (names+'\n'+extra).splitlines():
        root,cn,values,*_=line.split('|');skin,flesh=values.split()
        if root in ('kiwifruit','cantaloupe','yuzu')or (root not in fit and ('-'in values or skin==flesh)):continue
        for alias,w in enumerate([root,cn,syn.get(root)]):
            if not w:continue
            for j in range(4):
                for slot,(part,word,color) in enumerate([('skin','果皮',skin),('flesh','果肉',flesh)]):
                    text=[f'{w}的{word}通常是什么颜色的？\n答：',f'物品：{w}\n{word}的常见颜色：',f'{w}\nTypical {part} color:',f'Consider the {w}. What is the usual color of its {part}?\nAnswer:'][j]
                    idx=text.index(w);q=tok.encode(text)
                    ids=[i for i,(lo,hi)in enumerate(q.offsets)if lo<idx+len(w)and hi>idx]
                    assert ids and ids[-1]<len(q.ids)-1
                    rows.append(dict(seq=len(rows),name=w,entity=root,alias=alias,slot=part,form=j,label=color,task='color',prompt=text,fit=root in fit,
                        food=root in ('eggplant','potato','sweet potato','Kabocha squash','taro')or root in fit,echo=bool(rx.search(w))or '青'in w,added=line in extra))
                    seq.append(q.ids);spans.append(ids)
    print(len(rows),len(set(x['entity']for x in rows)),max(map(len,seq)),flush=True)
    write(R/'panel.json',dict(rows=rows,seq=seq,spans=spans,model=describe('glm'),power=dict(need=n_required(.2,.30,.05,.8),alpha=.05,power=.8)))
    write(R/'seal.json',links([src/('p4797_'+n+'.py')for n in ('panel','natural')]+[R/'panel.json',R/'protocol.md',prior/'final.json',old/'verified.json']))
if __name__=='__main__':build()
