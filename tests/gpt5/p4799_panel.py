"""P4799 GLM direct factual probes. No answer text or reasoning task."""
from p4798_freeze import *
parent=R;R=P/'p4799';atlas=ROOT/'research/gpt5/native_atlas/p4799'
def checked(stage):
    for k,h in read(R/stage/'done.json').items():assert sha(R/stage/k)==h,k
    return read(R/stage/'outputs.json')
def eligible(r):
    return valid(r)and re.fullmatch(r'(?:[a-zA-Z]+|[\u4e00-\u9fff]{1,3})[.。]?',r['text'].strip())is not None
new="""Mutsu apple|陆奥苹果|green white|apple
Jazz apple|爵士苹果|red white|apple
Envy apple|爱妃苹果|red white|apple
Pacific Rose apple|太平玫瑰苹果|red white|apple
Idared apple|艾达苹果|red white|apple
Jonathan apple|乔纳森苹果|red white|apple
Forelle pear|福莱尔梨|yellow white|pear
Seckel pear|塞克尔梨|green white|pear
Korla pear|库尔勒香梨|green white|pear
Asian sand pear|砂梨|brown white|pear
Alphonso mango|阿方索芒果|yellow orange|mango
Tommy Atkins mango|汤米芒果|red orange|mango
Haden mango|海顿芒果|red yellow|mango
Nam Dok Mai mango|水仙芒|yellow yellow|mango
D'Anjou pear|安茹梨|green white|pear
Kyoho grape|巨峰葡萄|purple green|grape
Concord grape|康科德葡萄|purple green|grape
Muscat grape|麝香葡萄|green green|grape
Shine Muscat|阳光玫瑰葡萄|green green|grape
Bing cherry|宾莹樱桃|red red|cherry
Rainier cherry|雷尼尔樱桃|yellow yellow|cherry
Moro blood orange|莫罗血橙|orange red|orange
Santa Rosa plum|圣罗莎李|red yellow|plum
Victoria plum|维多利亚李|red yellow|plum
Reine Claude plum|雷奈克劳德李|green green|plum
Donut peach|蟠桃|pink white|peach
flat peach|扁桃子|pink white|peach
Gac fruit|木鳖果|red orange|gac
tamarillo fruit|树番茄果|red orange|tamarillo
langsat fruit|兰撒果实|yellow white|langsat
star gooseberry|酸豆果|yellow yellow|gooseberry
pomelo fruit|柚|yellow white|pomelo
longkong|龙贡果|yellow white|langsat
bergamot|佛手柑|yellow green|bergamot
finger lime|手指柠檬|green pink|lime
sugar melon|香瓜|yellow white|melon
piel de sapo melon|蛤蟆皮甜瓜|green white|melon
Charentais melon|夏朗德甜瓜|green orange|melon
Korean melon|韩国香瓜|yellow white|melon
Japanese pumpkin|日本南瓜|green orange|squash
wax gourd|冬瓜|green white|winter melon
loofah|丝瓜|green white|ridge gourd
calabash|瓠瓜|green white|bottle gourd
banana melon|香蕉甜瓜|yellow orange|melon
water apple|水蒲桃|red white|wax apple
Malay apple|马来蒲桃|red white|wax apple
starfruit|阳桃|yellow yellow|star fruit
pitahaya|火龙果|pink white|dragon fruit
litchi|荔枝|red white|lychee
kiwifruit|奇异果|brown green|kiwi
cocoanut|椰子|brown white|coconut
persian lime|波斯酸柠|green green|lime
Japanese persimmon|日本柿子|orange orange|persimmon"""
def build():
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not(R/'seal.json').exists()
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    p=read(parent/'panel.json');prev=read(parent/'test.json')
    rows=[];seq=[];spans=[];seen=set()
    def add(r,text,form,split):
        if text in seen:return
        seen.add(text);w=r['name']
        enc=tk.encode(text);ix=text.index(w)
        ids=[k for k,(l,h) in enumerate(enc.offsets)if h>ix and l<ix+len(w)]
        assert ids and ids[-1]<len(enc.ids)-1
        rows.append(dict(seq=len(rows),name=w,entity=r['entity'],family=r['family'],prompt=text,form=form,slot=r['slot'],label=r['label'],split=split))
        seq.append(enc.ids);spans.append(ids)
    for i in prev['pairs']:
        for u in (i,i+1):
            x=p['rows'][u];add(x,x['prompt'],x['form'],'discovery')
    assert len(rows)==172
    bank=[(r['name'],r['entity'],r['family'],r['label'],p['rows'][i+1]['label'],'rewrite')for i,r in enumerate(p['rows'])if r['form']in (0,1)and r['slot']=='skin'and not r['food']]
    for line in new.splitlines():
        root,word,vals,fam=line.split('|')
        for v in (root,word):bank.append((v,root,fam,*vals.split(),'added'))
    hist={r['prompt']for f in [p,read(parent/'more.json'),read(previous/'panel.json')]for r in f['rows']}
    for name,entity,family,s,f,split in bank:
        if rx.search(name)or re.search('blue|black|white|yellow|green|purple|orange|pink|brown|青',name,re.I):continue
        cn=bool(re.search('[\u4e00-\u9fff]',name))
        for form in range(4):
            for part,token,zh,label in [('skin','skin','果皮',s),('flesh','flesh','果肉',f)]:
                text=[f'名称：{name}\n{zh}的常见颜色：',f'{name}\n{zh}色：',f'水果名称：{name}\n{zh}颜色：',f'品种：{name}\n{zh}一般为：'][form]if cn else [f'Fruit name: {name}\nColor of the {token}:',f'{name}\nTypical color of {token}:',f'Fruit: {name}\n{token.capitalize()} colour (usual):',f'{name}\n{token.capitalize()} color (usual):'][form]
                assert text not in hist,text
                add(dict(name=name,entity=entity,family=family,slot=part,label=label),text,form+10+4*int(cn),split)
    assert all(a['slot']=='skin'and y['slot']=='flesh'and a['name']==y['name']for a,y in zip(rows[::2],rows[1::2]))
    doc=dict(seq=seq,spans=spans,rows=rows,model=describe('glm'),groups=prev['groups'],need=n_required(.25,.35,.05,.8))
    print(len(rows),collections.Counter(a['split'] for a in rows),max(map(len,seq)),len(set(a['entity']for a in rows)))
    if 'seal'in sys.argv:
        write(R/'panel.json',doc)
        write(R/'seal.json',links([src/('p4799_'+k+'.py') for k in ['panel','natural']]+[R/'panel.json',R/'protocol.md',parent/'final.json',old/'verified.json']))
if __name__=='__main__':build()
