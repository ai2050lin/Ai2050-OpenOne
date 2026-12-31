"""Natural discovery independent of vocabulary and output projection rows."""
from p4802_lock import *
prev82=R;R=P/'p4803';atlas=ROOT/'research/gpt5/native_atlas/p4803'
def data(tag):
    for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h,k
    return read(R/tag/'outputs.json')
def discover():
    # Vocabulary-agnostic discovery on fruit and food. All six phrasings, regardless of answers.
    d=read(prev82/'panel.json');b=d['rows']
    ii=[i for i,x in enumerate(b)if x['cat']in ('fruit','food')and x['kind']=='color']
    with np.load(prev82/'base/native.npz')as f:z=f['z'][ii].astype(float)
    a=z.reshape(-1,6,z.shape[1]);fact=[b[i]for i in ii[::6]]
    assert all(b[i]['form']==j%6 and b[i]['name']==fact[j//6]['name']for j,i in enumerate(ii))
    ctr=a-a.mean(0);rms=np.sqrt((z*z).mean(0));std=z.std(0)
    # Two disjoint expression sets. Within fact stability after removal of category x value mean.
    def stats(keys):
        g=collections.defaultdict(list)
        for j,row in enumerate(fact):g[tuple(row[k]for k in keys)].append(j)
        return [x for x in g.values()if len(x)>=3]
    pair=stats(('cat','label'))
    def coherence(x,y):
        return (x*y).sum(0)/np.maximum(1e-12,np.linalg.norm(x,axis=0)*np.linalg.norm(y,axis=0))
    def residual(t):
        return np.concatenate([t[g]-t[g].mean(0)for g in pair])
    left=ctr[:,[0,2,4]].mean(1);right=ctr[:,[1,3,5]].mean(1)
    support=coherence(residual(left),residual(right))
    # Agreement between fruit & food profiles across colors, not between repeats of the same object.
    cats=['fruit','food'];ys=sorted({k['label']for k in fact if k['cat']=='fruit'}&{k['label']for k in fact if k['cat']=='food'})
    def category(cat):
        means=np.stack([ctr[[j for j,k in enumerate(fact)if k['cat']==cat and k['label']==y]].mean((0,1))for y in ys])
        return means-means.mean(0)
    f,g=map(category,cats);content=(f*g).mean(0)/(std**2+1e-10)
    form=a.mean(0).var(0)/(std**2+1e-10)
    # Favor repeatable natural variation; no target token, logit or gradient used.
    v=std/(std+np.median(std));omit=set(d['units'])
    bank={};scores=dict(value=content*v,within=support*v,template=form*v)
    for k,s in scores.items():
        ids=[int(j)for j in np.argsort(-s)if j not in omit][:32]
        bank[k]=ids;omit.update(ids)
    ids=sum(bank.values(),[]);feat=np.log(np.stack([rms,std],1)+1e-9);ctrl=[]
    for q in cdist(feat[ids],feat):
        q[list(omit)]=np.inf;j=int(q.argmin());omit.add(j);ctrl.append(j)
    return dict(units=ids,controls=ctrl,bank=bank,colorsSeen=ys,discovery=ii,score={k:s[ids].tolist()for k,s in scores.items()},model=d['model'],codes=d['codes'])
def panel():
    check_write(P,11<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    d=discover();b=read(prev82/'panel.json')['rows'];hist={x['prompt']for x in b}
    rows=[];seq=[];spans=[]
    def add(kind,cat,name,y,form,prompt,span,origin,lang='en'):
        assert prompt not in hist,prompt
        hist.add(prompt);enc=TokenizerCache.encode(prompt);i=prompt.index(span)
        loc=[j for j,(l,r)in enumerate(enc.offsets)if l<i+len(span)and r>i]
        assert loc and loc[-1]<len(enc.ids)-1
        rows.append(dict(seq=len(rows),kind=kind,cat=cat,name=name,label=y,form=form,prompt=prompt,origin=origin,lang=lang))
        seq.append(enc.ids);spans.append(loc)
    cnrows="""成熟的草莓|成熟的蔓越莓|成熟的树莓|成熟的樱桃|成熟的番茄|成熟的石榴|成熟的香蕉|成熟的柠檬|成熟的菠萝|成熟的榅桲|未成熟的香蕉|莱姆|西瓜的外皮|牛油果的外皮|木瓜的果肉|成熟的柑橘|成熟的杏|椰子的果肉|荔枝的果肉|梨的果肉|成熟的李子|山竹的外皮
食盐|砂糖|牛奶|原味酸奶|小麦粉|米饭|马苏里拉奶酪|黄油|蛋黄|芥末酱|玉米粒|藏红花米饭|番茄酱|番茄膏|辣椒粉|甜菜汁|菠菜|生菜|芹菜|西兰花|欧芹|豌豆|山葵酱|罗勒叶|牛奶巧克力|可可粉|烘焙咖啡豆|酱油|肉桂粉|胡萝卜|切达奶酪|南瓜汤|茄子
北极熊|天鹅|雪鸮|白鲸|冬季的北极狐|羊毛|金丝雀|小鸭|小鸡|北美红雀|瓢虫|煮熟的龙虾|绯红金刚鹦鹉|树蛙|蚱蜢|螳螂|鳄鱼|渡鸦|乌鸦|黑豹|大猩猩|蝙蝠|灰熊|河狸|麻雀|火烈鸟|猪|大象|犀牛|考拉|老虎|金鱼
新雪|海浪的泡沫|积云|棉花|粉笔|大理石|向日葵|水仙花|蒲公英|硫磺|黄金|鲜草|苔藓|祖母绿|玉石|叶绿素|松针|蕨类植物|红宝石|新鲜血液|虞美人|玫瑰|火星|晴朗的白天天空|海洋|蓝宝石|勿忘我|煤炭|木炭|烟灰|黑曜石|薰衣草|紫罗兰|紫水晶|树皮|土壤|木材|泥土
婚纱|实验服|打印纸|高尔夫球|瓷盘|停车标志|消防车|灭火器|伦敦双层巴士|表示停止的交通灯|表示通行的交通灯|美元纸币|台球桌|美国校车|纽约出租车|网球|警告三角牌|汽车轮胎|黑板|燕尾服|沥青|牛仔裤|回收桶|交通锥|篮球|救生衣"""
    bank=[(x['name'],x['cat'],x['label'])for x in b if x['kind']=='color'and x['form']==0 and x['source']=='new']
    ch=cnrows.replace('\n','|').split('|');assert len(bank)==len(ch)
    cats={x['name']:x['label']for x in b if x['kind']=='category'}
    extra="""fruit|red|a ripe goji berry|成熟的枸杞|fruit
fruit|yellow|a ripe starfruit|成熟的杨桃|fruit
fruit|green|the peel of a Granny Smith apple|澳洲青苹果的果皮|fruit
fruit|purple|a ripe mulberry|成熟的桑葚|fruit
fruit|green|a ripe gooseberry|成熟的醋栗|fruit
fruit|brown|a kiwi peel|猕猴桃的外皮|fruit
fruit|yellow|the flesh of a mango|芒果的果肉|fruit
fruit|red|the flesh of a watermelon|西瓜的果肉|fruit
food|white|rice flour|米粉|food
food|white|tofu|豆腐|food
food|white|cream cheese|奶油奶酪|food
food|green|asparagus|芦笋|vegetable
food|green|kale|羽衣甘蓝|vegetable
food|green|a cucumber|黄瓜|vegetable
food|red|a radish|萝卜|vegetable
food|orange|a pumpkin|南瓜|vegetable
food|brown|whole wheat bread|全麦面包|food
food|yellow|a sweetcorn cob|甜玉米棒|vegetable
animal|white|an egret|鹭鸶|bird
animal|white|a dove|鸽子|bird
animal|white|an Arctic hare in winter|冬季的北极兔|mammal
animal|black|a rook|秃鼻乌鸦|bird
animal|black|a chimpanzee|黑猩猩|mammal
animal|black|a killer whale's back|虎鲸的背部|mammal
animal|yellow|a goldfinch|金翅雀|bird
animal|yellow|a giraffe|长颈鹿|mammal
animal|brown|a capybara|水豚|mammal
animal|brown|an otter|水獭|mammal
animal|brown|a bison|野牛|mammal
animal|brown|a deer|鹿|mammal
animal|gray|a hippopotamus|河马|mammal
animal|gray|a dolphin|海豚|mammal
animal|green|an iguana|鬣蜥|reptile
animal|green|a gecko|壁虎|reptile
animal|green|a katydid|螽斯|insect
animal|orange|a monarch butterfly|帝王蝶|insect
animal|red|a cooked crab|煮熟的螃蟹|crustacean
nature|yellow|a buttercup|毛茛花|flower
nature|yellow|a marigold|万寿菊|flower
nature|white|a gardenia|栀子花|flower
nature|white|a lily of the valley|铃兰|flower
nature|white|a jasmine blossom|茉莉花|flower
nature|purple|a lilac blossom|丁香花|flower
nature|green|malachite|孔雀石|mineral
nature|blue|lapis lazuli|青金石|rock
nature|red|cinnabar|朱砂|mineral
nature|red|a garnet|石榴石|mineral
nature|black|anthracite|无烟煤|rock
nature|gray|lead metal|铅|metal
nature|brown|rust|铁锈|oxide
artifact|yellow|a Manila envelope|马尼拉信封|envelope
artifact|yellow|a rubber duck|橡皮鸭|toy
artifact|red|a fire hydrant|消防栓|equipment
artifact|red|a Santa hat|圣诞帽|hat
artifact|green|a dollar note|一美元钞票|currency
artifact|white|a ping pong ball|乒乓球|ball
artifact|white|a chef's hat|厨师帽|hat
artifact|black|a grand piano|三角钢琴|instrument
artifact|orange|a safety vest|安全背心|clothing"""
    oldn=len(bank)
    for line in extra.splitlines():
        cat,y,name,c,cl=line.split('|');bank.append((name,cat,y));ch.append(c)
        if ' of 'not in name and 'peel'not in name and 'back'not in name:cats[name]=cl
    for m,(w,cat,y)in enumerate(bank):
        origin='added'if m>=oldn else 'seen'if cat in ('fruit','food')else 'held'
        for j,t in enumerate(['Item: {}\nTypical color:','Common color of {}:', 'What is the usual color of {}?\nOne-word answer:', 'The color usually associated with {} is']):
            add('color',cat,w,y,j,t.format(w),w,origin)
        if not re.search('[红绿黄蓝白黑橙棕粉紫灰青金褐]',ch[m]):
            for j,t in enumerate(['物品：{}\n常见颜色：','{}通常是什么颜色？\n答案：']):
                add('color',cat,w,y,4+j,t.format(ch[m]),ch[m],origin,'zh')
        if w in cats:
            for j,t in enumerate(['Item: {}\nCategory:', 'Common category of {}:', 'What is the category of {}?\nOne-word answer:', 'By category, {} is a']):
                add('category',cat,w,cats[w],j,t.format(w),w,origin)
    for x in b:
        if x['kind']=='name'and x['form']==0:
            w=x['name']
            for j,t in enumerate(['Fact: {}\nName:', 'What is the name of {}?\nShort answer:', 'Common name of {}:', 'The usual name of {} is the']):
                add('name','name',w,x['label'],j,t.format(w),w,'held')
    d.update(rows=rows,seq=seq,spans=spans,need=n_required(.15,.25,.05,.8))
    print(len(rows),max(map(len,seq)),d['bank'],d['colorsSeen'])
    write(R/'panel.json',d)
    write(R/'seal.json',links([prev82/'final.json',R/'panel.json',R/'protocol.md',src/'p4803_scan.py',src/'p4803_panel.py']))
if __name__=='__main__':panel()
