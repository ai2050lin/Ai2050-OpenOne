"""P4432 frozen data factory. Each domain has 4 disjoint triples of card names."""
import sys, json, itertools, collections, shutil, math,random
from pathlib import Path
from tokenizers import Tokenizer
import p4429_prepare as prep
from p4429_prepare import ROOT,HERE,read,file_sha,digest,save,check_write
D=HERE/'result/p4432'
MODELS=dict(glm='glm4-9b-chat-hf',gem='gemma-3-4b-it',q14='Qwen3-14B')
C='红黄绿黑'
# 0-3 discovery, 4-11 confirmation, 12-23 holdout. Each word belongs to exactly one triple.
DOMAINS="""乐器 笛子 钢琴 二胡 古筝 锣鼓 竖琴 风琴 木鱼 琵琶 吉他 小号 唢呐
交通 帆船 轿车 卡车 火车 飞机 轮船 摩托 坦克 马车 单车 游艇 火箭
厨具 饭碗 汤匙 菜刀 筷子 砧板 漏勺 铁锅 铲子 蒸笼 烤箱 餐盘 水壶
服饰 帽子 衬衣 裙子 领带 皮鞋 背心 夹克 手套 风衣 腰带 袜子 围巾
水果 苹果 香蕉 雪梨 桃子 葡萄 荔枝 西瓜 芒果 柠檬 椰子 樱桃 菠萝
鸟类 鹦鹉 麻雀 孔雀 鸵鸟 喜鹊 老鹰 公鸡 燕子 海鸥 企鹅 白鹤 鸳鸯
建筑 城堡 凉亭 高塔 拱桥 寺庙 宫殿 教堂 木屋 宝塔 别墅 灯塔 楼房
工具 锤子 钳子 钢锯 卷尺 扳手 电钻 剪刀 锄头 斧头 铁锹 梯子 凿子
运动 足球 篮球 排球 球拍 球鞋 滑板 跳绳 哑铃 标枪 冰刀 弓箭 拳套
家具 沙发 衣柜 方桌 茶几 书架 摇椅 木床 长凳 鞋柜 餐桌 书桌 躺椅
水生 鲸鱼 海豚 海龟 鲨鱼 海马 海星 鲤鱼 螃蟹 金鱼 章鱼 海豹 水母
文具 铅笔 钢笔 橡皮 尺子 书包 课本 墨水 胶带 圆规 毛笔 画板 笔筒
花卉 玫瑰 百合 牡丹 荷花 菊花 梅花 茉莉 兰花 桃花 杜鹃 桂花 芍药
蔬菜 白菜 萝卜 黄瓜 西红柿 土豆 辣椒 芹菜 南瓜 豆角 菠菜 韭菜 茄子
昆虫 蝴蝶 蜜蜂 蚂蚁 蜻蜓 甲虫 瓢虫 蚊子 蟋蟀 蝗虫 蛾子 苍蝇 螳螂
电器 电视 电扇 空调 冰箱 音箱 电话 鼠标 键盘 相机 手机 电脑 熨斗
地貌 雪山 沙漠 平原 丘陵 海岛 山谷 草原 火山 冰川 瀑布 湖泊 峡谷
玩具 玩偶 积木 风筝 气球 木马 弹珠 皮球 陀螺 拼图 木偶 飞盘 魔方
食物 面包 饼干 蛋糕 面条 饺子 包子 月饼 披萨 汉堡 豆腐 米饭 糖果
树木 松树 杨树 柳树 桦树 橡树 枫树 桃树 杏树 榕树 杉树 柏树 桐树
兽类 大象 老虎 猴子 狮子 熊猫 斑马 骆驼 野牛 袋鼠 兔子 松鼠 狐狸
职业 医生 厨师 教师 司机 画家 演员 士兵 水手 农民 工人 警察 护士
物品 镜子 牙刷 口罩 毛巾 肥皂 香水 梳子 雨伞 眼镜 皮包 手表 闹钟
天文 太阳 月亮 地球 火星 金星 彗星 水星 木星 土星 星云 流星 银河""".splitlines()
P={'S':(1,0,2),'T':(0,2,1),'U':(2,1,0)}
def perm(program):
    y=[0,1,2]
    for t in program:y=[y[i] for i in P[t]]
    return y
def move(x,prog):return ''.join(x[i] for i in perm(prog))
def domain(g):return 'disc' if g<4 else 'confirm' if g<12 else 'lock'
def facts():
    rng=random.Random(4432)
    for g,line in enumerate(DOMAINS):
        name,*items=line.split()
        assert len(items)==12
        colors=[''.join(x) for x in itertools.permutations(C,3)]
        rng.shuffle(colors)
        for j in range(4):
            # Counterbalance the physical order of the mentions independently of labels and colour assignment.
            order=list(itertools.permutations(range(3)));rng.shuffle(order)
            for o,ix in enumerate(order):
                yield dict(g=g,j=j,trial=o,group=name,split=domain(g),names=items[3*j:3*j+3],order=list(ix),
                   init=colors[j*6+o],family_id=f'd{g:02}c{j}v{o}')
def desc(f,x,sep='，',names=None):
    names=f['names'] if names is None else names
    return sep.join('「'+names[k]+'」是「'+x[k]+'」色' for k in f['order'])+'。'
def first(f):
    return '三张图卡的底色如下。'+desc(f,f['init'])
def cmd(f,t):
    i,j=[k for k in range(3) if P[t][k]!=k]
    return '交换「'+f['names'][i]+'」和「'+f['names'][j]+'」两张卡的底色。'
def commands(f,pr):
    return ['第'+str('一二三'[i])+'步，'+cmd(f,t) for i,t in enumerate(pr)]
def question(f,r):
    return '现在「'+f['names'][r]+'」这张卡的底色是「'
def requested(f,k,pr,ctx,base,prefix):
    for r in range(3):
        yield {**f,'case_id':f['family_id']+'-'+k+str(r),'key':k,'program':pr,'role':r,'base':base,'prefix':prefix,
           'context':ctx,'text':ctx+question(f,r),'answer':move(f['init'],pr)[r]}
def plain(f):
    base=first(f)
    for prog in ['','S','T','U','ST','TS','SS','TT','STS','TST','SU','US']:
        stages=commands(f,prog)
        yield from requested(f,prog or 'I',prog,base+''.join(stages),base,base+''.join(stages[:1]))
def tokenize(tok,rows,marker=False):
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    assert all(len(enc(c))==1 for c in C+'空')
    ids=[enc(c)[0] for c in C]
    seen={}
    for r in rows:
        def end(text):
            if text not in seen:seen[text]=enc(text)
            pre=seen[text]
            assert allid[:len(pre)]==pre,text
            return len(pre)-1
        v=tok.encode(r['text'],add_special_tokens=False);allid=v.ids
        assert tok.decode(allid)==r['text']
        assert all(tok.decode(allid+[ci])==r['text']+c for ci,c in zip(ids,C))
        p0,p1,p2=end(r['base']),end(r['prefix']),end(r['context'])
        # Locate exact spans, never use the first occurrence of a colour in a word.
        def colors(txt,offset=0):
            import re
            spans=[offset+m.start(1) for m in re.finditer('是「(['+C+'空])」色',txt)]
            assert len(spans)==3,txt
            ret=[0]*3
            for j,x in zip(r['order'],spans):
                z=next(k for k,pair in enumerate(v.offsets) if pair==(x,x+1))
                assert allid[z]==enc(r['text'][x])[0]
                ret[j]=z
            return ret
        pos=colors(r['base'])
        if marker:
            r['midpos']=colors(r['note'],len(r['prefix']))
        assert p0<=p1<=p2<len(allid)-1
        r.update(ids=allid,pos=pos+[p0,p1,p2,len(allid)-1])
        if tok.token_to_id('<bos>')==2:
            r['ids']=[2]+allid
            r['pos']=[v+1 for v in r['pos']]
            if marker:r['midpos']=[v+1 for v in r['midpos']]
    return ids
def getsource(tag):
    index=read(D/(tag+'.parent.json'))
    root=D.parent/'routine-work'/index['name']
    rc=read(root/'server-receipt.json')
    assert rc['readback_verified'] and rc['archive_state']=='server_verified' and read(root/'protocol.json')==read(D/(tag+'.plan.json'))
    for name in ['conclusion.json','case_results.jsonl','questions.json']:
        assert file_sha(root/name)==next(a['sha256'] for a in rc['artifacts'] if a['name']==name)
    conclusion=read(root/'conclusion.json')
    assert conclusion['anchor_pass']
    return root,rc['run_id'],conclusion
def freeze(code,stage,rev='1'):
    check_write(D,3*2**30)
    model=MODELS[code];snap=D/(model+'.json')
    if code=='gem':
        if not snap.exists():
            root=ROOT/'models/hf'/model
            hashes={p.name:file_sha(p) for p in sorted(root.iterdir()) if p.suffix in ('.json','.model','.safetensors')}
            save(snap,dict(model=model,hashes=hashes,model_snapshot=digest(hashes),tokenizer_sha256=hashes['tokenizer.json']))
    else:
        if not snap.exists():shutil.copyfile(HERE/'result/p4431'/(model+'.json'),snap)
        assert file_sha(snap)==file_sha(HERE/'result/p4431'/(model+'.json'))
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    tag=code+'_'+stage+rev
    cfg=dict(seed=4432,stage=stage,colors=C,budget='One RTX 5080, native BF16, serial. Conservative phase ceiling 3h. No training.')
    deps=[file_sha(Path(__file__))]
    if stage in ('cal','plain'):
        cases=[r for f in facts() if (f['g']<4)==(stage=='cal') for r in plain(f)]
        cfg['color_ids']=tokenize(tok,cases)
        title='三张图卡的单步、换序与三步组合'
        script='p4432_plain.py'
        crit=('Unique top of four, joint over three roles and both ST/TS orders. Discovery I,S,T each >=.80 else diagnostics. '
             'QK: freeze best head per model on discovery S/T only by log attention target advantage over remaining roles; also identity head. '
             'Test routing versus actual winner and intended source. Compare fixed learned single-step transition with identity, last and prior. '
             'No new claim unless confirmation and untouched-domain margins both pass. BF16 trie vs 48 standard prefixes: max error <=.75, final raw norm error <.03, top agreement >=.95.')
        exposure='First four discovery domains, new triples. Raw nouns can occur in earlier work.'
        if stage=='plain':
            _,sid,res=getsource(code+'_cal1')
            cfg.update(source=sid,frozen=res['frozen'])
            exposure='Remaining 8 confirmation and 12 held out domains, no selector refit.'
        principle='三个不同图案与底色，轮换初态与物理顺序。共同前缀上计算三种提问，在自然前向观察每层每头的来源选择。'
        hypothesis='由单步确定的来源选择及有序合成能预测未见顺序的内部读取与实际输出。'
        boundary='All queries: final raw residual, per-head attention at query to the three colours. Complete layer anchor rows.'
    else:
        import p4432_more as more
        deps.append(file_sha(HERE/'p4432_more.py'))
        cases,title,script,crit,exposure,principle,hypothesis,boundary=more.spec(code,stage,cfg,tok)
    assert len({r['case_id'] for r in cases})==len(cases)
    cfg['criteria']=crit
    prep.OUT=D
    q=dict(snapshot=read(snap),cases=cases,design=cfg)
    print('prepared',tag,len(cases),max(len(r['ids']) for r in cases))
    prep.prepare(tag,script,model,q,[],'P4432 '+title+' '+stage+' '+model,principle,hypothesis,
       '命令重复、文本长度、中间颜色泄漏、词面匹配、最近来源、静态抄写、稀疏候选遗漏。',crit,
       'card-state-composition-v1',4432,dict(layers=list(range(35 if code=='gem' else 41)),readouts=['prefix','query_end'],
       boundary=boundary),exposure,'CUDA BF16 causal SDPA',dependencies=deps)
if __name__=='__main__':freeze(*sys.argv[1:])
