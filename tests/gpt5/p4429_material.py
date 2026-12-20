"""Deterministic Mandarin binding pairs for P4429. No model access beyond local tokenization."""
import itertools, sys
from collections import Counter
from p4429_prepare import OUT, ROOT, MODEL, HERE, prepare, save, read, digest, file_sha
from deploy.storage_policy import check_write
from tokenizers import Tokenizer

# Original templates. Distinct entity names; material families grouped by object domain.
GROUPS=[
'西瓜/皮/瓤 苹果/果皮/果肉 桃子/外皮/果肉 橙子/外皮/果肉 葡萄/果皮/果肉 李子/外皮/果肉',
'茶壶/壶身/壶盖 杯子/杯身/杯柄 水瓶/瓶身/瓶盖 饭盒/盒身/盒盖 砂锅/锅身/锅盖 水桶/桶身/提手',
'衬衫/衣领/袖口 外套/衣袖/口袋 裙子/裙腰/裙摆 长裤/裤腰/裤脚 毛衣/领口/袖子 运动鞋/鞋面/鞋底',
'汽车/车身/车顶 卡车/车头/车厢 火车/车头/车厢 自行车/车架/车座 轮船/船身/甲板 飞机/机身/机翼',
'书桌/桌面/桌腿 椅子/椅背/椅面 沙发/靠背/扶手 衣柜/柜门/把手 床/床头/床脚 书架/侧板/隔板',
'钢笔/笔杆/笔帽 书本/封面/封底 书包/背带/拉链 文件夹/封皮/夹子 剪刀/手柄/刀片 笔袋/袋身/拉链',
'房子/屋顶/外墙 大门/门板/门框 窗户/窗框/玻璃 灯塔/塔身/塔顶 凉亭/亭顶/柱子 雨伞/伞面/伞柄',
'玩具熊/耳朵/肚子 布娃娃/头发/眼睛 风筝/翅膀/尾巴 玩具猫/尾巴/耳朵 机器人/头部/手臂 积木塔/底座/顶层']
COLORS='红黄绿黑'
FRAMES=[
    '{e}的{p}是{x}的，{q}是{y}的。',
    '图中的{e}有两个标记，{p}涂成了{x}色，{q}涂成了{y}色。',
    '记录这件物品的配色。{e}的{p}为{x}色，{q}为{y}色。',
    '画里的{e}，{p}用了{x}色，{q}用了{y}色。',
    '看这张{e}的照片。先看{p}，颜色是{x}色。再看{q}，颜色是{y}色。',
    '这是{e}的配色单。{p}对应{x}色；{q}对应{y}色。']
ENDS=['{part}是','{part}的颜色是','其中{part}的颜色是','提问，{part}是什么颜色？答：',
      '根据照片，{part}的颜色是','按配色单，{part}为']
PAIRS=list(itertools.combinations(COLORS,2))
def rows():
    for g,group in enumerate(GROUPS):
        for i,desc in enumerate(group.split()):
            e,p,q=desc.split('/')
            assert p!=q
            for f,k,swap,order in itertools.product(range(6),range(6),range(2),range(2)):
                a,b=PAIRS[k][::1-2*swap]
                x,y=(b,a) if order else (a,b)
                u,v=(q,p) if order else (p,q)
                text=FRAMES[f].format(e=e,p=u,q=v,x='「'+x+'」',y='「'+y+'」')
                assert text.count(x)==text.count(y)==1
                # Crossed split. Family members differing only in order/assignment never cross splits.
                entity='discover' if g<4 and i<4 else 'confirm' if g<6 else 'lock'
                split=entity if f<4 and k<4 else 'frame' if entity=='discover' and k<4 else 'combo' if entity=='discover' and f<4 else 'cross'
                pilot=g<4 and i==0 and f<2 and k in (0,1)
                # The same edit instruction is used on both queries. The new colour is absent.
                new=[c for c in COLORS if c not in (x,y)][(g+i+f+k)%2]
                key=f'{g}{i}-{f}{k}-{swap}{order}'
                for role in (0,1):
                    part=(p,q)[role]
                    yield dict(case_id=key+'-'+str(role),group=g,entity=e,parts=[p,q],frame=f,pair=k,
                               family_id=key[:5],swap=swap,order=order,role=role,context=text,
                               split=split,pilot=pilot,text=text+ENDS[f].format(part=part)+'「',
                               answer=(a,b)[role],other=(b,a)[role],edit=new)
def encode(model,source):
    tok=Tokenizer.from_file(str(ROOT/'models'/'hf'/model/'tokenizer.json'))
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    color_ids=[enc(c)[0] for c in COLORS]
    assert all(len(enc(c))==1 for c in COLORS) and len(set(color_ids))==4
    result=[]
    for r in source:
        t=tok.encode(r['text'],add_special_tokens=False)
        assert tok.decode(t.ids,skip_special_tokens=False)==r['text']
        ctx=r['context']
        pre=enc(ctx)
        assert t.ids[:len(pre)]==pre
        # Score the explicitly tokenized continuation, including cases where joint BPE could merge.
        assert all(tok.decode(t.ids+[c])==r['text']+s for s,c in zip(COLORS,color_ids))
        def end_pos(a):
            char=ctx.index(a)+len(a)-1
            return max(j for j,(s,e) in enumerate(t.offsets) if s<=char<e)
        match=ctx.index(r['answer'])<ctx.index(r['other'])
        colorpos=[j for j in range(len(pre)) if t.ids[j] in color_ids][:2]
        assert len(colorpos)==2
        assert all(t.ids[j] in color_ids for j in colorpos),(ctx,colorpos,t.ids)
        # Store native source order; nothing is selected by the correct answer at inference.
        places=[*sorted(end_pos(p) for p in r['parts']),*colorpos,len(pre)-1,len(t.ids)-1]
        result.append(dict(r,ids=t.ids,positions=places,first=match,ctx_len=len(pre)))
    return result,color_ids

def freeze(model,mode,tag,selection=None):
    cases=list(rows())
    assert len(cases)==13824 and len(set(r['case_id'] for r in cases))==len(cases)
    assert len({(r['family_id'],r['split']) for r in cases})==48*6*6
    counts=Counter(r['split'] for r in cases)
    print('counts',counts,'pilot',sum(r['pilot'] for r in cases))
    path=OUT/'materials.jsonl'
    data=''.join(__import__('json').dumps(r,ensure_ascii=False)+'\n' for r in cases).encode()
    check_write(path,len(data)+2**22)
    if not path.exists():path.write_bytes(data)
    assert path.read_bytes()==data
    if mode=='pilot':
        subset=[r for r in cases if r['pilot']]
    elif mode=='natural':
        subset=[r for r in cases if not r['pilot']]
    elif mode=='mechanism':
        subset=[r for r in cases if r['split'] in ['confirm','lock'] and r['frame']==1 and r['pair'] in (0,1)]
    elif mode=='stress':
        from p4429_stress import stress
        subset=list(stress())
        assert len(subset)==6912 and len({r['case_id'] for r in subset})==len(subset)
        selection=dict(source_sha256=file_sha(HERE/'p4429_stress.py'),
            scope='descriptive only. fixed plain/same/negate/exchange/update/two/relabel/alias/chain, 384 contexts per task. Primary metric paired four-way correctness. Full-vocabulary top1 secondary. Repeated items do not add evidence. No selection or internal attribution.')
    else:raise ValueError(mode)
    subset,ids=encode(model,subset)
    n=read(ROOT/'models'/'hf'/model/'config.json')['num_hidden_layers']
    config=dict(stage=mode,full_grid_sha256=file_sha(path),color_ids=ids,colors=COLORS,
                selection=selection or {},seed=4429,source='project-authored Chinese templates v1',
                rule='paired source swap, counterbalanced query order; no answer in predictor',
                frame_gate='discovery both correct >=0.8 in each primary frame; strict joint by family',
                tests='exchange labels versus reverse order. lexical nearest and constant baselines. all failures retained.',
                precision='BF16 raw text, no added tokens, causal SDPA, explicit single-token continuation',
                cost='1 GPU, 2h40 stop, 16 GiB device, limited per-run scratch')
    q=dict(cases=subset,design=config,snapshot=read(OUT/(model+'.json')))
    s='p4429_gpu.py'
    exposure={'pilot':'Discovery only; exposed earlier object vocabulary, no lockbox.',
              'natural':'One-pass non-pilot material. Confirm/lock separate. Frozen intervention before opening.',
              'mechanism':'Frozen tests. Explicit contrast with matched alternatives. No tuning on results.',
              'stress':'Independent exploratory counterexamples.'}[mode]
    prepare(tag,s,model,q,[],'P4429 '+mode+' 归属交换与语序对照 '+model,
        ('比较显式更新、换色与否定、两物换牌、两步代号和同色对照。共享上下文先于提问。' if mode=='stress' else '同一实体两个部分、相同词袋，分别调换归属和次序。共享上下文先于提问。')+mode,
        '绑定预测随归属交换、对语序稳定。候选路径对目标的影响超过对照，能保住另一属性。',
        '最近色、词形、典型色、位置、全局偏置或非特异破坏。',
        '自然双问均正确率≥0.80，另报四前缀全对与失败。干预需联合优势的实体簇配对95%下界>0、保护损失上界≤5个百分点，未过不得升级。'+str(config['selection']),
        'object-part-color-crossover',4429,dict(layers=list(range(n+1)),readouts=['part1','part2','color1','color2','ctx_end','query_end'] if mode=='pilot' else ['query_end'],
        boundary='post residual; selected native fields on pilot, all other cases normalized output scores'),exposure,
        'CUDA BF16 SDPA',dependencies=[file_sha(HERE/'p4429_material.py')])
if __name__=='__main__':
    freeze(sys.argv[1],sys.argv[2],sys.argv[3],read(OUT/sys.argv[4]) if len(sys.argv)>4 else None)
