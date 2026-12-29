"""Offline atlas with per-model reference data and scope-specific verdicts."""
from p4753_panel import *
def fmt(x):return '无'if x is None else ' / '.join(f'{v:.4g}' for v in x)
def interval(v):return f'{v[0]:.4g} [{v[1]:.4g}, {v[2]:.4g}]'
attr=['颜色','形状','质地','类别','新词义','四属性平均']
def report():
    audit=read(R/'audit.json')
    edges=read(R/'relations.json')
    out=['# P4753 · 三模型条件化功能图谱','![路径对照](paths.png)',
         '## 一组词，两种读法','48 个新关联词各有两套提示，提示在词前或词后，每次两义都须赢得对应候选比较。旧词单列。省略物名后语序合并，同一条提示会重复计分。区间按词或类重抽 2,000 次，仅探索。等长指物名段词元数与两错词及 it 一致。净集为事后等长且去 P4752 所有旧表名。真独胜要求两错词、it、省略都未能两义全中。',
         '|模型|集合|组数|真名|错A|错B|it|只提示|真对且省略失败|真独胜|真减两错均值，logit|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    summary={}
    for k in MODELS:
        a=read(R/(k+'_effects.json'))
        for name,key0 in zip(['新','等长','净集','旧'],['new','matched','posthocClean','old']):
            y=a[key0]
            if y:out.append('|'+k+'|'+name+'|'+'|'.join(map(str,[y['n'],*y['both'],y['qualified'],y['strict'],interval(y['contrast'][0])]))+'|')
    out+=['## 二、类别关系经过哪些位置','每类四词分两组，6 种分法均取四问去属性均值后逐行单位化，池化后算跨组余弦。32×32 关系矩阵取 496 条非对角边，回归去掉两端类别加性项、各模型长度与字符 2/3-gram 关系。相关按 Qwen–GLM、Qwen–Llama、GLM–Llama 排列。差值为同类减异类均值，顺序 Qwen、GLM、Llama。去偏和对照只作描述，边非独立。mass 为逐头名、提示、末位注意份额，norm 为名、提示、全头内容范数。product 0–4 对应后文前五个条件。','|读出|原始相关|扣除后|类内优势|','|---|---|---|---|']
    for key0,v in edges.items():out.append(f"|{key0}|{fmt(v['raw'])}|{fmt(v['adjust'])}|{fmt(v['gap'])}|")
    for k in MODELS:
        a=read(R/(k+'_effects.json'));doc=read(R/(k+'.json'));p=read(R/(k+'_paths.json'));g=doc['groups']
        out+=['## '+k+' · 路径与功能','末位 B%d 的四头 %s。逐头物名注意份额在四问间的相对差与上轮发现集相关 %.3f。下游 B%d 的 S 为多表交集候选，U 为仅出现于一表的候选，均按原排名取八个。最后一行固定用跨属性汇总名单，不按词义重选。'%(g['block'],g['heads'],p['profile'],doc['model']['blocks']-4),
              '|任务|物名 / 提示份额|双断后 S / U 的相对激活变化|共享单元|独有单元|','|---|---|---|---|---|']
        for i,q in enumerate(tasks):
            v=p['groups'][q]
            out.append(f"|{attr[i]}|{fmt(v['mass'])}|{fmt([v['S']['change'][2],v['U']['change'][2]])}|{g['S'][i]}|{g['U'][i]}|")
        out+=['激活变化用组内逐题均方根差的均值除原始组均方根。下表均为 KL 差值，正值表示方向符合预期。S/U 与各自等幅活跃对照比较，替代表达与双删及错配都比较。断路救援用原句末位真激活恢复。候选通过要求相应区间下界均大于零，不推断路径唯一。','|任务|S−对照|U−对照|双删−异述恢复|错配−异述恢复|双断−原值回填|通过|','|---|---|---|---|---|---|---|']
        for q,t in zip(tasks+['all'],attr):
            v=a['kl'][q];out.append('|'+t+'|'+'|'.join(interval(v[u])for u in ['shared','unique','bothMinusRestore','wrongMinusRestore','routeFix'])+'|'+(', '.join(v['pass']) or '无')+'|')
        out+=['### 各干预的读数','KL 为原分布到该分布，全词表自然对数。分差为新词义正确关联词减另一词，仅作关联选择。资格列仅取真对而无物名失败的组，按行为筛选，不能作为独立复现。','|干预|四属性 KL|新词义 KL|有向分差|两义都赢 /192|资格组分差|','|---|---:|---:|---:|---:|---:|']
        for j,name in enumerate(ARMS):
            out.append('|'+name+'|'+'|'.join(f'{x:.6g}'for x in [a['kl']['all']['kl'][j],a['kl']['sense']['kl'][j],a['loss']['all'][j],a['loss']['both'][j],a['loss']['onlyQualified'][j]])+'|')
        out+=['### 逐词反例','|词|四组双中次数，真 / 错A / 错B / it / 省略|真减错分差|','|---|---|---:|']
        for r in a['words']:out.append(f"|{r['word']}|{fmt(r['both'])}|{r['ownMinusFoil']:.3f}|")
        summary[k]=dict(natural=a['new'],functional={q:v['pass']for q,v in a['kl'].items()},effects=a['loss'],profile=p['profile'],audit=audit[k])
    out+=['## 回查','每模型的 json 给出原生索引和词元边界，rows.json 给出表单和提示。*_effects.json 含区间、语序、行为和逐词结果，*_paths.json 含逐群响应与跨提示方向，*_edges.npz 包含完整类别矩阵。输出仅下一步，不代表完整生成。具体干预和限制见 [研究记录](README.md)。']
    post=read(R/'posthoc.json')
    out+=['## 事后核查 · 语序与失败样本','比较提示在前减提示在后。前一项是原词相对两错词的优势变化，后一项是同时移除物名和提示写入后的候选分差损失变化。调换语序也改变了最近词的位置。','|模型|原词优势差|双断损失差|质地回填恶化 / 128|质地双删、只填共享、只填独有、双填 KL|','|---|---|---|---|']
    for k,m in post['models'].items():
        q=m['texture']
        out.append(f"|{k}|{interval(m['orderTrueMinusFoil'])}|{interval(m['orderRouteLoss'])}|{q['worse']}|{fmt(q['singleKL'])}|")
    out+=['### 三模型共同资格组','以下按自然答案筛选，只供回查，不能独立确认。每个行号及后一行是一组。',' | 行号 | 目标词 | 提示 A | 提示 B |','|---|---|---|---|']
    rows=read(R/'rows.json')
    for i in post['qualified']:
        out.append(f"|{i}|{rows[i]['w']}|{rows[i]['rel']}|{rows[i+1]['rel']}|")
    (R/'atlas.md').write_text('\n'.join(out)+'\n',encoding='utf8')
    write(R/'conclusion.json',dict(phase=4753,status='local_exploratory',models=summary,geometry=edges,scope='Next-token cue association and distributional causal tests. No unique semantic pathway or universal law established.'))
if __name__=='__main__':report()
