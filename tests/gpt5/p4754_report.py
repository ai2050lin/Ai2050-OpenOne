"""Offline local research tables. Generate after audit and diagnostics."""
from p4754_score import *
def vec(a):return ' / '.join(f'{x:.4g}'for x in a)if a is not None else '无'
def iv(x):return f'{x[0]:.5g} [{x[1]:.4g}, {x[2]:.4g}]'
def report():
    extra=read(R/'additional.json');audit=read(R/'audit.json');edges=read(R/'relations.json')
    scores={k:read(R/(k+'_score.json'))for k in MODELS}
    lines=['# P4754 · 提示、身份与深层功能','![实验结果](paths.png)','',
        '三个模型按 Qwen3-14B、GLM-4-9B、Llama-3.1-8B 排列。区间为对 32 个类别或提示对整群重抽 2000 次的 95% 探索区间。强制候选和自由首选分开。','',
        '## 同提示换词，同词换角色','每个提示对配两个目标词。保持词汇集合，把 Use 和 Ignore 标签互换，正确关联词随之反转。双中要求同一词、同一提示顺序和距离下，两角色均获正分。四格全中要求两个词各自的两种角色都从四个关联词里选对。it 占位的两种候选比较共用同一次前向。','',
        '|模型|两选正确 /512|双中 /256|it 双中 /256|仅真词双中|仅 it 双中|同角色两物均对 /256|四选正确 /512|四格全中 /128|自由首词 /512|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,s in scores.items():
        q=s['role']
        lines.append('|'+k+'|'+'|'.join(str(q[a])for a in ['correct','both','it','exclusive','reverse','bothObjects','four','bothAll','free'])+'|')
    lines+=['','## 同物体群的关系矩阵','32 类各 4 个新词，以每类任意两词作参照、另两词比较，六种分法平均。各属性减全样本该属性均值后单位化，跨物体求余弦。496 条非对角边扣除两端类加性项、字符 2/3-gram 与分词长度。类内优势为对角减非对角均值。这里的中心化仅用于事后观察。层位与度量不同，不能直接解释为信息先损失再恢复。','',
            '|测量位置|原始相关 QG / QL / GL|扣除后 QG / QL / GL|类内优势 Q / G / L|','|---|---|---|---|']
    for h,v in edges.items():lines.append(f"|{h}|{vec(v['raw'])}|{vec(v['adjust'])}|{vec(v['gap'])}|")
    lines+=['','mass、norm 为所选层全头注意份额和内容范数。product0–5 是下表前六个状态对应的倒四层原生乘积。']
    reconstruction=read(R/'interaction.json')
    lines+=['','## 事后核对 · 质地写入中的乘积','用 U 供体与本体的原生投影范数比 r，比较直接相加与 Δ幅度 + r × Δ方向 对同时替换的重建。报告 119 个已存、逐行去均值的 logit 变化的相对平方误差。它使用真实供体及两次干预读数，不能计成从输入提前预测。','',
         '|模型|新物体直接相加|新物体含比例|旧物体直接相加|旧物体含比例|','|---|---:|---:|---:|---:|']
    for k,m in reconstruction.items():
        lines.append('|'+k+'|'+'|'.join(f"{x:.4%}"for j in ['new','bridge']for x in m[j]['errorFraction'][1:])+'|')
    for k,a in scores.items():
        q=a['role'];p=read(R/(k+'_layers.json'));g=read(R/(k+'.json'))['groups']
        lines+=['','## '+k+' · B'+str(g['block'])+'，头 '+str(g['heads']),
         '### 选择分差','近和远指整段提示离末位的距离。前、后指有效提示在两条提示中的次序。身份项是有效关联减另一物体同提示关联。','',
         '|指标|近前 / 近后|远前 / 远后|总均值|远减近|后减前|','|---|---|---|---|---|---|']
        for key in ['margin','omitted','delta','identity']:
            w=q[key];lines.append(f"|{dict(margin='真词',omitted='it 占位',delta='真词减 it',identity='身份')[key]}|{vec(w['cells'][0])}|{vec(w['cells'][1])}|{iv(w['overall'])}|{iv(w['farMinusNear'])}|{iv(w['lateMinusEarly'])}|")
        lines+=['','### 所选头读取','|物名份额|有效提示|忽略提示|有效减忽略|后出现减先出现|','|---|---|---|---|---|','|'+'|'.join(iv(x)for x in p['pooled'].values())+'|',
             '','以下为删去该处 V 写入带来的正确关联分差损失，正为损伤。','',
             '|物名|有效提示|忽略提示|联合|有效超忽略|联合超等幅|','|---|---|---|---|---|---|','|'+'|'.join(iv(q['signed'][v])for v in ['term','use','ignore','joint','useOverIgnore','aboveCtrl'])+'|',
             '','### 预测和回填','四属性各 128 题。bridge 是旧物体质地，仅复查。sense 按整对提示交叉拟合，两选关联不代表实际生成。预测质量为相对训练均值的平方误差降幅。末列要求 hs14 激活误差低于均值，同时 KL 低于双删、均值、错位，仅验收分布。','',
             '|任务|嵌入 / hs8 / hs14 降幅 %|均值 KL 减 hs14|错位 KL 减 hs14|分布门|','|---|---|---|---|---|']
        for name,v in a['tests'].items():
            lines.append(f"|{name}|{vec(np.array(v['relative'][1:4])*100)}|{iv(v['diff']['meanMinusPred'])}|{iv(v['diff']['shuffleMinusPred'])}|{'过'if v['passPred']else'未过'}|")
        lines+=['','### 末位角色变化跨顺序能否对齐','对固定词和两提示，取第一义有效减第二义有效的向量，扣除各顺序、距离的全体均值。比较换序与换距离后的同向性。仅作几何读出。','',
            '|位置|换序余弦|换距离余弦|同提示换物体余弦|','|---|---|---|---|']
        for key in ['last8','last14','lastroute','lastdeep','product0','product4','lastend']:
            row=p['stages'][key]
            lines.append('|'+key+'|'+'|'.join(iv(row[x])for x in ['roleAcrossOrder','roleAcrossDistance','roleAcrossObject'])+'|')
        e=extra[k]
        lines+=['','事后将新物体误差按每类四词的均值和其余部分拆分。hs14 类间 / 类内降幅为 '+vec(np.array([e['shared']['reduction'][3],e['specific']['reduction'][3]])*100)+' %。错位供体确实同类的 384 题，错位 KL 减自身预测为 '+iv(e['itemSameClassKL'])+'。','',
            '### 各臂完整读数','自然到该臂的 KL 越小，分布越接近。词义后两列用 logit。资格仅汇总真词双中且 it 失败的组，不作独立证据。','',
            '|臂|四属性 KL|新质地 KL|旧质地 KL|词义 KL|词义有向分差|资格组分差|','|---|---:|---:|---:|---:|---:|---:|']
        for j,name in enumerate(ARMS):
            lines.append('|'+name+'|'+'|'.join(f'{v:.6g}'for v in [*[a['tests'][u]['kl'][j]for u in ['all','texture','bridge','sense']],q['means'][j],q['eligible'][j]])+'|')
        lines+=['','wording / frame / both 表示改属性词、改外框、同时改变。词义题依次为换角色、换词、同时换。direction / size 仅交换独有群投影的方向 / 范数。onlyS / onlyU 只换相应组，另组保持自然。routeTrue / routePred 在断路后补自然值 / hs14 预测值。wordU / frameU 是仅换独有群的两项单因素。','',
                '### 质地反例','|材料|方向减幅度|U 换词减换框|方向×幅度余项|双换较删除更差 /128|','|---|---|---|---|---|']
        for key in ['texture','bridge']:
            v=a['tests'][key];lines.append('|'+key+'|'+'|'.join(iv(v['diff'][nm])for nm in ['dirMinusSize','UwordVsFrame','dirSizeInteraction'])+'|'+str(v['worse'])+'|')
    lines+=['','## 复核','[结论与样本](README.md) · [协议](protocol.md) · [材料](rows.json) · [审计](audit.json) · [追加诊断](additional.json)。*_layers.json 给出逐头信息和跨角色关系，*_semantic.npz 给出逐题分差和资格，*_edges.npz 给出关系矩阵。']
    (R/'atlas.md').write_text('\n'.join(lines)+'\n','utf8')
    write(R/'conclusion.json',dict(phase=4754,status='local_exploratory',arms=ARMS,scores=scores,posthoc=extra,relations=edges,audit=audit,
        scope='Local distributional rescue in fixed circuits. Semantic identity, complete definitions and unique mediation unconfirmed.'))
if __name__=='__main__':report()
