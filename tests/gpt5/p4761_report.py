from p4761_score import *
import json
def fmt(a):return '无' if a is None else f'{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]'
def table(head,body):return '\n'.join(['| '+' | '.join(map(str,z))+' |'for z in [head,['---']*len(head),*body]])+'\n'
def md(name,z):(R/name).write_text('\n\n'.join(z)+'\n',encoding='utf8')
def report():
    data=read(R/'conclusion.json')['models'];audit=read(R/'audit.json');geometry=read(R/'geometry.json')
    rows0=[json.loads(l)for l in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    z=['# P4761 · 两个阶段怎样利用同一词位','词内两义等权，整词 4000 次配对重采，表内为均值和逐项 95% 区间。除特别标明，单位为 nat。本页为强制候选，不代表自由输出。0/K/V/B 表示保持受损、恢复 K、恢复 V、二者都恢复。']
    for tag,heading in [('new','新词 32'),('old','旧词复核 16')]:
        z.append('## '+heading)
        for k in MODELS:
            r=data[k][tag]['all'];c=r['ci']
            z+=['### '+k+' · 每格相对两期都受损的变化',table(['提示 / 生成','0','K','V','B'],[[a,*[fmt(c[a+b])for b in '0KVB']]for a in '0KVB'])]
        z+=['### 独立恢复与互作',table(['恢复或对照',*MODELS],[[s,*[fmt(data[k][tag]['all']['ci'][s])for k in MODELS]]for s in 'damage gap pI gI phaseI pKavg pVavg gKavg gVavg first_B0 rest_B0 first_0B rest_0B first_BB rest_BB'.split()]),
        'damage 为原样减受损，gap 为原样减两期全恢复。pI 和 gI 是另一期仍受损时当前 K×V 的差分之差，phaseI 是两期全恢复减去两次单独恢复再加受损。avg 为其余三个开关全部八种背景上的平均边际效应。first 只算首片，rest 包括后续所有词片和句点。']
        z+=['### 方向与救援',table(['量',*MODELS],[[s,*[fmt(data[k][tag]['all']['ci'][s])for k in MODELS]]for s in 'h1_syn-foil h4_syn-foil h8_syn-foil h8_same h8_syn h8_foil h8_syn~foil angularCorr same syn foil random syn-foil syn-random same-foil oddContrast remainder slopeBetterZero slopeSign euclidSign signAdv slopeDeltaSign endpointDeltaSign'.split()]),
            'h 层数后的量为同词、近义或错词的场景差与天然两义差的余弦，~ 为近义与错词之间的余弦。angularCorr 是去掉修复轴后两方向的余弦。same、syn、foil、random 均减去受损分差。oddContrast 为两方向各自正负半差之差，remainder 为近义减错词去掉该奇分量的余量。slopeBetterZero 为完整半差平方减外推残差平方。slopeSign、euclidSign 是斜率与同词余向量余弦对完整半差的符号命中率。slopeDeltaSign 为两种表达半差的排序命中率，endpointDeltaSign 为它们正向修复排序的命中率。']
    z+=['## 分层与反例',table(['组','模型','词数','损伤','近义−同类错词','近义−随机','小步外推相对零基线 R²'],[[name,k,r['n'],fmt(r['ci']['damage']),fmt(r['ci']['syn-foil']),fmt(r['ci']['syn-random']),round(r['slope_R0'],3)]for k,v in data.items()for name,r in [('新词',v['new']['all']),('新词两义原样支持',v['new']['qualified']),('新词等词元数（补验）',v['matched']),('旧词',v['old']['all'])]if r]),
        '## 功能角度沿层转换（探索性）','在近义和错词两条干预轴上，组成输出对正负小步的响应矩阵 J（列为方向）。比较 JᵀJ 除以迹后的形状和全幅对应矩阵。E_gain 为输入欧氏基线到全幅的平方 Frobenius 误差减小步到全幅的误差。word 和 last 是词末和提示末位，phrase 为两组强制释义逐片 log p，trim 去掉共同首片及句点。仅用这两个探测方向，不能估算全空间秩。']
    for k,rec in geometry.items():
        z+=['### '+k+' · 新词',table(['读出','输入角余弦','小步角余弦','全幅角余弦','E_gain'],[[a,*[fmt(b['new'][x])for x in ['input','small','full','E_gain']]]for a,b in rec.items()])]
    md('atlas.md',z)
    z=['# P4761 · 自由生成独立记账','每题九个条件，贪心 8 片内至 EOS 或句末。S 支持本义，W 另一义，G 泛引导，U 未决，O 其他。仅看原样两义都为 S 的词。受损变 W 的题为分母，分母为零时不定义成功率。新增 W 为受损时未变 W 的题在修复后变 W，丢 S 为受损后仍 S 的题在修复后失去 S。']
    for tag in ('new','old'):
        z+=['## '+tag,table(['模型','两义候选均正词数','两义自由均 S 词数','受损转 W 题号','涉及词数'],[[k,w['pair_clean'],len(w['strong']),str(w['damage']),w['damagedWords']]for k,v in data.items()for w in [v[tag]]])]
        for k,v in data.items():
            r=v[tag]
            z+=['### '+k,table(['路径','S 总数 / 资格题','救回题号','新增 W','丢 S','全组 S/W/G/U/O'],[[a,f"{w['strongS']}/{2*len(r['strong'])}",str(w['rescued']),str(w['newWrong']),str(w['lostS']),'/'.join(str(w['allCounts'][b])for b in 'SWGUO')] for a,w in r['arms'].items()])]
    md('free_report.md',z)
    z=['# P4761 · 逐题复核','序号从 0 起，0–63 新词，64–95 旧词。括号为自由判读，数值为完整释义分差。']
    for r in rows0:
        a=r['prompt'];v=r['greedy']
        z+=['### '+r['model']+' '+str(a['i'])+' · '+a['text'],' / '.join(a['defs'])+' · '+a['syn']+' vs '+a['foil'],
        table(['条件','分差','自由片段'],[[b,round(r['candidate'][b]['margin'],4),f"({x['code']}) "+x['text'].replace('|','/').replace('<','&lt;')]for b,x in v.items()])]
    md('examples.md',z)
if __name__=='__main__':report()
