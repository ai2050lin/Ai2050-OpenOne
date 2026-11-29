"""Verify aggregates, make the portable native replay and the family-level report."""
from collections import Counter
from itertools import combinations, batched
import json
import os
import re
import shutil
import numpy as np
from unaided_yellow_calibration import OUT, PARENT, ROOT, read, lines, save, file_sha

PAGE='物品原值-3D.html'
LABELS={'basic':'基本色','fine':'细分或复合色','multiple':'多个颜色','truncated':'生成截断',
        'statement':'完整陈述','unresolved':'未明确断言颜色','qualified':'部位或条件限定'}
def verify(s,fs,rs):
    neg=[f for f in fs if f['modal']!='yellow']
    flags=[f for f in neg if any(r['yellow'] and r['family']==f['family'] for r in rs)]
    w=np.array([f['yellow_weight'] for f in neg]);obs=sum(f['yellow_weight'] for f in flags)
    exceed=0
    for chunk in batched(combinations(range(len(w)),len(flags)),12000):
        exceed+=int((w[np.asarray(chunk)].sum(1)>=obs-1e-12).sum())
    exact=exceed/s['combinations'];assert abs(exact-s['p'])<.01
    assert len(fs)==s['families']==len({f['family'] for f in fs}) and all(sum(f['human']['filtered_bins'])==f['human']['retained'] for f in fs if f['human']['available'])
    for r in rs:
        a=r['masked_code'];raw=r['output'].strip().lower()
        mention=bool(re.search(r'黄|黃|\byellow(?:ish)?\b',raw))
        assert mention==a['mention'] and bool(re.search(r'[\u3400-\u9fff]',raw))==(a['language']=='Chinese')
        assert not a['assert_yellow'] or (r['eos'] and mention)
        assert r['format_ok']==(r['output_language']==r['language'])
    assert len({r['case_id'] for r in rs})==len(rs)==424
    valid=[f for f in fs if f['human']['available']]
    return dict(cases=len(rs),families=len(fs),verified=len(valid),family_exact_n=s['combinations'],exact_p=exact,
        retained=sum(f['human']['retained'] for f in valid),max_error=max(f['human']['max_error'] for f in valid),
        source_run=s['parent'],provenance=s['provenance'])

def make_view(s,fs,rs):
    fam={f['id']:f for f in fs};info={}
    for r in rs:
        a=r['masked_code'];f=fam[r['human_id']];h=f['human']
        ratings='无' if not h['available'] else '、'.join(map(str,h['filtered_bins']))
        info[r['case_id']]=(f"人类黄色评分（0 至 5 分的人数依次为）{ratings}。黄色权重 {f['yellow_weight']:.1%}。"
            f" 遮蔽复读为{LABELS[a['kind']]}。{'明确答黄' if a['assert_yellow'] else '提及黄，未明确单独答黄' if a['mention'] else '未提及黄'}。")
    html=(PARENT/PAGE).read_text('utf8')
    anchor="const data="
    assert html.count(anchor)==1
    html=html.replace(anchor,'const reviewByCase='+json.dumps(info,ensure_ascii=False)+';\n'+anchor)
    old="+'　'+r.label+'\\ntoken 位置 '"
    assert old in html
    html=html.replace(old,"+'　'+r.label+'\\n'+reviewByCase[r.id]+'\\ntoken 位置 '")
    html=html.replace('提问语言、回答语言与物体典型色','人类评分与无档案颜色原答')
    (OUT/PAGE).write_text(html,encoding='utf8')
    view=read(PARENT/'view-check.json')
    for n in view['parts']:
        dst=OUT/n
        if not dst.exists():
            try:os.link(PARENT/n,dst)
            except OSError:shutil.copyfile(PARENT/n,dst)
        assert file_sha(dst)==read(PARENT/'readback.json')[n]
    save(OUT/'view-check.json',view)
    save(OUT/'view-labels.json',info)
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rs])

def report(s,fs,rs,v):
    flagged=[f for f in fs if f['strict_cases'] and f['modal']!='yellow']
    table=['|物名|典型色|给黄色非零分的人数|发布的黄色权重|','|---|---|---:|---:|']
    for f in flagged:
        h=f['human']; b=h['filtered_bins']; n=h['retained']
        count=f'{n-b[0]}/{n}' if b else '无'
        table.append(f"|{f['noun']}|{f['modal']}|{count}|{f['yellow_weight']:.1%}|")
    table+=['','|问法|提问 → 作答|非黄物名|合格单词|严格答黄|明确表达黄|提及黄（含未结束）|细分色 / 多色 / 截断|',
            '|---|---|---:|---:|---:|---:|---:|---|']
    for c in s['cells']:
        k=c['kinds'];table.append(f"|{c['frame']+1}|{c['ask']} → {c['lang']}|{c['n']}|{c['valid']}|{c['strict']}|{c['requested']}|{c['mentioned']}|{k.get('fine',0)} / {k.get('multiple',0)} / {k.get('truncated',0)}|")
    msg=f"""# 模型把非黄色物体答成黄色时，人也觉得它可能是黄的吗？

复用上一轮 Qwen3-14B 的 {s['items']} 条无档案自由作答。把模型说过的原话、典型色和人们给黄色的单独评分按同一物名对齐。这次新增了逐人评分复算，以及对英文和中文原答的遮蔽复读。模型前向和因果干预均新增 0 次。

原始研究逐色询问出现频率，一人可以同时给多种颜色打分。公开数据用 0 至 5 的数值。依照作者算法，先将每人十一色的数值除以该人评分之和，再按 Kendall 等级相关迭代剔除不一致项，最后平均。手头共有 {v['verified']}/{s['families']} 个物名重建了全部十一色权重，最大绝对误差 {v['max_error']:.2g}。总计 {v['retained']} 条保留的物名评分记录，一个评审可评多个物名。黄色权重与给黄打过非零分的人的比例分开报告。所有评级来自既有人类研究。[作者论文](https://aclanthology.org/2021.emnlp-main.63/) · [数据与处理代码](https://github.com/nala-cub/coda/tree/581608cfc4d9b485182c6f5f40dd2ab7540cec66/projects/coda)

在典型色非黄的 {s['non_yellow']} 个家族中，任一条件曾严格答黄的 {s['flagged']} 个物名，黄色平均权重 {s['mean_flagged']:.2%}；其余 {s['unflagged']} 个为 {s['mean_unflagged']:.2%}。两组等权物名均值相差 {100*s['gap']:.2f} 个百分点。预先设定实质关联至少 10 个百分点、单侧 p ≤ 0.05。家族标签置换 49,999 次，p = {s['p']:.4f}；另外穷举 {v['family_exact_n']:,} 种分组，p = {v['exact_p']:.4f}。关联未过门。仅用这五个家族很难精确估计小效应；词义、类别及样本选取会影响组别可比性。

"""+'\n'.join(table)+f"""

逐条遮蔽物名字段、问答条件、参考色和原评分后，一名模型分析者读了 {s['masked']} 种不同的原答及结束标记。编码前已见上一轮示例，部分原答保留物名，输出语言可辨。此次没有引入独立人类答词评审。逐字检查确认了全部 {len(rs)} 个提及标记和文本语言，所有输出均使用指定语言。对长中文提问，要求中文回答的 47 个非黄物名中有 7 个提及黄，其中 6 个自然结束。沙子的“浅黄色”明确指向黄。蜗牛的“黄色或棕色”给了两种可能，蝎子的“棕黄色”保留为有歧义的复合色；即便把后者也算入，最多从 1 个变成 2 个（只放宽这一个解释）。要求英文回答仅有一例出现黄色词根，即用 yellowish-brown 描述蝎子。两种作答语言都保留原先 0/47 的严格计数。鳄鱼在英文长题要求中文时只答“黄色”，但人类 5 人全给黄色 0 分；在中文长题里，同一物名回答了三种颜色。物体的典型色、人类承认可能的其他颜色、以及模型在当时选哪个词，是可分别测量的三个量。

阶段判断维持上一轮完整行为门未过。大部分严格答黄的物体未得到这些逐人评级的支持，未能证明它们只是人类参照的歧义。下一阶段回到独立的同类异色物对和真实别名，按物体整组留出、区分部位，检验问题出现前的物名状态能否预测颜色并超过词形、类别和静态嵌入等基线；只在新材料的自由作答和预测都通过时检验物名写入与答前重读。现有结果没有定位颜色记忆参数。

执行 unaided_yellow_calibration.py history / source / freeze / masked / analyse，遮蔽复读、作者聚合复算、精确置换核对、逐题浏览器验收和中心逐件读回。原生值来自父运行 {s['parent']}，本次独立离线登记 {s['run']}。回放提供原始运行已采集的四个 token 位置和 B20 写入前后、写入量及 B39 输出；其余位置及单神经元未采集。

[逐题评分及 3D 原值]({PAGE}) · [原答和遮蔽编码](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(msg,encoding='utf8')

if __name__=='__main__':
    s=read(OUT/'conclusion.json');fs=read(OUT/'families.json');rs=lines(OUT/'case_results.jsonl')
    v=verify(s,fs,rs);save(OUT/'validation.json',v);make_view(s,fs,rs);report(s,fs,rs,v)
    (OUT/'output.log').write_text(json.dumps(v,ensure_ascii=False)+'\n',encoding='utf8')
    print(v['exact_p'],v['max_error'],v['retained'])
