"""Build public material-only evidence and show the exact archived Qwen prompt tokens."""
from collections import defaultdict
from pathlib import Path
import json

from human_free_association_colour import D, TRANSFER, TITLE, USF, PUBLISHED, ZIPURL, SWOW, read, save, lines, write_lines

PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def render():
    data=read(D/'coverage.json')
    source=read(D/'source-audit.json')
    assert not data['gate'] and not source['qwen_vocab_read']
    human=read(D/'local-human-counts.json')
    conflicted=set(source['discrepant_cues'])
    strict_pairs=read(D/'material.json')['pairs']
    peer={k:v for a,b in strict_pairs for k,v in [(a,b),(b,a)]}
    material=[]
    for key,row in sorted(human.items()):
        cause=('源表计数与发布强度不一致' if row['cue'] in conflicted else
               '有直配 cue，已核对计数' if row['available'] else '发布资料缺完全对齐 cue')
        if row['available']:
            cause+='。'+('十一基本色至少有一项达到发布门' if row['basic_support'] else '十一基本色均未达发布门，零与单次无法分开')
        material.append(dict(id=key,name=row['name'],availability=row['available'],reason=cause,oldfit=row['oldfit'],
                             historical_family=row['family'],paired_name=human[peer[key]]['name'] if key in peer else None,
                             basic_support=row.get('basic_support'),model_opened=False))
    b={m['id']:m for m in material}
    save(D/'material-summaries.json',material)
    old=read(TRANSFER/'closeout.json')
    questions=lines(D/'questions.jsonl')
    rows=[]
    items=[]
    for q in questions:
        outcome=b.get(q['id'])
        stage='旧模型哨兵' if q['anchor'] else '历史配对题'
        original=dict(case_id=q['case_id'],name=q['noun'],stage=stage,arm=q['arm'],family=q['family_id'],
                    exact_prompt=q['prompt'],token_ids=q['input_ids'],material=outcome,prior_run=old['run'],
                    answer=None,missing='无，本轮只复核人类联想材料覆盖，未读取模型输出。')
        points=[dict(arm=q['arm'],position=i,id=t) for i,t in enumerate(q['input_ids'])]
        items.append(dict(id=q['case_id'],name=q['noun']+' · '+q['arm'],source=original,points=points,missing=original['missing'],
                          status=outcome['reason'] if outcome else stage))
        rows.append(q|dict(material=outcome,missing=original['missing'],output=None,eos=None,model_measured=False))
    write_lines(D/'case_results.jsonl',rows)
    con=dict(coverage=data,optimistic=source['optimistic'],raw_integrity=dict(rows=source['discrepant_rows'],
         cues=len(source['discrepant_cues']),largest_error_pp=source['max_absolute_error']*100),
         nucleus='insufficient exact surviving human-cue pairs before opening held scores',prior_run=old['run'],
         model_fits=0,gpu_forwards=0,passed=False)
    save(D/'conclusion.json',con)
    gate=f"源表宽松上界 {source['optimistic']['complete']} 对，核对后 {data['pairs_complete']} 对。冻结门需 {data['required']['complete']} 对。"
    payload=json.dumps(dict(items=items,gate=gate),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    plot=(HERE/'frozen_request_capacity_view.html').read_text('utf8')
    plot=plot.replace('问色预测器的新物名材料','人类第一联想 · 同题材料核验')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    art=plot.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',payload)
    (D/PAGE).write_text(art+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    save(D/'lookup.json',[dict(id=r['id'],name=r['source']['name'],aliases=[],measured=False) for r in items])
    templ=[]
    for predicate in (
        lambda v:v['source']['material'] and v['source']['material']['paired_name'] is not None,
        lambda v:v['source']['material'] and not v['source']['material']['availability'],
        lambda v:v['source']['stage']=='旧模型哨兵',
    ):
        val=next(r for r in items if r['source']['arm']=='word' and predicate(r))
        p=val['points'][0]
        templ.append(dict(id=val['id'],source=val['source'],index=0,point=p,
                          count=len(val['points']),missing=val['missing']))
    save(D/'view-check.json',dict(page=PAGE,n=len(items),rows=templ))
    def name(k):return b[k]['name']
    ready_example=read(D/'material.json')['informative'][0]
    missing=next(a for a in material if not a['oldfit'] and a['reason']=='发布资料缺完全对齐 cue')
    text=f"""# 人类第一联想缺少可比较物对，未开启模型预测复算

USF 作者档案能直配 53 个发现物名中的 39 个和 42 个历史复核物名中的 31 个。即使保留所有直配候选，21 个预先冻结的同类物对里也只有 **11 对两端都有 cue**，其中 **{source['optimistic']['different_basic_counts']} 对**显示不同的已出版基本色计数，低于 **12 对总数、8 对有可区分颜色信号**的冻结要求。剔除来源数值未核对的 cue 后，实际为 **9 对**，其中 **6 对**有不同的已出版基本色计数。Qwen 留出词表没有读取，未拟合人类联想权重，也没有新模型运行。[USF 原论文]({USF}) · [作者发布的公开数据包]({ZIPURL})

## 设计和数值核对

正式中心先查重并核验 3266、3268、3269 及 3267 的同一对照词表。SWOW 官方稳定版下载须提供姓名和电子邮箱，项目没有为此发送信息。本轮使用同类任务的 USF 独立学术发布。该发布可供非商业研究，按作者的引文要求标注原论文和下载材料。中心归档范围限调查身份、汇总诊断和可重算规则。[SWOW 官方使用条件]({SWOW})

|计入口径|发现组有 cue／53|历史复核有 cue／42|预冻同类物对可用／21|基本色记录可区分物对|
|---|---:|---:|---:|---:|
|所有字面相同的 cue|39|31|11|{source['optimistic']['different_basic_counts']}|
|来源数学核对通过|34|26|9|6|
|冻结门|28|—|12|8|

对每条发布的联想，按投票人数除以样本量重算作者的 forward strength，以 0.0006 为容差。初次核对在读模型输出前发现 **10 个词的 62 条记录**超差，最大差为 **0.40 个百分点**。保留原调查的这些记录，在正式可比较容量中排除相应词，并报告允许全部进入的宽松上界。材料门同时在宽松和严格口径失败，因此不依赖是否能解释来源差异。源表仅收录至少两位被试给出的联想。缺 cue 时该物名的观测缺失，有 cue 而某基本色未达门时该色在计数表的可能范围是 0 到 1。不能把缺项读成参与者从未报过该颜色。

拟比较的是同一道历史问题的 11 个基本色词条件分布，同时保留此前固定的细色和三组普通词对照。所有候选词元及大小写的实际后缀分词已核对。若材料过门才用发现组拟合人类联想修正，检验是否比共同问色先验、模型自身的冻结预测及同类错名提供额外的配对预测增益。源表材料未过门，这一假设仍待检验。{name(ready_example[0])} 与 {name(ready_example[1])} 可进入候选同类比较。{missing['name']} 是查不到直配 cue 的反例。

该方向与典型色记忆的真实物体准入相互独立。英语自由答色仍缺 4 个物对，24 对实物属性以及 18 个模型与人类参照分歧门各自适用。现有 88 道早期正式题可逐题点选分词原值，其中有 4 道旧模型哨兵。任何模型原答和原生状态字段均标明本轮缺测。

[历史题面和 token 3D 回看]({PAGE}) · [逐题材料状态](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(text,'utf8')


if __name__=='__main__':
    render()
