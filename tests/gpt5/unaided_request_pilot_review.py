"""Re-decode the budgeted responses and display native fields at each frozen position."""
from pathlib import Path
from unittest.mock import patch
import base64
import json
import numpy as np

from unaided_request_pilot import COLORS,MODEL,OUT,ROOT,lines,read,save
from fresh_identity_view import PAGE
import unaided_colour_score as native_fields

LABELS=['物名末','属性词','属性词后的标点','回答前']
FIELDS=['before20','write20','after20','after39']


def render(work):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(work/'questions.jsonl');answers=lines(work/'case_results.jsonl');s=read(work/'conclusion.json')
    ids=[r['case_id'] for r in qs]
    with patch.object(native_fields,'D',work):
        measured,x=native_fields.matrices()
    assert ids==measured==[r['case_id'] for r in answers]
    before=(x['before20']+x['write20']).view(np.uint32)
    rounded=((before+0x7fff+((before>>16)&1))>>16)<<16
    assert np.array_equal(rounded.view(np.float32),x['after20'])
    eos=read(work/'native.json')['eos']
    checks=[];items=[];all_labels={};tech_same=0
    for i,(q,a) in enumerate(zip(qs,answers,strict=True)):
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        for cap in (8,32):
            observed=a['budget'][str(cap)];tokens=a['generated_ids'][:cap]
            ended=tokens[-1] in eos
            assert observed['eos']==ended and tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False)==observed['output']
        last=q['sites'][0]
        if q['attribute']=='shape':
            assert q['input_ids'][:last+1]==qs[i-1]['input_ids'][:last+1]
            assert all(np.array_equal(x[k][i,0],x[k][i-1,0]) for k in FIELDS)
            tech_same+=1
        classify=a['budget']['32']['label']
        row=dict(id=ids[i],name=q['noun'],frame=q['frame'],expected=q['expected'],attr=q['attribute'],prompt=q['prompt'],
                 label=classify,budget=a['budget'],pos=q['sites'],tokens=[q['input_ids'][p] for p in q['sites']],fields={})
        for k in FIELDS:
            binary=(x[k][i].view(np.uint32)>>16).astype('<u2')
            row['fields'][k]=[base64.b64encode(v.tobytes()).decode() for v in binary]
        if q['attribute']=='color' and classify not in all_labels:
            all_labels[classify]=dict(name=q['noun'],ref=q['expected'],answer=a['budget']['32']['output'],frame=q['frame']+1)
        items.append(row)
    for i in (0,len(qs)-1):
        for pos in range(4):
            coordinate=1831
            checks.append(dict(id=ids[i],position=pos,field=FIELDS[pos],token=items[i]['tokens'][pos],
                               coordinate=coordinate,value=float(x[FIELDS[pos]][i,pos,coordinate])))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    scale=max(float(np.max(np.abs(x[f]))) for f in FIELDS)
    data=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=Path(__file__).with_name('unaided_request_pilot_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (work/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    save(work/'view-check.json',dict(page=PAGE,n=len(items),checks=checks,scale=scale,name=items[0]['name']))
    save(work/'lookup.json',[dict(id=r['id'],name=r['name'],aliases=[],measured=True) for r in items])
    for cond in s['conditions']:
        group=[r['budget'][str(cond['cap'])] for r in answers if r['frame']==cond['frame'] and r['attribute']==cond['attribute']]
        assert sum(a['eos'] for a in group)==cond['eos']
        for label,count in cond['counts'].items():
            assert sum(a['label']==label for a in group)==count
    save(work/'validation.json',dict(inputs=len(qs),redecoded=len(qs)*2,arithmetic=int(before.size),identical=tech_same,provenance=s['provenance']))
    report=['# 无档案问典型色，多久才能看到模型的完整回答？','',
        f'在上一轮属性词实验以外，取早期实验发现集中的 {s["families"]} 个家族，每家族一个物名，采用固定哈希选取，不看模型是否答对。所有物名此前均有其他问法；本轮不作新物名确认。两种新问法各只换 color 或 shape 一个 token，共 {len(qs)} 题。CoDa 人类典型色只供事后评分。','',
        '同一条原生 BF16 贪心生成最多 32 步。预算 t 的有效答案要求前 t 步包含结束符；命中率等于通过冻结颜色词或肯定短语规则的数量除以该格全部题数。8 步统计截取同一次生成，不重复前向。其他颜色、多个色词、未收录表述和截断分别保留。形状只检查自然结束且没有基本色词，没有形状真值。','',
        '|问法|请求|预算|自然结束|典型色命中|单基本色词|形状给出非色回答|达标|','|---|---|---:|---:|---:|---:|---:|---|']
    for c in s['conditions']:
        def rate(v): return '—' if v is None else f"{v}/{c['n']}"
        report.append('|'+ '|'.join(['直接' if c['frame']==0 else '长句',c['attribute'],str(c['cap']),rate(c['eos']),rate(c['hits']),rate(c['single']),rate(c['counts'].get('非色回答',0) if c['attribute']=='shape' else None),'通过' if c['passed'] else '未过'])+'|')
    report+=['',f'全部条件共同达标的最短预算为 {s["minimum_budget"] if s["minimum_budget"] else "无"}。共有 {tech_same} 对请求在物名末的四种原值逐坐标相同。物名处还看不到后面的请求。其余位置的反应可以浏览，未训练颜色读出，未检验任何参数或神经元的因果作用。','',
        '|完整回答类型|物体|人类典型色|实际输出|问法|','|---|---|---|---|---|']
    for k,v in all_labels.items():
        report.append(f"|{k}|{v['name']}|{v['ref']}|{v['answer'].replace(chr(10),' / ')}|{v['frame']}|")
    report.extend(['','按相同输入比较预算，以下数量只统计 8 步时仍在生成、到 32 步自然结束的题。延长生成只能补回尚未结束的回答，已经答错的单词不会改变。','',
        '|问法|请求|新增结束|其中命中典型色|32 步仍截断|','|---|---|---:|---:|---:|'])
    for f in (0,1):
        for arm in ('color','shape'):
            group=[a for a in answers if a['attribute']==arm and a['frame']==f]
            recovered=[a for a in group if not a['budget']['8']['eos'] and a['budget']['32']['eos']]
            correct=sum(a['budget']['32']['label'] in ('原词命中','等义拼写','短语命中') for a in recovered)
            report.append(f"|{f+1}|{arm}|{len(recovered)}|{correct if arm=='color' else '—'}|{sum(not a['budget']['32']['eos'] for a in group)}|")
    failures=[]
    for c in s['conditions']:
        if c['cap']==32 and not c['passed']:
            failures.append(f"问法 {c['frame']+1} 的 {c['attribute']}")
    report.append('\n32 步仍未达标的条件为'+('、'.join(failures) if failures else '无')+'。')
    direct=[a['budget']['32'] for a in answers if not a['frame'] and a['attribute']=='color']
    punct=[v for v in direct if v['eos'] and v['output'].endswith('.') and v['output'][:-1].strip().lower() in [*COLORS,'grey']]
    report.append(f'直接问法中有 {len(punct)}/{len(direct)} 个输出是一个英语基本色词后带句点。逐字格式门将这些全部排除；冻结的短语评分仍可接受颜色正确的此类回答。这一差异可以解释行为门的失败，原判定保持。')
    example=next((a for a in answers if a['frame']==1 and a['attribute']=='color' and a['name']=='tangerine'),None)
    if example:
        answer=example['budget']['32']
        report.append(f"例如 tangerine（参照 orange）的长问法输出为 `{answer['output']}`，冻结评分为「{answer['label']}」。对辨认出颜色却加了句点、完整说明句或粗体的回答，应把语义、格式及自然结束分开记；已打开的发现集不能在改评分后作为正式确认。")
    confidence='每格只有 20 个独立名称家族，一道题占 5 个百分点。' if s['families']==20 else f"每格只有 {s['families']} 个独立名称家族。"
    report.append(confidence+'两问的样本在发现阶段用于选择格式和预算；通过也只支持进入未见材料的确认。参照是人类众数，占比及其他颜色的原始分布随题存档。')
    report.append('与 Phase 3194 同时更换了家族与措辞，因此两轮之间的命中率差不能单独归因给问法。此轮内部对同题首 8 步与 32 步的比较，才直接检验截断造成的影响。')
    report.append('提示未提供色卡、答案示范或十一种基本色选项。像 tangerine 这样的物名也可充当色彩称呼，说明名称联想仍可能起作用。kiwi 的果肉与外皮也可能给出不同答案。本轮保留这类物品；确认阶段须预先规定部位、歧义和物名含色意的处理。')
    report.append('实际执行：unaided_request_pilot.py history / freeze → 项目 run_routine_test.run 登记、生成和逐题评分 → unaided_request_pilot_review.py 独立复算 → test_unaided_request_pilot.cjs 核验原值 → 正式归档协议读回。')
    report.append('后续独立材料可从 Norlund 等的 Memory Colors 开始。作者报告了 109 个物体，每个保留物体至少有 8/11 位判断者同意其典型色。应先按物名、词义、别名和家族排除项目旧题，排除名字含显式色词的物体，保留争议；剩余合法样本的数量尚待核实。本次没有用它来选题或评分。[原研究及材料表](https://aclanthology.org/2021.blackboxnlp-1.10/)')
    report+=['','这些家族可用于校准问法，样本小，结论不外推到真实物品总体。优先保留失败的请求。若达到行为门，在全新实体及新问法盲测物名、属性词、后继位置的颜色增量；若未过门，区分典型色分歧、格式和截断，再冻结下一套确认材料。此前 3193 的 B20 早期解码和 3194 的跨问法完整回答维持原判。', '',
        f"运行 {s['run']}。逐题分词、两种预算的原输出与结束符均已复核；CPU 逐位复算 {before.size:,} 个 B20 残差元素。各问法共享相同的对象，不能按独立实体累计。模型来源、代码、随机种子、实际命令和快照见协议与运行记录。",f'[四位置 3D 原值]({PAGE}) · [原题各预算的答案及反例](case_results.jsonl)']
    (work/'研究结果.md').write_text('\n'.join(report)+'\n','utf8')

if __name__=='__main__':
    render(Path(read(OUT/'work.json')['work']))
