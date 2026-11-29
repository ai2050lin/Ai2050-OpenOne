"""Independently replay the saved pilot outputs and expose original token/value readouts."""
from collections import Counter
from pathlib import Path
import json
import math

import numpy as np

from object_colour_route_pilot import D, ROOT, lines, read, save, file_sha
from object_colour_route_pilot_sweep import CAL
from object_colour_route_dose import widen, bf16


PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent


def build():
    result=read(D/'conclusion.json');rows=lines(D/'case_results.jsonl')
    assert result['n']==len(rows)==8 and len({q['family'] for q in rows})==4
    audit=Counter();objects=[];rows_by_case={}
    with np.load(D/'calibration-fields.npz',allow_pickle=False) as z:
        for i,row in enumerate(rows):
            fields=z[f'{i}_native_early_fields'][0]
            assert fields.shape==(6,5120) and fields[2,:4].tolist()==row['original_field']
            r,w,y,wd,swapped,control=widen(fields)
            assert np.array_equal(bf16(r+w),fields[2]) and np.array_equal(bf16(r+wd),fields[4])
            audit['early_coordinates']+=10240
            values=[]
            for branch,arm in enumerate(CAL):
                endpoints=widen(z[f'{i}_{arm}_endpoints']).astype(float)
                raw=z[f'{i}_{arm}_dose'].astype(float)
                np.testing.assert_allclose(np.linalg.norm(endpoints[:,1:]-endpoints[:,0:1],axis=-1),raw[:,:,-1],rtol=4e-6,atol=2e-6)
                audit['late_last_position_doses']+=80
                heads=z[f'{i}_{arm}_attention']; assert heads.shape==(40,40,len(row['span']))
                assert z[f'{i}_{arm}_q'].shape==(40,40,128)
                assert all(z[f'{i}_{arm}_{letter}'].shape==(40,8,len(row['span']),128) for letter in ('k','v'))
                for j in range(40):
                    for k,op in enumerate(('Value 置零','等幅旋转')):
                        values.append(dict(x=j,y=branch*2+k,z=float(raw[j,k,-1]), label=f'B{j} · '+('原始早路' if branch==0 else '换入早路')+' · '+op))
            native=widen(z[f'{i}_native_vocab'])
            assert int(native.argmax())==row['scores']['native']['first'] and float(native.max())==row['scores']['native']['logit']
            audit['native_logits']+=native.size
            rows_by_case[row['case_id']]=row
            raw_fields=[dict(x=j,y=k,z=float(v[j]),label=op+' · '+str(j))
                for k,(op,v) in enumerate(zip(('B20 原生写后','实际供体换入','实际等幅对照'),(y,swapped,control))) for j in range(4)]
            tokens=[dict(x=j,y=0,z=v,label='原题 token '+str(j)) for j,v in enumerate(row['input_ids'])]
            missed=[k for k,v in row['calibration'].items() if v is False]
            note=f"原答 {row['output']}。供体 {row['donor_name']}。"
            note += ' 技术门已通过。' if not missed else ' 本题未过门，原因见原始读数。'
            missing = '联合原生干预和自由生成无。' if row['generation'] is None else ('后续运行遇到技术失败，仅查看已完成步骤。' if not result['main_valid'] else '可查看实际生成和逐步结果。')
            src=dict(case_id=row['case_id'],name=row['noun'],arm=row['condition'],prompt=row['prompt'],exact_input_ids=row['input_ids'],
                noun_span=row['span'],request_token=row['request_position'],same_archived_answer=row['output'],
                original_b20_bf16=row['original_field'],original_b20_values=y[:4].tolist(),checks=row['calibration'],failures=missed,
                score=row['scores'],generation=row['generation'])
            objects.append(dict(id=row['case_id'],name=row['noun']+' · '+row['condition'],aliases=[row['noun']],note=note,
                                source=src,missing=missing,tokens=tokens,votes=values,field=raw_fields))
    maximum=math.ceil(max(p['z'] for row in objects for p in row['votes']))
    radius=math.ceil(max(abs(p['z']) for row in objects for p in row['field']))
    assert maximum>0 and radius>0
    payload=dict(items=objects,status='末位置每层的原生 Value 阻断实际位移、同位旋转对照、B20 原值和逐词元。')
    html=(HERE/'choice_palette_view.html').read_text('utf8')
    swaps={
        '英语十一色与德语共有五色':'前缀 B20 写入与晚期 Value 回读的原生试跑',
        '人类选择比例':'末位置各层位移范数','原词分词':'原题分词',
        '<option value="tokens">原题分词</option>':'<option value="tokens">原题分词</option><option value="field">B20 原值与换入</option>',
        "const labels = mode === 'votes' ? ['英语十一色','英语条件五色','德语原值'] : ['英语','德语'];":
            "const labels = mode === 'votes' ? ['原始早路阻断','原始早路对照','供体早路阻断','供体早路对照'] : mode==='field' ? ['原生','供体','等幅旋转'] : ['原题'];",
        "{title:'基本色',range:[-.4,d.colours.length-.6],tickmode:'array',tickvals:d.colours.map((_,i)=>i),ticktext:d.colours}": "{title:'层',range:[-1,40]}",
        "{title:'原题分词位置',range:[0,8]}": "mode==='field'?{title:'残差坐标',range:[-.5,3.5]}:{title:'原题分词位置',range:[0,64]}",
        "['#52b3d1','#f4b67e','#9dd8ad']": "['#52b3d1','#f4b67e','#9dd8ad','#baadf4']",
        "{title:'人类比例',range:[0,1]}:{title:'词元 ID',range:[0,151935]}":
            f"{{title:'L2',range:[0,{maximum}]}}:mode==='field'?{{title:'BF16 原值',range:[{-radius},{radius}]}}:{{title:'词元 ID',range:[0,151935]}}",
    }
    for a,b in swaps.items():
        assert a in html,a
        html=html.replace(a,b)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=html.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    view=[]
    for row in objects:
        checks={k:row[k] for k in ('id','source','missing')}
        checks['alias']=row['source']['name']
        for mode in ('votes','tokens','field'):
            n=len(row[mode]);checks[mode]=dict(index=n-1,count=n,value=row[mode][-1])
        view.append(checks)
    save(D/'view-check.json',dict(page=PAGE,n=len(rows),items=view,range=[0,maximum],field_range=[-radius,radius]))
    save(D/'lookup.json',[dict(id=row['id'],name=row['source']['name'],measured=True) for row in objects])
    save(D/'validation.json',dict(audit,questions=len(rows),raw=file_sha(D/'calibration-fields.npz')))
    report(result,rows)


def report(result,rows):
    pilot=result['calibration_pass']
    f=(D/'研究结果.md')
    status = '八题全部通过技术门。' if result['gate_pass'] else f'仅 {pilot}/8 道题通过全部技术检查，按冻结规则停止联合扩展。'
    failures=[]; sites=0
    for q in rows:
        for arm,data in q['raw_dose'].items():
            raw=np.asarray(data,dtype=float)
            actual,control=raw[:,0],raw[:,1]
            bound=np.where(actual>=.01,.1*actual,.01)
            sites+=actual.size
            for layer,j in np.argwhere(np.abs(actual-control)>bound):
                a,b=float(actual[layer,j]),float(control[layer,j]); position=q['request_position']+int(j)
                failures.append(dict(case=q['case_id'],noun=q['noun'],request=q['condition'],early_arm=arm,
                    layer=int(layer),token_position=position,token_id=q['input_ids'][position],norm=a,control=b,
                    relative_error=abs(b-a)/a if a else None,last_query=position==len(q['input_ids'])-1))
    save(D/'dose-failures.json',dict(sites=sites,failures=failures))
    parts=[f'''# 物名处 B20 换入和保持 QK 的晚读试跑

{status} 共四个已曝光物名，各保留同一物名的 `word` 和 `color` 请求。冻结前通过上一轮数据的分词和剂量条件选定两对，再按哈希在单 token、多 token 层各取一对。本次检验方法能否在原模型执行，独立物对、实物真值和具体记忆位置的判断仍需后续材料。

本地 CUDA 使用 Qwen3-14B 原始 BF16、原 8×80 分批布局、原权重和 tokenizer 快照。早路在 B20 取物名末 token，用实际供体 MLP 输出 Wd 从注意力后残差 R 重新计算 BF16(R+Wd)。晚路在每层沿用该臂同一 Q、K、位置和因果掩码，仅把物名 Value 置零，通过原生 SDPA 重算；只在请求和之后的查询位置换入，原 softmax 权重保持。保持 QK 的操作对应从这里读取的值，当前位置以下改动仍可能影响后续层的 QK。把未改的注意力输出写回同题同位置，复算输出投影和残差，以验证本处恢复。旋转控制围绕同一个原生残差测量实际到达的位移幅度。

原样首步全词表吻合 {sum(q['calibration']['exact_vocab'] for q in rows)}/8，B20 本地原值吻合 {sum(q['calibration']['early_native'] for q in rows)}/8，后续哨兵完整 token 序列吻合 {sum(result['sentinels'].values())}/{len(result['sentinels'])}。本阶段保存独立复算的末查询每层实际剂量和 Q、物名 K/V 及来源注意力。请求前不应被晚读操作改变。各类前向的可用范围以冻结门及逐题数据为准。

|物名|请求|历史完整回答|实际原生首词|早写位移和等幅旋转|技术状态|
|---|---|---|---|---|---|
''']
    with np.load(D/'calibration-fields.npz',allow_pickle=False) as z:
        for i,q in enumerate(rows):
            doses=z[f'{i}_native_early_dose'][0]
            bad=', '.join(k for k,v in q['calibration'].items() if v is False)
            parts.append(f"|{q['noun']}|{q['condition']}|{q['output']}|{q['scores']['native']['text']}|{doses[0]:.5f} / {doses[1]:.5f}|{bad or '通过'}|\n")
    parts.append('\n')
    parts.append(f'独立重验 {sites:,} 个逐层、逐查询的剂量标量对，{len(failures)} 处超出原容差。\n\n')
    for v in failures:
        arm='先换入早期写入' if v['early_arm']=='early' else '保留早期原值'
        parts.append(f"- `{v['noun']}` 问 `{v['request']}`，{arm}。B{v['layer']}，原题零基 token {v['token_position']}（ID {v['token_id']}）。实际阻断与旋转的 L2 分别为 {v['norm']:.6f}、{v['control']:.6f}，相对偏差 {v['relative_error']:.2%}。\n")
    if failures:
        parts.append('\n失败落在请求后的中间查询位置。本次保留这些位置的剂量，完整的 BF16 残差和旋转方向只采了每道题的末查询。须先补两个失败位置的完整读数，才能判断单个缩放学习是否漏掉可行解，或该方向的 BF16 舍入确实跨过了目标区间。\n\n')
    if result['accumulated_steps']:
        parts.append(f"联合阶段实测 {result['accumulated_steps']} 个生成步。逐题记录自然停止、首次出现基本色的生成步与未通过的技术检查。完成阶段技术门为 {'通过' if result['main_valid'] else '未通过'}。\n\n")
    else:
        parts.append('本轮原生试跑止于逐层局部校准和两条原生哨兵续答。晚路未累积，联合干预、改色、延迟报色的因果结果均缺测。\n\n')
    parts.append('原有 36 对独立预测、24 个异色实物对、18 个稳定分歧家族的门用于各自后续阶段。当前最高优先级是根据实际失败位置处理技术瓶颈。完整剂量合格才解释模型输出，保留经词后句点、共享后缀和其他残差位置进入后层的潜在中继。\n\n')
    parts.append(f'[原题表、头部来源剂量、B20 原值和 token 的 3D 回放]({PAGE}) · [实际逐题原答和原场状态](case_results.jsonl)\n')
    f.write_text(''.join(parts),'utf8')


if __name__=='__main__':build()
