"""Independently verify the saved reflection and expose the same native question in 3D."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

import numpy as np

from object_colour_route_reflect import D, MID, PILOT, ROOT, file_sha, lines, read, save
from object_colour_route_dose import widen


PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent


def build():
    qs=lines(D/'case_results.jsonl');sites=lines(D/'sites.jsonl');r=read(D/'conclusion.json')
    prior={p['case']:p['site_index'] for p in read(MID/'scale-proofs.json')}
    table=defaultdict(list);snapshots={};checked=Counter();fallback=[]
    with np.load(D/'reflected-endpoints.npz',allow_pickle=False) as new, np.load(PILOT/'calibration-fields.npz',allow_pickle=False) as old, np.load(MID/'site-fields.npz',allow_pickle=False) as middle:
        ends=new['endpoints'];masks=np.unpackbits(new['flip_mask'],axis=-1).astype(bool)
        assert ends.shape==masks.shape==(644,5120)
        originals={(q['case_id'],arm):old[f'{i}_{arm}_endpoints'] for i,q in enumerate(qs) for arm in ('native','early')}
        for row in sites:
            cid=row['case'];idx=row['field_row'];arm=row['early_arm'];layer=row['layer']
            measured=(middle[f"site_{prior[cid]}_endpoints"] if row['panel']=='middle' else originals[cid,arm][layer])
            base,block,rotate=widen(measured);out=widen(ends[idx]);diff=block-base
            assert np.array_equal(out-base,np.where(masks[idx],-diff,diff))
            checked['equal_absolute_coordinates']+=np.count_nonzero(np.abs(out-base)==np.abs(diff)).item()
            if row['state']=='witness':
                v=diff.astype(float)**2
                cos=1-2*math.fsum(v[masks[idx]])/math.fsum(v)
                assert abs(cos)<=.10 and abs(cos-row['reflection']['cosine'])<1e-12
                checked['certified_reflections']+=1
            else:
                archived=row['archived']
                fallback.append(dict(case=cid,early_arm=arm,layer=layer,panel=row['panel'],
                    candidate='archived rotation',dose_ratio=archived['ratio'],cosine=archived['cosine'],
                    intended_cosine=archived['intended_cosine'],meets_both=bool(archived['passed'] and archived['intended_cosine']>=.95)))
            if row['panel']=='middle' or (arm=='native' and layer==39 and cid not in prior):
                snapshots[cid]=(row,measured[:,:4].tolist(),ends[idx,:4].tolist(),np.stack((base,block,out))[:,:4].tolist())
            table[cid].append(row)
        assert checked['equal_absolute_coordinates']==644*5120 and checked['certified_reflections']==638
    save(D/'fallback-diagnostics.json',dict(candidates=fallback,posthoc=True,remaining=sum(not v['meets_both'] for v in fallback)))
    items=[]
    for q in qs:
        cid=q['case_id'];entries=table[cid];site,words,refword,values=snapshots[cid]
        label=['历史旋转 · 原始早路','反号 · 原始早路','历史旋转 · 供体早路','反号 · 供体早路']
        doses=[]
        for s in entries:
            if s['panel']!='final':continue
            for i,name in enumerate(('archived','reflection')):
                if s[name]['cosine'] is None:continue
                k=2*(s['early_arm']=='early')+i
                doses.append(dict(x=s['layer'],y=k,z=abs(s[name]['cosine']),label=f"B{s['layer']} · {label[k]}"))
        raw=[dict(x=i,y=j,z=x,label=f"B{site['layer']} 查询 {site['position']} · "+['原生','阻断','反号候选'][j]+f' · 坐标 {i}')
             for j,data in enumerate(values) for i,x in enumerate(data)]
        tokens=[dict(x=i,y=0,z=z,label='原题 token '+str(i)) for i,z in enumerate(q['input_ids'])]
        scope=sum(s['state']=='witness' for s in entries if s['panel']=='final')
        source=dict(case=cid,name=q['noun'],arm=q['condition'],input_ids=q['input_ids'],prompt=q['prompt'],
            output=q['output'],first_id=q['first_id'],original_bf16=words[0],blocked_bf16=words[1],reflected_bf16=refword,
            reference_site=site,b20_original=q['b20_original'])
        items.append(dict(id=cid,name=q['noun']+' · '+q['condition'],aliases=[q['noun']],
            note=f"原答 {q['output']}。末查询 {scope}/80 处找到反号对照。",
            missing='反号后的原模型输出和联合干预无。',source=source,votes=doses,tokens=tokens,field=raw))
    radius=math.ceil(max(abs(v['z']) for x in items for v in x['field']))
    html=(HERE/'choice_palette_view.html').read_text('utf8')
    for before,after in {
        '英语十一色与德语共有五色':'同位等幅反号的原始查询与方向',
        '人类选择比例':'各层相对阻断方向的绝对余弦','原词分词':'原题分词',
        '<option value="tokens">原题分词</option>':'<option value="tokens">原题分词</option><option value="field">BF16 原值与候选</option>',
        "['英语十一色','英语条件五色','德语原值'] : ['英语','德语']":
            "['历史旋转 · 原始早路','反号 · 原始早路','历史旋转 · 供体早路','反号 · 供体早路'] : mode==='field'?['原生','阻断','反号候选']:['原题']",
        "{title:'基本色',range:[-.4,d.colours.length-.6],tickmode:'array',tickvals:d.colours.map((_,i)=>i),ticktext:d.colours}": "{title:'层',range:[-1,40]}",
        "{title:'原题分词位置',range:[0,8]}": "mode==='field'?{title:'残差坐标',range:[-.5,3.5]}:{title:'原题分词位置',range:[0,64]}",
        "['#52b3d1','#f4b67e','#9dd8ad']": "['#52b3d1','#f4b67e','#9dd8ad','#baadf4']",
        "{title:'人类比例',range:[0,1]}:{title:'词元 ID',range:[0,151935]}":f"{{title:'绝对余弦',range:[0,1]}}:mode==='field'?{{title:'BF16 原值',range:[{-radius},{radius}]}}:{{title:'词元 ID',range:[0,151935]}}",
    }.items():
        assert before in html,before
        html=html.replace(before,after)
    data=dict(items=items,status='8 道原题。原生与阻断端点来自正式档案，反号是离线候选。')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=html.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    tests=[]
    for x in items:
        row={k:x[k] for k in ('id','source','missing')};row['alias']=x['source']['name']
        for mode in ('votes','tokens','field'):
            n=len(x[mode]);row[mode]=dict(count=n,index=n-1,value=x[mode][-1])
        tests.append(row)
    save(D/'view-check.json',dict(page=PAGE,n=len(items),items=tests,range=[0,1],field_range=[-radius,radius]))
    save(D/'lookup.json',[dict(id=x['id'],name=x['source']['name'],measured=True) for x in items])
    save(D/'validation.json',dict(checked,sites=len(sites),questions=len(items),vectors=file_sha(D/'reflected-endpoints.npz')))
    report(r,sites,fallback)


def report(r,sites,fallback):
    final=r['panels']['final'];mid=r['panels']['middle']
    sections=[f'''### 同位反号修复原来的两个剂量失败，末查询仍留下六个反例

这次只读取已归档的 644 个位置的原生 BF16 残差端点。`sword` 的 B29 与 `trumpet` 的 B26 原旋转曾跳过整个剂量区间。逐坐标反号为这两处都找到逐坐标等幅、几乎正交的对照。4 个中间查询均可行，640 个末查询中有 **634 个**可行。八道原题、词元、原生数值与缺测可在 3D 回放。

### 反号为什么可以精确等幅

令 R 为原生残差，D 为实际阻断端点减 R。只在 BF16(Rᵢ−Dᵢ)−Rᵢ 精确等于 −Dᵢ 的坐标上允许翻转。这样每个到达位移的绝对值都和阻断相同，支持集和整体剂量一起保持。若翻转能量占比为 f，则与阻断方向的余弦为 1−2f。按预注册的 20 个确定性搜索顺序和变体选接近一半能量的集合，以精确二进制整数核对 45% 至 55% 的窗。反号端点、掩码及每个位置的可行性证书均已保存。

|位置|旧旋转达幅度及近正交|全体反号后舍入|忽略逐点可反向性的搜索|合法逐坐标反号|
|---|---:|---:|---:|---:|
|末查询 640 处|{final['comparisons']['archived']}|{final['comparisons']['antipodal']}|{final['comparisons']['unconstrained']}|{final['comparisons']['reflection']}|
|中间查询 4 处|{mid['comparisons']['archived']}|{mid['comparisons']['antipodal']}|{mid['comparisons']['unconstrained']}|{mid['comparisons']['reflection']}|

表中旧旋转和其他基线按既有剂量容差和绝对余弦不超过 0.10 计算。合法反号额外逐坐标等幅。忽略逐点限制可在舍入中损失这个精确性质。两个旧失败点的精确反号与阻断余弦分别为 {abs(r['prior_failures'][0]['reflection']['cosine']):.8f} 和 {abs(r['prior_failures'][1]['reflection']['cosine']):.8f}。

### 六个反例和下一步

''']
    for row in (x for x in sites if x['state']!='witness'):
        v=row['certificate']
        sections.append(f"- `{row['noun']}` · `{row['request']}` · {row['early_arm']} · B{row['layer']}。排除单独翻转就会超过 55% 的坐标后，最多只能翻转 {v['max_fraction']:.2%} 的能量，低于 45% 下限。绝对余弦下界为 {v['lower_abs_cosine']:.4f}。\n")
    sections.append(f'''
六处均已由可翻能量上界排除原支持内的反号解。探索性补查显示，六处原旋转均满足原剂量、近正交及实际旋转对理想方向余弦至少 0.95。可将反号与回退旋转分别记录，在可同时使用两者的位置核查控制方法的差异，再预注册下一次试跑。当前数据只有四个中间查询有完整端点，整条晚路和联合干预需要重新核对。模型前向新增为 0。后续 GPU 实验按项目规则先进入 `proposed`，经研究者批准后运行。

[原题、各层余弦和 BF16 原值的 3D 回放]({PAGE}) · [原题和来源索引](case_results.jsonl)
''')
    (D/'研究结果.md').write_text(''.join(sections),'utf8')


if __name__=='__main__':build()
