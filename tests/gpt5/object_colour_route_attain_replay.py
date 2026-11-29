"""Present exact dose boundaries and same-question BF16 and token readouts."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import math

import numpy as np

from object_colour_route_attain import D, ROOT, file_sha, lines, read, save
from object_colour_route_dose import widen
from colon_attain_solver import move


PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent
STATUS={
    'directional_witness':'找到剂量与方向见证',
    'amplitude_gap':'原方向剂量存在舍入间隙',
    'amplitude_gap_nominal_only':'名义剂量带无解，保守判断待定',
    'amplitude_witness_angle_gap':'剂量可达，方向条件无解',
    'amplitude_witness_direction_unresolved':'剂量可达，方向待定',
    'unresolved':'待定',
    'native_sentinel':'仅复现原题和首步全词表',
}


def build():
    rows=lines(D/'case_results.jsonl');result=read(D/'conclusion.json')
    cases=[];count=Counter()
    with np.load(D/'site-fields.npz',allow_pickle=False) as fields:
        for i,row in enumerate(rows):
            assert int(widen(fields[f'{i}_native_vocab']).argmax())==row['first_id']
            count['vocab_values']+=151936
            b20=widen(np.array(row['b20_original_bits'],dtype=np.uint16)).tolist()
            site=row['site'];dose=[]
            if site:
                k=site['site_index'];proof=site['proof']; old=site['old']; z=fields[f'site_{k}_endpoints']; arr=widen(z)
                r,blocked,selected=arr;target=blocked-r;d=fields[f'site_{k}_direction']
                np.testing.assert_allclose([np.linalg.norm(target.astype(float)),np.linalg.norm((selected-r).astype(float))],
                                           [site['parent_actual'],site['parent_sham']],rtol=2e-6,atol=1e-7)
                old_vectors=fields[f'site_{k}_old_endpoints']
                for t,s in enumerate(old):assert np.array_equal(move(r,d,s['rank']),widen(old_vectors[t])-r)
                for check in proof['checked']:
                    actual=np.linalg.norm(move(r,d,check['rank']).astype(float))
                    assert abs(actual-check['norm'])<1e-12
                    count['witness_and_boundary_vectors']+=1
                    if 0.35<=check['scale']<=1.65:
                        dose.append(dict(x=check['scale'],y=0,z=check['norm'],label=f"格点 {check['rank']} · 缩放 {check['scale']:.9f}"))
                for s,x in zip(old,fields[f'site_{k}_old_scales'].tolist(),strict=True):
                    dose.append(dict(x=x,y=1,z=s['norm'],label='原算法候选'))
                if proof['amplitude']:
                    a=proof['amplitude'];dose.append(dict(x=a['scale'],y=2,z=a['norm'],label='达到剂量的格点'))
                if proof['witness']:
                    a=proof['witness'];dose.append(dict(x=a['scale'],y=2,z=a['norm'],label='剂量与方向见证'))
                for n in map(Fraction,proof['nominal2']):dose.append(dict(x=1,y=3,z=math.sqrt(float(n)),label='原剂量界'))
                count['site_raw_vectors']+=3
                site_points=[dict(x=j,y=a,z=float(v[j]),label=f"B{site['layer']} 查询 {site['position']} · "+label+f' · 坐标 {j}')
                    for a,(label,v) in enumerate(zip(('原生','实际阻断','原旋转'),arr)) for j in range(4)]
                msg=f"B{site['layer']} 查询 {site['position']}。{STATUS[proof['status']]}。"
                source_site=dict(layer=site['layer'],token=site['position'],token_id=site['token_id'],
                    early_arm=site['early_arm'],bf16_endpoints=z[:,:4].tolist(),endpoint_values=arr[:,:4].tolist(),
                    actual=site['parent_actual'],prior_control=site['parent_sham'],proof_status=proof['status'],
                    proof_window=proof['amplitude_window'],witness=proof['witness'],directional_pass=proof['native_directional_pass'])
            else:
                site_points=[dict(x=j,y=0,z=v,label='B20 原生写后 · 坐标 '+str(j)) for j,v in enumerate(b20)]
                source_site=None;msg='本题用于复现首步词表和 B20 原值。'
            note=f"原答 {row['output']}。"+msg
            tok=[dict(x=j,y=0,z=v,label='原题 token '+str(j)) for j,v in enumerate(row['input_ids'])]
            source=dict(case=row['case_id'],name=row['noun'],arm=row['condition'],output=row['output'],
                prompt=row['prompt'],inputs=row['input_ids'],B20_original=b20,site=source_site)
            cases.append(dict(id=row['case_id'],name=row['noun']+' · '+row['condition'],aliases=[row['noun']],
                note=note,missing='累计晚路和联合干预后的续答均为无。',source=source,votes=dose,tokens=tok,field=site_points))
    assert len(cases)==8 and count['site_raw_vectors']==12
    radius=math.ceil(max(abs(v['z']) for row in cases for v in row['field']))
    upper=math.ceil(max(v['z'] for row in cases for v in row['votes'])*10)/10
    xmax=max(v['x'] for row in cases for v in row['votes'])
    html=(HERE/'choice_palette_view.html').read_text('utf8')
    swaps={
        '英语十一色与德语共有五色':'晚读中间位置的 BF16 等幅可达性',
        '人类选择比例':'缩放与实到剂量', '原词分词':'原题分词',
        '<option value="tokens">原题分词</option>':'<option value="tokens">原题分词</option><option value="field">BF16 原值</option>',
        "['英语十一色','英语条件五色','德语原值'] : ['英语','德语']":"['边界格点','旧三次尝试','可达见证','原剂量窗'] : mode==='field'?['原生','阻断','原旋转']:['原题']",
        "{title:'基本色',range:[-.4,d.colours.length-.6],tickmode:'array',tickvals:d.colours.map((_,i)=>i),ticktext:d.colours}":f"{{title:'缩放',range:[.30,{max(1.7,xmax+.05)}]}}",
        "{title:'原题分词位置',range:[0,8]}":"mode==='field'?{title:'残差坐标',range:[-.5,3.5]}:{title:'原题分词位置',range:[0,64]}",
        "['#52b3d1','#f4b67e','#9dd8ad']":"['#52b3d1','#f4b67e','#9dd8ad','#baadf4']",
        "{title:'人类比例',range:[0,1]}:{title:'词元 ID',range:[0,151935]}":f"{{title:'实际 L2',range:[0,{upper}]}}:mode==='field'?{{title:'BF16 原值',range:[{-radius},{radius}]}}:{{title:'词元 ID',range:[0,151935]}}",
    }
    for a,b in swaps.items():
        assert a in html,a
        html=html.replace(a,b)
    payload=dict(items=cases,status='原题 8 道。4 个预注册查询有补采 BF16 端点与有序格证明。')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=html.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    checked=[]
    for row in cases:
        if not row['votes']:continue
        info={k:row[k] for k in ('id','source','missing')};info['alias']=row['source']['name']
        for mode in ('votes','tokens','field'):
            n=len(row[mode]);info[mode]=dict(index=n-1,count=n,value=row[mode][-1])
        checked.append(info)
    save(D/'view-check.json',dict(page=PAGE,n=len(cases),items=checked,range=[0,upper],field_range=[-radius,radius]))
    save(D/'lookup.json',[dict(id=v['id'],name=v['source']['name'],measured=True) for v in cases])
    save(D/'validation.json',dict(count,rows=len(rows),native_fields=file_sha(D/'site-fields.npz')))
    report(result)


def report(result):
    readings=read(D/'scale-proofs.json')
    passed=result['direction_pass_count']
    text=[f'''# 查明两处晚读对照在同一方向能否配到原剂量

上一轮试跑有 6/8 题通过技术门，另两题各有一个中间位置的等幅对照超差。本次补采这两处和同物对、同请求、同距离的合格对照。**原来两处失败中，有 {passed} 处找到在 CUDA 上同时达到原剂量和方向要求的标量见证。** 仍使用同一 Qwen3-14B 快照、BF16、原 8×80 批次和输入。八题的 151,936 维原生首步分数、B20 原场和 15,360 对旧剂量逐位复现。完整回答均来自原档。补采只测到该层，后续因果生成未执行。

在每个固定查询令 R 为原生 BF16 残差，D 为实际阻断端点减 R，T 为对 D 使用原来的坐标旋转和交替反号。计算 BF16(R+sT)−R。乘和加各为独立 FP32 运算。随非负缩放 s 增加，每个坐标的位移绝对值单调不减，平方和因此也单调。用 FP32 位模式的整数顺序二分，精确找原剂量窗两端的相邻标量。平方范数用二进制有理数累加，排除浮点求和误判。保留旧三次候选，证明端点与见证逐位在 CUDA 上复算。方向沿用既有 0.95 线，未扩大原 10% 剂量容差。

|原题|早期状态及层|原阻断 L2|原旋转 L2|新结果|见证缩放 / 实到剂量 / 方向余弦|
|---|---|---:|---:|---|---|
''']
    for row in readings:
        p=row['proof'];cert=p['witness'] or p['amplitude']
        show='无' if cert is None else f"{cert['scale']:.7f} / {cert['norm']:.6f} / {cert['directional_cosine']:.4f}"
        text.append(f"|{row['noun']} · {row['request']}|{row['early_arm']} · B{row['layer']}|{row['parent_actual']:.6f}|{row['parent_sham']:.6f}|{STATUS[p['status']]}|{show}|\n")
    text.append('\n')
    for row in readings:
        if not row['failed']:continue
        p=row['proof'];l,h=p['amplitude_window'];info={v['rank']:v for v in p['checked']}
        if l>h and l in info and l-1 in info:
            a,b=info[l-1],info[l]
            text.append(f"- `{row['noun']}` 在本方向上相邻格点从 L2 {a['norm']:.6f} 跳至 {b['norm']:.6f}，两点缩放分别为 {a['scale']:.9f} 和 {b['scale']:.9f}。相邻格点与精确剂量窗均已归档。\n")
        elif p['amplitude']:
            cert=p['witness'] or p['amplitude']
            text.append(f"- `{row['noun']}` 找到缩放 {cert['scale']:.9f}，剂量 {cert['norm']:.6f}，相对原旋转方向余弦 {cert['directional_cosine']:.4f}。原三次候选和格点见证分别保留。\n")
    if all(r['proof']['outside_cap_excluded'] for r in readings if r['failed']):
        text.append('\n两个失败点在缩放 16 时均已超过单独用于排除的保守剂量上界。由单调性，更大的有限非负缩放同样不能回到目标区间。\n')
    text.append('\n原方向幅度可达与实际整条轨迹均可匹配是不同的判断。下一阶段在开放题冻结求解方案并检查实际剂量、方向及原生恢复，再尝试分别和联合阻断。若有原方向无解的部位，须另行冻结一个保留同位、同源约束的对照方向，并单列开发题及当前证据边界。独立预测、实物与分歧三道门继续适用。\n\n')
    text.append(f'[原题、逐词和查询端点 3D]({PAGE}) · [同题词表验证与格点证明](case_results.jsonl)')
    (D/'研究结果.md').write_text(''.join(text),'utf8')


if __name__=='__main__':build()
