"""Publish the original B20 readout and clearly marked offline dose calculations in 3D."""
from collections import Counter
from pathlib import Path
import json
import math
import struct

import numpy as np

from object_colour_route_readiness import D, TITLE, lines, read, save, file_sha


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = '物品原值-3D.html'
MISSING = '晚读的逐来源 Q/K/V/O 和联合干预后的原生输出均为无。'


def from_bits(bits):
    return struct.unpack('>f', struct.pack('>I', bits << 16))[0]


def render():
    result = read(D / 'conclusion.json')
    qs = lines(D / 'case_results.jsonl')
    lookup = {q['case_id']: q for q in qs}
    assert len(lookup) == len(qs) == result['total_rows']
    checked = Counter()
    items = []
    with np.load(D / 'b20-dose-fields.npz', allow_pickle=False) as f:
        fields = dict(zip(f['ids'].tolist(), f['vectors'], strict=True))
    for q in qs:
        case, origin, words = q['case_id'], q['original'], q['input_ids']
        value = [from_bits(b) for b in origin['bf16_values']]
        assert value == origin['value'] and q['sites'][1] == origin['name_token']
        assert q['first_id'] == q['generated'][0] and q['model_measured']
        checked['original_arm_values'] += len(value)
        chosen = q['arm'] if 'arm' in q else q['condition']
        dose = q['cpu_early_assessment']
        series = [value]
        if dose is not None:
            if chosen == 'color':
                data = fields[case]
                checked['directions'] += 1
                assert np.array_equal(data[2, :4], value)
                for name, s in (('dose', data[4]), ('rotated_dose', data[5])):
                    n = math.sqrt(math.fsum(float(v) ** 2 for v in s))
                    assert abs(n - dose[name]) < 1e-9
                assert int(np.count_nonzero(data[6])) == dose['naive_different']
            else:
                sibling = next(z for z in qs if z['id'] == q['id'] and z.get('arm', z.get('condition')) == 'color' and not z.get('anchor'))
                data = fields[sibling['case_id']]
                assert np.array_equal(data[2, :4], value)
            series += [data[4, :4].tolist(), data[5, :4].tolist()]
        note = f"原答 {q['output']}。"
        if dose is not None:
            note += f" 供体 {dose['donor_name']}。CPU 实际位移 {dose['dose']:.6f}，旋转对照 {dose['rotated_dose']:.6f}。"
        else:
            note += '本题按冻结材料无配对剂量。'
        labels = ['原生 B20 写后残差', '供体替换位移（离线）', '旋转对照位移（离线）']
        values = [dict(x=i, y=j, z=z, label=labels[j]+' · 坐标 '+str(i))
                  for j, points in enumerate(series) for i, z in enumerate(points)]
        tokens = [dict(x=i, y=0, z=z, label='原题 token '+str(i)) for i, z in enumerate(words)]
        source = dict(case_id=case, original_case_id=q.get('archived_case_id',case), name=q['noun'], arm=chosen,
                      prompt=q['prompt'], exact_input_ids=words, object_span=q['span'], request_token=q['request_position'],
                      output=q['output'], original=origin, offline_assessment=dose, late_original=None, intervened_answer=None)
        items.append(dict(id=case, name=q['noun']+' · '+chosen+(' · 哨兵' if q.get('anchor') else ''),
                          aliases=[q['noun']], note=note, missing=MISSING, source=source, votes=values, tokens=tokens))
    assert checked['directions'] == result['assessed_directions'] and len(fields) == checked['directions']
    radius = math.ceil(max(abs(point['z']) for row in items for point in row['votes']))
    payload = dict(colours=['0', '1', '2', '3'], items=items,
        status='原题和 B20 原值来自归档。供体与对照位移为 CPU 复算，图中显示前四个残差坐标，完整 5,120 个坐标见复核包。')
    template = (HERE / 'choice_palette_view.html').read_text('utf8')
    for old, new in {
        '英语十一色与德语共有五色': '同一物名的 B20 原值和早期剂量',
        '人类选择比例': 'B20 坐标原值与离线位移',
        '原词分词': '原题分词',
        "['英语十一色','英语条件五色','德语原值']": "['B20 原生残差','供体位移（离线）','等幅旋转（离线）']",
        "['英语','德语']": "['原题 token']",
        "title:'基本色'": "title:'残差坐标'",
        "title:'人类比例',range:[0,1]": f"title:'原值或位移',range:[{-radius},{radius}]",
        'range:[0,8]': 'range:[0,64]',
    }.items():
        template = template.replace(old, new)
    lib = ROOT / 'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    text = template.replace('/*PLOT*/', lib.read_text('utf8')).replace('__DATA__',
        json.dumps(payload, separators=(',', ':'), ensure_ascii=False).replace('<', '\\u003c'))
    license_text = lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<', '&lt;')
    (D / PAGE).write_text(text + '<template>' + license_text + '</template>', 'utf8')
    cases = []
    for noun in ('carrot', 'popcorn', 'wrench'):
        row = next(x for x in items if x['source']['name'] == noun and x['source']['arm'] == 'color')
        browser = {k:row[k] for k in ('id','source','missing')}
        browser['alias'] = noun
        for mode in ('votes','tokens'):
            n = len(row[mode]);browser[mode] = dict(index=n-1, count=n, value=row[mode][-1])
        cases.append(browser)
    save(D / 'view-check.json', dict(page=PAGE, n=len(qs), items=cases, range=[-radius,radius]))
    save(D / 'lookup.json', [dict(id=x['id'], name=x['source']['name'], measured=True) for x in items])
    save(D / 'validation.json', dict(checked, source_rows=len(qs), tested_items=len(cases), full_vectors=file_sha(D/'b20-dose-fields.npz')))
    report(result)


def report(r):
    p, h = [r['pairs'][k] for k in ('discovery', 'historical')]
    pct = 100 * r['naive_coordinates_wrong'] / r['naive_all_coordinates']
    lo, hi = r['dose_ratio_range']
    message = f'''# 同一物名的早期写入可以逐位复用，晚读取仍缺原场

要区分模型在看到物名时的写入和提问后的再次读取，先要保证同一物名在两条请求中有完全相同的起点。固定 `word` 和 `color` 仅一个 token 的成对材料中，**95 个物名家族**在请求前的物名前一位、物名末位和后续句点处，B20 的注意力后残差、MLP 写入、MLP 后残差均逐位一致。通过正式中心核对十个历史运行的指定产物和摘要。共逐坐标重算 {r['bf16_native_additions']:,} 个 BF16 原生加法，全部吻合。保留 194 条回放，其中四条是曾用于原运行的复跑哨兵，按相同 case ID 与原答逐位对上，样本数仍为 95 族。

## 早期剂量怎么量

令 R 为 B20 物名末 token 的注意力后 BF16 残差，W 为该位置的 MLP 写入，Wd 为同位置供体原生写入，Y=BF16(R+W)。先在 R 上用真正的供体 Wd，计算实际到达残差的位移 D=BF16(R+Wd)−Y。减法在扩成 FP32 后进行。对照在同一 Y 上用事前冻结的循环坐标旋转加交替反号，三次校准实际到达范数。分别重算双向供体。该离线操作只到 B20 当地，后续层和词表没有随之重跑。

|面板|旧匹配口径下确定的物对|分词和位置完全对齐|两向均配到等幅对照|人类参照色不同|两端原本均答中异色参照|
|---|---:|---:|---:|---:|---:|
|开放发现|{p['fixed_pairs']}|{p['geometry']}|{p['matched']}|{p['matched_reference_different']}|{p['matched_reference_different_and_answered']}|
|已曝光历史复核|{h['fixed_pairs']}|{h['geometry']}|{h['matched']}|{h['matched_reference_different']}|{h['matched_reference_different_and_answered']}|

{r['assessed_directions']} 个方向的交付范数均符合 10% 匹配要求，实际旋转／供体剂量比 **{lo:.6f}–{hi:.6f}**，绝对余弦最大 {r['maximum_absolute_sham_cosine']:.4f}。这些旧问卷的参照来自人类答色。独立实物、预测盲测、稳定分歧继续使用原有门槛。

**舍入顺序有实测差异。** 如果用 BF16(Y+(Wd−W)) 从写完的残差反推替换端点，{r['naive_all_coordinates']:,} 个对齐坐标有 **{r['naive_coordinates_wrong']:,} 个（{pct:.2f}%）** 和直接替换不同。比如原答 orange 的 carrot，供体 herb 给出的实际写入位移为 35.651153，对照为 35.644755，简化交换有 1,248 个坐标偏离，误差范数 0.690047。未配对的 wrench 仍可查原题和原值。误差对实际选词的影响本轮未测。

## 现有记录能把路径分开到哪一步

此前 B20 题只对早期状态或答前状态做统计预测。自然冒号实验只从生成冒号的新查询位置阻断物名并重新归一化。它的相邻来源剂量未达到公平比较门，后续舍入研究仅能核对那四条旧轨迹的可达范围。本轮把同一条件放到原题物名末位，找到可供原模型试跑的早期替换与等幅对照。当前档案缺少同一道 word/color 题在请求之后按每个物名来源切开的原生 Q/K/V/O，也缺早写、直接晚读、同时阻断的三个干预原场。本轮零新增模型前向。

下一轮若按正式协议注册发现试跑，优先固定物名末位 B20 写入与请求后直接读取物名的两处操作。晚路应在各自早路状态下从同一物名和查询位置提取 V/O 贡献，单独检查固定 QK 后的方向对照和原生恢复。若阻断直接读物名后早路仍有作用，先追词后句点等中继位置。完整颜色回答和普通关联回答各自评分，分开报告首词延后、真实改色和未闭合。先核对原有 8×80 运行形状及完整词表哨兵。实际数值、剂量或恢复不合格就停止对应的扩展。

管道修订写入 `case-identity-amendment.json`。四个重复哨兵加档案命名空间，补齐同义的请求字段，并在 53 个开放材料上验证家族 ID 到物名 ID 的一对一映射。三处均在供体比较前纠正，原记录、分割、计算与阈值保持可追溯。

[同题 B20 原值、分词和三个读数的 3D 回放]({PAGE}) · [194 条原题与缺测原因](case_results.jsonl)
'''
    (D / '研究结果.md').write_text(message, 'utf8')


if __name__ == '__main__':
    render()
