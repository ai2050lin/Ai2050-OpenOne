"""Review observed donor sequences, same-photo support, and original native measurements."""
from pathlib import Path
import json
import sys
from ordered_object_material import D,ROOT,FLAGS,BIRDS,read,rows,save


def build():
    s=read(D/'conclusion.json');rr=rows(D/'case_results.jsonl');f=[x for x in rr if x['case_id'].startswith('flag/')]
    flags={x['case_id']:x for x in rows(FLAGS/'case_results.jsonl')}
    payload=[]
    for x in f:
        fields=dict(id=x['code'],name=x['name'],words=x['seq'],donors=x['donors'],missing=x['missing'],
            samples=[a[len(a)//2] for a in flags[x['code']]['measurement']['points']])
        payload.append(fields)
    bird=[dict(name=b['name'],taxon=b['taxon'],id=b['id'],pairs=b['pairs']) for b in rr if 'pairs' in b]
    lib=(ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js')
    html=Path(__file__).with_name('ordered_object_review.html').read_text('utf8')
    data=json.dumps(dict(flags=payload,birds=bird),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=html.replace('/*PLOTLY*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/'同色异序配对-3D.html').write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    names={x['code']:x['name'] for x in f}
    msg=['# 能用哪些真实物品检验模型有没有取对位置？','',
        f"从已开封的 {s['flags']} 面旗中，按相同条带方向、颜色种类、数量和重复次数配对。{s['with_donor']} 面确有次序不同的另一面旗，共 {s['edges']} 个可能配对；每面只能计入一次时，最多 {len(s['disjoint'])} 对。完全左右或上下相反最多 {len(s['mirror'])} 对。未使用上一轮 B 的旗作目标或资料提供方。", '',
        '|旗面一|图册顺序|旗面二|图册顺序|','|---|---|---|---|']
    for a,b in s['disjoint']:
        seq=lambda c:' → '.join(flags[c]['reference']['seq'])
        msg.append(f'|{names[a]}|{seq(a)}|{names[b]}|{seq(b)}|')
    msg+=['','配对数通过非二分图最大匹配计算。各物品互不重复，部分旗属同一图形家族，五对不能支持在独立家族间确认电路。它们能做同一题内的诊断：真实资料和错配资料只换顺序；每次作答同时与资料及真实图样计分。',
        '',f"另外核对 {s['birds']} 个鸟类类别的原照片标注。在每张照片上只取两个都可见、各自只有一个高可信基本色的羽区。一种鸟的颜色顺序要在至少 6 张训练和 6 张测试照片中各得到 75% 的支持，还要排除名称提示等已登记问题。逐项检查 {len(s['anatomies'])} 种解剖部位配对。", '',
        '|羽区配对|满足条件的鸟种|不同属且颜色恰好对调的最大不重复物种对|','|---|---:|---:|']
    for k,v in s['anatomies'].items():msg.append(f"|{k}|{v['eligible']}|{len(v['species_pairs'])}|")
    msg+=['','同一只鸟所处的光照、姿态、年龄和性别可能改变观察值。本次只对该照片库、有原生部位标注及两个归档划分的材料核查。没有符合条件的交换对时，保留每物种的命中张数、反例照片 ID 和未过门原因。每个部位单独查询到的物种数不能相加成新的独立对象数。','',
        '同色异序使最关键的两个解释产生不同预测。只记得一个物品有哪些颜色，在两张资料上会偏向同一个输出；按给定位置取词，交换资料里两个颜色后，只有受交换的位置应随之改变。单列正确、逆序正确和每个位置都正确要分别计分。当前实物容量够做诊断，独立推广还要新的物类与独立问法。',
        '', '[配对实物、羽色支持数和实测点](同色异序配对-3D.html)']
    (D/'真正能比较次序的物品.md').write_text('\n'.join(msg)+'\n',encoding='utf8')
    save(D/'validation.json',dict(flags=len(f),birds=len(bird),pairs=len(s['disjoint']),first=next(x for x in payload if x['id']=='ci')))


if __name__=='__main__':build()
