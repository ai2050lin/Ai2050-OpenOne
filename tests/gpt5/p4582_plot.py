from pathlib import Path
import json
root=Path(__file__).parent/'result/p4582'
data=json.loads((root/'analysis/summary.json').read_text(encoding='utf8'))
def t(d,k,label):
    r=d[k]
    return [label,r['value'],*r['ci'],str(r['n'])]
def graph(f,u):
    z=data['prediction']['AB'[f]]
    a=data['causal'][f'form{u}frame{f}']
    labels={'emb_simple':'当前嵌入','emb':'嵌入与历史','read0_simple':'hs8 直接线性','read0':'hs8 直接联合','roll_current':'递推 · 当前','roll_add':'递推 · 加法','roll_self':'递推 · 自乘','roll_conditional':'递推 · 条件'}
    paths={'own':'原名','alias':'真别名','wrong':'同属错物','aliasNorm':'等范真别名','wrongNorm':'等范错物','alias-wrong':'真减错','single':'单层真减错'}
    return [[t(z[r],k,v)for k,v in labels.items()]for r in ['V','D']]+[[t(a,k,v)for k,v in paths.items()]]
g=[[graph(f,u)for u in (0,1)]for f in (0,1)]
(root/'blind-values.html').write_text(Path(__file__).with_suffix('.html').read_text(encoding='utf8').replace('__DATA82__',json.dumps(g,ensure_ascii=False)),encoding='utf8')
def render(r):
    return ' | '.join([str(r['n']),str(r['families']),*[f'{a*100:.3f}%'for a in [r['value'],*r['ci']]],str(round(r['holm'],5))if 'holm'in r else '—'])
out=['# P4582 · 逐组复核','','均为按科聚类的 95% 逐项区间。Holm 列仅用于事先指定的八项。预测以位置均值为基线，against_ 各项为条件式相减的百分点差，againstZero 单以零向量为基线。救援以受损流为基线，目标为正常流。','','| 组 | 指标 | 物种 | 科 | 估计 | 下界 | 上界 | Holm p |','|---|---|---:|---:|---:|---:|---:|---:|']
for k,r in data['prediction'].items():
    for kind,tab in r.items():
        for key,v in tab.items():out.append(f'| {k} {kind} | {key} | {render(v)} |')
for key,tab in data['causal'].items():
    if key!='behavior':
        for name,v in tab.items():out.append(f'| {key} | {name} | {render(v)} |')
(root/'intervals.md').write_text(chr(10).join(out)+chr(10),encoding='utf8')
