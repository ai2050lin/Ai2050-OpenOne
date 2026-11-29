"""Join cross-language predictions to the exact native site and produce the evidence report."""
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import numpy as np
from real_object_color_material import COLORS
from unaided_language_transfer import PARENT,OUT,ROOT,read,save,file_sha,lines

PAGE='物品原值-3D.html'
POSITIONS=['物名末尾','提问中的颜色词','作答语言指令','开始作答前']
FIELDS=('before20','write20','after20','after39')

def view(rows):
    values={}
    for r in rows:
        values[r['case_id']]={}
        for field in FIELDS:
            preds=[r['decoder'][f'{field}/{p}'] for p in range(4)]
            values[r['case_id']][field]=[f"跨语言读出 {d['hue']}，参照色领先分 {d['margin']:+.3f}" for d in preds]
    html=(PARENT/PAGE).read_text('utf8');anchor='const data='
    assert html.count(anchor)==1
    html=html.replace(anchor,'const predictions='+json.dumps(values,ensure_ascii=False,separators=(',',':'))+';\n'+anchor)
    old="+'　'+r.label+'\\ntoken 位置 '";assert old in html
    html=html.replace(old,"+'　'+r.label+'\\n'+predictions[r.id][k][p]+'\\ntoken 位置 '")
    (OUT/PAGE).write_text(html.replace('提问语言、回答语言与物体典型色','跨语言预测与物体典型色原场'),encoding='utf8')
    v=read(PARENT/'view-check.json')
    for n in v['parts']:
        dst=OUT/n
        if not dst.exists():
            try:os.link(PARENT/n,dst)
            except OSError:shutil.copyfile(PARENT/n,dst)
        assert file_sha(dst)==read(PARENT/'readback.json')[n]
    save(OUT/'view-check.json',v)
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])

def audit(s,rows):
    checks=0;counts=Counter();minimum=[[] for _ in range(3)]
    for r in rows:
        for d in r['decoder'].values():
            z=d['scores'];j=COLORS.index(r['reference']);others=z[:j]+z[j+1:]
            assert COLORS[z.index(max(z))]==d['hue'] and abs(d['margin']-(z[j]-sum(others)/len(others)))<1e-10
            checks+=1
        if r['format_ok'] and r['hue']!=r['reference']:
            d=r['decoder']['after39/3']['hue']
            counts['human' if d==r['reference'] else 'answer' if d==r['hue'] else 'neither']+=1
    for p in (1,2,3):
        for lang in ('Chinese','English'):
            g=[r for r in rows if r['language']==lang]
            for key in ('after39/0','prior','category','spelling','static_mean','static_last'):
                minimum[p-1].append(sum(r['decoder'][f'after39/{p}']['margin']-r['decoder'][key]['margin'] for r in g)/len(g))
        assert abs(min(minimum[p-1])-s['tests'][p-1]['min_gain'])<1e-10
    assert dict(counts)==s['wrong']
    a=read(OUT/'validation.json');a.update(verified_score_vectors=checks,recalculated_minimum=list(map(min,minimum)))
    save(OUT/'validation.json',a)

def report(s,rows):
    table=['|读取位置或基线|用中文条件训练，预测英文条件|用英文条件训练，预测中文条件|','|---|---:|---:|']
    for k,label in [(f'after39/{i}',p) for i,p in enumerate(POSITIONS)]+[('same/3','同作答语言训练的答前对照'),('category','仅按物类猜'),('static_mean','物名的静态嵌入均值'),('write20/3','仅取答前第 20 层 MLP 写入')]:
        eng,zh=s['directions'][k];table.append(f"|{label}|{eng['hits']}/{eng['n']}|{zh['hits']}/{zh['n']}|")
    tests=s['tests'];w=s['wrong'];valid=s['original_valid'];wrong=s['original_wrong']
    disputes=[r for r in rows if 'when_model_wrong' in r]
    human_majority=sum(r['decoder']['prior']['hue']==r['reference'] for r in disputes)
    cat=sum(r['decoder']['category']['hue']==r['reference'] for r in disputes)
    seq=[r for r in rows if r['frame']==0 and r['ask']=='Chinese' and r['language']=='Chinese' and r['noun'] in ('sink','seal','crocodile')]
    v=read(OUT/'validation.json');m=read(OUT/'material.json')
    mism=np.mean([c['mismatched'] for c in s['cells']['after39/3']])
    text=f"""# 知道物体的典型色，能跨中英文回答方式读出来吗？

在原先的 53 个发现家族、424 个实际作答里，只有生成前最后一个位置通过本轮冻结的跨语言预测门。提问和作答的语言独立变化，物名始终用英文。现有样本来自一次既有本地 Qwen3-14B BF16 运行。每种作答语言的 212 道题分别来自同一批 53 个家族各四次，统计检验按家族计数。这是对已曝光材料的交叉预测，尚待独立物名确认。

每次取一个物名的全部题目作测试。在其余 52 个家族中，每个只用一条，以相同提问语言、另一种句式和另一种指定作答语言的原生状态拟合读出器。先减去训练均值、单位化，再以固定正则 1 拟合十一色的线性岭回归。家族、句式和指定作答语言跨开；无测试标签、实际投票或实际答词进入该题的预测。十一种候选中本批缺粉色，蓝、橙、紫各仅一个家族；留出这些物体时训练端没有同色例子。无档案题面保留在逐题记录里。

"""+'\n'.join(table)+f"""

表中为读出器首选色与人类典型色相同的题数。对照行“同作答语言”仅留出家族与句式。答前跨语言合计 {sum(c['hits'] for c in s['cells']['after39/3'])}/424；在同一条件内枚举所有错配到别的物名的参照色，平均只有 {mism:.1%} 符合。严格行为评分原先只有 {valid}/424 格式合格。读出命中和实际回答正确分开记账。

主指标为正确色得分减其余十色平均得分。每个位置取两种迁移方向中、相对物名位置及五种简单基线的最小平均增量。阈值 0.02，家族整体置换 3,999 次并校正三个位置。在颜色词、语言指令、答前三处，最小增量依次为 {tests[0]['min_gain']:+.3f}、{tests[1]['min_gain']:+.3f}、{tests[2]['min_gain']:+.3f}；校正 p 依次为 {tests[0]['p_adj']:.4f}、{tests[1]['p_adj']:.4f}、{tests[2]['p_adj']:.5f}。同语言的答前预测更准，跨语言仍保留一部分可预测信息。作答语言指令出现之前的 {v['checked_prefix_pairs']} 对题，在最初两个位置的四个字段逐位相同，这是自回归前缀相同的预期。答前第 20 层写入量单独的结果没有显示出与 B39 同样的首选命中。

模型用合格基本色词作答、但与人类典型色相异的 {wrong} 个条件，涉及 {len({r['family'] for r in disputes})} 个物名家族。B39 答前读出有 {w['human']} 次符合人类典型色，{w['answer']} 次符合模型实际答色，{w['neither']} 次两者都不符合。只按训练集最常见色、按类别猜，在这批也分别命中人类参照 {human_majority} 次和 {cat} 次。读出器受训目标是人类参照，不能由这三个计数断言模型先想对了再说错了。没有针对真实答词训练的对称比较，也没有干预。

|物名，直接中文提问并要求中文作答|人类参照|模型原答|答前预测|
|---|---|---|---|
"""+'\n'.join(f"|{r['noun']}|{r['reference']}|{r['output']}|{r['decoder']['after39/3']['hue']}|" for r in seq)+f"""

材料方面，本轮只跟进既有清单中的小苏打与可可这对干粉。JECFA 确认 baking soda 与 sodium bicarbonate 的身份，2025 年版美国标准规定特定脂肪含量的 cocoa 也可称 medium fat cocoa。可可产品的颜色描述限于该具体产品。既有人类调查的 cocoa 没有注明饮品或干粉；可可的两个名称还共享核心词。已留存四道无色词候选题和已核对的来源。本轮对四份已归档模型数据的八个名称写法查重均无逐字命中，仍缺全中心身份级未曝光证明。独立确认材料新增 0 对。{sum(x['sha256'] is not None for x in m['sources'])}/4 份来源取得本地文件哈希，其余已核对公开网页并标明原因。[JECFA 食品规格](https://www.fao.org/fileadmin/user_upload/jecfa_additives/docs/Monograph1/Additive-407.pdf) · [可可命名原文](https://www.govinfo.gov/content/pkg/CFR-2025-title21-vol2/pdf/CFR-2025-title21-vol2-sec163-113.pdf)

用独立 SVD 复算所有 424 个答前十一色预测，最大绝对误差 {v['svd_max_error']:.2g}。复核原始分值与 {v['verified_score_vectors']:,} 条十一色得分向量，并逐题还原三个冻结增量。线性读出是对既有家族的有限测量，不能检验早层非线性表示，也不能定位颜色记忆的参数。原自由作答行为门维持未过，本次无新模型前向、无原模型干预。下一步应在独立物名与跨句式材料上验证早晚预测差异；另可在独立冻结划分、相同材料和预算上，比较预测人类典型色与预测模型实际选词的读出，重点检查两者不一致的物体。

运行 {s['run']}，原场 {s['parent']}。执行 unaided_language_transfer.py history / freeze / analyse、unaided_powder_identity.py、结果复核、浏览器测试和中心回执核验。每条证据可查原题、token、原值、选中位置的预测和模型原话。

[逐题 3D 与预测]({PAGE}) · [全部条件及十一色分数](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')

if __name__=='__main__':
    s=read(OUT/'conclusion.json');rows=lines(OUT/'case_results.jsonl')
    audit(s,rows);view(rows);report(s,rows)
