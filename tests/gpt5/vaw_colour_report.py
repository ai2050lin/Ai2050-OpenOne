"""Independently recompute the pairing endpoint from the saved per-object labels and native scores."""
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import re
import os
from vaw_colour_polarity import OUT,BASE,read,save,render

def review():
    audit=read(OUT/'rankings.json');s=read(OUT/'conclusion.json');colors=audit['colors']
    rows=[json.loads(line) for line in (OUT/'case_results.jsonl').open(encoding='utf8')]
    assert len(rows)==s['test']
    by_name=defaultdict(list);polar=[Counter(),Counter()]; sums=[0.]*4;seen=set();model=audit['models']
    gp=[(p+1)/(p+n+2) for p,n in zip(*audit['global_hits'])]
    for r in rows:
        if r['missing']:continue
        seen.add(r['image']);by_name[r['name']].append(r)
        n=model[r['name']]
        cp=[(p+11*rate)/(p+m+11) for p,m,rate in zip(*n['val_hits'],gp)]
        for i,score in enumerate([gp,cp,*n['qwen']]):
            vals=[(1. if score[a]>score[b] else 0. if score[a]<score[b] else .5) for a in r['pos'] for b in r['neg']]
            correct=sum(vals)/len(vals)
            assert abs(correct-r['paired'][i])<1e-12
            sums[i]+=correct
            if i>=2:
                h=max(range(len(score)),key=score.__getitem__);polar[i-2]['positive' if h in r['pos'] else 'negative' if h in r['neg'] else 'unknown']+=1
    k=sum(map(len,by_name.values()))
    assert (k,len(seen),len(by_name))==(s['counts']['scored'],s['scored_images'],s['scored_names'])
    assert [dict(v) for v in polar]==s['top'] and all(abs(a/k-b)<1e-11 for a,b in zip(sums,s['mean']))
    # Fetch two different photographs of the same object name whose labels disagree about its model-favoured colour.
    example=None
    order=['banana','car','apple','bus','shirt','leaf']+sorted(by_name,key=lambda n:-len(by_name[n]))
    for n in order:
        if n not in by_name:continue
        raw=model[n]['qwen'];top=[max(range(len(colors)),key=sc.__getitem__) for sc in raw]
        if top[0]!=top[1]:continue
        h=top[0];positive=next((r for r in by_name[n] if h in r['pos']),None)
        negative=next((r for r in by_name[n] if positive and h in r['neg'] and r['image']!=positive['image']),None)
        if positive and negative:
            example=dict(noun=n,colour=colors[h],positive=positive,negative=negative,question_ids=model[n]['cases']);break
    save(OUT/'validation.json',dict(instance_scores_recomputed=k*4,top_labels_recomputed=k*2,coverage=len(rows),example=example))
    objects=[]
    for name,instances in sorted(by_name.items()):
        native=model[name]['qwen'];points=[]
        for row in instances:
            for sign,field in [(0,'neg'),(1,'pos')]:
                for c in row[field]:
                    label='肯定' if sign else '明确否定'
                    points.append([row['image'],sign,c,f"实例 {row['case_id']} · {colors[c]} · {label} · Qwen 问法一 {native[0][c]} ／ 问法二 {native[1][c]}"])
        objects.append(dict(id=name,name=name,aliases=[],points=points,text=f"{len(instances)} 个可评分实例。照片编号标识原图。点选颜色查看同物名原题的两个输出分数。"))
    render(OUT,objects,'照片物体的肯定色、否定色与 Qwen 选词分数',['照片 ID','明确否定 0 ／ 肯定 1','颜色编号'])
    page=OUT/'物品原值-3D.html';html=page.read_text('utf8')
    if 'id="vaw-license"' not in html:
        html=html.replace('</body>','<details id="vaw-license"><summary>VAW 数据来源与研究许可</summary><a href="https://github.com/adobe-research/vaw_dataset">Pham 等，CVPR 2021</a><pre>'+escape((OUT/'LICENSE.md').read_text('utf8'))+'</pre></details></body>')
        page.write_text(html,'utf8')
    lines=['# 只看物名，Qwen 能排除照片中明确没有的颜色吗？','',
       f"同一照片物体既有肯定色又有明确否定色时，模型在第一、第二问法分别以 {s['mean'][2]:.2%}、{s['mean'][3]:.2%} 的平均得分把肯定色排在否定色之前。同一批物名的颜色频率基线为 {s['mean'][1]:.2%}。两问相对该基线的增益均低于冻结的 5 个百分点。",'',
       f"来源为 Pham 等的 VAW 标注。用作者验证集 {s['val']:,} 个实例估计频率，在官方测试集 {s['test']:,} 个实例上评估。逐一核对后，{k:,} 个实例满足两问法原题按名精确匹配且两种极性的颜色都有标注，分属 {s['scored_images']:,} 张照片、{s['scored_names']} 个物名。全部测试照片 {s['test_images']:,} 张中，{s['same_source_photos']:,} 张已出现在本项目原有 Visual Genome 带色资料中；校准和本次测试集共用原图 {s['calibration_overlap']} 张。旧模型只读物名。这里引入的是新对照和标注，图片与旧研究重合。",'',
       '对一个实例，枚举肯定色 p 与明确否定色 n 的所有配对，计 1[s(p)>s(n)]+½1[s(p)=s(n)]。先在实例内平均，再把每个实例平等加权。s 是该色在回答位置的词表分数或校准集的肯定率。未知标签不参加配对。类先验用各色 11 个全局先验伪观测做平滑。各实例的候选色数量可以不同。','',
       '|方法|逐实例平均排序得分|各物名等权平均|','|---|---:|---:|']
    for n,m,mac in zip(['统一颜色频率','物名条件频率','Qwen 问法一','Qwen 问法二'],s['mean'],s['macro']):lines.append(f'|{n}|{m:.2%}|{mac:.2%}|')
    lines+=['','|Qwen 问法|对照|增益（百分点）|按照片聚类的 99% 区间（百分点）|','|---|---|---:|---:|']
    for r in s['contrasts']:
        a,b=r['ci99'];lines.append(f"|{r['frame']+1}|{ {'global':'全局频率','name':'物名条件频率'}[r['baseline']]}|{100*r['delta']:+.2f}|[{100*a:+.2f}, {100*b:+.2f}]|")
    lines+=['','|问法|11 色内首选获肯定|首选被明确否定|首选没有这项标注|','|---|---:|---:|---:|']
    for i,c in enumerate(s['top']):lines.append(f"|{i+1}|{c['positive']:,}|{c['negative']:,}|{c['unknown']:,}|")
    if example:
        a=example['positive'];b=example['negative'];nm=example['noun']
        lines+=['',f"例如 {nm}，两问法十一色内首选均为 {example['colour']}。照片 {a['image']} 的实例 {a['case_id']} 明确标有该色；照片 {b['image']} 的实例 {b['case_id']} 明确排除了该色，肯定色为 {', '.join(colors[i] for i in b['pos'])}。两张照片对应完全相同的模型原题和分数。例子按预览顺序选来解释实例差别，全部错误都保存在逐例数据中。"]
    lines+=['',f"有 {s['counts'].get('missing exact two-frame Qwen name',0):,} 个实例未匹配到唯一词义、两种句式齐全的旧模型物名，另有 {s['counts'].get('missing explicit positive or negative colour',0):,} 个匹配实例缺少至少一侧的显式颜色标注。数据集选哪些属性去标注也会影响比例。模型比较的是旧提示输出的十一色分数，本轮新增前向为零。因果机制的覆盖数仍是此前的 39 个常见物类。",'',
       '下一步从具有实物证据的常见物名中区分两种问题。名字本身不足以区分不同照片实例时，研究对象是模型所学的物类先验及其误差。在同类物名确实能区分典型色时，才适合分析身份怎样经注意力写入和残差驱动末层选词。以新家族预报真实输出、随机组、共同剂量对照以及原生恢复决定能否提高证据等级。','',
       '[逐物名 3D 与显式正负原值](物品原值-3D.html) · [逐例评分与缺测原因](case_results.jsonl) · [作者数据与说明](https://github.com/adobe-research/vaw_dataset) · [数据研究许可](LICENSE.md)']
    report='\n'.join(lines)+'\n';(OUT/'研究结果.md').write_text(report,'utf8')
    parent=BASE/'handbook_streak_registry_v1';source=(parent/'物品颜色与选词电路-系统总结.md').read_text('utf8')
    def revised(m):
        raw=m[1]
        if raw.startswith(('https://','http://','#')):return m[0]
        dest=(parent/raw).resolve(strict=True)
        return ']('+Path(os.path.relpath(dest,OUT)).as_posix()+')'
    source=re.sub(r'\]\(([^)]+)\)',revised,source)
    source=source.replace('截至 Phase 3176','截至 Phase 3177').replace('本轮冻结 509','矿物研究冻结 509').replace('当前新增的是两对经过原页核对','矿物阶段新增的是两对经过原页核对')
    source=source.replace('## 由现有证据决定下一步',report.replace('# 只看物名','## 只看物名',1)+'\n## 由现有证据决定下一步')
    (OUT/'物品颜色与选词电路-系统总结.md').write_text(source,'utf8')
    print(k,'scored cases independently checked',flush=True)
if __name__=='__main__':review()
