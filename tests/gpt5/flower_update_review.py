"""Rebuild the four-cell decomposition from independent parent rows and prepare the replay."""
import json
from pathlib import Path

import numpy as np

from flower_update_factors import COLORS, OUT, ROOT, SOURCE, STEPS, read, rows, save

PAGE='物品原值-3D.html'
T=np.array([[1,1,1,1],[1,-1,1,-1],[-1,-1,1,1],[-1,1,1,-1]],np.float64)


def review():
    rec=rows(OUT/'case_results.jsonl');qs=rows(OUT/'questions.jsonl')
    stats=read(OUT/'conclusion.json')
    with np.load(SOURCE/'boundary-competition.npz',allow_pickle=False) as z:
        pool=z['pooled'].astype(float);assert z['ids'].tolist()==[r['case_id'] for r in rec]
    with np.load(OUT/'paired-updates.npz',allow_pickle=False) as z:
        ix=z['indices'];families=z['families'].tolist();axes=z['axes'].tolist()
        base=z['scores'];ref=z['reference_scores'];co=z['factors'];cr=z['reference_factors']
        assert z['steps'].tolist()==STEPS
    charts=[];focus=stats['candidate_name'] or max(stats['name_scan'],key=lambda r:r['rank_score'])
    source=stats['candidate_frame'] or max(stats['frame_scan'],key=lambda r:r['rank_score'])
    counter=[];positive=[];accurate=[];frame_dir=[]
    name_cells=[];frame_cells=[]
    for fi,(fam,indices) in enumerate(zip(families,ix)):
        ri=[rec[i] for i in indices];qi=[qs[i] for i in indices]
        assert [r['slot'] for r in ri]==list(range(4))
        for slot,r in enumerate(ri):
            assert r['family']==fam and r['case_id']==qi[slot]['case_id']
            assert (r['frame'],r['peer'])==(slot//2,ri[slot^1]['name'])
        for data,factors,labels in [(base,co,['white','yellow']),(ref,cr,axes[fi])]:
            reconstructed=np.stack([pool[i,:,COLORS.index(labels[0])]-pool[i,:,COLORS.index(labels[1])] for i in indices])
            np.testing.assert_array_equal(data[fi],reconstructed)
            increments=reconstructed[:,1:]-reconstructed[:,:-1]
            np.testing.assert_allclose(T@increments/4,factors[fi],atol=1e-12,rtol=0)
            np.testing.assert_allclose(T.T@factors[fi],increments,atol=1e-12,rtol=0)
            np.testing.assert_allclose(increments.sum(1),reconstructed[:,-1]-reconstructed[:,0],atol=1e-12,rtol=0)
        vals=np.diff(base[fi]);k=focus['index'];l=source['index']
        name_cells.append([(vals[0]-vals[1])/2,(vals[2]-vals[3])/2])
        frame_cells.append([(vals[2]-vals[0])/2,(vals[3]-vals[1])/2])
        if (vals[0,k]-vals[1,k])*(vals[2,k]-vals[3,k])<0:counter.append(ri[0]['case_id'])
        p0=(vals[2,l]-vals[0,l])/2;p1=(vals[3,l]-vals[1,l])/2
        frame_dir.append((p0,p1))
        if ri[0]['reference']!=ri[1]['reference']:
            dx=np.diff(ref[fi])[:,k]
            positive.append([dx[0]>dx[1],dx[2]>dx[3]])
        if ri[0]['white_yellow_pattern']=='name':
            accurate.append(all(r['actual']==r['reference'] for r in ri))
        charts.append(dict(family=fam,axes=axes[fi],cells=[dict(id=r['case_id'],name=r['name'],reference=r['reference'],
            answer=r['answer'],frame=r['frame'],prompt=q['actual_input'],tokens=q['input_ids'],outputTokens=r['tokens']) for r,q in zip(ri,qi)],
            values=[base[fi].tolist(),ref[fi].tolist()],factors=[co[fi].tolist(),cr[fi].tolist()]))
    for key,cells in [('name_scan',name_cells),('frame_scan',frame_cells)]:
        v=np.asarray(cells);products=v[:,0]*v[:,1]
        den=np.linalg.norm(products,axis=0);den[den==0]=1
        actual=products.sum(0)/den
        rng=np.random.default_rng(3188);null=[]
        for n in [1000]*9+[999]:
            flips=rng.choice([-1.,1.],size=(n,len(families)))
            null.extend(((flips@products)/den).max(1))
        for k,r in enumerate(stats[key]):
            assert abs(actual[k]-r['rank_score'])<1e-10
            assert int((products[:,k]>0).sum())==r['same'] and int((products[:,k]<0).sum())==r['opposite']
            assert abs((1+np.count_nonzero(np.array(null)>=actual[k]-1e-12))/10000-r['adjusted_p'])<1e-12
    doc=np.array(positive);fd=np.array(frame_dir)
    v=dict(cases=len(rec),pairs=len(ix),native_score_contrasts=len(rec)*81*2,updates=len(rec)*80*2,
        validated_scan_entries=160,reverse=counter,documentary_different=len(doc),documentary_positive=doc.sum(0).tolist(),
        documentary_both=int(doc.all(1).sum()),white_yellow_name_both_correct=sum(accurate),
        frame_positive=(fd>0).sum(0).tolist(),frame_negative=(fd<0).sum(0).tolist())
    save(OUT/'validation.json',v)
    upper=max(float(np.abs(x).max()) for x in (np.diff(base),np.diff(ref),co,cr))
    example=counter[0] if counter else rec[0]['case_id']
    ex=next((f,s) for f,g in enumerate(charts) for s,c in enumerate(g['cells']) if c['id']==example)
    f,s=ex
    data=dict(groups=charts,steps=STEPS[1:],bound=upper,parent='../'+SOURCE.relative_to(OUT.parent).as_posix()+'/物品原值-3D.html')
    plot=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('flower_update_view.html').read_text('utf8').replace('/*PLOT*/',plot.read_text('utf8'))
    encoded=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (OUT/PAGE).write_text(html.replace('__DATA__',encoded)+'<template>'+plot.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(OUT/'view-check.json',dict(page=PAGE,id=example,n=len(rec),bound=upper,name=charts[f]['cells'][s]['name'],
        first=float(np.diff(base[f,s])[0]),last=float(np.diff(base[f,s])[-1]),reference=float(np.diff(ref[f,s])[-1]),
        name_factor=float(cr[f,1,-1]),other_frame=float(np.diff(base[f,s^2])[0])))
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name']+' · 问法 '+str(r['frame']+1),aliases=[r['name']]) for r in rec])
    return stats,v,rec


def report(st,v,rec):
    def leader(items):return max((r for r in items if r['admitted']),key=lambda r:r['rank_score'],default=max(items,key=lambda r:r['rank_score']))
    name=leader(st['name_scan']);frame=leader(st['frame_scan'])
    x=next(r for r in rec if r['white_yellow_pattern']=='name' and r['reference']!=r['actual'])
    y=next(r for r in rec if r['case_id']==v['reverse'][0])
    strata=rows(OUT/'strata.jsonl')
    table=[]
    for fr in (0,1):
        for k,label in [('different_reference','两物种资料花色不同'),('same_reference','资料花色相同'),
                        ('both_correct','两种都答对'),('any_wrong','至少一种答错'),('same_answer','模型答同色'),
                        ('different_answer','模型答异色'),('weak_before','更新前至少一方白黄分差小于 1'),('strong_before','两方分差均至少 1')]:
            g=next(a for a in strata if a['frame']==fr and a['boundary']==name['boundary'] and a['group']==k)
            fmt=lambda a:'无' if a is None else f'{a:.3f}'
            table.append(f"|{fr+1}|{label}|{g['n']}|{fmt(g['name_rms'])}|{fmt(g['common_rms'])}|{g['opposite']}|")
    table='\n'.join(table);count=st['white_yellow_patterns'];all_words=st['all_colour_patterns']
    txt=f"""# Qwen3-14B 的花色回答中，哪些更新随名字改变，哪些随问法改变？

同一批 98 种真实植物、49 对不重复的属、两种问法，共 196 道已经自由作答的原题。每对共享种加词，只换等 token 长度的属名，在每种问法中逐 token 核对其余前后缀。17 对的档案花色相同，32 对不同。本轮复用上一阶段通过末层校验的原生残差读出，只在 CPU 分析，未新增模型推理。192 道封存题继续保留。

## 找到哪两种变化

在答案位置，每次注意力或 MLP 写回前后，取十一色拼写归并分数中的白减黄，计算这次更新使分差上升或下降多少。分数取自原模型最终归一化和词表，并在各中间边界读出。正值表示更新使白相对黄占优，模型仍可能最终答紫或红。

|固定比较|80 处更新中排名最高且过本项筛选的部件|同向／反向／零的家族数|两条件中较弱半差绝对值的中位数|扫描校正 p|
|---|---|---:|---:|---:|
|换名字，两问法中的方向是否一致|{name['boundary']}|{name['same']}／{name['opposite']}／{name['tied']}|{name['weaker_median']:.3f}|{name['adjusted_p']:.4f}|
|换问法，配对的两个名字是否同向|{frame['boundary']}|{frame['same']}／{frame['opposite']}／{frame['tied']}|{frame['weaker_median']:.3f}|{frame['adjusted_p']:.4f}|

在问法候选处，以第二问减第一问，按字母排序的两名中白相对黄上升分别有 {v['frame_positive'][0]}、{v['frame_positive'][1]} 对，下降 {v['frame_negative'][0]}、{v['frame_negative'][1]} 对。名字候选也有反例，例如 {y['name']} 与 {y['peer']}，改成第二种问法后，两个名字之间的更新差方向反转。名字轴上的同向可以来自属名词形、常见搭配或真实属性。换问法改变了整段文字、位置及任务语境，其内部来源仍缺测。

## 这些分差能否说明模型确实知道物品颜色

冻结的主要颜色为白、黄。要求 A 与 B 两问均给不同且各自稳定的白黄回答，实际为 **{count.get('name',0)}/49 对**。要求两物种在每种问法都同答，并随改问法一起由白变黄或由黄变白，实际为 **{count.get('frame',0)}/49 对**。其余有 {count.get('constant',0)} 对四次同色、{count.get('mixed',0)} 对混合、{count.get('outside',0)} 对至少包含一种白黄以外的回答。每类至少 8 对的发现材料门未通过。将完整作答扩大到任意基本色，稳定随名字分开有 {all_words.get('name',0)} 对，同步随问法变色仍为 {all_words.get('frame',0)} 对。

{x['name']} 与 {x['peer']} 的资料花色是 {x['reference']} 和 {x['peer_reference']}。原模型在两问下均分别答 {x['actual']} 和 {x['peer_answer']}。六对稳定分出白黄的名字中，两名两问全部答对资料色的是 {v['white_yellow_name_both_correct']} 对。另把每对自己的两个实物参照色设为分差方向，在 {v['documentary_different']} 个资料异色对中，名字候选更新在两问下同时使 A 相比 B 更向 A 的资料色偏移的有 {v['documentary_both']} 对。这组事后分层可用来核对现实与读出的关系。

## 名字候选的失败条件

|问法|配对条件|对数|名字半差 RMS|两名共同更新 RMS|换问法后名字半差反向|
|---|---|---:|---:|---:|---:|
{table}

假设同一更新在 A 问一、B 问一、A 问二、B 问二的数值依次为 a、b、c、d。四者均值是共同更新，名字项为 (a−b+c−d)/4，问法项为 (−a−b+c+d)/4，交互项为 (−a+b+c−d)/4。四项可以精确还原四个原值。RMS 是先逐对平方再平均开方，避免正负号相消。按整对给另一问法的名字差随机换向 9,999 次，每次保留 80 处的最大统计量；问法扫描单独用同样的整对置换方式。这是依赖可交换性假设的发现筛选，结果来自已曝光材料。输出读出还混合了逐层归一化与组内拼写聚合；没有独立估计 QK、V/O、G、U 的因果贡献。

**本轮结论**：这批实测残差能把名字相关更新和问法共同造成的偏色分开定位，却缺少足够原题让两种解释各自预言相反的完整答案。未升级为跨家族预报或因果边。下一阶段先在其他已归档、有可追溯实物参照和不同问法的物类中，核查两种相反行为是否都出现，并对能独立划分的物类计数。常见物类既有绿灰局部干预仍按原范围登记。如果多个真实面板普遍只有分差变化，另行注册连续分差这一行为终点及其误差和负对照，完整换色另列。继续封存当前的独立题，避免用筛选出来的层反复调阈值。

运行 {st['run']}，父运行 {st['parent']}。flower_update_factors.py history、freeze、analyse 完成正式查重、冻结和原场分析。flower_update_review.py 用独立的四项矩阵重新计算全部两种颜色轴的 {v['updates']:,} 个更新，反向重建原值，并分批复核两个扫描的全部 160 个统计量和多重比较 p 值。中心科学审核以回执为准。

[同题逐层 3D 与竞争色原值]({PAGE}) · [原题、配对和模型完整输出](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(txt,encoding='utf8')


if __name__=='__main__':
    s,v,r=review();report(s,v,r)
