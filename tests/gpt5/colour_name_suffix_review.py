"""Review reconstructed source terms and render individual archived pairs."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from colour_name_suffix_value import OLD, SOURCE, rows, read, save
from fresh_identity_view import PAGE, render


def review(w):
    report = read(w/'conclusion.json')
    cases = rows(w/'case_results.jsonl')
    c = report['candidate']
    heads = [(28,6,0),(c['block'],c['head'],2)]
    assert len(cases)==192 and c['block']>0
    with np.load(OLD/SOURCE/'discovery-summary.npz',allow_pickle=False) as f:
        all_masses = f['mass']
    exact = []
    items = []
    names = ('注意力变化','值变化','总变化')
    for (block,head,role),key in zip(heads,('direct','post_name'),strict=True):
        start = block//5*5
        with np.load(OLD/SOURCE/f'source-values-B{start:02d}-{start+4:02d}.npz',allow_pickle=False) as f:
            z,p = f['bits'][block-start,:,head,role],all_masses[:,block,head,role]
        ij = np.asarray([[r['left'],r['right']] for r in cases])
        z,p = z[ij],p[ij]
        for i,r in enumerate(cases):
            record = r['heads'][key]
            np.testing.assert_array_equal(p[i],record['mass'])
            if record['decomposition'][0] is None:
                continue
            assert r['matched']
            zx,zy = z[i].astype(np.float64)
            px,py = map(float,p[i])
            ax,ay = zx/px,zy/py
            comps = [(py-px)*(ax+ay)/2,(py+px)*(ay-ax)/2,zy-zx]
            np.testing.assert_allclose([np.linalg.norm(v) for v in comps],record['decomposition'],atol=1e-7,rtol=1e-6)
        exact.append((z,p))
    np.savez_compressed(w/'selected-original-values.npz',
        ids=[r['case_id'] for r in cases],head_coordinates=heads,z=np.stack([x[0] for x in exact]),p=np.stack([x[1] for x in exact]),
        b39_units=report['units'],b39_gu_product=[r['b39_gu_product'] for r in cases])
    for r in cases:
        points = []
        for h,key in enumerate(('direct','post_name')):
            data = r['heads'][key]
            for j,val in enumerate(data['decomposition']):
                if val is not None:
                    label = f"{key} · B{data['block']}/H{data['head']} · {names[j]} {val:.8f} · p {data['mass'][0]:.8g} → {data['mass'][1]:.8g} · 输出投影后总距离 {data['out_projection_l2']:.6g}"
                    points.append([h,j,val,label])
        out = f"原答 {r['output_pair'][0]} / {r['output_pair'][1]}，参照 {r['reference_pair'][0]} / {r['reference_pair'][1]}。"
        context = f"第 {r['frame']+1} 问法。后继 token ID {r['token_id']}，零起点 {r['position']}。"
        match = '其余 token 与位置完全匹配。' if r['matched'] else 'token 或位置对照未过。'
        items.append(dict(id=r['case_id'],name=r['a']+' / '+r['b']+' · '+r['factor']+f" · 问法 {r['frame']+1}",
            aliases=[r['a'],r['b'],r['family']],text=out+context+match,points=points))
    render(w,items,'物名后继位置的注意力概率和原值',['0 直接读属名／1 读后继 token','0 注意力变化／1 值变化／2 总变化','128 个通道变化的 L2 距离'])
    main = []
    for frame in (0,1):
        for factor in ('genus','epithet'):
            pool = [r for r in cases if r['frame']==frame and r['factor']==factor and r['stage']=='comparison']
            main.append((frame,factor,pool))
    summary = []
    lines = ['|问法|只换哪一段|匹配对|后继值项中位数|后继注意力项中位数|后继 O 投影总距离中位数|直接属名 O 投影总距离中位数|',
             '|---|---|---:|---:|---:|---:|---:|']
    for frame,factor,all_pairs in main:
        need = [r for r in all_pairs if r['heads']['post_name']['decomposition'][1] is not None]
        stat = [float(np.median(v)) for v in [
            [r['heads']['post_name']['decomposition'][j] for r in need] for j in (1,0)]+[
            [r['heads'][k]['out_projection_l2'] for r in need] for k in ('post_name','direct')]] if need else [None]*4
        pairs = f'{len(need)}/{len(all_pairs)}'
        lines.append(f"|{frame+1}|{factor}|{pairs}|"+'|'.join('无' if v is None else f'{v:.4f}' for v in stat)+'|')
        summary.append(dict(frame=frame,factor=factor,n=len(need),metrics=stat))
    actions = '两种问法的方向一致。' if report['passes_comparison'] else '两种问法未共同复现方向。'
    effects = ['无' if r['effect'] is None else f"{r['effect']:.4f}" for r in report['comparison']]
    held_genus = [r for r in cases if r['factor']=='genus' and r['stage']=='comparison']
    same_answer = [r for r in held_genus if r['output_pair'][0]==r['output_pair'][1] and r['heads']['post_name']['decomposition'][1] is not None]
    example = max(same_answer,key=lambda r:r['heads']['post_name']['decomposition'][1])
    magnitude = example['heads']['post_name']['decomposition'][1]
    text = f"""# 回答颜色时，模型能从物名后的同一个 token 取出什么？

复用了同一 Qwen3-14B BF16 快照中已归档的 192 道原题。每次只换真实学名的属名或种加词，保持样本长度、位置和其余 token。{report['matched']}/{report['pairs']} 个配对完全匹配。这一分析允许区别模型在答案位置给后继词分配多少注意力，以及那个词到本层时已经携带了什么内容。

对答案位置和同一个来源，归档的 128 维向量记为 z，来源的注意力概率记为 p。在两端 p 都至少为 10⁻⁷ 时，V=z/p。两题的差满足 Δz=V 的两端均值乘 Δp，加上 p 的两端均值乘 ΔV。两项都是向量，长度可比较，不能相加当成总长度。单个后继 token 的 ΔV 来自它之前获得的上下文。多 token 属名的 V 是区间内的加权平均，变化还可来自区间内部的注意力重新分配。O 投影后的总写入距离直接取自原归档。两项相加复算通道向量的最大误差为 {report['errors_max']:.3g}。B0 上 {report['b0_same_token'][1]} 个可算比较中，相同后继 token 的 V 最大偏差 {report['b0_same_token'][0]:.3g}。

按家族分成 12 组用于排名、12 组用于复核。在两问法中均须至少 8 个家族具有四条有效对照。筛出后继词值随属名变化更大的 B{c['block']}/H{c['head']}，排名批的属名减种加词均值为 {c['score'][0]:.4f} 和 {c['score'][1]:.4f}。复核批的差分别为 {effects[0]} 和 {effects[1]}。{actions} 两批题目此前都已曝光，这里只检查同一批原场中的跨家族稳定性。

"""+'\n'.join(lines)+f"""

换属名时，B28/H6 直接从属名读到的写入变化，按 O 投影后的距离计，比 B{c['block']}/H{c['head']} 从后继词读到的变化大得多。这一比较衡量写入向量大小，对最终颜色的贡献还取决于方向和后续计算。

复核的 {len(held_genus)} 个属名对中，{len(same_answer)} 个换属后仍给同一个答案。{example['a']} 换成 {example['b']} 后，B{c['block']}/H{c['head']} 的后继词值项变化达 {magnitude:.4f}，两个回答都是 {example['output_pair'][0]}，两条实物参照都为 {example['reference_pair'][0]}。逐对保留实物参照、自由作答及末层候选八单元的 G、U 和乘积。改变后继位置的写入能否带动 B39 的颜色分差，仍需要原位阻断和恢复。

原绿灰 39 物类的档案只保存答题位置的整头输出、注意力概率和部分末层记录。俗名的三位置档案保存局部残差与末层 G/U，源位置的注意力及值缺失。两类资料无法复算同一条后继读写边。

如果下一轮用新物名检验预测，需让直接属名写入与后继写入对颜色得分给出可分辨的预测。先在同题冻结候选，按实际 O 投影后的残差剂量逐边比较两位置与等幅旋转，记录正交旁路、B39 G 和 U 的变化以及最终自由回答。之前 B28/H6 的条件没有通过新属行为门，当前发现不会改变其原判。

[逐对 3D](物品原值-3D.html) · [完整原题及结果](case_results.jsonl)
"""
    (w/'研究结果.md').write_text(text,encoding='utf8')
    save(w/'review-counts.json', dict(n=len(cases),example=example['case_id'],same_answer_genus=len(same_answer),
        changed=Counter(r['factor'] for r in cases if len(set(r['output_pair']))>1),
        confirmed=summary,verified_source_vectors=len(cases)*len(heads)*2,selected=c, causal=False))


if __name__=='__main__':
    review(Path(sys.argv[1]).resolve(strict=True))
