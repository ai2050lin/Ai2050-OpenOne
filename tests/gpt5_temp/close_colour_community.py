"""Publish archived-field co-attribution results and verify same-case retrieval."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles, finish, publish
from build_object_colour_index import lookup
from colour_unit_community import OUT, TITLE, WHY, read
from colour_community_view import PAGE


def report():
    c=read(OUT/'conclusion.json');q=read(OUT/'validation.json');b=read(OUT/'browser.json')
    f=read(OUT/'frozen-edges.json')
    assert not b['errors'] and b['cases']==q['cases']==c['cases']
    table=['|B39 单元对|发现共同入选|留出实见 / 按边际期望|留出允许范围|相对独立基线 Brier 改善|',
           '|---|---:|---:|---:|---:|']
    for e,v in zip(c['outcomes'],q['stratum_bounds']):
        assert e['pair']==v['pair']
        table.append(f"|{e['pair'][0]} + {e['pair'][1]}|{e['discovery']}|{e['observed']} / {e['expected']:.2f}|{v['lower']}–{v['upper']}|{e['brier_gain']:+.4f}|")
    body='\n'.join(table)
    doc=f"""# {TITLE}

若某两个单元在许多颜色题上同时出力，知道它们各自多常出力、模型最后说的是哪个词以后，还能不能预测它们会额外结伴？本轮复用原生激活和真实选词，把历史上抽 128 组随机激活预测绿灰分差的问题，推进到逐题、逐单元、有正负方向的共同归因。先查正式中心的新方法、Goodfire 社区、绿灰、自然语料与 next-token 等记录。现有两条自然语料普查登记的边界为 B0–B17，查询时仍为 running、未返回正式产物清单。已验证另四份本轮用到的原场或词表父档回执。旧的 32 单元切片、组均数和早层自然语料普查不能还原末层逐词全宽归因；开放的整层采集可以。封存的 192 道花名确认题继续封存。

## 每个分数怎样算

取首次生成前最后一个输入 token，读取 B39 的原生门控乘积 A，共 17,408 个单元，以及该块写完后的残差 y。用这次实际首词 t 的对数概率作为目标，既保留支持也保留抑制该词的单元。令 p 为全词表分布，W 为输出词表矩阵，γ 为最后 RMSNorm 的增益，d=5120，r=√(y·y/d+ε)，b=γ⊙(Wₜ−ΣᵥpᵥWᵥ)。每个分数

> sᵢ = Aᵢ · Wdown[:,i]ᵀ · [b/r − y(y·b)/(d r³)]。

这是在真实 BF16 状态处对舍入采用连续近似的一阶局部灵敏度。全词表归一化包括其他词对目标的竞争。操作未关闭单元，不能由此推算删掉单元后的完整回答。本项目只取单层、前八个正向单元作较小范围的配对筛查；Goodfire 的神经元社区原法基于大量语料、频率校正和团组因果检验。[Goodfire 原始方法](https://www.goodfire.com/research/neuron-communities)

花名有 196 道公开题，物名照片面板有 132 道直接问色和 264 道同物名显式 A/B 码表对照，矿物有 106 道直接问色。每道均保留原题与实际首词，只有花名 196 道留有完整原答。算得 {q['values']:,} 个全宽带符号估计值。CPU 重放全部 698 个首词 ID 一致，684 道同时通过数值门；其余 10 道物名题和 4 道矿物题的拼写组分数超过 0.0001 容差，最大偏差 {q['largest_pool_error']:.5f} logit，原值与原因保留。六个实测点另用沿写入方向的微小扰动独立核对末层归一化导数和全词表加权，最大绝对分差 {q['derivative_max']:.2g}。14 个合格读出存在原生并列最高。花名采用归档的全词表概率，其余端点用 CPU 重建并核对实存首词及词组分数，后者缺逐词表逐项的完整独立真值。

## 配对能否跨家族与问法复现

按照片物名义项、成对植物属名及矿物结构族隔离发现与留出，每族只选一个代表物名。选成员只用发现半区的问法一，先冻结 8 条边，再计算留出半区的问法二。统计在同一来源、同一个真实首词 ID 内完成。两部分各至少四个独立家族的同格才能用于复核。满足条件的有 40 个留出家族，常见物灰 10、绿 21，花名白 9。矿物没有足够的对应格。用 999 次同格行重分配保持每题八个位置和每单元入选次数，八条边一起做多重比较校正。Brier 增量是用发现期共同入选概率，相对于两个独立频率乘积，在留出题的预测改善；该项条件在已知实际首词上。原验证材料已在旧研究公开，本次只保证这些家族没参加本次选边。

{body}

**0/8 条边通过。** 留出家族数量过门，但固定每个词内的边际次数以后，八对中七对的共同入选次数只剩一个可能取值。3922 与 5556 同时出现 11 次，给定单元频率后必定出现 11 次。1132 与 1591 是唯一还能检验额外结伴的配对，允许 0–4 次，观察到 3 次；保行列边际置换的单侧 p=0.328，校正后 1。另按只固定这两列的精确超几何分布复核，单侧尾概率约 0.535，两种零模型约束不同。八对仅一对的预测误差小幅改善 0.00038，亦未达到配对门。因此当前证据能定位反复参与选词的单元，无法宣称这八对已形成能独立复现的色词社区，也不能从七个没有统计区分力的结果否定存在社区。

同物名的 31 组对照中，三对单元在直接报色时比给出码表时更常共同入选，差值的逐对名义 95% 区间下界大于零。实际 62 个码表首词全部是冒号，模型当时既未报颜色，也未按要求报字母。这个对照能提示颜色词与格式输出的差别，无法证明颜色记忆专属。直接问色也出现非基本色首词，例如矿物输出“ down”52 次。它们均保留，不能充当同一物名被问另一种属性的匹配对照。照片原记录的 lettuce 对应 boodle.n.01（钱财的俗称）；该题答绿，单靠题面无法辨明模型想的是钱还是蔬菜。不能按这一例推论蔬菜记忆。物体身份记忆的 24 个独立物对门没有被此项分析替代。

## 逐题复核与下一步

可在 3D 按题或物名检索，旋转或点选每个 B39 单元，分别看归档激活和本轮估计的归因。坐标为编号、归因和激活的展示方式。复核花名 Hebecarpa obscura、物名 lettuce 和矿物 anilite 的原题、输入位置、token、所选单元的原值；验证缺全答、输出复核失败和空查询。各题独立缩放，不用图上距离比较不同物名。模型新前向及原生干预均为 0。技术登记初次因将多份复用材料编成全新采集身份被中心拒绝，在运行前沿用原物名采集键，另两类材料登记其父回执；科学规则、冻结材料和阈值相同。[全宽归因与激活 3D](物品原值-3D.html) · [逐题原答与候选边](case_results.jsonl)

下一轮优先问为何高频单元在同一色词下几乎必然出现。把 sᵢ 区分为由该物名引起的活动 Aᵢ 和最后读出对该活动的敏感度 gᵢ。在相同输出 token 与来源内用其他物名估计平均 A 与平均 g，分别替换一个因子，在留出家族预报连续的带符号分数和真实错例。两个因子随对象变化都需要保留的程度，比重复调整前八名更有区分力。若没有合格、无提示的其他属性原场，先登记所缺层位。涉及实际调用与记忆存放的论断仍要另过行为、独立复现和原模型干预三关。
"""
    (OUT/'研究结果.md').write_text(doc,encoding='utf8')


def archive(token):
    report(); roles=common_roles()
    for n in ['sources.json','frozen-edges.json','discovery-derivative-check.json','holdout-derivative-check.json','null.npz']:
        roles[n]='evidence'
    for n in ['discovery-fields.npz','holdout-fields.npz']:
        roles[n]='native_field'
    for n in ['discovery-rows.jsonl','holdout-rows.jsonl']:
        roles[n]='reproducibility'
    shutil.copyfile(__file__,OUT/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    publish(OUT,WHY,roles,['colour_unit_community.py','colour_community_fields.py','colour_community_graph.py',
            'colour_community_review.py','colour_community_view.py','colour_community_view.html','test_colour_community_view.cjs',
            'build_object_colour_index.py'],token)


def complete():
    for item in read(OUT/'view-check.json')['examples']:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(item['name'])
        hits=[json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert any(r['case']==item['case'] and r['model_measured'] is True for r in hits)
    finish(OUT,OUT,3230,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        complete()
