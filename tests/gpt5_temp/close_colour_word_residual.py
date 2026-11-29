"""Publish measured residuals and check same-question retrieval before appending the memo."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles, publish, finish
from colour_word_residual import OUT, PARENT, TITLE, WHY, read
from colour_residual_review import PAGE


def report():
    v=read(OUT/'conclusion.json')
    g=v['groups']
    c=v['controls']
    scores=g['all']['methods']
    gap=v['gap']
    rows=['| 比较条件 | 用本物对预测剩余变化 | 用另一属预测剩余变化 | 仅用条件均值预测原始变化 |',
          '|---|---:|---:|---:|']
    for label,values in [('仅按问法',c['frame']),('仅按首词，支持不足回退到问法',c['word']),
                         ('问法与真实首词',{k:scores[k]['rmse'] for k in ('own','peer','mean_only')}),
                         ('问法与乱序首词，19 次平均',c['shuffle'])]:
        rows.append('| '+label+' | '+' | '.join(f'{values[k]:.4f}' for k in ('own','peer','mean_only'))+' |')
    table='\n'.join(rows)
    subsets=['| 条件 | 对比条数 | 家族数 | 本物对误差 | 另一属误差 |','|---|---:|---:|---:|---:|']
    for k,name in [('all','全部'),*((f'F{i}',f'问法 F{i}') for i in range(3,7)),('all_exact','全部十个端点均有精确分组'),
                   ('any_fallback','至少一处回退'),('stable_word','目标两端实答首词相同'),
                   ('changing_words','目标两端实答首词改变'),('either_wrong','目标至少一端与资料不同'),
                   ('strict_match','目标及两种供体的两端实答均逐项匹配')]:
        s=g[k]
        subsets.append(f"| {name} | {s['n']} | {s['families']} | {s['methods']['own']['rmse']:.4f} | {s['methods']['peer']['rmse']:.4f} |")
    strata='\n'.join(subsets)
    text=f"""# {TITLE}

同一对物种在不同问法中引起的末层变化有可重复的部分。不同问法下，即使先扣除其他家族在相同问法、相同答词时的平均活动，用同一对物种的旧记录仍比用另一属准。单靠这些条件均值预测原始激活差反而劣于零预测，现有数据还不足以把重复的活动分解成物种记忆和答词习惯。

## 实际检验了什么

复用 Phase 3541 的 48 个独立四格家族。每家族有两属，两属各有带相同两个种加词的真实植物，各问六次，共 1,152 道无档案原题。源运行是 Qwen3-14B 首次生成前最后一个输入 token 的 B39 原场，读取下投影前 17,408 个 BF16 激活 Aᵢ=SiLU(Gᵢ)Uᵢ。继承原始输入、首词 ID、完整回答、部位和资料来源；本轮新增模型前向与干预均为零。四份父档技术回执及输入哈希已核对。此次新增信息是答词条件均值能否解释上一轮的跨问法预测优势。

同一属内按相同顺序比较两个物种。原始活动差 D=A右−A左；两端的条件均值差 C=μ右−μ左；剩余变化 R=D−C。μ 由 24 个发现家族估计，每家族先求均值再等权平均。同问法、同首 token 有至少 4 个家族时取该组；否则先用跨问法的同首词，再退到仅用问法。发现阶段估计每题均值时排除本家族。只用发现家族 F3、F4 的 96 条对比拟合全组缩放。预测 R 时取同物对或另一属的 F1、F2 实测 R 的平均再缩放。另 24 个家族的 F3–F6 共 192 条对比未参与拟合。这些题在旧研究已经开放，且本次计算 C 用到目标实际首词，属于事后条件分析。训练用问题上复用的结论不充当新物种、新盲题的事前预测。

## 四种控制与反例

下表用全层原值单位的均方根误差，先在家族内汇总再按家族等权，越小越好。仅按问法时，同一问法的两端均值完全抵消，精确复现上轮。乱序使用发现家族间 19 套无固定点的置换，每次整体交换四物种、六问法的答词标记，保留各问法词频和家族内重复模式。每次重新估计均值与缩放。

{table}

问法与真实首词条件下，本物对相对另一属误差降低 23.1%，相对零残差降低 22.7%；家族重抽的同时单侧下界分别为 0.1016 和 0.0793，四种目标问法均同向，主门通过。实际与预测剩余变化的平均方向余弦为 0.621 和 0.309。以两预测器绝对误差之差衡量，本物对的优势从 {gap['parent']:.4f} 变为 {gap['conditional']:.4f}，保留 {gap['retained']:.1%}（10,000 次整家族重抽，95% 区间 {gap['ci'][0]:.1%}–{gap['ci'][1]:.1%}，分母均为正）。

仅用 C 去预测 D，误差相对零预测上升 10.1%，相对乱序均值上升 1.8%，两项均未达到冻结的改善标准。19 套乱序的剩余优势在 0.1544–0.1908，本轮真实词分组得到 0.1474。即使知道答词，条件均值仍有抽样误差，属名、词形和连续选词倾向也可能留下共同变化。73.1% 的分母是两种预测器的误差差额，无法据此换算语义成分比例。

{strata}

576 个留出端点中 511 个有同问法同首词的精确支持，63 个回退到同词，2 个回退到仅问法。发现端分别为 463、87、26 个。10 个端点均有精确分组的 106 条对比（15 家族）也通过预注册门，残差预测改善 19.4%，单侧家族下界 0.0741。这检验了均值的估计条件。真正要求两种供体和目标端点首词完全匹配的仅 4 条，全部来自同一家族，且无目标改词例，这项门要求 24 条和 12 族。另一个证明实物记忆所需的门要求至少 24 个独立合格实物对；符合双来源佐证、实物异色且两端都答对的仍为 0。两道门持续未过。

*Centaurea aspera* 与 *C. decipiens* 在第六问两端均有紫色参照，模型分别答 purple、blue。答前位置均为 61（token 271），B39 单元 6914 原值 528、342，实测差 −186。相应训练均值 306.92、455.80，均值差 +148.88，实际剩余变化 −334.88，而本物对两问仅预测 −51.19。*Stackhousia monogyna* 与 *S. umbellata* 第五问均答 yellow，参照分别是白和黄。同一单元实际剩余变化 +4，本物对预测 +61.36，另一属预测 −0.69。此题的全层误差 0.7529、0.3301，另一属更准。最大误差的单元可能反映模型偏好或响应幅度；要把一个单元和物体颜色记忆关联，还需要作用方向、合适对照和跨物种证据。

独立按题号重新计算 37 组留出均值、发现端逐家族排除的均值、两个最小二乘缩放值、全部 192 条对比的 11 个预测量、最坏单元及严格匹配条件。误差复算最大偏差为 {read(OUT/'validation.json')['maximum_rmse_error']:.2g}。浏览器抽查两种反例、严格同词题、供体与发现题的原值、均值、实际与预测残差、完整作答、点选与空查询。所有单元共用原生索引。[逐题原值与残差 3D](物品原值-3D.html) · [原题和原答](case_results.jsonl)

下一步在发现家族拆开平方误差之差，冻结给同物对预测带来较大收益的单元与等预算对照，在其他家族分别算原始和剩余变化的预测收益、被剔除单元后的剩余收益及方向翻转。用同层同方差单元检验是否仅仅由大幅值解释。这里回答可重复信号分布在哪些单元；要进一步解释真实知识，仍须补足有双来源参照且输出匹配的独立物对，并通过原模型干预。
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')


def archive(token):
    assert read(OUT/'browser.json')['questions']==1152 and not read(OUT/'browser.json')['errors']
    report()
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'residual-edges.jsonl':'evidence','held-means.npz':'evidence','fit.json':'evidence',
                         'native.npz':'native_field',Path(__file__).name:'reproducibility'}
    publish(OUT,WHY,roles,['colour_word_residual.py','colour_residual_fit.py','colour_residual_evaluate.py',
        'colour_residual_review.py','colour_residual_view.html','test_colour_residual_view.cjs','colour_factor_view.py',
        'colour_factor_view.html','epithet_pair_view.html','epithet_repeat_score.py','colour_community_fields.py',
        'colour_unit_community.py','colour_activation_readout.py','build_object_colour_index.py'],token)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):
                lookup(q['name'])
            hits=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3235,TITLE,PAGE)
