"""Archive the measured contrast repeatability, negative controls, and portable replay."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,publish,finish
from epithet_wording_repeat import OUT,TITLE,WHY,read,lines
from epithet_repeat_review import PAGE

def report():
    v=read(OUT/'conclusion.json');groups=v['groups'];m=groups['all']['methods'];fit=read(OUT/'fit.json')
    e=[r for r in lines(OUT/'pairs.jsonl') if r['is_held']];src=read(OUT/'sources.json')
    family_ids={r['family'] for r in e}
    wins=sum(r['scores']['own_scaled']['rmse']<r['scores']['peer_scaled']['rmse'] for r in e)
    positive=sum(sum(r['scores']['peer_scaled']['rmse']-r['scores']['own_scaled']['rmse'] for r in e if r['family']==f)>0 for f in family_ids)
    table='| 供体与计算方式 | 全部 | F3 | F4 | F5 | F6 | 平均方向余弦 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for key,label in [('zero','零变化'),('peer_first','另一属，仅 F1'),('own_first','本物对，仅 F1'),('peer','另一属，两问原幅值'),
        ('own','本物对，两问原幅值'),('peer_scaled','另一属，两问训练缩放'),('own_scaled','本物对，两问训练缩放'),('common','两属四个供体平均')]:
        values=[groups[k]['methods'][key]['rmse'] for k in ('all','F3','F4','F5','F6')]
        cos=m[key]['cosine'];table+='| '+label+' | '+' | '.join(f'{x:.4f}' for x in values)+' | '+(f'{cos:.3f}' if cos is not None else '无')+' |\n'
    report=f"""# {TITLE}

**在这批开放题上，末层全宽激活差能跨问法部分重现。** 两种供体问法都使用同一个物对时，四种其他问法的预测误差均低于另一属、相同种加词的等预算预测。要求两种供体以及目标实际说出的首词全部匹配后，只有一个独立家族可比。现有资料不能把这一优势完整归给物种身份。

## 用哪两次运行预测哪次运行

先在正式中心查重并核对七个父档回执，包括六问法运行、属名来源、B39 同词归因、末层提前预测、上一轮 B8 种名线性预测。旧六问法实验主要预测整组回答是否严格随属名变化；上一轮预测从种名末位 B8 出发。本轮的供体是同一对真实物种另外两次回答之前已经测出的整层活动，目标也是连续的活动变化。这个设计是同一物种的跨表述预测，不能用于声称模型事先知道一个陌生物名的颜色。

只取上一轮已开放的 48 个独立四格家族，每格四种真实植物、各有六种问法，共 1,152 道无提示原题。通过已准入的家族题号筛选后才解析内容，原生分片按具体行读取。已知旧题 384 道，全部核对实际输入、token 和 17,408 个 BF16 值与上一轮逐位一致；另外 768 道来自同一模型和 tokenizer 快照的六问法原场。没有新增模型生成或干预，没有使用余下 24 族或另一套封存题。

固定属名和问法，定义 D(g,w)=A(第二种加词)−A(第一种加词)。A 是预测首词前最后一个输入 token 的 B39 门值乘积，共 17,408 个单元。用 F1 和 F2 的 D 取平均得到 V。对同一物对的 F3–F6，预测为 αV。对照改用同一个四格中另一属的 V，两种种加词、顺序和供体问法完全相同。24 个发现家族用 F3/F4 估计全组一个缩放常数 α=clip(Σ V·D / Σ V·V,0,1.5)；本物对 {fit['own']['coefficient']:.4f}，另一属 {fit['peer']['coefficient']:.4f}。另 24 个家族的四种目标问法产生 192 条边，不参与参数拟合。供体清单和缩放值在目标评分前落盘。原始幅值、单问、零与需双倍供体数的共同平均另列。

## 提前冻结的检验结果

表内误差为整层有符号变化的均方根误差，由独立四格家族等权汇总，越小越准。重复问法不增加独立家族数。

{table}

本物对相对同样经过训练缩放的另一属，误差降低 **{100*v['comparisons']['peer_scaled']['relative']:.1f}%**；相对零变化降低 **{100*v['comparisons']['zero']['relative']:.1f}%**。两个配对改善的同时单侧 95% 下界分别为 {v['comparisons']['peer_scaled']['lower']:.4f}、{v['comparisons']['zero']['lower']:.4f}，10,000 次整家族重抽。四种问法同向，未缩放的两问供体在两个预定问法半区也都更准，主门通过。分到个别比较，{wins}/192 条边和 {positive}/24 个家族的平均误差更小。进一步作双重差，即同一对种加词在两属引起的变化之差，本物对缩放预测相对零的平均误差改善 {100*v['interaction_vs_zero']['relative']:.1f}%，单侧家族区间下界 {v['interaction_vs_zero']['lower']:.4f} 个绝对误差单位。

## 答词一致时还剩多少证据

在 192 条目标边中，36 条的两端实际首词不同，156 条首词相同。对这两组分别按各组内家族等权，本物对/另一属的误差为 0.4752/0.7746 和 0.3151/0.4994。这里只固定了目标两端的关系；两种供体在前两问中说什么仍可能不同。两个供体属在 F1、F2 中的两端首词均逐项一致的仅 8 条（1 族），184 条不满足。有 4 条连目标问法的实际首词也匹配，全出自同一族；此时误差 0.3322 与 0.3329。门要求 24 条、12 族且改善至少 5%，未通过。一个家族的重抽不能估计跨家族不确定度，严格匹配且目标两端换词的样本为 0。外部资料两端均获独立佐证、应异色且两端模型答对的合格家族仍为 {v['physical_families']}/24。

*Monteverdia guyanensis* 与 *M. sprucei* 在 F1、F2 以及目标 F6 的回答都是前者 yellow、后者 white；资料参照分别为绿、黄。B39 第 6914 单元，F1 两端为 252、230，F2 为 214、96。供体平均预测 −70，训练缩放后 −66.70；F6 实测却从 215 到 296，差 **+81**。相同的两种输出也允许一个单元的方向翻转。另有 *Mentzelia humilis* 与 *M. micrantha* 的 F6：本物对、另一属、目标的两端均答 yellow，资料分别为白、黄。这里另一属预测的误差 0.1836，优于本物对的 0.3903。逐题档案保留改答、稳定答错以及另一属更准的情况。

## 可以解释到哪一步

上一轮 B8 的有限线性读出没过门；本轮表明预测目标中确有可跨问法重复的部分。当前证据支持典型选词相关的末层活动可重现，尚未量化物体身份、属名词汇特征、两端输出偏好各解释多少。两轮所用的预测信息和目标问法有所不同，不能把两轮误差相减当作某个层的因果贡献。

独立用最小二乘重算训练缩放，逐一检查全部 192 条留出边、各方法的最坏单元、96 个双重差及掩码。绝对误差复算最大偏差 {read(OUT/'validation.json')['maximum_rmse_error']:.2g}。可在 3D 原题中点选所有单元，查看左右两端原值、两种供体两道问法的原始活动、实际和预测差，或查看发现题缺少留出预测的原因。[物种、问法与原值 3D](物品原值-3D.html) · [实际提问与完整回答](case_results.jsonl)

下一步检验共同选词能解释多少重复性。仅用发现家族估计在同一问法下、模型选出同一个首词时的平均 B39 活动，把可由这些平均值解释的成分与剩余成分分开。在留出家族检验同物对的剩余变化是否比另一属的剩余变化更可迁移，并与保留词频的伪分组、只按问法平均、训练缩放及零残差比较。用到目标实际首词的分析明确标记为事后条件估计。原先严格匹配的一个家族持续保留，不把统计扣除当作补足了真实物对。
"""
    (OUT/'研究结果.md').write_text(report,encoding='utf8')

def archive(token):
    report();assert read(OUT/'browser.json')['questions']==1152
    shutil.copyfile(__file__,OUT/'close_epithet_repeat.py')
    roles=common_roles()|{'pairs.jsonl':'evidence','interactions.jsonl':'evidence','sources.json':'reproducibility','fit.json':'evidence',
        'frozen-forecasts.jsonl':'evidence','native.npz':'native_field','close_epithet_repeat.py':'reproducibility'}
    publish(OUT,WHY,roles,['epithet_wording_repeat.py','epithet_repeat_measure.py','epithet_repeat_score.py','epithet_repeat_review.py',
        'epithet_early_pair.py','epithet_repeat_view.html','epithet_pair_view.html','colour_community_fields.py','colour_factor_view.py',
        'colour_factor_view.html','colour_unit_community.py','build_object_colour_index.py','test_epithet_repeat_view.cjs'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for e in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(e['name'])
            hits=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
            assert len(hits)==6 and any(h['case']==e['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3234,TITLE,PAGE)
