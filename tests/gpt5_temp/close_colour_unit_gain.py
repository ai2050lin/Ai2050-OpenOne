"""Publish coordinate-level errors, verify retrieval, append one research entry."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,publish,finish
from colour_unit_gain import OUT,TITLE,WHY,read
from colour_gain_review import PAGE

def report():
    d=read(OUT/'conclusion.json');v=read(OUT/'validation.json')
    raw,res=(d['fields'][k] for k in ('raw','residual'))
    table=['| 冻结单元数 | 原始活动差的收益 | 占全层 | 扣除均值后的收益 | 占全层 |','|---:|---:|---:|---:|---:|']
    for k in ('1','4','16','32'):
        a,b=raw['budgets'][k],res['budgets'][k]
        table.append(f"| {k} | {a['top']:.2f} | {a['net_share']:.1%} | {b['top']:.2f} | {b['net_share']:.1%} |")
    table.append(f"| 17,408 | {raw['net']:.2f} | 100% | {res['net']:.2f} | 100% |")
    table='\n'.join(table)
    a,b=raw['budgets']['32'],res['budgets']['32']
    ftable=['| 目标问法 | 原始：32 单元 / 其余 | 扣均值：32 单元 / 其余 |','|---|---:|---:|']
    for w in ('3','4','5','6'):
        aa,bb=a['by_frame'][w],b['by_frame'][w]
        ftable.append(f"| F{w} | {aa['top']:.1f} / {aa['rest']:.1f} | {bb['top']:.1f} / {bb['rest']:.1f} |")
    ftable='\n'.join(ftable)
    body=f"""# {TITLE}

**17,408 个单元里，发现期选定的 32 个在留出家族上占原始预测净收益的 51.6%，扣除同词均值后占 44.6%。其余 17,376 个单元合起来，在四种问法里都仍有正收益。** 同物种对的预测优势很不均匀，但“前 32 个稳定承担多数”和“超过高方差单元能解释的部分”两项冻结检验均未过门。

## 测量对象与计算方法

正式中心查重后复用 Phase 3541、3542 的无档案原题、预测和全宽原场；同时核对早期 B8 预测和单元共同归因两个父运行的回执。相同方法编号无命中。前者衡量整层预测误差，其他材料衡量梯度、随机单元预测或最差坐标，这一轮要查明同物对相对于另一属的预测改善来自哪些坐标。Qwen3-14B 的原场取自首次输出前的最后一个输入 token，单元活动 Aᵢ=SiLU(Gᵢ)Uᵢ，读出位于 B39 下投影之前。复用 1,152 道已公开于项目研究者的原题，无新增模型运行。每个研究家族包含两属，每属各两种，两个种加词相同、方向相同，各有六种问法。

固定一个物种对，把第一物种换成第二物种对单元 i 引起的有符号变化记为 tᵢ。两种口径分别采用原始变化，及扣除对应问法、实际首 token 典型活动后的变化。使用前两种问法时同一对物种的旧变化预测，记为 oᵢ；使用另一属相同两个种加词时的预测记为 pᵢ。所有预测器和缩放值沿用父运行。每道比较上单元 i 对预测改善的账目为 bᵢ=(tᵢ−pᵢ)²−(tᵢ−oᵢ)²。正数表示同物对更准，负数表示另一属更准。各单元的 bᵢ 可以相加，得出两种预测的全层平方误差之差。上两轮的 0.2015 和 0.1474 是平均均方根误差之差，两者经过开方，不能拆成这张表里的单元份额。比较涉及同一物种在其他问法中的实测活动；扣均值还用了目标题的实际首词。

24 个发现家族先前只用 F3、F4 拟合全局缩放。此次只从发现家族 F5、F6 的 96 条对比按平均有符号收益排名。估计发现端的每个问法、首词均值都排除本家族。前 1、4、16、32 名、方差最大集合、128 套随机对照及 128 套方差匹配对照在留出计算前写盘。名单 SHA-256 为 {d['frozen_sha256']}。另 24 个家族、四种目标问法的 192 条对比只用于核对；这些原题在旧研究已曝光，不能算新锁箱。每个家族等权，保留每题实际原答和参照色。

{table}

原始活动差的前四名是 6914、9191、5556、15540，扣均值后的前四名是 6914、9191、5556、2711。两套 32 单元名单重合 {len(set(a['units'])&set(b['units']))} 个。6914 单独占两种口径收益的 23.5%、19.2%，但它也正是两个发现集上方差最大的坐标。在留出 192 条中，它的原始收益有 124 条为正、68 条为负，扣均值后为 114 正、78 负；它还分别有 126、136 次成为同物对预测误差绝对值最大的单元。误差很大和相对另一属预测得更好可以同时发生。

{ftable}

## 多数收益、高方差替代解释与其余单元

原始口径 32 单元收益减去全层一半收益，在整家族重抽下的校正单侧下界为 {a['majority_lower']:.1f}；扣均值口径为 {b['majority_lower']:.1f}。原始口径去掉不同单个家族后，份额在 {a['min_loo_share']:.1%}–{a['max_loo_share']:.1%}；扣均值后在 {b['min_loo_share']:.1%}–{b['max_loo_share']:.1%}。均未确认稳定超过一半。余下单元两种口径的平均收益分别为 {a['rest']:.2f}、{b['rest']:.2f}，下界 {a['rest_lower']:.2f}、{b['rest_lower']:.2f}；四问法均为正，在 24、23 个家族上同向，剩余收益门通过。这是把预测误差按坐标拆账，没有从原模型移除这些单元。

两套 32 单元名单都胜过 128/128 套不匹配方差的随机集合。仅用发现端目标变化方差挑 32 个单元，原始收益 {a['largest_variance']:.2f}、扣均值后 {b['largest_variance']:.2f}；分别与收益名单重合 {a['variance_overlap']}、{b['variance_overlap']} 个。原始收益名单略胜方差名单，扣均值后四问法均由方差名单占优。排除入选单元并逐项找方差比在 0.8–1.25 内的最近对照，只配到原始 {a['nearest_count']}/32、扣均值 {b['nearest_count']}/32，6914 两种口径都没有合格替身。原始可配子集的收益 {a['nearest_left']:.2f}、匹配对照 {a['nearest_control']:.2f}，配对下界 {a['nearest_lower']:.2f}；扣均值子集 {b['nearest_left']:.2f}、对照 {b['nearest_control']:.2f}，下界 {b['nearest_lower']:.2f}。这些子集无法代表未配上的高幅单元。未降低匹配门槛。

对所有家族先平均、再逐坐标按正负拆分，原始正收益总和 {raw['positive']:.3f}，负收益总和 {raw['negative']:.3f}，有 {raw['negative_units']} 个单元为负。扣均值后分别为 {res['positive']:.3f}、{res['negative']:.3f}，有 {res['negative_units']} 个为负。平均会掩盖单题正负抵消；192 条对比里，32 单元组的合计收益为正的只有原始 {a['positive_edges']} 条、扣均值 {b['positive_edges']} 条。

## 两个方向相反的原题

*Centaurea aspera* 与 *C. decipiens* 第六问的资料均为紫，模型答 purple、blue。6914 的 A 原值 528→342；扣除训练均值后的实际变化 −334.88，同物对预测 −51.19，另一属预测 −22.04。两种预测都低估变化，但同物对的平方误差小 17,385.25。这里即使对错误的花色答案也能观察到很大的正收益。

*Cybianthus guyanensis* 与 *C. sprucei* 第六问的参照色为白、绿，模型答 white、blue。6914 原值 212→141，扣均值后实际差 −284.17，同物对预测 −1.61，另一属 −19.21。6914 的收益为 −9,636.88；32 单元合计 −12,108.31，全层 −10,793.32。这一次截取该小组会放大同物对预测的劣势。严格匹配两种供体和目标首词的仍只有 4 条、1 个家族；有独立双来源现实佐证、近类异色且两端答对的合格家族仍为 0/24。

用与直接平方相减等价的乘积式 (oᵢ−pᵢ)(2tᵢ−oᵢ−pᵢ) 从原生 BF16 值和两端均值独立复算，逐条核对全部 192 个全层总量、四档名单及极值；总量最大绝对偏差 {v['max_total_error']:.2g}，逐单元留出均值最大偏差 {v['max_mean_error']:.2g}。3D 可按物名或题号打开，选择原始或扣均值口径，查看每个单元的两端原值、预测、收益、发现排名、首词和完整原答。浏览器实测反例、严格匹配题、发现题无留出评分、空检索及点击选点。[逐单元预测收益 3D](物品原值-3D.html) · [原题和模型原答](case_results.jsonl)

下一步检验这些活动差经过 B39 真实下投影后还有多少优势。各 MLP 单元写入不同的残差方向，两个很大的活动差可能相互抵消。复用本轮冻结的两个名单及补集，比较预测误差经真实 Wdown 后的总能量、各部分和交叉项，使用仅按列范数加权的对照；先核对权重快照和原生写入的数值边界。这一步能把研究从“哪几个单元的数值可重复”推进到“哪些残差写入可重复”。原模型必要性、实物颜色记忆和跨属性推广各自沿用原门。
"""
    (OUT/'研究结果.md').write_text(body,encoding='utf8')

def archive(token):
    assert read(OUT/'browser.json')['cases']==1152 and not read(OUT/'browser.json')['errors']
    report();shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'frozen-units.json':'evidence','edge-results.jsonl':'evidence','unit-summary.npz':'evidence',
                         'native.npz':'native_field',Path(__file__).name:'reproducibility'}
    publish(OUT,WHY,roles,['colour_unit_gain.py','colour_gain_measure.py','colour_gain_evaluate.py','colour_gain_view.js','colour_gain_review.py',
        'test_colour_gain_view.cjs','build_object_colour_index.py','colour_residual_fit.py','colour_word_residual.py','colour_community_fields.py',
        'colour_unit_community.py','epithet_repeat_score.py'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3236,TITLE,PAGE)
