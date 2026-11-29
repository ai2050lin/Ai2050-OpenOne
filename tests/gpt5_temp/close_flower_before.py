"""Publish and read back the registered pre-write prediction comparison."""
import json
import shutil
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from flower_before_write import OUT,TITLE,WHY,lines,read
from flower_before_review import PAGE
from close_sibling_capacity import common_roles,publish,finish
from build_object_colour_index import lookup

def report():
    result=read(OUT/'conclusion.json')
    rows=lines(OUT/'case_results.jsonl')
    groups=result['groups'];all_=groups['all'];changed=groups['changed'];v=read(OUT/'validation.json')
    assert all_['n']==196 and changed['n']==16 and len(rows)==196
    table='| 可用信息 | 方法 | 全部 196 题 RMSE | 改词 16 题 RMSE | 全题平均方向余弦 |\n|---|---|---:|---:|---:|\n'
    for role,key,label in [('训练','zero','全零'),('训练','mean','按写入前首选词取训练题平均归因'),
        ('写入前','one','只取第一竞争词'),('写入前','four','前四个竞争词'),('写入前','sixteen','前十六个竞争词'),
        ('写入前','full','全词表竞争'),('写入前','learned','改用训练校正的预测词'),
        ('辅助','measured_A','全词表竞争并给本题实测 A'),('事后','known_target','给出实际最终首词'),
        ('事后','known_and_A','给出实际最终首词和实测 A')]:
        m=all_['metrics'][key];c=m['cosine']
        table+=f"| {role} | {label} | {m['rmse']:.6f} | {changed['metrics'][key]['rmse']:.6f} | {c and format(c,'.3f') or '无'} |\n"
    report=f"""# {TITLE}

检索既有的学名首词预测、末层原生词表读出及两轮 B39 归因档案。以花名全词表原场为采集父档。以前已经知道写入前后词表第一名在 196 题中相同 180 次、不同 16 次。这次新增的量是：只给答案形成前的信息，预测每个单元对最终实际首词的连续归因，误差有多大。全过程在 CPU 复用 Qwen3-14B 固定快照，新增模型生成、GPU 运行和原生干预均为零。192 道封存题保持封存。

## 什么时候做预测

每个开放属名家族含两个物种，各有两种问法，共 49 族。按冻结哈希对半分族。每道题只用另一半家族的另一种问法拟合；四格轮换，196 道原题各得一个预测。两个问法和所有原题均在历史研究中公开过。训练端按写入前首选 token 计算平均激活 A 和平均端点归因，同词少于四族时回退到该训练折总体（{sum(r['fallback'] for r in rows)} 题）。同一道题或同族的另一问法不会进入自己的训练折。

令 x 为最后一个输入 token 经过 B39 注意力、尚未加上本块 MLP 输出时的残差，u 是在 x 上按原生词表读出的第一名。最终实际生成的首词 t 在评分时才揭晓。预测每个单元的分数 ŝᵢ = 平均 Aᵢ × Wdown[:,i]ᵀ ∇ₓ log p(u|x)。端点实测状态的一阶归因为 sᵢ = 本题 Aᵢ × Wdown[:,i]ᵀ ∇ᵧ log p(t|y)，y 是写入后的原生残差。两个梯度均含最后 RMSNorm 的导数与词表竞争。候选词数分别为目标加 1、4、16 个对手或 151,936 全词表；每档只用本档词重新归一化。增加对手会改变竞争方向与总概率质量，两者尚未拆开。已知最终词的两档只用于诊断目标选择误差。给出本题 A 时已经看到该 MLP 内部的中间计算。

## 预报首词

直接沿用写入前第一名，196 中命中 180。取前四个候选，用训练家族的平均分数改变量重排，命中 {all_['learned_hits']}，两种问法分别从 91/98、89/98 降至 85/98、82/98。它抓到 16 次改词中的 1 次，同时把 14 个原本猜对的答案改错。家族重抽的单侧命中改善下界 {result['choice_lower']:.3f}。唯一抓到的 *Crossandra fruticulosa* 从 orange 改说 yellow，资料参照恰为 orange：猜到模型会说什么与实物答案分别计分。共有 12 题至少一端并列；两端唯一且实际改词的九题，在两问法只有 4、5 个独立家族，低于每问法 8 族的冻结门。

## 预报各单元的归因

每题在 17,408 个带正负号的分量上计算均方根误差，再按家族等权平均。分数小表示绝对值预测更接近。零预测虽有较低绝对误差，却不能预测方向。逐题另存强作用单元的符号、向量方向余弦与最大错误。

{table}

全词表写入前预测比同词平均、第一竞争词和全零的绝对误差分别高 50.5%、43.7%、61.4%，三项改善的校正单侧下界均为负。两种问法方向一致。归因和首词两个主门均未通过。写入前全词表模型对绝对作用最大的单元猜对符号 {round(196*all_['metrics']['full']['strong_sign'])}/196，训练平均为 {round(196*all_['metrics']['mean']['strong_sign'])}/196，单看符号会错过连续幅度上的失败。

对 16 道改词题，若事先把真正最终首词交给算法，全词表法从 0.008202 降到 0.003258；再提供本题中间激活，误差为 0.002621。纯写入前预测只能使用当时的目标，事后改目标的收益不能算作提前找到答案。在 180 道首词稳定的题上，第一竞争词误差 0.001506，全词表为 0.002410。缺少归一化前后竞争尺度及方向改变的解释，换算法或尺度仍可另行检验。本轮没有比较所有可能的提前预测方法，也没有估计颜色记忆在参数中的位置。

*Kalanchoe spathulata* 第一问，写入前黄词与另一词同分第一，最后回答 pink，外部参照黄。此题第 5605 单元预测 +0.62636，实际端点归因 −0.15919，是这批全词表预测绝对错误最大的单元。*Graderia scabra* 第二问从唯一第一 yellow 改到唯一第一 white，外部参照粉；预报实际白色时的单元全宽误差 0.008804，事后给出白词可降至 0.002800。108 题的归档答案色与资料参照有别，原答均可查。个别单元和题目的失败不能推出固定的颜色专属单元。

## 复核与后续

原生激活、输入和最终残差按逐题 ID 与父档核对。完整训练来源、预测方法、输出 ID 与原答保存到题级记录。独立回算所有误差的最大差为 {v['independent_loss']:.3g}。在 4 题各抽 4 个单元，用双精度、仅一竞争词的显式导数核对，最大绝对偏差 {v['binary_competitor_derivative_max']:.3g}。离线 3D 展示所有单元，支持原题、激活、实际端点归因及五种预测值的点选。余下方法均在全宽数值包内。[逐题与单元预测 3D](物品原值-3D.html) · [原题、原答与最坏单元](case_results.jsonl)

下一阶段回到物名本身。在同属近亲、相同问法下，检验具体种名词元比单给属名或错配同属种名，多提供多少答前预测信息。先复查已做的属名、种加词和同前缀实验，仅在保留了精确位置原场、同属对照、独立参照并能检验新命题时推进。对每个物对报告哪一端真实选词不同及为何失效；维持 24 个独立物对的记忆门。若只能由答后状态解释误差，登记为输出读出证据。
"""
    (OUT/'研究结果.md').write_text(report,encoding='utf8')

def close(token):
    report()
    assert len(read(OUT/'browser.json')['examples'])==3
    roles=common_roles()|{'native.npz':'native_field','fit.npz':'evidence','forecasts.npz':'evidence','close_flower_before.py':'reproducibility'}
    shutil.copyfile(__file__,OUT/'close_flower_before.py')
    publish(OUT,WHY,roles,['flower_before_write.py','flower_before_forecast.py','flower_before_review.py','flower_before_view.html',
        'colour_factor_view.py','colour_factor_view.html','colour_community_fields.py','colour_unit_community.py',
        'test_flower_before_view.cjs','build_object_colour_index.py'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':close(sys.argv[2])
    elif sys.argv[1]=='complete':
        for e in read(OUT/'view-check.json')['examples']:
            stream=StringIO()
            with redirect_stdout(stream):lookup(e['name'])
            assert any(json.loads(line)['case']==e['case'] for line in stream.getvalue().splitlines() if TITLE in line)
        finish(OUT,OUT,3232,TITLE,PAGE)
