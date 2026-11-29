"""Archive the signed-corner forecasts and the prespecified negative result."""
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
from colour_factor_view import PAGE
from colour_unit_community import lines
from flower_missing_corner import OUT,NEW,TITLE,WHY,read

NAMES=dict(add='两者均换的供体取负号（预定加法）',minus_genus='同属供体取负号',minus_epithet='同种加词供体取负号',same='可见同一物种的两问',genus='同属另种',frame='仅发现问法均值',pre='仅当前写入前状态')

def report():
    c=read(OUT/'conclusion.json');v=read(OUT/'readout.json');records=lines(OUT/'corner-scores.jsonl')
    grid='|供体规则|净写入 RMSE|全词表 KL|实际首词概率|实际首词平均排名|首词命中|含并列命中|\n|---|---:|---:|---:|---:|---:|---:|'
    for a,label in NAMES.items():
        s=c['totals'][a]
        grid+=f"\n|{label}|{s['rmse']:.5f}|{s['kl']:.6f}|{s['probability']:.4f}|{s['rank']:.4f}|{c['hits'][a]}/384|{sum(r['scores'][a]['inclusive'] for r in records)}/384|"
    frame='|问法|加法 KL|同属另种 KL|可见整名 KL|加法 / 同属 / 整名首词命中（每问 96）|\n|---|---:|---:|---:|---|'
    for k,s in c['frames'].items():
        frame+=f"\n|F{k}|{s['add']['kl']:.6f}|{s['genus']['kl']:.6f}|{s['same']['kl']:.6f}|"+' / '.join(str(round(s[a]['hit']*96)) for a in ('add','genus','same'))+'|'
    sub='|分组|端点|家族|F3–F6 家族数|加法 / 同属 / 整名参照的确定性命中|\n|---|---:|---:|---|---|'
    for k,label in [('changed','B39 写入前后唯一首词改变'),('ties','写前或写后首位并列'),('correct','原答符合资料'),('wrong','原答与资料不同'),('strict_pair','原严格同词配对的端点')]:
        d=c['groups'][k]
        sub+=f"\n|{label}|{d['n']}|{d['families']}|"+' / '.join(map(str,d['frame_families']))+'|'+' / '.join(str(d['hits'][a]) for a in ('add','genus','same'))+'|'
    text=f"""# {TITLE}

**隐去目标物种自己的旧写入，把另三种植物的写入相加减，能命中 373/384 个模型首词。只借用同属另一种已有 374/384 个命中，四种问法中它的全词表误差也都小于三项加法。** 预注册的优势门和与整名供体实用等价的门均未通过。

## 哪个格子被隐去

查重覆盖四格、加法、种加词、双重差、跨问法、assembly 和此前的净写入。既有研究包含行为层面的四学名互换、B8 到 B39 活动的双差、同物种对在新问法中的活动差重现，以及有完整目标供体时的预测。此次新增检验是在连目标物种旧写入也隐藏时，由三个其他物种预测第四个物种在新问法中的完整净写入与全词表。所有研究家族和端点已经开放，仍按各自的冻结身份记账。无需重新获取实验题或调用原模型生成。

在两个属名搭配两个种加词组成的四格里，每一格都是实存物种。以末次输入 token 的 B39 注意力后实测残差 h 和块后残差 y 定义净写入 u=y−h，包含实际 BF16 残差加法的舍入。预测时只给目标 h，以及另外三种植物在旧问法 F1、F2 各自的 u 均值。G 与目标同属，E 与目标共用种加词，N 两项都不同。三个新方法都加同一个问法修正 C，即 24 个发现家族中目标问法的均值减去两种旧问法的均值。预定的净写入为 G+E−N+C。它对应“先从同属物种出发，再借另一属估计换种加词的变化”。等预算对照为 −G+E+N+C 和 G−E+N+C。三者供体相同，系数和为一、系数平方和为三；单供体系数平方和为一，误差传播预算不同。目标物种的旧写入仅用于已归档的整名参照，不进入三个新预测。

沿用 1,152 道无提示原题，24 个确认家族、每族四种、四种目标问法，384 个端点。一个家族四个角的交互对比在代数上只差符号，统计始终按家族重抽，不把四个角或问法当独立家族。保存预测状态与供体题号后才读取目标答案评分。回放使用本地 Qwen3-14B BF16 末归一化和词表权重。{v['eligible']}/384 项首词、原归一化常数及 11 个颜色组均通过数值门，两个分数的最大误差分别为 {v['max_z']:.3g} 与 {v['max_group']:.3g}。本次全部 384 份完整回放词表与前两次归档的 BF16 重放逐位一致。历史自由生成保留首词和分数组，缺直接保存的原始全词表逐项值。

## 加法何时有用

{grid}

{frame}

预定加法与只取属名相比，KL 高 54.2%，净写入 RMSE 高 1.1%。把负号放在同属供体上，会使整词表误差进一步升至 0.292129，预定加法对它的 KL、RMSE 与首词比较均过门。把负号放在同种加词供体时，加法的平均 KL 下降 12.2%，家族重抽的校正单侧绝对改善下界却为 −0.00199；净写入 RMSE 比这个错号规则低 25.2%，该项通过。相对问法均值，加法的净写入误差显著改善，KL 和首词未过优势门。每项优越性要求同时超越冻结的四个对照，并在每个问法中保持方向，三个主指标的总门均未过。不能依照表现只保留一种错号对照。

与可见目标本身旧写入的整名参照相比，加法 KL 比值为 2.229，配对家族 95% 区间 [1.399, 3.391]；RMSE 比值为 1.313，区间 [1.217, 1.433]。两项均完整落在冻结的 0.95–1.05 等价区间之外。首词命中差 −1.56 个百分点，区间 [−3.65, 0.00] 个百分点，F6 差 −3.125 个百分点，亦未满足 ±2 个百分点等价门。首词差的区间仍包含零。

每种植物只计一次两个旧问法的供体变化。96 种目标对应的 F2 减 F1 中，三项各自平方范数之和平均 56,572.76，加法合成后平方范数平均 21,441.26。三组供体间的交叉项平均 −35,131.50，96 次均为负。供体问法一起改变时，部分变化会抵消。把三项当作互相独立的随机噪声会错估幅度，这个描述也不能把剩余误差全部分配给某一种神经机制。

{sub}

23 个唯一首词改变端点中，同属和整名各命中 23，加法命中 22。四问法各只有 3、6、5、6 个独立家族，低于每问法 8 族的冻结要求。238 个与资料参照不一致的原答里，加法仍猜中模型首词 232 次。两个现象各自可查。原来四条严格同词配对仍只一族，现在按端点展开成八条。双来源确认近类异色且模型两端答对的独立实物家族仍为 0/24。

## 具体的反例与可观察坐标

*Gomesa radicans* 第三问，资料与原答均为白。三供体分别是 *G. longipes*、*Anthurium radicans*、*A. longipes*。残差坐标 731 的两问供体平均净写入依次为 −1752、−1492、−1516。取前两项相加再减第三项，加入问法修正 +3.375，预测净写入 −1724.625。目标 h=1688，预测的 BF16 块输出 −36.5，实际块输出 −64。综合全坐标后，加法将首词误判为 yellow，KL 0.30328；同属另种给 white，KL 0.00270。坐标举例用于复算，此例没有单坐标消融。

*Monteverdia guyanensis* 第三问原答黄，参照绿。加法预计黄，KL 0.02608，同属供体的白、黄并列，KL 0.11058；整名参照更近，为 0.00633。*Astragalus drummondii* 第六问，末层写入使原首词由黄变紫，资料却是白。加法预测白；模型实际回答由整名与同属供体都预测为紫。全体有 211 个端点的同属供体 KL 更小，178 个端点至少一种错号安排更近，251 个端点由整名供体更近。各类均涉及全部 24 个家族，保留逐题原值与比较。

独立重建全部六个供体题号与 1,152 个预测状态，逐位核对；复算 96 组供体交叉项、三项等价区间和每题净写入误差。所有新预测的全词表 KL 另用归一化 log 概率积分求和，最大绝对差 {v['max_kl_check']:.2g}。单 GPU 仅做词表读出，分配峰值 1,528 MiB，系统进程共享显存计数未返回有效值。逐题 3D 可切换三种符号安排、查询四个物种、在同一坐标查看三种供体各两次原写入、问法修正、预测和实际净写入、词表分数及对照。已在浏览器验证原题检索、点选、供体缺评分和空查询。离线打开需保留同目录两份 prediction-fields 脚本。[原题与四格 3D](物品原值-3D.html) · [原始回答](case_results.jsonl)

下一项先检验一个可区分的解释：完整物种供体是否只是恰好与目标处在相似的答前词表竞争状态。在不看任何目标答案的条件下，比较写入前的全词表分布，用它在另外三个物种中选择供体；与同属、等权和错配供体用相同写入口径检验，并单独报告选择与同属不同的家族数量。材料不足不改门。持续保留准确预测模型错误答案的例子，实物参照、上游因果路径和长期参数记忆分别取证。
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')

def archive(token):
    assert read(OUT/'browser.json')['cases']==1152 and not read(OUT/'browser.json')['errors']
    report();shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'native-endpoints.npz':'native_field','predictions.npz':'evidence','corner-scores.jsonl':'evidence','words.json':'derived',
             'frozen-forecast.json':'evidence','donor-sensitivity.json':'evidence','readout.json':'reproducibility',Path(__file__).name:'reproducibility'}
    for n in (0,1):roles[f'prediction-fields-{n}.js']='derived'
    publish(OUT,WHY,roles,['flower_missing_corner.py','flower_corner_measure.py','flower_corner_score.py','flower_corner_review.py','flower_corner_view.html',
            'test_flower_corner.cjs','build_object_colour_index.py','colour_net_token_score.py','species_write_transfer.py','colour_net_token.py',
            'colour_community_fields.py','colour_factor_view.py','colour_factor_view.html','epithet_pair_view.html'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3240,TITLE,PAGE)
