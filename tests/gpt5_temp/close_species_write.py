"""Publish native, predicted and failed families together; verify name lookup before memo."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from species_write_transfer import OUT,ARMS,TITLE,WHY,read
from colour_unit_community import lines
from colour_factor_view import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,publish,finish


def report():
    c=read(OUT/'conclusion.json')
    v=read(OUT/'validation.json');cal=read(OUT/'readout.json')
    nms=dict(same='同一物种',genus='同属另种',epithet='异属同种加词',neither='属和种加词均换',frame='仅发现组问法均值',pre='仅用当前写入前状态')
    rows=lines(OUT/'endpoint-scores.jsonl')
    grid='|供体或基线|净写入 RMSE|全词表 KL|原首词概率|原首词平均排名|确定性命中|含并列命中|\n|---|---:|---:|---:|---:|---:|---:|'
    for a in ARMS:
        r=c['totals'][a]
        grid+=f"\n|{nms[a]}|{r['rmse']:.5f}|{r['kl']:.6f}|{r['probability']:.4f}|{r['rank']:.4f}|{c['hits'][a]}/384|{sum(e['scores'][a]['inclusive'] for e in rows)}/384|"
    frames='|问法|同物种 KL|同属另种 KL|同物种首词命中|同属另种首词命中|\n|---|---:|---:|---:|---:|'
    for f,d in c['frames'].items():
        frames+=f"\n|F{f}|{d['same']['kl']:.6f}|{d['genus']['kl']:.6f}|{round(d['same']['hit']*96)}/96|{round(d['genus']['hit']*96)}/96|"
    groups='|目标范围|题数|独立家族|四问法家族数|同物种 / 同属 / 同种加词 / 两项换 / 问法均值 / 写前命中|\n|---|---:|---:|---|---|'
    for k,label in [('changed','末层写入改变唯一首词'),('ties','写前或写后首位并列'),('correct','原答符合参照'),('wrong','原答与参照不同'),('strict_pair','原严格同词物对的两个端点')]:
        d=c['subsets'][k]
        groups+=f"\n|{label}|{d['n']}|{d['families']}|"+' / '.join(map(str,d['frame_families']))+'|'+' / '.join(str(d['hits'][a]) for a in ARMS)+'|'
    output=f"""# {TITLE}

**撤去同一问法下另一物种的实测写入后，在给定目标写入前状态的条件下，借用这个物种在其他问法中的实测反应，仍比借用同属另种更接近它的实际词表分布。平均 KL 低了 30.8%，净写入预测误差低了 23.0%。** 两项均胜过所有五个预注册对照。首词命中从 374 增至 379，首词准确率的独立家族检验未过门。

## 怎样撤去同题近邻

上一轮给定目标问法中另一物种的真实净写入。本轮的四个供体方法均只看一份物种在旧问法 F1、F2 的两条写入。查重覆盖物种、属名、种加词、近邻、净写入和下一词分布。父运行研究了成对的写入差，另有写入前选词和物名变化的旧结果。新方法、预测输入与五个基线在评分前冻结并登记。复用 48 个已开放的真实四格家族（两属 × 两种加词），每个物种有六种不含色标的真实提问，共 1,152 条原始记录。24 个发现家族用于估计问法均值，另 24 个家族、96 个物种、四个目标问法共有 384 个目标。两端都评分，之前公开的 192 个右端仍保留原身份。这里检验同一物种的跨问法重复性，不能当作第一次见到这个物种就能预报颜色。

在末次输入 token 的 B39，令 h 为注意力写完而 MLP 尚未写入的实测残差，y 为块结束时实测残差，u=y−h。对目标物种 x 和问法 f，选一个供体 d，预测净写入为

u预测(x,f) = [u(d,F1)+u(d,F2)]/2 + μ(f) − [μ(F1)+μ(F2)]/2。

μ(f) 只来自 24 个发现家族在该问法的 96 个物种端点。四个供体分别取同一物种、同属另种、另一属同种加词、另一属另一种加词。四者可见相同数量的供体题，问法修正相同。另与只用 μ(f)、预测零净写入作比较。将目标 h 与预测写入相加、转为 BF16，由同快照的真实末归一化和词表头计算概率。目标 y、实际首词和外部实物颜色只在预测落盘后参与评分。拟合或选择新单元、生成新回答和干预均为零。

## 真实输出与预测

384 个实测 y 的回放均对上历史首词、全词表归一化常数和 11 个颜色组分数，最大误差分别为 {cal['max_log_z_error']:.3g} 与 {cal['max_color_group_error']:.3g}。其中 192 个端点的 151,936 项 BF16 词表分数也与 3238 的回放逐位全等。另 192 个端点的完整回放词表本次首次保存。两个批次的历史生成没有保留下可独立比对的逐词表原始 logits。复算的完整概率分布、逐题原首词与外部参照分别标记。

{grid}

{frames}

KL 是实际分布相对预测分布的全词表距离；每个家族等权。将 24 个家族整体重抽 10,000 次，五个对照校正后，最强对照同属另种的 KL 改善下界为 0.001338，净写入坐标 RMSE 改善下界为 0.18574。四种问法的两项改善相对所有对照均为正且整体降幅均超过 5%。同物种相对同属另种的首词改善为 5/384，即 1.30 个百分点，下界为 −0.52 个百分点；F3 少中一题，F4 持平。这里不能确认首词优于同属另种。四个供体方法中只保留属名比只保留种加词的 KL 小很多，但完整名字优于每种单线索仍不能单独证明属名与种加词在神经元中的交互。

{groups}

末层写入真正改变唯一首词的 23 题，同物种和同属另种都命中 23 题。各问法只有 3、6、5、6 个此类家族，低于每问法 8 族的预设门。238 个端点的登记参照色与模型原答有分歧，其中 236 个仍能用同物种资料准确预测模型所选首词。资料的来源等级和争议逐题保存。旧严格对照的四条有向物对在这里展开为八个端点，仍只一个家族。双来源确认同类异色且两端全对的实物家族为 0/24。

## 同一个物种也会出现相反结果

*Anthurium longipes* 的登记参照为黄色。第三问模型原答 red。同一物种的供体预报 white，KL 0.219954；同属另种预报 red，KL 0.003471。第五问，原模型对同一个名称改答 white。同物种仍预报 white，KL 0.007627，同属另种却预报 green，KL 0.190071。两道原题把两种指标拉开：模型在问法间变化，哪套供体更接近模型也会变化，而外部参照保持黄色。全体有 133/384 个端点由同属另种更接近原分布，涉及全部 24 个家族；另有 53 个由同种加词更接近，74 个由只用问法均值更接近。所有端点与预测分布指标均保存。*Pultenaea muelleri* 第四问原答黄，与参照一致，但同物种预测粉；完整物名供体有时也会破坏原来正确的首选。

独立重建 2,304 个 BF16 预测状态并逐元素核对。逐题从旧、新回放词表独立复算 384 个首词概率和排名，并用第二种表达验证全部 KL，最大差 {cal['max_kl_error']:.2g}；净写入 RMSE 独立复核最大差 {v['rmse_max_error']:.2g}。浏览器验证 3D 中的原题、答前位置与 token、原答、5,120 个坐标、六种预测、点选、供体编号与缺测，按物名可找到六个真实问法。离线回放须保留同目录的两个 prediction-fields 脚本。GPU 实际分配峰值 1,528 MiB，进程共享显存计数未返回有效读数。[逐题残差与选词 3D](物品原值-3D.html) · [原题与模型原答](case_results.jsonl)

下一步检验一个更简单的解释：同物种供体的优势能否通过属名效应与种加词效应相加来预测。用四格中另外三种真实物种的旧问法数据，在完全不给目标物种旧写入的情况下补齐第四格。先冻结目标、三种供体和简单基线，检验隐去整种后的词表保真，并独立看加法规则在哪些家族和问法失效。若整名供体稳定超出加法规则，仍须区分词表读出非线性、完整词形身份和外部实物知识。对颜色记忆的主张继续沿用原行为门和原模型因果干预要求。
"""
    (OUT/'研究结果.md').write_text(output,encoding='utf8')


def archive(token):
    assert read(OUT/'browser.json')['cases']==1152 and not read(OUT/'browser.json')['errors']
    report()
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'native-endpoints.npz':'native_field','predictions.npz':'evidence','endpoint-scores.jsonl':'evidence','words.json':'derived',
             'forecast-design.json':'evidence','readout.json':'reproducibility',Path(__file__).name:'reproducibility'}
    for n in range(6):roles[f'new-reference-{n:02d}.npz']='evidence'
    for n in range(2):roles[f'prediction-fields-{n}.js']='derived'
    publish(OUT,WHY,roles,['species_write_transfer.py','species_write_measure.py','species_write_metrics.py','species_write_review.py',
             'species_write_view.html','test_species_write_view.cjs','colour_net_token_score.py','colour_net_token.py','colour_factor_view.py',
             'colour_community_fields.py','build_object_colour_index.py','epithet_pair_view.html','colour_factor_view.html'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3239,TITLE,PAGE)
