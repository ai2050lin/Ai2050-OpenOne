"""Archive the reconstruction and its failed native-exactness gate together."""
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
from colour_write_gain import OUT,TITLE,WHY,read
from colour_write_review import PAGE

def report():
    d=read(OUT/'conclusion.json');v=read(OUT/'validation.json');bd=d['boundary'];wt=read(OUT/'weight-identity.json')
    a,b=d['fields']['raw'],d['fields']['residual']
    table=['| 活动口径与距离 | 同物对 RMSE | 另一属 RMSE | 零预测 RMSE | 相对另一属的平方误差能量改善 |','|---|---:|---:|---:|---:|']
    splits=['| 活动口径 / 预测器 | 32 单元误差能量 | 其余单元 | 交叉项 | 总能量 |','|---|---:|---:|---:|---:|']
    frames=['| 目标问法 | 原始总收益 / 交叉收益 | 扣均值总收益 / 交叉收益 |','|---|---:|---:|']
    for label,rec in [('原始',a),('扣均值',b)]:
        for metric,description in [('units','原生单元'),('diagonal','仅写入列范数'),('total','真实权重下投影')]:
            m=rec['tables'][metric];r=m['rmse']
            table.append(f"| {label}，{description} | {r['own']:.4f} | {r['peer']:.4f} | {r['zero']:.4f} | {m['relative_energy']:.1%} |")
        for arm,source in [('own','同物对'),('peer','另一属')]:
            m=rec['energies'][arm];splits.append(f"| {label}，{source} | {m['top']:.2f} | {m['rest']:.2f} | {m['cross']:.2f} | {m['total']:.2f} |")
    for w in range(4):
        frames.append(f"| F{w+3} | {a['gain']['total']['frames'][w]:.1f} / {a['gain']['cross']['frames'][w]:.1f} | {b['gain']['total']['frames'][w]:.1f} / {b['gain']['cross']['frames'][w]:.1f} |")
    table,splits,frames=['\n'.join(t) for t in (table,splits,frames)]
    body=f"""# {TITLE}

同一对植物在另外两种问法里引起的活动差，可以预测这个物种对在新问法里经末层权重写向残差的变化。原始活动的重建写入误差比另一属低 37.8%；先扣除同问法同首词的典型活动后，低 26.9%。前轮 32 单元与其余单元的误差写往部分相反的方向，直接相加各自的平方误差会高估总误差。这里的预测目标由真实权重在高精度下重建。复原历史 BF16 块输出的独立数值门未过，须同时保留这个限制。

## 原题、真实端点和数值门

中心查重和八份父档回执将本轮与逐词梯度、写前改词预测、原始活动重复、扣均值和逐单元分摊区分开。本轮使用 48 个已开放研究家族、每家族两属各两种、六问法，共 1,152 道无档案原题。仅解析准入的原分片行，逐题核对 case ID、分片哈希、行号和 17,408 个激活的 BF16 原始位。冻结两个上一轮选出的 32 单元组、补集、同方差排序与等预算随机组，沿用同物对和另一属的两个旧预测，不重新选择成员。24 个留出家族的 F3–F6 共 192 条比较，不增加模型前向、自然生成或干预。

模型快照 {wt['snapshot']}。B39 下投影 W 存储为 BF16，5,120 行、17,408 列，无偏置；原权重张量 SHA-256 为 {wt['tensor_sha256']}。A 是首次生成前的末输入位置、门控乘积后的 17,408 个单元。原生档案另有注意力写完且 MLP 尚未相加时的残差 h，以及整个块输出 y。原实现为 y=h+down_proj(A)。W 的行对应残差坐标，每列是一个 MLP 单元的写入方向。

在 CPU 上用 float64 求 WA，再按 BF16 舍入投影及残差相加。与全部原生 y 比较，{bd['equal']:,}/{bd['coordinates']:,} 个坐标完全相同（{bd['equal']/bd['coordinates']:.4%}），{bd['coordinates']-bd['equal']:,} 个有差异，逐题全部坐标一致为 {bd['all_equal']}/{bd['endpoints']}。单坐标最大绝对差 {bd['max_abs']:.1f}，最大逐题相对 L2 误差 {bd['max_relative']:.4%}，出自 *Varronia spinescens* 第六问。冻结标准要求总体精确率至少 99.9%、每道相对误差至多 0.1%，两项均未过。原场缺少加法前单独捕获的 down_proj 输出，因而无法从这些端点独立分离矩阵乘法和舍入的各自误差。实测 h、y 及净变化 y−h 可查，以下 WA 和候选分摊均标为权重重建。

## 平方误差怎样穿过写入矩阵

把同一属的两种植物按固定顺序相减。t 是 F3–F6 的实际活动差，o、p 分别用本物对和另一属在 F1、F2 的平均活动差经原缩放预测。另一种分析先扣除发现家族估计的同问法、同实际首词均值，再用同样方式比较。目标首词在扣均值时已知，因此这条结果是事后条件诊断。

对每种预测取误差 e=t−预测。依次比较原始误差 Σeᵢ²、只保留列长度的 Σ‖W[:,i]‖²eᵢ² 和完整 ‖We‖²。前者有 17,408 个坐标，投影写入有 5,120 个坐标。下表的 RMSE 是每条比较先在相应坐标数上取均方根，再按家族等权；最后一列是同一距离口径下的平均能量改善 (另一属−同物对)/另一属。不能把不同空间的绝对能量相除当作颜色记忆保留率。

{table}

在真实 W 的重建中，原始和扣均值两种口径相对另一属的 RMSE 改善下界（家族重抽、四重比较）分别为 {a['tests']['peer']['lower']:.4f}、{b['tests']['peer']['lower']:.4f} 个残差单位。相对零预测的误差分别下降 {a['tests']['zero']['reduction']:.1%}、{b['tests']['zero']['reduction']:.1%}，下界 {a['tests']['zero']['lower']:.4f}、{b['tests']['zero']['lower']:.4f}。四问法均同向，两种口径各通过重建空间的预测门。只计列长度仍能看到优势，但无法还原两组误差的方向抵消。

## 32 个单元与其余单元

对冻结组 S 与补集 R，每个预测器满足 ‖We‖²=‖Wₛeₛ‖²+‖Wᵣeᵣ‖²+2〈Wₛeₛ,Wᵣeᵣ〉。交叉项为负表示两组**预测误差**的写入部分抵消。以下为每条比较的 5,120 坐标总平方误差能量，按研究家族等权。

{splits}

两预测器分别拆账，再取“另一属减同物对”得到收益。原始交叉收益 −2,352.48，家族 97.5% 区间 [{a['cross_ci'][0]:.1f}, {a['cross_ci'][1]:.1f}]；扣均值后 −1,680.82，区间 [{b['cross_ci'][0]:.1f}, {b['cross_ci'][1]:.1f}]。两条负值在四问法都成立，表示另一属的误差抵消得更多，压小了同物对的净优势。这是误差向量之间的几何关系，无法推断神经元在自然生成时相互抑制。

{frames}

若把交叉项各分一半，冻结组在两种口径下占净写入收益的 {a['share']:.1%}、{b['share']:.1%}。这种对称分账是明确选定的描述口径。单元活动空间对应份额为 51.6%、44.6%，两种空间的收益分母不同。稳定多数门未过。补集单独的平均收益 {a['gain']['rest']['mean']:.2f}、{b['gain']['rest']['mean']:.2f}，配对家族下界 {a['remainder_lower']:.2f}、{b['remainder_lower']:.2f}，两种口径的四问法均为正。对称分账下，两套冻结名单各胜过 128/128 套同预算随机集合；相对方差前 32 名的平均优势为 {a['controls']['top_minus_variance']:.2f}、{b['controls']['top_minus_variance']:.2f}，单侧下界 {a['controls']['lower']:.2f}、{b['controls']['lower']:.2f}。上一轮不重叠且方差配平的容量仍仅为 19/32 和 15/32。

## 逆向问答与下一项检验

*Cybianthus guyanensis*、*C. sprucei* 第六问参照为白、绿，模型答白、蓝。扣均值后，在单元活动空间同物对的净收益为 −10,793.32。经过 W 后，32 单元小组收益 −24,169.51，补集 −14,193.77，交叉收益却为 +41,611.18，全层净收益转为 **+3,247.90**。*Thelymitra paludosa*、*T. pulchella* 的第六问参照均为蓝，模型两次均答黄；扣均值后的全层写入收益 −13,316.10，这里采用另一属更准。192 条比较中的逆向结果，原始有 {v['opposite']['raw']} 条、扣均值后有 {v['opposite']['residual']} 条。严格匹配目标与两属供体实际首词的对照只有 4 条、1 家族，双来源证实实物异色且两端答对的家族依旧为 0/24。

从权重独立抽取 48 个残差行，对留出家族的 288 条供体及目标物对比较逐坐标复核（共 24 个家族，每族 12 条比较），最大写入偏差 {v['max_vector_error']:.2g}。全部 192 条目标的两种口径、两种供体用保存的全宽场重算，并用平方范数相减独立复原交叉项，最大能量偏差 {v['max_energy_error']:.2g}。浏览器核对原题、首词 token、坐标原值、正负交叉、缺测与点选。3D 旁的两端 BF16 原值和计算写入可分别查看。离线回放依赖同目录的 write-vectors.js。[逐题残差与写入 3D](物品原值-3D.html) · [原题与原答](case_results.jsonl)

下一步使用已实测的两端残差之差 y−h，检验较小的写入误差能否预测更接近原模型的首词分布。先用真实 h、y 核对最终归一化和词表读出，再固定目标的写入前状态和物对第一端的实测净写入，只预测换物种引起的净写入变化。在四问法分开报告全词表概率、首词命中及改变、模型原本就答错和并列的样本。保留本次 BF16 数值门失败与严格实物记忆门；即使一个几何预测改善了选词，知识存放在哪里仍需要上游身份和干预证据。
"""
    (OUT/'研究结果.md').write_text(body,encoding='utf8')

def archive(token):
    assert read(OUT/'browser.json')['cases']==1152 and not read(OUT/'browser.json')['errors']
    report();shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'frozen-units.json':'evidence','write-edges.jsonl':'evidence','weight-identity.json':'reproducibility',
        'write-fields.npz':'evidence','control-energies.npz':'evidence','native-endpoints.npz':'native_field',
        'boundary.json':'evidence','boundary.jsonl':'evidence','write-vectors.js':'derived',Path(__file__).name:'reproducibility'}
    publish(OUT,WHY,roles,['colour_write_gain.py','colour_project_measure.py','colour_project_score.py','colour_project_boundary.py',
        'colour_write_review.py','colour_write_view.html','test_colour_write_view.cjs','build_object_colour_index.py','epithet_pair_view.html',
        'colour_factor_view.py','colour_factor_view.html','colour_community_fields.py','colour_gain_measure.py','colour_unit_gain.py',
        'epithet_wording_repeat.py','colour_residual_fit.py'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3237,TITLE,PAGE)
