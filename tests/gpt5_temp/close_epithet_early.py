"""Research archive, retrieval and append-only closeout for the epithet contrast."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,finish,publish
from epithet_early_pair import OUT,TITLE,WHY,read,lines
from epithet_pair_review import PAGE

def report():
    v=read(OUT/'conclusion.json');g=v['groups'];m=g['all']['methods'];audit=read(OUT/'validation.json')
    held=[r for r in lines(OUT/'pairs.jsonl') if r['stage']=='confirm']
    names={'zero':'同属常数（预测差为零）','char':'拼写与长度','static_last':'末个 token 的词嵌入','pooled':'种加词全部 token 的平均嵌入',
           'b8':'本属种加词末位 B8','other_genus':'另一属、完全相同种加词的 B8','misassigned':'同属两物种对调方向'}
    table='| 输入 | 第一种留出问法 RMSE | 第二种留出问法 RMSE | 全部 RMSE | 平均方向余弦 |\n|---|---:|---:|---:|---:|\n'
    for n,label in names.items():
        c=m[n]['cosine'];cs='无' if c is None else f'{c:.3f}'
        table+=f"| {label} | {g['frame0']['methods'][n]['rmse']:.4f} | {g['frame1']['methods'][n]['rmse']:.4f} | {m[n]['rmse']:.4f} | {cs} |\n"
    physical=sum(all(e['correct']) and e['references'][0]!=e['references'][1] for e in held)
    peak=sum(e['scores']['b8']['worst']==6914 for e in held)
    text=f"""# {TITLE}

**结论。** 在留出的 24 个独立学名家族、两种新问法中，只看种加词读完时的早期状态，本轮线性预测没有可靠地超过词形、静态嵌入或同样种加词在另一属里的状态。换成另一属的状态，两个问法的误差都稍低。实验检验的是指定位置的信息能否经这套预测器推广。B8 中是否存在可由其他方法读出的物种信息、以及原模型是否调用它，仍是开放问题。

## 物名与原场怎样配对

中心查重覆盖四个真实物种的学名矩形、属名来源写入、同属异色、自由双名、相同后继词元、同前缀和末层提前预测。已有四物种测试问的是换属或换种怎样改变输出。此前 196 道开放花名以成对属名构组，不能直接拿那个分母充作同属换种。本次从四个真实物种的实验中取已经测过的发现、确认两组。每个家族含两个属，各搭配同样的两个种加词。每条对照固定属名、问法、部位、长度和读出位置，只换种加词。资料中的颜色不出现在输入。

发现、确认各 24 个家族，各 192 道原题。两批属名、种加词、问法均隔离。每个家族产生 2 个属 × 2 种问法的 4 条有向对比；训练 96 条、留出 96 条。家族为独立统计单位。材料和两次生成都已在历史实验中公开，本轮的独立性限于这些家族和问法没有参与本次拟合。预检发现原材料文件交错排列三种阶段，初查见到了预留材料的阶段及来源等级元数据。冻结前改为先按原始题号前缀过滤再解析，只纳入两种已运行阶段；预留答案没有读取。未启动 GPU、模型新生成或干预。

在每题种加词最后一个 token 读取 B8 的输入残差 x，即经过八个块后的 5,120 个坐标；在整个问题的最后一个 token 读取 B39 的原生门值乘积 A=SiLU(G)×U，共 17,408 个单元。按原题号联结 12 个原场分片和正式父回执。192 条成对比较的属名末位 B0、B8 在两端逐位完全相同；384 道种加词末位的 B0 也与对应词元的模型嵌入逐位相同。物名和问题末是不同位置。

## 预测方法与对照

每条边都预测右端减左端的完整 ΔA。先在发现组由 Δx 学习一个线性映射，两端交换自然改变预测符号。训练平均输入差平方范数为 c，K=X Xᵀ/c，新题预测为 (X新 Xᵀ/c)(K+0.05nI)⁻¹ ΔA训练；X 每行是原题的一对输入差，n=96。一套公式和固定正则化同时用于 B8、种加词末 token 的 B0 嵌入、全部种加词 token 的平均静态嵌入及固定维数的字符片段与长度。另有预测零变化、同属两物种对调、同一四格中另一属的完全相同种加词差。最后一个对照保持了两个词的拼写和顺序，只失配它们所属的属名。

直到预测向量落盘后才给留出结果评分。主指标是在 17,408 个单元上的绝对均方根误差，先在每条边计算，再给四条边同一权重、24 个家族同一权重。冻结门要求两问法一致、本属 B8 比五种对照各改善至少 5%，并通过五重校正的配对家族区间。

{table}

B8 相对零基线改善 1.47%，相对字符片段改善 0.42%，相对整种加词平均嵌入改善 0.79%。相对另一属 B8 退步 0.05%。五个比较的同时单侧下界全部低于零。真实变化与预测的向量夹角在 96 条中的 48 条为锐角，平均方向余弦 0.043。进一步将同一四格内两属的 ΔA 相减，检验是否抓住相同种加词在不同属下的额外差别。B8 双重差误差 0.59997，零基线 0.59976，两种问法方向不一致。

## 包括答错和换色的原题

96 条留出边中，82 条的两个模型完整回答相同；这组 B8 的误差 0.48920，零基线 0.48301。另 14 条的完整回答改变，B8 误差 1.02419，零基线 1.11861，另一属 B8 是 1.02235。该分组用了真实答案，只能事后描述。48 条边的两个资料参照异色，模型两端都符合参照的仅 {physical} 条，属同一独立学名家族；这些端点都是单来源。资料两端各有交叉佐证的边共 2 条，进一步要求两端应异色且模型两端均正确时，严格独立物对为 {v['strict_reference_families']}/24。

*Anemone drummondii* 与 *Anemone lyallii* 的第二种留出问法，模型从 white 改答 purple，两份物种参照都记白，其中后一物种只有单份来源。B39 第 6914 单元的原生激活差为 −162.0，本属 B8 仅预测 −0.8561。这是本轮最大的单元绝对误差。同一单元在 {peak}/96 条边上都是该预测器绝对误差最大的一项；此计数系看过结果后的诊断，未作色词选择性检验。*Clarkia affinis* 与 *C. tenella* 第一种留出问法都答 pink，资料为粉、紫，6914 实测 −58.0、预测 +8.20，方向也错。*Centaurea aspera* 与 *C. decipiens* 第一问都答 blue、资料均为紫，本属 B8 的激活差方向余弦仍有 0.674，说明较准的内部状态预测也可伴随错误的颜色回答。

每条原题可查属名末、种加词末和答前的 token 位置、原始输入、完整回答及资料来源等级。3D 可点选种名末位 5,120 个残差坐标和答前 17,408 个 MLP 单元，分别看两端的原值、有向差、预测或缺预测原因。独立以奇异值分解复算本属 B8 和末词元嵌入的全部预测，最大绝对差分别为 {audit['independent_svd_max']['b8']:.2g}、{audit['independent_svd_max']['static_last']:.2g}。七种方法的逐对误差对存档向量全部复算，最大差 {audit['all_method_rmse_max']:.2g}。[物种与原值 3D](物品原值-3D.html) · [原题与完整回答](case_results.jsonl)

## 下一步

先估计要预测的末层变化本身能否跨问法重现。复用同一四物种已有的六种问法与答前 B39 原场；查重时区分已测的回答类别和新的逐单元有符号变化。冻结哪些问法用作供体、哪些问法作检验，对照同属同一对的另一问法与另一属相同种加词的另一问法，并在匹配实际输出词的子集检查可分辨性。这种跨问法复测已看到同物名的另一次运行，不属于提前预测陌生身份。若末层变化本身跨表述不稳定，应优先解释问法引入的计算。若有稳定且超出同词形对照的部分，再追查这种成分从哪个较早位置传来。本轮不按未通过的留出结果重挑层或调整门槛。
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')

def archive(token):
    report()
    assert read(OUT/'browser.json')['cases']==384
    shutil.copyfile(__file__,OUT/'close_epithet_early.py')
    roles=common_roles()|{'pairs.jsonl':'evidence','genus-interactions.jsonl':'evidence','native.npz':'native_field',
        'predictions.npz':'evidence','close_epithet_early.py':'reproducibility'}
    publish(OUT,WHY,roles,['epithet_early_pair.py','epithet_pair_forecast.py','epithet_pair_review.py','epithet_pair_view.html',
        'colour_community_fields.py','colour_factor_view.py','colour_factor_view.html','colour_unit_community.py','build_object_colour_index.py','test_epithet_pair_view.cjs'],token)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for sample in read(OUT/'view-check.json')['probes']:
            log=StringIO()
            with redirect_stdout(log):lookup(sample['lookup'])
            hits=[json.loads(line) for line in log.getvalue().splitlines() if TITLE in line]
            assert len(hits)==2 and all(r['model_measured'] for r in hits)
        finish(OUT,OUT,3233,TITLE,PAGE)
