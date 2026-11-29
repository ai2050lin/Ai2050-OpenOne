"""Archive all factor predictions, numerical checks and the standalone native-unit replay."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
import numpy as np
from close_sibling_capacity import common_roles,finish,publish
from build_object_colour_index import lookup
from colour_activation_readout import OUT,PARENT,TITLE,WHY,lines,read
from colour_factor_view import PAGE


def report():
    c=read(OUT/'conclusion.json');v=read(OUT/'validation.json');b=read(OUT/'browser.json')
    assert b['cases']==v['cases']==c['cases'] and not b['errors']
    names={'zero':'全零','mean_s':'同词平均归因','mean_a_mean_g':'平均 A × 平均 g','activity_scale':'平均归因按 A 强度校准',
           'confidence_scale':'平均归因按 q 校准','both_scales':'平均归因按 A 强度和 q 校准',
           'only_A':'本题 A × 平均 g','only_g':'平均 A × 本题 g','A_calibrated_g':'本题 A × 按 q 校准的平均读出方向',
           'g_scaled_A':'按 A 强度校准的平均 A × 本题 g'}
    table=['|留出预测能看到什么|三格等权|花名白（9）|常见物灰（10）|常见物绿（21）|','|---|---:|---:|---:|---:|']
    for k,n in names.items():
        table.append('|'+n+'|'+'|'.join(f'{x:.3f}' for x in [c['macro'][k],*[v1[k] for v1 in c['bycell'].values()]])+'|')
    table='\n'.join(table)
    doc=f"""# {TITLE}

同样答出一个色词，为什么不同物名的 B39 单元会有不同的归因？每个归因分数可以拆成两项：A 是单元在这道题的实际活动，g 是这个活动稍微变动时，模型给实际首词的对数概率有多敏感。这里的小写 g 指输出导数；SwiGLU 的 G 门投影是另一个量，已参与产生 A。单元向残差流写入的向量是 Aᵢ Wdown[:,i]，本实验计分的是它对首词对数概率的一阶影响。

## 设计与复算

正式中心按乘积归因、门值、因子交换、读出敏感度、条件读出和相关旧路线查重。已有六个门值相关记录，覆盖单元 G/U 置换、能量抵消和直接选词预测。此次固定真实色词，分别保留一个本题因子，预报 17,408 个连续的带符号分数。核对父运行 33 个已回传文件的全部哈希和唯一日志标识。没有新题、原模型前向或干预。

从父档 698 题取全部 434 道直接问色，去除 264 道显式码表。196 道花名题有真实完整回答，132 道常见物与 106 道矿物只有首词。设 t 为本题实际首词，p 为全词表概率，r 为末层残差 y 的 RMSNorm 分母，γ 为该归一化的增益。令 b=γ⊙(Wₜ−ΣᵥpᵥWᵥ)，d=5120，则 g=Wdownᵀ[b/r−y(y·b)/(d r³)]。先从同快照权重和该题末残差直接求出 g，再与 A 相乘。{v['values']:,} 个 FP32 乘积均与父档逐元素相等。本批恰有零的 A 坐标为 {v['explicit_A_zeros']} 个。425/434 道保留父档输出数值资格，九道原有的拼写组误差仍排除。首词、完整原答、物名跨度和输出强度分别记录。

先在发现家族的第一种问法，按来源和实际输出 token ID 拟合平均 A、平均 g、平均归因，以及除去 q 后的平均读出方向。q=(1−pₜ)/r，保留了首词所受竞争和末层残差整体尺度。模型实际选择哪个词以及该题最终状态已经可见，因此检验的是有条件的末层归因预测。物名记忆要另从更早、尚未看到这些量的状态预测。两种评估不会共用结论。

换到另一组物名家族及第二种问法，每格两端各须有至少四个家族。确认可比较的是 40 个家族，9 个花名答白，10 个常见物答灰，21 个常见物答绿。每个家族只计一个代表物名。先逐题计算全层均方根误差，除以同格发现题的平均真实归因均方根，再对每格等权。下表越小越好。矿物和其他颜色保留完整原值及缺格原因；这些旧材料已曝光，本次拟合没有使用留出家族。

{table}

## 哪个因子保留的信息更多

**按冻结主指标，保留本题 g 过门，保留本题 A 未过门。** 相对只保留 A，保留 g 的误差降低 35.4%；相对最好的简单基线“按 q 校准的同词平均归因”降低 25.1%。在 10,000 次分格家族重抽和 14 项预定对照校正后，上述绝对误差改善的单侧下界分别为 0.105 和 0.039。按花名与常见物分别汇总，两类来源的平均方向一致；逐题有 {v['count_only_g_better']}/40 更偏向保留 g。若让所有家族等权，两者误差分别为 {v['equal_family']['only_g']:.3f} 与 {v['equal_family']['only_A']:.3f}，方向仍在。

常见物的绿色格是反例，这一格 0.532 对 0.604，更适合保留 A。花名白色格差距最大，为 1.187 对 0.449。花名只有白色进入面板，物名只有绿色和灰色，来源、首词的前导空格、颜色和题型不能完整拆开。也不能由 35.4% 的误差降低推算“末层读出了多少物体记忆”。最终残差已包含本题的 MLP 写入，g 还依赖其他词的分数，两个因子在原模型中相互关联。两因子变化的乘积项已逐题给出，离线替换不产生原模型反事实答案。

预先指定的辅助预测“保留 A，再按本题 q 调节平均读出方向”总体误差 0.390。在常见物灰、绿两格进一步降至 0.265、0.227；在花名白格升至 0.679，高于保留本题完整 g 的 0.449。这条辅助路线同时看到了 A 和一个输出端标量。它提示两种来源可能需要不同程度的读出方向信息；主结论仍限于实际检验的三格。

## 错误答案与可回放的反例

40 个代表中 35 个真实首词符合外部色标，五个不符，五个都在花名白格。*Graderia scabra* 的外部参照为粉，原模型完整作答 white，概率约 0.529。对这个错误答案的归因，用本题 g 的误差为 1.140，只用 A 为 2.579，二者误差最大的单元都是 5605。模型越倾向说白和外部实物确实为白是两个分开的观测。在 hill 的绿色题上则相反：仅用本题 g 的误差 1.563，只用 A 为 0.475；单元 4289 的归因实际约 −0.367，平均激活乘本题 g 预测约 −1.313。能读准末层归因不等于知道物名信息如何到达该处。

为核查非颜色语义对照，按已审核哈希检查同物名改问形状的原答及一个原生分片。这份开放面板的 {v['shape_rows']} 道形状题中，首词 ID 等于三格中任一真实色词 ID 的有 {v['shape_same_first']} 道；其 B39 只保存块后残差，缺答前该层完整 A。显式代号、冒号和前缀其他位置都没有用来填缺。颜色任务专属、提前存色、物名到输出的唯一因果通路均未检验，24 独立物对的记忆门沿用。

3D 回放可查全部 434 道原题和 17,408 个单元。合格留出题可逐点比较 A、g、真实归因和十种预测；未进入留出的题保留测量值与原因。浏览器核验 hill、cement 和 *Graderia scabra* 的真实首词、输入 token、读出位置及最大误差单元，并核验切换预测、鼠标点选、缺原答和缺测。研究中未改动正式服务程序。[逐题因子与预测 3D](物品原值-3D.html) · [逐题与误差最大的单元](case_results.jsonl)

## 下一步

把问题向输出形成之前移动一层。对已有 196 道开放花名题，分别在 B39 MLP 写入前与写入后比较实际竞争词。保持目标为最终真实首词，以发现组学习的同词固定方向作基线，只准用写入前的词表竞争、残差与当时可获得的状态预测最终归因，另把本题 g 保留为事后上界。分别检验原模型改选、并列和原答错误的样本。若必须先给出正确的最终目标才能成功，则把结果限定为条件预测。先查重与冻结，复用已有全词表和原场，保留连续误差及最坏实例。这个增量可区别“最后的读出解释得好”和“在答案形成之前已经可以预报”。
"""
    (OUT/'研究结果.md').write_text(doc,encoding='utf8')


def archive(token):
    report(); roles=common_roles()
    for name in ['discovery-sensitivity.npz','holdout-sensitivity.npz','frozen-factors.npz','fit.json']:
        roles[name]='evidence'
    for name in ['discovery-events.jsonl','holdout-events.jsonl']:
        roles[name]='reproducibility'
    # Reuse the source BF16 bits, joining explicitly by case ID.
    original={}
    for split in ('discovery','holdout'):
        with np.load(PARENT/f'{split}-fields.npz',allow_pickle=False) as f:
            aa,yy=f['a'],f['y']
            for j,cid in enumerate(f['ids'].tolist()):
                original[cid]=(aa[j],yy[j])
    keys=[q['case_id'] for q in lines(OUT/'questions.jsonl')]
    np.savez_compressed(OUT/'name-native.npz',ids=keys,a=np.stack([original[k][0] for k in keys]),
                        y=np.stack([original[k][1] for k in keys]))
    roles['name-native.npz']='native_field'
    shutil.copyfile(__file__,OUT/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    publish(OUT,WHY,roles,['colour_activation_readout.py','colour_factor_measure.py','colour_factor_forecast.py',
            'colour_factor_review.py','colour_factor_view.py','colour_factor_view.html','test_colour_factor_view.cjs',
            'colour_community_fields.py','colour_unit_community.py','build_object_colour_index.py'],token)


def complete():
    for item in read(OUT/'view-check.json')['examples']:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(item['name'])
        hits=[json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert any(r['case']==item['case'] and r['model_measured'] for r in hits)
    finish(OUT,OUT,3231,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        complete()
