"""Build the reproducible report and original-value replay for the 39 photo senses."""
import json
from pathlib import Path
import numpy as np
from photo_colour_family_readout import D,ROOT,read,rows,save,file_sha

REPORT='从真实物品到颜色词-研究总结.md'
PAGE='绿灰物名跨类原值-3D.html'
def replay(directory, page):
    rec=rows(directory/'case_results.jsonl')
    entries={r['case_id']:r for r in rec}
    with np.load(directory/'replay-native.npz',allow_pickle=False) as z:
        order=z['ids'].tolist();assert set(order)==set(entries)
        for i,cid in enumerate(order):
            r=entries[cid];r.update(head=z['head128'][i].tolist(),unit=z['activations'][i].tolist(),attention=z['attention'][i,-len(r['input_ids']):].tolist())
            assert np.isclose(sum(r['attention'][j] for j in r['object_tokens']),r['noun_mass'])
        units=z['units'].tolist()
    ordered=sorted(entries.values(),key=lambda r:(r['name'],r['sense'],r['frame']))
    data=json.dumps(dict(rows=ordered,units=units),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('photo_colour_family_view.html').read_text('utf8')
    (directory/page).write_text(html.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(directory/'view-check.json',dict(page=page,rows=len(rec),name=ordered[0]['case_id'],unit=units[0],value=ordered[0]['unit'][0],head=ordered[0]['head'][0],attention=ordered[0]['attention'][0]))
    return ordered

def build():
    s=read(D/'conclusion.json');ordered=replay(D,PAGE)
    lines=['# 几十万种真实物品的颜色，能解释到哪一步？','',
      '这项研究找到了两件能复验的事。仅凭物名或所属类别，可以估计一些物品常见的颜色；在 Qwen3-14B 中，抑制特定末层神经元组会改变一部分绿、灰物品的选词。仍待解释的是上游怎样利用具体物名、部位、状态和上下文生成这些信号，以及这种算法能覆盖多少新物类。', '',
      '## 现实世界给模型规定了怎样的上限','',
      '|材料及计数单位|已核对的参照|能预测到哪一步|','|---|---|---|',
      '|花的物种|269,720 个标准化种名，119,522 个有花色记录。其中 7,651 种至少两个来源一致，4,691 种来源间有分歧，107,180 种只有一个来源。|1,569 个跨库一致留出物种上，统一猜色命中 38.56%，按训练物种的同属分布猜为 69.47%。这个结果来自统计估计。|',
      '|物体照片|957,685 个带色图内实例，760,742 个能唯一对齐至 4,312 个词义。常见物调查中曾向模型问过 1,421 个英文名称。|同一批 150,372 个留出实例上，统一猜色、Qwen 看物名、从训练照片估计物类颜色，依次命中 27.89%、34.89%、48.40%。多色实例按标注份额计。|',
      '|商品|145,615 个商品 ID；12,462 个有美国英语颜色字段，6,674 个满足单类型、单基本色及有主图。|仅按目录类型，多种颜色的同类商品会收到同一预测。在这批严格品项上，即使事后给每种类型选最优的一色，最多也能命中 38.85%。|','',
      '更合适的研究对象是条件分布 P(颜色 | 身份、部位、状态、来源)。同属统计能帮忙，仍可能把同属的不同色花都说成白色。同一型号的不同配色还需要变体、描述或图像来区分。模型只读文字，手头能估计的是 P(下一个词 | 模型、实际文字前缀)。两种概率应对同一物品分别验证。', '',
      '## 有哪些部件真正改变了选词','',
      'Qwen3-14B 最后一块 B39 中有 17,408 个 MLP 单元。给定某位置，单元 i 计算 Aᵢ = SiLU(Gᵢ) × Uᵢ，再把 Aᵢ Wdown[:,i] 加入残差。先在训练物体上按梯度乘激活提名，再在 27 个绿色、12 个灰色照片物类的两种英文问法上做原模型干预。与等幅旋转相比，抑制绿组使目标色分差额外下降 2.275、2.260 logit，灰组下降 1.509、1.408。78/78 道原题恢复原值和输出。组员数各为 32，12 个重叠，52 个不同编号均可在回放中查到。共享例为 5556、6931、11620；仅列入绿组的有 166、2353、2438；仅列入灰组的有 1911、2369、2577。证据支持组级干预；单个编号的专属功能仍待验证。', '',
      '例如 hill 在第二问法本答 green，压低绿组后答 brown，两种对照仍答 green。gravel 压低灰组后生成冒号，说明干预有时还影响是否直接报颜色。对 39 个物类再做共同剂量实验，72/78 题剂量合格，78/78 恢复，但“共享组管是否报色、独有组管选哪种色”的强分工未通过所有面板。', '',
      'B29/H14 从物名读取信息的干预只在绿色第二问法过门。在它被改变后，恢复 B39 相应组未能在两问法都救回输出。植物学名中的 B28/H6 有属名来源写入的定位，独立行为门未过。明确给出互相竞争的品种档案时，B28/H21 有选源的干预依据。三种任务的来源和读出不同。', '',
      '## 此轮新增的检验','',
      f'复用正式归档中的 78 道原题。逐题核对原文、输入 token 序列、全词表首 token、11 个颜色词组分数和原存的 32 个单元激活，跨两次归档全部一致。将原 39 个词义按 WordNet 3.0 的 {len(s["categories"])} 个名词大类分组。每次整类留出，在其余类别拟合线性岭回归，用同一组原生活动预测 Qwen 自己的绿词减灰词分差。两问法分别训练和评分，分差为正代表模型更倾向绿色。既测过的案例按新分组回算，独立新物类仍需另测。', '',
      '|从哪些数据作预测|第一问法误差|第二问法误差|','|---|---:|---:|']
    for key,label in [('mean','只用训练集合平均值'),('length','题长与物名长度'),('noun_attention','B29/H14 分给物名的注意力总量'),('B29H14','B29/H14 的 128 个输出通道'),('random52','同层固定随机的 52 个其他单元'),('B39','绿灰候选的固定 52 个单元')]:
        lines.append(f"|{label}|{s['table']['0'][key]['family_mae']:.3f}|{s['table']['1'][key]['family_mae']:.3f}|")
    lines+=['','表中是逐语义大类等权的平均绝对误差，单位为 logit，越小越准。预测时不提供物体的参照色。每组训练数据独立标准化，特征按维数平方根缩放；岭系数固定为 1。组别同权和逐题同权的两套数字、每个大类的误差及逐题输出均已保留。', '',
      '候选组预测明显优于词长与总体均值，但与随机 52 单元比较一负一胜，未通过“两问法都胜过基线”的门。一个随机组已足以构成本次强主张的反例；我们还不知道典型随机组会表现多好。相同末层其他单元也含有可读信息，可能反映它们收到共同输入，单靠这项预测无法定位信息的来源或储存处。', '',
      f"语义分组为 {s['categories']}。39 个词义中，{s['lemma'].get('multiple senses',0)} 个题面名能精确匹配多个词义，{s['lemma'].get('no exact lemma-to-sense match',0)} 个没有精确词形匹配。单数、复数和同形歧义都可能影响这项诊断。五个大类只有一个物类；按大类等权给了这些个案较大权重。", '',
      '反例 sweatpants 来自实物制品类。'+ '；'.join(f"问法 {r['frame']+1} 的候选组预测为 {r['forecasts']['B39']:+.2f}，原模型为 {r['margin']:+.2f}" for r in ordered if r['name']=='sweatpants')+'。正负号相反，连优势颜色都预测错了。物名本身不能指定某条运动裤的实际配色。', '',
      '## 接下来怎样检验从物名到选词的一整条路径','',
      '优先取没有答案色词的原题，按真实语义家族隔离新物类。先检查同名异义、词形近似、不同部位和是否为多色物品，保留外部颜色分布。用只换物体身份、保持读出位置与句式的原题对，先检验自由作答是否随对象合理改变。行为通过后沿名字出现的位置、名字后的残差和回答位置分头追踪；将来源特有的 V/O 写入、其他位置或残差旁路、B39 单元和最终竞争词逐项对比。对新物类先盲报方向，再做等幅阻断和同题原生恢复。预先冻结多组随机基线及其写入能量。', '',
      '十万种的研究目标可用两项进度分别衡量：有身份及颜色参照的独立物类数，以及在未见家族能预报并经原模型干预复现的物类数。此次跨类复算没有新增已干预物类，完整“身份 → 来源头 → MLP → 颜色词”的可迁移电路仍然缺少验证。', '',
      '[逐题原值与 3D 回放]('+PAGE+') · [逐题预测、错误和词义](case_results.jsonl) · [原始汇总](conclusion.json)', '',
      '实物统计可回查 [Visual Genome 照片标注](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html)、[花色资料集](https://doi.org/10.5281/zenodo.19130722)、[ABO 商品记录](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)及 [WordNet 数据字段](https://wordnet.princeton.edu/documentation/wndb5wn)。[物种和商品计数原报告](../flower_species_colour_v1/真实物种物品颜色与模型电路-系统总结.md) · [花卉属名实验](../flower_name_rectangles_v1/reserve-transfer/几十万真实物品的颜色与模型选词电路-研究总结.md) · [同剂量干预](../routine-work/run-bt3tadh4/common-dose-report.md)。']
    (D/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':build()
