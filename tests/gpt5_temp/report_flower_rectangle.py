"""Write the public-facing synthesis and append immutable phase receipts after verification."""
from research_memo import append_record
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from flower_rectangle_material import MAT,OUT,read,rows,save,file_sha

TITLE='从真实物品到颜色词：同属规律、名称线索与 Qwen3-14B 的电路'
NAME='真实物品颜色与模型电路-系统总结.md'
def pct(x):return f'{100*x:.1f}%'
def report(w):
    rep=read(w/'conclusion.json');v=read(w/'validation.json');m=read(MAT/'conclusion.json')
    d=read(w/'quartet-data.json');passnames=dict(genus='换属名的作用较大',epithet='换种加词的作用较大',interaction='四格相互作用',default='共同色偏好',truth='物种实色预测')
    confirmed='、'.join(passnames[k] for k in rep['confirmed']) or '无'
    lines=[f'# {TITLE}', '',
    f"在本地 Qwen3-14B 的四个真实物种一组的实验中，跨发现和确认两阶段通过的行为为「{confirmed}」。共冻结 {rep['prepared']} 题，其中实测 {rep['measured']} 题，未运行 {rep['unopened']} 题。独立单位是整组名称；同一物种的两次提问分别统计。按模型的选词追查电路，与按植物的实际颜色追查知识，是两个分别评分的问题。", '',
    '## 三种已有依据','',
    '| 要解释的问题 | 分母 | 已经得到的结果 |','| --- | --- | --- |',
    '| 真实植物的花通常什么颜色 | 269,720 个标准化名，119,522 种有参照 | 107,180 种只有一个数据库提供记录，7,651 种跨库一致，4,691 种跨库分歧。在 1,569 个跨库一致的留出物种上，全局最常见色命中 38.56%，加入同属统计后为 69.47%。同属统计在此确有预测力。 |',
    '| 常见物名能预测多少实例颜色 | 957,685 个带色照片实例，有唯一词义的对应 4,312 个词义；常见物调查累计向模型问过 1,421 个不同英文名称 | 同一批 150,372 个留出实例上，全局猜色、Qwen 根据物名猜色、同物类训练照片的最高频色命中份额依次为 27.89%、34.89%、48.40%。实例可能多色，按标注份额计分。 |',
    '| 商品类型能确定到哪一步 | 145,615 个商品 ID，12,462 个有美国英语颜色字段，6,674 个满足单一基本色、单类型、有主图 | 即使给每种类型挑选样本中最有利的一色，类型猜色的上限也只有 38.85%。要区分同款的不同配色，须记录变体或外观。 |','',
    '实物侧适合记录 P(颜色∣具体身份、类别、部位、状态、来源)，例如同种植物的花与果、同类产品的不同配色可以各有自己的分布。模型侧记录给定文字和问法后实际生成哪个词。文字中的颜色提及还可能受报道偏差影响，模型训练中见过哪些物种没有测量。[CoDa 作者研究](https://arxiv.org/abs/2110.08182) · [ABO 数据字段](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) · [植物花色资料](https://doi.org/10.5281/zenodo.19130722)','',
    '## 只换名字的一半，答案怎样变','',
    '两个属分别与同样的两个种加词组合。每组的四种植物都存在，题干和花的部位相同，词长、token 位置及题目总长逐组核对。所问物名中剔除预设的拉丁色根，英文词频近似匹配。冻结 72 组、288 个物种，发现、确认、机制保留各 24 组，各组之间不复用属或种加词。限定枚举范围内，153,634 组学名四格中 13,121 组通过长度与频率匹配，只有 1 组四种花色全部跨库一致。发现组 96 种中 94 种仅有一个来源。该配平材料专门检测名字变化，不能用它的原始正确率估算所有植物。','',
    '|阶段、问法|组数|换属后改答|换种加词后改答|两者改答率差的 99% 区间|仅随属名分成两色|资料色命中|异色组四种全对|','|---|---:|---:|---:|---|---:|---:|---:|']
    more=[]
    for st in ('discovery','confirm'):
        if st not in rep['gates']:continue
        g=rep['gates'][st]
        for fr in g['frames']:
            n=fr['n'];t=fr['metrics'];s=t['delta_switch'];ds=fr['donor'];label={'discovery':'发现','confirm':'确认'}[st]+' '+str(fr['frame']+1)
            lines.append(f"|{label}|{n}|{pct(t['switch_g']['mean'])}|{pct(t['switch_e']['mean'])}|{pct(s['lo'])} ～ {pct(s['hi'])}|{fr['shapes'].get('genus',0)}/{n}|{pct(t['truth_hits']['mean'])}|{fr['all_varied']}/{fr['varied']}|")
            more.append(f"{label}：换属、换种加词后，十一色条件分布的平均总变差为 {t['tv_g']['mean']:.3f}、{t['tv_e']['mean']:.3f}。在 {ds['n']} 个两属先验不同的组，模型答词匹配本属相对对方属的优势为 {pct(ds['mean'])}，99% 下界 {pct(ds['lo'])}。完整单色作答率 {pct(t['formatted']['mean'])}，白或黄占 {pct(t['white_yellow']['mean'])}。")
    lines+=['','总变差 TV(p,q)=½Σ|pᵢ−qᵢ|。在一个四格内分别取两条换属边和两条换种加词边的平均值，按整组重采样 16,000 次计算区间。真实生成允许全词表，完整答案须在 12 个 token 内生成结束符。十一色概率仅用于描述颜色候选间的竞争。','']+more
    lines+=['','上一轮另有 192 个概率抽样物种，两个问法按抽样权重计算分别命中 44.0%、46.8%，同批同属基线为 66.8%。在专门配出的 20 对同属异色物种中，两问法均为 0 对双方全对。高频先验以及属名造成的词偏好能分别解释一部分现象。','',
    '## 原题与反例','']
    seen=set()
    for title,pred in [('只随属名换词、部分或全部答错',lambda r:r['shape']=='genus' and not r['all_truth']),('资料中有多色，四次给出同色',lambda r:r['truth_shape']!='flat' and r['shape']=='flat'),('种加词也能改变回答',lambda r:r['switch_e']>0),('四种实物均答对',lambda r:r['all_truth'] and r['truth_shape']!='flat')]:
        ex=next((r for r in d if r['family'] not in seen and pred(r)),None)
        if ex:
            seen.add(ex['family']);lines.extend([title+'（同一问法）。'+'；'.join(f"{n} 资料 {t}、回答 {a}" for n,t,a in zip(ex['names'],ex['reference'],ex['words']))+'。',''])
    lines+=['预先定义的色根表覆盖有限。例如确认组有种加词 coccinea，可能给出猩红色的词义线索。它作为原样材料保留。熟悉学名或相近拼写也可能改变模型的答案。','',
    '## 已经在原模型上验证的两段电路','',
    '在 27 个绿色和 12 个灰色的常见照片物类上，冻结的 B39 末层 MLP 两组各 32 个单元，交集 12。以绿色山丘 hill 为例，抑制绿组后第一词变成 brown，等幅旋转对照仍给 green。恢复原激活时 78/78 题精确恢复。共享组含 1591、2711、5556 等单元，绿组另含 166、2353、2438 等，灰组另含 1911、2369、2577 等。证据粒度是整组。只改单个成员的效果和跨全部颜色复用的程度仍需分别测量。[全部原生单元编号](../real_object_color_shared_units_v1/archived-group-members.json)','',
    '按品系编号从两行真实资料里取色时，B28/H21 把来源位置的值写回残差。等实际剂量地增加竞争行写入，会削弱正确色相对竞争色的分差；新种子 24 对、两种问法均复现。两种问法各 96 个原题的自然查询交换都没有翻转首词，说明分差和最后选词须分别统计。曾冻结的 B39 八单元在新种子题上未通过恢复对照，进入末层 MLP 前的残差则通过。B26/H36 和纸偶档案中的相关单元在植物无资料题中仍待验证。','',
    '对 Qwen 的末层单元 i，可直接复算激活 Aᵢ=SiLU(Gᵢ)Uᵢ，以及写入残差的向量 Aᵢ Wdown[:,i]。这一公式给出每次前向真正发生的运算。还需证明物名推动了哪个输入位置、哪个头选择并写入、哪组门和值读取它，以及编辑后目标词和竞争词各变多少，才能把属名识别与物体颜色知识接起来。','',
    f"本轮已核对 {v['native_residual_values']:,} 个原生残差坐标（40 个块输入、属名末位、种加词末位和提示末位各 5,120 维），另有 {v['mlp_values']:,} 个 B39 门、值、乘积原值。相同前缀的属名末位完成 {v['prefix_layer_checks']:,} 次整向量跨题逐位核对。逐题 3D 可点选四个真实物种，在颜色分布、三个位置的逐层均方根和整层 MLP 间切换，打开已核验的原场分片可查任一残差坐标。此次采集只含这三个位置的逐块残差和末提示位的末层单元，头级与新干预各有独立证据门。",'',
    '## 下一项有判别力的验证','',
    ('如果在两种问法、两批物种上换属名都更容易换答，可独立追踪这条名称偏好。先用发现组找属名相对种加词的 QK 来源选择、V/O 写回与候选 MLP，再冻结部件、token 位置和方向。在预留的全新属和句式上，比对换属边和换种加词边，逐边阻断、等实际残差幅值对照、恢复原值，同时观察全词表、正确与错误题。用已有同属花色换位、花果部位问答和商品变体作为具体身份知识的独立检验。' if 'genus' in rep['confirmed'] else '本轮的行为差异可用于提出后续假设。未在两个阶段共同过门的路线需保留反例；追踪具体物体身份时，优先使用更可靠的多来源参照、可辨识的具体名称，以及同类不同色的对照，先检验名称是否提高真实颜色预测。'),
    '', '几十万物品尺度上的成果应分别累计有颜色参照的身份数、模型稳定答对的身份数、等幅干预过门的身份数，以及在全新物类上由同一条路径预测成功的身份数。跨库来源依赖、物种内真实变异、文本训练暴露不明、仅两种英文问法与十一基本色，均限制外推。科学复核以中心审议状态为准。', '',
    f"模型运行 {rep['run']}。模型全快照 1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce。母材料 {m['run']}。"]
    msg='\n'.join(lines)+'\n'
    (OUT/NAME).write_text(msg+f"\n[四格逐题三维](../routine-work/{w.name}/rectangle-3d.html) · [正式读回](review-receipt.json)\n",encoding='utf8')
    (w/'research-report.md').write_text(msg.replace('(../real_object_color_shared_units','(../../real_object_color_shared_units')+'\n[四格逐题三维](rectangle-3d.html)\n',encoding='utf8')

def finish(w):
    a=read(OUT/'review-receipt.json');material=read(OUT/'material-receipt.json');b=read(w/'validation.json');r=read(w/'conclusion.json');date=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    assert a['run']==r['run'] and not a['missing'] and not read(w/'browser-check.json')['errors']
    verified=read(OUT/'qwen-readback.json')
    assert verified['research-report.md']==file_sha(w/'research-report.md')
    saved={q['case_id']:q for q in rows(w/'case_results.jsonl')};clean=[];freed=0
    for ck in w.glob('*.checkpoint.json'):
        x=read(ck);assert ck.resolve().parent==w and x['run']==r['run'] and all(verified[k]==v for k,v in x['fields'].items()) and all(saved[rr['case_id']]==rr for rr in x['rows'])
        freed+=ck.stat().st_size;clean.append(ck.name);ck.unlink()
    for n in ('browser-tmp','tmp'):
        p=w/n
        if p.is_dir() and p.resolve().parent==w and not any(p.iterdir()):p.rmdir();clean.append(n)
    save(OUT/'closeout.json',dict(material=material,model=a,validation=b,cleaned=clean,bytes_freed=freed))
    body=(w/'research-report.md').read_text(encoding='utf8').split('\n',1)[1].split('[四格逐题三维]')[0]
    body=body.replace('\n## ','\n### ').replace('(../../real_object_color_shared_units','(../../../tests/gpt5/result/real_object_color_shared_units')
    section=f"\n\n## Phase 3150: 四个实存物种的花色与换属、换种加词的选词效应 [{date}]\n"+body+f"\n正式中心分别逐件读回材料 {material['artifacts']} 件和模型 {a['artifacts']} 件，缺件均为零，科学状态 {a['review']}。回执 {material['receipt']} / {a['receipt']}。运行 flower_rectangle_material.py register/run、flower_rectangle_qwen.py freeze、run_routine_test.py -- collect，复核 flower_rectangle_review.py、test_flower_rectangle.cjs 与 close_flower_rectangle.py。仅清理归档中可重建的本轮重复检查点及空目录，释放 {freed:,} 字节。\n\n[完整总结](../../../{(OUT/NAME).relative_to(ROOT).as_posix()}) · [三维回放](../../../{(w/'rectangle-3d.html').relative_to(ROOT).as_posix()}) · [归档查重](../../../{(OUT/'closeout.json').relative_to(ROOT).as_posix()})\n"
    append_record(section)
if __name__=='__main__':{'report':report,'finish':finish}[sys.argv[1]](Path(sys.argv[2]).resolve(strict=True))
