"""Independently check per-case suffixes of winning tokens and display native answer fields."""
import json
import sys
from pathlib import Path

import numpy as np

from flower_choice_depth import COLORS, END, OUT, ROOT, STEPS, WORK, file_sha, read, rows, save

PAGE = '物品原值-3D.html'
SUMMARY = '实物颜色与模型电路-系统总结.md'


def last_unbroken(mask):
    index = len(mask)
    while index and mask[index - 1]:
        index -= 1
    return index if index < len(mask) else None


def native_chunks(w, case_ids):
    files = {}
    max_bits = 0
    for start in range(0, len(case_ids), 96):
        expected = case_ids[start:start + 96]
        for begin in range(0, 81, 10):
            old = begin == 80
            path = WORK / f'discovery-{start}-B39.npz' if old else w / f'answer-residual-{start:03}-{begin:02}.npz'
            with np.load(path, allow_pickle=False) as z:
                assert z['ids'].tolist() == expected
                steps = [79, 80] if old else list(range(begin, min(begin + 10, 79)))
                if old:
                    bits = np.stack([z['post'], z['y']], axis=1)
                else:
                    assert z['steps'].tolist() == steps
                    bits = z['bits']
                assert bits.shape == (len(expected), len(steps), 5120) and bits.dtype == np.uint16
                max_bits = max(max_bits, int((bits & 0x7fff).max()))
                assert max_bits < 0x7f80
            files[path.name] = dict(hash=file_sha(path), steps=steps, parent=old)
    return files, float(np.array([max_bits << 16], np.uint32).view(np.float32)[0])


def check(w):
    c = read(w/'conclusion.json')
    recs = rows(w/'case_results.jsonl')
    qs = rows(w/'questions.jsonl')
    assert c['audit'] and c['verified'] == c['n'] == len(recs) == len(qs) == 196
    ids = [r['case_id'] for r in recs]
    files, scale = native_chunks(w, ids)
    items = []
    with np.load(w/'boundary-competition.npz', allow_pickle=False) as z:
        assert z['ids'].tolist() == ids and z['steps'].tolist() == STEPS
        m = {k:z[k] for k in ('top','runner','actual_margin','pair_margin','ties','gap','pooled')}
    assert all(a.shape[:2] == (196,81) and np.isfinite(a).all() for a in m.values())
    assert m['pooled'].shape[-1] == len(COLORS)
    assert np.all(m['ties'] >= 1) and np.array_equal(m['ties'] > 1, m['gap'] == 0)
    for i,(r,q) in enumerate(zip(recs, qs)):
        assert q['case_id'] == r['case_id'] and all(r['verified'].values())
        top = m['top'][i]
        margin = m['actual_margin'][i]
        exact = top == r['final_id']
        assert np.array_equal(margin[exact],m['gap'][i,exact]) and (margin[~exact] <= 0).all()
        assert np.array_equal(m['runner'][i,-1],r['competitor_id']) and exact[-1]
        pooled = m['pooled'][i]
        ix = COLORS.index(r['actual'])
        other = np.delete(pooled,ix,axis=1).max(1)
        colour_margin = pooled[:,ix] - other
        masks = [exact, margin > 0, margin >= 1, colour_margin > 0, colour_margin >= 1]
        assert [last_unbroken(mask) for mask in masks] == [r['sustained'][k] for k in ('exact','unique','one','colour','colour_one')]
        assert r['first'] == next(j for j,win in enumerate(exact) if win)
        assert r['exits'] == sum(bool(a and not b) for a,b in zip(exact,exact[1:]))
        ballot = pooled[[62,64,66]].argmax(1).tolist()
        vote = sorted(set(ballot),key=lambda v:(ballot.count(v),max(j for j,a in enumerate(ballot) if a==v)))[-1]
        assert r['predictions']['vote'] == COLORS[vote]
        items.append(dict(id=r['case_id'],name=r['name']+' · 问法 '+str(r['frame']+1),aliases=[r['name'],r['reference'],r['actual']],
            text=q['actual_input'],answer=r['text'],reference=r['reference'],first=STEPS[r['first']],
            sustained=STEPS[r['sustained']['exact']],exits=r['exits'],ids=q['input_ids'],output=r['tokens'],
            margin=margin.tolist(),pair=m['pair_margin'][i].tolist(),pooled=pooled.tolist(),top=top.tolist(),
            runner=m['runner'][i].tolist(),ties=m['ties'][i].tolist(),gap=m['gap'][i].tolist(),batch=96*(i//96),offset=i%96))
    validation = dict(questions=len(items),boundaries=len(STEPS),coordinates=5120,
        new_native_values=len(items)*79*5120,reused_native_values=len(items)*2*5120,
        new_chunks=sum(not f['parent'] for f in files.values()),parent_chunks=sum(f['parent'] for f in files.values()),
        onset_checks=len(items)*5,endpoint_bitwise=c['verified'],maximum_absolute_coordinate=scale)
    save(w/'validation.json',validation)
    limits = dict(margin=float(max(abs(m['actual_margin']).max(),abs(m['pair_margin']).max())),
                  pooled=[float(m['pooled'].min()),float(m['pooled'].max())],native=scale)
    return c,recs,items,files,limits


def display(w,items,files,limits):
    data = dict(items=items,files=files,steps=STEPS,colors=COLORS,limits=limits)
    libraries = ROOT/'frontend/node_modules'
    plot = libraries/'plotly.js/dist/plotly-gl3d.min.js'
    zipjs = libraries/'fflate/umd/index.js'
    template = Path(__file__).with_name('flower_choice_depth_view.html').read_text('utf8')
    html = template.replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',zipjs.read_text('utf8'))
    escaped = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    license_text = plot.with_suffix('.js.LICENSE.txt').read_text('utf8') + '\n' + (libraries/'fflate/LICENSE').read_text('utf8')
    (w/PAGE).write_text(html.replace('__DATA__',escaped)+'<template>'+license_text.replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',[{k:x[k] for k in ('id','name','aliases')} for x in items])
    x = next(r for r in items if r['reference']!=r['answer'] and r['exits'])
    fn = f"answer-residual-{x['batch']:03}-70.npz"
    with np.load(w/fn,allow_pickle=False) as z:
        raw = (z['bits'][x['offset'],8].astype(np.uint32)<<16).view(np.float32)
    parent_name = f"discovery-{x['batch']}-B39.npz"
    with np.load(WORK/parent_name,allow_pickle=False) as z:
        final = (z['y'][x['offset']].astype(np.uint32)<<16).view(np.float32)
    save(w/'view-check.json',dict(page=PAGE,id=x['id'],n=len(items),boundaries=len(STEPS),raw=x['margin'][0],
        raw_pool=x['pooled'][0][0],filename=fn,step=78,coordinates=[float(raw[0]),float(raw[-1])],scale=limits['native'],
        parent_name=parent_name,final_coordinates=[float(final[0]),float(final[-1])]))


def write_report(w,c,recs):
    summary=c['onsets']
    table=['|同一物种在两种问法下的完整回答|物种数|问法一，全词表|问法二，全词表|问法一，十一色|问法二，十一色|',
           '|---|---:|---|---|---|---|']
    for k,label in [('stable_correct','两问均答参照色'),('stable_wrong','两问均答同一错误色'),('wording_varied','换问法后颜色不同')]:
        group=summary[k]
        def median(metric,f):
            a=group[f]['onsets'][metric]
            v=a['median']
            label=STEPS[int(v)] if v==int(v) else STEPS[int(v)]+' 与 '+STEPS[int(v)+1]+' 之间'
            return f"{label}（{a['n']} 道）"
        table.append('|'+ '|'.join([label,str(group[0]['cases']),median('exact',0),median('exact',1),median('colour',0),median('colour',1)])+'|')
    x=next(r for r in recs if r['stratum']=='stable_wrong' and r['exits'] and r['sustained']['unique'] is not None)
    vote='\n'.join(f"|{g['frame']+1}|{g['scores']['vote']['hits']}/98|{g['scores']['pool']['hits']}/98|{g['scores']['modal']['hits']}/98|{g['scores']['vote']['diff_both']}/{g['different']}|{g['lower']:+.3f}|" for g in c['gates'])
    table_text='\n'.join(table)
    body=f"""# Qwen3-14B 何时开始持续偏向它最后说出的颜色？

98 种植物、49 对属名、两种问法，共用先前已有完整自由回答的 196 道原题。保持模型、词表、实际输入和答案位置相同，补采从嵌入到 40 层注意力后与 MLP 后的残差。每一处均有 5,120 个原生 BF16 坐标。全词表包含 151,936 个 token。末层前后残差和全词表的两次完整读出，196/196 题逐位重合。本轮新增的是每题早先 79 个边界的原场，最后两个边界复用旧档。另行冻结的 192 道题仍然封存。

## 持续领先与答对花色

把每个中间向量送入同一个最终归一化和输出矩阵。令 zᵦ＝W输出 RMSNorm(hᵦ)，用最终实际首词 t 的分数减去当时所有其他词中的最高分。持续领先的起点要求从该处直到末层每次检查都保持领先。全词表栏按原模型的确定性并列规则，十一色栏要求同一基本色的拼写合并分数严格领先。表中给出有定义的逐题起点的中位数和分母。B 从 0 编号，attn、mlp 分别指该部件的输出加入残差之后。

{table_text}

两问法分别有 {summary['all'][0]['left_after_first']} 和 {summary['all'][1]['left_after_first']} 题，最终首词曾经领先、退出、再领先。另有 6 道末端并列，严格唯一领先起点均无。反例 {x['name']} 的第 {x['frame']+1} 种问法，实物参照为 {x['reference']}，模型在两种问法下都答 {x['actual']}。该词第一次领先在 {STEPS[x['first']]}，持续领先从 {STEPS[x['sustained']['exact']]} 开始。正确和稳定错误的全词表中位数在每种问法内相同；仅凭何时领先，无法区分这两种情况。

## B32 能提前预报什么

预先固定用 B30、B31、B32 三个 MLP 后十一色各自的首选投票，三色各一票时取最近一层。预测目标是模型最终说出的完整词。这条规则在两个问法均未通过：要求准确率至少 75%，实际回答不同的物种对须至少 55% 双方预报正确，而且要比全部五个基线各高至少 5 个百分点，按属名对重采样的一侧 99% 同时下界大于零。

|问法|投票命中|只读 B32 十一色|另一问法、排除本对的常答词|异答对双方预报正确|对全部基线最低增益的 99% 下界|
|---|---:|---:|---:|---:|---:|
{vote}

## 对真实物品颜色电路的意义

同一照片实例的颜色、一个物种的典型花色和语言模型最偏好的词，分别保留。此前归档中，119,522 种植物有花色参照，1,569 个留出物种按同属猜色的命中率为 69.47%，统一猜色为 38.56%。在 150,372 个留出照片实例上，只给物名时 Qwen 的命中份额为 34.89%，按同类训练照片的颜色频率猜为 48.40%。照片中同一个词义涵盖许多个体。实物关系适合表示为 P(颜色｜身份、部位、状态、观察条件)。

机制证据最强的一段仍来自 39 个常见物类的绿灰竞争。B39 两组各 32 个 MLP 单元共享 12 个，匹配剂量抑制改变选词分差，78 道原题恢复原输出。B29/H14 的来源作用依赖问法。显式资料的 B28/H21 与人工档案的 B26/H36 有选源证据。对这批学名题，先前末层前后有 16 题更换首词，其中 9 题两端都唯一领先。新采的全层读出能定位何时接近最终输出；用最终归一化观察早期层可能失真，也无法单凭相邻两点画出因果边。全词表、十一色和实物真值要分别评价，因果覆盖仍限于原干预材料。

下一阶段只复用这些已存原场。优先比较配对物种在接近末层时，哪一次注意力或 MLP 更新扩大了两者实际竞争词之间的差异，以及能否超过同层随机部件、问法和常答颜色的预测。两种替代解释分别是身份特有的信息传入，和共同问法抬高某个常见词。先把能区分二者的一条预测和独立材料冻结；若可复现，再对来源到末层的连接逐边干预、匹配原生残差位移并恢复。B32 投票规则本轮结案。

运行 {c['run']}。执行 flower_choice_depth.py history、freeze、collect，flower_choice_depth_review.py 逐题检查五种持续判据、全部原场和投票规则，test_choice_depth.cjs 测试回放。逐题可切换竞争、十一色和原残差三种读数，原残差需选择该运行配套文件，末层两处使用父运行的原文件。题目只有末输入位置的跨层采集，其他位置缺测。

[逐题原值与 3D 回放]({PAGE}) · [全部实际回答、反例及起点](case_results.jsonl)
"""
    (w/'研究结果.md').write_text(body,encoding='utf8')


def cumulative_report(w):
    from flower_choice_depth import RESULT
    import os
    def link(label, path):
        assert path.is_file()
        return '['+label+']('+Path(os.path.relpath(path,w)).as_posix()+')'

    older = link('植物、照片、品系、色卡的留出对照',RESULT/'fruit_observation_time_v1/实物颜色与选词电路-系统总结.md')
    negatives = link('同一物名的正例与明确反例',RESULT/'vaw_colour_polarity_v1/物品颜色与选词电路-系统总结.md')
    four = link('真实学名四格实验',RESULT/'flower_name_rectangles_v1/真实物品颜色与模型电路-系统总结.md')
    units = link('52 个单元的原生索引',RESULT/'real_object_color_shared_units_v1/archived-group-members.json')
    edits = link('绿灰原生干预与恢复回放',RESULT/'photo_colour_random_readout_v1/原生选词与等幅干预-3D.html')
    end = link('末层前后逐题复核',END/'研究结果.md')
    txt=f"""# 十万级真实物品的颜色规律与 Qwen3-14B 内部电路

截至 Phase 3187，外部资料已覆盖十万级有花色记录的物种，内部因果检验已定位到常见物名绿灰选词的一段末层 MLP。贯通具体物品身份、属性检索、竞争色词和最终输出的通用电路仍待验证。覆盖需分别回答三个问题：有多少实物带参照，向模型问过多少不同物名，在多少类物品上实际改过内部计算。

## 实物侧的统计规律

|资料|留出或实测结果|可用于回答的问题|
|---|---|---|
|植物|269,720 个标准化名称中 119,522 个物种有花色参照；其中 107,180 仅一库有值，7,651 跨库一致，4,691 有分歧。在 1,569 个跨库一致的留出物种上，按同属猜色命中 69.47%，统一猜色为 38.56%。|已知所属的属，可以缩小典型花色的范围。|
|照片|957,685 个带色实例中 760,742 个能唯一对到 4,312 个词义。在 150,372 个留出实例上，统一猜色、Qwen 只读物名、同类训练照片的众数，命中份额分别为 27.89%、34.89%、48.40%。|物名能预报一点外观；同名异色需要另外的观察条件。|
|商品与果实|145,615 个商品 ID 中有 12,462 个有美区英文颜色字段。6,674 个严格单色、单类型且有主图的商品，即使事后给每个类型挑一种色也仅覆盖 38.85%。923 条有往年记录的果实观测，加入相同品系往年成熟色后，命中由 777 条增至 873 条。|具体款式、品系与成熟状态会改变预测。|
|实测色样|76 种留出规格、2,320 条英语命名中，结合光照、反射光谱、标准观察者及近邻命名记录命中 67.69%，统一词频为 26.59%。|测量反射光能约束颜色命名；人对同一色样也可能用不同的词。|

例如照片中的两根香蕉，第一根被明确标为黄，另一根被明确标为绿且排除黄。模型收到相同的 banana 题干，两次读出的十一色首选都是黄。这个反例划清了只给名字时能解释什么。照片实例、物种、商品各有计数单位，不能相加当成研究过的物种数。以上统计也没有逐项测量物体颜色的光学或化学成因。{older} · {negatives}

## 哪些部件对颜色词起作用

|输入条件及部件|证据|限制|
|---|---|---|
|只给常见物名，B39 MLP|27 个偏绿、12 个偏灰物类，两种问法。两组各 32 单元，共享 12 个。等剂量抑制相对旋转对照额外降低绿词优势 2.275、2.260 logit，灰词优势 1.509、1.408。78/78 原题恢复原输出。|整组局部干预有效；在新语义类上预测自然偏好，只超过 68/128、88/128 组随机单元，门槛为 122/128。|
|物名来源，B29/H14|该头从物名位置读得的信息与部分绿灰分差相关，来源干预在绿词第二问法过门。|换问法或换目标色未稳定复现，接到上述 B39 单元的因果边仍缺。|
|题中有竞争档案，B28/H21 与 B26/H36|前者在真实品系资料中有选择相关行的干预证据，后者在人工指定颜色记录中有选源证据。|不知道答案时回想一个物体的颜色，和读出题面给出的颜色，是两个机制问题。|

在原模型中，单元 i 的写入为 SiLU(Gᵢ) × Uᵢ × W下投影[:,i]。G 和 U 随题目状态改变，下投影列把该单元的值送回残差。共享单元举例为 1591、2711、5556，偏绿组独有 166、2353、2438，偏灰组独有 1911、2369、2577。hill 在一次绿组抑制后从 green 改答 brown，等幅旋转仍答 green。已测因果效应的粒度为整组，单个成员能否识别某个物品仍须逐项检验。{units} · {edits}

## 一条贯穿外部关系与内部计算的反例

在真实学名四格中，Faramea bahiensis 的档案花色为白，Faramea brevipes 为绿；同一问法下模型对两者都答白。把属名换成 Tragia，保留这两个种加词，模型对两种植物都答绿，而它们的档案花色分别为绿和白。四个真实对象证明了这组回答能随属名改变，同时它对同属两种实物的区分仍然失败。{four}

最新一批 98 个物种、196 道已曝光原题，35 种两问均正确，39 种两问均答同一错误色，24 种换问法改色。给每个中间残差接上最终的归一化与词表，正确组与稳定错误组的首词持续领先起点中位数均为问法一 B37 MLP 后、问法二 B38 MLP 后。较早的 B30–B32 三层投票只猜中 26/98 和 42/98。全部 196 题的末层前后残差与两次全词表读出均已逐位核对。此前在同一批题上，末层使 16 题换成另一个色词，只有 9 题两端都唯一最高。B39 的这组事实说明读得出和说得出可以测准，正确回忆具体花色仍有待解释。{end} · [本轮逐题结果](研究结果.md) · [本轮三维回放]({PAGE})

## 下一项能实质推进什么

优先研究同属异色和异属同色的配对，使只猜大类常见色、认对具体身份、沿用问法常答词给出不同预测。用现有残差给发现组的每一次注意力与 MLP 更新分账；在看新家族输出前冻结具体来源位置、候选部件、目标竞争词及效应方向。先验收完整自由回答与简单基线比较，再做逐边阻断、实际残差位移等幅对照、同题原生恢复。按独立物类、问法、正确与稳定错答分别计数；每一条通过的边都能回查到原题及失败样本。最后以未见物品的预测能力扩展覆盖，避免仅以再次采样或新增色名累计机制成果。
"""
    (w/SUMMARY).write_text(txt,encoding='utf8')


if __name__=='__main__':
    work=Path(sys.argv[1]).resolve(strict=True)
    conclusion,records,items,files,limits=check(work)
    display(work,items,files,limits)
    write_report(work,conclusion,records)
    cumulative_report(work)
