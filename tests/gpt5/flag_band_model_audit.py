"""Verify the frozen flag experiment from free text, emitted tokens and BF16 arrays."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from flag_band_sources import COLORS, D, ROOT, read, rows, save, file_sha


def decode_words(text, ended):
    words = [s.strip().casefold() for s in text.split(',')]
    words = ['gray' if s == 'grey' else s for s in words]
    return words if ended and all(w in COLORS for w in words) else []


def verify_native(work, answers, units, tokenizer, eos):
    seen = set()
    count = 0
    for full_path in sorted(work.glob('*-B39.npz')):
        step_path = full_path.with_name(full_path.name.replace('-B39', '-steps'))
        with np.load(full_path, allow_pickle=False) as full, np.load(step_path, allow_pickle=False) as step:
            case_ids = full['ids'].tolist()
            for k in ('g', 'u', 'a'):
                assert full[k].dtype == np.uint16 and full[k].shape == (len(case_ids), 17408)
            native = np.stack([full[k][:, units] for k in ('g', 'u', 'a')], axis=1)
            values = step['values']
            expected = {(cid, j) for cid in case_ids for j in range(len(answers[cid]['generated_ids']))}
            actual = list(zip(step['ids'].tolist(), step['step'].tolist()))
            assert len(actual) == len(set(actual)) and set(actual) == expected
            assert values.dtype == np.uint16 and values.shape == (len(actual), 3, len(units))
            table = dict(zip(actual, range(len(actual))))
            for i, cid in enumerate(case_ids):
                answer = answers[cid]
                tokens = answer['generated_ids']
                assert cid not in seen and tokens and answer['first_token_id'] == tokens[0]
                assert answer['eos'] == (tokens[-1] in eos) and not eos.intersection(tokens[:-1])
                decoded = tokenizer.decode(tokens[:-1] if answer['eos'] else tokens, skip_special_tokens=False)
                assert decoded == answer['output'] and answer['full_field'] == full_path.name
                assert answer['steps_file'] == step_path.name
                np.testing.assert_array_equal(native[i], values[table[cid, 0]])
                seen.add(cid)
            count += len(actual)
    assert seen == {cid for cid, r in answers.items() if 'output' in r}
    return count


def check(work):
    from transformers import AutoTokenizer
    from flag_band_qwen import F
    plan = read(work/'protocol.json')
    assert file_sha(work/'questions.jsonl') == plan['dataset']['content_sha256']
    qlist = rows(work/'questions.jsonl')
    questions = {q['case_id']: q for q in qlist}
    alist = rows(work/'case_results.jsonl')
    answers = {r['case_id']: r for r in alist}
    assert len(answers) == len(alist) == len(questions) == len(qlist) and answers.keys() == questions.keys()
    result = read(work/'conclusion.json')
    assert result['state'] == 'completed' and result['prepared'] == len(answers)
    tokenizer = AutoTokenizer.from_pretrained(F.B.MODEL, local_files_only=True)
    eos = read(Path(F.B.MODEL)/'generation_config.json')['eos_token_id']
    units = plan['analysis']['selection']['units']
    step_count = verify_native(work, answers, units, tokenizer, set(eos if isinstance(eos,list) else [eos]))
    groups = defaultdict(dict)
    malformed = []
    skipped = []
    for cid, r in answers.items():
        q = questions[cid]
        if 'output' not in r:
            assert r.get('missing') and q['stage'] not in result['gates']
            skipped.append(cid)
            continue
        for key in ('code','task','frame','stage','expected','family_id'):
            assert r[key] == q[key]
        assert r['noun'] == q['noun'] and r['input'] == q['prompt']
        seq = q['seq']
        t = q['task']
        expected = (seq if t == 'forward' else list(reversed(seq))) if t in ('forward','reverse') else [seq[int(t)]]
        words = decode_words(r['output'], r['eos'])
        assert words == r['words'] and r['correct'] == (words == expected)
        if len(words) != len(expected):
            malformed.append(cid)
        groups[q['stage'], q['frame'], q['code']][t] = (words, r['output'])
    assert len(skipped) == result['unopened'] and len(answers)-len(skipped) == result['measured']
    scores = {(x['stage'],x['frame'],x['code']): x for x in read(work/'paired-scores.json')}
    details = []
    for (stage,frame,code), tasks in groups.items():
        src = scores[stage,frame,code]
        q = next(q for q in qlist if q['code']==code)
        seq = q['seq']
        fw, bw = tasks['forward'][0], tasks['reverse'][0]
        single = [tasks[str(j)][0] for j in range(len(seq))]
        assert set(tasks) == {'forward','reverse',*(str(j) for j in range(len(seq)))}
        inventory = sum(Counter(w)==Counter(seq) for w in (fw,bw))
        both = fw == seq and bw == seq[::-1]
        hits = sum(w==[color] for w,color in zip(single,seq))
        assert src['seq'] == seq and src['inventory'] == inventory/2 and src['both'] == both
        assert src['all_single'] == (hits==len(seq)) and src['single_accuracy'] == hits/len(seq)
        details.append(dict(stage=stage,frame=frame,code=code,name=q['noun'],family=q['family_id'],
            seq=seq,forward=tasks['forward'][1],reverse=tasks['reverse'][1],single=[tasks[str(j)][1] for j in range(len(seq))],
            inventory=inventory,both=both,nonpal=seq!=seq[::-1],hits=hits,all_positions=hits==len(seq)))
    assert len(scores) == len(details)
    for stage, gate in result['gates'].items():
        for f in gate['frames']:
            sub=[x for x in details if (x['stage'],x['frame'])==(stage,f['frame'])]
            assert len(sub)==f['n'] and len({x['family'] for x in sub}) == f['groups']
            assert sum(x['inventory'] for x in sub)==round(f['inventory']*2*len(sub))
            assert sum(x['both'] and x['nonpal'] for x in sub)==f['both_nonpal']
            assert sum(x['all_positions'] for x in sub)==f['all_single']
    audit = dict(measured=result['measured'],unique_names=len({x['code'] for x in details}),
        token_steps=step_count,native_units=len(units),first_field_matches=result['measured'],
        missing_cases=skipped,invalid_number_or_format=malformed,object_pairs=details)
    save(work/'band-audit.json', audit)
    return result, audit


LABELS = dict(inventory='组成色',order='双向顺序',position='逐位置',dissociation='列对但单问错')
STAGES = dict(calibration='校准',A='留出 A',B='留出 B')


def report(work, result, audit):
    pairs = audit['object_pairs']
    source = read(D/'conclusion.json')
    lines = ['# 已知旗名，Qwen3-14B 能说出有哪些颜色、怎样排列、每条是什么色吗？','',
        f"{source['raw']} 个图册条目中，{source['admitted']} 面的两个或三个条带同时得到出版文字与独立图样支持。在只给名字、条数和方向的条件下，实际完成 {audit['unique_names']} 面旗、{result['measured']} 道自由生成题；其余 {result['unopened']} 道保留了未运行原因。每一面有两种措辞。冻结的 10 面校准旗属 2 个图形家族，A 的 19 面属 9 个新家族，B 的 19 面属 10 个新家族。", '',
        '组成色按多重集评分，重复出现的条带也须答出。双向都对要求同一面旗换指令后也排对，排除正反相同的旗。单问各条时，所有位置答对才记一面。完整生成直到结束标记或冻结上限。解析允许逗号两边空格、大小写和 grey/gray。A 为 18 面横条、1 面竖条，B 为 13 面横条、6 面竖条；检验按家族处理相似图样，对竖条的推广能力尤其有限。','',
        '|材料／问法|旗面／家族|组成色正确的完整回答|双向都对／正反不同的旗|各位置单问均对|正反都对但单问有错¹|通过的独立判据|',
        '|---|---:|---:|---:|---:|---:|---|']
    for stage in STAGES:
        if stage not in result['gates']:continue
        gate=result['gates'][stage]
        for f in gate['frames']:
            n=f['n']
            routes='、'.join(LABELS[k] for k,v in f['routes'].items() if v) or '无'
            if stage=='calibration': routes='格式通过' if f['format_pass'] else '格式未过'
            lines.append(f"|{STAGES[stage]}／{f['frame']+1}|{n}／{f['groups']}|{round(2*n*f['inventory'])}/{2*n}|{f['both_nonpal']}/{f['nonpal']}|{f['all_single']}/{n}|{f['ordered_fail_single']}/{n}|{routes}|")
    confirmed='、'.join(LABELS[k] for k in result['confirmed']) or '无'
    lines.extend(['','¹ 该列依冻结定义包含正反相同的旗。冻结的行为门要求两种问法分别达到准确率、对照优势和按整个图形家族重抽样的不确定性要求。',
        f'两个独立面板、两种问法共同通过的项目为「{confirmed}」。两个面板的物理参照色均用于构造对照。预留面板的模型答案只在上一阶段过门时采集。'])
    if 'B' not in result['gates']:
        lines.append('未开放 B 的 19 面旗。A 须有同一项能力在两种问法都通过，才有资格打开 B；该规则在第一次模型推理前已冻结。' if 'A' in result['gates'] else '校准未过，A 和 B 均保留。')
    lines.extend(['','|留出集／问法|列表格式／单词格式|组成色命中，门 70%|双向都对，门 60%|单问全对，门 60%|组成色相对两个对照的最弱优势／99% 下界|',
        '|---|---:|---:|---:|---:|---|'])
    for stage, gate in result['gates'].items():
        if stage=='calibration':continue
        for f in gate['frames']:
            comp=f['comparisons']['inventory']
            advantage=(f"{min(comp['gains'].values()):+.1%}／{comp['interval'][0]:+.1%}" if comp['gains'] else '无')
            lines.append(f"|{stage}／{f['frame']+1}|{f['list_format']:.1%}／{f['single_format']:.1%}|{f['inventory']:.1%}|{f['both_nonpal']/f['nonpal']:.1%}|{f['all_single']/f['n']:.1%}|{advantage}|")
    lines.extend(['','组成色还须超过两个对照 10 个百分点，且联合下界高于零。A 中有合格换名参照的 17 面旗覆盖 7 个家族，表中对照优势取自这 17 面，组成色命中率则来自全部 19 面。正确顺序另与已知组成色后随机排列、照搬上一方向的回答比较。单问位置另与同旗随机抽一条、错用另一旗的回答、同方向和条数的常见次序比较。全部效果量、有效分母与家族区间保存在 conclusion.json。',
        '', '## 同一件实物的实际回答','',
        '|旗面／组／问法|图册自上而下或自左而右|正问原答|反问原答|逐条单问原答|','|---|---|---|---|---|'])
    examples=[]
    def add(pool):
        item=next((x for x in pool if x not in examples),None)
        if item: examples.append(item)
    add(x for x in pairs if x['code']=='it' and x['frame']==0)
    for stage in ('B','A','calibration'):
        sel=[x for x in pairs if x['stage']==stage and x['nonpal']]
        add(x for x in sel if x['inventory']==2 and not x['both'])
        add(x for x in sel if x['both'] and not x['all_positions'])
        add(x for x in sel if x['both'] and x['all_positions'])
    def cell(x): return str(x).replace('\n',' ↵ ').replace('|',r'\|') or '〈空〉'
    for x in examples:
        lines.append('|'+ '|'.join(map(cell,[f"{x['name']}／{STAGES[x['stage']]}／{x['frame']+1}",', '.join(x['seq']),x['forward'],x['reverse'],' ｜ '.join(x['single'])]))+'|')
    lines+=['','## 原值能解释到哪一步','',
        f"从逐 token 编号重新解码，核对了 {audit['token_steps']:,} 个生成步（包含逗号和结束标记）。首个预测位置逐题保存 B39 的 17,408 个门值、上投影值及乘积。{audit['first_field_matches']} 道题中，逐步保存的 52 个历史候选与首步全层对应值逐位相等。后续各步保存这 52 个，其他单元在这些位置缺测。3D 点击可以核对原始颜色像素、问题、生成词元及对应单元。", '',
        '该重复测量可以把组合、顺序、部位区分开。旗名、条数、横竖方向都在题面给出，真实照片／图样仅用于评分。候选来自以前的绿色和灰色物类。当前记录支持观察该组在列色时怎样变化；本轮未干预头或单元，色词先验、方向指令、枚举惯例、同类相似设计都可能影响作答。','',
        '## 对几十万真实物品研究的含义','',
        '外部参照可以按 P(颜色 | 身份、部位、状态、观测条件) 检验。119,522 个有花色记录的植物种中，有 4,691 种跨库记录有分歧。1,569 个多来源一致的留出种上，借助同属花色把首选命中从 38.56% 提高到 69.47%。照片中 150,372 个留出实例上，全局常见色、Qwen 看物名、同类其他照片计数分别为 27.89%、34.89%、48.40%。商品有 145,615 个编号，6,674 项同时有单一类型、主图和单一基本色，种、款号与照片中的个体各自计数。在跨 288 物种、六种问法的专门配平比较中，模型有 618/1,728 答案符合花色。重复问法只增加测量次数。','',
        '对有实测数据的物体，给定光源的光谱 E(λ)、表面反射率 R(λ)，可计算人眼三类标准配色函数 cₖ 加权的总量 Xₖ∝Σ E(λ)R(λ)cₖ(λ)Δλ。在 76 张留出标准色卡上，以 D50 光源和标准观察者得到的三个感知坐标找邻卡，其首选色词命中留出人类回答 67.69%，只用词频为 26.59%。这解释了在给定观看条件下可以怎样预测命名。推断每个表面为何形成该反射谱，还需要材料、色素或微结构等实测依据。','',
        '已干预的末层一段为 Aᵢ=SiLU(Gᵢ)×Uᵢ 和写回向量 AᵢWdown[:,i]。27 个常见绿色物类、12 个灰色物类中，相应 B39 各 32 个单元的阻断能削弱色词，两组重叠 12 个；山丘题阻断绿组后首词从 green 改为 brown。两组都包含编号 1591、2711、5556 等单元，现有阻断指向组的作用。B29/H14 虽在五种颜色的搜索中都被提名，按同一题恢复下游目标组后未能跨两种问法救回，直接串联尚待验证。两行品系资料的 B28/H21 参与竞争来源的写入。只给学名时 B28/H6 与八个末层单元仍为候选。三种任务各有其触发条件，把它们接成一条“物名到真色”的电路需要在同一道留出题上验证各边。','',
        '下一项直接区分两个解释。模型可能记得某一面旗的惯用色序，但不会按方向取色；也可能只要遇到反向提问就倾向重复原顺序。沿用已开封原题，将图册的真实次序明示，用相同方向指令比较明示与只给旗名；在独立家族上配同样长的非颜色顺序作对照。预先写明正向正确后反向改善的最低幅度，与重复第一种色和常规顺序比较。能稳定重现哪种行为，再在新题上检验对应的方向词、来源头和末层写入。B 的原冻结题继续封存。长期的推广门槛是在新物类上只凭预测的中间状态和连接，预测哪一个竞争色会上升以及干预能改变多少。','',
        f"运行 {result['run']}。复算 flag_band_model_audit.py，回放 flag_band_review.py 与 test_flag_band.cjs，完整逐题记录 case_results.jsonl。",'',
        '[逐题原图和 3D 原值](物品条带-3D.html) · [组成色参照及每条带原像素](../../flag_band_order_v1/原图与条带顺序.md) · [植物、照片、商品和电路范围](../../flower_name_rectangles_v1/reserve-transfer/几十万真实物品的颜色与模型选词电路-研究总结.md) · [39 个物类的原生干预回放](../../real_object_color_atlas_v1/真实物体颜色-原生3D回放.html) · [绿灰两组的单元编号](../../real_object_color_shared_units_v1/archived-group-members.json)']
    if result.get('recovery'):
        lines+=['',f"原始采集运行 {result['parent']} 在将 A 的 NumPy 布尔值编码为 JSON 时中断，并以失败状态归档。{result['measured']} 条自由作答和全部对应的原生数组已在中断前保存。本次在中心另行登记只读复算，逐件读回父记录；实际执行父记录冻结的评分函数，在序列化前转为普通布尔值。没有重新运行模型，也没有调整材料或判据。"]
    (work/'旗面列色与按位置取色.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    directory=Path(sys.argv[1]).resolve(strict=True)
    report(directory,*check(directory))
