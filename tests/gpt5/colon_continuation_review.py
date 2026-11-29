"""Independent readback of saved model trajectories and the frozen paired comparison."""
import json
import re
import string
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from colon_continuation import ARMS, D, LIMIT, PARENT, ROOT, file_sha, read, rows, save
from colon_continuation_score import classify, check_parser
from b29_cache_review import PAGE


def floats(words):
    return np.left_shift(words.astype(np.uint32), 16).view(np.float32)


def best_two(words):
    values = floats(words)
    first = int(values.argmax())
    best = float(values[first])
    values[first] = -np.inf
    second = int(values.argmax())
    return [first, best, second, float(values[second])]


def verify_text(row, tokenizer, eos_ids, limit):
    for arm in ARMS:
        data = row['arms'][arm]
        ids = data['ids']
        decoded = lambda seq: tokenizer.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert ids and len(ids) <= limit and all(i not in eos_ids for i in ids[:-1])
        assert data['eos'] == (ids[-1] in eos_ids)
        assert data['raw'] == decoded(ids) and data['text'] == decoded(ids[:-1] if data['eos'] else ids)
        assert data['pieces'] == [decoded([i]) for i in ids]
        assert ids == [w for w, _, _, _ in data['trace']]
        assert all(w != s and np.isfinite(x) and np.isfinite(y) and x >= y for w, x, s, y in data['trace'])
        result = classify(data['text'], data['eos'], row['noun'])
        assert result == data['score']
        if row['eligible']:
            assert data['stop'] == ('EOS' if data['eos'] else 'budget') and (data['eos'] or len(ids) == limit)
        if result['colour'] is None:
            assert data['first_colour_step'] is None
        else:
            at = result['offset']
            word = re.match(r'[A-Za-z]+', data['text'][at:]).group()
            end = at + len(word)
            step = next(i for i in range(1, len(ids)+1) if decoded(ids[:i]).startswith(data['text'][:end]))
            assert step == data['first_colour_step']


def audit(full, cap):
    from transformers import AutoTokenizer
    model = ROOT/'models/hf/Qwen3-14B'
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    eos_ids = read(model/'generation_config.json')['eos_token_id']
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    pilot = rows(D/'pilot-cases.jsonl')
    seen = [r for r in full if r.get('arms')]
    prior = {q['case_id']:q for q in rows(D/'questions.jsonl')}
    assert list(prior) == [r['case_id'] for r in full]
    assert len(prior) == len({r['family'] for r in full})
    third_count = 0
    ref_points = {}
    grouped = defaultdict(list)
    for r in seen:
        assert r['first'] == 25 and tokenizer.encode(r['prompt'], add_special_tokens=False) == prior[r['case_id']]['input_ids'] == r['input_ids']
        verify_text(r, tokenizer, eos_ids, LIMIT if cap['pilot_pass'] else 4)
        grouped[r['parent_index']['vocab']].append(r)
    for name, group in grouped.items():
        with np.load(PARENT/name) as pack:
            words = {a:pack[a] for a in ARMS}
            ids = pack['ids']
        for r in group:
            j = r['parent_index']['row']
            assert ids[j] == r['case_id']
            for a in ARMS:
                source = words['native'][j] if a=='native' else words['native'][j]^words[a][j]
                assert best_two(source) == r['arms'][a]['trace'][0]
    for name in cap['files']:
        if '-third-vocab-' in name:
            with np.load(D/name) as pack:
                for a in ARMS:
                    current, live = pack[a], pack['live_'+a]
                    assert np.array_equal(current,live) == bool(cap['pilot_pass'])
                    for r in pilot:
                        j = r['row']
                        assert best_two(current[j]) == r['arms'][a]['trace'][1]
                        third_count += 1
    grouped.clear()
    for r in seen:
        grouped[r['kv_file']].append(r)
    for name, group in grouped.items():
        with np.load(D/name) as pack:
            ids, kv = pack['ids'],pack['kv']
        assert kv.dtype == np.uint16 and kv.shape == (len(ids),40,3,2,8,128)
        for r in group:
            j = r['row']
            assert ids[j] == r['case_id']
            ref_points[r['case_id']] = floats(kv[j,23,:,:,3,57]).tolist()
    if cap['pilot_pass']:
        by_id={r['case_id']:r for r in seen}
        for p in pilot:
            verify_text(p,tokenizer,eos_ids,4)
            m=by_id[p['case_id']]
            assert all(m['arms'][a]['trace'][:len(p['arms'][a]['trace'])] == p['arms'][a]['trace'] for a in ARMS)
    return ref_points, dict(parent_second_full_vocab_top_two=3*len(seen),live_cached_full_third=third_count,
        genuine_raw_kv_cases=len(ref_points),full_decodes=3*len(seen),steps=sum(len(r['arms'][a]['ids']) for r in seen for a in ARMS),
        frozen_parser_tests=check_parser(),pilot_repeated=len(pilot) if cap['pilot_pass'] else 0)


def punctuation(piece):
    stripped=piece.strip()
    return not stripped or all(unicodedata.category(c).startswith('P') or c in string.punctuation for c in stripped)


def outcome(r, a, allowed):
    if not allowed or not r['eligible']:
        return 'uncertain'
    n = r['arms']['native']['score']['colour']
    q = r['arms'][a]
    if n != r['native_colour'] or q['score']['colour'] is None:
        return 'uncertain'
    if q['score']['colour'] != n:
        return 'different'
    return 'original_immediate' if q['first_colour_step'] == 1 else 'original_delayed'


def counts(records,arm,allowed):
    ct=Counter(outcome(r,arm,allowed) for r in records)
    return {k:ct[k] for k in ('original_immediate','original_delayed','different','uncertain')}


def summarize(full, allowed):
    panels={}
    for split in ('discovery','holdout'):
        part=[r for r in full if r['split']==split]
        measured=[r for r in part if allowed and r['eligible']]
        arms={}
        for a in ARMS:
            formatted=[r for r in measured if punctuation(r['arms'][a]['pieces'][0])]
            arms[a]=dict(overall=counts(part,a,allowed), starts_format=counts(formatted,a,allowed),format_n=len(formatted),
                clause_states=dict(Counter(r['arms'][a]['score']['state'] for r in measured)),
                native_uncertain=sum(r['arms']['native']['score']['colour']!=r['native_colour'] for r in measured),
                format_direct=dict(Counter((r['arms'][a]['score']['colour'] or 'uncertain') for r in formatted)),
                format_without_ref_gate=dict(Counter('uncertain' if not r['arms'][a]['score']['colour'] else
                    ('original_delayed' if r['arms'][a]['score']['colour']==r['native_colour'] else 'different') for r in formatted)),
                delay_steps=dict(Counter(r['arms'][a]['first_colour_step'] for r in measured if outcome(r,a,allowed)=='original_delayed')),
                eos=sum(r['arms'][a]['eos'] for r in measured),
                strict_eos_scored=sum(bool(r['arms'][a]['score']['eos_only']) and r['arms'][a]['eos'] for r in measured))
        limits=[]
        for r in part:
            def interval(a):
                s=outcome(r,a,allowed)
                return (0,1) if s=='uncertain' else (int(s=='different'),)*2
            n, rot=interval('noun'),interval('rotated')
            limits.append((n[0]-rot[1],n[1]-rot[0]))
        limits=np.asarray(limits)
        idx=np.random.default_rng(3255).integers(len(part),size=(50000,len(part)))
        estimates=limits[idx].mean(axis=1)
        ci=[float(np.quantile(estimates[:,0],.0025)),float(np.quantile(estimates[:,1],.9975))]
        enough= len(measured)>=max(24,.8*len(part))
        panels[split]=dict(planned=len(part),eligible=len(measured),arms=arms,
            finite=limits.mean(axis=0).tolist() if enough else None,simultaneous=ci if enough else None,
            passed=bool(enough and ci[0]>0))
    return panels


def review():
    cap=read(D/'capture.json');full=rows(D/'case_results.jsonl')
    points,val=audit(full,cap)
    allowed=cap['pilot_pass'];p=summarize(full,allowed)
    con=dict(run=cap['run'],panels=p,planned=len(full),measured=cap['measured'],pilot=allowed,
             passed=all(v['passed'] for v in p.values()),checks=dict(Counter(k for r in full for k,v in r.get('checks',{}).items() if v and k!='third')),
             complete_third_step_vocab_pairs=val['live_cached_full_third'])
    save(D/'validation.json',val);save(D/'conclusion.json',con)
    examples={}
    for r in full:
        if not allowed or not r['eligible']:continue
        a=r['arms']['noun'];fmt=punctuation(a['pieces'][0]);s=outcome(r,'noun',True)
        if fmt or s=='different' or r['split']=='holdout':
            examples.setdefault((r['split'],fmt,s),r)
    chosen=list({r['case_id']:r for r in examples.values()}.values())
    if not chosen:chosen=[r for r in full if r.get('arms')][:4]
    save(D/'view-check.json',dict(page=PAGE,samples=[dict(id=r['case_id'],point=points[r['case_id']]) for r in chosen],
                                 missing=next((r['case_id'] for r in full if not r.get('arms')),None)))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=bool(r.get('arms'))) for r in full])
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('colon_continuation_view.html').read_text('utf8')
    db=dict(rows=full,hashes={n:file_sha(D/n) for n in {r['kv_file'] for r in full if r.get('arms')}})
    page=page.replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',(libs/'fflate/umd/index.js').read_text('utf8'))
    page=page.replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    for lic in (plot.with_suffix('.js.LICENSE.txt'),libs/'fflate/LICENSE'):
        page+='<template>'+lic.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(page,'utf8')
    print(json.dumps(con,ensure_ascii=False))



def write_report(con, val, full, cap):
    panels=con['panels']
    chunks=['# 冒号后没立刻说出颜色，后来答了什么',
        '复用本地 Qwen3-14B 自然生成冒号（token 25）的原题。在原先 172 个发现及已曝光原留出家族中，仅用正常第二词已经直接报基本色这一事前条件入组，每个 WordNet 直接上位词家族选一个物义。发现 50 族、原留出 59 族，其余 63 题的排除原因保存在 frame.json。没有按任何干预效果或外部参照色选择这些题。',
        '在冒号位置比较三条原生路径：正常运行，所有层的冒号查询遮住物名，同位置逐层等幅旋转。共同的早期提示按位核对；每条路分别沿自己的冒号 K/V 和生成历史续答。之后的 token 不再干预。从冒号后算起每臂最多 40 个 token，EOS 与闭合的第一句分别记录。原始字符串包含换行、标点、自问、列举和解释。详表还保留每步最高与第二高的 token ID、logit 与并列。',
        '冻结的判读规则先跳过引导空白或标点，判第一条闭合实质答句中肯定报出的基本色。设 C0 为自然第二词表示的色，只有自然首句同样明确报出 C0，才判定某干预臂维持、延迟或改色；该臂或自然首句未能明确都会计入未定。未定包含多色、否定、反问、复合词、格式与截断等情形。首个色词的生成步数从冒号后 1 算起。EOS 整段判读和首句判读分别计。']
    for split,label in [('discovery','发现'),('holdout','已曝光原留出')]:
        p=panels[split]
        chunks.extend([f'## {label}家族',f'预定 {p["planned"]}，通过技术门 {p["eligible"]}。下列“先出格式”只含紧随冒号出现的空白或纯标点，不等于各种非基本色词。条件切片逐臂定义，不能把两臂的比率相减当成配对效应。',
            '|条件|全体立即同色|延迟同色|明确异色|未定|先出格式|其中延迟同色／异色／未定|到 EOS|',
            '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for a,name in zip(ARMS,['正常','阻断物名','等幅旋转']):
            d=p['arms'][a];v=d['overall'];f=d['starts_format']
            chunks.append(f'|{name}|{v["original_immediate"]}|{v["original_delayed"]}|{v["different"]}|{v["uncertain"]}|{d["format_n"]}|{f["original_delayed"]}／{f["different"]}／{f["uncertain"]}|{d["eos"]}|')
        if p['finite']:
            desc=lambda pair:' 至 '.join(f'{100*x:+.2f}' for x in pair)
            chunks.extend(['',f'每题给确定异色记 1、确定同色记 0、未定保留 [0,1]；配对净改色率为物名阻断减等幅旋转。有限面板的保守界为 {desc(p["finite"])} 个百分点，同时区间为 {desc(p["simultaneous"])} 个百分点。每族等权，50,000 次按族成对重抽，种子 3255，两面板共四个单侧端点按整体 99% 校正。保守界允许未定两臂分别取最不利值。'])
        for a,name in [('noun','物名阻断'),('rotated','等幅旋转')]:
            d=p['arms'][a];q=d['format_without_ref_gate']
            chunks.append(f'{name}先出格式的题中，只按已知自然第二词 C0 对照干预臂的首句、不要求自然首句可定，可见原色 {q.get("original_delayed",0)}、异色 {q.get("different",0)}、待定 {q.get("uncertain",0)}。这是逐臂描述口径。严格配对表中的延迟报原色步数（步数→题数）：{d["delay_steps"]}。')
    chunks.extend(['## 空格以后实际写出了什么',
        '补充查看原文的字面格式，以便解释大量未定项。该项是测后描述，没有修改任何判读或通过规则。'])
    for split,label in [('discovery','发现'),('holdout','原留出')]:
        for a,action in [('noun','物名阻断'),('rotated','等幅旋转')]:
            texts=[r['arms'][a]['raw'].lstrip() for r in full if r['eligible'] and r['split']==split and punctuation(r['arms'][a]['pieces'][0])]
            letters=sum(t.startswith('A.') and ' B.' in t for t in texts)
            numbers=sum(t.startswith('1.') and ' 2.' in t for t in texts)
            chunks.append(f'{label}的{action}共有 {len(texts)} 题以空白或标点起步。去掉开头空白，{letters} 题生成 A.、B. 选项，{numbers} 题生成 1.、2. 条目，另外 {len(texts)-letters-numbers} 题采用其他开头。选项中出现原色不能当作正式作答。')
    chunks.extend(['## 同题逐臂的例子','下列题用于解释判读；统计分母始终保留预定的全部家族。引文取自实际生成，最多截取每臂前 95 个字符；逐题文件保留全部生成。'])
    choices={}
    for r in full:
        if not con['pilot'] or not r['eligible']:continue
        if r['split']!='holdout':continue
        a=r['arms']['noun'];key=(punctuation(a['pieces'][0]),outcome(r,'noun',True))
        choices.setdefault(key,r)
    for key,r in choices.items():
        t=r['arms']
        chunks.append('- '+r['noun']+'（'+r['case_id']+'，原色 '+r['native_colour']+'）。'+'；'.join(
            n+' '+repr(t[a]['raw'][:95])+'，首句 '+t[a]['score']['state']+'／'+str(t[a]['score']['colour'] or '待定')
            for a,n in zip(ARMS,['正常','物名阻断','等幅旋转']))+'。')
    total_eos=sum(p['arms'][a]['eos'] for p in panels.values() for a in ARMS)
    chunks.extend(['## 复核和证据范围',
        f'四道发现试跑在独立组装的缓存路径逐项核对 {val["live_cached_full_third"]} 份第三步整词表。主面板的正常、物名和旋转臂与父档逐项核对第二步词表、逐层实际位移；正常恢复、较早可见位置另行检查。独立读回父档重建 {val["parent_second_full_vocab_top_two"]} 对首二名及实测分数，核对 {val["full_decodes"]} 段解码、{val["steps"]} 个真实生成步并按冻结规则重新判读。{total_eos} 段到 EOS。主面板后续各步保留首二名，未保留每步全词表。物名搜索可定位原题、答句和逐步原值。3D 的原生缓存分片记录冒号位置 40 层、三臂、K/V 各 8 个共享头、每头 128 通道。回放中核对分片名和 SHA-256。',
        ('两面板同时达到预先规定的方向门。' if con['passed'] else '“物名阻断比等幅旋转更常使明确答案改色”的预定方向门未通过。')+'本轮回答的是报色时机及模型自己的词。在未到 EOS 的续答中，后文仍可能补充、改口。规则先看第一条实质答句、只识别部分纠正语，复合色及长句保留原文供复核。自然第二词与外部实物真值是不同量；这里没有给物品长期记忆增加独立合格物对。',
        '下一项只区分两个可能的原因：正常或受扰的冒号 K/V，和冒号后实际生成的可见 token。固定同一题，交叉组合这两项，在可见历史相同时比较下一步完整词表，并将两条自然对角与已保存的逐题最高／次高及试跑第三步整词表核对。保持当前门和受扰条件，分开报告未改第二词的题、改成空白标点的题与其他题；先查重再登记。该拟议操作是诊断性的缓存互换，不作为自然作答。',
        '[逐题原文与续答](case_results.jsonl) · [物名、逐词读出与原生缓存 3D](物品原值-3D.html)'])
    (D/'研究结果.md').write_text('\n\n'.join(chunks).replace('|\n\n|','|\n|')+'\n','utf8')

if __name__=='__main__':
    review()
    write_report(read(D/'conclusion.json'),read(D/'validation.json'),rows(D/'case_results.jsonl'),read(D/'capture.json'))
