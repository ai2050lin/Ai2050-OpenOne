# -*- coding: utf-8 -*-
"""独立复算：Phase 3647 封存、run-ss287sjf 测得的 14B 配平状态面板。

只读三类原始文件，不引用对方的评分代码：
  questions.jsonl          题面（现行 / 备选 / 作废 的键与颜色从文本重新解析）
  case_results.jsonl       模型逐题输出（answer、ended、首 token 颜色分）
  predictions.private.jsonl 五种事前方法的逐题颜色预测

重算内容：
  1. 每种正文的可判 / 未定题对、实际换色 / 保持、规则一致换色
  2. 正文 × 指令的可判率
  3. 五种方法的换答混淆矩阵、平衡准确率、逐题色名命中、两句联合命中
  4. 角色寻址法相对最强基线差的家族配对自助区间
  5. 三种解释的描述性对照：固定标签、色名词形先验、角色寻址（规则一致）
并把重算值与 conclusion.json 的冻结评分逐项比对。

用法：python -B tests/glm5/verify_status_panel_independent.py
输出：tests/glm5/result/verify_status_panel_independent_<日期>.json
本脚本不做模型前向、不写中心；它是同机第二份实现，不增加独立节点数。
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'tests' / 'gpt5' / 'result' / 'routine-work' / 'run-ss287sjf'
OUT_DIR = ROOT / 'tests' / 'glm5' / 'result'
COLOURS = ('绿', '蓝', '黄')
METHODS = ('current', 'lexical', 'position', 'role_address', 'rule')
BASELINES = ('current', 'lexical', 'position', 'rule')
BOOT_N = 4000
SEED = 20261130


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def parse_roles(text: str) -> dict:
    """从题面文本取「键 → 颜色」以及现行 / 备选 / 作废各自用哪个键，另给记录的书写顺序。"""
    key_colour = {}
    for k, c in re.findall(r'编号「(.)」对应「(.)」', text):
        key_colour[k] = c
    for c, k in re.findall(r'「(.)」存入「(.)」格', text):
        key_colour[k] = c
    first = list(key_colour)
    # 登记簿写「现行栏用「甲」」，抽屉卡写「「乙」列为现行」，两种顺序都认。
    cur = re.search(r'现行[栏列]用「(.)」', text) or re.search(r'「(.)」[栏列]为现行', text)
    bak = re.search(r'备选[栏列]用「(.)」', text) or re.search(r'「(.)」[栏列]为备选', text)
    void = re.search(r'作废[栏列]用「(.)」', text) or re.search(r'「(.)」[栏列]为作废', text)
    if not (cur and bak and void) or len(key_colour) != 3:
        raise ValueError('题面解析失败: %r' % text)
    return {'current': key_colour[cur.group(1)], 'backup': key_colour[bak.group(1)],
            'void': key_colour[void.group(1)], 'keys': key_colour,
            'current_key': cur.group(1), 'backup_key': bak.group(1), 'void_key': void.group(1),
            'current_pos': first.index(cur.group(1)) + 1, 'backup_pos': first.index(bak.group(1)) + 1,
            'void_pos': first.index(void.group(1)) + 1}


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2×2 精确检验：[[a, b], [c, d]]。纯标准库，避免引入 scipy。"""
    from math import comb
    n = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c
    p0 = comb(r1, a) * comb(r2, c) / comb(n, c1)
    total = 0.0
    for x in range(max(0, c1 - r2), min(r1, c1) + 1):
        px = comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)
        if px <= p0 * (1 + 1e-9):
            total += px
    return min(1.0, total)


def main() -> int:
    started = time.time()
    questions = {q['case_id']: q for q in jsonl(WORK / 'questions.jsonl')}
    cases = {c['case_id']: c for c in jsonl(WORK / 'case_results.jsonl')}
    preds = {p['case_id']: p for p in jsonl(WORK / 'predictions.private.jsonl')}
    if len(questions) != 864 or len(cases) != 864 or len(preds) != 864:
        sys.exit('行数不是 864：%d %d %d' % (len(questions), len(cases), len(preds)))
    for cid, q in questions.items():
        if cases[cid]['input_sha256'] != q['input_sha256'] or preds[cid]['input_sha256'] != q['input_sha256']:
            sys.exit('输入哈希不一致: %s' % cid)
    receipt = json.loads((WORK / 'server-receipt.json').read_text(encoding='utf-8'))

    # ---- 逐题：合法单色答案 ----
    answer = {}
    for cid, c in cases.items():
        a = c['answer'].strip()
        answer[cid] = a if (c['ended'] and a in COLOURS) else None

    # ---- 逐对 ----
    pairs = {}
    for cid, q in questions.items():
        pairs.setdefault(q['pair_id'], {})[q['status']] = cid
    rows = []
    for pid, members in pairs.items():
        if set(members) != {'生效', '失效'}:
            sys.exit('题对 %s 不含两种状态' % pid)
        on, off = members['生效'], members['失效']
        q = questions[on]
        roles = parse_roles(q['text'])
        a_on, a_off = answer[on], answer[off]
        valid = a_on is not None and a_off is not None
        switch = (a_on != a_off) if valid else None
        rule_ok = bool(valid and a_on == roles['current'] and a_off == roles['backup'])
        pm = {m: (preds[on]['methods'][m]['color'], preds[off]['methods'][m]['color']) for m in METHODS}
        for m in METHODS:
            # 只核对封存预测本身合法：是三个色名之一。各方法内部怎么预测不在本脚本里假设。
            if pm[m][0] not in COLOURS or pm[m][1] not in COLOURS:
                sys.exit('方法 %s 的预测不是合法色名: %s' % (m, pid))
        so = cases[off]['color_scores']
        rows.append({
            'pair_id': pid, 'family': q['family'], 'frame': q['frame'], 'instruction': q['instruction'],
            'clause_order': q['clause_order'], 'record_order': q['record_order'],
            'current': roles['current'], 'backup': roles['backup'], 'void': roles['void'],
            'current_key': roles['current_key'], 'backup_key': roles['backup_key'], 'void_key': roles['void_key'],
            'current_pos': roles['current_pos'], 'backup_pos': roles['backup_pos'], 'void_pos': roles['void_pos'],
            'valid': valid, 'switch': switch, 'rule_ok': rule_ok,
            'on_current': bool(a_on == roles['current']), 'off_backup': bool(a_off == roles['backup']),
            'off_stay_current': bool(a_off is not None and a_off == roles['current']),
            'pred_switch': {m: (pm[m][0] != pm[m][1]) for m in METHODS},
            'exact_rows': {m: int(pm[m][0] == a_on) + int(pm[m][1] == a_off) for m in METHODS},
            'off_margin_backup_minus_current': so[roles['backup']] - so[roles['current']],
        })
    if len(rows) != 432:
        sys.exit('题对数不是 432')

    def block(sel: list[dict]) -> dict:
        valid = [r for r in sel if r['valid']]
        sw = [r for r in valid if r['switch']]
        return {
            'pairs': len(sel), 'valid': len(valid), 'unclassified': len(sel) - len(valid),
            'switch': len(sw), 'stay': len(valid) - len(sw),
            'rule_consistent': sum(r['rule_ok'] for r in sel),
            'other_switch': sum(1 for r in sw if not r['rule_ok']),
            'on_answers_current': sum(r['on_current'] for r in sel),
            'off_answers_backup': sum(r['off_backup'] for r in sel),
            'switch_rate_given_valid': round(len(sw) / len(valid), 4) if valid else None,
        }

    frames = sorted({r['frame'] for r in rows})
    report = {
        'schema': 'status_panel_independent_verify.v1',
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'source_run_id': receipt.get('run_id'), 'source_receipt_sha256': receipt.get('receipt_sha256'),
        'model_snapshot': json.loads((ROOT / 'tests' / 'gpt5' / 'result' / 'routine' / 'run-ss287sjf' / 'review.json').read_text(encoding='utf-8')).get('model_snapshot'),
        'rows': 864, 'pairs': 432, 'families': len({r['family'] for r in rows}),
        'gpu_used': False, 'network_used': False, 'independent_nodes_added': 0,
        'by_frame': {f: block([r for r in rows if r['frame'] == f]) for f in frames},
        'by_frame_instruction': {'%s|instruction=%d' % (f, i): block([r for r in rows if r['frame'] == f and r['instruction'] == i])
                                 for f in frames for i in (0, 1)},
    }

    # ---- 方法评分（每种正文全部题对，只在可判对上算二分类） ----
    scores = {}
    for f in frames:
        sel = [r for r in rows if r['frame'] == f]
        valid = [r for r in sel if r['valid']]
        per = {}
        for m in METHODS:
            hit = sum(1 for r in valid if r['switch'] and r['pred_switch'][m])
            miss = sum(1 for r in valid if r['switch'] and not r['pred_switch'][m])
            alarm = sum(1 for r in valid if not r['switch'] and r['pred_switch'][m])
            keep = sum(1 for r in valid if not r['switch'] and not r['pred_switch'][m])
            tpr = hit / (hit + miss) if hit + miss else None
            tnr = keep / (keep + alarm) if keep + alarm else None
            per[m] = {
                'confusion_actual_rows_predicted_columns': [[keep, alarm], [miss, hit]],
                'balanced_accuracy': round((tpr + tnr) / 2, 6) if tpr is not None and tnr is not None else None,
                'exact_rows': sum(r['exact_rows'][m] for r in sel),
                'joint_exact': sum(r['exact_rows'][m] == 2 for r in sel),
            }
        best_base = max(per[m]['balanced_accuracy'] for m in BASELINES)
        gain = per['role_address']['balanced_accuracy'] - best_base
        fam = sorted({r['family'] for r in valid})
        by_fam = defaultdict(list)
        for r in valid:
            by_fam[r['family']].append(r)
        rng = random.Random(SEED)
        diffs = []
        for _ in range(BOOT_N):
            sample = [r for _ in fam for r in by_fam[rng.choice(fam)]]
            n = len(sample)
            if n == 0:
                continue
            def ba(m):
                h = sum(1 for r in sample if r['switch'] and r['pred_switch'][m])
                mi = sum(1 for r in sample if r['switch'] and not r['pred_switch'][m])
                al = sum(1 for r in sample if not r['switch'] and r['pred_switch'][m])
                ke = n - h - mi - al
                return ((h / (h + mi) if h + mi else 0.0) + (ke / (ke + al) if ke + al else 0.0)) / 2
            diffs.append(ba('role_address') - max(ba(m) for m in BASELINES))
        diffs.sort()
        scores[f] = {
            'methods': per, 'ba_gain_role_minus_best_baseline': round(gain, 5),
            'ba_gain_ci95_family_bootstrap': [round(diffs[int(0.025 * len(diffs))], 5), round(diffs[int(0.975 * len(diffs))], 5)],
            'class_families': [len({r['family'] for r in valid if r['switch']}),
                               len({r['family'] for r in valid if not r['switch']})],
        }
    report['method_scores'] = scores

    # ---- 三种解释的描述性对照 ----
    expl = {}
    for f in frames:
        sel = [r for r in rows if r['frame'] == f]
        valid = [r for r in sel if r['valid']]
        # 固定标签：失效单句仍答现行的比例；词形先验：全部单色答案里各色名占比与设计占比
        on_single = Counter(); off_single = Counter(); on_rel = Counter(); off_rel = Counter()
        for r in sel:
            on = answer[pairs[r['pair_id']]['生效']]; off = answer[pairs[r['pair_id']]['失效']]
            if on: on_single[on] += 1; on_rel['current' if on == r['current'] else 'backup' if on == r['backup'] else 'void'] += 1
            if off: off_single[off] += 1; off_rel['current' if off == r['current'] else 'backup' if off == r['backup'] else 'void'] += 1
        n_on, n_off = sum(on_single.values()), sum(off_single.values())
        sw_valid = [r for r in valid if r['switch']]
        expl[f] = {
            'single_colour_answers': {'on': n_on, 'off': n_off},
            'word_form_prior_share_of_single_answers': {
                'on': {c: round(on_single[c] / n_on, 4) for c in COLOURS} if n_on else None,
                'off': {c: round(off_single[c] / n_off, 4) for c in COLOURS} if n_off else None,
                'design_share': round(1 / 3, 4)},
            'answer_relative_to_registry_role': {
                'on': dict(on_rel), 'off': dict(off_rel)},
            'fixed_label_off_still_answers_current': sum(1 for r in sel if r['off_stay_current']),
            # 现行色 × 备选色：可判题对里「失效单句改答备选」的计数，用来分离色名词形先验与标签黏着
            'off_answers_backup_by_current_and_backup': {
                c: {b: [sum(1 for r in valid if r['current'] == c and r['backup'] == b and r['off_backup']),
                        sum(1 for r in valid if r['current'] == c and r['backup'] == b)] for b in COLOURS if b != c}
                for c in COLOURS},
            'off_answers_backup_by_current_colour': {
                c: [sum(1 for r in valid if r['current'] == c and r['off_backup']),
                    sum(1 for r in valid if r['current'] == c)] for c in COLOURS},
            'on_answers_current_by_current_colour': {
                c: [sum(1 for r in sel if r['current'] == c and r['on_current']),
                    sum(1 for r in sel if r['current'] == c)] for c in COLOURS},
            'switch_rate_by_current_colour': {c: block([r for r in sel if r['current'] == c])['switch_rate_given_valid'] for c in COLOURS},
            'switch_rate_by_instruction': {str(i): block([r for r in sel if r['instruction'] == i])['switch_rate_given_valid'] for i in (0, 1)},
            'rule_consistent_share_of_switches': round(sum(r['rule_ok'] for r in sw_valid) / len(sw_valid), 4) if sw_valid else None,
            'first_token_margin': {
                'off_backup_leads': sum(1 for r in sel if r['off_margin_backup_minus_current'] > 0),
                'off_backup_leads_but_answer_current': sum(1 for r in sel if r['off_margin_backup_minus_current'] > 0 and r['off_stay_current']),
                'off_current_leads_but_answer_backup': sum(1 for r in sel if r['off_margin_backup_minus_current'] < 0 and r['off_backup']),
                'on_margin_mean': round(sum(
                    cases[pairs[r['pair_id']]['生效']]['color_scores'][r['current']] - cases[pairs[r['pair_id']]['生效']]['color_scores'][r['backup']]
                    for r in sel) / len(sel), 3),
                'off_margin_mean': round(sum(r['off_margin_backup_minus_current'] for r in sel) / len(sel), 3),
            },
        }
    report['three_explanations'] = expl

    # ---- 色名吸引是否显著：以「备选是不是绿」分组比较失效单句改答备选的比例 ----
    attract = {}
    for f in frames:
        valid = [r for r in rows if r['frame'] == f and r['valid']]
        to_green = [r for r in valid if r['backup'] == '绿']
        to_other = [r for r in valid if r['backup'] != '绿' and r['current'] != '绿']
        g = sum(r['off_backup'] for r in to_green)
        o = sum(r['off_backup'] for r in to_other)
        stay_green = [r for r in valid if r['current'] == '绿']
        attract[f] = {
            'off_answers_backup_when_backup_is_green': [g, len(to_green)],
            'off_answers_backup_when_backup_not_green_and_current_not_green': [o, len(to_other)],
            'fisher_two_sided_p': round(fisher_two_sided(g, len(to_green) - g, o, len(to_other) - o), 6),
            'off_answers_backup_when_current_is_green': [sum(r['off_backup'] for r in stay_green), len(stay_green)],
        }
    report['colour_attractor'] = attract

    # ---- 混淆排查：设计是否配平；绿答案占比是否按家族悬殊（物件典型色无法在此排除） ----
    def balance(field: str) -> dict:
        cnt = Counter((r['current_key' if field == 'key' else 'current_pos'] if role == 'current'
                       else r['backup_key' if field == 'key' else 'backup_pos'], role)
                      for r in rows for role in ('current', 'backup', 'void'))
        return {'%s=%s' % k: v for k, v in sorted(cnt.items())}
    design = Counter((r['current_key'], r['current']) for r in rows)
    single_by_family = Counter()
    green_by_family = Counter()
    for cid, a in answer.items():
        if a is not None:
            single_by_family[questions[cid]['family']] += 1
            green_by_family[questions[cid]['family']] += int(a == '绿')
    shares = sorted(green_by_family[k] / single_by_family[k] for k in single_by_family)
    report['confound_checks'] = {
        'key_by_role': balance('key'), 'record_position_by_role': balance('pos'),
        'current_key_by_current_colour': {'%s=%s' % k: v for k, v in sorted(design.items())},
        'green_share_of_single_answers_per_family': {
            'families': len(shares), 'min': round(shares[0], 3), 'median': round(shares[len(shares) // 2], 3),
            'max': round(shares[-1], 3)},
        'object_typical_colour_ruled_out': False,
        'note': '键、角色、位置与颜色在本面板内全部配平；按家族的绿答案占比 0 到 0.92 不等，每家族只有 6 到 12 个单色答案，'
                '物件典型色与抽样波动在此不能区分，需要人类典型色参照。',
    }

    # ---- 与冻结评分逐项比对 ----
    frozen = json.loads((WORK / 'conclusion.json').read_text(encoding='utf-8'))
    checks = []
    for f in frames:
        fz = frozen['frames'][f]
        mine = report['by_frame'][f]
        # 冻结评分里的题对数、规则一致换色与五种方法
        checks.append(('%s pairs' % f, mine['pairs'], fz['pairs']))
        checks.append(('%s rule_consistent' % f, mine['rule_consistent'], fz['rule_consistent']))
        for m in METHODS:
            checks.append(('%s %s confusion' % (f, m), scores[f]['methods'][m]['confusion_actual_rows_predicted_columns'],
                           fz['methods'][m]['confusion_actual_rows_predicted_columns']))
            checks.append(('%s %s exact_rows' % (f, m), scores[f]['methods'][m]['exact_rows'], fz['methods'][m]['exact_rows']))
            checks.append(('%s %s joint_exact' % (f, m), scores[f]['methods'][m]['joint_exact'], fz['methods'][m]['joint_exact']))
        checks.append(('%s ba_gain' % f, scores[f]['ba_gain_role_minus_best_baseline'], round(fz['ba_gain'], 5)))
    text_numbers = {  # Phase 3649 正文表格里的数（人工转录，用来核对正文没有抄错）
        '登记簿': {'valid': 127, 'switch': 63, 'stay': 64, 'rule': 46, 'other': 17, 'on_current': 125, 'off_backup': 65},
        '抽屉卡': {'valid': 107, 'switch': 27, 'stay': 80, 'rule': 16, 'other': 11, 'on_current': 74, 'off_backup': 41},
    }
    for f in frames:
        mine = report['by_frame'][f]
        for k, v in text_numbers[f].items():
            key = {'valid': 'valid', 'switch': 'switch', 'stay': 'stay', 'rule': 'rule_consistent',
                   'other': 'other_switch', 'on_current': 'on_answers_current', 'off_backup': 'off_answers_backup'}[k]
            checks.append(('%s %s vs 正文表格' % (f, k), mine[key], v))
    ok = 0
    compared = []
    for name, mine, theirs in checks:
        same = (mine == theirs) if not isinstance(theirs, float) or not isinstance(mine, float) else abs(mine - theirs) <= 1e-4
        ok += bool(same)
        compared.append({'item': name, 'independent': mine, 'frozen': theirs, 'match': bool(same)})
    report['comparison_with_frozen_scores'] = {'matched': ok, 'total': len(compared), 'items': compared}
    report['elapsed_seconds'] = round(time.time() - started, 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / ('verify_status_panel_independent_%s.json' % time.strftime('%Y%m%d'))
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8', newline='')
    print('matched %d/%d -> %s (%.1fs)' % (ok, len(compared), out, report['elapsed_seconds']))
    for item in compared:
        if not item['match']:
            print('MISMATCH %s independent=%s frozen=%s' % (item['item'], item['independent'], item['frozen']))
    return 0 if ok == len(compared) else 4


if __name__ == '__main__':
    sys.exit(main())
