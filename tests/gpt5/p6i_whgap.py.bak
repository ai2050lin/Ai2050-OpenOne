# -*- coding: utf-8 -*-
"""P6i (Phase 3915): wh-gap vs qword-token dissociation.

3913 showed the qword slot is inert at every layer (read=0, write=0).
Where does sentence-pattern conditioning live? Three surface variants of
the same fact+mode:
  STD   - standard B-line question with the qword
  BLANK - gap marker only (qword token deleted)
  INV   - qword postposed (surface order changed)
Last-position closed-set argmax per arm x mode. Pure forward, no patch.

Prereg: research/glm5/docs/P6I_WHGAP_PREREG_v1.md
Verdicts: FLOOR-WEAK / MACHINERY-FAIL /
{GAP-CARRIER,TOKEN-CARRIER,PATTERN-ONLY,MIXED}[|MA-NONTOKEN|MA-TOKEN]
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    BATCH, prepare, forward_blocks)

OUT = REPO / 'tests/gpt5/result/p6i_whgap'
SEED = 39151
N_BLOCKS = 40
FEWSHOT = ('爷爷在教室下棋。谁在教室下棋？答：爷爷\n'
           '爷爷在教室下棋。爷爷在教室做什么？答：下棋\n'
           '爷爷在教室下棋。爷爷在哪里下棋？答：教室\n'
           '奶奶在菜园浇花。奶奶是否在菜园浇花？答：是\n')
SUBJ = ['爸爸', '妈妈', '哥哥', '妹妹']
ACT = ['打球', '画画', '唱歌', '跑步']
PLACE = ['公园', '学校', '商店', '医院']
CAND = {'WHO': SUBJ, 'WHAT': ACT, 'WHERE': PLACE, 'WHETHER': ['是', '否']}
FLOOR_GATE = 0.85
KEEP_MARGIN = 0.10
CHANCE_MARGIN = 0.15
SMOKE_FACTS = 8

MODES3 = ('WHO', 'WHAT', 'WHERE')


def build_rows(smoke=False):
    """64 facts x {3 modes x 3 arms + WHETHER x 2 arms}."""
    rows = []
    facts = []
    fi = 0
    for s in SUBJ:
        for a in ACT:
            for p in PLACE:
                facts.append((s, a, p, fi % 4 == 0))
                fi += 1
    if smoke:
        facts = facts[:SMOKE_FACTS]
    for s, a, p, neg in facts:
        fact = f'{s}在{p}没有{a}。' if neg else f'{s}在{p}{a}。'
        base = FEWSHOT + fact
        rows += [
            dict(mode='WHO', arm='STD', ans=s,
                 prompt=base + f'谁在{p}{a}？答：'),
            dict(mode='WHO', arm='BLANK', ans=s,
                 prompt=base + f'__在{p}{a}？答：'),
            dict(mode='WHO', arm='INV', ans=s,
                 prompt=base + f'在{p}{a}的是谁？答：'),
            dict(mode='WHAT', arm='STD', ans=a,
                 prompt=base + f'{s}在{p}干什么？答：'),
            dict(mode='WHAT', arm='BLANK', ans=a,
                 prompt=base + f'{s}在{p}__？答：'),
            dict(mode='WHAT', arm='INV', ans=a,
                 prompt=base + f'{s}在{p}做的事是什么？答：'),
            dict(mode='WHERE', arm='STD', ans=p,
                 prompt=base + f'{s}在哪里{a}？答：'),
            dict(mode='WHERE', arm='BLANK', ans=p,
                 prompt=base + f'{s}在__{a}？答：'),
            dict(mode='WHERE', arm='INV', ans=p,
                 prompt=base + f'{s}在{p}{a}的地点是哪里？答：'),
            dict(mode='WHETHER', arm='STD', ans='是' if not neg else '否',
                 prompt=base + f'{s}是否在{p}{a}？答：'),
            dict(mode='WHETHER', arm='MA', ans='是' if not neg else '否',
                 prompt=base + f'{s}在{p}{a}吗？答：'),
        ]
    return rows


def answer_ids(model):
    ids = {}
    for c in sorted({w for v in CAND.values() for w in v}):
        t = model.tok.encode(c, add_special_tokens=False)
        assert len(t) == 1, (c, t)
        ids[c] = int(t[0])
    return ids


def closed_acc(LG, rows, ans_ids):
    """Closed-set argmax accuracy per (mode, arm)."""
    cand_ids = {m: [ans_ids[w] for w in CAND[m]]
                for m in CAND}
    tab, wrong = {}, {}
    for m in CAND:
        for arm in sorted({r['arm'] for r in rows if r['mode'] == m}):
            idx = [i for i, r in enumerate(rows)
                   if r['mode'] == m and r['arm'] == arm]
            ok = 0
            wf = []
            for i in idx:
                two = LG[i][cand_ids[m]]
                pick = cand_ids[m][int(np.argmax(two))]
                hit = pick == ans_ids[rows[i]['ans']]
                ok += hit
                if not hit:
                    wf.append((rows[i]['ans'],
                               next(w for w, t in zip(CAND[m], cand_ids[m])
                                    if t == pick)))
            tab[f'{arm}.{m}'] = round(ok / len(idx), 4)
            wrong[f'{arm}.{m}'] = wf[:8]
    return tab, wrong


def forward_last(model, prompts):
    """Last-position logits for all prompts (packet-local width is fine:
    right-aligned padding keeps lg[:, -1] at each row's final token)."""
    t = model.t
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk = [prompts[i]
                     for i in range(st, min(st + BATCH, len(prompts)))]
            xb, ang, mask = prepare(model, chunk)
            xb = forward_blocks(model, xb, ang, mask, 0, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


def verdict_from(tab):
    """tab keys: STD.WHO / BLANK.WHO / ... / MA.WHETHER."""
    stds = {m: tab[f'STD.{m}'] for m in MODES3}
    # floor gate applies to the STD arm only (task comprehension):
    # BLANK/INV collapse IS the measurement target (TOKEN evidence),
    # never FLOOR-WEAK.
    if min(stds.values()) < FLOOR_GATE:
        return 'FLOOR-WEAK'
    chance = 0.25
    keep = {m: (tab[f'BLANK.{m}'] >= stds[m] - KEEP_MARGIN
                and tab[f'INV.{m}'] >= stds[m] - KEEP_MARGIN)
            for m in MODES3}
    blank_crash = {m: tab[f'BLANK.{m}'] <= chance + CHANCE_MARGIN
                   for m in MODES3}
    inv_keep = {m: tab[f'INV.{m}'] >= stds[m] - KEEP_MARGIN
                for m in MODES3}
    if all(keep.values()):
        core = 'GAP-CARRIER'
    elif all(blank_crash[m] for m in MODES3) and all(inv_keep.values()):
        core = 'TOKEN-CARRIER'
    elif not any(keep.values()):
        core = 'PATTERN-ONLY'
    else:
        core = 'MIXED:' + ','.join(
            f'{m}={"GAP" if keep[m] else ("TOKEN" if blank_crash[m] and inv_keep[m] else "PATTERN")}'
            for m in MODES3)
    ma = (tab['MA.WHETHER'] >= tab['STD.WHETHER'] - KEEP_MARGIN)
    return core + ('|MA-NONTOKEN' if ma else '|MA-TOKEN')


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows(smoke)
    model = Engine()
    try:
        ans_ids = answer_ids(model)
        prompts = [r['prompt'] for r in rows]
        print(f'== forward n={len(rows)} ==', flush=True)
        LG = forward_last(model, prompts)
        tab, wrong = closed_acc(LG, rows, ans_ids)
        print('acc: ' + json.dumps(tab, ensure_ascii=False), flush=True)
        v = verdict_from(tab)
        body = dict(verdict=v, phase=3915, smoke=smoke,
                    prereg='P6I_WHGAP_PREREG_v1.md', acc=tab,
                    wrong_examples=wrong,
                    gates=dict(floor=FLOOR_GATE, keep=KEEP_MARGIN,
                               chance_margin=CHANCE_MARGIN, chance=0.25))
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print(f'VERDICT: {v}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    rows = build_rows()
    from collections import Counter
    c = Counter((r['mode'], r['arm']) for r in rows)
    assert c == {('WHO', 'STD'): 64, ('WHO', 'BLANK'): 64,
                 ('WHO', 'INV'): 64, ('WHAT', 'STD'): 64,
                 ('WHAT', 'BLANK'): 64, ('WHAT', 'INV'): 64,
                 ('WHERE', 'STD'): 64, ('WHERE', 'BLANK'): 64,
                 ('WHERE', 'INV'): 64, ('WHETHER', 'STD'): 64,
                 ('WHETHER', 'MA'): 64}, c
    assert all(r['prompt'].startswith(FEWSHOT) for r in rows)
    # BLANK/INV prompts genuinely lack / postpose the qword
    who_std = [r for r in rows if r['mode'] == 'WHO' and r['arm'] == 'STD']
    who_blank = [r for r in rows
                 if r['mode'] == 'WHO' and r['arm'] == 'BLANK']
    assert all('谁' in r['prompt'][len(FEWSHOT):] for r in who_std)
    assert all('谁' not in r['prompt'][len(FEWSHOT):] for r in who_blank)
    inv = [r for r in rows if r['mode'] == 'WHO' and r['arm'] == 'INV']
    assert all('的是谁？' in r['prompt'][len(FEWSHOT):] for r in inv)
    # negated WHETHER rows keep consistent answers across arms
    neg_std = [r for r in rows if r['mode'] == 'WHETHER'
               and r['arm'] == 'STD' and '没有' in r['prompt']]
    assert all(r['ans'] == '否' for r in neg_std) and len(neg_std) == 16
    # verdict tree
    t = {f'STD.{m}': 1.0 for m in MODES3}
    t.update({f'BLANK.{m}': 0.95 for m in MODES3})
    t.update({f'INV.{m}': 0.95 for m in MODES3})
    t['STD.WHETHER'] = t['MA.WHETHER'] = 1.0
    assert verdict_from(t).startswith('GAP-CARRIER|MA-NONTOKEN'), \
        verdict_from(t)
    t2 = dict(t)
    for m in MODES3:
        t2[f'BLANK.{m}'] = 0.3
    assert verdict_from(t2).startswith('TOKEN-CARRIER'), verdict_from(t2)
    t3 = dict(t)
    for m in MODES3:
        t3[f'BLANK.{m}'] = 0.3
        t3[f'INV.{m}'] = 0.3
    assert verdict_from(t3).startswith('PATTERN-ONLY'), verdict_from(t3)
    t4 = dict(t)
    t4['BLANK.WHO'] = 0.3
    v4 = verdict_from(t4)
    assert v4.startswith('MIXED:'), v4
    t5 = dict(t)
    t5['BLANK.WHO'] = 0.5
    assert verdict_from(t5).startswith('MIXED:'), verdict_from(t5)
    t6 = {f'STD.{m}': 0.5 for m in MODES3}
    for a in ('BLANK', 'INV'):
        t6.update({f'{a}.{m}': 0.95 for m in MODES3})
    t6['STD.WHETHER'] = t6['MA.WHETHER'] = 1.0
    assert verdict_from(t6) == 'FLOOR-WEAK', verdict_from(t6)
    rows_s = build_rows(True)
    assert len(rows_s) == 8 * 11, len(rows_s)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
