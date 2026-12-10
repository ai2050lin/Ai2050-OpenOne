# -*- coding: utf-8 -*-
"""P6 B-line (Phase 3904): question-word key-side role binding.

Sentence-pattern conditioning: the same fact queried with 谁/什么/哪里/是否
yields answers of different types (subject/action/place/yes-no). Does the
conditioning ride on the QUESTION WORD's own key-side token representation
in early blocks (P5ae word-class suppression image migrated to syntax)?

Arms (bare-embedding reset at block inputs {2,4,6,8}, P5ae machine):
  NAT / QSELF (qword slot -> own bare embedding) /
  QCROSS (qword slot -> paired qword's bare embedding: 谁<->什么, 哪里<->是否) /
  PLACEBO (fact-sentence action span -> own bare embedding).
Readout: last-position logits, restricted argmax over closed-set answer
first-tokens; follow_cross = union-set argmax lands on the INJECTED mode's
expected filler.

Prereg: research/glm5/docs/P6_BLINE_QWORD_KEYSIDE_PREREG_v1.md
Verdicts: FLOOR-WEAK / MACHINERY-FAIL /
QWORD-KEYSIDE-{CARRIER,NEGATIVE,MIXED} + {+CONTEXTUAL,+CONTEXT-FREE}.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/p6_bline_qword_keyside'
SEED = 39041
N_BLOCKS = 40
MEAS_BLOCKS = (2, 4, 6, 8)
RESET_BLOCKS = (2, 4, 6, 8)
FEWSHOT = ('爷爷在教室下棋。谁在教室下棋？答：爷爷\n'
           '爷爷在教室下棋。爷爷在教室做什么？答：下棋\n'
           '爷爷在教室下棋。爷爷在哪里下棋？答：教室\n'
           '奶奶在菜园浇花。奶奶是否在菜园浇花？答：是\n')
SUBJ = ['爸爸', '妈妈', '哥哥', '妹妹']
ACT = ['打球', '画画', '唱歌', '跑步']
PLACE = ['公园', '学校', '商店', '医院']
CAND = {'WHO': SUBJ, 'WHAT': ACT, 'WHERE': PLACE, 'WHETHER': ['是', '否']}
QW_OF = {'WHO': '谁', 'WHAT': '什么', 'WHERE': '哪里', 'WHETHER': '是否'}
CROSS_OF = {'谁': '什么', '什么': '谁', '哪里': '是否', '是否': '哪里'}
MODE_OF_QW = {v: k for k, v in QW_OF.items()}
FLOOR_GATE = 0.85
RESET_EFFECT_GATE = 0.01
FOLLOW_CARRIER = 0.30
FOLLOW_NEGATIVE = 0.10
FOLLOW_MARGIN = 0.15
CONTEXT_MARGIN = 0.10


def build_rows(smoke=False):
    """64 facts x 4 modes = 256 rows; 1/4 of WHETHER rows use a negated
    fact (答：否) to prevent an always-yes degeneracy."""
    rows = []
    fi = 0
    for s in SUBJ:
        for a in ACT:
            for p in PLACE:
                fact = f'{s}在{p}{a}。'
                base = FEWSHOT + fact
                rows.append(dict(mode='WHO', fact=fact, s=s, a=a, p=p,
                                 neg=False, ans=s, qw='谁',
                                 prompt=base + f'谁在{p}{a}？答：'))
                rows.append(dict(mode='WHAT', fact=fact, s=s, a=a, p=p,
                                 neg=False, ans=a, qw='什么',
                                 prompt=base + f'{s}在{p}干什么？答：'))
                rows.append(dict(mode='WHERE', fact=fact, s=s, a=a, p=p,
                                 neg=False, ans=p, qw='哪里',
                                 prompt=base + f'{s}在哪里{a}？答：'))
                neg = (fi % 4 == 0)
                fact2 = f'{s}在{p}没有{a}。' if neg else fact
                rows.append(dict(mode='WHETHER', fact=fact2, s=s, a=a, p=p,
                                 neg=neg, ans=('否' if neg else '是'),
                                 qw='是否', prompt=FEWSHOT + fact2
                                 + f'{s}是否在{p}{a}？答：'))
                fi += 1
    if smoke:
        rows = rows[:32]   # first 8 facts x 4 modes, full mode coverage
    return rows


def spans_of(tok, rows):
    """Question-word span and fact-action span (token indices) per row."""
    qspans, aspans = [], []
    for r in rows:
        p = r['prompt']
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc['offset_mapping']
        e_end = len(FEWSHOT) + len(r['fact'])
        a = p.index(r['qw'], e_end)
        b = a + len(r['qw'])
        qs = [i for i, (x, y) in enumerate(offs) if x < b and y > a]
        # qword chars may not be token-aligned (干什么 is one token):
        # accept overlapping tokens but require them inside the question
        assert qs and all(offs[i][0] >= e_end for i in qs), r
        # placebo = first occurrence of the action word (fact sentence)
        aa = p.index(r['a'], len(FEWSHOT))
        ab = aa + len(r['a'])
        asp = [i for i, (x, y) in enumerate(offs) if x < ab and y > aa]
        assert asp, r
        qspans.append(qs)
        aspans.append(asp)
    return qspans, aspans


def forward_capture(model, rows, blocks, reset_spec, tok):
    """P5ae machine generalized: reset_spec(i, x, nv, width) -> list of
    (col, repl_token_id); the slot is overwritten with the REPLACEMENT
    token's bare embedding at the inputs of RESET_BLOCKS."""
    t = model.t
    prompts = [r['prompt'] for r in rows]
    P = {b: [] for b in blocks}
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), P5C.BATCH):
            ids_list = [model.tok.encode(p, add_special_tokens=False)
                        for p in prompts[st:st + P5C.BATCH]]
            width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
            nsel = len(ids_list)
            ids = t.full((nsel, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nsel, width), dtype=t.bool, device='cuda')
            for i, x in enumerate(ids_list):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            resets = None
            if reset_spec is not None:
                cols, repls = [], []
                for i, x in enumerate(ids_list):
                    nv = len(x)
                    cs = reset_spec(st + i, x, nv, width)
                    cols += [c[0] for c in cs]
                    repls += [c[1] for c in cs]
                rowsel = [i for i, x in enumerate(ids_list)
                          for _ in reset_spec(st + i, x, len(x), width)]
                resets = (t.tensor(rowsel, dtype=t.long, device='cuda'),
                          t.tensor(cols, dtype=t.long, device='cuda'),
                          t.tensor(repls, dtype=t.long, device='cuda'))
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                if b in RESET_BLOCKS and resets is not None:
                    rr, cc, ee = resets
                    emb = model.decoder.embed_tokens(ee).to(xb.dtype)
                    xb[rr, cc] = emb
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    k_exp = k.repeat_interleave(model.groups, dim=1)
                    sc = (q * 128 ** -0.5) @ k_exp.transpose(-1, -2)
                    sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                    pr = t.softmax(sc, dim=-1)
                    if b in blocks:
                        P[b].append(pr[:, :, -1].detach().float()
                                    .cpu().numpy())
                    z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                    p_ = xb + layer.self_attn.o_proj(z)
                    h_ = layer.post_attention_layernorm(p_)
                    hh = model.mlp_hidden(layer, h_)
                    xb = p_ + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
    return {b: np.concatenate(v, 0) for b, v in P.items()}, \
        np.concatenate(LG, 0)


def restricted_acc(LG, rows, first_of):
    """acc_own: argmax within the row's own-mode candidate first-tokens."""
    ok = []
    for i, r in enumerate(rows):
        ids = first_of[r['mode']]
        pick = int(np.argmax(LG[i][ids]))
        ok.append(pick == r['ans_first_idx'])
    return float(np.mean(ok))


def union_argmax_words(LG, rows, union_ids, id2word):
    words = []
    for i in range(len(rows)):
        words.append(id2word[int(union_ids[int(np.argmax(LG[i][union_ids]))])])
    return words


def verdict_from(floor_min, reset_effect, follow, follow_pla,
                 acc_self, acc_nat):
    if floor_min < FLOOR_GATE:
        return 'FLOOR-WEAK'
    if reset_effect <= RESET_EFFECT_GATE:
        return 'MACHINERY-FAIL'
    if follow >= FOLLOW_CARRIER and follow - follow_pla >= FOLLOW_MARGIN:
        base = 'QWORD-KEYSIDE-CARRIER'
    elif follow < FOLLOW_NEGATIVE:
        base = 'QWORD-KEYSIDE-NEGATIVE'
    else:
        base = 'QWORD-MIXED'
    suffix = '+CONTEXTUAL' if acc_self < acc_nat - CONTEXT_MARGIN \
        else '+CONTEXT-FREE'
    return base + suffix


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows(smoke)
    tok = P5C.get_tok()
    # candidate first-token maps (uniqueness asserted)
    first_of, id2word = {}, {}
    for m, words in CAND.items():
        ids = []
        for w in words:
            tid = tok.encode(w, add_special_tokens=False)[0]
            ids.append(tid)
            id2word[tid] = w
        assert len(set(ids)) == len(ids), (m, ids)
        first_of[m] = ids
    union_ids = np.array(sorted(id2word))
    set_of = {}
    for m, words in CAND.items():
        for w in words:
            set_of[w] = m
    for r in rows:
        r['ans_first_idx'] = CAND[r['mode']].index(r['ans'])
    qspans, aspans = spans_of(tok, rows)
    model = Engine()
    try:
        def spec_q(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in qspans[i]]

        def spec_cross(i, x, nv, width):
            repl = tok.encode(CROSS_OF[rows[i]['qw']],
                              add_special_tokens=False)[0]
            return [(width - nv + c, repl) for c in qspans[i]]

        def spec_placebo(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in aspans[i]]

        print('== NAT ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, MEAS_BLOCKS, None, tok)
        acc_nat = restricted_acc(LG_nat, rows, first_of)
        print(f'-- NAT acc_own {acc_nat:.4f}', flush=True)
        print('== QSELF ==', flush=True)
        Pb_self, LG_self = forward_capture(model, rows, MEAS_BLOCKS,
                                           spec_q, tok)
        acc_self = restricted_acc(LG_self, rows, first_of)
        print(f'-- QSELF acc_own {acc_self:.4f}', flush=True)
        print('== QCROSS ==', flush=True)
        Pb_cross, LG_cross = forward_capture(model, rows, MEAS_BLOCKS,
                                             spec_cross, tok)
        print('== PLACEBO ==', flush=True)
        Pb_pla, LG_pla = forward_capture(model, rows, MEAS_BLOCKS,
                                         spec_placebo, tok)

        per_mode = {}
        for m in CAND:
            idx = [i for i, r in enumerate(rows) if r['mode'] == m]
            per_mode[m] = dict(nat=round(restricted_acc(
                LG_nat[idx], [rows[i] for i in idx], first_of), 4),
                self=round(restricted_acc(
                    LG_self[idx], [rows[i] for i in idx], first_of), 4))
        floor_min = min(v['nat'] for v in per_mode.values())
        print(f'-- per_mode {per_mode}', flush=True)

        # follow: union argmax == injected-mode expected filler (same
        # expectation applied to every arm, so placebo is a matched control)
        def expect_of(r):
            inj_mode = MODE_OF_QW[CROSS_OF[r['qw']]]
            if inj_mode == 'WHO':
                return r['s']
            if inj_mode == 'WHAT':
                return r['a']
            if inj_mode == 'WHERE':
                return r['p']
            return '否' if r['neg'] else '是'

        def follow(LG):
            w = union_argmax_words(LG, rows, union_ids, id2word)
            hit = [int(w[i] == expect_of(rows[i])) for i in range(len(rows))]
            dist = {}
            for x in w:
                m = set_of.get(x, 'other')
                dist[m] = dist.get(m, 0) + 1
            return float(np.mean(hit)), dist, w

        f_nat, dist_nat, w_nat = follow(LG_nat)
        f_self, dist_self, _ = follow(LG_self)
        f_cross, dist_cross, w_cross = follow(LG_cross)
        f_pla, dist_pla, _ = follow(LG_pla)
        reset_effect = float(np.mean([
            np.abs(Pb_self[b][i] - Pb_nat[b][i]).max()
            for b in MEAS_BLOCKS for i in range(len(rows))]))
        print(f'-- follow nat {f_nat:.4f} self {f_self:.4f} '
              f'cross {f_cross:.4f} placebo {f_pla:.4f} '
              f'reset_eff {reset_effect:.4f}', flush=True)
        print(f'-- mode-dist nat {dist_nat}', flush=True)
        print(f'-- mode-dist cross {dist_cross}', flush=True)
        print(f'-- mode-dist placebo {dist_pla}', flush=True)
        # switch rate: rows whose union argmax CHANGED word after cross
        switch = float(np.mean([w_cross[i] != w_nat[i]
                                for i in range(len(rows))]))
        print(f'-- switch rate {switch:.4f}', flush=True)

        vname = verdict_from(floor_min, reset_effect, f_cross, f_pla,
                             acc_self, acc_nat)
        arms = dict(acc_nat=round(acc_nat, 4), acc_self=round(acc_self, 4),
                    follow_nat=round(f_nat, 4), follow_self=round(f_self, 4),
                    follow_cross=round(f_cross, 4),
                    follow_placebo=round(f_pla, 4),
                    switch_rate=round(switch, 4),
                    reset_effect=round(reset_effect, 4))
        body = dict(verdict=vname, phase=3904, smoke=smoke,
                    prereg='P6_BLINE_QWORD_KEYSIDE_PREREG_v1.md',
                    per_mode=per_mode, arms=arms,
                    word_dist=dict(nat=dist_nat, cross=dist_cross,
                                   placebo=dist_pla),
                    gates=dict(floor=FLOOR_GATE,
                               reset_effect=RESET_EFFECT_GATE,
                               follow_carrier=FOLLOW_CARRIER,
                               follow_negative=FOLLOW_NEGATIVE,
                               follow_margin=FOLLOW_MARGIN,
                               context=CONTEXT_MARGIN))
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    assert verdict_from(0.9, 0.05, 0.4, 0.1, 0.5, 0.9) == \
        'QWORD-KEYSIDE-CARRIER+CONTEXTUAL'
    assert verdict_from(0.9, 0.05, 0.4, 0.1, 0.9, 0.9) == \
        'QWORD-KEYSIDE-CARRIER+CONTEXT-FREE'
    assert verdict_from(0.9, 0.05, 0.05, 0.02, 0.9, 0.9) == \
        'QWORD-KEYSIDE-NEGATIVE+CONTEXT-FREE'
    assert verdict_from(0.9, 0.05, 0.2, 0.05, 0.9, 0.9) == \
        'QWORD-MIXED+CONTEXT-FREE'
    assert verdict_from(0.8, 0.05, 0.4, 0.1, 0.9, 0.9) == 'FLOOR-WEAK'
    assert verdict_from(0.9, 0.005, 0.4, 0.1, 0.9, 0.9) == 'MACHINERY-FAIL'
    rows = build_rows()
    assert len(rows) == 256, len(rows)
    from collections import Counter
    cnt = Counter(r['mode'] for r in rows)
    assert cnt == {'WHO': 64, 'WHAT': 64, 'WHERE': 64, 'WHETHER': 64}, cnt
    neg = sum(1 for r in rows if r['mode'] == 'WHETHER' and r['ans'] == '否')
    assert 12 <= neg <= 20, neg
    # few-shot fillers disjoint from test fillers
    for w in SUBJ + ACT + PLACE:
        assert w not in FEWSHOT, w
    assert all(q in r['prompt'][len(FEWSHOT) + len(r['fact']):]
               for r in rows for q in [r['qw']])
    # tokenizer: candidate first tokens unique within and across sets
    tok = P5C.get_tok()
    allw = SUBJ + ACT + PLACE + ['是', '否']
    uids = [tok.encode(w, add_special_tokens=False)[0] for w in allw]
    assert len(set(uids)) == len(uids), uids
    # spans: qword and action spans locate to non-empty ranges after fact
    rows_sm = build_rows(True)
    assert len(rows_sm) == 32
    qs, as_ = spans_of(tok, rows_sm)
    assert all(len(q) >= 1 for q in qs) and all(len(a) >= 1 for a in as_)
    # qword must not appear inside the fact sentence
    for r in rows_sm[:16]:
        assert r['qw'] not in r['fact'], r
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
