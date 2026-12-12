# -*- coding: utf-8 -*-
"""P6k (Phase 3918): gap-conditioning carrier localization.

P6i (3915) fixed that BLANK sentences (no qword token) fully preserve
answer-type conditioning. Where does it live? Answer-position attention
at L28/32/36 toward the gap/qword span vs fact-position baseline, plus
placeholder-substitution arms (BOX / SOMEONE).

Arms x 64 facts (WHO mode): STD / BLANK / INV / BOX / SOMEONE = 320 rows.
Prereg: research/glm5/docs/P6K_GAP_CARRIER_PREREG_v1.md
Verdicts: MACHINERY-FAIL / PLACEHOLDER-CONTENT(gap) |
ATT-STRUCTURE | FORMAT-LAYER (with GAP-READ flags per arm)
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
from unaided_colour_p5c_glm9_attn_face import HEAD_DIM  # noqa: E402
from p6_bline_qword_keyside import (  # noqa: E402
    SUBJ, ACT, PLACE, FEWSHOT)

OUT = REPO / 'tests/gpt5/result/p6k_gap_attention'
N_BLOCKS = 40
ATT_BLOCKS = (28, 32, 36)
BATCH = 12
GATE = 3.0
N_PERM = 1000
N_PERM_SMOKE = 200
FLOOR_GATE = 0.85
KEEP_MARGIN = 0.10
SMOKE_FACTS = 8
SUBJ_SET = set(SUBJ)


def build_rows(smoke=False):
    """64 facts x 5 arms, WHO mode. Rows carry char spans for gap/qword,
    action, subject; token spans resolved in spans_for_row."""
    rows = []
    facts = []
    for s in SUBJ:
        for a in ACT:
            for p in PLACE:
                facts.append((s, a, p))
    if smoke:
        facts = facts[:SMOKE_FACTS]
    for s, a, p in facts:
        fact = f'{s}在{p}{a}。'
        base = FEWSHOT + fact
        common = dict(s=s, a=a, p=p, fact=fact, fact_len=len(fact),
                      ans=s)
        rows += [
            dict(arm='STD', qw='谁', prompt=base + f'谁在{p}{a}？答：',
                 gap=None, **common),
            dict(arm='BLANK', qw=None, prompt=base + f'__在{p}{a}？答：',
                 gap='__', **common),
            dict(arm='INV', qw='谁', prompt=base + f'在{p}{a}的是谁？答：',
                 gap=None, **common),
            dict(arm='BOX', qw=None, prompt=base + f'□在{p}{a}？答：',
                 gap='□', **common),
            dict(arm='SOMEONE', qw=None,
                 prompt=base + f'某人在{p}{a}？答：', gap='某人', **common),
        ]
    return rows


def spans_for_row(model, r):
    """Token spans: cond (gap/qword), action, subject (in fact sentence).
    Uses offset mapping; all indices are prompt-token indices."""
    tok = model.tok
    p = r['prompt']
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']
    fl = len(FEWSHOT)   # fact starts here

    def tok_span(a, b, strict=True):
        if strict:
            sp = [i for i, (x, y) in enumerate(offs) if x < b and y > a]
            assert sp and offs[sp[0]][0] >= a and offs[sp[-1]][1] <= b, \
                (r, a, b)
            return sp
        # overlap口径: tokens intersecting [a, b); used for cond spans
        # whose text merges with the following char in BPE (e.g. 他在)
        return [i for i, (x, y) in enumerate(offs) if x < b and y > a]

    # subject and action live in the fact sentence
    s_off = p.index(r['s'], fl)
    a_off = p.index(r['a'], fl)
    subj = tok_span(s_off, s_off + len(r['s']))
    act = tok_span(a_off, a_off + len(r['a']))
    if r['gap'] is not None:
        g_off = p.index(r['gap'], fl + r['fact_len'])
        cond = tok_span(g_off, g_off + len(r['gap']), strict=False)
    else:
        g_off = p.index(r['qw'], fl + r['fact_len'])
        cond = tok_span(g_off, g_off + len(r['qw']), strict=False)
    return dict(cond=cond, act=act, subj=subj)


def forward_attn_fixed(model, prompts, blocks):
    """Answer-position attention probs (n, heads, width) at `blocks` +
    last logits. Global-width padding (P6h fix), manual GQA scores."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    P = {b: [] for b in blocks}
    LG = []
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            ids_list = [enc[i] for i in chunk]
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate(ids_list):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    k_exp = k.repeat_interleave(model.groups, dim=1)
                    sc = (q * HEAD_DIM ** -0.5) @ k_exp.transpose(-1, -2)
                    sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                    pr = t.softmax(sc, dim=-1)
                    if b in blocks:
                        P[b].append(pr[:, :, -1].detach().float()
                                    .cpu().numpy())
                    z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'attn packet {st // BATCH + 1}/'
                  f'{(n + BATCH - 1) // BATCH}', flush=True)
    return ({b: np.concatenate(v, 0) for b, v in P.items()},
            np.concatenate(LG, 0), widths, width)


def span_mass_arr(P_b, spans, width):
    """(n, heads) mass on each row's span tokens."""
    out = np.zeros((P_b.shape[0], P_b.shape[1]))
    for i, sp in enumerate(spans):
        out[i] = P_b[i][:, sp].sum(-1)
    return out


def gap_read_stats(P_b, cond_spans, act_spans, row_ids, n_perm, rng):
    """obs mean-head cond mass / fact per-token mass + placement
    permutation null. row_ids: global row index of each span entry."""
    obs_m = np.stack([P_b[row_ids[i]][:, cond_spans[i]].sum(-1)
                      for i in range(len(row_ids))]).mean(-1)
    act_tok_m = np.stack(
        [P_b[row_ids[i]][:, act_spans[i]].mean(-1)
         for i in range(len(row_ids))]).mean(-1)
    ratio = obs_m / np.maximum(act_tok_m, 1e-9)
    # permutation: random span of same length within the question region
    nulls = []
    for _ in range(n_perm):
        ms = []
        for i, sp in enumerate(cond_spans):
            L = len(sp)
            lo = cond_spans[i][0]   # question region starts at cond itself
            hi = P_b.shape[2]
            start = rng.integers(lo, max(hi - L, lo + 1))
            ms.append(P_b[row_ids[i]][:, start:start + L].sum(-1))
        nulls.append(np.stack(ms).mean(-1))
    nulls = np.stack(nulls)                                  # (perm, n)
    p = float((nulls.mean(1) >= obs_m.mean() - 1e-12).mean())
    return dict(obs=float(obs_m.mean()), ratio=float(ratio.mean()),
                act_tok=float(act_tok_m.mean()), p=p)


def closed_acc(LG, rows, ans_ids):
    cand = [ans_ids[w] for w in SUBJ]
    tab = {}
    wrongs = {}
    for arm in ('STD', 'BLANK', 'INV', 'BOX', 'SOMEONE'):
        idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
        ok, wf = 0, []
        for i in idx:
            pick = cand[int(np.argmax(LG[i][cand]))]
            hit = pick == ans_ids[rows[i]['ans']]
            ok += hit
            if not hit:
                wf.append(next(w for w in SUBJ if ans_ids[w] == pick))
        tab[arm] = round(ok / len(idx), 4)
        wrongs[arm] = wf[:8]
    return tab, wrongs


def verdict_from(tab, reads):
    """reads: {arm: {L: stats}}; GAP-READ = ratio>=GATE and p<0.01."""
    if tab['STD'] < FLOOR_GATE:
        return 'FLOOR-WEAK'
    inv = (tab['BOX'] >= tab['BLANK'] - KEEP_MARGIN
           and tab['SOMEONE'] >= tab['BLANK'] - KEEP_MARGIN)
    if not inv:
        which = [a for a in ('BOX', 'SOMEONE')
                 if tab[a] < tab['BLANK'] - KEEP_MARGIN]
        return 'PLACEHOLDER-CONTENT:' + ','.join(which)
    blank_ok = any(reads['BLANK'][str(L)]['ratio'] >= GATE
                   and reads['BLANK'][str(L)]['p'] < 0.01
                   for L in ATT_BLOCKS)
    return ('ATT-STRUCTURE' if blank_ok else 'FORMAT-LAYER') + \
        ('|STD-GAP-READ' if any(reads['STD'][str(L)]['ratio'] >= GATE
                                and reads['STD'][str(L)]['p'] < 0.01
                                for L in ATT_BLOCKS) else '|STD-GAP-NOREAD')


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows(smoke)
    model = Engine()
    try:
        spans = [spans_for_row(model, r) for r in rows]
        ans_ids = {}
        for w in SUBJ:
            t = model.tok.encode(w, add_special_tokens=False)
            assert len(t) == 1, (w, t)
            ans_ids[w] = int(t[0])
        prompts = [r['prompt'] for r in rows]
        print(f'== forward+attn n={len(rows)} ==', flush=True)
        P, LG, widths, width = forward_attn_fixed(model, prompts,
                                                  ATT_BLOCKS)
        tab, wrongs = closed_acc(LG, rows, ans_ids)
        print('acc: ' + json.dumps(tab), flush=True)
        n_perm = N_PERM_SMOKE if smoke else N_PERM
        rng = np.random.default_rng(39181)
        reads = {}
        for arm in ('STD', 'BLANK', 'INV', 'BOX', 'SOMEONE'):
            idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
            reads[arm] = {}
            for b in ATT_BLOCKS:
                cond = [spans[i]['cond'] for i in idx]
                act = [spans[i]['act'] for i in idx]
                st = gap_read_stats(P[b], cond, act, idx, n_perm, rng)
                reads[arm][str(b)] = dict(
                    obs=round(st['obs'], 4), ratio=round(st['ratio'], 2),
                    p=round(st['p'], 4))
            print(f'{arm}: {reads[arm]}', flush=True)
        v = verdict_from(tab, reads)
        body = dict(verdict=v, phase=3918, smoke=smoke,
                    prereg='P6K_GAP_CARRIER_PREREG_v1.md', acc=tab,
                    wrong_examples=wrongs, reads=reads,
                    gates=dict(gate=GATE, floor=FLOOR_GATE,
                               keep=KEEP_MARGIN, n_perm=n_perm,
                               blocks=ATT_BLOCKS))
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
    assert len(rows) == 320, len(rows)
    from collections import Counter
    c = Counter(r['arm'] for r in rows)
    assert set(c.values()) == {64}, c
    # prompts well-formed
    for r in rows:
        assert r['prompt'].startswith(FEWSHOT)
        assert r['prompt'].endswith('？答：')
    # gap arm prompts contain no qword
    for r in rows:
        if r['arm'] in ('BLANK', 'BOX', 'SOMEONE'):
            assert '谁' not in r['prompt'][len(FEWSHOT):]
    # span logic on synthetic offsets
    class FakeTok:
        def __call__(self, p, add_special_tokens=False,
                     return_offsets_mapping=True):
            offs = []
            pos = 0
            for ch in p:            # 1 char = 1 token toy tokenizer
                offs.append((pos, pos + 1))
                pos += 1
            return {'offset_mapping': offs}
    class FakeModel:
        tok = FakeTok()
    r0 = rows[0]   # STD row, fact=爸爸在公园打球。
    sp = spans_for_row(FakeModel(), r0)
    fl = len(FEWSHOT)
    assert sp['subj'] == [fl, fl + 1], sp    # 爸爸 = 2 tokens at fact start
    assert sp['act'] == [fl + 5, fl + 6], sp  # 打球 after 在公园
    assert sp['cond'][0] == fl + len(r0['fact']), sp
    rb = [r for r in rows if r['arm'] == 'BLANK'][0]
    spb = spans_for_row(FakeModel(), rb)
    assert len(spb['cond']) >= 1 and spb['cond'][0] == fl + len(rb['fact'])
    # span mass identity: sum over ALL tokens == 1
    P = np.zeros((2, 4, 10))
    P[:, :, 5] = 1.0         # attention fully on token 5
    m = span_mass_arr(P, [[5], [5]], None)
    assert np.allclose(m, 1.0), m
    # gap_read_stats: planted signal passes gate, shuffled span kills it
    rng = np.random.default_rng(0)
    Pt = np.full((3, 4, 12), 0.02)
    Pt[:, :, 7] = 0.4        # cond token at 7
    cond = [[7, 8], [7, 8], [7, 8]]
    act = [[1], [1], [1]]
    st = gap_read_stats(Pt, cond, act, [0, 1, 2], 100, rng)
    assert st['ratio'] > GATE, st
    st0 = gap_read_stats(Pt, [[3], [3], [3]], act, [0, 1, 2], 100, rng)
    assert st0['ratio'] < GATE, st0
    # verdict tree
    good = {str(L): dict(ratio=GATE + 1, p=0.001) for L in ATT_BLOCKS}
    zero = {str(L): dict(ratio=0.5, p=1.0) for L in ATT_BLOCKS}
    tab1 = {'STD': 1.0, 'BLANK': 1.0, 'INV': 1.0, 'BOX': 1.0,
            'SOMEONE': 1.0}
    assert verdict_from(tab1, {'STD': good, 'BLANK': good}) == \
        'ATT-STRUCTURE|STD-GAP-READ'
    assert verdict_from(tab1, {'STD': zero, 'BLANK': zero}) == \
        'FORMAT-LAYER|STD-GAP-NOREAD'
    tab2 = dict(tab1, BOX=0.5)
    assert verdict_from(tab2, {'STD': good, 'BLANK': good}) == \
        'PLACEHOLDER-CONTENT:BOX'
    tab3 = dict(tab1, STD=0.5)
    assert verdict_from(tab3, {'STD': good, 'BLANK': good}) == 'FLOOR-WEAK'
    rows_s = build_rows(True)
    assert len(rows_s) == 40, len(rows_s)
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
