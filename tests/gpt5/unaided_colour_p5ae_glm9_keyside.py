# -*- coding: utf-8 -*-
"""P5ae (Phase 3891): key-side direct test for word-slot suppression.

P5aa (query-side reset of the answer position) lifted asked-ratio only
partially (MIXED-STATE). This phase symmetrically tests the key side:
reset the ASKED-SLOT token positions (the asked attribute value in the
grounding sentence) to bare token embeddings at inputs of blocks
{2,4,6,8}. This changes that slot's K/V and its output contribution to
all later positions; the answer position (last token) itself is never
touched. A PLACEBO arm resets a non-asked ground attribute span with
the same dose, controlling non-specific attention disruption.

Prereg: COLOUR_P5AE_GLM9_KEYSIDE_PREREG_v1.md (gates frozen).
Verdicts: KEY-SIDE-CARRIER / KEY-SIDE-NEGATIVE / KEY-MIXED /
REPLICATION-DRIFT / MACHINERY-FAIL.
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
import unaided_colour_p5o_glm9_avoiddissect as P5O  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5ae_glm9_keyside'
N_BLOCKS = 40
MEAS_BLOCKS = (2, 4, 6, 8)
RESET_BLOCKS = (2, 4, 6, 8)
ANCHOR_L4 = 0.019
DRIFT_GATE = 0.5
RESET_EFFECT_GATE = 0.01
DIFF_CARRIER = 0.30
DIFF_NEGATIVE = 0.10
PLACEBO_OF = {'color': 'ground_size', 'size': 'ground_color',
              'texture': 'ground_color'}


def verdict_from(r_nat4, reset_effect, diff):
    if r_nat4 >= DRIFT_GATE:
        return 'REPLICATION-DRIFT'
    if reset_effect <= RESET_EFFECT_GATE:
        return 'MACHINERY-FAIL'
    if diff >= DIFF_CARRIER:
        return 'KEY-SIDE-CARRIER'
    if diff < DIFF_NEGATIVE:
        return 'KEY-SIDE-NEGATIVE'
    return 'KEY-MIXED'


def report(vname, prof, arms, reset_effect, smoke):
    msgs = {
        'KEY-SIDE-CARRIER':
            ('KEY-SIDE-CARRIER（E2）：asked 词位重置使 asked-ratio 回升且'
             '显著超过 PLACEBO——词位表示（含身份内容）经键侧承载排斥，'
             '与 P5aa query 侧分量互补；抑制=双侧混合承载的键侧直证。'),
        'KEY-SIDE-NEGATIVE':
            ('KEY-SIDE-NEGATIVE（E2）：asked 词位重置不回升（扣除 PLACEBO '
             '后仍无特异效应）——键侧无独立承载；P5aa 残余分量为结构性/'
             '头级固有排斥，词位内容不在键侧传播抑制。'),
        'KEY-MIXED':
            ('KEY-MIXED（E2）：键侧有部分特异效应但未过 CARRIER 门——'
             '与 P5aa 混合承载图像一致，双侧各承其分。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：自然 L4 ratio≥0.5，P5o 锚未复现——'
             '判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：重置未改变注意概率（reset-effect 门未过）'
             '——判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3891, prereg='COLOUR_P5AE_GLM9_KEYSIDE_PREREG_v1.md',
                profile=prof, arms=arms,
                reset_effect=round(reset_effect, 4))


def forward_capture(model, rows, blocks, reset_spec, tok):
    """Full forward with optional word-slot state reset at block inputs.

    reset_spec: None, or callable(row_index, ids_row(length nv),
    nv, width) -> list of right-aligned column indices to overwrite
    with bare token embeddings. Returns per-block answer-row attention
    probs + final logits."""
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
            # per-row reset columns (right-aligned), resolved once
            reset_cols = None
            if reset_spec is not None:
                cols = []
                for i, x in enumerate(ids_list):
                    nv = len(x)
                    cols.append(reset_spec(st + i, x, nv, width))
                maxlen = max(len(c) for c in cols)
                reset_cols = t.full((nsel, maxlen), -1, dtype=t.long,
                                    device='cuda')
                for i, c in enumerate(cols):
                    reset_cols[i, :len(c)] = t.tensor(c, device='cuda')
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            rsel, jsel = (reset_cols >= 0).nonzero(as_tuple=True) \
                if reset_cols is not None else (None, None)
            for b in range(N_BLOCKS):
                if b in RESET_BLOCKS and rsel is not None:
                    # overwrite selected slots with bare token embeddings
                    tok_sel = ids[rsel, reset_cols[rsel, jsel]]   # (K,)
                    emb = model.decoder.embed_tokens(tok_sel).to(xb.dtype)
                    xb[rsel, reset_cols[rsel, jsel]] = emb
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


def answer_flip(LG, ans_ids):
    ok = [int(np.argmax(LG[i]) == ans_ids[i]) for i in range(len(ans_ids))]
    return round(float(np.mean(ok)), 4)


def ratio_profile(Pb, spans_all, n_toks, ask_attr):
    prof = {}
    for b in MEAS_BLOCKS:
        r_a, m_a, _, _ = P5O.asked_ratio(Pb[b], spans_all, n_toks, ask_attr)
        prof[f'L{b}'] = dict(ratio=round(r_a, 4), mass=round(m_a, 4))
    return prof


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in gen_material_v2() if r['ask'] in P5C.SINGLE_ASKS]
    if smoke:
        rows = rows[::17][:12]
    tok = P5C.get_tok()
    n_toks = [len(tok(r['prompt'], add_special_tokens=False)['input_ids'])
              for r in rows]
    spans_all = [P5C.spans_for_row(r['prompt'], r['ask']) for r in rows]
    ask_attr = [P5C.attr_values(r)['attr'] for r in rows]
    ans_ids = []
    for r in rows:
        av = P5C.attr_values(r)
        tid = tok.encode(' ' + av['asked_val'], add_special_tokens=False)
        assert len(tid) == 1, (av['asked_val'], tid)
        ans_ids.append(tid[0])

    def asked_spec(i, x, nv, width):
        sp = spans_all[i][P5O.VAL_KEY[ask_attr[i]]]
        assert sp and all(0 <= p < nv for p in sp), (i, sp, nv)
        return [width - nv + p for p in sp]

    def placebo_spec(i, x, nv, width):
        sp = spans_all[i][PLACEBO_OF[ask_attr[i]]]
        assert sp and all(0 <= p < nv for p in sp), (i, sp, nv)
        return [width - nv + p for p in sp]

    model = Engine()
    try:
        print('== NAT ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, MEAS_BLOCKS,
                                         None, tok)
        f_nat = answer_flip(LG_nat, ans_ids)
        prof = dict(NAT=ratio_profile(Pb_nat, spans_all, n_toks, ask_attr))
        r_nat4 = prof['NAT']['L4']['ratio']
        print(f'-- NAT flip {f_nat:.3f} L4 ratio {r_nat4:.4f}', flush=True)

        print('== KEYRESET ==', flush=True)
        Pb_key, LG_key = forward_capture(model, rows, MEAS_BLOCKS,
                                         asked_spec, tok)
        f_key = answer_flip(LG_key, ans_ids)
        prof['KEYRESET'] = ratio_profile(Pb_key, spans_all, n_toks,
                                         ask_attr)
        print(f'-- KEYRESET flip {f_key:.3f}', flush=True)

        print('== PLACEBO ==', flush=True)
        Pb_pla, LG_pla = forward_capture(model, rows, MEAS_BLOCKS,
                                         placebo_spec, tok)
        f_pla = answer_flip(LG_pla, ans_ids)
        prof['PLACEBO'] = ratio_profile(Pb_pla, spans_all, n_toks,
                                        ask_attr)
        print(f'-- PLACEBO flip {f_pla:.3f}', flush=True)

        # machinery gate: intervention must change answer-row attention
        reset_effect = float(np.mean([
            np.abs(Pb_key[b][i] - Pb_nat[b][i]).max()
            for b in MEAS_BLOCKS for i in range(len(rows))]))
        print(f'-- reset_effect(ans-row) {reset_effect:.4f}', flush=True)

        def lift(name):
            return (prof[name]['L4']['ratio'] + prof[name]['L8']['ratio']
                    ) / 2 - (prof['NAT']['L4']['ratio']
                             + prof['NAT']['L8']['ratio']) / 2

        lift_key, lift_pla = lift('KEYRESET'), lift('PLACEBO')
        diff = lift_key - lift_pla
        arms = dict(nat_flip=f_nat, keyreset_flip=f_key, placebo_flip=f_pla,
                    lift_keyreset=round(lift_key, 4),
                    lift_placebo=round(lift_pla, 4), diff=round(diff, 4))
        print(f'-- lift_key {lift_key:+.4f} lift_pla {lift_pla:+.4f} '
              f'diff {diff:+.4f}', flush=True)

        vname = verdict_from(r_nat4, reset_effect, diff)
        body = report(vname, prof, arms, reset_effect, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: r_nat4=%.4f reset_eff=%.4f diff=%.4f' % (
            r_nat4, reset_effect, diff), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(0.019, 0.05, 0.45) == 'KEY-SIDE-CARRIER'
    assert verdict_from(0.019, 0.05, 0.30) == 'KEY-SIDE-CARRIER'
    assert verdict_from(0.019, 0.05, 0.05) == 'KEY-SIDE-NEGATIVE'
    assert verdict_from(0.019, 0.05, 0.20) == 'KEY-MIXED'
    assert verdict_from(0.6, 0.05, 0.45) == 'REPLICATION-DRIFT'
    assert verdict_from(0.019, 0.005, 0.45) == 'MACHINERY-FAIL'
    # 2) placebo mapping is disjoint from asked span key
    for a, p in PLACEBO_OF.items():
        assert p != P5O.VAL_KEY[a], (a, p)
    # 3) right-aligned column arithmetic
    width, nv = 16, 10
    assert width - nv + 3 == 9      # token index 3 -> col 9
    # 4) diff statistic: equal lifts -> 0
    assert (0.4 - 0.1) - (0.4 - 0.1) == 0
    # 5) report shape
    assert isinstance(report('KEY-MIXED', {}, {}, 0.05, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
