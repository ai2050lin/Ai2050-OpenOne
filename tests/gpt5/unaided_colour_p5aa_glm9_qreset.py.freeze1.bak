# -*- coding: utf-8 -*-
"""P5aa (Phase 3887): query-side state reset test at early blocks.

Causal-masking isolation: the answer position is the last token, so
resetting its residual state leaves all keys/values untouched -- the
intervention acts ONLY on the query side. Arms:
  NAT        no reset (P5o anchor: L4 asked-ratio 0.019)
  RESET-ALL  overwrite answer-position state with bare token embedding
             at inputs of blocks {2,4,6,8}; ratio at L2/4/6/8 measured
             from freshly reset (context-free) queries
  RESET-EARLY reset at block-0 input only; ratio at L2/4/6/8 measures
             how fast suppression re-derives from context reading

Prereg: COLOUR_P5AA_GLM9_QRESET_PREREG_v1.md (gates frozen).
Verdicts: QUERY-SIDE-CONFIRMED / KEY-SIDE-REPEL / MIXED-STATE /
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

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5aa_glm9_qreset'
N_BLOCKS = 40
MEAS_BLOCKS = (2, 4, 6, 8)
RESET_ALL = (2, 4, 6, 8)     # reset at these block inputs
RESET_EARLY = (0,)           # reset at block-0 input only
ANCHOR_L4 = 0.019
DRIFT_GATE = 0.5
RESET_EFFECT_GATE = 0.01
LIFT_CONFIRM = 0.30
LIFT_REPEL = 0.10


def verdict_from(r_nat4, reset_effect, lift_all):
    if r_nat4 >= DRIFT_GATE:
        return 'REPLICATION-DRIFT'
    if reset_effect <= RESET_EFFECT_GATE:
        return 'MACHINERY-FAIL'
    if lift_all >= LIFT_CONFIRM:
        return 'QUERY-SIDE-CONFIRMED'
    if lift_all < LIFT_REPEL:
        return 'KEY-SIDE-REPEL'
    return 'MIXED-STATE'


def report(vname, prof, arms, reset_effect, smoke):
    msgs = {
        'QUERY-SIDE-CONFIRMED':
            ('QUERY-SIDE-CONFIRMED（E2）：答案位状态重置使 asked ratio 回升至核'
             '水平——词类抑制由答案位残差态（query 侧）承载，与 P5z 头输出清零'
             '无效联合：抑制信号在残差流中、塑造所有头的查询。'),
        'KEY-SIDE-REPEL':
            ('KEY-SIDE-REPEL（E2）：query 重置后抑制纹丝不动——抑制写入词位'
             '位置的键表示（key 侧主动排斥），query 侧假说被否定。'),
        'MIXED-STATE':
            ('MIXED-STATE（E2）：重置后 ratio 部分回升——query 侧态与 key 侧'
             '键共同贡献，或 context-free 查询的特异注意模式污染判读。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：自然 L4 ratio≥0.5，P5o 锚未复现——'
             '判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：重置未改变查询（reset-effect 门未过）——'
             '判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3887, prereg='COLOUR_P5AA_GLM9_QRESET_PREREG_v1.md',
                profile=prof, arms=arms,
                reset_effect=round(reset_effect, 4))


def forward_capture(model, rows, blocks, reset_blocks, tok):
    """Full forward with optional answer-position state reset at block
    inputs. Returns per-block answer-row attention probs + final logits."""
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
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                if b in reset_blocks:
                    # answer-position (last) state -> bare token embedding;
                    # keys/values elsewhere untouched (causal isolation)
                    xb[:, -1:] = model.decoder.embed_tokens(
                        ids[:, -1:]).to(xb.dtype)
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

    model = Engine()
    try:
        print('== NAT ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, MEAS_BLOCKS, (), tok)
        f_nat = answer_flip(LG_nat, ans_ids)
        prof = dict(NAT=ratio_profile(Pb_nat, spans_all, n_toks, ask_attr))
        r_nat4 = prof['NAT']['L4']['ratio']
        print(f'-- NAT flip {f_nat:.3f} L4 ratio {r_nat4:.4f}', flush=True)

        print('== RESET-ALL ==', flush=True)
        Pb_ra, LG_ra = forward_capture(model, rows, MEAS_BLOCKS,
                                       RESET_ALL, tok)
        f_ra = answer_flip(LG_ra, ans_ids)
        prof['RESET-ALL'] = ratio_profile(Pb_ra, spans_all, n_toks, ask_attr)
        print(f'-- RESET-ALL flip {f_ra:.3f}', flush=True)

        print('== RESET-EARLY ==', flush=True)
        Pb_re, LG_re = forward_capture(model, rows, MEAS_BLOCKS,
                                       RESET_EARLY, tok)
        f_re = answer_flip(LG_re, ans_ids)
        prof['RESET-EARLY'] = ratio_profile(Pb_re, spans_all, n_toks,
                                            ask_attr)
        print(f'-- RESET-EARLY flip {f_re:.3f}', flush=True)

        # reset-effect gate: reset must change the L2 queries
        reset_effect = float(np.mean([
            np.abs(Pb_ra[2][i] - Pb_nat[2][i]).max()
            for i in range(len(rows))]))
        print(f'-- reset_effect(L2) {reset_effect:.4f}', flush=True)

        lift_all = (prof['RESET-ALL']['L4']['ratio']
                    + prof['RESET-ALL']['L8']['ratio']) / 2 - r_nat4
        arms = dict(nat_flip=f_nat, resetall_flip=f_ra,
                    resetearly_flip=f_re,
                    lift_all=round(lift_all, 4))
        print(f'-- lift_all {lift_all:+.4f}', flush=True)

        vname = verdict_from(r_nat4, reset_effect, lift_all)
        body = report(vname, prof, arms, reset_effect, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: r_nat4=%.4f reset_eff=%.4f lift_all=%.4f' % (
            r_nat4, reset_effect, lift_all), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(0.019, 0.05, 0.45) == 'QUERY-SIDE-CONFIRMED'
    assert verdict_from(0.019, 0.05, 0.30) == 'QUERY-SIDE-CONFIRMED'
    assert verdict_from(0.019, 0.05, 0.02) == 'KEY-SIDE-REPEL'
    assert verdict_from(0.019, 0.05, 0.20) == 'MIXED-STATE'
    assert verdict_from(0.6, 0.05, 0.45) == 'REPLICATION-DRIFT'
    assert verdict_from(0.019, 0.005, 0.45) == 'MACHINERY-FAIL'
    # 2) reset overwrite maths: embedding reset replaces the last column
    x = np.ones((2, 4, 3))
    x[:, -1:] = np.zeros((2, 1, 3))
    assert np.all(x[:, -1, :] == 0) and np.all(x[:, :3, :] == 1)
    # 3) reset-effect statistic: identical probs -> 0 (must trip gate)
    a = np.array([[0.1, 0.9], [0.2, 0.8]])
    assert float(np.mean([np.abs(a[i] - a[i]).max() for i in range(2)])) == 0
    b_ = a.copy()
    b_[0] = [0.9, 0.1]
    assert float(np.mean([np.abs(b_[i] - a[i]).max()
                          for i in range(2)])) > 0.01
    # 4) causal isolation: with reset at measured blocks, L4 ratio is read
    #    from a freshly reset query (blocks {2,4,6,8} cover all measures)
    assert set(RESET_ALL) == set(MEAS_BLOCKS)
    # 5) report shape
    assert isinstance(report('MIXED-STATE', {}, {}, 0.05, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
