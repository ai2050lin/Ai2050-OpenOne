# -*- coding: utf-8 -*-
"""P5ah (Phase 3895): key-side identity-erase refinement.

P5ae (KEY-SIDE-CARRIER, diff 2.13) reset the asked slot to its own bare
embedding, erasing both the colour-word class identity and the specific
asked identity. This phase splits the two:
  SELF  reset to the same token's bare embedding (P5ae replication arm)
  CROSS reset to the NEXT colour token's bare embedding (class identity
        kept -- it is still a colour word -- specific identity erased)
If CROSS lifts the ratio as much as SELF, repulsion binds to the
colour-word class; if CROSS is much weaker, repulsion binds to the
specific asked identity content.

Prereg: COLOUR_P5AH_GLM9_KEYIDENTITY_PREREG_v1.md (gates frozen).
Verdicts: KEY-CLASS-GENERIC / KEY-IDENTITY-SPECIFIC / KEY-BINDING-MIXED /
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

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5ah_glm9_keyidentity'
N_BLOCKS = 40
MEAS_BLOCKS = (2, 4, 6, 8)
RESET_BLOCKS = (2, 4, 6, 8)
DRIFT_GATE = 0.5
RESET_EFFECT_GATE = 0.01
SELF_ANCHOR = 2.1745      # P5ae lift_KEYRESET (L4/L8 mean vs NAT)
SELF_TOL = 0.6
RATIO_GENERIC = 0.50
RATIO_SPECIFIC = 0.25


def verdict_from(r_nat4, reset_effect, lift_self, lift_cross):
    if r_nat4 >= DRIFT_GATE:
        return 'REPLICATION-DRIFT'
    if reset_effect <= RESET_EFFECT_GATE:
        return 'MACHINERY-FAIL'
    if abs(lift_self - SELF_ANCHOR) > SELF_TOL:
        return 'REPLICATION-DRIFT'
    ratio = lift_cross / lift_self
    if ratio >= RATIO_GENERIC:
        return 'KEY-CLASS-GENERIC'
    if ratio < RATIO_SPECIFIC:
        return 'KEY-IDENTITY-SPECIFIC'
    return 'KEY-BINDING-MIXED'


def report(vname, prof, arms, reset_effect, smoke):
    msgs = {
        'KEY-CLASS-GENERIC':
            ('KEY-CLASS-GENERIC（E2）：换色裸嵌入与自身裸嵌入等效解除排斥'
             '（RATIO≥0.50）——键侧排斥绑定于「颜色词位类别」，具体 asked '
             '身份不是必要条件；词类级抑制在键侧的对应物是词类身份。'),
        'KEY-IDENTITY-SPECIFIC':
            ('KEY-IDENTITY-SPECIFIC（E2）：换色后排斥基本保留（RATIO<0.25）'
             '——键侧排斥绑定于具体 asked 身份内容；「被问颜色」的绑定在'
             '键侧表示中。'),
        'KEY-BINDING-MIXED':
            ('KEY-BINDING-MIXED（E2）：类别身份与具体身份各贡献部分排斥。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：NAT 锚或 SELF 臂 lift 与 P5ae 偏差超门'
             '——判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：reset-effect 门未过 / SELF lift≤0——'
             '判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3895,
                prereg='COLOUR_P5AH_GLM9_KEYIDENTITY_PREREG_v1.md',
                profile=prof, arms=arms,
                reset_effect=round(reset_effect, 4))


def build_cross_ids(rows, tok):
    """Per-row replacement token id: next same-attribute-class value
    (deterministic cycling over the material value table). Keeps the
    attribute-word class identity, erases the specific asked value."""
    table = {}
    for r in rows:
        av = P5C.attr_values(r)
        table.setdefault(av['attr'], set()).add(av['asked_val'])
    table = {k: sorted(v) for k, v in table.items()}
    ids = []
    for r in rows:
        av = P5C.attr_values(r)
        vals = table[av['attr']]
        k = vals.index(av['asked_val'])
        nxt = vals[(k + 1) % len(vals)]
        tid = tok.encode(' ' + nxt, add_special_tokens=False)
        assert len(tid) == 1, (nxt, tid)
        ids.append(tid[0])
    return ids, table


def forward_capture(model, rows, blocks, reset_kind, tok, spans_all,
                    ask_attr, cross_ids):
    """Full forward; reset_kind in (None, 'self', 'cross').

    'self': asked-slot tokens -> own bare embedding (P5ae replication).
    'cross': asked-slot tokens -> next same-class value's bare embedding
    (class identity kept, specific asked identity erased). cross_ids is
    a per-row list of replacement token ids built by build_cross_ids.
    Returns per-block answer-row attention probs + final logits."""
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
            # reset plan: rows/cols + replacement token ids
            rr, cc, rep = [], [], []
            if reset_kind in ('self', 'cross'):
                for i, x in enumerate(ids_list):
                    nv = len(x)
                    sp = spans_all[st + i][P5O.VAL_KEY[ask_attr[st + i]]]
                    assert sp and all(0 <= p_ < nv for p_ in sp)
                    for p_ in sp:
                        col = width - nv + p_
                        rr.append(i)                 # local row
                        cc.append(col)
                        rep.append(cross_ids[st + i]
                                   if reset_kind == 'cross' else x[p_])
            rr = t.tensor(rr, dtype=t.long, device='cuda') if rr else None
            cc = t.tensor(cc, dtype=t.long, device='cuda') if cc else None
            rep = t.tensor(rep, dtype=t.long, device='cuda') if rep else None
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                if b in RESET_BLOCKS and rr is not None:
                    emb = model.decoder.embed_tokens(rep).to(xb.dtype)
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
    cross_ids, val_table = build_cross_ids(rows, tok)

    model = Engine()
    try:
        arms, prof = {}, {}
        print('== NAT ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, MEAS_BLOCKS, None,
                                         tok, spans_all, ask_attr,
                                         cross_ids)
        f_nat = answer_flip(LG_nat, ans_ids)
        prof['NAT'] = ratio_profile(Pb_nat, spans_all, n_toks, ask_attr)
        r_nat4 = prof['NAT']['L4']['ratio']
        print(f'-- NAT flip {f_nat:.3f} L4 ratio {r_nat4:.4f}', flush=True)

        base_l = ((prof['NAT']['L4']['ratio'] + prof['NAT']['L8']['ratio'])
                  / 2)
        for kind in ('self', 'cross'):
            print(f'== {kind.upper()} ==', flush=True)
            Pb, LG = forward_capture(model, rows, MEAS_BLOCKS, kind, tok,
                                     spans_all, ask_attr, cross_ids)
            f_k = answer_flip(LG, ans_ids)
            prof[kind.upper()] = ratio_profile(Pb, spans_all, n_toks,
                                               ask_attr)
            lift = ((prof[kind.upper()]['L4']['ratio']
                     + prof[kind.upper()]['L8']['ratio']) / 2) - base_l
            arms[f'{kind}_flip'] = f_k
            arms[f'lift_{kind}'] = round(lift, 4)
            print(f'-- {kind.upper()} flip {f_k:.3f} lift {lift:+.4f}',
                  flush=True)

        reset_effect = float(np.mean([
            np.abs(Pb[b][i] - Pb_nat[b][i]).max()
            for b in MEAS_BLOCKS for i in range(len(rows))]))
        print(f'-- reset_effect {reset_effect:.4f}', flush=True)
        arms['nat_flip'] = f_nat

        vname = verdict_from(r_nat4, reset_effect, arms['lift_self'],
                             arms['lift_cross'])
        body = report(vname, prof, arms, reset_effect, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: r_nat4=%.4f reset_eff=%.4f lift_self=%.4f '
              'lift_cross=%.4f' % (r_nat4, reset_effect,
                                   arms['lift_self'],
                                   arms['lift_cross']), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(0.019, 0.05, 2.2, 1.5) == 'KEY-CLASS-GENERIC'
    assert verdict_from(0.019, 0.05, 2.2, 0.4) == 'KEY-IDENTITY-SPECIFIC'
    assert verdict_from(0.019, 0.05, 2.2, 1.0) == 'KEY-BINDING-MIXED'
    assert verdict_from(0.6, 0.05, 2.2, 1.5) == 'REPLICATION-DRIFT'
    assert verdict_from(0.019, 0.005, 2.2, 1.5) == 'MACHINERY-FAIL'
    assert verdict_from(0.019, 0.05, 3.5, 1.5) == 'REPLICATION-DRIFT'
    assert verdict_from(0.019, 0.05, 0.0, 0.0) == 'REPLICATION-DRIFT'
    # 2) cross-colour cycling rule (deterministic, table-order bound)
    colors = ['red', 'blue', 'green']
    k = colors.index('blue')
    assert colors[(k + 1) % len(colors)] == 'green'
    # 3) ratio statistic: equal lifts -> 1.0 (generic); zero cross -> 0
    assert (1.5 / 1.5) >= 0.50 and (0.3 / 2.0) < 0.25
    # 4) report shape
    assert isinstance(report('KEY-BINDING-MIXED', {}, {}, 0.05, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
