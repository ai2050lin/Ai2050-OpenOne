# -*- coding: utf-8 -*-
"""P5z (Phase 3886): suppression head localization at L2-L8.

E1: per-head asked/unasked ratio under the P5o leave-span-out kernel
(applied per head); rank heads by pooled suppression score.
E2: ablate the 6 lowest-score heads (zero attention output slice at
blocks 2/4/6/8), re-measure asked ratio (head-mean, P5o.asked_ratio) and
answer flip; 6 random heads as control.

Prereg: COLOUR_P5Z_GLM9_SUPPRESSHEAD_PREREG_v1.md (gates frozen).
Verdicts: SUPPRESSION-HEADS-LOCALIZED / SUPPRESSION-BEHAVIOUR-COUPLED /
SUPPRESSION-DIFFUSE / REPLICATION-DRIFT / MACHINERY-FAIL.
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

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5z_glm9_suppresshead'
SEED = 38711
N_BLOCKS = 40
HEAD_DIM = 128
N_HEADS = 32
BLOCKS_E = (2, 4, 6, 8)
K_ABL = 6
LIFT_GATE = 0.10
FLIP_TOL = 0.05
REPL_GATE = 0.5
VAL_KEY = P5O.VAL_KEY


def verdict_from(r_nat4, lift_abl, lift_ctrl, dflip):
    if r_nat4 >= REPL_GATE:
        return 'REPLICATION-DRIFT'
    if lift_ctrl >= LIFT_GATE:
        return 'MACHINERY-FAIL'
    if lift_abl >= LIFT_GATE and abs(dflip) <= FLIP_TOL:
        return 'SUPPRESSION-HEADS-LOCALIZED'
    if lift_abl >= LIFT_GATE:
        return 'SUPPRESSION-BEHAVIOUR-COUPLED'
    return 'SUPPRESSION-DIFFUSE'


def report(vname, prof, arms, ranking, smoke):
    msgs = {
        'SUPPRESSION-HEADS-LOCALIZED':
            ('SUPPRESSION-HEADS-LOCALIZED（E2）：清零 6 个低 ratio 头使 asked '
             'ratio 显著回升（lift≥0.10）且答案行为不受影响——早期词类抑制由'
             '小头组承载，与答案通道在该深度解耦。'),
        'SUPPRESSION-BEHAVIOUR-COUPLED':
            ('SUPPRESSION-BEHAVIOUR-COUPLED（E2）：抑制头清零既回升抑制又'
             '改变答案行为——早期抑制与答案通道耦合，头组同时参与读出。'),
        'SUPPRESSION-DIFFUSE':
            ('SUPPRESSION-DIFFUSE（E2）：6 头清零不足以回升——抑制分布化，'
             '需更大规模或跨块组合消融。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：自然 asked ratio_L4≥0.5，P5o 锚未复现——'
             '判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：随机头对照 lift≥0.10——机器缺陷（含头切片布局'
             '错误可能），判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3886, prereg='COLOUR_P5Z_GLM9_SUPPRESSHEAD_PREREG_v1.md',
                profile=prof, arms=arms, ranking=ranking)


# ---------- E1: per-head leave-span-out ratios ----------

def per_head_ratios(Pb, spans_all, n_toks, ask_attr):
    """Per head: asked + unasked ratios under leave-span-out kernel."""
    n, heads, width = Pb.shape
    rows_vh = []          # per row: (nv, excl, ds_asked, ds_unasked, V (heads,nv))
    for i in range(n):
        nv = int(n_toks[i])
        off = width - nv
        V = Pb[i][:, off:].astype(np.float64)   # (heads, nv)
        allsp = set()
        for nm, toks in spans_all[i].items():
            allsp |= set(toks)
        excl = {nv - 1 - p for p in allsp}
        ds_a = [nv - 1 - p
                for p in sorted(set(spans_all[i][VAL_KEY[ask_attr[i]]]))]
        okeys = tuple(k for k in ('ground_color', 'ground_size',
                                  'ground_texture')
                      if k != VAL_KEY[ask_attr[i]])
        usp = sorted(set(sum([spans_all[i][k] for k in okeys], [])))
        ds_u = [nv - 1 - p for p in usp]
        rows_vh.append((V, nv, excl, ds_a, ds_u))

    out = {}
    for h in range(heads):
        ds_pool, m_pool = [], []
        for V, nv, excl, _, _ in rows_vh:
            v = V[h][::-1]                      # v[0] = query token itself
            for d in range(nv):
                if d not in excl:
                    ds_pool.append(d)
                    m_pool.append(v[d])
        ds_pool = np.array(ds_pool)
        m_pool = np.array(m_pool)

        def kern(d, win=2):
            sel = np.abs(ds_pool - d) <= win
            if not sel.any() and win < 6:
                return kern(d, win + 2)
            return float(m_pool[sel].mean()) if sel.any() else np.nan

        for kind, key in (('asked', 3), ('unasked', 4)):
            obs, pred = [], []
            for V, nv, _, ds_a, ds_u in rows_vh:
                ds = (ds_a, ds_u)[key - 3]
                if not ds:
                    continue
                v = V[h][::-1]
                o = float(v[ds].mean())
                pr = float(np.mean([kern(d) for d in ds]))
                obs.append(o)
                pred.append(pr)
            obs, pred = np.array(obs), np.array(pred)
            ok = np.isfinite(obs) & np.isfinite(pred) & (pred > 1e-12)
            out[(h, kind)] = float(np.median(obs[ok] / pred[ok])) \
                if ok.any() else np.nan
    return out


# ---------- capture/ablation forward ----------

def forward_capture(model, rows, blocks, zero_by_block, tok):
    """Full forward; per-block answer-row attention probs (manual GQA
    scores, P5C-identical masking) + final logits. zero_by_block maps
    block -> iterable of head ids whose output slice is zeroed."""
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
                    zb = zero_by_block.get(b)
                    if zb:
                        for h in zb:
                            z[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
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
        print(f'== NAT capture blocks {BLOCKS_E} on {len(rows)} rows ==',
              flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, BLOCKS_E, {}, tok)
        f_nat = answer_flip(LG_nat, ans_ids)
        prof = {}
        for b in BLOCKS_E:
            r_a, m_a, r_q, m_q = P5O.asked_ratio(
                Pb_nat[b], spans_all, n_toks, ask_attr)
            prof[f'L{b}'] = dict(ratio=round(r_a, 4), asked_mass=round(m_a, 4),
                                 q_ratio=None if r_q is None else round(r_q, 4))
            print(f'-- NAT L{b}: ratio {r_a:.3f} mass {m_a:.4f}', flush=True)
        r_nat4 = prof['L4']['ratio']

        # E1 ranking from L4 capture (deepest suppression block)
        # pooled score over blocks: compute once per block, cache
        cache = {b: per_head_ratios(Pb_nat[b], spans_all, n_toks, ask_attr)
                 for b in BLOCKS_E}
        score = {h: float(np.mean([cache[b][(h, 'asked')]
                                   for b in BLOCKS_E]))
                 for h in range(N_HEADS)}
        ranking = sorted(score, key=lambda h: score[h])[:10]
        top10 = {h: round(score[h], 4) for h in ranking}
        print(f'-- ranking top10 asked-ratio: {top10}', flush=True)

        abl_heads = sorted(ranking[:K_ABL])
        rng = np.random.default_rng(SEED)
        ctrl_heads = sorted(rng.choice(N_HEADS, K_ABL, replace=False)
                            .tolist())
        while set(ctrl_heads) & set(abl_heads):
            ctrl_heads = sorted(rng.choice(N_HEADS, K_ABL,
                                           replace=False).tolist())
        z_abl = {b: abl_heads for b in BLOCKS_E}
        z_ctrl = {b: ctrl_heads for b in BLOCKS_E}

        print(f'== ABL heads {abl_heads} ==', flush=True)
        Pb_abl, LG_abl = forward_capture(model, rows, BLOCKS_E, z_abl, tok)
        print(f'== CTRL heads {ctrl_heads} ==', flush=True)
        Pb_ctrl, LG_ctrl = forward_capture(model, rows, BLOCKS_E, z_ctrl, tok)

        f_abl = answer_flip(LG_abl, ans_ids)
        f_ctrl = answer_flip(LG_ctrl, ans_ids)
        r_abl4, _, _, _ = P5O.asked_ratio(Pb_abl[4], spans_all, n_toks,
                                          ask_attr)
        r_ctrl4, _, _, _ = P5O.asked_ratio(Pb_ctrl[4], spans_all, n_toks,
                                           ask_attr)
        r_abl8, _, _, _ = P5O.asked_ratio(Pb_abl[8], spans_all, n_toks,
                                          ask_attr)
        r_nat8 = prof['L8']['ratio']
        lift_abl = r_abl4 - r_nat4
        lift_ctrl = r_ctrl4 - r_nat4
        dflip = f_abl - f_nat
        arms = dict(nat_flip=f_nat, abl_flip=f_abl, ctrl_flip=f_ctrl,
                    nat_L4=r_nat4, abl_L4=round(r_abl4, 4),
                    ctrl_L4=round(r_ctrl4, 4), nat_L8=prof['L8']['ratio'],
                    abl_L8=round(r_abl8, 4),
                    lift_abl=round(lift_abl, 4),
                    lift_ctrl=round(lift_ctrl, 4),
                    dflip=round(dflip, 4))
        print(f'-- ABL lift {lift_abl:+.3f} dflip {dflip:+.3f} | '
              f'CTRL lift {lift_ctrl:+.3f}', flush=True)

        vname = verdict_from(r_nat4, lift_abl, lift_ctrl, dflip)
        body = report(vname, prof, arms, top10, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: lift_abl={lift_abl:.3f} lift_ctrl={lift_ctrl:.3f} '
              f'dflip={dflip:.3f} r_nat4={r_nat4:.3f}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    rng = np.random.default_rng(0)
    # 1) synthetic per-head ranking: head 1 suppresses asked span
    n, heads, nv = 10, 4, 40
    Pb = np.full((n, heads, nv), 0.02)
    spans = []
    n_toks, attrs = [], []
    for i in range(n):
        Pb[i, :, 2:6] += 0.10                  # remote bump (near query end)
        Pb[i, 1, 30] = 1e-6                    # head1: asked token dead
        Pb[i] /= Pb[i].sum(-1, keepdims=True)
        spans.append({'ground_color': [30], 'ground_size': [20],
                      'ground_texture': [10], 'attr_name': [36]})
        n_toks.append(nv)
        attrs.append('color')
    ph = per_head_ratios(Pb, spans, n_toks, attrs)
    assert ph[(1, 'asked')] < ph[(0, 'asked')], ph
    assert ph[(1, 'unasked')] >= ph[(1, 'asked')] - 0.05
    # 2) head-mean replication via P5O.asked_ratio on same data:
    #    1 of 4 heads suppressed -> head-mean ratio ~ 0.75
    r, m, _, _ = P5O.asked_ratio(Pb, spans, n_toks, attrs)
    assert 0.3 < r < 0.95, r
    # 3) zero slice maths (numpy stand-in for torch slice semantics)
    z = np.ones((2, 5, N_HEADS * HEAD_DIM))
    h = 7
    z[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
    assert z[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM].sum() == 0
    assert z[:, :, :h * HEAD_DIM].all() and \
        z[:, :, (h + 1) * HEAD_DIM:].all()
    # 4) verdict tree
    assert verdict_from(0.02, 0.25, 0.01, 0.0) == \
        'SUPPRESSION-HEADS-LOCALIZED'
    assert verdict_from(0.02, 0.25, 0.01, 0.2) == \
        'SUPPRESSION-BEHAVIOUR-COUPLED'
    assert verdict_from(0.02, 0.03, 0.01, 0.0) == 'SUPPRESSION-DIFFUSE'
    assert verdict_from(0.6, 0.25, 0.01, 0.0) == 'REPLICATION-DRIFT'
    assert verdict_from(0.02, 0.25, 0.2, 0.0) == 'MACHINERY-FAIL'
    # 5) report shape
    assert isinstance(report('SUPPRESSION-DIFFUSE', {}, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
