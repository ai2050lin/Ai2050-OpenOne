# -*- coding: utf-8 -*-
"""P5b (Phase 3901): suppression head ablation redesign -- amplitude-matched
random control and K dose pairs at K=6/16/32.

Fixes P5ai (3897): mean-replacement is non-specific (natural output ~0 ->
zeroing is a no-op while mean-replacement injects a large perturbation).
Arms per K: ZERO-K (P5z protocol), AMPRAND-K (per-row norm-matched random
direction -- content destroyed, energy kept), RAND-K (machine control).
Metrics: asked-ratio lift at L4/L8 (P5O.asked_ratio) + answer flip.

Prereg: P5B_KABLATION_REDESIGN_PREREG_v1.md (gates frozen).
Verdicts: HEADS-PARTIAL / CONTENT-SENSITIVE / DIFFUSE-CONTENT-CONFIRMED /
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
import unaided_colour_p5z_glm9_suppresshead as P5Z  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/p5b_kablation_redesign'
SEED = 39011
N_BLOCKS = 40
HEAD_DIM = P5Z.HEAD_DIM
N_HEADS = P5Z.N_HEADS
BLOCKS_E = P5Z.BLOCKS_E
K_SET = (6, 16, 32)
LIFT_GATE = 0.10
REPL_GATE = 0.5


def verdict_from(r_nat4, lifts_zero, lifts_rand, lifts_ctrl):
    if r_nat4 >= REPL_GATE:
        return 'REPLICATION-DRIFT'
    if lifts_ctrl[6] >= LIFT_GATE:
        return 'MACHINERY-FAIL'
    if max(lifts_zero.values()) >= LIFT_GATE:
        return 'HEADS-PARTIAL'
    if max(lifts_rand.values()) >= LIFT_GATE:
        return 'CONTENT-SENSITIVE'
    return 'DIFFUSE-CONTENT-CONFIRMED'


def report(vname, prof, arms, ranking, smoke):
    msgs = {
        'HEADS-PARTIAL':
            ('HEADS-PARTIAL（E2）：更大 K（16/32）下 ZERO 臂 lift 过门——'
             '头级载体在更粗粒度上显现，报告首个过门 K 与头集；'
             '与 K=6 无效应合并解读：抑制头组存在但单 K=6 不足以移除。'),
        'CONTENT-SENSITIVE':
            ('CONTENT-SENSITIVE（E2）：ZERO 全部≈0 而 AMPRAND 过门——'
             '置零被下游吸收但同能量内容破坏不被吸收：头输出内容承载'
             '抑制而幅度不承载（方向信息敏感）。'),
        'DIFFUSE-CONTENT-CONFIRMED':
            ('DIFFUSE-CONTENT-CONFIRMED（E2）：K=6/16/32 全部 ZERO 与 '
             'AMPRAND 臂 lift 均 <0.10，RAND 对照干净——抑制在头输出'
             '粒度分布化，上界推至全体头数且含内容破坏口径；'
             'P5ai 的「no-op 混淆」被幅度匹配对照排除。'),
        'REPLICATION-DRIFT': ('REPLICATION-DRIFT：NAT 锚未复现——不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：RAND-K6 对照 lift≥0.10——不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3901, prereg='P5B_KABLATION_REDESIGN_PREREG_v1.md',
                profile=prof, arms=arms, ranking=ranking)


def forward_capture(model, rows, blocks, plan, tok, rng):
    """P5z forward_capture with per-head modes. plan: block -> list of
    (head, mode), mode in ('zero', 'rand'). 'rand' replaces the head's
    output slice with a per-row norm-matched random gaussian direction."""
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
                    pb = plan.get(b)
                    if pb:
                        for h, mode in pb:
                            lo, hi = h * HEAD_DIM, (h + 1) * HEAD_DIM
                            if mode == 'zero':
                                z[:, :, lo:hi] = 0
                            else:
                                zn = z[:, :, lo:hi].float().norm(
                                    dim=-1, keepdim=True)
                                rv = t.from_numpy(rng.standard_normal(
                                    (nsel, 1, HEAD_DIM))).to(
                                    device='cuda', dtype=t.float32)
                                rv = rv / rv.norm(dim=-1, keepdim=True)
                                z[:, :, lo:hi] = (rv * zn).to(z.dtype)
                    p_ = xb + layer.self_attn.o_proj(z)
                    h_ = layer.post_attention_layernorm(p_)
                    hh = model.mlp_hidden(layer, h_)
                    xb = p_ + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
    return {b: np.concatenate(v, 0) for b, v in P.items()}, \
        np.concatenate(LG, 0)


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
        rng = np.random.default_rng(SEED)
        print(f'== NAT capture on {len(rows)} rows ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, BLOCKS_E, {}, tok, rng)
        f_nat = P5Z.answer_flip(LG_nat, ans_ids)
        prof = {}
        for b in BLOCKS_E:
            r_a, m_a, _, _ = P5O.asked_ratio(Pb_nat[b], spans_all, n_toks,
                                             ask_attr)
            prof[f'L{b}'] = dict(ratio=round(r_a, 4),
                                 asked_mass=round(m_a, 4))
            print(f'-- NAT L{b}: ratio {r_a:.4f}', flush=True)
        r_nat4 = prof['L4']['ratio']

        cache = {b: P5Z.per_head_ratios(Pb_nat[b], spans_all, n_toks,
                                        ask_attr) for b in BLOCKS_E}
        score = {h: float(np.mean([cache[b][(h, 'asked')]
                                   for b in BLOCKS_E]))
                 for h in range(N_HEADS)}
        ranking = sorted(score, key=lambda h: score[h])
        print('-- ranking top10:', {h: round(score[h], 4)
                                    for h in ranking[:10]}, flush=True)

        arms, lifts_zero, lifts_rand, lifts_ctrl = {}, {}, {}, {}
        ctrl_pool = [h for h in ranking[::-1]]
        for K in K_SET:
            abl_heads = sorted(ranking[:K])
            # ctrl only at K=6 (G1); K=32 covers all heads so a disjoint
            # random set cannot exist
            ctrl_heads = None
            if K == 6:
                ctrl_heads = sorted(rng.choice(N_HEADS, K, replace=False)
                                    .tolist())
                while set(ctrl_heads) & set(abl_heads):
                    ctrl_heads = sorted(rng.choice(N_HEADS, K,
                                                   replace=False).tolist())
            plan_zero = {b: [(h, 'zero') for h in abl_heads]
                         for b in BLOCKS_E}
            plan_rand = {b: [(h, 'rand') for h in abl_heads]
                         for b in BLOCKS_E}
            plan_ctrl = ({b: [(h, 'zero') for h in ctrl_heads]
                          for b in BLOCKS_E} if ctrl_heads else {})
            out = {}
            for name, plan in (('ZERO', plan_zero), ('AMPRAND', plan_rand),
                               ('RAND', plan_ctrl)):
                if name == 'RAND' and K != 6:
                    continue                     # ctrl only at K=6 (G1)
                Pb, LG = forward_capture(model, rows, BLOCKS_E, plan, tok,
                                         rng)
                r4, _, _, _ = P5O.asked_ratio(Pb[4], spans_all, n_toks,
                                              ask_attr)
                r8, _, _, _ = P5O.asked_ratio(Pb[8], spans_all, n_toks,
                                              ask_attr)
                fl = P5Z.answer_flip(LG, ans_ids)
                lift = r4 - r_nat4
                out[f'{name}_K{K}'] = dict(lift_L4=round(lift, 4),
                                           ratio_L4=round(r4, 4),
                                           ratio_L8=round(r8, 4),
                                           flip=fl, dflip=round(fl - f_nat, 4),
                                           heads=abl_heads if name != 'RAND'
                                           else ctrl_heads)
                if name == 'ZERO':
                    lifts_zero[K] = lift
                elif name == 'AMPRAND':
                    lifts_rand[K] = lift
                else:
                    lifts_ctrl[K] = lift
                print(f'-- {name}_K{K}: lift {lift:+.4f} flip {fl:.4f}',
                      flush=True)
            arms.update(out)

        vname = verdict_from(r_nat4, lifts_zero, lifts_rand, lifts_ctrl)
        body = report(vname, prof, arms,
                      {h: round(score[h], 4) for h in ranking[:10]}, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: zero=%s randamp=%s ctrl6=%.3f r_nat4=%.4f' % (
            {k: round(v, 3) for k, v in lifts_zero.items()},
            {k: round(v, 3) for k, v in lifts_rand.items()},
            lifts_ctrl[6], r_nat4), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(0.6, {6: 0.0}, {6: 0.0}, {6: 0.0}) == \
        'REPLICATION-DRIFT'
    assert verdict_from(0.019, {6: 0.0}, {6: 0.0}, {6: 0.15}) == \
        'MACHINERY-FAIL'
    assert verdict_from(0.019, {6: 0.0, 16: 0.02, 32: 0.12},
                        {6: 0.0, 16: 0.0, 32: 0.0}, {6: 0.0}) == \
        'HEADS-PARTIAL'
    assert verdict_from(0.019, {6: 0.0, 16: 0.02, 32: 0.05},
                        {6: 0.0, 16: 0.01, 32: 0.15}, {6: 0.0}) == \
        'CONTENT-SENSITIVE'
    assert verdict_from(0.019, {6: 0.0, 16: 0.02, 32: 0.05},
                        {6: 0.0, 16: 0.01, 32: 0.05}, {6: 0.0}) == \
        'DIFFUSE-CONTENT-CONFIRMED'
    # 2) norm-matched random: energy preserved (numpy mirror of GPU op)
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4, 1, 8)) * 3.0
    zn = np.linalg.norm(z, axis=-1, keepdims=True)
    rv = rng.standard_normal((4, 1, 8))
    rv /= np.linalg.norm(rv, axis=-1, keepdims=True)
    out = rv * zn
    assert np.allclose(np.linalg.norm(out, axis=-1), zn[:, :, 0], rtol=1e-6)
    assert not np.allclose(out, z)
    # 3) report shape + arm key format
    assert isinstance(report('DIFFUSE-CONTENT-CONFIRMED', {}, {
        'ZERO_K6': dict(lift_L4=0.0, ratio_L4=0.0, ratio_L8=0.0, flip=0.0,
                        dflip=0.0, heads=[1, 2])}, {}, True), dict)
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
