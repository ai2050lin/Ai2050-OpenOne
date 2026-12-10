# -*- coding: utf-8 -*-
"""P5ai (Phase 3897): suppression head ablation at K=16/32 with
mean-replacement control.

P5z (3886) zeroed the K=6 lowest asked-ratio heads (lift~0, SUPPRESSION-
DIFFUSE) but left two confounds on record: K=6 is small, and zeroing
removes signal rather than replacing it with the natural mean. This
phase crosses K in {6,16,32} x {zero, mean-replacement} plus one
random-head mean-replacement machinery control, bounding the
granularity of head-level distributed suppression.

Mean reference: per-block per-head output-slice mean collected during
the NAT pass (global batch mean, 40x32x128).

Prereg: COLOUR_P5AI_GLM9_KABLATION_PREREG_v1.md (gates frozen).
Verdicts: DIFFUSE-ROBUST / SPARSE-GROUP-Kxx / ARTIFACT-CONFOUND /
KABLATION-MIXED / REPLICATION-DRIFT / MACHINERY-FAIL.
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

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5ai_glm9_kablation'
P5Z_REPORT = REPO / ('tests/gpt5/result/unaided_colour_p5z_glm9_suppresshead/'
                     'report.json')
N_BLOCKS = 40
HEAD_DIM = P5Z.HEAD_DIM
N_HEADS = P5Z.N_HEADS
BLOCKS_E = P5Z.BLOCKS_E
KS = (6, 16, 32)
LIFT_GATE = 0.10
RAND_GATE = 0.05
SEED = 38711


def verdict_from(g1_ok, g2_ok, lifts):
    if not g1_ok:
        return 'REPLICATION-DRIFT'
    if not g2_ok:
        return 'MACHINERY-FAIL'
    for k in KS:
        if lifts[f'ZERO-K{k}'] >= LIFT_GATE and \
                lifts[f'MEAN-K{k}'] >= LIFT_GATE:
            return 'ARTIFACT-CONFOUND'
    sparse = [k for k in KS if lifts[f'ZERO-K{k}'] >= LIFT_GATE
              and lifts[f'MEAN-K{k}'] < LIFT_GATE]
    if sparse:
        return f'SPARSE-GROUP-K{max(sparse)}'
    mx = max(lifts[f'ZERO-K{k}'] for k in KS)
    if mx < LIFT_GATE:
        return 'DIFFUSE-ROBUST'
    return 'KABLATION-MIXED'


def report(vname, prof, arms, ranking, smoke):
    msgs = {
        'DIFFUSE-ROBUST':
            ('DIFFUSE-ROBUST（E2）：K=16/32 清零与均值替换均无效应（<0.10）'
             '——头级分布化上界推至全体头；早期词类抑制不存在任何尺度的'
             '头级小集团，P5z DIFFUSE 结论在更大规模与更严对照下成立。'),
        'SPARSE-GROUP':
            ('SPARSE-GROUP（E2）：清零 K≥16 头使 ratio 回升而均值替换不升'
             '——存在更大头组的抑制小集团，且效应是「移除信号」而非清零'
             '伪影；P5z K=6 过小的硬伤坐实。'),
        'ARTIFACT-CONFOUND':
            ('ARTIFACT-CONFOUND（E2）：清零与均值替换都显著回升——效应'
            '来自「清零 vs 均值」的分布差异而非移除抑制信号，P5z 判决'
            '须重审。'),
        'KABLATION-MIXED':
            ('KABLATION-MIXED（E2）：模式间/规模间结果不一致，转细解剖。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：NAT 锚或 ZERO-K6 复现超门——判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：随机头 mean-replacement 对照超门——判决不进'
            '账本。'),
    }
    key = ('SPARSE-GROUP' if vname.startswith('SPARSE-GROUP') else vname)
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[key], smoke=smoke,
                phase=3897,
                prereg='COLOUR_P5AI_GLM9_KABLATION_PREREG_v1.md',
                profile=prof, arms=arms, ranking=ranking)


def forward_capture(model, rows, blocks, mode_by_block, tok,
                    mean_ref=None, collect=False, msum=None, mcnt=None):
    """P5z forward with extended intervention modes.

    mode_by_block: block -> ('zero', [heads]) or ('mean', [heads]).
    collect=True: accumulate global z-slice means into msum/mcnt
    (dict block -> running sum (H,D) and count)."""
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
                    if collect:
                        zsum = z.detach().float().sum(dim=0)  # (width,H*D)
                        zz = zsum.view(width, N_HEADS, HEAD_DIM).sum(dim=0)
                        msum[b] += zz.cpu().numpy()
                        mcnt[b] += nsel
                    spec = mode_by_block.get(b) if mode_by_block else None
                    if spec is not None:
                        kind, heads = spec
                        for h in heads:
                            sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
                            if kind == 'zero':
                                z[:, :, sl] = 0
                            else:
                                z[:, :, sl] = t.tensor(
                                    mean_ref[b][h], dtype=z.dtype,
                                    device=z.device)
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
        msum = {b: np.zeros((N_HEADS, HEAD_DIM)) for b in range(N_BLOCKS)}
        mcnt = {b: 0 for b in range(N_BLOCKS)}
        print('== NAT (collect means) ==', flush=True)
        Pb_nat, LG_nat = forward_capture(model, rows, BLOCKS_E, None, tok,
                                         collect=True, msum=msum,
                                         mcnt=mcnt)
        mean_ref = {b: (msum[b] / max(mcnt[b], 1)).astype(np.float32)
                    for b in range(N_BLOCKS)}
        f_nat = answer_flip(LG_nat, ans_ids)
        prof = {}
        for b in BLOCKS_E:
            r_a, m_a, _, _ = P5O.asked_ratio(Pb_nat[b], spans_all, n_toks,
                                             ask_attr)
            prof[f'L{b}'] = dict(ratio=round(r_a, 4), mass=round(m_a, 4))
            print(f'-- NAT L{b}: ratio {r_a:.3f}', flush=True)
        r_nat4 = prof['L4']['ratio']

        cache = {b: P5Z.per_head_ratios(Pb_nat[b], spans_all, n_toks,
                                        ask_attr) for b in BLOCKS_E}
        score = {h: float(np.mean([cache[b][(h, 'asked')]
                                   for b in BLOCKS_E]))
                 for h in range(N_HEADS)}
        ranking_all = sorted(score, key=lambda h: score[h])
        print('-- ranking bottom10: %s' % {h: round(score[h], 4)
                                          for h in ranking_all[:10]},
              flush=True)

        rng = np.random.default_rng(SEED)
        rand6 = sorted(rng.choice(N_HEADS, 6, replace=False).tolist())
        arms = dict(nat_flip=f_nat, nat_L4=r_nat4)
        lifts = {}

        for k in KS:
            for kind in ('zero', 'mean'):
                heads = sorted(ranking_all[:k])
                name = f'{"ZERO" if kind == "zero" else "MEAN"}-K{k}'
                mode = {b: (kind, heads) for b in BLOCKS_E}
                print(f'== {name} heads {heads[:6]}{"..." if k > 6 else ""}'
                      f' ==', flush=True)
                Pb, LG = forward_capture(model, rows, BLOCKS_E, mode, tok,
                                         mean_ref=mean_ref)
                f_k = answer_flip(LG, ans_ids)
                r4, _, _, _ = P5O.asked_ratio(Pb[4], spans_all, n_toks,
                                              ask_attr)
                r8, _, _, _ = P5O.asked_ratio(Pb[8], spans_all, n_toks,
                                              ask_attr)
                lifts[name] = round(r4 - r_nat4, 4)
                arms[name] = dict(flip=f_k, L4=round(r4, 4), L8=round(r8, 4),
                                  lift=lifts[name])
                print(f'-- {name}: lift {lifts[name]:+.4f} flip {f_k:.3f}',
                      flush=True)

        mode = {b: ('mean', rand6) for b in BLOCKS_E}
        print(f'== MEAN-RAND-K6 heads {rand6} ==', flush=True)
        Pb, LG = forward_capture(model, rows, BLOCKS_E, mode, tok,
                                 mean_ref=mean_ref)
        r4, _, _, _ = P5O.asked_ratio(Pb[4], spans_all, n_toks, ask_attr)
        arms['MEAN-RAND-K6'] = dict(lift=round(r4 - r_nat4, 4))
        print(f'-- MEAN-RAND-K6: lift {r4 - r_nat4:+.4f}', flush=True)

        # gates
        g2_ok = abs(arms['MEAN-RAND-K6']['lift']) <= RAND_GATE
        g1_ok = True
        if not smoke:
            p5z = json.loads(P5Z_REPORT.read_text(encoding='utf-8'))
            nat_z = p5z['profile']['L4']['ratio']
            if abs(r_nat4 - nat_z) > 0.02:
                g1_ok = False
                print('-- r_nat4 drift vs P5z', flush=True)
            if abs(lifts['ZERO-K6']
                   - p5z['arms']['lift_abl']) > 0.05:
                g1_ok = False
                print('-- ZERO-K6 lift drift vs P5z', flush=True)

        vname = verdict_from(g1_ok, g2_ok, lifts)
        body = report(vname, prof, arms,
                      {h: round(score[h], 4) for h in ranking_all[:10]},
                      smoke)
        body['lifts'] = lifts
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: g1=%s g2=%s lifts=%s' % (g1_ok, g2_ok, lifts),
              flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    lifts = {f'ZERO-K{k}': 0.01 for k in KS}
    lifts.update({f'MEAN-K{k}': 0.01 for k in KS})
    # 1) all quiet -> DIFFUSE-ROBUST
    assert verdict_from(True, True, lifts) == 'DIFFUSE-ROBUST'
    # 2) sparse group: zero up, mean quiet
    l2 = dict(lifts, **{'ZERO-K16': 0.15, 'ZERO-K32': 0.2,
                        'MEAN-K16': 0.02, 'MEAN-K32': 0.03})
    assert verdict_from(True, True, l2) == 'SPARSE-GROUP-K32'
    # 3) artifact: both up at some K
    l3 = dict(lifts, **{'ZERO-K16': 0.15, 'MEAN-K16': 0.12})
    assert verdict_from(True, True, l3) == 'ARTIFACT-CONFOUND'
    # 4) mixed: zero up at K32 but mean between gate and confound? (not
    #    possible by construction) -> use zero<gate, mean>=gate impossible
    #    in tree; check priority ordering
    l4 = dict(lifts, **{'ZERO-K32': 0.15, 'MEAN-K32': 0.05,
                        'ZERO-K16': 0.12, 'MEAN-K16': 0.11})
    assert verdict_from(True, True, l4) == 'ARTIFACT-CONFOUND'
    # 5) gates
    assert verdict_from(False, True, lifts) == 'REPLICATION-DRIFT'
    assert verdict_from(True, False, lifts) == 'MACHINERY-FAIL'
    # 6) mean slice replacement semantics (numpy stand-in)
    z = np.ones((2, 5, N_HEADS * HEAD_DIM))
    h, mu = 3, 0.5
    z[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = mu
    assert abs(z[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM].mean() - mu) < 1e-12
    assert z[:, :, :h * HEAD_DIM].all()
    # 7) report shape
    assert isinstance(report('DIFFUSE-ROBUST', {}, {}, {}, True), dict)
    assert isinstance(report('SPARSE-GROUP-K32', {}, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
