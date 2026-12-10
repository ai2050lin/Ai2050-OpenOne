# -*- coding: utf-8 -*-
"""P5ad (Phase 3890): sample-level anatomy of the L31->L32 step.

P5ac found flip L31 0.395 -> L32 0.845 (ONSET-STEP) on the P5q arm-A
two-object retrieval material. This phase records per-sample flip at
L31 and L32, builds the 2x2 transition matrix, and distinguishes
  H-SYNC    same samples flip in both windows (agree high, n01~n10)
  H-SUBSET  L31-flipped subset persists, new samples join at L32
            (n10 ~ 0, n01 carries the jump)
Protocol bit-identical to P5ac: gen_twoobj seed 38681, per-window
source capture, colour-space projected displacement, run_patch_at 1.0.

Prereg: COLOUR_P5AD_GLM9_STEPANATOMY_PREREG_v1.md (gates frozen;
v2 amendment before launch: original H-SYNC verdict was jointly
unsatisfiable with the anchor gates -- a 0.45 jump forces
n01-n10=90, capping agree at 0.55 < 0.80; and n01 >= (f32-f31)*N
holds identically, making STEP-MIXED unreachable. Verdict structure
replaced by withdrawal-rate dichotomy CHURN vs SUBSET-EXPANSION).
Verdicts: STEP-SUBSET-EXPANSION / STEP-CHURN /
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

import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (gen_twoobj, colour_floor)
import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402  (COLORS)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, flip_rate, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5ad_glm9_stepanatomy'
SEED = 38681
N = 200
SMOKE_N = 24
N_BLOCKS = 40
WINDOWS = (31, 32)
ANCHOR31 = 0.395
ANCHOR32 = 0.845
ANCHOR_TOL = 0.15
FLOOR_GATE = 0.8
CHURN_GATE = 0.30        # n10 > 0.30 * n11 -> churn
RESTORE_GATE = 0.15      # flip spread for margin-dense readout (unused gate)


def verdict_from(floor_acc, f31, f32, f31v, f32v):
    if floor_acc < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if abs(f32 - ANCHOR32) > ANCHOR_TOL or abs(f31 - ANCHOR31) > ANCHOR_TOL:
        return 'REPLICATION-DRIFT'
    a = np.asarray(f31v, dtype=bool)
    b = np.asarray(f32v, dtype=bool)
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    # withdrawal rate: how much of the L31-flipped set retreats at L32
    if n10 > 0.30 * max(n11, 1):
        return 'STEP-CHURN'
    return 'STEP-SUBSET-EXPANSION'


def report(vname, prof, trans, floor, sanity, smoke):
    msgs = {
        'STEP-SUBSET-EXPANSION':
            ('STEP-SUBSET-EXPANSION（E2）：L31 已翻子集在 L32 基本保持'
             '（回撤率低）、新子集加入——开启以子集扩张推进；宏观 STEP 是'
             '微观样本异质开启的统计投影。'),
        'STEP-CHURN':
            ('STEP-CHURN（E2）：L31 已翻样本在 L32 大量回撤——L31 flip '
             '含大量假阳性/边界摆动，真实开启窗比 P5ac 宏观测量更陡。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：L31/L32 锚未复现——判决不进账本。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK：floor<0.8——判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3890,
                prereg='COLOUR_P5AD_GLM9_STEPANATOMY_PREREG_v1.md',
                floor=floor, capture=sanity, profile=prof, transition=trans)


def lens_colour(Hw, cids, ci_idx, model):
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(Hw)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, cids]
    return lg


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    windows = WINDOWS
    rows_o, rows_s, pairs = P5H.gen_twoobj(n, seed=SEED)
    model = Engine()
    try:
        tok = model.tok
        p_orig = [r['prompt'] for r in rows_o]
        p_src = [r['prompt'] for r in rows_s]
        ci_idx = [P5C.COLORS.index(r['ci']) for r in rows_o]
        cj_idx = [P5C.COLORS.index(pd['cj']) for pd in pairs]
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in P5C.COLORS])

        print('== Pass A: natural capture ==', flush=True)
        Hw = {w: [] for w in windows}
        with model.t.no_grad():
            for st in range(0, len(p_orig), BATCH):
                xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
                for b in range(N_BLOCKS):
                    xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                    if b in windows:
                        Hw[b].append(xb[:, -1].float().cpu().numpy())
        Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}

        sanity = {}
        for w, H in Hw.items():
            sd = float(np.std(H, axis=0).max())
            nm = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(sd, 4), norm=round(nm, 2))
            assert sd > 0 and nm > 5, (w, sd, nm)

        floor = P5H.colour_floor(model, rows_o, tok)
        print(f'floor: {floor}', flush=True)
        f_acc = floor['acc'] if isinstance(floor, dict) else float(floor)

        per_flip, per_marg, prof = {}, {}, {}
        for w in windows:
            Hout_src = P5F.forward_src_last(model, p_src, w)
            V = colour_space(Hw[w], ci_idx, classes=sorted(set(ci_idx)))
            d_all = [Hout_src[pd['si']] - Hw[w][pd['i']] for pd in pairs]
            cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                                 max(np.linalg.norm(d), 1e-12)
                                 for d in d_all]))
            D = [V @ (V.T @ d) for d in d_all]
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            fls = [flip_rate(LG[row, cids], ci_idx[row], cj_idx[row])
                   for row in range(len(pairs))]
            lgs = lens_colour(Hw[w], cids, ci_idx, model)
            mgs = [float(lgs[row, ci_idx[row]] - lgs[row, cj_idx[row]])
                   for row in range(len(pairs))]
            per_flip[str(w)] = [int(x) for x in fls]
            per_marg[str(w)] = [round(x, 4) for x in mgs]
            prof[str(w)] = dict(flip=round(float(np.mean(fls)), 6),
                                cap=round(cap, 4),
                                margin_med=round(float(np.median(mgs)), 4))
            print(f'-- L{w}: flip {prof[str(w)]["flip"]:.3f} '
                  f'cap {cap:.3f} margin {prof[str(w)]["margin_med"]:.3f}',
                  flush=True)

        f31v, f32v = per_flip['31'], per_flip['32']
        a = np.asarray(f31v, dtype=bool)
        b = np.asarray(f32v, dtype=bool)
        trans = dict(
            n00=int(np.sum(~a & ~b)), n01=int(np.sum(~a & b)),
            n10=int(np.sum(a & ~b)), n11=int(np.sum(a & b)),
            withdraw_rate=round(float(np.sum(a & ~b)) /
                                max(float(np.sum(a & b)), 1.0), 4))
        print(f'-- transition {trans}', flush=True)

        vname = verdict_from(f_acc, prof['31']['flip'], prof['32']['flip'],
                             f31v, f32v)
        body = report(vname, prof, trans, floor, sanity, smoke)
        body['per_sample_flip'] = per_flip
        body['per_sample_margin'] = per_marg
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: f31=%.3f f32=%.3f withdraw=%.3f n01=%d n10=%d' % (
            prof['31']['flip'], prof['32']['flip'], trans['withdraw_rate'],
            trans['n01'], trans['n10']), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) subset expansion: 79 persist, 90 join, none withdraw
    f31v = [1] * 79 + [0] * 121
    f32v = [1] * 169 + [0] * 31
    assert verdict_from(1.0, 0.395, 0.845, f31v, f32v) \
        == 'STEP-SUBSET-EXPANSION'
    # 2) churn: most of the L31-flipped set retreats
    #    n11=30, n10=60 -> withdraw 2.0 > 0.30; f31=0.45, f32=0.70
    f31v = [1] * 90 + [0] * 110
    f32v = [1] * 30 + [0] * 60 + [1] * 110
    assert verdict_from(1.0, 0.45, 0.70, f31v, f32v) == 'STEP-CHURN'
    # 3) gates
    assert verdict_from(0.5, 0.4, 0.8, f31v, f32v) == 'MATERIAL-WEAK'
    assert verdict_from(1.0, 0.10, 0.845, f31v, f32v) == 'REPLICATION-DRIFT'
    assert verdict_from(1.0, 0.395, 0.10, f31v, f32v) == 'REPLICATION-DRIFT'
    # 4) boundary withdraw rate exactly at gate: n10=0.30*n11 passes subset
    f31v = [1] * 80 + [0] * 120
    f32v = [1] * 56 + [0] * 24 + [1] * 120   # n11=56, n10=24 = 0.4286
    assert verdict_from(1.0, 0.40, 0.88, f31v, f32v) == 'STEP-CHURN'
    f31v = [1] * 80 + [0] * 120
    f32v = [1] * 62 + [0] * 18 + [1] * 120   # n11=62, n10=18 = 0.29
    assert verdict_from(1.0, 0.40, 0.90, f31v, f32v) \
        == 'STEP-SUBSET-EXPANSION'
    # 5) transition matrix arithmetic
    a = np.asarray([1, 0, 1, 0], dtype=bool)
    b = np.asarray([1, 1, 0, 0], dtype=bool)
    assert int(np.sum(~a & b)) == 1 and int(np.sum(a & ~b)) == 1
    # 6) report shape
    assert isinstance(report('STEP-CHURN', {}, {}, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
