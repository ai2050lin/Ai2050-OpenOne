# -*- coding: utf-8 -*-
"""P5ab (Phase 3888): margin-direction injection on few-shot addition.

P5y showed lens margin (lg[ci]-lg[cj]) rises from L28 before the L36
flip peak. This phase injects the wrong-answer readout direction
u_cj into the answer-position residual state after block 29 (early,
margin just turned positive) vs after block 39 (persistence anchor:
no downstream computation remains). If the downstream computation
propagates the reversed margin -> MARGIN-COMMITTED; if it re-derives
ci and removes the perturbation -> MARGIN-RESTORED.

(v2 amendment after smoke 1: delta grid moved to ABSOLUTE norm units
k in {0.5..16} -- unembedding rows have norm ~0.57 vs ||H29|| ~40, the
original beta*s grid was ~40x too weak; calibration is now per site.)

Prereg: ARITH_P5AB_GLM9_MARGININJ_PREREG_v1.md (gates frozen).
Verdicts: MARGIN-COMMITTED / MARGIN-RESTORED / MARGIN-PARTIAL /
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

import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
import arith_p5x_glm9_dualwin as P5X  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import prepare, forward_blocks, BATCH  # noqa: E402,E501

OUT = REPO / 'tests/gpt5/result/arith_p5ab_glm9_margininj'
SEED = 38671
N = 200
SMOKE_N = 24
N_BLOCKS = 40
W_EARLY, W_LAST = 29, 39
BETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)   # absolute delta norm units
CAL_TARGET = -1.0
CAP_AFTER_CJ29 = (29, 32, 36, 38)
FLOOR_GATE = 0.95
RAND_GATE = 0.10
CAL_GATE = -0.5
ANCHOR_GATE = 0.5
COMMIT_GATE = 0.50
RESTORE_GATE = 0.15


def verdict_from(floor_acc, frand, m29, f39, f29):
    if floor_acc < FLOOR_GATE:
        return 'REPLICATION-DRIFT'
    if frand > RAND_GATE:
        return 'MACHINERY-FAIL'
    if m29 > CAL_GATE:
        return 'MACHINERY-FAIL'
    if f39 < ANCHOR_GATE:
        return 'MACHINERY-FAIL'
    if f29 >= COMMIT_GATE:
        return 'MARGIN-COMMITTED'
    if f29 <= RESTORE_GATE:
        return 'MARGIN-RESTORED'
    return 'MARGIN-PARTIAL'


def report(vname, arms, beta, marg_traj, sanity, smoke):
    msgs = {
        'MARGIN-COMMITTED':
            ('MARGIN-COMMITTED（E2）：L29 逆向 margin 扰动穿透下游计算直达输出'
             '——L29 的读出方向态表现为 commitment 变量（与载体介质持续性'
             '相容，见预注册硬伤声明）。'),
        'MARGIN-RESTORED':
            ('MARGIN-RESTORED（E2）：L29 逆向 margin 扰动被下游计算修算，'
             '模型仍答 ci——早期 margin 是被主动调节的相关量，非 commitment '
             '变量（P5y「margin 先行」为伴随性指标）。'),
        'MARGIN-PARTIAL':
            ('MARGIN-PARTIAL（E2）：扰动部分存活——下游部分修算。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：地板 acc<0.95——判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：rand 对照超门 / 校准未反转 margin / 持续性锚'
             '未达——判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3888, prereg='ARITH_P5AB_GLM9_MARGININJ_PREREG_v1.md',
                arms=arms, beta=beta,
                margin_trajectory=marg_traj,
                sanity=sanity)


def unembed_rows(model, tok_arr):
    w = model.model.lm_head.weight.detach()
    return w[tok_arr].float().cpu().numpy()


def lens_margin(H, tok_arr, pairs, model):
    lm = P5X.lens_of(H, tok_arr, pairs, model)
    return lm['margin_med']


def capture_nat(model, prompts, windows):
    return P5X.capture_nat(model, prompts, windows)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    rows, src_rows, pairs = P5G.gen_add_fewshot(n, seed=SEED)
    model = Engine()
    try:
        tok_tab, tok_arr = P5G.digit_token_table(model)
        p_orig = [r['prompt'] for r in rows]

        print('== Pass A: natural capture ==', flush=True)
        Hn, LG_nat = capture_nat(model, p_orig, (W_EARLY, W_LAST))
        H29, H39 = Hn[W_EARLY], Hn[W_LAST]

        sanity = {}
        for w, H in ((W_EARLY, H29), (W_LAST, H39)):
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(std, 4), norm=round(nn, 2))
            assert std > 0 and nn > 5, (w, std, nn)

        floor = P5X.behavioural_floor_local(model, rows, tok_arr)
        print(f'floor: acc={floor["acc"]:.4f}', flush=True)

        WU = unembed_rows(model, tok_arr)
        s = float(np.median(np.linalg.norm(WU, axis=1)))
        print(f'-- median ||W_U row|| {s:.4f} (delta grid is absolute '
              f'norm units, not scaled by s)', flush=True)

        # offline calibration per site (real norm + lm_head, no forward)
        def calibrate(Hw):
            for b in BETAS:
                D = np.stack([
                    b * WU[pd['cj']] / max(np.linalg.norm(WU[pd['cj']]),
                                           1e-12)
                    for pd in pairs])
                m = lens_margin(Hw + D, tok_arr, pairs, model)
                print(f'-- cal beta {b}: margin {m:.4f}', flush=True)
                if m <= CAL_TARGET:
                    return b
            print('-- calibration missed target at site; using largest',
                  flush=True)
            return BETAS[-1]

        beta29 = calibrate(H29)
        beta39 = calibrate(H39)
        beta = beta29          # report field keeps the L29 value

        rng = np.random.default_rng(SEED)
        rv = rng.standard_normal(H29.shape[1])
        rv = rv / max(np.linalg.norm(rv), 1e-12)

        def deltas(kind, b):
            if kind == 'cj':
                return np.stack([b * WU[pd['cj']] /
                                 max(np.linalg.norm(WU[pd['cj']]), 1e-12)
                                 for pd in pairs])
            if kind == 'ci':
                return np.stack([b * WU[pd['ci']] /
                                 max(np.linalg.norm(WU[pd['ci']]), 1e-12)
                                 for pd in pairs])
            return np.stack([b * rv] * len(pairs))

        arms, marg_traj = {}, {}
        configs = {
            'CJ29': (W_EARLY, deltas('cj', beta29), CAP_AFTER_CJ29),
            'CJ29_B2': (W_EARLY, deltas('cj', beta29 * 2), ()),
            'CJ39': (W_LAST, deltas('cj', beta39), ()),
            'CJ39_B2': (W_LAST, deltas('cj', beta39 * 2), ()),
            'CI29': (W_EARLY, deltas('ci', beta29), ()),
            'RAND29': (W_EARLY, deltas('rand', beta29), ()),
        }
        for name, (w, D, cap) in configs.items():
            site = [dict(w=w, H=Hn[w], D=D, V=np.zeros((H29.shape[1], 1)))]
            LG, caps = P5X.run_arms(model, p_orig, pairs, site, cap)
            arms[name] = dict(flip=P5X.flips_of(LG, tok_arr, pairs))
            if name == 'CJ29':
                m29 = lens_margin(caps[W_EARLY], tok_arr, pairs, model)
                marg_traj = {str(b): lens_margin(caps[b], tok_arr, pairs,
                                                 model)
                             for b in cap if b != W_EARLY}
                print(f'-- CJ29 patched-site margin {m29:.4f} '
                      f'trajectory {marg_traj}', flush=True)
            print(f'-- {name}: flip {arms[name]["flip"]:.4f}', flush=True)

        f29 = arms['CJ29']['flip']
        f39 = arms['CJ39']['flip']
        fr = arms['RAND29']['flip']
        vname = verdict_from(floor['acc'], fr, m29, f39, f29)
        body = report(vname, arms, beta,
                      dict(patched_site_L29=m29, **marg_traj),
                      dict(floor=floor, capture=sanity), smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: f29=%.3f f39=%.3f frand=%.3f m29=%.3f '
              'beta29=%s beta39=%s' % (f29, f39, fr, m29, beta29, beta39),
              flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(1.0, 0.0, -1.5, 0.95, 0.9) == 'MARGIN-COMMITTED'
    assert verdict_from(1.0, 0.0, -1.5, 0.95, 0.05) == 'MARGIN-RESTORED'
    assert verdict_from(1.0, 0.0, -1.5, 0.95, 0.3) == 'MARGIN-PARTIAL'
    assert verdict_from(0.5, 0.0, -1.5, 0.95, 0.9) == 'REPLICATION-DRIFT'
    assert verdict_from(1.0, 0.3, -1.5, 0.95, 0.9) == 'MACHINERY-FAIL'
    assert verdict_from(1.0, 0.0, 0.2, 0.95, 0.9) == 'MACHINERY-FAIL'
    assert verdict_from(1.0, 0.0, -1.5, 0.2, 0.9) == 'MACHINERY-FAIL'
    # 2) calibration picks smallest qualifying beta; falls back to largest
    #    (per-site, absolute norm-unit grid)
    def cal(seq, grid=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0)):
        return next((b for b, m in zip(grid, seq) if m <= -1.0), grid[-1])
    assert cal([-2.0, -0.5, -0.2, -0.1, -0.1, -0.1]) == 0.5
    assert cal([-0.2, -0.5, -0.9, -1.2, -1.5, -2.0]) == 4.0
    assert cal([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]) == 16.0  # fallback
    # 3) unit-normalisation: delta direction is scale-free
    u = np.array([3.0, 4.0])
    assert abs(np.linalg.norm(u / np.linalg.norm(u)) - 1.0) < 1e-12
    # 4) report shape
    assert isinstance(report('MARGIN-PARTIAL', {}, 0.02, {}, {}, True),
                      dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
