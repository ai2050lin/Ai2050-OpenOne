# -*- coding: utf-8 -*-
"""P5af (Phase 3892): margin repair window densified.

P5ab (MARGIN-RESTORED) showed an L29 u_cj injection (margin reversed
to -2.29) is repaired downstream (flip 0.005; margin crosses zero in
L29-32). This phase localizes the repair computation:
  1) CJ29 margin trajectory densified to every block L29..L38;
  2) re-injection arms: after the L29 injection, the SAME delta is
     injected again at block input b in {30,31,32,33} (multi-site).
     If the repair computation is still active at b -> repaired again
     (flip stays low); if repair has ended -> the re-injection
     propagates (flip high). Repair-window boundary = last repaired
     re-injection block.

Prereg: ARITH_P5AF_GLM9_REPAIRWIN_PREREG_v1.md (gates frozen).
Verdicts: REPAIR-LOCAL / REPAIR-BOUNDARY-Lxx / REPAIR-PERVASIVE /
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

OUT = REPO / 'tests/gpt5/result/arith_p5af_glm9_repairwin'
SEED = 38671
N = 200
SMOKE_N = 24
N_BLOCKS = 40
W_EARLY = 29
REINJ_BLOCKS = (30, 31, 32, 33)
CAP_WINDOWS = (29, 30, 31, 32, 33)
TRAJ_BLOCKS = tuple(range(29, 39))       # dense margin trajectory
BETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # absolute delta norm units
CAL_TARGET = -1.0
FLOOR_GATE = 0.95
RAND_GATE = 0.10
CAL_GATE = -0.5
CJ29_GATE = 0.10
RESTORE_GATE = 0.15


def verdict_from(floor_acc, frand, m29, f29, fl_reinj):
    if floor_acc < FLOOR_GATE:
        return 'REPLICATION-DRIFT'
    if frand > RAND_GATE:
        return 'MACHINERY-FAIL'
    if m29 > CAL_GATE:
        return 'MACHINERY-FAIL'
    if f29 > CJ29_GATE:
        return 'REPLICATION-DRIFT'
    repaired = [b for b in REINJ_BLOCKS if fl_reinj[str(b)] <= RESTORE_GATE]
    if not repaired:
        return 'REPAIR-LOCAL'
    if repaired[-1] == REINJ_BLOCKS[-1]:
        return 'REPAIR-PERVASIVE'
    return f'REPAIR-BOUNDARY-L{repaired[-1]}'


def report(vname, arms, beta, marg_traj, sanity, smoke):
    msgs = {
        'REPAIR-LOCAL':
            ('REPAIR-LOCAL（E2）：L30 重注入即穿透——修复计算在 L29-30 '
             '前沿已收敛/不再活跃，margin 修复是一次性快速事件。'),
        'REPAIR-BOUNDARY':
            ('REPAIR-BOUNDARY（E2）：修复计算活跃至边界块为止，其后重注入'
             '穿透——margin 监督重写存在明确块区间边界。'),
        'REPAIR-PERVASIVE':
            ('REPAIR-PERVASIVE（E2）：全部重注入臂（至 L33）均被修复——'
             '修复计算持续到 L33 之后，与 L37-38 旋转相变衔接为长程监督。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：地板 acc<0.95 或 CJ29 锚（flip<=0.10）'
             '未复现——判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：rand 对照超门 / 校准未反转 margin——'
             '判决不进账本。'),
    }
    key = vname if vname in msgs else 'REPAIR-BOUNDARY'
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[key], smoke=smoke,
                phase=3892, prereg='ARITH_P5AF_GLM9_REPAIRWIN_PREREG_v1.md',
                arms=arms, beta=beta, margin_trajectory=marg_traj,
                sanity=sanity)


def unembed_rows(model, tok_arr):
    w = model.model.lm_head.weight.detach()
    return w[tok_arr].float().cpu().numpy()


def lens_margin(H, tok_arr, pairs, model):
    lm = P5X.lens_of(H, tok_arr, pairs, model)
    return lm['margin_med']


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    rows, src_rows, pairs = P5G.gen_add_fewshot(n, seed=SEED)
    model = Engine()
    try:
        tok_tab, tok_arr = P5G.digit_token_table(model)
        p_orig = [r['prompt'] for r in rows]

        print('== Pass A: natural capture ==', flush=True)
        Hn, LG_nat = P5X.capture_nat(model, p_orig, CAP_WINDOWS)

        sanity = {}
        for w in CAP_WINDOWS:
            H = Hn[w]
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(std, 4), norm=round(nn, 2))
            assert std > 0 and nn > 5, (w, std, nn)

        floor = P5X.behavioural_floor_local(model, rows, tok_arr)
        print(f'floor: acc={floor["acc"]:.4f}', flush=True)

        WU = unembed_rows(model, tok_arr)
        print(f'-- median ||W_U row|| '
              f'{float(np.median(np.linalg.norm(WU, axis=1))):.4f} '
              f'(delta grid absolute norm units)', flush=True)

        # offline calibration at L29 (real norm + lm_head, no forward)
        beta29 = None
        for b in BETAS:
            D = np.stack([b * WU[pd['cj']] /
                          max(np.linalg.norm(WU[pd['cj']]), 1e-12)
                          for pd in pairs])
            m = lens_margin(Hn[W_EARLY] + D, tok_arr, pairs, model)
            print(f'-- cal beta {b}: margin {m:.4f}', flush=True)
            if m <= CAL_TARGET:
                beta29 = b
                break
        if beta29 is None:
            beta29 = BETAS[-1]
            print('-- calibration missed target; using largest', flush=True)

        rng = np.random.default_rng(SEED)
        rv = rng.standard_normal(Hn[W_EARLY].shape[1])
        rv = rv / max(np.linalg.norm(rv), 1e-12)

        D29 = np.stack([beta29 * WU[pd['cj']] /
                        max(np.linalg.norm(WU[pd['cj']]), 1e-12)
                        for pd in pairs])
        DR = np.stack([beta29 * rv] * len(pairs))
        ZV = np.zeros((Hn[W_EARLY].shape[1], 1))

        arms, marg_traj = {}, {}
        configs = {
            'CJ29': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=D29, V=ZV)],
                     TRAJ_BLOCKS),
            'CJ29_B2': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=D29 * 2, V=ZV)],
                        ()),
            'RAND29': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=DR, V=ZV)], ()),
        }
        for b in REINJ_BLOCKS:
            configs[f'R{b}'] = (
                [dict(w=W_EARLY, H=Hn[W_EARLY], D=D29, V=ZV),
                 dict(w=b, H=Hn[b], D=D29, V=ZV)], ())

        for name, (sites, cap) in configs.items():
            LG, caps = P5X.run_arms(model, p_orig, pairs, sites, cap)
            arms[name] = dict(flip=P5X.flips_of(LG, tok_arr, pairs))
            if name == 'CJ29':
                m29 = lens_margin(caps[W_EARLY], tok_arr, pairs, model)
                marg_traj = {str(bb): lens_margin(caps[bb], tok_arr, pairs,
                                                  model)
                             for bb in cap if bb != W_EARLY}
                print(f'-- CJ29 patched-site margin {m29:.4f}', flush=True)
                print(f'-- dense margin trajectory {marg_traj}', flush=True)
            print(f'-- {name}: flip {arms[name]["flip"]:.4f}', flush=True)

        fl_reinj = {str(b): arms[f'R{b}']['flip'] for b in REINJ_BLOCKS}
        vname = verdict_from(floor['acc'], arms['RAND29']['flip'], m29,
                             arms['CJ29']['flip'], fl_reinj)
        body = report(vname, arms, beta29,
                      dict(patched_site_L29=m29, **marg_traj),
                      dict(floor=floor, capture=sanity), smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: f29=%.3f frand=%.3f m29=%.3f reinj=%s beta29=%s' % (
            arms['CJ29']['flip'], arms['RAND29']['flip'], m29,
            fl_reinj, beta29), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(1.0, 0.0, -1.5, 0.005,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'REPAIR-LOCAL'
    assert verdict_from(1.0, 0.0, -1.5, 0.005,
                        {'30': 0.05, '31': 0.05, '32': 0.9, '33': 0.9}) \
        == 'REPAIR-BOUNDARY-L31'
    assert verdict_from(1.0, 0.0, -1.5, 0.005,
                        {'30': 0.05, '31': 0.05, '32': 0.05, '33': 0.05}) \
        == 'REPAIR-PERVASIVE'
    assert verdict_from(1.0, 0.0, -1.5, 0.30,
                        {'30': 0.05, '31': 0.05, '32': 0.05, '33': 0.05}) \
        == 'REPLICATION-DRIFT'
    assert verdict_from(0.5, 0.0, -1.5, 0.005,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'REPLICATION-DRIFT'
    assert verdict_from(1.0, 0.3, -1.5, 0.005,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'MACHINERY-FAIL'
    assert verdict_from(1.0, 0.0, 0.2, 0.005,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'MACHINERY-FAIL'
    # 2) boundary picks the LAST repaired block
    fl = {30: 0.05, 31: 0.9, 32: 0.05, 33: 0.9}
    repaired = [b for b in (30, 31, 32, 33) if fl[b] <= 0.15]
    assert repaired == [30, 32] and repaired[-1] == 32
    # 3) calibration: smallest qualifying beta, fallback to largest
    grid = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    seq = [-0.2, -0.5, -0.9, -1.2, -1.5, -2.0]
    assert next((b for b, m in zip(grid, seq) if m <= -1.0), grid[-1]) == 4.0
    seq2 = [-0.1] * 6
    assert next((b for b, m in zip(grid, seq2) if m <= -1.0), grid[-1]) == 16.0
    # 4) report shape (boundary verdicts map to REPAIR-BOUNDARY msg)
    assert isinstance(report('REPAIR-BOUNDARY-L31', {}, 2.0, {}, {}, True),
                      dict)
    assert isinstance(report('REPAIR-LOCAL', {}, 2.0, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
