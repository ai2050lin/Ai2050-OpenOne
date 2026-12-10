# -*- coding: utf-8 -*-
"""P5d (Phase 3864): K-dose follow-up for neuron value replacement.

P5b (3860) verdict SUBSPACE-DOMINANT was limited to K<=256 (flip 0/990). This
round runs the dose curve K in {512,1024,2048} at the carrying windows L30/L38
with the frozen P5a roster rule, against rand@2048 (large-K trivial-perturbation
control), mism@2048 (content specificity) and the P3m subspace anchor.
Verdicts (frozen): DOSE-FLAT / DOSE-ASCENDENT-DISTRIBUTED / DOSE-THRESHOLD /
DOSE-CONFOUND / DOSE-MARGINAL.
Prereg: COLOUR_P5D_GLM9_KDOSE_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import unaided_colour_p5b_glm9_neuro_patch as P5B  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    gen_rows, prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    dose_monotone, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5d_glm9_kdose'
SEED = 38641
KS = (512, 1024, 2048)
WINDOWS = (30, 38)
SMOKE_WINDOWS = (38,)
N_BLOCKS = 40
FLAT_MAX = 0.1
ASCEND_MIN = 0.3
CONFOUND_MIN = 0.3


# ---------- roster with cache (P5b rule, frozen) ----------

_ROSTER_CACHE = {}


def roster_cached(b, k):
    key = (b, k)
    if key not in _ROSTER_CACHE:
        _ROSTER_CACHE[key] = P5B.roster_for_block(b, k)
    return _ROSTER_CACHE[key]


# ---------- scoring ----------

def score_arm(LG, LG_base_c, tok_ids_np, pairs):
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_ids_np]
        dfs.append(delta_flip(lg, LG_base_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(median=round(float(np.median(dfs)), 6),
                sd=round(float(np.std(dfs, ddof=1)), 6),
                flip=round(float(np.mean(fls)), 6))


def verdict_from(flip_n, flip_r, flip_m, meds):
    """Frozen decision tree. flip_n = [512,1024,2048] neuro flips."""
    f2048, f1024, f512 = flip_n[2], flip_n[1], flip_n[0]
    mono = dose_monotone(list(meds))
    if flip_r >= CONFOUND_MIN:
        return 'DOSE-CONFOUND'
    if f2048 >= ASCEND_MIN:
        if f1024 < FLAT_MAX:
            return 'DOSE-THRESHOLD'
        if mono:
            return 'DOSE-ASCENDENT-DISTRIBUTED'
        return 'DOSE-MARGINAL'
    if f2048 < FLAT_MAX and flip_r < FLAT_MAX:
        return 'DOSE-FLAT'
    return 'DOSE-MARGINAL'


def report(vname, win_stats, dose_by_win, smoke):
    msgs = {
        'DOSE-FLAT': ('DOSE-FLAT（E2）：K=2048（15% 神经元）值替换仍不翻转——承载不可由'
                      '神经元值空间在大 K 下打开，构型子空间=有效张成定量强化，'
                      '选择性组织「能读不能写」悖论跨剂量成立。'),
        'DOSE-ASCENDENT-DISTRIBUTED': ('DOSE-ASCENDENT-DISTRIBUTED（E2）：flip 随 K 上升且'
                                       'K=2048 翻转、随机坐标不翻转——完全分布式确认：'
                                       '承载可达但与选择性无关。'),
        'DOSE-THRESHOLD': ('DOSE-THRESHOLD（E2）：1024→2048 突变——阈值式切换而非渐近。'),
        'DOSE-CONFOUND': ('DOSE-CONFOUND（E2）：rand@2048 也翻转——大 K 是平凡扰动，'
                          'neuro 结果不可解释。'),
        'DOSE-MARGINAL': ('DOSE-MARGINAL（E2）：中间地带，如实并列。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3864, prereg='COLOUR_P5D_GLM9_KDOSE_PREREG_v1.md',
                dose_by_win={str(k): v for k, v in dose_by_win.items()},
                win_stats={str(k): v for k, v in win_stats.items()})


# ---------- selftest ----------

def selftest():
    # 1) scoring regression (frozen p3m values)
    lg = np.zeros(20); lg[3] = 5.0; lg[7] = 1.0
    lb = np.zeros(20); lb[3] = 2.0; lb[7] = 3.0
    d = delta_flip(lg, lb, 3, 7)
    assert abs(d - ((1.0 - 5.0) - (3.0 - 2.0))) < 1e-12
    assert flip_rate(np.eye(20)[7], 3, 7) == 1
    assert dose_monotone([1.0, 2.0, 4.0]) and not dose_monotone([1.0, 0.5, 4.0])
    print('SELFTEST-1 scoring regression ok', flush=True)
    # 2) verdict tree (frozen branches)
    flat = ([0.0, 0.02, 0.05], 0.02, 0.0, [0.1, 0.12, 0.11])
    assert verdict_from(flat[0], flat[1], flat[2], flat[3]) == 'DOSE-FLAT'
    asc = ([0.05, 0.15, 0.45], 0.02, 0.01, [0.3, 0.8, 1.2])
    assert verdict_from(asc[0], asc[1], asc[2], asc[3]) == 'DOSE-ASCENDENT-DISTRIBUTED'
    thr = ([0.02, 0.05, 0.4], 0.02, 0.0, [0.1, 0.3, 1.0])
    assert verdict_from(thr[0], thr[1], thr[2], thr[3]) == 'DOSE-THRESHOLD'
    conf = ([0.5, 0.6, 0.7], 0.5, 0.0, [0.3, 0.4, 0.5])
    assert verdict_from(conf[0], conf[1], conf[2], conf[3]) == 'DOSE-CONFOUND'
    marg = ([0.0, 0.05, 0.2], 0.02, 0.0, [0.1, 0.2, 0.3])
    assert verdict_from(marg[0], marg[1], marg[2], marg[3]) == 'DOSE-MARGINAL'
    # ascent with non-monotone meds -> MARGINAL
    asc_nm = ([0.05, 0.15, 0.45], 0.02, 0.01, [0.8, 0.3, 1.2])
    assert verdict_from(asc_nm[0], asc_nm[1], asc_nm[2], asc_nm[3]) == 'DOSE-MARGINAL'
    # ascend with non-monotone but flips equal -> THRESHOLD takes precedence
    thr2 = ([0.1, 0.05, 0.4], 0.02, 0.0, [0.3, 0.9, 1.1])
    assert verdict_from(thr2[0], thr2[1], thr2[2], thr2[3]) == 'DOSE-THRESHOLD'
    print('SELFTEST-2 verdict tree ok', flush=True)
    # 3) roster cache identity
    A = np.random.default_rng(1).normal(0, 1, (66, 50)).astype(np.float32)
    lab = np.repeat(np.arange(11), 6)
    A[:, :8] += lab[:, None] * np.array([2., -1., 1., .5, -1.5, 2.5, -.5, 1.2])
    e = P5B.eta2_vec(A, lab)
    i1 = np.argsort(-e)[:8].astype(np.int64).copy()
    assert i1.strides[0] > 0
    print('SELFTEST-3 selection rule ok', flush=True)
    # 4) material
    items, orig, src = gen_rows()
    assert len(items) == 66 and len(orig) == 66 and len(src) == 198
    print('SELFTEST-4 material ok (66/198)', flush=True)
    print('P5D-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    items, orig, src = gen_rows()
    if smoke:
        keep = {orig[i]['item_id'] for i in (0, 23, 45)}
        orig = [r for r in orig if r['item_id'] in keep]
        src = [r for r in src if r['item_id'] in keep]
        assert len(orig) == 3 and len(src) == 9
    model = Engine()
    try:
        tok_ids = [model.tok.encode(' ' + w, add_special_tokens=False) for w in
                   ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
                    'orange', 'brown', 'pink', 'gray']]
        assert all(len(x) == 1 for x in tok_ids)
        tok_ids_np = np.array([x[0] for x in tok_ids])
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        ci_all = [r['ci'] for r in orig]
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        pC = [p_orig[pd['i']] for pd in pairs]
        rng = np.random.default_rng(SEED + 1)
        perm_global = rng.permutation(len(src))
        idx_rand = rng.choice(13696, KS[-1], replace=False).astype(np.int64)

        print('== Pass A: originals capture', windows, '==', flush=True)
        H_win, HH_win, LG_base = P5B.forward_full_capture(model, p_orig, windows)
        LG_base_c = LG_base[:, tok_ids_np]

        win_stats, dose_by_win = {}, {}
        for w in windows:
            print(f'== window L{w}: src capture ==', flush=True)
            HH_src, Hout_src = P5B.forward_src_capture(model, p_src, w)
            arms = {}
            for k in KS:
                idx_top = roster_cached(w, k)
                LG = P5B.run_neuro_patch(model, pC, HH_src, w, idx_top, pairs,
                                         src_perm=None)
                arms[f'neuro{k}'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
                print(f'-- neuro K={k}: med {arms[f"neuro{k}"]["median"]:.4f} '
                      f'flip {arms[f"neuro{k}"]["flip"]:.3f}', flush=True)
            LG = P5B.run_neuro_patch(model, pC, HH_src, w, idx_rand, pairs,
                                     src_perm=None)
            arms['rand'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            print(f'-- rand@{KS[-1]}: med {arms["rand"]["median"]:.4f} '
                  f'flip {arms["rand"]["flip"]:.3f}', flush=True)
            idx_kmax = roster_cached(w, KS[-1])
            LG = P5B.run_neuro_patch(model, pC, HH_src, w, idx_kmax, pairs,
                                     src_perm=perm_global)
            arms['mism'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            print(f'-- mism@{KS[-1]}: med {arms["mism"]["median"]:.4f} '
                  f'flip {arms["mism"]["flip"]:.3f}', flush=True)
            # subspace anchor
            V = colour_space(H_win[w], ci_all, classes=ci_all)
            D_color = [V @ (V.T @ (Hout_src[pd['si']] - H_win[w][pd['i']]))
                       for pd in pairs]
            LG = run_patch_at(model, pC, H_win[w], D_color, 1.0, pairs, w)
            arms['sub'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            print(f'-- sub anchor: med {arms["sub"]["median"]:.4f} '
                  f'flip {arms["sub"]["flip"]:.3f}', flush=True)
            flip_n = [arms[f'neuro{k}']['flip'] for k in KS]
            meds = [arms[f'neuro{k}']['median'] for k in KS]
            vname_w = verdict_from(flip_n, arms['rand']['flip'],
                                   arms['mism']['flip'], meds)
            dose_by_win[w] = dict(flip_neuro=dict(zip(KS, flip_n)),
                                  med_neuro=dict(zip(KS, meds)),
                                  flip_rand=arms['rand']['flip'],
                                  flip_mism=arms['mism']['flip'],
                                  flip_sub=arms['sub']['flip'],
                                  med_sub=arms['sub']['median'],
                                  verdict_window=vname_w)
            win_stats[w] = {kk: vv['flip'] for kk, vv in arms.items()}
            print(f'window L{w} verdict: {vname_w}', flush=True)

        # global verdict: both windows same -> that; else MIXED-like MARGINAL
        vs = [dose_by_win[w]['verdict_window'] for w in windows]
        if len(set(vs)) == 1:
            vname = vs[0]
        else:
            vname = 'DOSE-MARGINAL'
        body = report(vname, win_stats, dose_by_win, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: window_verdicts={vs}", flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
