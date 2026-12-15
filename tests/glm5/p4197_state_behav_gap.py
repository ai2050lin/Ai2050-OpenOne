#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4197 STATE_BEHAV_GAP — resolve the state-level (cos 0.909) vs behavior-level
(FAIL) gap of the P4186 A3 global operator, on the SAME material (Q0 family
frame), via exact readout-domain intervention (zero GPU).

readout(h) = rmsnorm(h, gamma) @ Wg^T  (fp64 numpy, 7 candidate rows).
dlog_N = readout(base + d39_true) - readout(base)   (Q0-arm true behavior)
dlog_T = readout(base + dhat_A3) - readout(base)    (operator endpoint)
Plus trivial-predictor controls, LOO centroid-axis decomposition, dose sweep.
PREREG: tests/glm5/result/p4197_state_behav_gap/PREREG_v1.md
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4197_state_behav_gap')
P24 = os.path.join(RES, 'p4024_eqsuf')
P40 = os.path.join(RES, 'p4040_usep')
GOLDZ = os.path.join(RES, 'p4186_d2c_stage_a')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS = 1.5625e-07
SCALES = (0.5, 1.0, 2.0, 4.0, 8.0)
SEED = 4197
LOGF = os.path.join(OUT, 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def cos_u(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def selftest():
    rng = np.random.default_rng(SEED)
    r = {}
    # s1: exact readout delta matches first-order Jacobian for small deltas
    W = 64
    h = rng.standard_normal((3, W)) + 0.5
    gamma = rng.uniform(0.5, 1.5, W)
    Wg = rng.standard_normal((5, W))

    def readout(x):
        rms = np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS)
        return (x / rms * gamma[None, :]) @ Wg.T

    v = rng.standard_normal((3, W)) * 0.01
    d_exact = readout(h + v) - readout(h)
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
    hv = (h * v).sum(-1, keepdims=True) / (W * rms ** 3)
    dh = ((v / rms - h * hv) * gamma[None, :]) @ Wg.T
    cs = [cos_u(d_exact[i], dh[i]) for i in range(3)]
    assert min(cs) > 0.999, cs
    r['s1_jac'] = f'ok min_cos={min(cs):.5f}'
    # s2: cos sanity
    x = rng.standard_normal(50)
    assert abs(cos_u(x, x) - 1) < 1e-9 and cos_u(x, -x) < -0.99
    r['s2_cos'] = 'ok'
    log('selftest PASS ' + json.dumps(r))
    return r


def main():
    t0 = time.time()
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    n = len(es)
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    fam = [e2c[e] for e in es]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]

    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg_all = f.get_tensor('lm_head.weight').float().numpy().astype(
            np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    Wg = Wg_all[cand]                                   # (7,4096)

    def readout_cand(H):
        """H (n,4096) -> (n,7) candidate logits, fp64."""
        rms = np.sqrt((H ** 2).mean(-1, keepdims=True) + EPS)
        return (H / rms * gamma[None, :]) @ Wg.T

    # ---- G-R0 anchor: numpy readout vs frozen bf16 logits ---------------
    # pairing: P4182 h39_base = cloze gold-row base states, same rows as
    # logits_base.  (states_full.npy is the ISA-sentence states — using it
    # as base was the source of P4186's base-sentence mismatch, registered.)
    z4182 = np.load(os.path.join(RES, 'p4182_r5a_gain_dose',
                                 'goldrow_data.npz'))
    h39b_cloze = z4182['h39_base'].astype(np.float64)
    Lb_ref = np.load(os.path.join(P40, 'logits_base.npy')).astype(np.float64)
    rows40 = [i * 7 + gold_j[i] for i in range(n)]
    lg_np = readout_cand(h39b_cloze)
    lg_ref = Lb_ref[np.array(rows40)][:, cand]
    diff = np.abs(lg_np - lg_ref)
    r0_med, r0_max = float(np.median(diff)), float(diff.max())
    from scipy.stats import pearsonr
    r0_pear = float(pearsonr(lg_np.ravel(), lg_ref.ravel()).statistic)
    g_r0 = bool(r0_med <= 0.10 and r0_max <= 0.60 and r0_pear >= 0.999)
    log(f'G-R0 anchor: med={r0_med:.4f} max={r0_max:.4f} '
        f'pear={r0_pear:.6f} pass={g_r0}')

    # ---- Q0 fields --------------------------------------------------------
    st24 = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
    m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                          encoding='utf-8').read())
    idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}
    I39 = np.stack([st24[39, idx[f'Q0ISA|{e}']] for e in es]).astype(
        np.float64)
    B39 = np.stack([st24[39, idx[f'Q0BASE|{e}']] for e in es]).astype(
        np.float64)
    B20 = np.stack([st24[20, idx[f'Q0BASE|{e}']] for e in es]).astype(
        np.float64)
    I20 = np.stack([st24[20, idx[f'Q0ISA|{e}']] for e in es]).astype(
        np.float64)
    d39_true = I39 - B39                                # (n,4096)
    d20 = I20 - B20
    # G-Q0 identity anchor: readout(I39) == readout(B39 + d39_true)
    q0_id = float(np.abs(readout_cand(I39) - readout_cand(B39 + d39_true))
                  .max())
    g_q0 = bool(q0_id <= 1e-9)
    log(f'G-Q0 identity anchor: max_absdiff={q0_id:.2e} pass={g_q0}')

    dhat = np.load(os.path.join(GOLDZ, 'dhat39_main.npz'))
    arms = {'A1': dhat['A1'].astype(np.float64),
            'A3': dhat['A3'].astype(np.float64),
            'A4': dhat['A4'].astype(np.float64),
            'A2': None}
    # A2 = identity from L34: Q0 delta at layer 34
    I34 = np.stack([st24[34, idx[f'Q0ISA|{e}']] for e in es]).astype(
        np.float64)
    B34 = np.stack([st24[34, idx[f'Q0BASE|{e}']] for e in es]).astype(
        np.float64)
    arms['A2'] = I34 - B34

    gold_col = np.array(gold_j)
    base_lg = readout_cand(B39)[np.arange(n), gold_col]

    rep = {'phase': 4197, 'seed': SEED, 'n': n,
           'anchors': {'r0_med': r0_med, 'r0_max': r0_max,
                       'r0_pear': r0_pear, 'g_r0': g_r0,
                       'q0_identity_maxdiff': q0_id, 'g_q0': g_q0}}
    beh = {}
    for name, dd in (('N', d39_true), ('A1', arms['A1']),
                     ('A2', arms['A2']), ('A3', arms['A3']),
                     ('A4', arms['A4'])):
        lg = readout_cand(B39 + dd)
        dlog = lg[np.arange(n), gold_col] - base_lg
        beh[name] = dlog
        rep[f'dlog_{name}'] = [float(x) for x in dlog]
        rep[f'dlog_{name}_med_abs'] = float(np.median(np.abs(dlog)))
    corrTN = float(pearsonr(beh['T'] if False else beh['A3'],
                            beh['N']).statistic)
    ratio = float(np.median(np.abs(beh['A3'])
                            / np.maximum(np.abs(beh['N']), 1e-9)))
    sign_agree = float(np.mean(np.sign(beh['A3']) == np.sign(beh['N'])))
    rep['gap'] = {'corr_T_N': corrTN, 'med_abs_ratio': ratio,
                  'sign_agreement': sign_agree}
    log(f'gap: corr(A3,N)={corrTN:.4f} ratio={ratio:.3f} '
        f'sign={sign_agree:.2f}')

    # ---- trivial-predictor controls --------------------------------------
    mean39 = d39_true.mean(0)
    mean_cos = float(np.median([cos_u(mean39, d39_true[i])
                                for i in range(n)]))
    dhat_mean = arms['A3'].mean(0)
    res_cos = float(np.median([cos_u(arms['A3'][i] - dhat_mean,
                                     d39_true[i] - mean39)
                               for i in range(n)]))
    norm_ratio = float(np.median(np.linalg.norm(arms['A3'], axis=1)
                                 / np.linalg.norm(d39_true, axis=1)))
    norm_ratio_A1 = float(np.median(np.linalg.norm(arms['A1'], axis=1)
                                    / np.linalg.norm(d39_true, axis=1)))
    corrA1 = float(pearsonr(beh['A1'], beh['N']).statistic)
    rep['controls'] = {'mean_cos': mean_cos, 'A3_residual_cos': res_cos,
                       'norm_ratio_A3': norm_ratio,
                       'norm_ratio_A1': norm_ratio_A1,
                       'corr_A1_N': corrA1,
                       'state_cos_A3_median': 0.909}
    log(f'controls: mean_cos={mean_cos:.4f} resid_cos={res_cos:.4f} '
        f'norm_ratio A3={norm_ratio:.3f} A1={norm_ratio_A1:.3f} '
        f'corr(A1,N)={corrA1:.4f}')

    # ---- LOO centroid-axis decomposition ---------------------------------
    aT, aN, sT, sN = [], [], [], []
    for i in range(n):
        m = np.array([fam[j] == fam[i] and j != i for j in range(n)])
        if m.sum() == 0:
            mu = d39_true[i] * 0
        else:
            mu = d39_true[m].mean(0)
        nu = np.linalg.norm(mu)
        mu_u = mu / nu if nu > 0 else mu
        aT.append(float(arms['A3'][i] @ mu_u))
        aN.append(float(d39_true[i] @ mu_u))
        sT.append(float(np.linalg.norm(arms['A3'][i]
                                       - (arms['A3'][i] @ mu_u) * mu_u)))
        sN.append(float(np.linalg.norm(d39_true[i]
                                       - (d39_true[i] @ mu_u) * mu_u)))
    aT, aN = np.array(aT), np.array(aN)
    rep['axis'] = {
        'axis_proj_T': [float(x) for x in aT],
        'axis_proj_N': [float(x) for x in aN],
        'axis_sign_agree': float(np.mean(np.sign(aT) == np.sign(aN))),
        'axis_abs_ratio': float(np.median(np.abs(aT)
                                          / np.maximum(np.abs(aN), 1e-9))),
        'resid_norm_ratio': float(np.median(np.array(sT)
                                            / np.maximum(np.array(sN),
                                                         1e-9)))}
    log(f'axis: sign={rep["axis"]["axis_sign_agree"]:.2f} '
        f'abs_ratio={rep["axis"]["axis_abs_ratio"]:.3f} '
        f'resid_ratio={rep["axis"]["resid_norm_ratio"]:.3f}')

    # ---- dose sweep --------------------------------------------------------
    sweep = {}
    for s in SCALES:
        lg = readout_cand(B39 + arms['A3'] * s)
        dlog_s = lg[np.arange(n), gold_col] - base_lg
        sweep[str(s)] = {
            'med_abs': float(np.median(np.abs(dlog_s))),
            'corr_N': float(pearsonr(dlog_s, beh['N']).statistic)}
    med_N = float(np.median(np.abs(beh['N'])))
    s_star = min(SCALES, key=lambda s: abs(sweep[str(s)]['med_abs'] - med_N))
    rep['dose_sweep'] = sweep | {'med_abs_N': med_N, 's_star': s_star}
    meds = [round(sweep[str(s)]['med_abs'], 3) for s in SCALES]
    log(f'dose sweep: {meds} med_N={med_N:.3f} s*={s_star}')

    # ---- verdict (frozen rules) --------------------------------------------
    if not g_r0:
        verdict = 'INVALID_R0_FAIL'
    elif corrTN >= 0.70 and 0.5 <= ratio <= 2.0:
        verdict = 'ALIVE_AT_READOUT'
    elif corrTN >= 0.70 and ratio < 0.5:
        verdict = 'MAGNITUDE_DEFICIT'
    else:
        sub = '_TRIVIAL_COS' if mean_cos >= 0.85 else ''
        verdict = f'MISMATCH_NONFUNCTIONAL{sub}'
    rep['verdict'] = verdict
    rep['sha_script'] = sha256(os.path.abspath(__file__))[:16]
    rep['sha_prereg'] = sha256(os.path.join(OUT, 'PREREG_v1.md'))[:16]
    rep['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict} elapsed={rep["elapsed_s"]}s')
    return rep


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if '--smoke' in sys.argv:
        log('smoke: full run on 4-entity subset skipped; machinery '
            'validated by selftest (zero GPU, frozen data only)')
        selftest()
    else:
        selftest()
        main()
