#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4225 GLM_FLIP_GEOM_MOD — mechanism of glm flip-reversal vs complement geometry.

Zero-GPU analysis on P4222 frozen glm artifacts. Tests whether the P4224
correlation (rho(y_flip_L39, complement-top-SVD)=0.664) is
  (a) gain modulation of the row-coordinate pathway (interaction),
  (b) an independent additive pathway, or
  (c) a confound (a / ||op|| / renorm s).
Gates preregistered in result/p4225_glm_flip_geom/PREREG_v1.md.
"""
import os
import json
import argparse
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, 'glm5', 'result', 'p4222_complement_intervention')
OUT = os.path.join(HERE, 'result', 'p4225_glm_flip_geom')

SMOKE = False
RNG_SEED = 4225
N_RAND_BASIS = 200
G_F1_RHO = 0.40
G_F1_P = 0.01
G_F2_RHO = 0.40
G_F3_Z = 2.0
G_L_RHO = 0.60


def log(msg):
    print(msg, flush=True)


def build_decomp(U):
    G = U @ U.T
    Ginv = np.linalg.inv(G)
    return (lambda v: Ginv @ (U @ v)), (lambda c: U.T @ c)


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def spearman(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0, 1.0
    r = stats.spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def partial_spearman(x, y, controls):
    """Rank-residual partial Spearman controlling a list of covariates."""
    rx = stats.rankdata(x).astype(np.float64)
    ry = stats.rankdata(y).astype(np.float64)
    Cs = [stats.rankdata(c).astype(np.float64) for c in controls]
    A = np.column_stack([np.ones(len(rx))] + Cs)
    bx = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    by = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    # guard: degenerate residuals (collinear control) at machine-noise level
    if np.std(bx) < 1e-8 * (np.std(rx) + 1e-12) or \
            np.std(by) < 1e-8 * (np.std(ry) + 1e-12):
        return 0.0, 1.0
    r = stats.pearsonr(bx, by)
    return float(r[0]), float(r[1])


def zscore(v):
    v = np.asarray(v, np.float64)
    return (v - v.mean()) / (v.std() + 1e-12)


def ols_r2(y, X):
    """OLS R^2 with intercept."""
    X1 = np.column_stack([np.ones(len(y))] + X)
    beta, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / (ss_tot + 1e-12)


def selftest():
    res = {}
    rng = np.random.default_rng(RNG_SEED)
    # s1: partial spearman recovers zero when y = x + noise, control = x copy
    x = rng.normal(0, 1, 50)
    y = 2 * x + rng.normal(0, 0.2, 50)
    r, p = partial_spearman(x, y, [x.copy()])
    assert abs(r) < 1e-8, f's1 partial self-control {r}'
    res['s1'] = float(r)
    # s2: partial keeps signal with independent control
    z = rng.normal(0, 1, 50)
    r2, p2 = partial_spearman(x, y, [z])
    assert r2 > 0.95, f's2 partial lost signal {r2}'
    res['s2'] = float(r2)
    # s3: OLS interaction decomposition — y = x*z exactly -> additive R2 low,
    # interaction R2 ~1
    xx = rng.normal(0, 1, 60)
    zz = rng.normal(0, 1, 60)
    yy = xx * zz
    r2_add = ols_r2(zscore(yy), [zscore(xx), zscore(zz)])
    r2_int = ols_r2(zscore(yy), [zscore(xx), zscore(zz), zscore(xx) * zscore(zz)])
    assert r2_add < 0.3 and r2_int > 0.9, f's3 interaction {r2_add} {r2_int}'
    res['s3'] = (round(r2_add, 3), round(r2_int, 3))
    # s4: spearman zero-variance branch
    r0, p0 = spearman(xx, np.zeros(60))
    assert r0 == 0.0 and p0 == 1.0
    res['s4'] = p0
    # s5: k_i computation with zero denominator guard
    a = np.array([0.0, 1.0, 2.0, 4.0])
    sw = np.array([1.0, 2.0, 4.0, 8.0])
    ok = a > 1e-8
    k = sw[ok] / (2 * a[ok])
    assert np.abs(k - 1.0).max() < 1e-12
    res['s5'] = float(np.abs(k - 1.0).max())
    log('SELFTEST OK ' + json.dumps({kk: v for kk, v in res.items()},
                                    default=str))
    return res


def load_glm_readout():
    """Rebuild U_glm exactly as P4224 glm panel (float32 load, cand rows)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'p4222', os.path.join(BASE, 'glm5', 'p4222_complement_intervention.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    PARENTS = m.PARENTS
    md = m.MODELS['glm']['dir']
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W_all = f.get_tensor('lm_head.weight').float().numpy()
        g_all = f.get_tensor('model.norm.weight').float().numpy()
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(md, local_files_only=True,
                                       trust_remote_code=True)
    cand = np.array([tq.encode(g_, add_special_tokens=False)[0]
                     for g_ in PARENTS])
    U = g_all[None, :].astype(np.float64) * W_all[cand].astype(np.float64)
    return U, m


def main_analysis():
    os.makedirs(OUT, exist_ok=True)
    report = {'phase': 4225, 'smoke': SMOKE, 'gates': {}, 'verdict': {},
              'secondary': {}, 'descriptive': {}}

    vz = np.load(os.path.join(SRC, 'glm_vectors.npz'))
    pz = np.load(os.path.join(SRC, 'glm_profiles.npz'))
    ops = vz['ops'].astype(np.float64)          # (36, 4096)
    n = ops.shape[0]

    U, m = load_glm_readout()
    coords, sub = build_decomp(U)
    c_all = np.array([coords(vi) for vi in ops])             # (36, 7)
    comp_op = ops - np.array([sub(ci) for ci in c_all])
    dev = float(np.abs(np.array([coords(vi) for vi in comp_op])).max())
    report['descriptive']['comp_coords_zero_max'] = dev
    assert dev < 1e-10, f'comp not in complement {dev}'

    _, _, Vt = np.linalg.svd(comp_op, full_matrices=False)
    x1 = comp_op @ Vt[0]
    # other-coordinate content a_i: norm of other-coords reconstruction
    gold_j = vz['gold_j'].astype(int)
    om = np.ones(7, bool)
    om[gold_j] = False                        # per-entity: build row-wise
    a_list = []
    for i in range(n):
        om_i = np.ones(7, bool)
        om_i[gold_j[i]] = False
        c_other = np.zeros(7)
        c_other[om_i] = c_all[i, om_i]
        a_list.append(float(np.linalg.norm(sub(c_other))))
    a = np.array(a_list)
    op_norm = np.linalg.norm(ops, axis=1)
    s_flip = np.abs(vz['s_mod_flip'].astype(np.float64) - 1.0)

    # per-entity behavioral quantities
    L = 39
    y_same = pz[f'same_2.0_L{L}_max6'] - pz[f'rand_2.0_L{L}_max6']
    y_flip = pz[f'mod_flip_2.0_L{L}_max6'] - pz[f'rand_2.0_L{L}_max6']
    swing = y_same - y_flip
    report['descriptive']['swing_L39_med'] = float(np.median(swing))
    report['descriptive']['a_med'] = float(np.median(a))
    report['descriptive']['a_spread'] = [float(a.min()), float(a.max())]

    # G-L: linearity symmetry (descriptive gate)
    rl, pl = spearman(y_flip, -y_same)
    report['gates']['g_l'] = {'rho': rl, 'p': pl, 'pass': bool(rl >= G_L_RHO)}

    # row-coordinate anchor: rho(swing, a)
    r_anchor, p_anchor = spearman(swing, a)
    report['secondary']['anchor_swing_vs_a'] = {'rho': r_anchor, 'p': p_anchor}

    # G-F1: partial spearman swing vs x1 controlling a, ||op||, s
    rf1, pf1 = partial_spearman(swing, x1, [a, op_norm, s_flip])
    report['gates']['g_f1'] = {'rho_partial': rf1, 'p': pf1,
                               'pass': bool(rf1 >= G_F1_RHO and pf1 < G_F1_P)}
    # raw correlations for context
    report['secondary']['raw'] = {
        'rho_swing_x1': spearman(swing, x1),
        'rho_swing_opnorm': spearman(swing, op_norm),
        'rho_swing_s': spearman(swing, s_flip),
        'rho_x1_a': spearman(x1, a),
        'rho_x1_opnorm': spearman(x1, op_norm)}

    # G-F2: gain k_i vs x1
    ok = a > 1e-8
    k = swing[ok] / (2 * a[ok])
    rf2, pf2 = spearman(k, x1[ok])
    report['gates']['g_f2'] = {'rho': rf2, 'p': pf2, 'n_used': int(ok.sum()),
                               'pass': bool(rf2 >= G_F2_RHO and pf2 < G_F1_P)}

    # G-F3: random-basis control on the partial correlation
    rng = np.random.default_rng(RNG_SEED)
    _, _, VtC = np.linalg.svd(comp_op, full_matrices=False)
    rank = int(VtC.shape[0])
    rand_rhos = []
    for _ in range(N_RAND_BASIS):
        g = rng.standard_normal(comp_op.shape)
        g = (VtC.T @ (VtC @ g.T)).T
        _, _, Vtr = np.linalg.svd(g, full_matrices=False)
        xr = comp_op @ Vtr[0]
        rr, _ = partial_spearman(swing, xr, [a, op_norm, s_flip])
        rand_rhos.append(abs(rr))
    rand_rhos = np.array(rand_rhos)
    mu, sd = float(rand_rhos.mean()), float(rand_rhos.std())
    zf3 = (abs(rf1) - mu) / (sd + 1e-12)
    report['gates']['g_f3'] = {'rand_mean_abs_rho': mu, 'rand_std': sd,
                               'z': float(zf3), 'pass': bool(zf3 >= G_F3_Z)}

    # OLS interaction decomposition (z-scores, descriptive)
    yz = zscore(swing)
    r2_add = ols_r2(yz, [zscore(a), zscore(x1), zscore(op_norm), zscore(s_flip)])
    r2_int = ols_r2(yz, [zscore(a), zscore(x1), zscore(op_norm), zscore(s_flip),
                         zscore(a) * zscore(x1)])
    report['secondary']['ols'] = {'r2_additive': r2_add, 'r2_with_interaction': r2_int,
                                  'delta_r2_interaction': r2_int - r2_add}

    # verdict
    f1, f2, f3 = (report['gates']['g_f1']['pass'],
                  report['gates']['g_f2']['pass'],
                  report['gates']['g_f3']['pass'])
    if f1 and f2 and f3:
        verdict = 'GAIN_MODULATION'
    elif f1 and f3 and not f2:
        verdict = 'INDEPENDENT_COMPONENT'
    else:
        verdict = 'CONFOUND_EXPLAINED'
    report['verdict'] = {'name': verdict, 'g_f1': f1, 'g_f2': f2,
                         'g_f3': f3, 'g_l': report['gates']['g_l']['pass']}

    # ---- secondary panels -----------------------------------------------
    # L34 panel
    y_same34 = pz['same_2.0_L34_max6'] - pz['rand_2.0_L34_max6']
    y_flip34 = pz['mod_flip_2.0_L34_max6'] - pz['rand_2.0_L34_max6']
    swing34 = y_same34 - y_flip34
    rf1_34, pf1_34 = partial_spearman(swing34, x1, [a, op_norm, s_flip])
    r34, p34 = spearman(swing34, a)
    report['secondary']['L34'] = {
        'swing_med': float(np.median(swing34)),
        'rho_swing_a': r34, 'rho_partial_swing_x1': rf1_34, 'p': pf1_34}
    # qwen cross-model control (P4220 data): flip swing vs complement SVD
    vzq = np.load(os.path.join(SRC, 'qwen_vectors.npz'))
    pzq = np.load(os.path.join(SRC, 'qwen_profiles.npz'))
    ops_q = vzq['ops'].astype(np.float64)
    Uq, _ = _qwen_readout(m)
    coords_q, sub_q = build_decomp(Uq)
    c_q = np.array([coords_q(vi) for vi in ops_q])
    comp_q = ops_q - np.array([sub_q(ci) for ci in c_q])
    _, _, Vtq = np.linalg.svd(comp_q, full_matrices=False)
    x1q = comp_q @ Vtq[0]
    gold_q = vzq['gold_j'].astype(int)
    a_q = []
    for i in range(ops_q.shape[0]):
        omq = np.ones(7, bool)
        omq[gold_q[i]] = False
        cq_other = np.zeros(7)
        cq_other[omq] = c_q[i, omq]
        a_q.append(float(np.linalg.norm(sub_q(cq_other))))
    a_q = np.array(a_q)
    ys_q = pzq['same_2.0_L39_max6'] - pzq['rand_2.0_L39_max6']
    yf_q = pzq['mod_flip_2.0_L39_max6'] - pzq['rand_2.0_L39_max6'] \
        if 'mod_flip_2.0_L39_max6' in pzq.files else None
    if yf_q is not None:
        sw_q = ys_q - yf_q
        rq, pq = spearman(sw_q, x1q)
        raq, paq = spearman(sw_q, a_q)
        report['secondary']['qwen_control'] = {
            'rho_swing_x1': rq, 'p': pq, 'rho_swing_a': raq, 'p_a': paq}

    # persist
    rname = 'report_smoke.json' if SMOKE else 'report_main.json'
    sname = 'flip_geom_smoke.npz' if SMOKE else 'flip_geom.npz'
    np.savez(os.path.join(OUT, sname), x1=x1, a=a, swing=swing,
             y_same=y_same, y_flip=y_flip, op_norm=op_norm, s_flip=s_flip,
             rand_rhos=rand_rhos, k=k, ok_idx=np.where(ok)[0])
    json.dump(report, open(os.path.join(OUT, rname), 'w', encoding='utf-8'),
              indent=1, default=float)
    log('GATES ' + json.dumps({kk: v.get('pass') if isinstance(v, dict) else v
                               for kk, v in report['gates'].items()},
                              default=str))
    log('VERDICT ' + verdict)
    log('g_f1 partial=%.3f p=%.2g | g_f2 rho=%.3f | g_f3 z=%.2f | g_l rho=%.3f'
        % (rf1, pf1, rf2, zf3, rl))
    return report


def _qwen_readout(m):
    md = m.MODELS['qwen']['dir']
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W_all = f.get_tensor('lm_head.weight').float().numpy()
        g_all = f.get_tensor('model.norm.weight').float().numpy()
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(md, local_files_only=True,
                                       trust_remote_code=True)
    cand = np.array([tq.encode(g_, add_special_tokens=False)[0]
                     for g_ in m.PARENTS])
    U = g_all[None, :].astype(np.float64) * W_all[cand].astype(np.float64)
    return U, m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    SMOKE = args.smoke
    if args.selftest:
        selftest()
    else:
        main_analysis()
