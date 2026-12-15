#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4224 COMP_SUBSPACE_LOCATE — qwen op-complement regeneration subspace location.

Zero-GPU analysis on P4222 frozen artifacts:
  - SVD of op complement matrix C (36x5120) -> components u_k
  - Spearman(per-entity L39 regeneration, x_k=comp_op.u_k)
  - random orthonormal basis control within span(C)
  - killed-arm dissociation (comp_only delta alignment)
  - gold_swap replication, glm secondary panel
Gates preregistered in result/p4224_comp_subspace/PREREG_v1.md.
"""
import os
import sys
import json
import argparse
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, 'glm5', 'result', 'p4222_complement_intervention')
OUT = os.path.join(HERE, 'result', 'p4224_comp_subspace')

SMOKE = False
RNG_SEED = 4224
N_RAND_BASIS = 200
# frozen from P4222 report_main.json (qwen g_d2a kill criterion)
KILL_GATE = 0.78015
G_S1_RHO = 0.40
G_S1_P = 0.01
G_S2_Z = 2.0
G_S4_RHO = 0.30
COS_RATIO = 0.5


def log(msg):
    print(msg, flush=True)


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def load_inputs():
    vz = np.load(os.path.join(SRC, 'qwen_vectors.npz'))
    pz = np.load(os.path.join(SRC, 'qwen_profiles.npz'))
    sz = np.load(os.path.join(SRC, 'qwen_states.npz'), allow_pickle=True)
    return vz, pz, sz


def build_decomp(U):
    G = U @ U.T
    Ginv = np.linalg.inv(G)
    return (lambda v: Ginv @ (U @ v)), (lambda c: U.T @ c)


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0, 1.0
    r = stats.spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def partial_spearman(x, y, z):
    """Rank-residual partial correlation controlling z."""
    rx = stats.rankdata(x).astype(np.float64)
    ry = stats.rankdata(y).astype(np.float64)
    rz = stats.rankdata(z).astype(np.float64)
    bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(bx) == 0 or np.std(by) == 0:
        return 0.0, 1.0
    r = stats.pearsonr(bx, by)
    return float(r[0]), float(r[1])


def random_basis_in_span(C, rng, n_basis):
    """Random orthonormal bases within row space of C (span of C rows)."""
    _, _, VtC = np.linalg.svd(C, full_matrices=False)
    rank = int(VtC.shape[0])
    bases = []
    for _ in range(n_basis):
        g = rng.standard_normal(C.shape)
        # project rows into row space of C
        g = (VtC.T @ (VtC @ g.T)).T
        # orthonormalize within the row space via SVD (Vt rows orthonormal)
        _, _, Vt = np.linalg.svd(g, full_matrices=False)
        bases.append(Vt[:rank])
    return bases, VtC


def selftest():
    res = {}
    rng = np.random.default_rng(RNG_SEED)
    # s1: complement construction identity on synthetic data
    U = rng.standard_normal((7, 64))
    coords, sub = build_decomp(U)
    v = rng.standard_normal((5, 64)) * 3
    c = np.array([coords(vi) for vi in v])
    comp = v - np.array([sub(ci) for ci in c])
    dev = float(np.abs(np.array([coords(ci) for ci in comp])).max())
    assert dev < 1e-10, f's1 comp coords nonzero {dev}'
    res['s1'] = dev
    # s2: SVD orthogonality + coefficient recovery
    C = comp
    Uc, sv, Vt = np.linalg.svd(C, full_matrices=False)
    assert np.abs(Uc @ Uc.T - np.eye(Uc.shape[0])).max() < 1e-10
    x = C @ Vt.T  # coefficients on components
    recon = sum(np.outer(x[:, k], Vt[k]) for k in range(Vt.shape[0]))
    err = float(np.abs(recon - C).max())
    assert err < 1e-8, f's2 svd reconstruct {err}'
    res['s2'] = err
    # s3: random basis stays in row space of C and orthonormal
    bases, Vt3 = random_basis_in_span(C, rng, 3)
    q = bases[0]
    assert np.abs(q @ q.T - np.eye(q.shape[0])).max() < 1e-10
    # off-span energy: rows orthogonal to C's row space beyond rank
    null = Vt3[q.shape[0]:]
    if null.size:
        e = float(np.abs(q @ null.T).max())
        assert e < 1e-8, f's3 random basis leaves span {e}'
    # s3b: random basis rows are 5120-dim (state dim), matching C
    assert q.shape == C.shape, f's3 shape {q.shape} vs {C.shape}'
    res['s3'] = 0.0
    # s4: spearman/partial on synthetic monotone data
    xx = np.arange(20, dtype=np.float64)
    yy = xx * 2 + rng.normal(0, 0.1, 20)
    r, p = spearman(xx, yy)
    assert r > 0.99 and p < 1e-10
    zz = rng.normal(0, 1, 20)
    rp, pp = partial_spearman(xx, yy, zz)
    assert rp > 0.9, f's4 partial broke monotone {rp}'
    res['s4'] = rp
    # s5: gate branches both reachable (constant target -> FAIL path)
    r0, p0 = spearman(xx, np.zeros(20))
    assert p0 == 1.0
    res['s5'] = p0
    log('SELFTEST OK ' + json.dumps({k: (round(v, 12) if isinstance(v, float) else v)
                                     for k, v in res.items()}))
    return res


def main_analysis():
    os.makedirs(OUT, exist_ok=True)
    vz, pz, sz = load_inputs()
    report = {'phase': 4224, 'smoke': SMOKE, 'gates': {}, 'verdict': {},
              'secondary': {}, 'descriptive': {}}

    # rebuild U exactly as P4222 analyze did (lm_head x norm) — reuse its
    # module config to guarantee bit-identical paths
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'p4222', os.path.join(BASE, 'glm5', 'p4222_complement_intervention.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    PARENTS = m.PARENTS
    md = m.MODELS['qwen']['dir']
    log(f'[model] {md}')
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        g = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(md, local_files_only=True,
                                       trust_remote_code=True)
    cand_ids = np.array([tq.encode(g_, add_special_tokens=False)[0]
                         for g_ in PARENTS])
    U = g[None, :] * W[cand_ids]
    coords, sub = build_decomp(U)

    ops = vz['ops'].astype(np.float64)          # (36, 5120)
    n = ops.shape[0]
    c_all = np.array([coords(vi) for vi in ops])
    comp_op = ops - np.array([sub(ci) for ci in c_all])
    # construction assertion
    c_check = np.array([coords(vi) for vi in comp_op])
    dev = float(np.abs(c_check).max())
    report['descriptive']['comp_coords_zero_max'] = dev
    assert dev < 1e-10, f'comp not in complement {dev}'
    comp_norm = np.linalg.norm(comp_op, axis=1)
    op_norm = np.linalg.norm(ops, axis=1)
    report['descriptive']['comp_frac_med'] = float(
        np.median(comp_norm / op_norm))

    # SVD
    Uc, sv, Vt = np.linalg.svd(comp_op, full_matrices=False)
    xk = comp_op @ Vt.T          # (36, 36) coefficients
    report['descriptive']['sv'] = [float(s) for s in sv[:12]]
    tot = float((sv ** 2).sum())
    report['descriptive']['participation_ratio'] = float(
        (sv[0] ** 2) / tot)
    report['descriptive']['energy_top6_frac'] = float(
        (sv[:6] ** 2).sum() / tot)

    # per-entity targets
    L = 39
    y_same = pz[f'same_2.0_L{L}_max6'] - pz[f'rand_2.0_L{L}_max6']
    y_gs = pz[f'gold_swap_2.0_L{L}_max6'] - pz[f'rand_2.0_L{L}_max6']
    y_co = pz[f'comp_only_2.0_L{L}_max6'] - pz[f'rand_2.0_L{L}_max6']
    y34 = pz[f'same_2.0_L34_max6'] - pz[f'rand_2.0_L34_max6']

    # ---- G-S1: primary correlation -------------------------------------
    rho1, p1 = spearman(y_same, xk[:, 0])
    rho1p, p1p = partial_spearman(y_same, xk[:, 0], comp_norm)
    report['gates']['g_s1'] = {
        'rho': rho1, 'p': p1, 'rho_partial_norm': rho1p,
        'pass': bool(abs(rho1) >= G_S1_RHO and p1 < G_S1_P)}
    rhos_all = {}
    for k in range(1, 13):
        r_k, p_k = spearman(y_same, xk[:, k - 1])
        rhos_all[k] = {'rho': r_k, 'p': p_k}
    report['secondary']['rho_k1_k12'] = rhos_all
    report['secondary']['rho_L34_k1'] = spearman(y34, xk[:, 0])

    # ---- G-S2: random-basis control -------------------------------------
    rng = np.random.default_rng(RNG_SEED)
    bases, _ = random_basis_in_span(comp_op, rng, N_RAND_BASIS)
    rand_rhos = []
    for q in bases:
        xr = comp_op @ q[0]          # first vector of each random basis
        r_r, _ = spearman(y_same, xr)
        rand_rhos.append(abs(r_r))
    rand_rhos = np.array(rand_rhos)
    mu, sd = float(rand_rhos.mean()), float(rand_rhos.std())
    z1 = (abs(rho1) - mu) / (sd + 1e-12)
    report['gates']['g_s2'] = {
        'rand_mean_abs_rho': mu, 'rand_std': sd, 'z_top1': float(z1),
        'rand_max_abs_rho': float(rand_rhos.max()),
        'pass': bool(z1 >= G_S2_Z)}
    # spread diagnosis: median random basis predictive?
    med_rand = float(np.median(rand_rhos))

    # ---- G-S3: killed-arm dissociation ----------------------------------
    kill_ok = bool(abs(float(np.median(y_co))) <= KILL_GATE)
    # delta directions in state space: normalize h difference vs u_1
    szs = np.load(os.path.join(SRC, 'qwen_states.npz'), allow_pickle=True)
    eps = float(m.MODELS['qwen']['eps'])
    hb = szs['h39_base'].astype(np.float64)
    report['gates']['g_s3'] = {'kill_med_ok': kill_ok}
    for arm, tag in (('same_2.0', 'same'), ('comp_only_2.0', 'co')):
        ha = szs[f'h39_{arm}'].astype(np.float64)
        d = rmsn(ha, eps) - rmsn(hb, eps)
        dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        cos_u1 = dn @ Vt[0]
        report['descriptive'][f'cos_u1_{tag}_L39_med'] = float(
            np.median(cos_u1))
        report['descriptive'][f'cos_u1_{tag}_L39_absmed'] = float(
            np.median(np.abs(cos_u1)))
    ratio = (report['descriptive']['cos_u1_co_L39_absmed'] /
             (report['descriptive']['cos_u1_same_L39_absmed'] + 1e-12))
    report['gates']['g_s3']['cos_ratio'] = float(ratio)
    report['gates']['g_s3']['pass'] = bool(kill_ok and ratio < COS_RATIO)

    # ---- G-S4: gold_swap replication ------------------------------------
    rho4, p4 = spearman(y_gs, xk[:, 0])
    report['gates']['g_s4'] = {
        'rho': rho4, 'p': p4,
        'same_sign': bool(np.sign(rho4) == np.sign(rho1)),
        'pass': bool(abs(rho4) >= G_S4_RHO and
                     np.sign(rho4) == np.sign(rho1))}

    # ---- verdict ---------------------------------------------------------
    med_rand_z = (med_rand - mu) / (sd + 1e-12)
    if report['gates']['g_s1']['pass'] and report['gates']['g_s2']['pass']:
        verdict = 'CARRIER_TOPSVD'
    elif not report['gates']['g_s1']['pass'] and med_rand >= 0.30:
        # random directions in span(C) similarly predictive -> membership
        verdict = 'SPREAD_SUBSPACE'
    else:
        verdict = 'NO_LINEAR_CARRIER'
    report['verdict'] = {'name': verdict,
                         'med_rand_abs_rho': med_rand,
                         'med_rand_z': float(med_rand_z),
                         'g_s1': report['gates']['g_s1']['pass'],
                         'g_s2': report['gates']['g_s2']['pass'],
                         'g_s3': report['gates']['g_s3']['pass'],
                         'g_s4': report['gates']['g_s4']['pass']}

    # ---- glm secondary panel (needs its own U, hidden 4096) --------------
    vzg = np.load(os.path.join(SRC, 'glm_vectors.npz'))
    pzg = np.load(os.path.join(SRC, 'glm_profiles.npz'))
    mdg = m.MODELS['glm']['dir']
    idxg = json.load(open(mdg + '/model.safetensors.index.json',
                          encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(mdg, idxg['lm_head.weight']),
                   framework='pt') as f:
        Wg_all = f.get_tensor('lm_head.weight').float().numpy()
        gg_all = f.get_tensor('model.norm.weight').float().numpy()
    tqg = AutoTokenizer.from_pretrained(mdg, local_files_only=True,
                                        trust_remote_code=True)
    candg = np.array([tqg.encode(g_, add_special_tokens=False)[0]
                      for g_ in PARENTS])
    Ug = gg_all[None, :].astype(np.float64) * Wg_all[candg].astype(np.float64)
    del Wg_all, gg_all
    coordsg, subg = build_decomp(Ug)
    opsg = vzg['ops'].astype(np.float64)
    c_g = np.array([coordsg(vi) for vi in opsg])
    comp_g = opsg - np.array([subg(ci) for ci in c_g])
    _, _, Vtg = np.linalg.svd(comp_g, full_matrices=False)
    xg = comp_g @ Vtg.T
    yg = pzg['mod_flip_2.0_L39_max6'] - pzg['rand_2.0_L39_max6']
    rg, pg = spearman(yg, xg[:, 0])
    report['secondary']['glm'] = {
        'rho_flip_vs_topsvd': rg, 'p': pg,
        'note': 'glm carrier=cand row coords (P4222); weak/null expected'}
    # trajectory of y-x1 correlation across layers (qwen same arm)
    traj = {}
    for l in range(34, 40):
        yl = pz[f'same_2.0_L{l}_max6'] - pz[f'rand_2.0_L{l}_max6']
        traj[l] = spearman(yl, xk[:, 0])
    report['secondary']['rho_L34_L39_traj'] = {
        str(k): v for k, v in traj.items()}

    # persist
    rname = 'report_smoke.json' if SMOKE else 'report_main.json'
    sname = 'subspace_analysis_smoke.npz' if SMOKE else 'subspace_analysis.npz'
    np.savez(os.path.join(OUT, sname),
             xk=xk, sv=sv, Vt=Vt[:12], y_same=y_same, y_gs=y_gs, y_co=y_co,
             rand_rhos=rand_rhos, comp_norm=comp_norm)
    json.dump(report, open(os.path.join(OUT, rname), 'w',
                           encoding='utf-8'), indent=1, default=float)
    log('GATES ' + json.dumps({k: v.get('pass') if isinstance(v, dict) else v
                               for k, v in report['gates'].items()},
                              default=str))
    log('VERDICT ' + verdict)
    log('g_s1 rho=%.3f p=%.2g | g_s2 z=%.2f rand_mu=%.3f | g_s4 rho=%.3f' % (
        rho1, p1, z1, mu, rho4))
    return report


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
