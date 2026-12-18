# -*- coding: utf-8 -*-
"""P4406 DIRECTION-LEVEL SPLIT DECIDER (rand class-split determiner).

Zero GPU. Questions: is per-direction class-split (1-maxfrac on P4370 c8
outcomes) predicted by direction geometry (P4375 five features) or by
sentence-bin structured interaction (per-dir binned KL, perm-calibrated)?
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4406_split_decider')
P37_RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4406_split_decider_PREREG_v1.md'), 'rb').read()).hexdigest()

N_RAND, N_DIR, N_BIN = 8, 32, 3
N_REP = 50
SEED = 4406
G_RHO = 0.36
G_P = 0.01
G_LINK = 0.35
G_PERM_RATIO = 5.0
G_PERM_COUNT = 15
# frozen calibration
REF = dict(
    geo_max_qwen=0.2053, geo_max_gemma=0.3510,
    rho_kl_qwen=0.6394, rho_kl_gemma=0.7494,
    kl_obs_qwen=6.8, kl_obs_gemma=3.5,
    kl_null_qwen=0.6, kl_null_gemma=0.2,
    kl_q95_qwen=3.8, kl_q95_gemma=3.0,
    cnt_qwen=20, cnt_gemma=18)
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def unit(v):
    return v / np.linalg.norm(v)


def pair_axes(model):
    import p4314_m2_subspace_race as M314
    import p4375_rand_geo as P75
    return P75.pair_axes(model)


def selftest():
    rng = np.random.default_rng(5)
    # trap-1: uniform class dist => split 0 and KL 0
    rows = [(0, 0)] * 30 + [(1, 0)] * 30 + [(2, 0)] * 30
    split = 1 - max(np.bincount([c for _, c in rows], minlength=3)) / 90
    assert abs(split) < 1e-12
    # trap-2: bin-conditioned distinct classes => KL large; pooled uniform
    # gives split 2/3 — KL carries structure info beyond a point mass
    rows = [(0, 0)] * 30 + [(1, 1)] * 30 + [(2, 2)] * 30
    h = np.bincount([c for _, c in rows], minlength=3)
    assert abs(1 - h.max() / 90 - 2 / 3) < 1e-12
    dirdist = h / 90
    kl = 0.0
    for b in range(3):
        kl += 30 * np.log(1.0 / dirdist[b])  # bin dist is a point mass
    assert kl > 50
    # trap-2b: split=0 forces KL=0 (point-mass marginal) — algebraic coupling
    rows2 = [(0, 1)] * 90
    assert abs(dir_kl(rows2)) < 1e-9
    # trap-3: frozen refs
    for k, v in REF.items():
        assert abs(v - round(v, 4)) < 1e-12, k
    log('selftest PASS')


def smoke():
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(P37_RES, f'raw_{mdl}.npz'))
    _, _, _, sp, rows_pd = load_outcomes('qwen')
    assert len(sp) == 32 and len(rows_pd) == 32
    log('SMOKE PASS')


def load_outcomes(model):
    """returns split (32,), and rows_per_dir {(si,k): [(bin, class), ...]}"""
    z = np.load(os.path.join(P37_RES, f'raw_{model}.npz'))
    r40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = r40['ks'].astype(np.int64)
    split, rows_pd = [], {}
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        valid = np.argmax(base, axis=1) == ks
        marg = base.max(1) - np.sort(base, 1)[:, -2]
        mv = marg[valid]
        thr = np.quantile(mv, [1 / 3, 2 / 3])
        for k in range(N_RAND):
            am = z[f'{si}:r{k}_am'].astype(np.int64)
            h = np.bincount(am[valid], minlength=3)
            split.append(1 - h.max() / h.sum())
            rows_pd[(si, k)] = [
                (int(np.searchsorted(thr, marg[i])), int(am[i]))
                for i in np.where(valid)[0]]
    return None, None, None, np.array(split), rows_pd


def geo_features(model):
    """P4375 five features per direction."""
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    paxes = pair_axes(model)
    feats = {k: [] for k in ('axproj_max', 'axproj_sum', 'pair_cos_max',
                             'u_inplane', 'dose_dir')}
    for si in range(1, 5):
        zs = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = zs['Hr'].astype(np.float64)
        D = zs['Hd'].astype(np.float64) - Hr
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        r40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
        ks = r40['ks'].astype(np.int64)
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        dbar = unit((D[valid] @ U_src.T).mean(0))
        for k in range(N_RAND):
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(
                rng.standard_normal((3, Hr.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            axp = np.abs(U_src @ u)
            pc = np.abs(paxes @ u)
            feats['axproj_max'].append(float(axp.max()))
            feats['axproj_sum'].append(float(axp.sum()))
            feats['pair_cos_max'].append(float(pc.max()))
            feats['u_inplane'].append(float(np.linalg.norm(U_src.T @ (U_src @ u))))
            feats['dose_dir'].append(float((u @ U_src.T) @ dbar))
    return feats


def dir_kl(rows):
    n = len(rows)
    dirdist = np.bincount([c for _, c in rows], minlength=3) / n
    ild = 0.0
    for b in range(N_BIN):
        rb = [c for bb, c in rows if bb == b]
        if len(rb) > 5:
            bd = np.bincount(rb, minlength=3) / len(rb)
            ild += len(rb) * np.sum(bd * np.log(np.maximum(
                bd, 1e-9) / np.maximum(dirdist, 1e-9)))
    return float(ild)


def main():
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    per_model = {}
    for mdl in ('qwen', 'gemma'):
        _, _, _, sp, rows_pd = load_outcomes(mdl)
        # geometry
        feats = geo_features(mdl)
        from scipy import stats as st
        geo_rho = {}
        for kk, v in feats.items():
            r = st.spearmanr(v, sp)
            geo_rho[kk] = dict(rho=round(float(r.statistic), 4),
                               p=float(r.pvalue))
        # KL obs + permutation null
        kl_obs = [dir_kl(rows_pd[(si, k)])
                  for si in range(1, 5) for k in range(N_RAND)]
        kl_null = []
        for key, rows in rows_pd.items():
            bins = [b for b, _ in rows]
            cls = [c for _, c in rows]
            for _ in range(N_REP):
                sbp = rng.permutation(bins)
                kl_null.append(dir_kl(list(zip(sbp.tolist(), cls))))
        kl_null = np.array(kl_null)
        r_kl = st.spearmanr(kl_obs, sp)
        cnt = int(sum(1 for v in kl_obs
                      if v > np.quantile(kl_null, 0.95)))
        per_model[mdl] = dict(
            geo_rho=geo_rho,
            geo_max_abs=round(max(abs(v['rho'])
                                  for v in geo_rho.values()), 4),
            geo_sig_any=bool(any(abs(v['rho']) >= G_RHO and v['p'] < G_P
                                 for v in geo_rho.values())),
            rho_kl=round(float(r_kl.statistic), 4),
            p_kl=float(r_kl.pvalue),
            kl_obs_med=round(float(np.median(kl_obs)), 1),
            kl_null_med=round(float(np.median(kl_null)), 1),
            kl_null_q95=round(float(np.quantile(kl_null, 0.95)), 1),
            cnt_over_q95=cnt)
        m = per_model[mdl]
        log(f'{mdl}: geo max|rho|={m["geo_max_abs"]} '
            f'(sig_any={m["geo_sig_any"]}) rho(KL,split)={m["rho_kl"]} '
            f'KL obs med={m["kl_obs_med"]} null {m["kl_null_med"]} '
            f'(q95 {m["kl_null_q95"]}) over-q95 {cnt}/32')

    q, g = per_model['qwen'], per_model['gemma']
    g_geo = bool(not q['geo_sig_any'] and not g['geo_sig_any'])
    g_struct = bool(abs(q['rho_kl']) >= G_LINK and abs(g['rho_kl']) >= G_LINK)
    g_perm = bool(q['kl_obs_med'] / max(q['kl_null_med'], 0.05) >= G_PERM_RATIO
                  and g['kl_obs_med'] / max(g['kl_null_med'], 0.05) >= G_PERM_RATIO
                  and q['cnt_over_q95'] >= G_PERM_COUNT
                  and g['cnt_over_q95'] >= G_PERM_COUNT)
    if g_geo and g_struct and g_perm:
        verdict = 'SPLIT_INTERACTION_STRUCTURED_NO_GEO'
    elif g_geo and not g_struct:
        verdict = 'SPLIT_NO_GEO_NO_STRUCT'
    else:
        verdict = 'SPLIT_GEO_PREDICTOR'
    # anchors
    a1 = (abs(q['geo_max_abs'] - REF['geo_max_qwen']) < 1e-4
          and abs(g['geo_max_abs'] - REF['geo_max_gemma']) < 1e-4)
    a2 = (abs(q['rho_kl'] - REF['rho_kl_qwen']) < 1e-4
          and abs(g['rho_kl'] - REF['rho_kl_gemma']) < 1e-4)
    a3 = (abs(q['kl_obs_med'] - REF['kl_obs_qwen']) < 0.1
          and abs(g['kl_obs_med'] - REF['kl_obs_gemma']) < 0.1)
    a4 = (abs(q['kl_null_med'] - REF['kl_null_qwen']) < 0.1
          and abs(g['kl_null_med'] - REF['kl_null_gemma']) < 0.1
          and abs(q['kl_null_q95'] - REF['kl_q95_qwen']) < 0.1
          and abs(g['kl_null_q95'] - REF['kl_q95_gemma']) < 0.1)
    a5 = (q['cnt_over_q95'] == REF['cnt_qwen']
          and g['cnt_over_q95'] == REF['cnt_gemma'])
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_GEO_FAIL=dict(passed=g_geo, gate='no feature |rho|>=0.36 & p<0.01 both'),
            G_KL_STRUCT=dict(passed=g_struct, gate='|rho(KL,split)|>=0.35 both'),
            G_KL_PERM=dict(passed=g_perm, gate='obs/null>=5 & cnt>=15/32 both')),
        anchors=dict(A1_geo_ok=bool(a1), A2_rho_ok=bool(a2),
                     A3_klobs_ok=bool(a3), A4_klnull_ok=bool(a4),
                     A5_cnt_ok=bool(a5)),
        per_model=per_model)
    with open(os.path.join(RES, 'report.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}  anchors={report["anchors"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
