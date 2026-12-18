# -*- coding: utf-8 -*-
"""P4404 RAND-ARM READOUT-NONLINEARITY DOSE TEST (F-NLIN second trial).

Device verbatim reuse of P4370 (direction rng 43700+si*100+k, full-dim u,
Hr + gamma*D0MED*u). New ladder gamma in {1,2,4}; gamma=8 recomputed and
bit-compared to P4370 raw as device anchor. Linear readout implies
Delta(gamma) ∝ gamma; doubling-deviation measures readout nonlinearity.
Link test: per-dir nonlinearity vs P4378 per_dir acc78 bimodality.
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

RES = os.path.join(HERE, 'result', 'p4404_rand_nlin')
P37_RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P78_RES = os.path.join(HERE, 'result', 'p4378_rand_resid3')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4404_rand_nlin_PREREG_v1.md'), 'rb').read()).hexdigest()

D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
N_RAND = 8
GAMMAS = (1.0, 2.0, 4.0)
G_NLIN = 0.10
G_MODESPEC = 2.0
G_LINK = 0.35
G_LEVEL = 0.10
# frozen calibration (round4)
REF = dict(nl_hi_qwen=0.2944, nl_hi_gemma=0.1475,
           nl_med_qwen=0.4760, nl_med_gemma=0.1029,
           rho_qwen=-0.1472, rho_gemma=-0.2604,
           bimod_mid_diff=-0.0863)
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def _median_ratio_nl(D_lo, D_hi, g_lo, g_hi):
    """per-class median of |Delta_hi/g_hi - pred|/(|pred|+eps) where
    pred = Delta_lo/g_lo (extrapolated-predicted magnitude denominator,
    recon caliber)."""
    vals = []
    for c in range(3):
        pred = D_lo[:, c] / g_lo
        r = np.abs(D_hi[:, c] / g_hi - pred) / (np.abs(pred) + 1e-9)
        vals.append(float(np.median(r)))
    return vals


def dir_nl(D1, D2, D4):
    """PREREG nl_lo definition: per-dir nl = mean over {r21, r42} of
    per-class medians (3 classes each) -> mean of 2 lists' medians."""
    r21 = _median_ratio_nl(D1, D2, 1.0, 2.0)
    r42 = _median_ratio_nl(D2, D4, 2.0, 4.0)
    return float(np.mean(r21 + r42))


def dir_nl_hi(D1, D4, mask_min=1.0):
    """large-signal subset: per-element mask |Delta(1)_c| > mask_min;
    nl = single median over all selected (row,class) elements of
    |D4/4 - D1|/(|D1|+eps) (recon caliber)."""
    m = np.abs(D1) > mask_min
    if m.sum() < 10:
        return None
    return float(np.median(
        np.abs(D4[m] / 4.0 - D1[m]) / (np.abs(D1[m]) + 1e-9)))


def selftest():
    # trap-1: exactly linear dose response => nl == 0
    rng = np.random.default_rng(7)
    d1 = rng.standard_normal((50, 3))
    assert abs(dir_nl(d1, 2 * d1, 4 * d1)) < 1e-12
    # trap-2: doubling consistency helper identity
    v = _median_ratio_nl(2 * d1, 4 * d1, 2.0, 4.0)
    assert max(abs(x) for x in v) < 1e-12
    # trap-3: nonlinear readout (saturating) => nl > 0
    sat = lambda x: np.tanh(x)
    a1, a2, a4 = sat(d1), sat(2 * d1), sat(4 * d1)
    assert dir_nl(a1, a2, a4) > 0.05
    # trap-4: frozen refs round4
    for k, val in REF.items():
        assert abs(val - round(val, 4)) < 1e-12, k
    # trap-5: nl_hi mask semantics
    d1h = np.vstack([3 * np.ones((20, 3)), 0.1 * np.ones((30, 3))])
    d4h = np.vstack([12 * np.ones((20, 3)), 0.4 * np.ones((30, 3))])
    sel = np.abs(d1h).max(axis=1) > 1.0
    assert sel.sum() == 20
    # perfectly linear on selected rows => nl_hi ~ 0
    assert abs(dir_nl_hi(d1h, d4h)) < 1e-9
    log('selftest PASS')


def smoke():
    z = np.load(os.path.join(P38_RES, 'states_qwen_step1.npz'))
    assert z['Hr'].ndim == 2
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(
            P37_RES, f'raw_{mdl}.npz'))
        p78 = json.load(open(os.path.join(P78_RES, f'report_{mdl}.json')))
        assert len(p78['per_dir']) == 32
    log('SMOKE PASS')


def collect(model):
    """ladder gamma {1,2,4} + gamma=8 device-anchor recompute."""
    np.random.seed(4404)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    mod = __import__(P19.ENGINE_BY_MODEL[model], fromlist=['x'])
    m = mod.Engine()
    store = {}
    dev_max = 0.0
    z37 = np.load(os.path.join(P37_RES, f'raw_{model}.npz'))
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        for k in range(N_RAND):
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(
                rng.standard_normal((3, Hr.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            for g in GAMMAS:
                Hp = Hr + (g * D0MED_REF[model]) * u
                lg = P19.cls_logits_batch(m, Hp.astype(np.float32),
                                          tok_ids)
                store[f'{si}:r{k}_g{int(g)}_logits'] = \
                    lg.astype(np.float32)
            # device anchor arm
            Hp8 = Hr + (8.0 * D0MED_REF[model]) * u
            lg8 = P19.cls_logits_batch(m, Hp8.astype(np.float32), tok_ids)
            store[f'{si}:r{k}_g8_logit_anchor'] = lg8.astype(np.float32)
            ref8 = z37[f'{si}:r{k}_logits'].astype(np.float64)
            dev_max = max(dev_max, float(np.abs(
                store[f'{si}:r{k}_g8_logit_anchor'].astype(np.float64)
                - ref8).max()))
        log(f'{model} step{si} done (dev_max so far {dev_max:.3e})')
    m.close()
    return store, dev_max


def analyze(model, store, dev_max):
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    p78 = json.load(open(os.path.join(P78_RES, f'report_{model}.json')))
    per_dir78 = {(d['si'], d['k']): d['acc'] for d in p78['per_dir']}
    nl_list, nlhi_list, acc_list = [], [], []
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(
            np.float64)
        valid = np.argmax(base, axis=1) == ks
        for k in range(N_RAND):
            L = {g: store[f'{si}:r{k}_g{g}_logits'].astype(np.float64)
                 for g in (1, 2, 4)}
            D = {g: (L[g] - base)[valid] for g in (1, 2, 4)}
            nl_list.append(dir_nl(D[1], D[2], D[4]))
            nlhi_list.append(dir_nl_hi(D[1], D[4]))
            acc_list.append(per_dir78[(si, k)])
    nl = np.round(np.array(nl_list), 4)   # round4 then rank (recon caliber)
    nlhi = np.array([v for v in nlhi_list if v is not None])
    ac = np.array(acc_list)
    from scipy import stats as st
    rho, pval = st.spearmanr(nl, ac)
    bimod = (ac < 0.25) | (ac > 0.75)
    diff = float(np.median(nl[bimod]) - np.median(nl[~bimod]))
    out = dict(
        nl_med=round(float(np.median(nl)), 4),
        nl_hi_med=round(float(np.median(nlhi)), 4),
        rho=round(float(rho), 4), pval=float(pval),
        bimod_rows=int(bimod.sum()),
        nl_bimod=round(float(np.median(nl[bimod])), 4),
        nl_mid=round(float(np.median(nl[~bimod])), 4),
        bimod_mid_diff=round(diff, 4))
    log(f'{model}: nl_med={out["nl_med"]} nl_hi={out["nl_hi_med"]} '
        f'rho={out["rho"]} (p={pval:.3g}) bimod={out["bimod_rows"]}/32 '
        f'diff={out["bimod_mid_diff"]}')
    return out, dev_max


def main():
    os.makedirs(RES, exist_ok=True)
    results, anchors = {}, {}
    raw_out = {}
    for mdl in ('qwen', 'gemma'):
        store, dev_max = collect(mdl)
        raw_out.update({f'{mdl}:{k}': v for k, v in store.items()})
        anchors[f'A1_dev_{mdl}'] = round(dev_max, 10)
        anchors[f'A1_ok_{mdl}'] = bool(dev_max == 0.0)
        st_, _ = analyze(mdl, store, dev_max)
        results[mdl] = st_
    np.savez_compressed(os.path.join(RES, 'raw.npz'),
                        prereg_sha=PREREG_SHA, **raw_out)

    # anchors vs frozen refs
    a2_ok = abs(results['qwen']['nl_hi_med'] - REF['nl_hi_qwen']) < 1e-4
    a3_ok = abs(results['gemma']['nl_hi_med'] - REF['nl_hi_gemma']) < 1e-4
    a4_ok = (abs(results['qwen']['rho'] - REF['rho_qwen']) < 1e-4
             and abs(results['gemma']['rho'] - REF['rho_gemma']) < 1e-4)
    anchors.update(A2_nl_hi_qwen_ok=bool(a2_ok),
                   A3_nl_hi_gemma_ok=bool(a3_ok),
                   A4_rho_ok=bool(a4_ok))

    g_nlin = bool(results['qwen']['nl_hi_med'] >= G_NLIN
                  and results['gemma']['nl_hi_med'] >= G_NLIN)
    ratio = results['qwen']['nl_med'] / results['gemma']['nl_med']
    g_modespec = bool(ratio >= G_MODESPEC)
    g_link = bool(abs(results['qwen']['rho']) >= G_LINK
                  or abs(results['gemma']['rho']) >= G_LINK)
    g_level = bool(abs(results['qwen']['bimod_mid_diff']) >= G_LEVEL
                   and results['qwen']['bimod_mid_diff'] > 0)
    if g_link:
        verdict = 'NLIN_DRIVES_BIMOD'
    elif g_nlin:
        verdict = 'NLIN_MODESPEC_NOT_BIMOD_DRIVER'
    else:
        verdict = 'NLIN_DOSELINEAR'
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_NLIN_EXISTS=dict(passed=g_nlin, gate='both nl_hi>=0.10',
                               qwen=results['qwen']['nl_hi_med'],
                               gemma=results['gemma']['nl_hi_med']),
            G_NLIN_MODESPEC=dict(passed=g_modespec, gate='ratio>=2',
                                 ratio=round(ratio, 4)),
            G_BIMOD_LINK=dict(passed=g_link, gate='|rho|>=0.35 any model',
                              rho_qwen=results['qwen']['rho'],
                              rho_gemma=results['gemma']['rho']),
            G_BIMOD_LEVEL=dict(passed=g_level,
                               gate='bimod-mid diff>=0.10 & >0',
                               diff=results['qwen']['bimod_mid_diff'])),
        anchors=anchors,
        per_model=results)
    with open(os.path.join(RES, 'report.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}')
    log(f'  anchors: {anchors}')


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
