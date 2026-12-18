# -*- coding: utf-8 -*-
"""P4405 RAND BIMODALITY F-INTERACT (direction x sentence) TEST. Zero GPU.

Likelihood decomposition on P4370 c8 class outcomes: H0/dir/bin/add/full
(sentence-binned to avoid saturation), permutation-calibrated interaction,
and bimodality link (per-dir 1-maxfrac vs P4378 acc78).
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

RES = os.path.join(HERE, 'result', 'p4405_interact')
P37_RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P78_RES = os.path.join(HERE, 'result', 'p4378_rand_resid3')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4405_interact_PREREG_v1.md'), 'rb').read()).hexdigest()

N_RAND, N_DIR, N_BIN = 8, 32, 3
N_PERM = 200
SEED = 4405
G_PERM_P = 0.005
G_DIRDOM_RATIO = 20.0
G_LINK = 0.35
# frozen calibration
REF = dict(
    maindir_qwen=2731.2, maindir_gemma=3740.5,
    inter_qwen=222.6, inter_gemma=195.9,
    rho_qwen=0.4847, rho_gemma=0.8153,
    nullmed_qwen=34.8, nullmed_gemma=22.5)
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_rows(model):
    """returns dirs, sent-bins, classes arrays (valid rows only)."""
    z = np.load(os.path.join(P37_RES, f'raw_{model}.npz'))
    r40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = r40['ks'].astype(np.int64)
    dirs, sbs, ams = [], [], []
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        valid = np.argmax(base, axis=1) == ks
        marg = base.max(1) - np.sort(base, 1)[:, -2]
        mv = marg[valid]
        thr = np.quantile(mv, [1 / 3, 2 / 3])
        for k in range(N_RAND):
            am = z[f'{si}:r{k}_am'].astype(np.int64)
            for i in np.where(valid)[0]:
                dirs.append((si - 1) * N_RAND + k)
                sbs.append(int(np.searchsorted(thr, marg[i])))
                ams.append(int(am[i]))
    return (np.array(dirs), np.array(sbs), np.array(ams))


def build_ll(d, s, a):
    """returns dict of LL for H0/dir/bin/add/full."""
    n = len(a)
    idx = np.arange(n)
    pg = np.bincount(a, minlength=3) / n
    ll0 = float(np.sum(np.log(np.maximum(pg[a], 1e-9))))
    pd_ = np.zeros((N_DIR, 3))
    for dd in range(N_DIR):
        m = d == dd
        pd_[dd] = np.bincount(a[m], minlength=3) / m.sum()
    lld = float(np.sum(np.log(np.maximum(pd_[d, a], 1e-9))))
    pb = np.zeros((N_BIN, 3))
    for b in range(N_BIN):
        m = s == b
        pb[b] = np.bincount(a[m], minlength=3) / m.sum()
    lls = float(np.sum(np.log(np.maximum(pb[s, a], 1e-9))))
    padd = pd_[d] * pb[s] / pg
    padd = padd / padd.sum(1, keepdims=True)
    lla = float(np.sum(np.log(np.maximum(padd[idx, a], 1e-9))))
    pf = np.zeros((N_DIR * N_BIN, 3))
    key = d * N_BIN + s
    for kk in np.unique(key):
        m = key == kk
        pf[kk] = np.bincount(a[m], minlength=3) / m.sum()
    llf = float(np.sum(np.log(np.maximum(pf[key, a], 1e-9))))
    return dict(h0=ll0, dir=lld, bin=lls, add=lla, full=llf)


def selftest():
    rng = np.random.default_rng(3)
    # trap-1: pure direction effect (sent-bin independent) =>
    # overfit pseudo-interaction is nonzero (small-cell full model) but
    # must stay small relative to the direction main effect
    n = 4800
    d = rng.integers(0, N_DIR, n)
    s = rng.integers(0, N_BIN, n)
    # classes depend on dir only (explicitly polarized: mode = d%3)
    p_dir = np.full((N_DIR, 3), 0.075)
    p_dir[np.arange(N_DIR), np.arange(N_DIR) % 3] = 0.85
    a = np.array([rng.choice(3, p=p_dir[dd]) for dd in d])
    ll = build_ll(d, s, a)
    interact = ll['full'] - ll['add']
    maindir = ll['dir'] - ll['h0']
    assert maindir > 1500
    assert interact < 0.2 * maindir, (interact, maindir)
    # trap-2: saturated detection — direction perfectly predicts class
    a2 = d % 3
    ll2 = build_ll(d, s, a2)
    assert ll2['dir'] > ll2['h0'] + 300
    # trap-3: frozen refs
    for k, v in REF.items():
        assert abs(v - round(v, 4)) < 1e-12, k
    log('selftest PASS')


def smoke():
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(P37_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P78_RES, f'report_{mdl}.json'))
    d, s, a = load_rows('qwen')
    assert len(a) == len(d) == len(s)
    log('SMOKE PASS')


def main():
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    results, per_model = {}, {}
    for mdl in ('qwen', 'gemma'):
        d, s, a = load_rows(mdl)
        ll = build_ll(d, s, a)
        maindir = ll['dir'] - ll['h0']
        mainbin = ll['bin'] - ll['h0']
        inter = ll['full'] - ll['add']
        n_par_add = N_DIR * 2 + N_BIN * 2
        n_par_full = N_DIR * N_BIN * 2
        aic_add = -2 * ll['add'] + 2 * n_par_add
        aic_full = -2 * ll['full'] + 2 * n_par_full
        # permutation null (within-dir shuffling of sent-bin labels)
        null = []
        for _ in range(N_PERM):
            sp = s.copy()
            for dd in range(N_DIR):
                m = d == dd
                sp[m] = rng.permutation(s[m])
            llp = build_ll(d, sp, a)
            null.append(llp['full'] - llp['add'])
        null = np.array(null)
        perm_p = float((null >= inter).mean())
        # bimodality link
        p78 = json.load(open(os.path.join(P78_RES,
                                          f'report_{mdl}.json')))
        per_dir78 = {(x['si'], x['k']): x['acc'] for x in p78['per_dir']}
        z37 = np.load(os.path.join(P37_RES, f'raw_{mdl}.npz'))
        r40 = np.load(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        ks = r40['ks'].astype(np.int64)
        split, accs = [], []
        for si in range(1, 5):
            base = np.load(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))['base'].astype(
                np.float64)
            v = np.argmax(base, axis=1) == ks
            for k in range(N_RAND):
                am_d = z37[f'{si}:r{k}_am'].astype(np.int64)
                h = np.bincount(am_d[v], minlength=3)
                split.append(1 - h.max() / h.sum())
                accs.append(per_dir78[(si, k)])
        from scipy import stats as st
        rho = float(st.spearmanr(split, accs).statistic)
        per_model[mdl] = dict(
            main_dir=round(maindir, 1), main_bin=round(mainbin, 1),
            interact=round(inter, 1), null_med=round(float(np.median(null)), 1),
            null_q95=round(float(np.quantile(null, 0.95)), 1),
            perm_p=perm_p, rho=round(rho, 4),
            aic_add=round(aic_add, 1), aic_full=round(aic_full, 1),
            ratio_dir_bin=round(maindir / mainbin, 1))
        log(f'{mdl}: main(dir)={maindir:.1f} main(bin)={mainbin:.1f} '
            f'ratio={maindir/mainbin:.0f}x INTERACT={inter:.1f} '
            f'(null med {np.median(null):.1f} q95 {np.quantile(null,0.95):.1f} '
            f'p={perm_p:.3f}) rho={rho:.4f} '
            f'AIC add={aic_add:.1f} full={aic_full:.1f}')

    q, g = per_model['qwen'], per_model['gemma']
    g_perm = bool(q['perm_p'] < G_PERM_P and g['perm_p'] < G_PERM_P)
    g_minor = bool(q['aic_add'] < q['aic_full'] and g['aic_add'] < g['aic_full']
                   and q['ratio_dir_bin'] >= G_DIRDOM_RATIO
                   and g['ratio_dir_bin'] >= G_DIRDOM_RATIO)
    g_link = bool(abs(q['rho']) >= G_LINK and abs(g['rho']) >= G_LINK)
    if g_link and g_minor and g_perm:
        verdict = 'INTERACT_PRESENT_MINOR_BIMOD_DIRLEVEL'
    elif not g_minor:
        verdict = 'INTERACT_SUBSTANTIAL'
    else:
        verdict = 'BIMOD_UNEXPLAINED'
    # anchors
    a1 = (abs(q['main_dir'] - REF['maindir_qwen']) < 0.1
          and abs(g['main_dir'] - REF['maindir_gemma']) < 0.1)
    a2 = (abs(q['interact'] - REF['inter_qwen']) < 0.1
          and abs(g['interact'] - REF['inter_gemma']) < 0.1)
    a3 = (abs(q['rho'] - REF['rho_qwen']) < 1e-4
          and abs(g['rho'] - REF['rho_gemma']) < 1e-4)
    a4 = bool(q['perm_p'] < 0.005 and g['perm_p'] < 0.005)
    a5 = (abs(q['null_med'] - REF['nullmed_qwen']) < 0.5
          and abs(g['null_med'] - REF['nullmed_gemma']) < 0.5)
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_INTERACT_PERM=dict(passed=g_perm, gate='p<0.005 both'),
            G_INTERACT_MINOR=dict(passed=g_minor,
                                  gate='AIC_add<full & ratio>=20 both'),
            G_BIMOD_LINK=dict(passed=g_link, gate='|rho|>=0.35 both')),
        anchors=dict(A1_maindir_ok=bool(a1), A2_interact_ok=bool(a2),
                     A3_rho_ok=bool(a3), A4_perm_p_ok=bool(a4),
                     A5_nullmed_ok=bool(a5)),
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
