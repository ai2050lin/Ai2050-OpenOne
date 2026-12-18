# -*- coding: utf-8 -*-
"""P4396 MEP THRESH TAU CAUSAL FIT — τ 阶跃 vs 连续竞争模型比较（零 GPU）."""
import argparse
import json
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4396_tau_fit')
P88_RES = os.path.join(HERE, 'result', 'p4388_weak_share_reg')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = '62547da4d5dec716bf00b04adb6fb1225fcb045bcc0b0182340d5f11107c1f06'

EP = 1
STEPS = (1, 2, 3, 4)
CV_SEED = 4396
CV_FOLDS = 5
TAU_GRID = np.arange(0, 8.5, 0.5)
G_CV = 5.0     # CV LL tie gate
G_AIC = 2.0    # AIC tie gate
# frozen calibration
REF = dict(n=230, keep=0.8174, tau4_hi=0.9571, tau4_lo=0.6000,
           cv_m1=-87.54, cv_m2=-88.08, aic_m1=176.68, aic_m2=176.72)


def log(msg):
    print(msg, flush=True)


def load_rows():
    z = np.load(os.path.join(P88_RES, 'raw_qwen.npz'))
    y = z['ax2+_g8_y']
    meps, keeps, steps = [], [], []
    for s in STEPS:
        b = np.load(os.path.join(
            P42_RES, f'base_qwen_step{s}.npz'))['base'].astype(np.float64)
        amb = np.argmax(b, axis=1)
        oth = b.copy()
        oth[np.arange(156), EP] = -1e9
        mep = b[np.arange(156), EP] - oth.max(axis=1)
        sl = slice(156 * (s - 1), 156 * s)
        mgrp = amb == EP
        meps.append(mep[mgrp])
        keeps.append(y[sl][mgrp])
        steps.append(np.full(int(mgrp.sum()), s))
    return (np.concatenate(meps).astype(float),
            np.concatenate(keeps).astype(float),
            np.concatenate(steps))


def llf(p, kk):
    return float(np.sum(kk * np.log(p + 1e-12)
                        + (1 - kk) * np.log(1 - p + 1e-12)))


def fit_step(m_tr, k_tr, min_n=10):
    best = None
    for tau in TAU_GRID:
        hi = m_tr >= tau
        if hi.sum() < min_n or (~hi).sum() < min_n:
            continue
        p_tr = np.where(m_tr >= tau, k_tr[hi].mean(), k_tr[~hi].mean())
        l = llf(np.clip(p_tr, 1e-6, 1 - 1e-6), k_tr)
        if best is None or l > best[0]:
            best = (l, float(tau))
    return best[1]


def pred_step(m_te, m_tr, k_tr, tau):
    hi_tr = m_tr >= tau
    r_hi = k_tr[hi_tr].mean()
    r_lo = k_tr[~hi_tr].mean()
    return np.clip(np.where(m_te >= tau, r_hi, r_lo), 1e-6, 1 - 1e-6)


def selftest():
    # toy llf
    p = np.array([0.9, 0.1])
    kk = np.array([1.0, 0.0])
    assert abs(llf(p, kk) - 2 * np.log(0.9)) < 1e-9
    # toy step fit: perfect split at 2 (small n, min_n=1)
    m = np.array([1.0, 1.5, 3.0, 4.0])
    k = np.array([0.0, 0.0, 1.0, 1.0])
    tau = fit_step(m, k, min_n=1)
    assert tau == 2.0, tau
    # calibration anchors
    assert abs(REF['keep'] - 0.8174) < 5e-5
    log('selftest PASS')


def smoke():
    m, k, stp = load_rows()
    assert len(m) == 230
    hi = m >= 4
    assert abs(float(k[hi].mean()) - REF['tau4_hi']) < 5e-5
    assert abs(float(k[~hi].mean()) - REF['tau4_lo']) < 5e-5
    log('SMOKE PASS')


def main(model):
    assert model == 'qwen'
    os.makedirs(RES, exist_ok=True)
    warnings.filterwarnings('ignore')
    from sklearn.linear_model import LogisticRegression
    m, k, stp = load_rows()
    n = len(m)
    # in-sample fits
    lr = LogisticRegression(C=1e6).fit(m.reshape(-1, 1), k)
    p2 = lr.predict_proba(m.reshape(-1, 1))[:, 1]
    ll2 = llf(p2, k)
    tau_ins = fit_step(m, k)
    p1 = pred_step(m, m, k, tau_ins)
    ll1 = llf(p1, k)
    ll0 = llf(np.full(n, k.mean()), k)
    aic1 = 2 * 3 - 2 * ll1
    aic2 = 2 * 2 - 2 * ll2
    # CV
    rng = np.random.default_rng(CV_SEED)
    idx = rng.permutation(n)
    folds = np.array_split(idx, CV_FOLDS)
    cv1 = cv2 = 0.0
    fold_tab, tau_stars = [], []
    for f in range(CV_FOLDS):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(CV_FOLDS) if g != f])
        tau = fit_step(m[tr], k[tr])
        tau_stars.append(tau)
        pv1 = pred_step(m[te], m[tr], k[tr], tau)
        l1 = llf(pv1, k[te])
        lrs = LogisticRegression(C=1e6).fit(m[tr].reshape(-1, 1), k[tr])
        pv2 = np.clip(lrs.predict_proba(m[te].reshape(-1, 1))[:, 1],
                      1e-6, 1 - 1e-6)
        l2 = llf(pv2, k[te])
        cv1 += l1
        cv2 += l2
        fold_tab.append(dict(fold=f, tau_star=tau,
                             ll_m1=round(l1, 4), ll_m2=round(l2, 4)))
    cv_diff = cv1 - cv2
    # bootstrap paired CI for spearman
    from scipy.stats import spearmanr, rankdata
    rho = float(spearmanr(m, k).statistic)
    rng2 = np.random.default_rng(4396)
    n_boot = 500
    rs = []
    for _ in range(n_boot):
        ii = rng2.choice(n, n)          # paired resample (P4388 lesson)
        rs.append(spearmanr(m[ii], k[ii]).statistic)
    ci = np.quantile(rs, [0.025, 0.975])
    # per-step slopes
    step_tab = []
    for s in STEPS:
        ms = stp == s
        if k[ms].sum() > 0 and (1 - k[ms]).sum() > 0:
            lrs = LogisticRegression(C=1e6).fit(
                m[ms].reshape(-1, 1), k[ms])
            step_tab.append(dict(step=int(s), n=int(ms.sum()),
                                 slope=round(float(lrs.coef_[0][0]), 4),
                                 keep=round(float(k[ms].mean()), 4)))
    # gates
    g_cv = bool(abs(cv_diff) < G_CV)
    g_aic = bool(abs(aic1 - aic2) < G_AIC)
    g_tau = bool(all(t == 4.0 for t in tau_stars))
    if g_cv:
        verdict = 'TAU_DESCRIPTIVE_TIE'
    elif cv1 - cv2 <= -G_CV:
        verdict = 'TAU_CONTINUOUS'
    elif cv1 - cv2 >= G_CV:
        verdict = 'TAU_THRESHOLD_REAL'
    else:
        verdict = 'MIXED'
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA, model=model,
        gates=dict(
            G_CV_TIE=dict(passed=g_cv, gate=G_CV,
                          cv_m1=round(cv1, 4), cv_m2=round(cv2, 4),
                          diff=round(cv_diff, 4)),
            G_AIC_TIE=dict(passed=g_aic, gate=G_AIC,
                           aic_m1=round(aic1, 4), aic_m2=round(aic2, 4),
                           diff=round(aic1 - aic2, 4)),
            G_TAU_STABLE=dict(registered=True, passed=g_tau,
                              tau_stars=tau_stars)),
        model_fits=dict(
            m0_ll=round(ll0, 4),
            m1=dict(ll=round(ll1, 4), aic=round(aic1, 4), tau=tau_ins),
            m2=dict(ll=round(ll2, 4), aic=round(aic2, 4),
                    slope=round(float(lr.coef_[0][0]), 4),
                    intercept=round(float(lr.intercept_[0]), 4),
                    auc=round(float(__import__(
                        'sklearn.metrics', fromlist=['roc_auc_score'])
                        .roc_auc_score(k, p2)), 4))),
        spearman=dict(rho=round(rho, 4),
                      ci=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
                      n_boot=n_boot, paired=True),
        step_table=step_tab, cv_table=fold_tab,
        anchors=dict(A1=dict(n=n, keep=round(float(k.mean()), 6),
                             ok=bool(n == REF['n'])),
                     A2=dict(tau4_hi=round(float(k[m >= 4].mean()), 6),
                             ok=bool(abs(float(k[m >= 4].mean())
                                         - REF['tau4_hi']) < 5e-5))))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, mep=m.astype(np.float32),
                        keep=k, step=stp)
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT {model} = {verdict}')
    log(f"  CV: M1={cv1:.2f} M2={cv2:.2f} diff={cv_diff:.2f} "
        f"(gate {G_CV}) tau*={tau_stars}")
    log(f"  AIC: M1={aic1:.2f} M2={aic2:.2f}")
    log(f"  spearman rho={rho:.4f} CI=[{ci[0]:.4f},{ci[1]:.4f}]")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main(a.model)
