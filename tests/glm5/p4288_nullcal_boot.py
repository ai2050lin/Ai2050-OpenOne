#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4288 NULL_CALIB_BOOTSTRAP (zero-GPU recheck of P4287).

A1: matched dual-null calibration for singular-direction alignment
    (sign-flip null preserves Vt[k] magnitude profile; dense uniform null).
A2: pair-level bootstrap CIs for cross-template ACT frac_fdr and
    top-256 pattern correlations.

Stages: selftest / smoke (CPU consistency) / main.
"""
import os
import sys
import json
import time
import hashlib
import argparse
import importlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'glm5'))

import perm_utils                                    # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4288_nullcal_boot')
RES87 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4287_singdir_xtemplate')
RES85 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4285_neuron_decomp')
SEED = 4288
N_NULL = 2000
B_BOOT = 500
N_PERM_INNER = 1000
FDR = 0.05
TOP_K_ACT = 256
K_MODES = 4
FRAC_GATE = 0.8

os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def sphere_uniform(d, rng):
    """Uniform point on unit sphere S^{d-1}."""
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def fdr_frac(act_pair, top_idx, seed):
    """frac of top-256 neurons with sign-flip FDR-significant class diff."""
    m85 = importlib.import_module('p4285_neuron_decomp')
    g, rep = m85.act_gating(act_pair.astype(np.float32), top_idx,
                            n_perm=N_PERM_INNER, seed=seed, fdr=FDR)
    return rep['frac']


def main():
    d = np.load(os.path.join(RES87, 'singdir.npz'))
    Vt4, Wd, actT1, actT2, top256, common = (
        d['Vt4'], d['Wd'].astype(np.float64), d['actT1'], d['actT2'],
        d['top256'], d['common'])
    r87 = json.load(open(os.path.join(RES87, 'report_main.json')))
    # class axes: rebuild offline from P4273 module (numpy only)
    mod = importlib.import_module('p4273_write_op_decomp')
    D, nodes, cls_axis, dom_axis = mod.rebuild_axes()
    cls_names = sorted(cls_axis)
    mus = np.stack([cls_axis[c] for c in cls_names]).astype(np.float64)
    mus_norm = mus / np.linalg.norm(mus, axis=1, keepdims=True)

    # ---------------- A1 dual-null calibration
    nullcal = {}
    for k in range(K_MODES):
        vk = Vt4[k].astype(np.float64)
        vk = vk / (np.linalg.norm(vk) + 1e-12)
        obs = float(np.abs(mus_norm @ (Wd @ vk / (np.linalg.norm(Wd @ vk)
                                                   + 1e-12))).max())
        # null-SF: sign-flip of Vt[k] itself
        rng = np.random.default_rng(SEED + k)
        sf = np.zeros(N_NULL)
        for i in range(N_NULL):
            sgn = rng.choice([-1.0, 1.0], size=vk.shape)
            u = vk * sgn
            r = Wd @ u
            r = r / (np.linalg.norm(r) + 1e-12)
            sf[i] = np.abs(mus_norm @ r).max()
        # null-DENSE: uniform random dense direction
        rng2 = np.random.default_rng(SEED + 100 + k)
        dn = np.zeros(N_NULL)
        for i in range(N_NULL):
            r = Wd @ sphere_uniform(Wd.shape[1], rng2)
            r = r / (np.linalg.norm(r) + 1e-12)
            dn[i] = np.abs(mus_norm @ r).max()
        q_sf = float(np.quantile(sf, 0.999))
        q_dn = float(np.quantile(dn, 0.999))
        nullcal[str(k)] = dict(obs=obs, q999_sf=q_sf, q999_dense=q_dn,
                               aligned_sf=bool(obs > q_sf),
                               aligned_dense=bool(obs > q_dn),
                               ratio_sf=obs / q_sf,
                               ratio_dense=obs / q_dn,
                               ratio_support=obs /
                               float(r87['singdir'][str(k)]['null_q999']))
        log(f'A1 k={k}: obs={obs:.3f} q999_sf={q_sf:.3f} '
            f'({obs/q_sf:.1f}x) q999_dense={q_dn:.3f} ({obs/q_dn:.1f}x)')

    n_aligned_sf = sum(nullcal[str(k)]['aligned_sf'] for k in range(K_MODES))
    g_sf = 'SF_CONFIRMED' if n_aligned_sf >= 3 else 'SF_WEAK'

    # ---------------- A2 bootstrap CIs
    # kept-pair order: P4287 main used same filtered order across templates;
    # common = 184 indices (all). actT1 (368, inter): rows pair-major f/g.
    def boot_frac(act, rng_seed):
        fr = np.zeros(B_BOOT)
        n_pair = act.shape[0] // 2
        for b in range(B_BOOT):
            rng = np.random.default_rng(rng_seed + b)
            idx = rng.integers(0, n_pair, size=n_pair)
            # keep f/g interleaved: act_gating assumes act[0::2]=f, act[1::2]=g
            sub = np.empty_like(act)
            sub[0::2] = act[2 * idx]
            sub[1::2] = act[2 * idx + 1]
            fr[b] = fdr_frac(sub, top256, SEED + 1000 + b)
        return fr

    log('A2 bootstrap T1/T2 frac (500 x FDR) — this takes a while')
    fr1 = boot_frac(actT1, SEED)      # actT1 already in kept order (all kept)
    fr2 = boot_frac(actT2, SEED + 50000)
    ci1 = (float(np.quantile(fr1, 0.025)), float(np.quantile(fr1, 0.975)))
    ci2 = (float(np.quantile(fr2, 0.025)), float(np.quantile(fr2, 0.975)))
    log(f'A2 frac T1 CI95={ci1[0]:.3f}-{ci1[1]:.3f}; '
        f'T2 CI95={ci2[0]:.3f}-{ci2[1]:.3f}')

    # correlation CI (top256 mean-diff pattern)
    D0 = (np.load(os.path.join(RES87, '..', 'p4286_bilinear',
                               'bilinear.npz'))['act_l39_full']
          .astype(np.float64))
    D1 = actT1.astype(np.float64)
    D2 = actT2.astype(np.float64)
    d0 = D0[0::2] - D0[1::2]
    d1 = D1[0::2] - D1[1::2]
    d2 = D2[0::2] - D2[1::2]
    n_pair = d0.shape[0]

    def boot_rho(da, db, seed0):
        rs = np.zeros(B_BOOT)
        for b in range(B_BOOT):
            rng = np.random.default_rng(seed0 + b)
            idx = rng.integers(0, n_pair, size=n_pair)
            a = da[idx].mean(0)[top256]
            b2 = db[idx].mean(0)[top256]
            if a.std() < 1e-30 or b2.std() < 1e-30:
                rs[b] = 0.0
            else:
                rs[b] = np.corrcoef(a, b2)[0, 1]
        return rs

    rs01 = boot_rho(d0, d1, SEED + 100000)
    rs02 = boot_rho(d0, d2, SEED + 200000)
    ci01 = (float(np.quantile(rs01, .025)), float(np.quantile(rs01, .975)))
    ci02 = (float(np.quantile(rs02, .025)), float(np.quantile(rs02, .975)))
    log(f'A2 rho T0-T1 CI95={ci01[0]:.3f}-{ci01[1]:.3f}; '
        f'T0-T2 CI95={ci02[0]:.3f}-{ci02[1]:.3f}')

    # gates
    if ci2[0] >= FRAC_GATE and ci1[0] >= FRAC_GATE:
        g_ci = 'T2_UP'
    elif ci1[0] < FRAC_GATE:
        g_ci = 'T1_HOLD'
    else:
        g_ci = 'BOTH_HOLD'
    verdict = f'NULLCAL_{g_sf}_CI_{g_ci}'
    log(f'VERDICT: {verdict}')

    rep = dict(verdict=verdict, nullcal=nullcal, n_aligned_sf=n_aligned_sf,
               frac_ci=dict(T1=ci1, T2=ci2,
                            point=dict(T1=r87['act']['T1']['frac'],
                                       T2=r87['act']['T2']['frac'])),
               rho_ci=dict(T0T1=ci01, T0T2=ci02),
               g_sf=g_sf, g_ci=g_ci,
               meta=dict(phase='p4288', seed=SEED, n_boot=B_BOOT,
                         n_perm_inner=N_PERM_INNER,
                         elapsed=time.time() - T0))
    report_save('report_main.json', rep)
    np.savez_compressed(os.path.join(RES, 'boot.npz'),
                        fr1=fr1, fr2=fr2, rs01=rs01, rs02=rs02)


def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')

    # st1: sign-flip preserves magnitude profile exactly
    v = rng.normal(size=100)
    sgn = rng.choice([-1.0, 1.0], size=100)
    assert np.allclose(np.sort(np.abs(v * sgn)), np.sort(np.abs(v)))
    log('st1 sign-flip magnitude preservation OK')

    # st2: sphere uniform has unit norm and isotropic first moments
    vs = np.stack([sphere_uniform(64, rng) for _ in range(2000)])
    assert np.allclose(np.linalg.norm(vs, axis=1), 1, atol=1e-9)
    assert abs(vs.mean(0).max()) < 0.1
    log('st2 sphere sampling OK')

    # st3: FDR frac determinism (same seed -> same result)
    m85 = importlib.import_module('p4285_neuron_decomp')
    act = rng.normal(size=(40, 64)).astype(np.float32)
    act[0::2] += 3.0
    idx = np.arange(64)
    f1 = fdr_frac(act, idx, SEED)
    f2 = fdr_frac(act, idx, SEED)
    assert f1 == f2, (f1, f2)
    log(f'st3 FDR determinism OK (frac={f1:.3f})')

    # st4: bootstrap with replacement covers indices & is deterministic
    rng4 = np.random.default_rng(SEED)
    idx = rng4.integers(0, 10, size=10)
    assert idx.min() >= 0 and idx.max() < 10
    rng4b = np.random.default_rng(SEED)
    assert np.array_equal(idx, rng4b.integers(0, 10, size=10))
    log('st4 bootstrap determinism OK')

    # st5: CI quantile cells + gate classification
    x = np.arange(1000) / 1000
    assert abs(np.quantile(x, .025) - 0.025) < 0.01
    assert abs(np.quantile(x, .975) - 0.975) < 0.01
    # gate cells
    def gate(ci1, ci2):
        if ci2[0] >= FRAC_GATE and ci1[0] >= FRAC_GATE:
            return 'T2_UP'
        elif ci1[0] < FRAC_GATE:
            return 'T1_HOLD'
        return 'BOTH_HOLD'
    assert gate((0.85, 0.9), (0.82, 0.9)) == 'T2_UP'
    assert gate((0.7, 0.9), (0.85, 0.9)) == 'T1_HOLD'
    assert gate((0.85, 0.9), (0.6, 0.9)) == 'BOTH_HOLD'
    log('st5 CI + gate cells OK')

    # st6: SF-null on dense composite (real Vt[k] form). Construct: 8
    # Wd columns aligned to mu (orthogonalized rest), v with systematic
    # same-sign mass on those columns -> composite aligned; SF breaks it.
    d, inter = 32, 128
    mu = rng.normal(size=d); mu /= np.linalg.norm(mu)
    Wd = rng.normal(size=(d, inter)) * 0.1
    for j in range(8):
        Wd[:, j] = mu + rng.normal(size=d) * 0.05
    # orthogonalize the rest against mu so only cols<8 carry mu
    for j in range(8, inter):
        Wd[:, j] -= (mu @ Wd[:, j]) * mu
    v = rng.normal(size=inter) * 0.02
    v[:8] += 0.1                                # systematic same-sign mass
    v = v / np.linalg.norm(v)
    r = Wd @ v; r /= np.linalg.norm(r)
    obs = abs(mu @ r)
    sfn = []
    rng6 = np.random.default_rng(SEED)
    for _ in range(500):
        s = rng6.choice([-1.0, 1.0], size=inter)
        u = v * s
        r2 = Wd @ u; r2 /= np.linalg.norm(r2)
        sfn.append(abs(mu @ r2))
    assert obs > np.quantile(sfn, 0.99), (obs, np.quantile(sfn, .99))
    log(f'st6 SF-null detects dense aligned composite OK (obs {obs:.3f} vs '
        f'q99 {np.quantile(sfn, .99):.3f})')

    # st7: bootstrap resample must keep f/g interleaved (act_gating pair
    # assumption) — block concatenation destroys diffs (real bug caught)
    actx = rng.normal(size=(20, 8)).astype(np.float32)
    actx[0::2] += 3.0                              # f rows elevated
    idx = np.random.default_rng(SEED).integers(0, 10, size=10)
    bad = np.concatenate([actx[2 * idx], actx[2 * idx + 1]], 0)
    good = np.empty_like(actx)
    good[0::2] = actx[2 * idx]
    good[1::2] = actx[2 * idx + 1]
    f_bad = fdr_frac(bad, np.arange(8), SEED)
    f_good = fdr_frac(good, np.arange(8), SEED)
    assert f_good > 0.5 and f_bad < f_good, (f_good, f_bad)
    log(f'st7 interleaved resample OK (good {f_good:.2f} vs block {f_bad:.2f})')

    report_save('selftest.json', dict(status='PASS', n_tests=7,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (7 tests)')


def smoke():
    """CPU consistency: load all inputs, verify shapes/orders vs P4287."""
    log('--- smoke begin (CPU only)')
    d = np.load(os.path.join(RES87, 'singdir.npz'))
    assert d['Vt4'].shape == (4, 13696)
    assert d['Wd'].shape == (4096, 13696)
    assert d['actT1'].shape == (368, 13696)
    assert d['actT2'].shape == (368, 13696)
    assert d['top256'].shape == (256,)
    assert len(d['common']) == 184
    d86 = np.load(os.path.join(RES87, '..', 'p4286_bilinear',
                               'bilinear.npz'))
    a0 = d86['act_l39_full']
    assert a0.shape == (368, 13696)
    # P4285 order consistency
    d85 = np.load(os.path.join(RES85, 'neurons.npz'))
    w39 = d85['w_neuron'][-1]
    order = np.argsort(-np.abs(w39))
    assert np.array_equal(order[:1024], d85['order_l39'])
    assert np.array_equal(order[:256], d['top256'])
    # T0 frac reproduction inside fdr_frac
    frac0 = fdr_frac(a0.astype(np.float32), d['top256'], SEED)
    r87 = json.load(open(os.path.join(RES87, 'report_main.json')))
    assert abs(frac0 - r87['act']['T0']['frac']) < 1e-9, (frac0,)
    log(f'smoke T0 frac reproduces P4287: {frac0:.4f}')
    log('--- smoke PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
