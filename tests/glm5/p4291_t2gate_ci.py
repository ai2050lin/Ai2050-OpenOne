#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4291 T2_GATE_CI — bootstrap CI for P4287 ACT gate (T1/T2 frac vs 0.8).

Zero-GPU: recompute sign-flip+BH frac with pair-level bootstrap resampling.
"""
import os
import sys
import json
import time
import hashlib
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'glm5'))

import perm_utils                                    # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4291_t2gate_ci')
RES87 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4287_singdir_xtemplate')
RES86 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4286_bilinear')
SEED = 4291
B_BOOT = 1000
N_PERM = 1000
GATE = 0.8
FDR = 0.05
ANCHOR = {'T0': 0.945, 'T1': 0.805, 'T2': 0.789}
ANCHOR_TOL = 0.03

os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def bh_nsig(ps, fdr=FDR):
    ps = np.asarray(ps, dtype=np.float64)
    m = len(ps)
    order = np.argsort(ps)
    thr = fdr * (np.arange(1, m + 1)) / m
    passed = ps[order] <= thr
    return int(passed.sum()) if passed.any() else 0


def frac_vec(act, top_idx, rng, n_perm=N_PERM):
    """Vectorized sign-flip + BH frac. act (2n, inter) f/g interleaved."""
    d = act[0::2].astype(np.float64) - act[1::2].astype(np.float64)
    d = d[:, top_idx]                       # (n_pairs, k)
    n = d.shape[0]
    obs = d.mean(0)                         # (k,)
    S = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = np.abs(S @ d) / n                # (n_perm, k)
    ps = (null >= np.abs(obs)[None, :]).mean(0)
    return bh_nsig(ps) / len(top_idx)


# ------------------------------------------------------------------ stages
def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(1)

    # st1: vectorized two-sided p vs perm_utils on random 1-D data
    d = rng.normal(size=184) + 0.3
    n_perm = 2000
    S = rng.choice([-1.0, 1.0], size=(n_perm, 184))
    obs = d.mean()
    p_vec = float((np.abs(S @ d) / 184 >= abs(obs)).mean())
    p_ref = perm_utils.signflip_perm_p(d, n_perm=n_perm, seed=7,
                                       tail='upper', two_sided=True)
    assert abs(p_vec - p_ref) < 0.05, (p_vec, p_ref)
    # strong signal -> small p in both
    d2 = rng.normal(size=184) + 1.5
    p2v = float((np.abs(rng.choice([-1.0, 1.0], size=(n_perm, 184)) @ d2)
                 / 184 >= abs(d2.mean())).mean())
    p2r = perm_utils.signflip_perm_p(d2, n_perm=n_perm, seed=7,
                                     tail='upper', two_sided=True)
    assert p2v < 0.05 and p2r < 0.05, (p2v, p2r)
    log(f'st1 vectorized signflip OK (null {p_vec:.3f}/{p_ref:.3f}, '
        f'signal {p2v:.3f}/{p2r:.3f})')

    # st2: BH FDR known cell
    ps = np.array([0.001, 0.002, 0.003, 0.5, 0.9])
    # thr = .05*[1..5]/5 = [.01,.02,.03,.04,.05] -> first 3 pass
    assert bh_nsig(ps) == 3, bh_nsig(ps)
    assert bh_nsig(np.array([0.2, 0.9])) == 0
    log('st2 BH FDR OK')

    # st3: bootstrap frac synthetic + interleaving rebuild
    def make_act(means, n_pairs, inter=8, seed=0):
        r = np.random.default_rng(seed)
        f = r.normal(size=(n_pairs, inter)) + np.asarray(means)[None, :]
        g = r.normal(size=(n_pairs, inter))
        act = np.empty((2 * n_pairs, inter))
        act[0::2] = f
        act[1::2] = g
        return act

    act_strong = make_act([2.0] * 8, 184, seed=3)
    act_null = make_act([0.0] * 8, 184, seed=4)
    top = np.arange(8)
    fr = frac_vec(act_strong, top, np.random.default_rng(5))
    fn = frac_vec(act_null, top, np.random.default_rng(5))
    assert fr == 1.0, fr
    assert fn <= 0.25, fn
    # pair-level resample must rebuild interleaved order
    idx = np.random.default_rng(6).integers(0, 184, size=100)
    rebuilt = np.empty((200, 8))
    rebuilt[0::2] = act_strong[0::2][idx]
    rebuilt[1::2] = act_strong[1::2][idx]
    dd = rebuilt[0::2] - rebuilt[1::2]
    assert dd.shape == (100, 8)
    assert np.allclose(dd, (act_strong[0::2][idx] - act_strong[1::2][idx]))
    log(f'st3 bootstrap frac cells OK (strong {fr}, null {fn})')

    # st4: material load assertions
    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    top256 = d87['top256']
    assert top256.shape == (256,)
    assert top256.min() >= 0 and top256.max() < 13696
    assert len(np.unique(top256)) == 256
    d86 = np.load(os.path.join(RES86, 'bilinear.npz'))
    a0 = d86['act_l39_full']
    assert a0.shape == (368, 13696)
    assert d87['actT1'].shape == (368, 13696)
    assert d87['actT2'].shape == (368, 13696)
    log('st4 material load OK')

    report_save('selftest.json', dict(status='PASS', n_tests=4,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (4 tests)')


def smoke():
    log('--- smoke begin (zero GPU, small-B pipeline check)')
    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    top256 = d87['top256']
    d86 = np.load(os.path.join(RES86, 'bilinear.npz'))
    mats = {'T0': d86['act_l39_full'],
            'T1': d87['actT1'], 'T2': d87['actT2']}
    for k, act in mats.items():
        f = frac_vec(act, top256, np.random.default_rng(SEED), n_perm=100)
        log(f'smoke {k}: frac(n_perm=100)={f:.3f}')
        assert np.isfinite(f)
    log('--- smoke PASS')


def main():
    t0 = time.time()
    log('--- main begin')
    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    top256 = d87['top256']
    d86 = np.load(os.path.join(RES86, 'bilinear.npz'))
    mats = {'T0': d86['act_l39_full'],
            'T1': d87['actT1'], 'T2': d87['actT2']}

    # anchor: full-sample frac must reproduce P4287 frozen values
    anchor = {}
    for k, act in mats.items():
        f = frac_vec(act, top256, np.random.default_rng(SEED))
        anchor[k] = f
        log(f'anchor {k}: frac={f:.4f} vs frozen {ANCHOR[k]} '
            f'(dev {abs(f - ANCHOR[k]):.4f})')
    drift = any(abs(anchor[k] - ANCHOR[k]) > ANCHOR_TOL for k in ANCHOR)

    # bootstrap CI
    out = {}
    for k, act in mats.items():
        fr = np.zeros(B_BOOT)
        for b in range(B_BOOT):
            rng = np.random.default_rng(SEED * 1000 + b)
            idx = rng.integers(0, 184, size=184)
            sub = np.empty_like(act)
            sub[0::2] = act[0::2][idx]
            sub[1::2] = act[1::2][idx]
            fr[b] = frac_vec(sub, top256, rng)
            if b % 200 == 199:
                log(f'{k} boot {b + 1}/{B_BOOT} '
                    f'elapsed={time.time() - t0:.0f}s')
        lo, hi = np.percentile(fr, [2.5, 97.5])
        p_ge = float((fr >= GATE).mean())
        if k == 'T0':
            pos = 'T0REF'
        elif hi < GATE:
            pos = 'BELOW'
        elif lo >= GATE:
            pos = 'ABOVE'
        else:
            pos = 'STRADDLE'
        out[k] = dict(point=float(fr.mean()), ci_lo=float(lo),
                      ci_hi=float(hi), p_ge_gate=p_ge, position=pos)
        log(f'{k}: frac CI [{lo:.4f}, {hi:.4f}] P(>=0.8)={p_ge:.3f} -> {pos}')

    if drift:
        verdict = 'T2GATECI_drift'
    else:
        verdict = f'T2GATECI_{out["T2"]["position"]}_rep'
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, anchor=anchor, anchor_frozen=ANCHOR, drift=drift,
        boot=out, config=dict(b_boot=B_BOOT, n_perm=N_PERM, gate=GATE,
                              fdr=FDR, seed=SEED,
                              elapsed=time.time() - t0)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
