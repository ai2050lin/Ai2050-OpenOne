# -*- coding: utf-8 -*-
"""P4028 v2: inter-frame mapping operator (zero GPU, frozen 4024 states).

v1 LOCO gate was mathematically ill-posed (k=12 pairs cannot determine
an n=4096 map on the held-out row's orthogonal complement); prereg v2
replaces it with the in-sample Procrustes fit-quality gate + the
leave-frame-out reuse gate.

Prereg: research/glm5/docs/P4028_MAPPREREG_PREREG_v2.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path('tests/glm5/result/p4024_eqsuf')
OUT = Path('tests/glm5/result/p4028_mapop')
L = 34
ARMS = ('Q0', 'FILL', 'NEUT', 'ASRT', 'COMM')


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def procrustes_fit(A, B):
    """Best orthogonal R (n x n) for A R ~ B (k x n); returns R, fit
    mu_cos, gram relative deviation, condition number."""
    M = A.T @ B                        # n x n
    W, Sv, Vt = np.linalg.svd(M, full_matrices=False)
    R = W @ Vt
    pred = A @ R
    G = lambda X: X @ X.T
    gram_dev = float(np.linalg.norm(G(B) - G(A))
                     / max(np.linalg.norm(G(A)), 1e-12))
    cond = float(Sv[0] / max(Sv[-1], 1e-12))
    return R, mu_cos(pred, B), gram_dev, cond


def load_ops():
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    states = np.load(SRC / 'states_all_layers.npy')
    keys = sorted(mat['sentences'].keys())
    S = {k: states[L, i] for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    U, amps = {}, {}
    for f in ARMS:
        rows, am = [], []
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            d = np.mean([S[f'{f}ISA|{e}'] - S[f'{f}BASE|{e}']
                         for e in ce], axis=0)
            am.append(float(np.linalg.norm(d)))
            rows.append(d / max(np.linalg.norm(d), 1e-12))
        U[f] = np.stack(rows)
        amps[f] = float(np.median(am))
    return classes, U, amps


def main(smoke=False):
    t0 = time.time()
    classes, U, amps = load_ops()
    if smoke:
        # synthetic: exact orthogonal map -> fit mu ~1
        rng = np.random.default_rng(7)
        X = rng.standard_normal((12, 64))
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        Y = (q @ X.T).T
        R, mu, _, _ = procrustes_fit(X, Y)
        assert mu > 0.999, mu
        assert mu_cos(X @ R, Y) > 0.999
        # non-orthogonal target -> fit mu < exact case (sanity)
        Y2 = Y * np.linspace(0.5, 1.5, 12)[:, None]
        Y2 = Y2 / np.maximum(np.linalg.norm(Y2, axis=1, keepdims=True),
                             1e-12)
        _, mu2, _, _ = procrustes_fit(X, Y2)
        assert mu2 < mu + 1e-6
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'report_smoke.json').write_text(json.dumps(
            {'mode': 'smoke', 'synthetic_pass': True,
             'mu_exact': float(mu), 'mu_nonortho': float(mu2)}),
            encoding='utf-8')
        print('smoke synthetic ok', flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    res = {'amplitude_ratio_vs_Q0': {f: round(amps[f] / amps['Q0'], 3)
                                     for f in ARMS if f != 'Q0'}}
    # M1: Q0 -> COMM in-sample fit quality
    R_full, mu_m1, gram_dev, cond = procrustes_fit(U['Q0'], U['COMM'])
    res['g_M1'] = {'insample_mu_cos': mu_m1, 'gram_rel_dev': gram_dev,
                   'svd_cond': cond, 'pass': bool(mu_m1 >= 0.95)}
    # per-frame in-sample fit (descriptive)
    fits, Rs = {}, {}
    for f in ARMS:
        if f == 'Q0':
            continue
        Rf, muf, gd, _ = procrustes_fit(U['Q0'], U[f])
        fits[f] = muf
        Rs[f] = Rf
        res.setdefault('insample_by_frame', {})[f] = {
            'mu_cos': muf, 'gram_rel_dev': gd}
    # M2: reuse R*(Q0->COMM) to predict other frames
    reuse = {}
    pred_comm = U['Q0'] @ R_full
    for f in ('FILL', 'NEUT', 'ASRT'):
        reuse[f] = mu_cos(pred_comm, U[f])
    m2 = float(np.median(list(reuse.values())))
    res['g_M2'] = {'reuse_mu_cos': reuse, 'median': m2,
                   'pass': bool(m2 >= 0.8)}
    # pairwise map similarity: agreement of per-frame maps on Q0 rows
    sim = {}
    for f in ('FILL', 'NEUT', 'ASRT'):
        pf = U['Q0'] @ Rs[f]
        sim[f] = mu_cos(pred_comm, pf)
    res['map_similarity_vs_Q0toCOMM'] = sim
    if res['g_M1']['pass'] and res['g_M2']['pass']:
        verdict = 'MAP_GLOBAL_APPROX'
    elif res['g_M1']['pass']:
        verdict = 'MAP_PERFRAME_APPROX'
    else:
        verdict = 'MAP_NONORTHOGONAL'
    res['verdict'] = verdict
    res['meta'] = {'mode': 'main', 'n_classes': len(classes),
                   'model': 'GLM4-9B', 'layer': L,
                   'source': 'p4024 frozen states',
                   'prereg': 'P4028_MAPPREREG_PREREG_v2.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    (OUT / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    np.save(OUT / 'R_q0_to_comm.npy', R_full)
    show = ['amplitude_ratio_vs_Q0', 'g_M1', 'insample_by_frame',
            'g_M2', 'map_similarity_vs_Q0toCOMM', 'verdict']
    print(json.dumps({k2: res.get(k2) for k2 in show},
                     ensure_ascii=False, indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((12, 64))
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    Y = (q @ X.T).T
    R, mu, _, _ = procrustes_fit(X, Y)
    assert mu > 0.999, mu
    assert abs(np.linalg.norm(X @ R - Y)) < 1e-6
    assert (SRC / 'states_all_layers.npy').exists()
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
