# -*- coding: utf-8 -*-
"""P4029: layer-wise scan of inter-frame map fit & reuse (zero GPU).

For each layer: unit-normalized class ops per frame, in-sample
Procrustes fit (Q0->COMM) and leave-frame-out reuse (predict
FILL/NEUT/ASRT with R*(Q0->COMM)). Also frame-shrink amplitude ratio
per layer.

Prereg: research/glm5/docs/P4029_LSCAN_PREREG_v1.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path('tests/glm5/result/p4024_eqsuf')
OUT = Path('tests/glm5/result/p4029_lscan')
ARMS = ('Q0', 'FILL', 'NEUT', 'ASRT', 'COMM')


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def procrustes_fit(A, B):
    M = (A.T @ B).astype(np.float32)
    W, Sv, Vt = np.linalg.svd(M, full_matrices=False)
    R = (W @ Vt).astype(np.float64)
    return R, mu_cos(A @ R, B)


def load_states():
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    states = np.load(SRC / 'states_all_layers.npy')
    keys = sorted(mat['sentences'].keys())
    return mat, states, keys


def main(smoke=False):
    t0 = time.time()
    mat, states, keys = load_states()
    S_all = {k: states[:, i, :] for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    n_lay = states.shape[0]
    layers = [0, 16, 34] if smoke else list(range(n_lay))
    fit_curve, reuse_curve, amp_curve, gram_curve = [], [], [], []
    for Lp in layers:
        S = {k: S_all[k][Lp] for k in keys}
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
        R, fit_mu = procrustes_fit(U['Q0'], U['COMM'])
        pred = U['Q0'] @ R
        reuse = float(np.median([mu_cos(pred, U[f])
                                 for f in ('FILL', 'NEUT', 'ASRT')]))
        G = lambda X: X @ X.T
        gd = float(np.linalg.norm(G(U['COMM']) - G(U['Q0']))
                   / max(np.linalg.norm(G(U['Q0'])), 1e-12))
        fit_curve.append(fit_mu)
        reuse_curve.append(reuse)
        gram_curve.append(gd)
        amp_curve.append(float(np.median([amps[f] / amps['Q0']
                                          for f in ('FILL', 'COMM')])))
        if Lp % 8 == 0:
            print(f'L{Lp}: fit {fit_mu:.3f} reuse {reuse:.3f} '
                  f'amp {amp_curve[-1]:.3f}', flush=True)
    res = {'fit_curve': fit_curve, 'reuse_curve': reuse_curve,
           'gram_dev_curve': gram_curve, 'amp_ratio_curve': amp_curve}
    if not smoke:
        reuse = np.array(reuse_curve)
        rng_span = float(reuse.max() - reuse.min())
        argmax_L = int(reuse.argmax())
        res['g_S1'] = {'range': rng_span,
                       'pass': bool(rng_span >= 0.3)}
        res['g_S2'] = {'argmax_layer': argmax_L,
                       'depth': argmax_L / (n_lay - 1),
                       'pass': bool(argmax_L / (n_lay - 1) >= 0.6)}
        if res['g_S1']['pass'] and res['g_S2']['pass']:
            verdict = 'REUSE_DEEP_STRUCTURED'
        elif res['g_S1']['pass']:
            verdict = 'REUSE_SHALLOW_STRUCTURED'
        else:
            verdict = 'REUSE_FLAT'
        res['verdict'] = verdict
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'model': 'GLM4-9B', 'source': 'p4024 frozen states',
                   'prereg': 'P4029_LSCAN_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'curves.npy',
                np.stack([fit_curve, reuse_curve, gram_curve,
                          amp_curve]))
    show = ['g_S1', 'g_S2', 'verdict']
    print(json.dumps({k2: res.get(k2) for k2 in show},
                     ensure_ascii=False, indent=1, default=float))
    for Lp in (layers if smoke else (0, 8, 16, 24, 30, 34, 39)):
        idx = layers.index(Lp) if smoke else Lp
        print(f'L{Lp}: fit {fit_curve[idx]:.3f} reuse '
              f'{reuse_curve[idx]:.3f} amp {amp_curve[idx]:.3f}',
              flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((12, 64))
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    Y = (q @ X.T).T
    R, mu = procrustes_fit(X, Y)
    assert mu > 0.999
    assert (SRC / 'states_all_layers.npy').exists()
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    assert len(mat['sentences']) == 360
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
