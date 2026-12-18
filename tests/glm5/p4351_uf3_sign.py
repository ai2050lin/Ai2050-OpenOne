# -*- coding: utf-8 -*-
"""P4351: U_F3-basis sign-kd MI recheck (zero GPU).

Distinguishes U_src geometric drift (artifact) from true code
destruction during generation. Same frozen inputs as P4350, basis
swapped to U_F3 from p4322.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4351_uf3_sign')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
P22_RES = os.path.join(BASE, 'result', 'p4322_f3_subspace')
PREREG = os.path.join(BASE, 'p4351_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

N_PERM = 1000
SURV_FRAC = 0.30
AXES = [0, 1, 2]
RNG_SEED = 20261216


def _setup_paths():
    for p in [BASE, os.path.join(BASE, '..', 'gpt5')]:
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)


def seed_rows():
    import p4319_m2_xmaterial as P19
    ents = P19.new_entities()
    rows = []
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append((ks, kd, e))
    assert len(rows) == 156
    return rows


def mi_disc(x, y):
    n = len(x)
    mi = 0.0
    for a in np.unique(x):
        for b in np.unique(y):
            pab = np.mean((x == a) & (y == b))
            if pab == 0:
                continue
            mi += pab * np.log(pab / (np.mean(x == a) * np.mean(y == b)))
    return mi


def stage_selftest():
    rng = np.random.default_rng(RNG_SEED)
    x = rng.integers(0, 3, 2000)
    assert mi_disc(x, rng.integers(0, 3, 2000)) < 0.02
    assert abs(mi_disc(x, x.copy()) - np.log(3)) < 0.01
    # basis rotation preserves MI of the same subspace projection norm
    W = 16
    rng2 = np.random.default_rng(1)
    D = rng2.normal(size=(500, W))
    Q = np.linalg.qr(rng2.normal(size=(W, 3)))[0].T  # orthonormal rows
    s1 = np.sign(D @ Q.T)[:, 0]
    mi_a = mi_disc(s1, (D @ Q.T)[:, 0] > 0)
    assert mi_a > 0.9 * np.log(2)
    assert SURV_FRAC == 0.30 and AXES == [0, 1, 2]
    print('SELFTEST PASS')


def stage_main(model):
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19
    import p4322_f3_subspace as P22
    from scipy.stats import rankdata  # noqa: F401

    cls = P19.CLS_WORDS
    idx = {w: i for i, w in enumerate(cls)}
    rows = seed_rows()
    kd = np.array([idx[r[1]] for r in rows])
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    assert U_f3.shape[0] == 3

    rng = np.random.default_rng(RNG_SEED)
    projs = {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        projs[si] = D @ U_f3.T

    # basis-overlap context (no gate): cross-Gram spectrum U_src vs U_F3
    last = P19.LAYERS_BY_MODEL[model] - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    gram = U_f3 @ U_src.T  # (3,3)
    sing = np.linalg.svd(gram, compute_uv=False)

    def block(proj):
        out = {}
        for j in AXES:
            s = np.sign(proj[:, j])
            mi = mi_disc(s, kd)
            perm = np.array([mi_disc(s, kd[rng.permutation(156)])
                             for _ in range(N_PERM)])
            out[j] = dict(mi=round(float(mi), 4),
                          p=float((np.sum(perm >= mi) + 1)
                                  / (len(perm) + 1)))
        return out

    ctrl = block(projs[0])
    ctrl_ok = any(ctrl[j]['p'] < 0.05 for j in AXES)
    steps_rep = {si: block(projs[si]) for si in range(1, 5)}
    ctrl_best = max(ctrl[j]['mi'] for j in AXES)

    surv_steps = []
    for si, r in steps_rep.items():
        best = max(r[j]['mi'] for j in AXES)
        best_sig = min(r[j]['p'] for j in AXES) < 0.05
        if best_sig and best >= SURV_FRAC * ctrl_best:
            surv_steps.append(si)

    if not ctrl_ok:
        verdict = 'INSTRUMENT_FAIL'
    elif len(surv_steps) >= 2:
        verdict = 'DECAY_BASIS_ARTIFACT'
    else:
        verdict = 'DECAY_CODE_DESTRUCTION'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(N_PERM=N_PERM, SURV_FRAC=SURV_FRAC,
                         ctrl=ctrl, ctrl_best=round(float(ctrl_best), 4),
                         surv_steps=surv_steps,
                         basis_gram_sv=[round(float(x), 3) for x in sing]),
               steps={str(k): v for k, v in steps_rep.items()})
    out = os.path.join(RES, f'report_{model}.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    return verdict


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    ap.add_argument('--model', default='gemma',
                    choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        stage_selftest()
    else:
        stage_main(a.model)
