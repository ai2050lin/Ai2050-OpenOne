# -*- coding: utf-8 -*-
"""P4317 - CONF3 third-axis functional attribution (zero GPU).

PREREG v1 (frozen 2026-12-16 14:20). Third GS-axis of k-slot axes vs
quantifier/copula/entity/「一种」 main-effect directions: min principal
angle attribution (exploratory, gates registered only).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4317_PREREG_v1.md'),
                                 'rb').read()).hexdigest()
VEC_BY_MODEL = {
    'qwen': ('p4305_qelem_factorial', 40),
    'gemma': ('p4306_gelem_factorial', 34),
}
RES = os.path.join(HERE, 'result', 'p4317_axis3_attribution')
os.makedirs(RES, exist_ok=True)

_log_lines = []
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    _log_lines.append(line)


def orthonormal_rows(V):
    U = []
    for v in V:
        w = np.asarray(v, np.float64).copy()
        for u in U:
            w = w - (w @ u) * u
        n = np.linalg.norm(w)
        if n > 1e-8:
            U.append(w / n)
    return np.stack(U) if U else np.zeros((0, V.shape[1]))


def principal_angles(U1, U2):
    s = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def main(model, folder, nl):
    V = {k: np.load(os.path.join(HERE, 'result', folder,
                                 'vectors.npz'))[k] for k in
         ('mains_q', 'mains_e', 'mains_c', 'mains_k')}
    last = nl - 1
    U_conf = orthonormal_rows(V['mains_k'][last, 1:4])
    a3 = U_conf[2:3]
    groups = {
        'quant': orthonormal_rows(V['mains_q'][last]),
        'copula': orthonormal_rows(V['mains_c'][last]),
        'one_kind': orthonormal_rows(V['mains_k'][last, 0:1]),
        'entity': orthonormal_rows(V['mains_e'][last]),
    }
    out = dict(model=model, prereg_sha=PREREG_SHA, angles={})
    all_angles = []
    for g, U in groups.items():
        pa = principal_angles(a3, U)
        mn = float(pa.min())
        out['angles'][g] = round(mn, 2)
        all_angles.append((mn, g))
    # first two axes for reference
    out['axes12_min_angles'] = {
        f'ax{i+1}': {g: round(float(principal_angles(
            U_conf[i:i+1], U).min()), 2) for g, U in groups.items()}
        for i in range(2)}
    mn, g = min(all_angles)
    if mn < 20:
        lab = {'quant': 'QC', 'copula': 'QC', 'one_kind': 'K0',
               'entity': 'E'}[g]
    else:
        lab = 'NULL'
    verdict = f'AX3_{lab}_{int(round(mn))}deg'
    out['verdict'] = verdict
    out['nearest_group'] = g
    log(f'{model}: angles={out["angles"]} ax12={out["axes12_min_angles"]} '
        f'-> {verdict}')
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, f'console_{model}.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(_log_lines))
    return verdict


if __name__ == '__main__':
    res = {}
    for mdl, (folder, nl) in VEC_BY_MODEL.items():
        res[mdl] = main(mdl, folder, nl)
    print('JOINT:', res)
