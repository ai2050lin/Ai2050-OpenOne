# -*- coding: utf-8 -*-
"""P4353: amplitude-kd Kruskal-Wallis (zero GPU).

Tests whether |v_ij| (continuous magnitude) carries kd information
beyond the sign channel. Dual basis (U_src / U_F3), dose confound
control (ds = ||D@U.T||). Report contains full step table.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4353_amp_kd')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
P22_RES = os.path.join(BASE, 'result', 'p4322_f3_subspace')
PREREG = os.path.join(BASE, 'p4353_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

N_PERM = 1000
EPS_MIN = 0.02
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


def kw_stat(vals, labels):
    """Kruskal-Wallis H statistic via ranks (standard formula)."""
    from scipy.stats import rankdata
    ranks = rankdata(vals)
    n = len(vals)
    s = 0.0
    for c in np.unique(labels):
        r = ranks[labels == c]
        s += len(r) * (r.mean() - (n + 1) / 2) ** 2
    H = 12.0 / (n * (n + 1)) * s
    # tie correction
    _, cnt = np.unique(vals, return_counts=True)
    tie = 1.0 - np.sum(cnt ** 3 - cnt) / (n ** 3 - n)
    return H / tie if tie > 0 else H


def stage_selftest():
    rng = np.random.default_rng(RNG_SEED)
    # trap: identical distributions -> H below chi2(2) 95% quantile
    x = np.concatenate([rng.normal(size=50) for _ in range(3)])
    lab = np.repeat([0, 1, 2], 50)
    assert kw_stat(x, lab) < 5.99
    # trap: perfectly separated -> H near n-1
    y = lab.astype(float) * 10
    assert kw_stat(y, lab) > 100
    # trap: perm p ~ uniform for null
    p = float((np.sum([kw_stat(x[rng.permutation(150)], lab)
                       >= kw_stat(x, lab) for _ in range(100)]) + 1) / 101)
    assert 0.2 < p < 0.9, p
    assert EPS_MIN == 0.02
    print('SELFTEST PASS')


def stage_main(model):
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19
    import p4322_f3_subspace as P22

    cls = P19.CLS_WORDS
    idx = {w: i for i, w in enumerate(cls)}
    rows = seed_rows()
    kd = np.array([idx[r[1]] for r in rows])
    last = P19.LAYERS_BY_MODEL[model] - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)

    rng = np.random.default_rng(RNG_SEED)

    def kw_p(vals):
        h0 = kw_stat(vals, kd)
        perm = np.array([kw_stat(vals[rng.permutation(156)], kd)
                         for _ in range(N_PERM)])
        return float(h0), float((np.sum(perm >= h0) + 1)
                                / (len(perm) + 1))

    bases = {'U_src': U_src, 'U_F3': U_f3}
    table = {}
    ctrl_ok = False
    for bname, U in bases.items():
        for si in range(5):
            z = np.load(os.path.join(P38_RES,
                                     f'states_{model}_step{si}.npz'))
            D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
            proj = D @ U.T
            axes_rep = {}
            for j in range(3):
                h, p = kw_p(np.abs(proj[:, j]))
                eps2 = h / (156 - 1)
                axes_rep[f'ax{j}'] = dict(
                    H=round(float(h), 3), p=p,
                    eps2=round(float(eps2), 4),
                    weak=bool(eps2 < EPS_MIN))
            # dose confound control: total projection norm
            h_d, p_d = kw_p(np.linalg.norm(proj, axis=1))
            axes_rep['dose'] = dict(H=round(float(h_d), 3), p=p_d)
            if si == 0:
                if any(axes_rep[f'ax{j}']['p'] < 0.05 for j in range(3)):
                    ctrl_ok = True
            table[f'{bname}:step{si}'] = axes_rep

    if not ctrl_ok:
        verdict = 'INSTRUMENT_FAIL'
    else:
        sig_steps = 0
        for si in range(1, 5):
            r = table[f'U_src:step{si}']
            if any(r[f'ax{j}']['p'] < 0.05 for j in range(3)):
                sig_steps += 1
        verdict = ('AMPLITUDE_CARRIES_KD' if sig_steps >= 2
                   else 'AMPLITUDE_NOT_CARRIER')

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(N_PERM=N_PERM, EPS_MIN=EPS_MIN,
                         ctrl_ok=bool(ctrl_ok),
                         sig_steps_main_basis=sig_steps
                         if not verdict == 'INSTRUMENT_FAIL' else None),
               table=table)
    out = os.path.join(RES, f'report_{model}.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    return verdict


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen',
                    choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        stage_selftest()
    else:
        stage_main(a.model)
