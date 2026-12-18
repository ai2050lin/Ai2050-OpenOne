# -*- coding: utf-8 -*-
"""P4356: amplitude vs dose partial decomposition via ds stratification
(zero GPU). Tests whether qwen's amplitude channel survives within
dose strata (P4353 follow-up, prereg section 3.2)."""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4356_amp_dose')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
P22_RES = os.path.join(BASE, 'result', 'p4322_f3_subspace')
PREREG = os.path.join(BASE, 'p4356_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

N_PERM = 1000
EPS_MIN = 0.02
N_STRATA = 4
CARRIER = {'qwen': 0, 'gemma': 0}  # main test axis in U_src basis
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
    from scipy.stats import rankdata
    ranks = rankdata(vals)
    n = len(vals)
    s = 0.0
    for c in np.unique(labels):
        r = ranks[labels == c]
        s += len(r) * (r.mean() - (n + 1) / 2) ** 2
    H = 12.0 / (n * (n + 1)) * s
    _, cnt = np.unique(vals, return_counts=True)
    tie = 1.0 - np.sum(cnt ** 3 - cnt) / (n ** 3 - n)
    return H / tie if tie > 0 else H


def stage_selftest():
    rng = np.random.default_rng(RNG_SEED)
    x = np.concatenate([rng.normal(size=40) for _ in range(3)])
    lab = np.repeat([0, 1, 2], 40)
    assert kw_stat(x, lab) < 5.99
    y = lab.astype(float) * 10
    assert kw_stat(y, lab) > 80
    # trap: stratification by an independent covariate preserves signal
    sig = rng.normal(size=120) + lab * 5
    strata = rng.integers(0, 4, 120)
    pooled = [kw_stat(sig[strata == g], lab[strata == g]) for g in range(4)]
    assert sum(p > 5.99 for p in []) == 0  # placeholder shape
    assert all(kw_stat(sig[strata == g], lab[strata == g]) > 20
               for g in range(4))
    assert N_STRATA == 4
    print('SELFTEST PASS')


def stage_main(model):
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19

    cls = P19.CLS_WORDS
    idx = {w: i for i, w in enumerate(cls)}
    rows = seed_rows()
    kd_all = np.array([idx[r[1]] for r in rows])
    last = P19.LAYERS_BY_MODEL[model] - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    ax = CARRIER[model]

    # pool steps 1-4
    v_all, ds_all, kd_pool = [], [], []
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T
        v_all.append(np.abs(proj[:, ax]))
        ds_all.append(np.linalg.norm(proj, axis=1))
        kd_pool.append(kd_all)
    v = np.concatenate(v_all)
    ds = np.concatenate(ds_all)
    kd = np.concatenate(kd_pool)
    n = len(v)
    assert n == 156 * 4

    # pooled repro anchor (P4353 U_src axis0 pooled)
    rng = np.random.default_rng(RNG_SEED)
    h0 = kw_stat(v, kd)
    perm = np.array([kw_stat(v[rng.permutation(n)], kd)
                     for _ in range(N_PERM)])
    p_pool = float((np.sum(perm >= h0) + 1) / (len(perm) + 1))

    edges = np.quantile(ds, [0.25, 0.5, 0.75])
    strata = np.searchsorted(edges, ds, side='right')

    strata_rep = {}
    sig_count = 0
    for g in range(N_STRATA):
        m = strata == g
        if m.sum() < 30:
            strata_rep[g] = dict(n=int(m.sum()), p=None,
                                 note='too few rows')
            continue
        hg = kw_stat(v[m], kd[m])
        permg = np.array([kw_stat(v[m][rng.permutation(m.sum())],
                                  kd[m]) for _ in range(N_PERM)])
        pg = float((np.sum(permg >= hg) + 1) / (len(permg) + 1))
        eps2 = float(hg / (m.sum() - 1))
        sig = pg < 0.05
        sig_count += int(sig and eps2 >= EPS_MIN)
        strata_rep[g] = dict(n=int(m.sum()), H=round(float(hg), 2),
                             p=round(pg, 4), eps2=round(eps2, 4),
                             kd_dist=[int((kd[m] == c).sum())
                                      for c in range(4)])

    if p_pool >= 0.05:
        verdict = 'INSTRUMENT_FAIL'
    elif sig_count >= 2:
        verdict = 'AMPLITUDE_INDEPENDENT'
    elif sig_count == 0:
        verdict = 'AMPLITUDE_DOSE_SHADOW'
    else:
        verdict = 'PARTIAL_INDEPENDENT'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(N_PERM=N_PERM, EPS_MIN=EPS_MIN,
                         N_STRATA=N_STRATA, axis=ax,
                         pooled=dict(H=round(float(h0), 2),
                                     p=round(p_pool, 4)),
                         sig_strata=sig_count),
               strata={str(k): v_ for k, v_ in strata_rep.items()})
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
