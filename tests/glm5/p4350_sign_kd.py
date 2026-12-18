# -*- coding: utf-8 -*-
"""P4350: sign-kd row-level mutual information (zero GPU).

Frozen inputs: p4338_gen_rule2 states_{model}_step{si}.npz (Hr/Hd),
P19.source_subspaces U_src, main axis frozen from P4346 gate
(qwen=0, gemma=1). All row order follows seed_rows (ks outer, kd, e).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4350_sign_kd')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
P22_RES = os.path.join(BASE, 'result', 'p4322_f3_subspace')
PREREG = os.path.join(BASE, 'p4350_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

sys_paths = [BASE, os.path.join(BASE, '..', 'gpt5')]
MAIN_AXIS = {'qwen': 0, 'gemma': 1}
AXES = [0, 1, 2]
N_PERM = 1000
MI_RATIO = 1.5
RNG_SEED = 20261216


def _setup_paths():
    for p in sys_paths:
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)


def seed_rows():
    """Verbatim row order shared with p4338 (asserted there)."""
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
    """Mutual information in nats between discrete x and y."""
    n = len(x)
    mi = 0.0
    for a in np.unique(x):
        for b in np.unique(y):
            pab = np.mean((x == a) & (y == b))
            if pab == 0:
                continue
            pa = np.mean(x == a)
            pb = np.mean(y == b)
            mi += pab * np.log(pab / (pa * pb))
    return mi


def perm_p(stat, perm_stats):
    return float((np.sum(perm_stats >= stat) + 1) / (len(perm_stats) + 1))


def ovr_auc(vals, labels):
    """Mean one-vs-rest AUC of continuous vals predicting labels."""
    from scipy import stats as _s  # noqa: F401  (import guard only)
    aucs = []
    for c in np.unique(labels):
        pos = vals[labels == c]
        neg = vals[labels != c]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Mann-Whitney AUC
        n1, n2 = len(pos), len(neg)
        ranks = _s.rankdata(np.concatenate([pos, neg]))
        r1 = ranks[:n1].sum()
        aucs.append((r1 - n1 * (n1 + 1) / 2) / (n1 * n2))
    return float(np.mean(aucs))


def stage_selftest():
    from scipy.stats import rankdata
    rng = np.random.default_rng(RNG_SEED)
    # trap: MI of independent variables ~ 0
    x = rng.integers(0, 3, 2000)
    y = rng.integers(0, 3, 2000)
    assert mi_disc(x, y) < 0.02, mi_disc(x, y)
    # trap: MI of perfectly dependent variables = log k (sampling tolerance)
    y2 = x.copy()
    assert abs(mi_disc(x, y2) - np.log(3)) < 0.01
    # trap: sign flip destroys sign-MI but continuous AUC direction flips
    v = rng.normal(size=500)
    lab = (v > 0).astype(int)
    assert mi_disc(np.sign(v), lab) > 0.9 * np.log(2)
    # trap: MI is invariant under sign flip (perfect negative dependence
    # is still perfect dependence); direction asymmetry belongs to AUC
    neg = -v
    assert abs(mi_disc(np.sign(neg), lab)
               - mi_disc(np.sign(v), lab)) < 1e-9
    # trap: ovr_auc of noise ~ 0.5
    a = ovr_auc(rng.normal(size=300), rng.integers(0, 3, 300))
    assert 0.4 < a < 0.6, a
    # trap: Mann-Whitney AUC core — perfect separation class2 vs class0
    lab2 = np.repeat([0, 1, 2], 20)
    vals2 = lab2.astype(float) * 10 + rng.normal(scale=0.1, size=60)
    pos2 = vals2[lab2 == 2]
    neg2 = vals2[lab2 == 0]
    ranks2 = rankdata(np.concatenate([pos2, neg2]))
    n1 = len(pos2)
    a_core = (ranks2[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg2))
    assert a_core > 0.99, a_core
    # and OvR mean over 3 ordinal classes is direction-insensitive (~0.5
    # here); direction handled by two-sided |AUC-0.5| perm in main
    a2 = ovr_auc(vals2, lab2)
    assert 0.3 < a2 < 0.7, a2
    print('SELFTEST PASS')


def stage_main(model):
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19
    import p4322_f3_subspace as P22
    from scipy.stats import rankdata

    cls = P19.CLS_WORDS
    idx = {w: i for i, w in enumerate(cls)}
    rows = seed_rows()
    ks = np.array([idx[r[0]] for r in rows])
    kd = np.array([idx[r[1]] for r in rows])
    last = P19.LAYERS_BY_MODEL[model] - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    main_ax = MAIN_AXIS[model]

    rng = np.random.default_rng(RNG_SEED)
    steps = {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T  # (156,3) signed scalars
        steps[si] = proj

    def block_stats(proj):
        out = {}
        for j in AXES:
            v = proj[:, j]
            s = np.sign(v)
            mi = mi_disc(s, kd)
            perm = np.array([mi_disc(s, kd[rng.permutation(156)])
                             for _ in range(N_PERM)])
            p_mi = perm_p(mi, perm)
            # continuous AUC with sign-symmetric null: permute kd
            auc = ovr_auc(v, kd)
            perm_auc = np.array([ovr_auc(v[rng.permutation(156)], kd)
                                 for _ in range(N_PERM // 2)])
            # two-sided: distance from 0.5
            d0 = abs(auc - 0.5)
            pd0 = np.abs(perm_auc - 0.5)
            p_auc = float((np.sum(pd0 >= d0) + 1) / (len(pd0) + 1))
            out[j] = dict(mi=round(float(mi), 4), p_mi=p_mi,
                          auc=round(auc, 4), p_auc=p_auc,
                          sign_pos=float((s > 0).mean()))
        return out

    # step0 positive control
    ctrl = block_stats(steps[0])
    mi_ks_0 = mi_disc(np.sign(steps[0][:, main_ax]), ks)
    perm_ks = np.array([mi_disc(np.sign(steps[0][:, main_ax]),
                                ks[rng.permutation(156)])
                        for _ in range(N_PERM)])
    p_ks_0 = perm_p(mi_ks_0, perm_ks)

    steps_rep = {}
    for si in range(1, 5):
        steps_rep[si] = block_stats(steps[si])

    # gates
    ctrl_ok = ctrl[main_ax]['p_mi'] < 0.05
    kd_gt_ks = mi_ks_0 < ctrl[main_ax]['mi']
    if not ctrl_ok or not kd_gt_ks:
        verdict = 'INSTRUMENT_FAIL'
    else:
        sig = {si: r for si, r in steps_rep.items()
               if r[main_ax]['p_mi'] < 0.05}
        other_sig = any(r[j]['p_mi'] < 0.05
                        for r in steps_rep.values() for j in AXES
                        if j != main_ax)
        main_vals = [steps_rep[si][main_ax]['mi'] for si in steps_rep]
        other_max = max(max(steps_rep[si][j]['mi'] for j in AXES
                            if j != main_ax) for si in steps_rep)
        if len(sig) >= 2 and min(main_vals) >= MI_RATIO * other_max \
                and other_max > 0:
            verdict = 'SCALAR_SIGN_CARRIES_KD'
        elif len(sig) >= 2:
            verdict = 'SCALAR_SIGN_DIFFUSE'
        else:
            verdict = 'SIGN_LOST_ON_GENERATION'

    rep = dict(
        model=model, verdict=verdict, prereg_sha=PREREG_SHA,
        main_axis=main_ax,
        gate=dict(N_PERM=N_PERM, MI_RATIO=MI_RATIO,
                  ctrl=dict(mi=ctrl[main_ax]['mi'],
                            p_mi=ctrl[main_ax]['p_mi'],
                            auc=ctrl[main_ax]['auc'],
                            p_auc=ctrl[main_ax]['p_auc']),
                  ctrl_mi_ks=round(float(mi_ks_0), 4),
                  ctrl_p_ks=p_ks_0,
                  ctrl_kd_gt_ks=bool(kd_gt_ks)),
        steps={str(k): v for k, v in steps_rep.items()},
        note='zero-GPU; D=Hd-Hr from p4338 frozen states; '
             'U_src=P19.source_subspaces')
    out = os.path.join(RES, f'report_{model}.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    print('report ->', out)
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
