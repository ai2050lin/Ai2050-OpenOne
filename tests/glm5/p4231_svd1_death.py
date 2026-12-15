#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4231 SVD1_FAIL_MECHANISM — zero-GPU locate the layer where the svd1 arm
dies (alive at L34, dead/reversed at L39 in P4228). Uses frozen P4228
profiles.npz (all-arm all-layer max6/gold) + qwen_states.npz (states L34-39).
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BASE = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4228_comp_rank_dose')
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4231_svd1_death_locate')
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')

LAYERS = list(range(34, 40))
GATE_KILL = 0.78015

FROZEN = {  # P4228 report_main.json primary med
    'svd1_2.0_L34': -1.9533916038425945,
    'svd1_2.0_L39': 0.7070423525801933,
    'svd2_2.0_L34': -1.977289286582271,
    'svd2_2.0_L39': -1.5246429831065593,
    'comp_rand_2.0_L34': -1.1153934936400431,
    'comp_rand_2.0_L39': -0.39876286325242016,
}
TOL_A1 = 1e-9
TOL_A2 = 1e-6


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps=1e-06):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def paired_sep(a, b):
    d = a - b
    if np.abs(d).max() == 0:
        return 0.0, 1.0
    try:
        p = stats.wilcoxon(d).pvalue
    except ValueError:
        p = 1.0
    return float(np.median(d)), float(p)


def max6_of(proj, gold_j):
    """Per-entity gold mask (P4222 semantics): excludes entity i's own gold
    column only; global column exclusion would leak gold for entities whose
    class is absent elsewhere (this batch covers 3/7 classes)."""
    n = proj.shape[0]
    om = np.ones((n, proj.shape[1]), bool)
    om[np.arange(n), gold_j] = False
    return proj[om].reshape(n, proj.shape[1] - 1).max(1), proj[
        np.arange(n), gold_j]


# ---------------------------------------------------------------------------
def load_profiles():
    z = np.load(os.path.join(BASE, 'profiles.npz'))
    return z


def sep_curve(prof, arm, rand='rand_2.0'):
    out = {}
    for l in LAYERS:
        m, p = paired_sep(prof[f'{arm}_L{l}_max6'],
                          prof[f'{rand}_L{l}_max6'])
        out[l] = (m, p)
    return out


def death_layer(curve):
    for l in sorted(k for k in curve if k > 34):
        if abs(curve[l][0]) <= GATE_KILL:
            return l
    return None


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    vz = np.load(os.path.join(BASE, 'qwen_vectors.npz'))
    U = vz['U_rows'].astype(np.float64)          # (7, 5120)
    gj = vz['gold_j'].astype(int)
    grows = np.load(os.path.join(BASE, 'qwen_states.npz'))['gold_rows']
    st = np.load(os.path.join(BASE, 'qwen_states.npz'))
    prof = load_profiles()
    # s1: full-path recompute of svd1 profiles vs frozen profiles.npz
    devs = []
    for l in LAYERS:
        ha = st[f'h{l}_svd1_2.0'].astype(np.float64)
        hb = st[f'h{l}_base'].astype(np.float64)
        proj = (rmsn(ha) - rmsn(hb))[grows] @ U.T
        m6e, _ = max6_of(proj, gj)
        dev = float(np.abs(m6e - prof[f'svd1_2.0_L{l}_max6']).max())
        devs.append(dev)
    res['s1_profile_recompute_max'] = max(devs)
    assert res['s1_profile_recompute_max'] < TOL_A2, 's1'
    # s2: paired_sep zero branch
    z0 = np.zeros(6)
    m2, p2 = paired_sep(z0, z0)
    assert p2 == 1.0 and m2 == 0.0, 's2'
    # s3: frozen anchor reproduction from profiles
    dev3 = 0.0
    for k, v in FROZEN.items():
        arm, L = k.rsplit('_L', 1)
        m, _ = paired_sep(prof[f'{arm}_L{L}_max6'],
                          prof[f'rand_2.0_L{L}_max6'])
        dev3 = max(dev3, abs(m - v))
    res['s3_anchor_dev'] = dev3
    assert dev3 < TOL_A1, 's3'
    # s4: cosine finite & bounded (synthetic)
    rng = np.random.default_rng(4231)
    a, b = rng.standard_normal((5, 8)), rng.standard_normal((5, 8))
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1)
                           * np.linalg.norm(b, axis=-1))
    assert np.isfinite(c).all() and np.abs(c).max() <= 1 + 1e-12, 's4'
    log('selftest PASS ' + json.dumps(
        {k: float(f'{v:.3e}') for k, v in res.items()}))
    return res


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4231, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'secondary': {}, 'verdict': {}}
    prof = load_profiles()
    st = np.load(os.path.join(BASE, 'qwen_states.npz'))
    vz = np.load(os.path.join(BASE, 'qwen_vectors.npz'))
    grows = st['gold_rows'].astype(int)

    # ---- anchors ----------------------------------------------------------
    anc = report['anchors']
    dev3 = 0.0
    for k, v in FROZEN.items():
        arm, L = k.rsplit('_L', 1)
        m, _ = paired_sep(prof[f'{arm}_L{L}_max6'],
                          prof[f'rand_2.0_L{L}_max6'])
        dev3 = max(dev3, abs(m - v))
    anc['g_a1'] = bool(dev3 < TOL_A1)
    anc['g_a1_dev'] = float(dev3)
    # s1-style recompute (svd1 all layers)
    U = vz['U_rows'].astype(np.float64)
    gj = vz['gold_j'].astype(int)
    devs = []
    for l in LAYERS:
        ha = st[f'h{l}_svd1_2.0'].astype(np.float64)
        hb = st[f'h{l}_base'].astype(np.float64)
        proj = (rmsn(ha) - rmsn(hb))[grows] @ U.T
        m6e, _ = max6_of(proj, gj)
        devs.append(float(np.abs(m6e - prof[f'svd1_2.0_L{l}_max6']).max()))
    anc['g_a2'] = bool(max(devs) < TOL_A2)
    anc['g_a2_dev'] = float(max(devs))
    log(f"anchors: g_a1 dev={dev3:.3e} g_a2 dev={max(devs):.3e}")

    # ---- primary: separation curves & death layers ------------------------
    arms_curve = ['svd1_2.0', 'svd2_2.0', 'svd4_2.0', 'svd6_2.0',
                  'tail2_2.0', 'comp_rand_2.0', 'same_2.0']
    curves = {}
    for arm in arms_curve:
        curves[arm] = sep_curve(prof, arm)
    report['gates']['sep_curves'] = {
        arm: {str(l): {'med': curves[arm][l][0], 'p': curves[arm][l][1]}
              for l in LAYERS} for arm in arms_curve}
    dl = {arm: death_layer(curves[arm]) for arm in arms_curve}
    report['gates']['death_layers'] = {k: (int(v) if v is not None else None)
                                       for k, v in dl.items()}
    log('death layers: ' + json.dumps({k: str(v) for k, v in dl.items()}))

    # gate robustness: L* under GATE_KILL +/- 0.1
    rob = {}
    for gk in (GATE_KILL - 0.1, GATE_KILL, GATE_KILL + 0.1):
        def dth(arm):
            for l in sorted(k for k in curves[arm] if k > 34):
                if abs(curves[arm][l][0]) <= gk:
                    return l
            return None
        rob[f'gate_{gk:.3f}'] = {'svd1': dth('svd1_2.0'),
                                 'svd2': dth('svd2_2.0')}
    report['gates']['gate_robustness'] = rob

    # ---- secondary --------------------------------------------------------
    sec = report['secondary']
    # 1. state-space cosine curves at gold rows
    hkeys = {'svd1': 'svd1_2.0', 'svd2': 'svd2_2.0', 'same': 'same_2.0',
             'rand': 'rand_2.0'}
    deltas = {}
    for name, key in hkeys.items():
        deltas[name] = {l: (st[f'h{l}_{key}'].astype(np.float64)
                            - st[f'h{l}_base'].astype(np.float64))[grows]
                        for l in LAYERS}
    cosc = {}
    for pair in (('svd1', 'svd2'), ('svd1', 'same'), ('svd1', 'rand')):
        row = {}
        for l in LAYERS:
            a, b = deltas[pair[0]][l], deltas[pair[1]][l]
            na = np.linalg.norm(a, axis=-1)
            nb = np.linalg.norm(b, axis=-1)
            cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-12)
            row[str(l)] = float(np.median(cos))
        cosc[f'{pair[0]}_vs_{pair[1]}'] = row
    sec['state_cos_med'] = cosc

    # 2. gold channel med curves
    sec['gold_med'] = {
        arm: {str(l): float(np.median(prof[f'{arm}_L{l}_gold']))
              for l in LAYERS}
        for arm in ('svd1_2.0', 'svd2_2.0', 'same_2.0')}

    # 3. dose similarity: svd1_2.0 vs comp_rand_1.0
    dsim = {}
    for l in LAYERS:
        m, p = paired_sep(prof['svd1_2.0_L%d_max6' % l],
                          prof['comp_rand_1.0_L%d_max6' % l])
        dsim[str(l)] = {'med': m, 'p': p}
    sec['svd1_2.0_vs_comp_rand_1.0'] = dsim

    # ---- verdict ----------------------------------------------------------
    if SMOKE:
        verdict = 'SMOKE_INVALID_BY_DESIGN'
    elif not (anc['g_a1'] and anc['g_a2']):
        verdict = 'INVALID_ANCHORS'
    else:
        lst = dl['svd1_2.0']
        l2 = dl['svd2_2.0']
        if lst is None:
            verdict = 'FULL_LAYER_SURVIVAL'
        elif lst == 35:
            verdict = 'EARLY_DEATH'
        elif lst in (36, 37):
            verdict = 'MID_DEATH'
        else:
            verdict = 'LATE_DEATH'
        report['verdict']['svd2_death_layer'] = (int(l2) if l2 is not None
                                                 else None)
    report['verdict']['name'] = verdict
    log(f'VERDICT: {verdict}')

    rname = 'report_smoke.json' if SMOKE else 'report_main.json'
    with open(os.path.join(OUT, rname), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=float)
    log('report saved')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        analyze()


if __name__ == '__main__':
    main()
