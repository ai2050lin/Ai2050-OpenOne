#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4232 GLM_THRESHOLD_LAYER_LOCATE — zero-GPU layer localization of the glm
alpha-grid threshold nonlinearity (P4229 frozen data): decay layer of the
negative-alpha arms L35-39 + full-layer renorm-neutrality verification.
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BASE = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4229_glm_dose_grid')
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result',
                   'p4232_glm_threshold_layer')
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location(
    'p2', os.path.join(HERE, 'p4222_complement_intervention.py'))
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')

LAYERS = list(range(34, 40))
GLM_EPS = 1.5625e-07

FROZEN = {  # P4229 report_main.json grid med
    's-1.0_2.0_L34': -1.2532290964372779,
    's-1.0_2.0_L39': -1.0186896642623482,
    's-0.5_2.0_L34': -1.8072422557994416,
    's-0.5_2.0_L39': -1.1872429836509775,
    's0.0_2.0_L34': -1.3341605139726802,
    'same_2.0_L34': 1.416848380657536,
    'same_2.0_L39': 1.3558241457947613,
}
TOL_A1 = 1e-9
TOL_A2 = 1e-6
DECAY_RATIO = 0.5
RN_MED = 0.01
RN_P = 0.05


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps=GLM_EPS):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


# ---------------------------------------------------------------------------
def load_all():
    prof = np.load(os.path.join(BASE, 'profiles.npz'))
    st = np.load(os.path.join(BASE, 'glm_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(BASE, 'glm_vectors.npz'))
    return prof, st, vz


def full_path_recompute(st, vz, grows, key, l):
    W, g = p2.load_two(p2.MODELS['glm']['dir'])
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(p2.MODELS['glm']['dir'],
                                       local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(x, add_special_tokens=False)[0]
                   for x in p2.PARENTS])
    U = g[None, :] * W[cq]
    ha = st[f'h{l}_{key}'].astype(np.float64)
    hb = st[f'h{l}_base'].astype(np.float64)
    proj = (rmsn(ha) - rmsn(hb))[grows] @ U.T
    return p2.max6_of(proj, vz['gold_j'].astype(int))


def sep_curve(prof, arm):
    out = {}
    for l in LAYERS:
        m, p = p2.paired_sep(prof[f'{arm}_L{l}_max6'],
                             prof[f'rand_2.0_L{l}_max6'])
        out[l] = (m, p)
    return out


def decay_layer(curve, l34_med, ratio=DECAY_RATIO):
    thr = ratio * abs(l34_med)
    for l in sorted(k for k in curve if k > 34):
        if abs(curve[l][0]) <= thr:
            return l
    return None


# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    prof, st, vz = load_all()
    grows = st['gold_rows'].astype(int)
    devs = []
    for l in (34, 36, 39):
        m6e, _ = full_path_recompute(st, vz, grows, 's-0.5_2.0', l)
        devs.append(float(np.abs(m6e - prof['s-0.5_2.0_L%d_max6' % l]).max()))
    res['s1_recompute_max'] = max(devs)
    assert res['s1_recompute_max'] < TOL_A2, 's1'
    z0 = np.zeros(6)
    m2, p2_ = p2.paired_sep(z0, z0)
    assert p2_ == 1.0 and m2 == 0.0, 's2'
    dev3 = 0.0
    for k, v in FROZEN.items():
        arm, L = k.rsplit('_L', 1)
        m, _ = p2.paired_sep(prof[f'{arm}_L{L}_max6'],
                             prof[f'rand_2.0_L{L}_max6'])
        dev3 = max(dev3, abs(m - v))
    res['s3_anchor_dev'] = dev3
    assert dev3 < TOL_A1, 's3'
    log('selftest PASS ' + json.dumps(
        {k: float(f'{v:.3e}') for k, v in res.items()}))
    return res


# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4232, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'secondary': {}, 'verdict': {}}
    prof, st, vz = load_all()
    grows = st['gold_rows'].astype(int)

    # ---- anchors ---------------------------------------------------------
    anc = report['anchors']
    dev3 = 0.0
    for k, v in FROZEN.items():
        arm, L = k.rsplit('_L', 1)
        m, _ = p2.paired_sep(prof[f'{arm}_L{L}_max6'],
                             prof[f'rand_2.0_L{L}_max6'])
        dev3 = max(dev3, abs(m - v))
    anc['g_a1'] = bool(dev3 < TOL_A1)
    anc['g_a1_dev'] = float(dev3)
    devs = []
    for l in (34, 36, 39):
        m6e, _ = full_path_recompute(st, vz, grows, 's-0.5_2.0', l)
        devs.append(float(np.abs(m6e - prof['s-0.5_2.0_L%d_max6' % l]).max()))
    anc['g_a2'] = bool(max(devs) < TOL_A2)
    anc['g_a2_dev'] = float(max(devs))
    log(f"anchors: g_a1 dev={dev3:.3e} g_a2 dev={max(devs):.3e}")

    # ---- G-M1: decay layer of negative-alpha arms -------------------------
    s_arms = ['s-1.0_2.0', 's-0.5_2.0', 's0.0_2.0', 's0.5_2.0', 'same_2.0']
    curves = {arm: sep_curve(prof, arm) for arm in s_arms}
    report['gates']['sep_curves'] = {
        arm: {str(l): {'med': curves[arm][l][0], 'p': curves[arm][l][1]}
              for l in LAYERS} for arm in s_arms}
    rep_arm = 's-0.5_2.0'
    dl = {}
    for arm in s_arms:
        l34 = curves[arm][34][0]
        dl[arm] = decay_layer(curves[arm], l34)
    report['gates']['decay_layers'] = {
        k: (int(v) if v is not None else None) for k, v in dl.items()}
    rob = {}
    for ratio in (0.4, 0.5, 0.6):
        rl = {}
        for arm in ('s-0.5_2.0', 's0.0_2.0', 's-1.0_2.0'):
            rl[arm] = decay_layer(curves[arm], curves[arm][34][0], ratio)
        rob[f'ratio_{ratio}'] = {k: (int(v) if v is not None else None)
                                 for k, v in rl.items()}
    report['gates']['ratio_robustness'] = rob
    log('decay layers: ' + json.dumps(
        {k: str(v) for k, v in dl.items()}))

    # ---- G-M2: renorm neutrality across all layers ------------------------
    rn = {}
    renorm_ok = True
    for al in ('-1.0', '-0.5', '0.0'):
        na, sa = f'n{al}_2.0', f's{al}_2.0'
        for l in LAYERS:
            m, p = p2.paired_sep(prof[f'{na}_L{l}_max6'],
                                 prof[f'{sa}_L{l}_max6'])
            ok = bool(abs(m) <= RN_MED and p >= RN_P)
            renorm_ok = renorm_ok and ok
            rn[f'{na}_vs_{sa}_L{l}'] = {'med': m, 'p': p, 'neutral': ok}
    report['gates']['renorm_full_layer'] = {'all_neutral': bool(renorm_ok),
                                            'pairs': rn}
    log(f'renorm full-layer neutral: {renorm_ok}')

    # ---- secondary --------------------------------------------------------
    sec = report['secondary']
    sec['gold_med'] = {
        arm: {str(l): float(np.median(prof[f'{arm}_L{l}_gold']))
              for l in LAYERS}
        for arm in s_arms}
    # alpha-curve shape per layer: valley position & zero crossing
    shape = {}
    alphavals = {'s-1.0_2.0': -1.0, 's-0.5_2.0': -0.5, 's0.0_2.0': 0.0,
                 's0.5_2.0': 0.5, 'same_2.0': 1.0}
    for l in LAYERS:
        meds = {alphavals[a]: curves[a][l][0] for a in s_arms}
        valley = min(meds, key=lambda a: meds[a])
        zero = None
        for i, a in enumerate(sorted(meds)):
            if i > 0:
                aa = sorted(meds)[i - 1]
                if meds[aa] > 0 >= meds[a] or meds[aa] < 0 <= meds[a]:
                    t = abs(meds[aa]) / (abs(meds[aa]) + abs(meds[a]))
                    zero = aa + t * (a - aa)
        shape[str(l)] = {'valley_alpha': valley,
                         'valley_med': meds[valley],
                         'zero_cross': (float(zero) if zero is not None
                                        else None)}
    sec['alpha_curve_shape'] = shape

    # ---- verdict ----------------------------------------------------------
    if SMOKE:
        verdict = 'SMOKE_INVALID_BY_DESIGN'
    elif not (anc['g_a1'] and anc['g_a2']):
        verdict = 'INVALID_ANCHORS'
    else:
        lst = dl[rep_arm]
        if lst is None:
            verdict = 'NO_DECAY'
        elif lst in (35, 36):
            verdict = 'EARLY_DECAY'
        elif lst == 37:
            verdict = 'MID_DECAY'
        else:
            verdict = 'LATE_DECAY'
        if not renorm_ok:
            bad = [k for k, v in rn.items() if not v['neutral']]
            verdict += '_RENORM_LAYER_' + '_'.join(
                k.rsplit('_L', 1)[1] for k in sorted(bad)[:3])
        report['verdict']['rep_arm'] = rep_arm
        report['verdict']['renorm_all_neutral'] = bool(renorm_ok)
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
