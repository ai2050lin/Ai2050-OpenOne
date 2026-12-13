# -*- coding: utf-8 -*-
"""P4043: epsilon-domain universality -- add GLM4-9B column to the
cross-model dose-response table (zero GPU).

Data: p4027_geomsteer report (GLM sweep, alpha_nat, op_norm_med)
      p4024_eqsuf states (GLM all layers) -> L34 residual decomposition
      p4034 reports + p4038 report -> qwen/gemma slopes (consistency trap)
Gates: G-E1 GLM extrapolation, G-E2 3-model conservation, G-E3 trap.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4043_epscale'
SRC27 = ROOT / 'tests/glm5/result/p4027_geomsteer'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC34 = ROOT / 'tests/glm5/result/p4034_xsteer'
SRC38 = ROOT / 'tests/glm5/result/p4038_shrink'
L = 34
DOSES = ['0.25', '0.5', '1.0', '1.5', '2.0']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def slope_through_origin(eps, dy):
    """LS slope with intercept fixed at 0; max relative nonlinearity."""
    eps = np.asarray(eps, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    k = float((eps * dy).sum() / (eps * eps).sum() + 1e-12)
    pred = k * eps
    rel = np.abs(dy - pred) / np.maximum(np.abs(dy), 1e-12)
    return k, float(rel.max())


def glm_norms():
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    h = np.asarray(st[L], dtype=np.float64)               # (360, 4096)
    mu = h.mean(axis=0)
    h_med = float(np.median(np.linalg.norm(h, axis=1)))
    resid_med = float(np.median(np.linalg.norm(h - mu, axis=1)))
    return h_med, resid_med


def sweep_meds(report, doses=DOSES):
    """median of same/rand arms per dose from a 4027/4034-style report."""
    sw = report['sweep_delta_cos']
    same, rand = [], []
    for d in doses:
        same.append(float(np.median(sw[d]['same'])))
        rand.append(float(np.median(sw[d]['rand'])))
    return same, rand


def run():
    r27 = json.loads((SRC27 / 'report_main.json').read_text(
        encoding='utf-8'))
    r38 = json.loads((SRC38 / 'report_main.json').read_text(
        encoding='utf-8'))
    a_nat = r27['alpha_nat']
    eps = [a_nat * float(d) for d in DOSES]
    same, rand = sweep_meds(r27)
    k_glm, nl_glm = slope_through_origin(eps, same)
    k_glm_r, nl_glm_r = slope_through_origin(eps, rand)

    # GLM residual-domain decomposition at L34 (4024 states)
    h_med, resid_med = glm_norms()
    op_med = r27['op_norm_med']
    alpha_resid_glm = op_med / resid_med
    op_h_glm = op_med / h_med
    cross_src = r27['h_norm'] / h_med

    # G-E3: recompute qwen/gemma from 4034 reports, compare to 4038
    diffs = {}
    rq = json.loads((SRC34 / 'report_main_qwen.json').read_text(
        encoding='utf-8'))
    rg = json.loads((SRC34 / 'report_main_gemma.json').read_text(
        encoding='utf-8'))
    recomp = {}
    for m, rep in (('qwen', rq), ('gemma', rg)):
        a = rep['alpha_nat']
        e = [a * float(d) for d in DOSES]
        s, rd = sweep_meds(rep)
        k_s, nl_s = slope_through_origin(e, s)
        ref = r38['slopes'][m]['slope_same']
        diffs[m] = abs(k_s - ref)
        recomp[m] = {'slope_same': k_s, 'ref': ref, 'diff': abs(k_s - ref)}
    g_e3 = bool(max(diffs.values()) < 1e-9)

    g_e1 = bool(0.15 <= k_glm <= 0.45 and nl_glm < 0.5)
    ks = [k_glm, recomp['qwen']['slope_same'], recomp['gemma']['slope_same']]
    g_e2 = bool(max(ks) / min(ks) < 2.0)

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'L': L, 'doses': DOSES,
                 'sha4024': hashlib.sha256(
                     (SRC24 / 'states_all_layers.npy').read_bytes()
                 ).hexdigest()[:16]},
        'glm': {'alpha_nat': a_nat, 'eps': eps, 'same': same, 'rand': rand,
                'slope_same': k_glm, 'nonlin_same': nl_glm,
                'slope_rand': k_glm_r, 'nonlin_rand': nl_glm_r,
                'spec_ratio': k_glm / max(k_glm_r, 1e-12),
                'op_norm_med': op_med, 'h_med_4024': h_med,
                'resid_med_4024': resid_med,
                'alpha_resid': alpha_resid_glm, 'op_h': op_h_glm,
                'cross_source_h_ratio': cross_src},
        'qwen_gemma_recompute': recomp,
        'three_model_table': {
            'GLM4-9B': {'alpha_nat': a_nat, 'op_h': op_h_glm,
                        'alpha_resid': alpha_resid_glm, 'k_eps': k_glm,
                        'nonlin': nl_glm},
            'qwen': {'alpha_nat': r38['slopes']['qwen']['alpha_nat'],
                     'op_h': 0.2866, 'alpha_resid': 0.638,
                     'k_eps': r38['slopes']['qwen']['slope_same'],
                     'nonlin': r38['slopes']['qwen']['nonlin_same']},
            'gemma': {'alpha_nat': r38['slopes']['gemma']['alpha_nat'],
                      'op_h': 0.0995, 'alpha_resid': 0.645,
                      'k_eps': r38['slopes']['gemma']['slope_same'],
                      'nonlin': r38['slopes']['gemma']['nonlin_same']}},
        'k_ratio_max_min': max(ks) / min(ks),
        'gates': {'G-E1': g_e1, 'G-E2': g_e2, 'G-E3': g_e3},
    }
    n = sum(report['gates'].values())
    report['verdict'] = ('EPS_UNIVERSAL_PASS' if n == 3 else
                         'EPS_UNIVERSAL_PARTIAL' if n == 2 else
                         'EPS_UNIVERSAL_REJECT')
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'GLM: k_eps={k_glm:.4f} nonlin={nl_glm:.3f} '
        f'alpha_resid={alpha_resid_glm:.4f} op_h={op_h_glm:.4f} '
        f'cross_src={cross_src:.3f}')
    log(f'gates={report["gates"]} k_max/min={max(ks) / min(ks):.3f} '
        f'verdict={report["verdict"]}')
    log(f'report -> {out}')


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    # trap 1: exact linear recovery
    eps = [0.1, 0.2, 0.4, 0.8]
    k, nl = slope_through_origin(eps, [0.03 * e for e in eps])
    assert abs(k - 0.03) < 1e-9 and nl < 1e-6, (k, nl)
    # trap 2: 20% nonlinearity detected
    dy = [0.3 * e * (1.2 if e == eps[-1] else 1.0) for e in eps]
    k2, nl2 = slope_through_origin(eps, dy)
    assert 0.10 < nl2 < 0.35, nl2
    # trap 3: mu-shift invariance of residual norm decomposition
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 8))
    mu = X.mean(axis=0)
    r1 = float(np.median(np.linalg.norm(X - mu, axis=1)))
    X2 = X + 100.0
    mu2 = X2.mean(axis=0)
    r2 = float(np.median(np.linalg.norm(X2 - mu2, axis=1)))
    assert abs(r1 - r2) < 1e-9
    # trap 4: 4024 key completeness
    mat = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    assert len(keys) == 360
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    assert st.shape == (40, 360, 4096), st.shape
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        run()
