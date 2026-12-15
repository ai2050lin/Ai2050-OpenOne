# -*- coding: utf-8 -*-
"""P4187 CARRY zero-GPU preflight (PREREG_CARRY_v1.md, frozen P4184).

Three preregistered preflight items, executed at their zero-GPU-feasible
scope:
  1. Projection-decomposition assertions on REAL delta fields (P4024
     class families, per-class centroid axis, per layer): identity
     par+nonmu==d, par.perp(nonmu)==0, nonmu norm <= d norm; plus frozen
     direction set (P4176 npz) cross-checks at matching layer semantics.
  2. Trajectory-level anchor: P4165 recovery rates are live-swap
     quantities and its lock-state fields were NOT persisted -> per-value
     recomputation is infeasible zero-GPU; DEGRADED to documented
     cross-checks (delta_energy shares vs arm recoveries, P4143 values).
  3. Endpoint nat-gap cross-family registry: frozen values from
     P4132/P4133/P4138/P4165 tabulated with frame comparability labels.

Non-gated preview: per-class axis_share by layer on P4024 (magnitude
preview for CARRY gates G-C1/G-C2 on class families).
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4187_carry_preflight')
P24 = os.path.join(RES, 'p4024_eqsuf')

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    rng = np.random.default_rng(4187)
    res = {}
    # s1: projection decomposition identity on synthetic field
    d = rng.standard_normal((6, 5, 32))
    mu = rng.standard_normal((5, 32))
    muhat = mu / np.linalg.norm(mu, axis=1, keepdims=True)
    par = (d * muhat[None]).sum(-1, keepdims=True) * muhat[None]
    nonmu = d - par
    assert np.allclose(par + nonmu, d, atol=1e-10)
    assert np.abs((par * nonmu).sum(-1)).max() < 1e-8
    assert (np.linalg.norm(nonmu, axis=-1)
            <= np.linalg.norm(d, axis=-1) + 1e-9).all()
    res['s1_decomp'] = 'ok'
    # s2: ordered orthogonalization (mu first, then top1) per P4169
    Pk = np.linalg.svd(rng.standard_normal((12, 32)),
                       full_matrices=False)[2][:4].T
    assert np.allclose(Pk.T @ Pk, np.eye(4), atol=1e-10)
    res['s2_orthobasis'] = 'ok'
    log('selftest PASS: ' + json.dumps(res))
    return res


def load_deltas():
    m20 = json.loads(open(os.path.join(RES, 'p4020_cone_src',
                                       'materials.json'),
                          encoding='utf-8').read())
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    st = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
    m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                          encoding='utf-8').read())
    idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}
    I = np.stack([st[:, idx[f'Q0ISA|{e}']] for e in es]).astype(np.float64)
    B = np.stack([st[:, idx[f'Q0BASE|{e}']] for e in es]).astype(np.float64)
    D = I - B                                       # (36, L, W)
    return es, e2c, D


def run_main():
    t0 = time.time()
    es, e2c, D = load_deltas()
    n, L, W = D.shape
    classes = sorted(set(e2c.values()))
    report = {'n': n, 'L': L, 'classes': classes}

    # ---- item 1: decomposition assertions on real fields ----------------
    worst_par_dot = 0.0
    worst_norm_grow = 0.0
    axis_share = {}            # class -> per-layer share list (non-gated)
    for c in classes:
        ce = [i for i, e in enumerate(es) if e2c[e] == c]
        muc = D[ce].mean(0)                       # (L, W) class centroid
        nmu = np.linalg.norm(muc, axis=1, keepdims=True)
        nmu[nmu == 0] = 1e-12
        muhat = muc / nmu
        d = D[ce]                                 # (k, L, W)
        par = (d * muhat[None]).sum(-1, keepdims=True) * muhat[None]
        nonmu = d - par
        pd = np.abs((par * nonmu).sum(-1)).max()
        ng = float((np.linalg.norm(nonmu, axis=-1)
                    - np.linalg.norm(d, axis=-1)).max())
        worst_par_dot = max(worst_par_dot, float(pd))
        worst_norm_grow = max(worst_norm_grow, ng)
        en = (nonmu ** 2).sum(-1)
        ed = (d ** 2).sum(-1)
        ed_safe = np.maximum(ed, 1e-12)
        axis_share[c] = [float(x) for x in (1 - en / ed_safe).ravel()]
    ortho_pass = bool(worst_par_dot < 1e-6 and worst_norm_grow <= 1e-9)
    log(f'item1 decomposition: max|par.nonmu|={worst_par_dot:.2e} '
        f'max norm growth={worst_norm_grow:.2e} pass={ortho_pass}')
    report['item1'] = {'pass': ortho_pass,
                       'max_par_dot': worst_par_dot,
                       'max_norm_growth': worst_norm_grow,
                       'axis_share_by_class_layer': axis_share}

    # frozen direction set cross-check (P4176 npz, layer semantics noted)
    z = np.load(os.path.join(RES, 'p4176_r2b_readout', 'vectors_v1.npz'))
    import itertools
    mus = {f: z[f'mu_{f}'].astype(np.float64)
           for f in ('POL', 'TENSE', 'NUM', 'CLS')}
    cross = {}
    for a, b in itertools.combinations(mus, 2):
        cvec = np.abs((mus[a] * mus[b]).sum(-1)
                      / (np.linalg.norm(mus[a], axis=1)
                         * np.linalg.norm(mus[b], axis=1) + 1e-12))
        cross[f'{a}_vs_{b}'] = float(cvec.max())
    max_cross = max(cross.values())
    log(f'item1 frozen axes: max pairwise |cos| across families='
        f'{max_cross:.5f} (per-layer, L=40)')
    report['item1']['frozen_axis_cross_cos'] = cross

    # ---- item 2: trajectory anchor -> DEGRADED (documented) -------------
    p16 = json.load(open(os.path.join(RES, 'p4165_beyond_delta',
                                      'report_main.json'),
                         encoding='utf-8'))
    consist = {}
    for f in ('POL', 'TENSE', 'NUM', 'CLS'):
        de = p16['families'][f]['delta_energy']
        arms = p16['families'][f]['arms']
        # qualitative consistency: smaller nonmu_share <-> smaller nonmu rec
        consist[f] = {'axis_share': de['axis_share'],
                      'nonmu_share': de['nonmu_share'],
                      'rec_full': arms['full'], 'rec_mu': arms['mu@1'],
                      'rec_nonmu': arms['nonmu@1'],
                      'qualitative_ok': bool(
                          abs(arms['nonmu@1']) < 0.35
                          if de['nonmu_share'] < 0.35 else True)}
    traj = {
        'status': 'DEGRADED_ZERO_GPU',
        'reason': 'P4165/P4169 recovery rates are live-swap forward '
                  'quantities; lock-state fields not persisted (report '
                  'dirs contain only JSON) -> per-value recomputation '
                  'infeasible zero-GPU. Live recompute deferred to CARRY '
                  'GPU main (same protocol recaptures states).',
        'documented_crosscheck': consist,
    }
    log('item2 trajectory anchor: DEGRADED (lock states not persisted); '
        'qualitative share-vs-recovery consistency logged')
    report['item2'] = traj

    # ---- item 3: endpoint nat-gap registry -------------------------------
    p132 = json.load(open(os.path.join(RES, 'p4132_syn_ladder',
                                       'report_main.json'),
                          encoding='utf-8'))
    p138 = json.load(open(os.path.join(RES, 'p4138_number_endpoint',
                                       'report_main.json'),
                          encoding='utf-8'))
    p133 = json.load(open(os.path.join(RES, 'p4133_class2_ladder',
                                       'report_main.json'),
                          encoding='utf-8'))
    reg = {
        'TENSE_cloze_P4132': {'nat_gap': p132['arms']['tense']['nat_gap'],
                              'frame': 'syn ladder tense cloze'},
        'NUM_cloze_P4132_old': {'nat_gap': p132['arms']['number']['nat_gap'],
                                'frame': 'syn ladder number (endpoint '
                                'ABSENT, superseded by P4138)'},
        'NUM_P4138_rebuilt': {'nat_gap': p138['nat_gap'],
                              'frame': 'grammar-forced endpoint v2'},
        'TENSE_lock_P4165': {'nat_logit': p16['precheck']['TENSE']
                             ['nat_logit'], 'frame': 'M142 lock'},
        'POL_lock_P4165': {'nat_logit': p16['precheck']['POL']['nat_logit'],
                           'frame': 'M142 lock'},
        'NUM_lock_P4165': {'nat_logit': p16['precheck']['NUM']['nat_logit'],
                           'frame': 'M142 lock'},
        'CLS_lock_P4165': {'nat_logit': p16['precheck']['CLS']['nat_logit'],
                           'frame': 'M142 lock'},
    }
    # comparability checks: same-frame values must agree
    checks = []
    # TENSE: P4132 cloze gap 0.766 vs P4165 lock nat logit 0.708 ->
    # different frames (cloze vs lock), only qualitative agreement (>0.3 gate)
    t_ok = bool(reg['TENSE_cloze_P4132']['nat_gap'] > 0.3
                and reg['TENSE_lock_P4165']['nat_logit'] > 0.3)
    checks.append(('TENSE_direction_agrees', t_ok))
    # NUM: P4132 old endpoint was ABSENT (-0.01) and P4138 rebuilt 1.29 ->
    # documented supersession, not contradiction
    n_ok = bool(reg['NUM_P4138_rebuilt']['nat_gap'] > 1.0)
    checks.append(('NUM_rebuilt_positive', n_ok))
    # all lock prechecks passed in P4165
    l_ok = all(p16['precheck'][f]['pass'] for f in ('POL', 'TENSE', 'NUM',
                                                    'CLS'))
    checks.append(('lock_prechecks_pass_P4165', l_ok))
    endpoint_ok = all(ok for _, ok in checks)
    log(f'item3 endpoint registry: {checks} pass={endpoint_ok}')
    report['item3'] = {'pass': endpoint_ok, 'checks': checks,
                       'registry': reg}

    verdict = (f'CARRY_PRE_ORTHO_{"PASS" if ortho_pass else "FAIL"}'
               f'_TRAJ_DEGRADED_ENDPOINT_'
               f'{"CONSISTENT" if endpoint_ok else "MISMATCH"}')
    report['verdict'] = verdict
    log(f'VERDICT: {verdict}')

    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'done in {time.time() - t0:.1f}s')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_selftest()
    if not SMOKE or '--smoke' in sys.argv:
        run_main()
