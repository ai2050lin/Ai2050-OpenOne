# -*- coding: utf-8 -*-
"""P4008: operator space mapping + lambda fairness audit (post-unlock).

Modes: selftest | smoke | main
Capture protocol identical to p4007 (right-aligned, R1=width-2, R2=width-3).
Operator definitions identical to p4007:
  isa op per class (16)   = D|e_fit|g  - E|e_fit|c
  attr op per (c,p) (32)  = A|e_fit|p  - E|e_fit|c
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

import p4007_t2_exam as ex  # noqa: E402
from p4007_t2_exam import (MAIN_LAYER, N_LAYERS, capture_states, mu_cos,  # noqa: E402
                           ridge_apply, ridge_fit, sha256)

RES = Path('tests/glm5/result/p4008_operator_space')
RES.mkdir(parents=True, exist_ok=True)

MATERIALS_SHA = 'ea80f6a8f8dd3698'
LAMBDAS = [0.03, 0.1, 1.0, 10.0, 100.0, 1000.0]
RANKS = [1, 2, 4, 8, 16, 24, 32, 48]
G_OS1_DIFF = 5.0
G_OS2_DROP = 0.10
G_OS2_PR = 8.0
G_LAM_GAP = 0.05
N_PERM = 10000
RNG = np.random.default_rng(4008)
PROFILE_LAYERS = (0, 10, 20, 30, 39)


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def build_operators(mat, S, smoke=False):
    """Return isa_ops {class: {'fit': v, 'locks': [(key_e, key_g, v), ...]}},
    attr_ops {(c,p): {...}}, domain map, and metadata. S maps index-key ->
    state at MAIN_LAYER."""
    dk = 'D|' if smoke else 'DL|'
    ak = 'A|' if smoke else 'AL|'
    dom = {}
    for g, cs in mat['groups'].items():
        for c in cs:
            dom[c] = g
    isa_ops = {}
    for d in mat['fit']:
        c = d['c']
        fit_v = S[f'D|{d["e"]}|{d["g"]}'] - S[f'E|{d["e"]}|{d["c"]}']
        locks = []
        for x in (mat['fit'] if smoke else mat['lock']):
            if x['c'] == c:
                locks.append(S[f'{dk}{x["e"]}|{x["g"]}']
                             - S[f'E|{x["e"]}|{x["c"]}'])
        isa_ops[c] = {'fit': fit_v, 'locks': locks}
    attr_ops = {}
    fit_pairs = [a for a in mat['attr_pairs'] if a['fit']]
    lock_pairs = (fit_pairs if smoke
                  else [a for a in mat['attr_pairs'] if not a['fit']])
    for a in fit_pairs:
        k = (a['c'], a['p'])
        fit_v = S[f'A|{a["e"]}|{a["p"]}'] - S[f'E|{a["e"]}|{a["c"]}']
        locks = [S[f'{ak}{x["e"]}|{x["p"]}'] - S[f'E|{x["e"]}|{x["c"]}']
                 for x in lock_pairs
                 if x['c'] == a['c'] and x['p'] == a['p']]
        attr_ops[k] = {'fit': fit_v, 'locks': locks}
    return isa_ops, attr_ops, dom, fit_pairs, lock_pairs


def analyze(isa_ops, attr_ops, dom, mat, S, lock_pairs, smoke=False):
    res = {}
    isa_keys = list(isa_ops)
    attr_keys = list(attr_ops)

    # ---- A1: isa 16x16 angle matrix, within vs across domain ----------
    F = np.stack([isa_ops[c]['fit'] for c in isa_keys])
    ang = np.zeros((16, 16))
    for i in range(16):
        for j in range(16):
            if i != j:
                ang[i, j] = angle_deg(F[i], F[j])
    within, across = [], []
    for i in range(16):
        for j in range(16):
            if i == j:
                continue
            (within if dom[isa_keys[i]] == dom[isa_keys[j]]
             else across).append(float(ang[i, j]))
    w_med, a_med = float(np.median(within)), float(np.median(across))
    # prereg G-OS1: within < across with gap (across-within) >= 5 deg
    obs_diff = a_med - w_med
    pooled = np.array(within + across)
    n_w = len(within)
    cnt = 0
    for _ in range(N_PERM):
        idx = RNG.permutation(len(pooled))
        # null statistic: across_random - within_random (same sign as obs);
        # one-sided p = P(null >= obs) with obs = across_med - within_med
        if np.median(pooled[idx[n_w:]]) - np.median(pooled[idx[:n_w]]) \
                >= obs_diff:
            cnt += 1
    p_perm = (cnt + 1) / (N_PERM + 1)
    res['a1_isa'] = {'within_med_deg': w_med, 'across_med_deg': a_med,
                     'gap_deg': obs_diff, 'p_perm': p_perm,
                     'matrix': [[round(float(x), 1) for x in row]
                                for row in ang]}
    g1 = bool(p_perm < 0.01 and obs_diff >= G_OS1_DIFF)
    res['gate_os1'] = {'pass': g1,
                       'need': f'p<0.01 and diff>={G_OS1_DIFF}deg'}

    # attr 32x32 (descriptive); plus same-class two-word angle
    Fa = np.stack([attr_ops[k]['fit'] for k in attr_keys])
    ang_a = np.zeros((len(attr_keys), len(attr_keys)))
    same_cls = []
    for i in range(len(attr_keys)):
        for j in range(len(attr_keys)):
            if i != j:
                ang_a[i, j] = angle_deg(Fa[i], Fa[j])
                if attr_keys[i][0] == attr_keys[j][0]:
                    same_cls.append(float(ang_a[i, j]))
    res['a1_attr'] = {
        'med_offdiag_deg': float(np.median(
            [ang_a[i, j] for i in range(len(attr_keys))
             for j in range(len(attr_keys)) if i != j])),
        'same_class_two_words_med_deg':
            float(np.median(same_cls)) if same_cls else None}

    # ---- A2: within-class fit-vs-lock consistency ---------------------
    a2 = {'isa': [], 'attr': []}
    for c in isa_keys:
        for lv in isa_ops[c]['locks']:
            a2['isa'].append(angle_deg(isa_ops[c]['fit'], lv))
    for k in attr_keys:
        for lv in attr_ops[k]['locks']:
            a2['attr'].append(angle_deg(attr_ops[k]['fit'], lv))
    res['a2_within_class_med_deg'] = {
        dom_: float(np.median(v)) for dom_, v in a2.items()}

    # ---- A3: rank sweep on 48-operator PCA basis ----------------------
    All = np.stack([isa_ops[c]['fit'] for c in isa_keys]
                   + [attr_ops[k]['fit'] for k in attr_keys])
    order = {f'ISA|{c}': i for i, c in enumerate(isa_keys)}
    order.update({f'ATTR|{k[0]}|{k[1]}': len(isa_keys) + i
                  for i, k in enumerate(attr_keys)})
    mean = All.mean(0, keepdims=True)
    Xc = All - mean
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam_ = sv ** 2
    pr = float(lam_.sum() ** 2 / (lam_ ** 2).sum())
    # lockbox targets (identical pair list & order to p4007 scoring)
    lock_isa = (mat['fit'] if smoke else mat['lock'])
    true_l, key_of_pair = [], []
    for d in lock_isa:
        true_l.append(S[f'{("D|" if smoke else "DL|")}{d["e"]}|{d["g"]}']
                      - S[f'E|{d["e"]}|{d["c"]}'])
        key_of_pair.append(f'ISA|{d["c"]}')
    for a in lock_pairs:
        true_l.append(S[f'{("A|" if smoke else "AL|")}{a["e"]}|{a["p"]}']
                      - S[f'E|{a["e"]}|{a["c"]}'])
        key_of_pair.append(f'ATTR|{a["c"]}|{a["p"]}')
    T = np.stack(true_l)
    sweep = {}
    for r in RANKS:
        Vr = Vt[:r]
        preds = []
        for k in key_of_pair:
            v = All[order[k]] - mean[0]
            preds.append(mean[0] + v @ Vr.T @ Vr)
        sweep[r] = float(mu_cos(np.stack(preds), T))
    sweep['full'] = float(mu_cos(All[[order[k] for k in key_of_pair]], T))
    res['a3_rank_sweep'] = {str(k): v for k, v in sweep.items()}
    res['a3_participation_ratio'] = pr
    g2 = bool(sweep[8] <= sweep['full'] - G_OS2_DROP and pr >= G_OS2_PR)
    res['gate_os2'] = {'pass': g2,
                       'need': f'mu(8)<=mu(full)-{G_OS2_DROP} and '
                               f'PR>={G_OS2_PR}'}

    # ---- A4: lambda grid, faithful B2 rebuild -------------------------
    # p4007 B2: ridge X=E-base states (fit rows), Y=all_fit deltas,
    # lam by LOO (=10). Rebuild with grid.
    X_fit = np.vstack(
        [S[f'E|{d["e"]}|{d["c"]}'] for d in mat['fit']]
        + [S[f'E|{a["e"]}|{a["c"]}'] for a in
           [x for x in mat['attr_pairs'] if x['fit']]])
    all_fit = All
    fit_bases = [S[f'E|{d["e"]}|{d["c"]}'] for d in lock_isa] \
        + [S[f'E|{a["e"]}|{a["c"]}'] for a in lock_pairs]
    ym = all_fit.mean(0)
    grid = {}
    for lam in LAMBDAS:
        xm, W, ym_ = ridge_fit(X_fit, all_fit, lam)
        preds = [ridge_apply(xm, W, ym_, b[None, :])[0]
                 for b in fit_bases]
        grid[lam] = float(mu_cos(np.stack(preds), T))
    res['a4_lambda_grid'] = {str(k): v for k, v in grid.items()}
    # prereg boundary 4: if best lambda hits grid endpoint, extend grid
    best_lam = max(grid, key=grid.get)
    if best_lam in (LAMBDAS[0], LAMBDAS[-1]):
        for lam in (3000.0, 10000.0):
            xm, W, ym_ = ridge_fit(X_fit, all_fit, lam)
            preds = [ridge_apply(xm, W, ym_, b[None, :])[0]
                     for b in fit_bases]
            grid[lam] = float(mu_cos(np.stack(preds), T))
        res['a4_grid_extended'] = True
        res['a4_lambda_grid'] = {str(k): v for k, v in grid.items()}
    gaps = {str(k): float(sweep['full'] - v) for k, v in grid.items()}
    res['a4_gaps'] = gaps
    min_gap = min(gaps.values())
    endpoint = max(grid, key=grid.get) in (LAMBDAS[0], LAMBDAS[-1])
    res['gate_lam'] = {'pass': bool(min_gap >= G_LAM_GAP),
                       'min_gap': float(min_gap),
                       'best_lambda': float(max(grid, key=grid.get)),
                       'endpoint_hit': bool(endpoint),
                       'need': f'gap>={G_LAM_GAP} for all lambda'}
    # sanity tripwire: rebuilt B2 at lam=10 must match p4007 report
    if not smoke:
        ref = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                             'report_main.json', encoding='utf-8'))
        b2_ref = ref['mu_cos']['B2']
        d10 = abs(grid[10.0] - b2_ref)
        res['a4_b2_lam10_vs_p4007_absdiff'] = float(d10)
        assert d10 < 1e-3, f'B2 rebuild mismatch at lam=10: {d10}'

    return res


def layer_profile(isa_ops_keys, dom, mat, states, smoke=False):
    out = {}
    for l in PROFILE_LAYERS:
        Sl = {k: states[l, i] for k, i in mat['index'].items()}
        F = np.stack([Sl[f'D|{d["e"]}|{d["g"]}']
                      - Sl[f'E|{d["e"]}|{d["c"]}'] for d in mat['fit']])
        wv, av = [], []
        for i in range(len(F)):
            for j in range(len(F)):
                if i == j:
                    continue
                a = angle_deg(F[i], F[j])
                (wv if dom[isa_ops_keys[i]] == dom[isa_ops_keys[j]]
                 else av).append(a)
        out[l] = {'within': float(np.median(wv)),
                  'across': float(np.median(av))}
    return out


def selftest():
    # 1e-12 denominator slack -> ~8e-5 deg floor for identical vectors
    assert abs(angle_deg(np.array([1., 0]), np.array([1., 0]))) < 1e-3
    assert abs(angle_deg(np.array([1., 0]), np.array([-1., 0])) - 180) < 1e-3
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90) < 1e-3
    rng = np.random.default_rng(1)
    X = rng.normal(size=(48, 64))
    m = X.mean(0, keepdims=True)
    _, sv, Vt = np.linalg.svd(X - m, full_matrices=False)
    Xr = m + (X - m) @ Vt[:48].T @ Vt[:48]
    assert np.allclose(Xr, X, atol=1e-8)
    lam_ = sv ** 2
    pr = lam_.sum() ** 2 / (lam_ ** 2).sum()
    assert 1.0 <= pr <= 48.0
    h = sha256('tests/glm5/result/p4007_t2_composite_exam/materials.json')[:16]
    assert h == MATERIALS_SHA, f'materials sha drift: {h}'
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    assert len(mat['lock']) == 48
    assert sum(1 for a in mat['attr_pairs'] if a['fit']) == 32
    assert sum(1 for a in mat['attr_pairs'] if not a['fit']) == 96
    dom = {c: g for g, cs in mat['groups'].items() for c in cs}
    assert len(dom) == 16
    fit_e = {d['c'] for d in mat['fit']}
    assert len(fit_e) == 16
    # B2 rebuild consistency: ridge_fit/ridge_apply are imported unchanged
    # from the frozen p4007 module (import tripwire)
    assert ex.MAIN_LAYER == 34
    assert Path('research/glm5/docs/P4008_OPERATOR_SPACE_PREREG_v1.md')\
        .exists()
    print('selftest OK (11 assertions)')


def main(smoke=False):
    t0 = time.time()
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    e2c = {}
    for g, cs in mat['groups'].items():
        for c, es in cs.items():
            for e in es:
                e2c[e] = c
    mat['e2c'] = e2c
    Sd = mat['sentences']
    keys = sorted(Sd.keys())
    if smoke:
        fe = {d['e'] for d in mat['fit']}
        keep = []
        for k in keys:
            parts = k.split('|')
            if parts[0] in ('L', 'AC'):
                keep.append(k)
            elif len(parts) > 1 and parts[1] in fe:
                keep.append(k)
        keys = sorted(set(keep))
        assert len(keys) < 200
    from kv_bf_glm9 import Engine
    model = Engine()
    seqs = [model.tok.encode(Sd[k], add_special_tokens=False) for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states, lr1, lr2 = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    S = {k: states[MAIN_LAYER, i] for k, i in mat['index'].items()}
    isa_ops, attr_ops, dom, fit_pairs, lock_pairs = \
        build_operators(mat, S, smoke=smoke)
    res = analyze(isa_ops, attr_ops, dom, mat, S, lock_pairs,
                  smoke=smoke)
    res['a1_layer_profile'] = layer_profile(
        list(isa_ops), dom, mat, states, smoke=smoke)
    res['_meta'] = {
        'mode': 'smoke' if smoke else 'main',
        'n_sentences': len(keys), 'materials_sha': MATERIALS_SHA,
        'main_layer': MAIN_LAYER, 'engine_sha': '85668be7527cf70d',
        'prereg': 'P4008_OPERATOR_SPACE_PREREG_v1.md (v1.1)',
        'note': 'post-unlock descriptive (lockbox opened in P4007)',
        't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                 time.localtime(t0)),
        'elapsed_s': round(time.time() - t0, 1)}
    tag = 'smoke' if smoke else 'main'
    (RES / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(f'== mode={tag} elapsed={res["_meta"]["elapsed_s"]}s')
    print('A1 isa within/across/p:', res['a1_isa']['within_med_deg'],
          res['a1_isa']['across_med_deg'], res['a1_isa']['p_perm'])
    print('A1 attr:', res['a1_attr'])
    print('A2 within-class:', res['a2_within_class_med_deg'])
    print('A3 sweep:', res['a3_rank_sweep'],
          'PR=', round(res['a3_participation_ratio'], 3))
    print('A4 grid:', res['a4_lambda_grid'])
    print('A4 gaps:', res['a4_gaps'])
    print('layer profile:', {k: {kk: round(vv, 1) for kk, vv in v.items()}
                             for k, v in res['a1_layer_profile'].items()})
    print('GATES: OS1', res['gate_os1'], '| OS2', res['gate_os2'],
          '| LAM', res['gate_lam'])
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)
    return res


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
