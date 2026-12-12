# -*- coding: utf-8 -*-
"""P4011: additive-model cross-validation (post-unlock descriptive).

delta ~= mu + class effect + word effect, ridge-regularized.
LOEO (leave-one-entity-out) prediction vs C1 class-operator baseline.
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

RES = Path('tests/glm5/result/p4011_additive_model')
RES.mkdir(parents=True, exist_ok=True)

MATERIALS_SHA = 'ea80f6a8f8dd3698'
LAMBDAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
LAMBDAS_EXT = [3000.0, 10000.0]
G_ADD1 = 0.05
G_ADD2 = 0.02


def design(rows, n_class, n_word):
    """One-hot design matrix: [class | word]; rows are (ci, wi) tuples."""
    X = np.zeros((len(rows), n_class + n_word))
    for i, (ci, wi) in enumerate(rows):
        X[i, ci] = 1.0
        if wi is not None:
            X[i, n_class + wi] = 1.0
    return X


def loo_lambda_pick(X, Y):
    """Global LOO over preregistered lambda grid; returns (lam, curve)."""
    curve = {}
    for lam in LAMBDAS:
        errs = []
        for i in range(len(X)):
            m = np.ones(len(X), bool)
            m[i] = False
            xm, W, ym = ridge_fit(X[m], Y[m], lam)
            pred = ridge_apply(xm, W, ym, X[i:i + 1])
            errs.append(float(((pred - Y[i:i + 1]) ** 2).sum()))
        curve[lam] = float(np.mean(errs))
    best = min(curve, key=curve.get)
    return best, curve


def loeo(X, Y, groups, lam, n_class, n_word):
    """Leave-one-entity-out: groups maps entity-key -> row indices.
    Returns predictions aligned with Y rows and per-entity logs."""
    preds = np.zeros_like(Y)
    logs = []
    for ent, idx in groups.items():
        m = np.ones(len(X), bool)
        m[idx] = False
        xm, W, ym = ridge_fit(X[m], Y[m], lam)
        preds[idx] = ridge_apply(xm, W, ym, X[idx])
        logs.append({'ent': ent, 'n_test': len(idx)})
    return preds, logs


def selftest():
    rng = np.random.default_rng(0)
    # design matrix sanity
    X = design([(0, 0), (1, 1), (0, 1)], 2, 2)
    assert X.shape == (3, 4)
    assert X[0, 0] == 1 and X[0, 2] == 1 and X[1, 1] == 1 and X[1, 3] == 1
    # additive model recovers offsets: class effect 10, word effect 5
    Y = np.zeros((4, 3))
    cls = [0, 0, 1, 1]
    wrd = [0, 1, 0, 1]
    for i in range(4):
        Y[i] = (10.0 if cls[i] == 1 else 0.0) * np.array([1., 0, 0]) \
            + (5.0 if wrd[i] == 1 else 0.0) * np.array([0., 1, 0])
    Xd = design([(c, w) for c, w in zip(cls, wrd)], 2, 2)
    xm, W, ym = ridge_fit(Xd, Y, 1e-6)
    P = ridge_apply(xm, W, ym, Xd)
    assert np.allclose(P, Y, atol=1e-4), np.abs(P - Y).max()
    # mu_cos sanity
    assert abs(mu_cos(np.array([[1., 0]]), np.array([[2., 0]])) - 1) < 1e-9
    # hash tripwire
    h = sha256('tests/glm5/result/p4007_t2_composite_exam/'
               'materials.json')[:16]
    assert h == MATERIALS_SHA, f'materials sha drift: {h}'
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    assert len(mat['attr_pairs']) == 128
    assert ex.MAIN_LAYER == 34
    assert Path('research/glm5/docs/P4011_ADDITIVE_MODEL_PREREG_v1.md')\
        .exists()
    print('selftest OK (8 assertions)')


def main(smoke=False):
    t0 = time.time()
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    e2c = {}
    for g, cs in mat['groups'].items():
        for c, es in cs.items():
            for e in es:
                e2c[e] = c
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

    classes = [c for g in mat['groups'].values() for c in g]
    cls_idx = {c: i for i, c in enumerate(classes)}

    res = {'lambda': {}, 'attr': {}, 'isa': {}}

    # ---------------- attr domain: 128 deltas, 16 classes x 2 words ---
    word_list = sorted({(a['c'], a['p']) for a in mat['attr_pairs']})
    word_idx = {cp: i for i, cp in enumerate(word_list)}
    D, rows, ents, is_fit = [], [], [], []
    for a in mat['attr_pairs']:
        if smoke and not a['fit']:
            continue
        kpre = 'A|' if (smoke or a['fit']) else 'AL|'
        D.append(S[f'{kpre}{a["e"]}|{a["p"]}']
                 - S[f'E|{a["e"]}|{a["c"]}'])
        rows.append((cls_idx[a['c']], word_idx[(a['c'], a['p'])]))
        ents.append(a['e'])
        is_fit.append(bool(a['fit']))
    D = np.stack(D)
    X = design(rows, len(classes), len(word_list))
    lam, curve = loo_lambda_pick(X, D)
    endpoint = best_in = None
    best_in = min(curve, key=curve.get)
    if best_in in (LAMBDAS[0], LAMBDAS[-1]):
        for lam2 in LAMBDAS_EXT:
            errs = []
            for i in range(len(X)):
                m = np.ones(len(X), bool)
                m[i] = False
                xm, W, ym = ridge_fit(X[m], Y0 := D[m], lam2)
                pred = ridge_apply(xm, W, ym, X[i:i + 1])
                errs.append(float(((pred - D[i:i + 1]) ** 2).sum()))
            curve[lam2] = float(np.mean(errs))
        lam = min(curve, key=curve.get)
        endpoint = True
    res['lambda']['attr'] = {'chosen': lam, 'curve': curve,
                             'endpoint_hit': bool(endpoint)}

    # LOEO
    groups = {}
    for i, e in enumerate(ents):
        groups.setdefault(e, []).append(i)
    # entity row signature must be consistent (same entity -> same rows
    # belong to it); assert 2 deltas per entity in attr
    assert all(len(v) == (2 if not smoke else 2) for v in groups.values())
    P_m1, _ = loeo(X, D, groups, lam, len(classes), len(word_list))
    fit_mask = np.array(is_fit)

    # C1 baseline: per-(class,word) fit-entity delta as operator
    c1_pred = np.zeros_like(D)
    fit_delta_by_cp = {}
    for i, a in enumerate(mat['attr_pairs']):
        if a['fit']:
            kpre = 'A|'
            fit_delta_by_cp[(a['c'], a['p'])] = (
                S[f'A|{a["e"]}|{a["p"]}'] - S[f'E|{a["e"]}|{a["c"]}'])
    for i in range(len(D)):
        c1_pred[i] = fit_delta_by_cp[word_list[rows[i][1]]]

    lock_mask = ~fit_mask
    T = D
    res['attr'] = {
        'mu_cos_M1_all': float(mu_cos(P_m1, T)),
        'mu_cos_C1_all': float(mu_cos(c1_pred, T)),
        'mu_cos_M1_lock': float(mu_cos(P_m1[lock_mask], T[lock_mask])),
        'mu_cos_C1_lock': float(mu_cos(c1_pred[lock_mask],
                                       T[lock_mask])),
        'n_all': int(len(D)), 'n_lock': int(lock_mask.sum())}
    gap = res['attr']['mu_cos_M1_lock'] - res['attr']['mu_cos_C1_lock']
    res['gate_add1'] = {'gap_lock': float(gap), 'pass': bool(gap >= G_ADD1),
                        'need': f'gap>={G_ADD1} on lock-entity targets'}

    # ---------------- isa domain: 64 deltas ---------------------------
    D2, rows2, ents2, is_fit2 = [], [], [], []
    for d in mat['fit']:
        D2.append(S[f'D|{d["e"]}|{d["g"]}'] - S[f'E|{d["e"]}|{d["c"]}'])
        rows2.append((cls_idx[d['c']], None))
        ents2.append(d['e'])
        is_fit2.append(True)
    for d in (mat['fit'] if smoke else mat['lock']):
        D2.append(S[f'{("D|" if smoke else "DL|")}{d["e"]}|{d["g"]}']
                  - S[f'E|{d["e"]}|{d["c"]}'])
        rows2.append((cls_idx[d['c']], None))
        ents2.append(d['e'])
        is_fit2.append(False)
    D2 = np.stack(D2)
    X2 = design(rows2, len(classes), 0)
    lam2_, curve2 = loo_lambda_pick(X2, D2)
    if lam2_ in (LAMBDAS[0], LAMBDAS[-1]):
        for lam2 in LAMBDAS_EXT:
            errs = []
            for i in range(len(X2)):
                m = np.ones(len(X2), bool)
                m[i] = False
                xm, W, ym = ridge_fit(X2[m], D2[m], lam2)
                pred = ridge_apply(xm, W, ym, X2[i:i + 1])
                errs.append(float(((pred - D2[i:i + 1]) ** 2).sum()))
            curve2[lam2] = float(np.mean(errs))
        lam2_ = min(curve2, key=curve2.get)
    res['lambda']['isa'] = {'chosen': lam2_, 'curve': curve2}
    groups2 = {}
    for i, e in enumerate(ents2):
        groups2.setdefault(e, []).append(i)
    P_m1i, _ = loeo(X2, D2, groups2, lam2_, len(classes), 0)
    c1_isa = np.zeros_like(D2)
    fit_delta_by_c = {}
    for d in mat['fit']:
        fit_delta_by_c[d['c']] = (S[f'D|{d["e"]}|{d["g"]}']
                                  - S[f'E|{d["e"]}|{d["c"]}'])
    for i in range(len(D2)):
        c1_isa[i] = fit_delta_by_c[classes[rows2[i][0]]]
    lock2 = np.array([not f_ for f_ in is_fit2])
    res['isa'] = {
        'mu_cos_M1_all': float(mu_cos(P_m1i, D2)),
        'mu_cos_C1_all': float(mu_cos(c1_isa, D2)),
        'mu_cos_M1_lock': float(mu_cos(P_m1i[lock2], D2[lock2])),
        'mu_cos_C1_lock': float(mu_cos(c1_isa[lock2], D2[lock2])),
        'n_all': int(len(D2)), 'n_lock': int(lock2.sum())}
    gap2 = res['isa']['mu_cos_M1_lock'] - res['isa']['mu_cos_C1_lock']
    res['gate_add2'] = {'gap_lock': float(gap2),
                        'pass': bool(gap2 >= -G_ADD2),
                        'need': f'M1_isa >= C1_isa - {G_ADD2}'}

    res['_meta'] = {
        'mode': 'smoke' if smoke else 'main', 'n_sentences': len(keys),
        'materials_sha': MATERIALS_SHA, 'main_layer': MAIN_LAYER,
        'engine_sha': '85668be7527cf70d',
        'prereg': 'P4011_ADDITIVE_MODEL_PREREG_v1.md',
        'note': 'post-unlock descriptive; LOEO is internal CV, '
                'not unseen generalization',
        't_start': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)),
        'elapsed_s': round(time.time() - t0, 1)}
    tag = 'smoke' if smoke else 'main'
    (RES / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(f'== mode={tag} elapsed={res["_meta"]["elapsed_s"]}s')
    print('lambda:', json.dumps(res['lambda'], default=float))
    print('attr:', json.dumps(res['attr'], default=float))
    print('isa:', json.dumps(res['isa'], default=float))
    print('GATES: ADD1', res['gate_add1'], '| ADD2', res['gate_add2'])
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
