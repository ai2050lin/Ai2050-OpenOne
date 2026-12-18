#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4300 LOO_DISC — LOO fold discrimination for the 3 classes that failed
the P4294 in-sample per-class mode KO (学科 spec_p=1.0, 水果 0.833,
鸟类 0.242).

Protocol: per class, split class pairs into 4 folds; fold mode = PC1
top-64 of D0 over class pairs OUTSIDE the fold; KO and test on the held
out fold. Completely removes mode-test overlap.

GPU 13 forwards. Zero-decision rule: anchor fail -> REPRO_FAIL.
"""
import os
import sys
import json
import time
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4300_loo_disc')
RES94 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4294_class_ko_grid')
LAYERS = 40                     # P4294 convention (w_state index 39 = L39)
WB_LO = 18
K_SUP = 64
B_PERM = 2000
SEED = 4300
FAIL_CLASSES = ['学科', '水果', '鸟类']
ANCHOR_TOL = 1e-9

os.makedirs(RES, exist_ok=True)
T0 = time.time()
LOGF = os.path.join(RES, 'run_log.txt')


def log(msg):
    line = '[%s][%7.1fs] %s' % (time.strftime('%H:%M:%S'),
                                time.time() - T0, msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def perm_p(x_in, x_out, b=B_PERM, seed=SEED):
    """P4294.perm_p verbatim; returns (obs, p) -> p."""
    import p4294_class_ko_grid as P94
    return P94.perm_p(x_in, x_out, b=b, seed=seed)[1]


def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(1)
    # st1: fold split covers all class pairs without overlap
    idx = np.arange(23)
    folds = np.array_split(idx, 4)
    cat = np.concatenate(folds)
    assert len(cat) == 23 and len(np.unique(cat)) == 23, 'st1 coverage'
    assert [len(f) for f in folds] == [6, 6, 6, 5], 'st1 sizes'
    log('st1 fold split OK')
    # st2: LOO mode extraction excludes fold pairs
    sel_all = np.arange(20)
    hold = np.array_split(sel_all, 4)[0]
    rest = np.setdiff1d(sel_all, hold)
    assert len(rest) == 15 and not np.intersect1d(hold, rest).size, 'st2'
    log('st2 LOO exclusivity OK')
    # st3: fisher combine — 4 p=0.5 -> chi2=-2*4*ln(0.5)=5.545, df=8
    # p=0.698; 4 p=0.01 -> chi2=36.84 df=8 p~2.2e-6
    from scipy import stats as _st
    chi2 = -2 * sum(np.log(0.5) for _ in range(4))
    p = float(_st.chi2.sf(chi2, 8))
    assert abs(p - 0.698) < 0.01, f'st3 fisher {p}'
    log('st3 fisher OK')
    # st4: perm_p reuse sanity (separable -> tiny, identical -> large)
    x_in = rng.standard_normal(30) + 5
    x_out = rng.standard_normal(60)
    p1 = perm_p(x_in, x_out, b=200, seed=1)
    x_same = rng.standard_normal(40)
    p2 = perm_p(x_same[:10], x_same[10:], b=200, seed=1)
    assert p1 < 0.01 and p2 > 0.2, f'st4 perm {p1},{p2}'
    log('st4 perm_p OK')
    log('--- selftest PASS')


def smoke():
    log('--- smoke begin (GPU, subset)')
    import p4294_class_ko_grid as P94
    cls_axis = P94.anchor_check()
    m85 = __import__('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    mod = __import__('kv_bf_glm9')
    m = mod.Engine()
    pairs, _ = m85.build_pairs()
    kept, _ = m85.token_filter(m, pairs)
    assert len(kept) == 184
    import torch as _t
    sents = []
    for p in kept[:4]:
        sents += [p[4], p[5]]
    import numpy as _np
    cls_names = sorted(cls_axis)
    mu_idx = [cls_names.index(p[1]) for p in kept[:4] for _ in (0, 1)]
    mu_gpu = _t.stack([_t.tensor(_np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()
    ka = m85.capture_neurons(m, sents, mu_gpu, 'smoke_ko',
                             ko_layer=LAYERS - 1,
                             ko_idx=np.arange(16))
    proj = P94.mu_projection(ka['w_state'][LAYERS - 1 - WB_LO + WB_LO])
    assert proj.shape == (4,) and np.isfinite(proj).all()
    del m
    _t.cuda.empty_cache()
    log('--- smoke PASS')


def main():
    log('--- main begin')
    import p4294_class_ko_grid as P94
    cls_axis = P94.anchor_check()
    m85 = __import__('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    cls_names = sorted(cls_axis)
    mod = __import__('kv_bf_glm9')
    m = mod.Engine()
    pairs, _ = m85.build_pairs()
    kept, n_excl = m85.token_filter(m, pairs)
    assert len(kept) == 184, f'expected 184, got {len(kept)}'

    import torch as _t
    sents, mu_idx = [], []
    for p in kept:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()

    # D0 + class pair masks (P4294 conventions)
    D0 = P94.load_act_diff(kept)
    f_cls = np.array([p[1] for p in kept])
    g_cls = np.array([p[2] for p in kept])
    nat = np.load(os.path.join(RES94, 'class_ko.npz'))['nat'].astype(
        np.float64)
    aft94 = {c: np.load(os.path.join(RES94, 'class_ko.npz'))[
        f'aft_{c}'].astype(np.float64) for c in FAIL_CLASSES}

    l39 = LAYERS - 1 - WB_LO

    # ---- anchor arm: 学科 full-class mode -> bit-level vs P4294
    c0 = FAIL_CLASSES[0]
    sel0 = (f_cls == c0) | (g_cls == c0)
    U, S, Vt = np.linalg.svd(D0[sel0], full_matrices=False)
    sup_anchor = np.argsort(-np.abs(Vt[0]))[:K_SUP]
    ka = m85.capture_neurons(m, sents, mu_gpu, 'anchor', ko_layer=LAYERS - 1,
                             ko_idx=sup_anchor)
    aft_anchor = P94.mu_projection(ka['w_state'][l39 + WB_LO])
    dev_anchor = float(np.abs(aft_anchor - aft94[c0]).max())
    log(f'G_ANCHOR: aft vs P4294 aft_{c0} max|dev|={dev_anchor:.3e}')
    del ka
    g_anchor = bool(dev_anchor <= ANCHOR_TOL)
    if not g_anchor:
        report_save('report_main.json', dict(
            verdict='REPRO_FAIL', dev_anchor=dev_anchor))
        m.close()
        _t.cuda.empty_cache()
        log('REPRO_FAIL — stop')
        return

    # ---- LOO folds: 3 classes x 4 folds KO forwards
    fold_results = {}
    for ci, c in enumerate(FAIL_CLASSES):
        sel = np.where((f_cls == c) | (g_cls == c))[0]
        folds = np.array_split(sel, 4)
        fr = []
        for fi, hold in enumerate(folds):
            rest = np.setdiff1d(sel, hold)
            U, S, Vt = np.linalg.svd(D0[rest], full_matrices=False)
            sup = np.argsort(-np.abs(Vt[0]))[:K_SUP]
            ka = m85.capture_neurons(
                m, sents, mu_gpu, f'loo_{c}_f{fi}',
                ko_layer=LAYERS - 1, ko_idx=sup)
            aft = P94.mu_projection(ka['w_state'][l39 + WB_LO])
            del ka
            drop = (nat - aft) / (np.abs(nat) + 1e-12)
            out_mask = ~((f_cls == c) | (g_cls == c))
            p_fold = perm_p(drop[hold], drop[out_mask],
                            seed=SEED + ci * 10 + fi)
            fr.append(dict(
                fold=fi, n_hold=int(len(hold)), sup=sup.tolist(),
                drop_hold=float(drop[hold].mean()),
                drop_out=float(drop[out_mask].mean()),
                p=p_fold))
            log(f'{c} fold{fi}: n_hold={len(hold)} '
                f'drop_hold={fr[-1]["drop_hold"]:+.4f} '
                f'drop_out={fr[-1]["drop_out"]:+.4f} p={p_fold:.4f}')
        fold_results[c] = fr
    m.close()
    _t.cuda.empty_cache()
    log('all GPU arms done, model closed')

    # ---- save raw FIRST
    report_save('loo_raw.json', dict(
        n_pairs=184, classes=FAIL_CLASSES, folds=fold_results,
        anchor_sup=sup_anchor.tolist(), anchor_dev=dev_anchor))
    log('loo_raw.json saved')

    # ---- class-level Fisher combine
    from scipy import stats as _st
    class_res = {}
    n_pass = 0
    for c in FAIL_CLASSES:
        ps = [fr['p'] for fr in fold_results[c]]
        chi2 = -2 * sum(np.log(max(p, 1e-12)) for p in ps)
        pf = float(_st.chi2.sf(chi2, 2 * len(ps)))
        passed = bool(pf < 0.05)
        n_pass += int(passed)
        class_res[c] = dict(p_folds=ps, chi2=float(chi2), p_fisher=pf,
                            passed=passed)
        log(f'{c}: fold ps={[round(p, 4) for p in ps]} fisher p={pf:.4g} '
            f'-> {"PASS" if passed else "FAIL"}')

    if n_pass == 3:
        sub = 'VALID_ALL'
    elif n_pass == 0:
        sub = 'TRUE_FAIL'
    else:
        sub = 'MIXED'
    verdict = f'LOO_{n_pass}of3_{sub}'
    log(f'VERDICT: {verdict}')
    report_save('report_main.json', dict(
        verdict=verdict, n_pass=n_pass, class_res=class_res,
        anchor_dev=dev_anchor, gates=dict(G_ANCHOR=g_anchor),
        meta=dict(phase='p4300', seed=SEED, elapsed=time.time() - T0)))
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
