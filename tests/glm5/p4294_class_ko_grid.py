#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4294 CLASS_KO_GRID — per-class pattern KO cross-specificity matrix.

For each of 13 classes: SVD-PC1 of that class's write field (W1 rows of
pairs involving the class) -> top-64 support neurons -> KO at L39 ->
does the class's own arm lose axis-write specifically? Yields a 13x13
cross matrix R[ko_class, arm_class]. Parallel extension of P4289.
"""
import os
import sys
import json
import time
import argparse
import importlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'glm5'))

import p4245_hierarchy_compress as P45               # noqa: E402
import p4252_class_atlas_map as M52                  # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4294_class_ko_grid')
RES89 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4289_mode_ko')
RES86 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4286_bilinear')
ANCHOR_TOL = 1e-9
LAYERS = 40
SEED = 4294
K_SUP = 64
B_PERM = 2000
WB_LO = 18

os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def anchor_check():
    mod = importlib.import_module('p4273_write_op_decomp')
    D, nodes, cls_axis, dom_axis = mod.rebuild_axes()
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR angle dev={dev:.3e}')
    return cls_axis


def arm_groups(pairs, cls_name):
    """'in' = pair involves cls_name (as c_a or c_b), 'out' otherwise."""
    return np.array(['in' if cls_name in (p[1], p[2]) else 'out'
                     for p in pairs])


def arm_red(nat_vec, after_vec, lab, grp):
    m = lab == grp
    if m.sum() == 0:
        return dict(nat=0.0, after=0.0, red=0.0, n=0)
    nat = float(np.mean(nat_vec[m]))
    after = float(np.mean(after_vec[m]))
    return dict(nat=nat, after=after,
                red=(nat - after) / (abs(nat) + 1e-12), n=int(m.sum()))


def perm_p(x_in, x_out, b=B_PERM, seed=SEED):
    x = np.concatenate([x_in, x_out])
    ni = len(x_in)
    obs = float(x_in.mean() - x_out.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(b):
        p = rng.permutation(len(x))
        d = float(x[p[:ni]].mean() - x[p[ni:]].mean())
        if d >= obs:
            cnt += 1
    return obs, (cnt + 1) / (b + 1)


def mu_projection(w_state_l39):
    """Pair-level mu_f projection from scalar w_state row (L,n).

    w_state_l39: (n,) numpy scalar projections per sentence -> (n//2,) pair
    differences (f minus g, interleaved order).
    """
    return w_state_l39[0::2] - w_state_l39[1::2]


def load_act_diff(kept):
    """Load P4286 full act_l39 (368, inter) -> pair diff D0 (184, inter)."""
    d = np.load(os.path.join(RES86, 'bilinear.npz'))
    act = d['act_l39_full'].astype(np.float64)
    assert act.shape[0] == 2 * len(kept), \
        f'act rows {act.shape[0]} != 2*kept {2 * len(kept)}'
    return act[0::2] - act[1::2]


# ------------------------------------------------------------------ stages
def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')

    # st1: PC1 support extraction from synthetic matrix
    d = rng.standard_normal((64,))
    Dc = np.outer(rng.standard_normal(20), d) + 0.01 * rng.standard_normal(
        (20, 64))
    U, S, Vt = np.linalg.svd(Dc, full_matrices=False)
    sup = np.argsort(-np.abs(Vt[0]))[:16]
    align = abs(float(Vt[0] @ (d / np.linalg.norm(d))))
    assert align > 0.99, f'st1 PC1 misaligned {align}'
    assert len(sup) == 16
    log(f'st1 PC1 extraction OK (align={align:.4f})')

    # st2: cross matrix assembly indexing
    classes = [f'c{i}' for i in range(13)]
    R = {(a, b): 0.0 for a in classes for b in classes}
    R[('c3', 'c5')] = 0.7
    assert R[('c3', 'c5')] == 0.7 and len(R) == 169
    log('st2 cross matrix indexing OK')

    # st3: permutation p branches
    a = rng.normal(size=20) + 1.0
    o = rng.normal(size=60)
    _, p = perm_p(a, o, b=500, seed=3)
    assert p < 0.01
    _, p2 = perm_p(rng.normal(size=20), o, b=500, seed=3)
    assert p2 > 0.05
    log(f'st3 perm OK (sep={p:.4f}, null={p2:.4f})')

    # st4: scalar projection pair difference (f/g interleave)
    ws = rng.standard_normal(8)
    w1 = ws[0::2] - ws[1::2]
    assert w1.shape == (4,)
    assert abs(w1[0] - (ws[0] - ws[1])) < 1e-12
    log('st4 scalar interleave OK')

    # st5: rand sampling excludes union of supports
    inter = 200
    sups = [np.arange(i * 10, i * 10 + K_SUP) % inter for i in range(3)]
    union = np.unique(np.concatenate(sups))
    pool = np.setdiff1d(np.arange(inter), union)
    r = np.random.default_rng(7).choice(pool, size=8, replace=False)
    assert len(np.intersect1d(r, union)) == 0
    log('st5 rand exclusion OK')

    report_save('selftest.json', dict(status='PASS', n_tests=5,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (5 tests)')


def smoke():
    log('--- smoke begin (GPU)')
    cls_axis = anchor_check()
    m85 = importlib.import_module('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, _ = m85.build_pairs()
    kept, _ = m85.token_filter(m, pairs)
    cls_names = sorted(cls_axis)
    import torch as _t
    sents, mu_idx = [], []
    for p in kept[:4]:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()
    kb = m85.capture_neurons(m, sents, mu_gpu, 'smoke_base')
    l39 = LAYERS - 1 - WB_LO
    w_l39 = kb['w_state'][l39 + WB_LO]
    assert w_l39.shape[0] == 8
    nat = mu_projection(w_l39)
    assert nat.shape == (4,) and np.isfinite(nat).all()
    rand_idx = np.random.default_rng(1).choice(m.inter, 16, replace=False)
    ka = m85.capture_neurons(m, sents, mu_gpu, 'smoke_ko',
                             ko_layer=LAYERS - 1, ko_idx=rand_idx)
    aft = mu_projection(ka['w_state'][l39 + WB_LO])
    dev = float(np.abs(aft - nat).max())
    log(f'smoke KO effect max|dev|={dev:.4f}')
    assert dev > 0
    # act_diff loader end-to-end
    D0 = load_act_diff(kept)
    assert D0.shape == (len(kept), m.inter)
    assert np.isfinite(D0).all()
    del m
    _t.cuda.empty_cache()
    log('--- smoke PASS')


def main():
    t0 = time.time()
    log('--- main begin')
    cls_axis = anchor_check()
    m85 = importlib.import_module('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    cls_names = sorted(cls_axis)
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, _ = m85.build_pairs()
    kept, n_excl = m85.token_filter(m, pairs)
    log(f'pairs kept={len(kept)} excluded={n_excl}')
    assert len(kept) == 184, f'expected 184 pairs, got {len(kept)}'

    # zero-GPU per-class pattern extraction from P4286 act diff field
    D0 = load_act_diff(kept)
    f_cls = np.array([p[1] for p in kept])
    g_cls = np.array([p[2] for p in kept])
    sups = {}
    pc1_share = {}
    for c in cls_names:
        sel = (f_cls == c) | (g_cls == c)   # same convention as arm_groups
        Dc = D0[sel]
        if int(sel.sum()) < 8:
            log(f'sup[{c}]: SKIPPED n={int(sel.sum())} (material-unreachable,'
                ' registered gap)')
            continue
        U, S, Vt = np.linalg.svd(Dc, full_matrices=False)
        sups[c] = np.argsort(-np.abs(Vt[0]))[:K_SUP]
        pc1_share[c] = float(S[0] ** 2 / (S ** 2).sum())
        log(f'sup[{c}]: n={int(sel.sum())} pc1_var={pc1_share[c]:.3f}')
    union = np.unique(np.concatenate(list(sups.values())))
    pool = np.setdiff1d(np.arange(m.inter), union)
    rand_idx = np.random.default_rng(SEED + 7).choice(
        pool, size=K_SUP, replace=False)
    log(f'union={len(union)} rand pool={len(pool)}')

    # GPU arms
    import torch as _t
    sents, mu_idx = [], []
    for p in kept:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()

    base = m85.capture_neurons(m, sents, mu_gpu, 'base')
    l39 = LAYERS - 1 - WB_LO
    nat_mu = mu_projection(base['w_state'][l39 + WB_LO])
    log(f'base done; nat pair-proj shape {nat_mu.shape}')

    # G-ANCHOR: nat_mu vs P4289 W1 bit-level
    d89 = np.load(os.path.join(RES89, 'mode_ko.npz'))
    dev89 = float(np.abs(nat_mu - d89['W1']).max())
    log(f'G-ANCHOR nat vs P4289 W1 max|dev|={dev89:.3e}')
    assert dev89 <= ANCHOR_TOL, f'G-ANCHOR FAIL dev={dev89}'

    after_mu = {}
    for c in sups:
        ka = m85.capture_neurons(m, sents, mu_gpu, f'ko_{c}',
                                 ko_layer=LAYERS - 1, ko_idx=sups[c])
        after_mu[c] = mu_projection(ka['w_state'][l39 + WB_LO])
        log(f'KO[{c}] done')
    kr = m85.capture_neurons(m, sents, mu_gpu, 'ko_rand',
                             ko_layer=LAYERS - 1, ko_idx=rand_idx)
    after_rand = mu_projection(kr['w_state'][l39 + WB_LO])
    del m
    _t.cuda.empty_cache()
    log('all GPU arms done')

    # cross matrix R[ko_c, arm_j]: red of arm j when KO class c
    R = {}
    spec_p = {}
    diag_red = {}
    off_red = {}
    cls_ko = list(sups)
    for ck in cls_ko:
        R[ck] = {}
        for aj in cls_ko:
            lab = arm_groups(kept, aj)
            R[ck][aj] = arm_red(nat_mu, after_mu[ck], lab, 'in')['red']
        # permutation test: diag arm drop vs all non-diag pairs
        lab_d = arm_groups(kept, ck)
        m_in = lab_d == 'in'
        nat_sel = nat_mu[m_in]
        drop_in = (nat_sel - after_mu[ck][m_in]) / (np.abs(nat_sel) + 1e-12)
        m_out = ~m_in
        drop_out = (nat_mu[m_out] - after_mu[ck][m_out]) / \
            (np.abs(nat_mu[m_out]) + 1e-12)
        obs, p = perm_p(drop_in, drop_out, B_PERM,
                        SEED + cls_ko.index(ck))
        spec_p[ck] = p
        diag_red[ck] = R[ck][ck]
        offs = [R[ck][aj] for aj in cls_ko if aj != ck]
        off_red[ck] = float(np.median(offs))
        log(f'[{ck}] diag={R[ck][ck]:.4f} off_med={off_red[ck]:.4f} '
            f'p={p:.4f}')

    # rand arm
    rand_red = {}
    for aj in cls_ko:
        lab = arm_groups(kept, aj)
        rand_red[aj] = arm_red(nat_mu, after_rand, lab, 'in')['red']
    g_rand = all(abs(v) < 0.05 for v in rand_red.values())
    log(f'rand arm reds: max|red|='
        f'{max(abs(v) for v in rand_red.values()):.4f} -> '
        f'{"RANDOK" if g_rand else "RANDACT"}')

    n_spec = sum(1 for c in cls_ko
                 if spec_p[c] < 0.05 and diag_red[c] > off_red[c])
    log(f'n_spec={n_spec}/{len(cls_ko)}')
    verdict = f'CLASSKO_{n_spec}of{len(cls_ko)}_{"RANDOK" if g_rand else "RANDACT"}'
    log(f'VERDICT: {verdict}')

    # save-first discipline: raw analysis lands before any further assembly
    report_save('raw_analysis.json', dict(
        verdict=verdict, n_spec=n_spec, cross_matrix=R, spec_p=spec_p,
        diag_red=diag_red, off_red=off_red, rand_red=rand_red,
        g_rand=g_rand, nat_mu=[float(x) for x in nat_mu],
        after_mu={c: [float(x) for x in after_mu[c]] for c in cls_ko},
        after_rand=[float(x) for x in after_rand]))

    report_save('report_main.json', dict(
        verdict=verdict, n_spec=n_spec, n_pairs=len(kept),
        cross_matrix=R, spec_p=spec_p, diag_red=diag_red,
        off_red=off_red, rand_red=rand_red, g_rand=g_rand,
        anchor_dev=dev89,
        sup_first16={c: [int(x) for x in sups[c][:16]] for c in cls_ko},
        pc1_share=pc1_share,
        meta=dict(phase='p4294', seed=SEED, k_sup=K_SUP,
                  b_perm=B_PERM, elapsed=time.time() - t0)))
    np.savez_compressed(os.path.join(RES, 'class_ko.npz'),
                        nat=nat_mu,
                        **{f'aft_{c}': after_mu[c] for c in cls_ko},
                        aft_rand=after_rand, rand_idx=rand_idx,
                        f_cls=f_cls, g_cls=g_cls)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
