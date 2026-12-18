#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4290 MODE_GRID_13x4 — full 13-class x 4-mode KO grid (P4289 open item 1).

KO top-64 support of each singular mode k=0..3 (P4287 Vt4) at L39, measure
per-class arm reduction -> 4x13 cross-specificity matrix + rand-64 row.
"""
import os
import sys
import json
import time
import hashlib
import argparse
import importlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'glm5'))

import p4245_hierarchy_compress as P45               # noqa: E402
import p4246_hier_strip as M46                       # noqa: E402
import p4252_class_atlas_map as M52                  # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4290_mode_grid')
RES87 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4287_singdir_xtemplate')
ANCHOR_TOL = 1e-9
LAYERS = 40
SEED = 4290
K_SUP = 64
B_PERM = 2000
N_MODES = 4

os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def anchor_check():
    mod = importlib.import_module('p4273_write_op_decomp')
    D, nodes, cls_axis, dom_axis = mod.rebuild_axes()
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR dev={dev:.3e}')
    return cls_axis


def designated_classes():
    """Read designated class per mode from frozen P4287 report (no hardcode)."""
    rep = json.load(open(os.path.join(RES87, 'report_main.json'),
                         encoding='utf-8'))
    out = {}
    for k in range(N_MODES):
        out[k] = rep['singdir'][str(k)]['argmax_class']
    return out


# ------------------------------------------------------------------ bits
def inv_matrix(pairs, cls_names):
    """(n_pairs, 13) bool: pair involves class (as head p[1] or g p[2])."""
    inv = np.zeros((len(pairs), len(cls_names)), dtype=bool)
    for i, p in enumerate(pairs):
        for cname in (p[1], p[2]):
            inv[i, cls_names.index(cname)] = True
    return inv


def arm_red(nat_vec, after_vec, msel):
    m = np.asarray(msel, dtype=bool)
    if m.sum() == 0:
        return dict(nat=0.0, after=0.0, red=0.0, n=0)
    nat = float(np.mean(nat_vec[m]))
    after = float(np.mean(after_vec[m]))
    return dict(nat=nat, after=after,
                red=(nat - after) / (abs(nat) + 1e-12), n=int(m.sum()))


def perm_p(d_a, d_o, b=B_PERM, seed=SEED):
    x = np.concatenate([d_a, d_o])
    na = len(d_a)
    obs = float(d_a.mean() - d_o.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(b):
        p = rng.permutation(len(x))
        dd = float(x[p[:na]].mean() - x[p[na:]].mean())
        if dd >= obs:
            cnt += 1
    return obs, (cnt + 1) / (b + 1)


# ------------------------------------------------------------------ stages
def selftest():
    log('--- selftest begin')
    cls_names = ['情感', '乔木', '水果', '肉类', '交通工具', '蔬菜',
                 '乐器', '服装', '家电', '文具', '家具', '玩具', '昆虫']
    # st1: involvement labeling (p[2] hit included)
    pairs = [('e1', '水果', '情感', 'near', 'sf', 'sg'),
             ('e2', '情感', '水果', 'near', 'sf', 'sg'),
             ('e3', '肉类', '乔木', 'far', 'sf', 'sg'),
             ('e4', '家具', '玩具', 'far', 'sf', 'sg')]
    inv = inv_matrix(pairs, cls_names)
    assert inv[0, cls_names.index('情感')] and inv[0, cls_names.index('水果')]
    assert not inv[0, cls_names.index('肉类')]
    assert inv[2, cls_names.index('肉类')] and inv[2, cls_names.index('乔木')]
    assert inv.sum() == 8
    log('st1 involvement labeling OK')

    # st2: signed red cells (reuse P4289 semantics)
    nat = np.array([2.0, 2.0, 2.0, -2.0])
    aft = np.array([1.0, 1.5, 2.0, -1.0])
    msel = np.array([True, True, False, True])
    r = arm_red(nat, aft, msel)
    # mean aft over selected = (1+1.5−1)/3 = 0.5
    exp_nat = 2.0 / 3.0
    exp_aft = 0.5
    assert abs(r['nat'] - exp_nat) < 1e-9
    assert abs(r['red'] - (exp_nat - exp_aft) / abs(exp_nat)) < 1e-9, r
    # negative nat single cell: red=(−2−(−1))/2=−0.5 signed
    rn = arm_red(np.array([-2.0]), np.array([-1.0]), np.array([True]))
    assert abs(rn['red'] - (-0.5)) < 1e-9 and rn['red'] < 0
    log('st2 signed red cells OK')

    # st3: permutation p cells
    rng3 = np.random.default_rng(2)
    a = rng3.normal(size=30) + 1.0
    o = rng3.normal(size=60)
    obs, p = perm_p(a, o, b=500, seed=3)
    assert p < 0.01, (obs, p)
    _, p2 = perm_p(rng3.normal(size=30), o, b=500, seed=3)
    assert p2 > 0.05
    log(f'st3 perm p OK (sep p={p:.3f}, null p={p2:.3f})')

    # st4: support extraction
    vt = np.random.default_rng(5).normal(size=(4, 128))
    sup = np.argsort(-np.abs(vt[1]))[:64]
    assert len(sup) == 64
    assert np.abs(vt[1][sup]).min() >= np.abs(vt[1][np.argsort(-np.abs(vt[1]))[64]]) - 1e-12
    log('st4 support extraction OK')

    # st5: grid assembly vs manual values
    W1 = np.array([2.0, 2.0, 4.0, 4.0])
    Wk = np.array([1.0, 1.0, 2.0, 2.0])
    inv2 = np.array([[True, False], [True, False],
                     [False, True], [False, True]])
    g = {}
    for c in range(2):
        g[c] = arm_red(W1, Wk, inv2[:, c])
    assert abs(g[0]['red'] - 0.5) < 1e-9 and abs(g[1]['red'] - 0.5) < 1e-9
    # off-diag median logic
    row = np.array([0.5, 0.2, 0.1, 0.3])
    assert float(np.median(np.delete(row, 0))) == 0.2
    log('st5 grid assembly OK')

    # st6: designated mapping from frozen report
    des = designated_classes()
    assert set(des.keys()) == set(range(N_MODES))
    for k, cname in des.items():
        assert cname in cls_names, (k, cname)
    log(f'st6 designated mapping OK: {des}')

    report_save('selftest.json', dict(status='PASS', n_tests=6,
                                      designated=des,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (6 tests)')


def smoke():
    log('--- smoke begin (GPU)')
    cls_axis = anchor_check()
    m85 = importlib.import_module('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, partners = m85.build_pairs()
    kept, _ = m85.token_filter(m, pairs)
    cls_names = sorted(cls_axis)
    import torch as _t
    sents, mu_idx = [], []
    for p in kept[:4]:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()
    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    sup1 = np.argsort(-np.abs(d87['Vt4'][1]))[:16]
    ka = m85.capture_neurons(m, sents, mu_gpu, 'smoke_ko',
                             ko_layer=LAYERS - 1, ko_idx=sup1)
    assert ka['w_state'].shape[1] == 8
    assert np.isfinite(ka['w_state'][LAYERS - 1]).all()
    kb = m85.capture_neurons(m, sents, mu_gpu, 'smoke_base')
    dev = float(np.abs(ka['w_state'][LAYERS - 1] -
                       kb['w_state'][LAYERS - 1]).max())
    log(f'smoke KO effect max|Δ|={dev:.4f}')
    assert dev > 0
    del m
    _t.cuda.empty_cache()
    log('--- smoke PASS')


def main():
    t0 = time.time()
    log('--- main begin')
    cls_axis = anchor_check()
    des = designated_classes()
    log(f'designated classes: {des}')
    m85 = importlib.import_module('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    cls_names = sorted(cls_axis)
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, partners = m85.build_pairs()
    kept, n_excl = m85.token_filter(m, pairs)
    log(f'pairs kept={len(kept)} excluded={n_excl}')
    inv = inv_matrix(kept, cls_names)
    for ci, cname in enumerate(cls_names):
        log(f'  inv {cname}: n={int(inv[:, ci].sum())}')

    import torch as _t
    sents, mu_idx = [], []
    for p in kept:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()

    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    Vt4 = d87['Vt4']
    sups = {k: np.argsort(-np.abs(Vt4[k]))[:K_SUP] for k in range(N_MODES)}
    # support overlaps (risk 2)
    ovl = {}
    for a in range(N_MODES):
        for b in range(a + 1, N_MODES):
            ovl[f'sup{a}_sup{b}'] = int(np.intersect1d(sups[a], sups[b]).size)

    base = m85.capture_neurons(m, sents, mu_gpu, 'base')
    W1 = base['w_state'][LAYERS - 1][0::2].astype(np.float64) - \
        base['w_state'][LAYERS - 1][1::2].astype(np.float64)
    log(f'base nat: mean={W1.mean():.4f} min={W1.min():.4f} '
        f'max={W1.max():.4f}')

    def run_ko(idx, tag):
        ka = m85.capture_neurons(m, sents, mu_gpu, tag,
                                 ko_layer=LAYERS - 1, ko_idx=idx)
        return ka['w_state'][LAYERS - 1][0::2].astype(np.float64) - \
            ka['w_state'][LAYERS - 1][1::2].astype(np.float64)

    Wks = {}
    for k in range(N_MODES):
        Wks[k] = run_ko(sups[k], f'ko_k{k}_64')
        log(f'ko_k{k} done')
    excl = np.union1d(np.stack([sups[k] for k in range(N_MODES)]).ravel(),
                      np.array([]))
    rng_ko = np.random.default_rng(SEED + 7)
    rand_idx = rng_ko.choice(np.setdiff1d(np.arange(m.inter), excl),
                             size=K_SUP, replace=False)
    Wr = run_ko(rand_idx, 'ko_rand64')
    del m
    _t.cuda.empty_cache()
    log('all KO arms done')

    # ---- grid: G[k, c] = red of class c arm under KO k
    grid = np.zeros((N_MODES, len(cls_names)))
    grid_detail = {}
    for k in range(N_MODES):
        row = []
        for ci, cname in enumerate(cls_names):
            r = arm_red(W1, Wks[k], inv[:, ci])
            grid[k, ci] = r['red']
            row.append(dict(cls=cname, **r))
        grid_detail[k] = row
        log(f'grid k={k}: ' + ' '.join(
            f'{d["cls"][:2]}={d["red"]:+.3f}' for d in row))

    rand_row = []
    for ci, cname in enumerate(cls_names):
        r = arm_red(W1, Wr, inv[:, ci])
        rand_row.append(dict(cls=cname, **r))
    log('rand: ' + ' '.join(f'{d["cls"][:2]}={d["red"]:+.3f}' for d in rand_row))

    # ---- G-DIAG per mode
    diag = {}
    n_pass = 0
    for k in range(N_MODES):
        ck = cls_names.index(des[k])
        row_red = grid[k]
        off_med = float(np.median(np.delete(row_red, ck)))
        msel = inv[:, ck]
        d_a = (W1[msel] - Wks[k][msel]) / (np.abs(W1[msel]) + 1e-12)
        d_o = (W1[~msel] - Wks[k][~msel]) / (np.abs(W1[~msel]) + 1e-12)
        obs, pval = perm_p(d_a, d_o, B_PERM, SEED + k)
        ok = bool(row_red[ck] > off_med and pval < 0.05)
        if ok:
            n_pass += 1
        diag[k] = dict(cls=des[k], red=float(row_red[ck]),
                       off_median=off_med, obs=obs, p=pval, pass_=ok)
        log(f'G-DIAG k={k} ({des[k]}): red={row_red[ck]:+.4f} '
            f'off_med={off_med:+.4f} p={pval:.4f} -> {"PASS" if ok else "FAIL"}')

    # ---- G-RAND
    diag_min = float(np.min([diag[k]['red'] for k in range(N_MODES)]))
    rand_max = float(np.max([abs(r['red']) for r in rand_row]))
    g_rand = 'RANDOK' if rand_max < diag_min else 'RANDFAIL'
    log(f'G-RAND: rand_max|red|={rand_max:.4f} vs diag_min={diag_min:.4f} '
        f'-> {g_rand}')

    # ---- G-SHARE quantification
    share = []
    for k in range(N_MODES):
        ck = cls_names.index(des[k])
        thr = 0.5 * grid[k, ck]
        for ci, cname in enumerate(cls_names):
            if ci == ck:
                continue
            if grid[k, ci] >= thr:
                share.append(dict(k=k, cls=cname, red=float(grid[k, ci]),
                                  diag_red=float(grid[k, ck])))
    log(f'G-SHARE: {len(share)} cells >= 0.5*diag')

    verdict = f'MODEGRID_{n_pass}of4_DIAG_{g_rand}'
    log(f'VERDICT: {verdict}')

    rep = dict(verdict=verdict, designated=des,
               grid=grid.tolist(), grid_classes=cls_names,
               grid_detail=grid_detail, rand_row=rand_row, diag=diag,
               share=share, support_overlap=ovl,
               g_rand=dict(rand_max_abs_red=rand_max, diag_min_red=diag_min),
               n_pairs=len(kept), n_excl=n_excl,
               sup_top16={k: [int(x) for x in sups[k][:16]]
                          for k in range(N_MODES)},
               rand_idx16=[int(x) for x in rand_idx[:16]],
               meta=dict(phase='p4290', seed=SEED, k_sup=K_SUP,
                         b_perm=B_PERM, elapsed=time.time() - t0))
    report_save('report_main.json', rep)
    np.savez_compressed(os.path.join(RES, 'mode_grid.npz'),
                        W1=W1, Wr=Wr, inv=inv,
                        sup=np.stack([sups[k] for k in range(N_MODES)]),
                        rand_idx=rand_idx,
                        **{f'Wk{k}': Wks[k] for k in range(N_MODES)})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
