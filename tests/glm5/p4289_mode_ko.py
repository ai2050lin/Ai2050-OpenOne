#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4289 MODE_KO_CAUSAL — pattern-level KO causal test.

KO the top-64 support neurons of singular mode k=1 (情感/class-emotion
pattern from P4287 Vt[1]) at L39 and test whether the emotion-involved
pair arm loses axis-write specifically. Parallel test for k=0 (肉类).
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4289_mode_ko')
RES87 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4287_singdir_xtemplate')
ANCHOR_TOL = 1e-9
LAYERS = 40
SEED = 4289
K_SUP = 64
B_PERM = 2000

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
    log(f'G-ANCHOR dev={dev:.3e}')
    return cls_axis


# ------------------------------------------------------------------ bits
def arm_groups(pairs, cls_name_a, cls_name_b):
    """Pair-level group labels: 'a' = involves cls_name_a (as c or g),
    'b' = involves cls_name_b but not a, 'o' = other."""
    lab = []
    for p in pairs:
        if cls_name_a in (p[1], p[2]):
            lab.append('a')
        elif cls_name_b in (p[1], p[2]):
            lab.append('b')
        else:
            lab.append('o')
    return np.array(lab)


def arm_red(nat_vec, after_vec, lab, grp):
    """Group-level signed reduction: (nat−after)/|nat| within group."""
    m = lab == grp
    if m.sum() == 0:
        return dict(nat=0.0, after=0.0, red=0.0, n=0)
    nat = float(np.mean(nat_vec[m]))
    after = float(np.mean(after_vec[m]))
    return dict(nat=nat, after=after,
                red=(nat - after) / (abs(nat) + 1e-12), n=int(m.sum()))


def perm_p(diff_vec_a, diff_vec_o, b=B_PERM, seed=SEED):
    """Pair-level label permutation p for mean(a) > mean(o).
    diff vectors are per-pair reductions? Use per-pair drop values."""
    x = np.concatenate([diff_vec_a, diff_vec_o])
    na = len(diff_vec_a)
    obs = float(diff_vec_a.mean() - diff_vec_o.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(b):
        p = rng.permutation(len(x))
        d = float(x[p[:na]].mean() - x[p[na:]].mean())
        if d >= obs:
            cnt += 1
    return obs, (cnt + 1) / (b + 1)


# ------------------------------------------------------------------ stages
def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')

    # st1: group labeling logic
    pairs = [('e1', '水果', '情感', 'near', 'a', 'b'),
             ('e2', '情感', '水果', 'near', 'a', 'b'),
             ('e3', '肉类', '水果', 'near', 'a', 'b'),
             ('e4', '水果', '乔木', 'far', 'a', 'b')]
    lab = arm_groups(pairs, '情感', '肉类')
    assert list(lab) == ['a', 'a', 'b', 'o'], lab
    log('st1 group labeling OK')

    # st2: group signed reduction cells
    nat = np.array([2.0, 2.0, 2.0, 2.0])
    aft = np.array([1.0, 1.5, 2.0, 2.0])
    lab2 = np.array(['a', 'a', 'b', 'o'])
    r = arm_red(nat, aft, lab2, 'a')
    assert abs(r['red'] - 0.375) < 1e-9, r
    assert arm_red(nat, aft, lab2, 'b')['red'] == 0.0
    assert arm_red(nat, aft, lab2, 'zzz')['n'] == 0
    # sign preservation: negative nat — red=(nat−after)/|nat|=(−2−(−1))/2=−0.5
    natn = np.array([-2.0, -2.0])
    aftn = np.array([-1.0, -1.0])
    rn = arm_red(natn, aftn, np.array(['a', 'a']), 'a')
    assert abs(rn['red'] - (-0.5)) < 1e-6, rn
    assert rn['red'] < 0
    log('st2 group reduction cells OK')

    # st3: permutation p cells
    rng3 = np.random.default_rng(2)
    a = rng3.normal(size=30) + 1.0
    o = rng3.normal(size=60)
    obs, p = perm_p(a, o, b=500, seed=3)
    assert p < 0.01, (obs, p)
    a2 = rng3.normal(size=30)
    _, p2 = perm_p(a2, o, b=500, seed=3)
    assert p2 > 0.05
    log(f'st3 perm p OK (sep p={p:.3f}, null p={p2:.3f})')

    # st4: support extraction from Vt rows
    vt = rng.normal(size=(4, 128))
    order_k1 = np.argsort(-np.abs(vt[1]))
    sup = order_k1[:64]
    assert len(sup) == 64 and np.abs(vt[1][sup]).min() >= \
        np.abs(vt[1][order_k1[64]]).min() - 1e-12
    log('st4 support extraction OK')

    # st5: KO arm w_state index arithmetic (l39 + WB_LO)
    WB_LO, WB_HI = 18, 40
    l39 = WB_HI - 1 - WB_LO
    assert l39 + WB_LO == LAYERS - 1
    log('st5 index arithmetic OK')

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
    a = ka['w_state'][LAYERS - 1]
    assert np.isfinite(a).all()
    # KO must change states
    kb = m85.capture_neurons(m, sents, mu_gpu, 'smoke_base')
    dev = float(np.abs(a - kb['w_state'][LAYERS - 1]).max())
    log(f'smoke KO effect max|Δ|={dev:.4f}')
    assert dev > 0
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
    pairs, partners = m85.build_pairs()
    kept, n_excl = m85.token_filter(m, pairs)
    log(f'pairs kept={len(kept)} excluded={n_excl}')

    import torch as _t
    sents, mu_idx = [], []
    for p in kept:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()

    d87 = np.load(os.path.join(RES87, 'singdir.npz'))
    Vt4 = d87['Vt4']
    sup0 = np.argsort(-np.abs(Vt4[0]))[:K_SUP]
    sup1 = np.argsort(-np.abs(Vt4[1]))[:K_SUP]
    sup1_256 = np.argsort(-np.abs(Vt4[1]))[:256]

    # KO arms (L39 activation zeroing)
    base = m85.capture_neurons(m, sents, mu_gpu, 'base')
    l39 = (40 - 1) - 18
    W1 = base['w_state'][l39 + 18][0::2] - base['w_state'][l39 + 18][1::2]

    def run_ko(idx, tag):
        ka = m85.capture_neurons(m, sents, mu_gpu, tag,
                                 ko_layer=LAYERS - 1, ko_idx=idx)
        return ka['w_state'][l39 + 18][0::2] - \
            ka['w_state'][l39 + 18][1::2]

    Wk0 = run_ko(sup0, 'ko_k0_64')
    Wk1 = run_ko(sup1, 'ko_k1_64')
    Wk1b = run_ko(sup1_256, 'ko_k1_256')
    excl = np.union1d(sup0, sup1_256)
    rng_ko = np.random.default_rng(SEED + 7)
    rand_idx = rng_ko.choice(np.setdiff1d(np.arange(m.inter), excl),
                             size=K_SUP, replace=False)
    Wr = run_ko(rand_idx, 'ko_rand64')
    del m
    _t.cuda.empty_cache()
    log('KO arms done')

    # group analysis
    lab_e = arm_groups(kept, '情感', '肉类')       # a=情感, b=肉类, o=other
    grp = {}
    for name, Wk in (('k0', Wk0), ('k1', Wk1), ('k1_256', Wk1b),
                     ('rand', Wr)):
        grp[name] = dict(
            emotion=arm_red(W1, Wk, lab_e, 'a'),
            meat=arm_red(W1, Wk, lab_e, 'b'),
            other=arm_red(W1, Wk, lab_e, 'o'))
        log(f'{name}: emo red={grp[name]["emotion"]["red"]:.4f} '
            f'meat red={grp[name]["meat"]["red"]:.4f} '
            f'other red={grp[name]["other"]["red"]:.4f}')

    # per-pair drop for permutation tests
    def drop(Wk, g):
        msel = lab_e == g
        nat_m = W1[msel]
        aft_m = Wk[msel]
        return (nat_m - aft_m) / (np.abs(nat_m) + 1e-12)

    d_emo = drop(Wk1, 'a')
    d_oth = drop(Wk1, 'o')
    obs1, p_mode = perm_p(d_emo, d_oth, B_PERM, SEED)
    log(f'G-MODE: obs_diff={obs1:.4f} p={p_mode:.4f}')

    d_meat = drop(Wk0, 'b')
    d_oth0 = drop(Wk0, 'o')
    obs0, p_k0 = perm_p(d_meat, d_oth0, B_PERM, SEED + 1)
    log(f'G-SPEC-K0: obs_diff={obs0:.4f} p={p_k0:.4f}')

    g_mode = 'MODE_SPEC' if (p_mode < 0.05 and
                             grp['k1']['emotion']['red'] >
                             grp['rand']['emotion']['red']) else 'MODE_NOSPEC'
    g_k0 = 'K0SPEC' if p_k0 < 0.05 else 'K0NOSPEC'
    g_dose = 'DOSE' if grp['k1_256']['emotion']['red'] >= \
        grp['k1']['emotion']['red'] else 'NODOSE'
    verdict = f'MODEKO_{g_mode.replace("MODE_", "")}_{g_k0}_{g_dose}'
    log(f'VERDICT: {verdict}')

    rep = dict(verdict=verdict,
               groups=grp, n_pairs=len(kept), n_excl=n_excl,
               perm=dict(mode_obs=obs1, mode_p=p_mode,
                         k0_obs=obs0, k0_p=p_k0),
               g_mode=g_mode, g_k0=g_k0, g_dose=g_dose,
               sup0=[int(x) for x in sup0[:16]], sup1=[int(x) for x in sup1[:16]],
               rand_idx=[int(x) for x in rand_idx[:16]],
               meta=dict(phase='p4289', seed=SEED, k_sup=K_SUP,
                         b_perm=B_PERM, elapsed=time.time() - t0))
    report_save('report_main.json', rep)
    np.savez_compressed(os.path.join(RES, 'mode_ko.npz'),
                        W1=W1, Wk0=Wk0, Wk1=Wk1, Wk1b=Wk1b, Wr=Wr,
                        lab=lab_e, sup0=sup0, sup1=sup1, rand_idx=rand_idx)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
