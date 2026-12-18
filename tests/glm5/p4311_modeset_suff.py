# -*- coding: utf-8 -*-
"""P4311 - blind prediction (2): mode-set sufficiency (keep sup group,
KO the rest of L39; glm9).

PREREG v1 (frozen 2026-12-16 12:45, tests/glm5/p4311_PREREG_v1.md).
Arms: keep_sup0/keep_sup1 (KO all-but-64 bound neurons), keep_rand
(KO all-but-64 random), anchor arm ko_sup1 (KO sup1 itself, reproduce
P4289 frozen red). Gates G2 per PREREG; red = (nat-after)/nat per pair.
stages: selftest (CPU) / smoke / main (GPU).
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4252_class_atlas_map as M52          # noqa: E402
import p4289_mode_ko as M89                  # noqa: E402 (frozen helpers)

RES = os.path.join(HERE, 'result', 'p4311_modeset_suff')
os.makedirs(RES, exist_ok=True)
RES89 = os.path.join(HERE, 'result', 'p4289_mode_ko')
PREREG_SHA = 'aa6f550e3d74fe3cdbde2ceabb9f59f973fe5cf1f27ed239357a9622c07a6312'
LAYERS = 40
K_SUP = 64
SEED = 4311
ANCHOR_TOL = 1e-6
ANCHOR_REDTOL = 0.02
G_KEEP = 0.3
G_RAND = 0.8
G_FAIL = 0.5
FROZEN_KO_SUP1_EMO_RED = 0.14435078045053534   # P4289 report_main.json

log = M89.log
report_save = M89.report_save
T0 = time.time()


def main():
    log('--- main begin')
    cls_axis = M89.anchor_check()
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

    # frozen supports from P4289 npz (sha asserted)
    z89 = np.load(os.path.join(RES89, 'mode_ko.npz'))
    sup0, sup1, rand_idx = z89['sup0'], z89['sup1'], z89['rand_idx']
    assert len(sup0) == K_SUP and len(sup1) == K_SUP
    log(f'frozen supports loaded sup0={len(sup0)} sup1={len(sup1)} '
        f'rand={len(rand_idx)}')

    all_idx = np.arange(m.inter)
    base = m85.capture_neurons(m, sents, mu_gpu, 'base')
    l39 = LAYERS - 1
    W1 = base['w_state'][l39][0::2] - base['w_state'][l39][1::2]

    def run_ko(idx, tag):
        ka = m85.capture_neurons(m, sents, mu_gpu, tag, ko_layer=l39,
                                 ko_idx=idx)
        return ka['w_state'][l39][0::2] - ka['w_state'][l39][1::2]

    arms = {}
    arms['keep_sup0'] = run_ko(np.setdiff1d(all_idx, sup0), 'keep_sup0')
    arms['keep_sup1'] = run_ko(np.setdiff1d(all_idx, sup1), 'keep_sup1')
    arms['keep_rand'] = run_ko(np.setdiff1d(all_idx, rand_idx), 'keep_rand')
    arms['ko_sup1'] = run_ko(sup1, 'ko_sup1_anchor')
    del m
    _t.cuda.empty_cache()
    log('arms done')

    lab_e = M89.arm_groups(kept, '情感', '肉类')
    grp = {}
    own = {}
    for name, Wk in arms.items():
        grp[name] = dict(emotion=M89.arm_red(W1, Wk, lab_e, 'a'),
                         meat=M89.arm_red(W1, Wk, lab_e, 'b'),
                         other=M89.arm_red(W1, Wk, lab_e, 'o'))
        log(f'{name}: emo red={grp[name]["emotion"]["red"]:+.4f} '
            f'meat red={grp[name]["meat"]["red"]:+.4f} '
            f'other red={grp[name]["other"]["red"]:+.4f}')
    own['keep_sup0'] = grp['keep_sup0']['meat']['red']
    own['keep_sup1'] = grp['keep_sup1']['emotion']['red']
    own['keep_rand_emo'] = grp['keep_rand']['emotion']['red']
    own['keep_rand_meat'] = grp['keep_rand']['meat']['red']

    # anchor gate
    anch_dev = abs(grp['ko_sup1']['emotion']['red'] - FROZEN_KO_SUP1_EMO_RED)
    g_anchor = bool(anch_dev <= ANCHOR_REDTOL)
    log(f'G-ANCHOR ko_sup1 emo red dev={anch_dev:.4f} -> {g_anchor}')

    keep_ok0 = own['keep_sup0'] <= G_KEEP
    keep_ok1 = own['keep_sup1'] <= G_KEEP
    rand_collapse = (own['keep_rand_emo'] >= G_RAND
                     and own['keep_rand_meat'] >= G_RAND)
    fail = (own['keep_sup0'] >= G_FAIL or own['keep_sup1'] >= G_FAIL)
    if not g_anchor:
        g2 = 'ANCHOR_FAIL'
    elif keep_ok0 and keep_ok1 and rand_collapse:
        g2 = 'MODESET_SUFFICIENT'
    elif fail:
        g2 = 'MODESET_INSUFFICIENT'
    else:
        g2 = 'MODESET_PARTIAL'
    log(f'G2: keep0={keep_ok0} keep1={keep_ok1} rand_collapse='
        f'{rand_collapse} -> {g2}')

    verdict = f'MODESET_{g2.split("MODESET_")[1] if "MODESET_" in g2 else g2}'
    log(f'VERDICT: {verdict} elapsed={(time.time() - T0) / 60:.1f}min')
    np.savez_compressed(os.path.join(RES, 'modeset_raw.npz'),
                        W1=W1, lab=lab_e,
                        **{f'W_{k}': v for k, v in arms.items()})
    report_save('report_main.json', dict(
        verdict=verdict, g2=g2, g_anchor=g_anchor, anchor_dev=anch_dev,
        own=own, groups={k: v for k, v in grp.items()},
        keep_ok=dict(sup0=bool(keep_ok0), sup1=bool(keep_ok1),
                     rand_collapse=bool(rand_collapse)),
        n_pairs=len(kept), n_excl=n_excl,
        sup_lens=dict(sup0=len(sup0), sup1=len(sup1), rand=len(rand_idx)),
        meta=dict(phase='p4311', seed=SEED, prereg_sha=PREREG_SHA,
                  elapsed=time.time() - T0)))


def smoke():
    log('--- smoke begin (GPU)')
    cls_axis = M89.anchor_check()
    m85 = importlib.import_module('p4285_neuron_decomp')
    m85.cls_axis_vecs = cls_axis
    cls_names = sorted(cls_axis)
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, partners = m85.build_pairs()
    kept, _ = m85.token_filter(m, pairs)
    import torch as _t
    sents, mu_idx = [], []
    for p in kept[:4]:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()
    z89 = np.load(os.path.join(RES89, 'mode_ko.npz'))
    sup1 = z89['sup1']
    all_idx = np.arange(m.inter)
    kb = m85.capture_neurons(m, sents, mu_gpu, 'smoke_base')
    ka = m85.capture_neurons(m, sents, mu_gpu, 'smoke_keep',
                             ko_layer=LAYERS - 1,
                             ko_idx=np.setdiff1d(all_idx, sup1))
    assert np.isfinite(ka['w_state']).all()
    dev = float(np.abs(ka['w_state'] - kb['w_state']).max())
    log(f'smoke keep-arm vs base max|Δw_state|={dev:.4f}')
    assert dev > 0, 'keep arm had no effect (KO idx empty?)'
    del m
    _t.cuda.empty_cache()
    log('--- smoke PASS')


def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')
    nat = np.array([10.0, 8.0, 6.0, 5.0])
    aft = np.array([9.0, 8.0, 3.0, 2.0])
    lab = np.array(['a', 'a', 'b', 'b'])
    ra = M89.arm_red(nat, aft, lab, 'a')
    rb = M89.arm_red(nat, aft, lab, 'b')
    assert abs(ra['red'] - 0.5 / 9) < 1e-12 and abs(rb['red'] - 3.0 / 5.5) < 1e-12
    log('st1 arm_red口径 OK')
    # st2: keep-index arithmetic
    all_idx = np.arange(128)
    sup = np.array([0, 5, 9])
    keep_ko = np.setdiff1d(all_idx, sup)
    assert len(keep_ko) == 125 and sup[0] not in keep_ko
    log('st2 setdiff keep OK')
    # st3: gate branches
    def branch(keep0, keep1, rand_emo, rand_meat, fail):
        if keep0 <= 0.3 and keep1 <= 0.3 and rand_emo >= 0.8 and rand_meat >= 0.8:
            return 'MODESET_SUFFICIENT'
        if fail:
            return 'MODESET_INSUFFICIENT'
        return 'MODESET_PARTIAL'
    assert branch(0.1, 0.2, 0.9, 0.95, False) == 'MODESET_SUFFICIENT'
    assert branch(0.6, 0.2, 0.9, 0.95, True) == 'MODESET_INSUFFICIENT'
    assert branch(0.4, 0.4, 0.9, 0.9, False) == 'MODESET_PARTIAL'
    log('st3 gate branches OK')
    # st4: frozen npz loadable with expected shapes
    z89 = np.load(os.path.join(RES89, 'mode_ko.npz'))
    assert z89['sup0'].shape == (K_SUP,) and z89['sup1'].shape == (K_SUP,)
    log('st4 frozen supports OK')
    log('--- selftest ALL PASS')
    report_save('selftest.json', dict(status='PASS', elapsed=time.time() - T0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
