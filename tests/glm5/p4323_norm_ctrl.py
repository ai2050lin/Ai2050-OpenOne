# -*- coding: utf-8 -*-
"""P4323 - norm-controlled cross-frame injection (qwen/gemma).

PREREG v1 (frozen 2026-12-16 15:40, tests/glm5/p4323_PREREG_v1.md).

Resolves P4322 flaw #1: was U_F3's high flip on statement frames an
amplitude artifact? All arms inject a per-row displacement whose L2 norm
equals that row's own delta norm (exact magnitude match), varying only
direction:
  A_proj_f3   = d_r * unit(D_r @ P3^T)        (F3 subspace direction)
  A_axis_f3   = s_r * d_r * v_f3              (F3 centroid axis)
  A_axis_stmt = s_r * d_r * v_stmt            (stmt centroid axis)
  A_axis_rand = s_r * d_r * v_rand            (seed 4323)
Frozen subspaces reused from P4322 raw npz; states from P4319 (no recapture).
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402
import p4322_f3_subspace as P22   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4323_norm_ctrl')
os.makedirs(RES, exist_ok=True)
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
FRAME_NAMES = P19.FRAME_NAMES
CLS_WORDS = P19.CLS_WORDS
SEED = 4323
G_SURV = 0.50
G_RAND = 0.10
MIN_VALID = 200
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def load_all(model):
    z = np.load(os.path.join(P19.RES, f'states_{model}.npz'))
    H_r = z['H_r'].astype(np.float64)
    H_d = z['H_d'].astype(np.float64)
    assert H_r.shape[0] == 468
    z2 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))
    U_f3 = z2['U_F3'].astype(np.float64)
    assert U_f3.shape[1] == H_r.shape[1]
    return H_r, H_d, U_f3


def pca1_axis(D_rows):
    """Dominant class-contrast axis = top right singular vector (sign-free
    for single-axis injection: s_r = sign(v @ D_r) adapts)."""
    v = np.linalg.svd(D_rows, full_matrices=False)[2][0]
    assert np.linalg.norm(v) > 1 - 1e-8
    return v


def disp_proj(D_r, U):
    """d_r * unit(D_r @ P^T); zero row stays zero."""
    P = U.T @ U
    d = D_r @ P.T
    n = np.linalg.norm(d, axis=1, keepdims=True)
    nr = np.linalg.norm(D_r, axis=1, keepdims=True)
    out = np.where(n > 1e-12,
                   d / np.maximum(n, 1e-12) * nr, 0.0)
    return out


def disp_axis(D_r, v):
    """s_r * d_r * v with s_r = sign(v @ D_r)."""
    nr = np.linalg.norm(D_r, axis=1, keepdims=True)
    s = np.sign(D_r @ v)[:, None]
    s[s == 0] = 1.0
    return s * nr * v[None, :]


def selftest():
    rng = np.random.default_rng(13)
    # st1 axis construction + norm identities (PCA1 recovers planted axis)
    u0 = rng.standard_normal(16)
    u0 /= np.linalg.norm(u0)
    X = u0[None, :] * np.linspace(0.1, 3, 50)[:, None] \
        + 0.01 * rng.standard_normal((50, 16))
    v = pca1_axis(X)
    assert np.abs(np.linalg.norm(v) - 1) < 1e-10
    assert min(np.linalg.norm(v - u0), np.linalg.norm(v + u0)) < 0.1
    dz = disp_axis(X, v)
    assert np.abs(np.linalg.norm(dz, axis=1)
                  - np.linalg.norm(X, axis=1)).max() < 1e-10
    # st2 proj arm magnitude identity + zero-row handling
    _, _, Vt = np.linalg.svd(rng.standard_normal((20, 16)),
                             full_matrices=False)
    U3 = Vt[:3]
    dp = disp_proj(X, U3)
    assert np.abs(np.linalg.norm(dp, axis=1)
                  - np.linalg.norm(X, axis=1)).max() < 1e-10
    z0 = np.zeros((1, 16))
    assert np.abs(disp_proj(z0, U3)).sum() == 0
    # st3 frozen anchors (same as P4322 st3)
    for mdl in ('qwen', 'gemma'):
        last = LAYERS_BY_MODEL[mdl] - 1
        Up, Uc = P19.source_subspaces(mdl, last)
        pa = P19.principal_angles(Up, Uc)
        rep15 = json.load(open(os.path.join(
            HERE, 'result', 'p4315_principal_angles',
            f'report_{mdl}.json'), encoding='utf-8'))
        assert np.abs(pa - np.array(
            rep15['principal_angles_deg'])).max() < 0.05
        H_r, H_d, U_f3 = load_all(mdl)
        assert U_f3.shape == (3, H_r.shape[1])
    # st4 gates + rand determinism
    assert G_SURV == 0.50 and G_RAND == 0.10 and MIN_VALID == 200
    r1 = np.random.default_rng(SEED).standard_normal(8)
    r2 = np.random.default_rng(SEED).standard_normal(8)
    assert np.array_equal(r1, r2)
    log('selftest 4/4 PASS')


def main(model):
    import p4314_m2_subspace_race as P14
    log(f'--- {model}: P4323 main')
    pairs = P19.build_pairs_new()
    fi_arr = np.array([p['fi'] for p in pairs])
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])
    H_r, H_d, U_f3 = load_all(model)
    D = H_d - H_r

    v_f3 = pca1_axis(D[fi_arr == 2])
    v_stmt = pca1_axis(D[(fi_arr == 0) | (fi_arr == 1)])
    v_rand = pca1_axis(np.random.default_rng(SEED).standard_normal(
        (64, D.shape[1])))

    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mg = {}
    mg['base'] = P19.cls_logits_batch(m, H_r.astype(np.float32), tok_ids)
    zraw = np.load(os.path.join(P19.RES, f'raw_{model}.npz'))
    dev = float(np.abs(mg['base'] - zraw['mg_base']).max())
    log(f'base anchor max|dev| = {dev:.2e}')
    assert dev < 1e-4, 'base bit-anchor failed'
    arms = {'proj_f3': disp_proj(D, U_f3),
            'axis_f3': disp_axis(D, v_f3),
            'axis_stmt': disp_axis(D, v_stmt),
            'axis_rand': disp_axis(D, v_rand)}
    mag = {}
    for an, dsp in arms.items():
        nrm = np.linalg.norm(dsp, axis=1)
        mag[an] = dict(mean=round(float(nrm.mean()), 3),
                       median=round(float(np.median(nrm)), 3),
                       max=round(float(nrm.max()), 3),
                       max_dev_vs_own=round(float(
                           np.abs(nrm - np.linalg.norm(D, axis=1)).max()),
                           8))
        log(f'arm {an} mag={mag[an]}')
        Ht = H_r + dsp
        mg[an] = P19.cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
        log(f'arm {an} logits done')
    m.close()

    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        **{f'mg_{k}': v.astype(np.float32)
                           for k, v in mg.items()})
    valid = np.argmax(mg['base'], axis=1) == ks_arr
    rep19 = json.load(open(os.path.join(P19.RES, f'report_{model}.json'),
                           encoding='utf-8'))
    assert int(valid.sum()) == rep19['n_valid']

    def flip(an, msk):
        return float((np.argmax(mg[an], axis=1) == kd_arr)[msk & valid]
                     .mean())

    msk_stmt = (fi_arr == 0) | (fi_arr == 1)
    per_frame = {an: {FRAME_NAMES[fi]: round(flip(an, fi_arr == fi), 4)
                      for fi in range(3)} for an in arms}
    fl = {an: round(flip(an, np.ones(len(pairs), bool)), 4) for an in arms}
    for an in arms:
        log(f'arm {an} pooled={fl[an]} per_frame={per_frame[an]}')

    g_surv = flip('proj_f3', msk_stmt) >= G_SURV
    g_dir = flip('axis_f3', msk_stmt) >= flip('axis_stmt', msk_stmt)
    g_rand = flip('axis_rand', np.ones(len(pairs), bool)) <= G_RAND
    if g_surv and g_rand:
        v0 = 'SUPERSET_SURVIVES'
    elif not g_surv and g_rand:
        v0 = 'CONFOUND_DISMISSED'
    else:
        v0 = 'CONFOUND_PARTIAL'
    verdict = f'NORMCTRL_{v0}'
    if valid.sum() < MIN_VALID:
        verdict += '_LOWPOWER'
    out = dict(model=model, verdict=verdict, n_valid=int(valid.sum()),
               base_anchor_maxdev=dev, flips_pooled=fl,
               per_frame=per_frame, magnitude_audit=mag,
               gate=dict(g_surv=bool(g_surv), g_dir=bool(g_dir),
                         g_rand=bool(g_rand),
                         proj_f3_stmt=round(flip('proj_f3', msk_stmt), 4),
                         axis_f3_stmt=round(flip('axis_f3', msk_stmt), 4),
                         axis_stmt_stmt=round(flip('axis_stmt', msk_stmt),
                                              4)))
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'{model} VERDICT {verdict}')
    return verdict


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4323_PREREG_v1.md'),
                                     'rb').read()).hexdigest()
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        v = main(a.model)
        print(f'P4323_MAIN_EXIT model={a.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
