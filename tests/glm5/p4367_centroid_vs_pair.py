# P4367 — 质心轴 vs 类对连接轴关系检验（PREREG v1, 2026-12-16 22:14 冻结）
# 零 GPU：P4314 冻结读出态上 PCA1 vs pooled mean-delta（P4156 口径）。
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4314_m2_subspace_race as M314  # noqa: E402
import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4367_centroid_vs_pair')
P31_RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4367_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

G_ALIGN = 0.80
G_SEP = 0.50
CANCEL_DEGEN = 0.05   # pooled_mu norm < 5% of mean per-pair delta norm
ANCHOR_TOL = 1e-6
CLS_WORDS = ['水果', '动物', '家电']
PAIRS_W = [(a, b) for a in CLS_WORDS for b in CLS_WORDS if a != b]
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def unit(v):
    n = np.linalg.norm(v)
    return v / n


def abs_cos(a, b):
    return float(abs(np.dot(a, b)))


def pca3(D):
    return np.linalg.svd(D, full_matrices=False)[2][:3]


def selftest():
    assert G_ALIGN == 0.80 and G_SEP == 0.50 and ANCHOR_TOL == 1e-6
    assert CANCEL_DEGEN == 0.05 and len(PAIRS_W) == 6
    # trap-1: centroid algebra — mean of symmetric pairs cancels
    rng = np.random.default_rng(9)
    D = np.vstack([np.outer(np.ones(10), u) for u in
                   (rng.standard_normal(32) for _ in range(4))])
    mu = D.mean(0)
    assert np.linalg.norm(mu) > 0  # same-sign pairs do not cancel
    D2 = np.vstack([D, -D])
    assert np.linalg.norm(D2.mean(0)) < 1e-10  # antisymmetric cancels
    # trap-2: cancel ratio definition
    per = np.linalg.norm(D, axis=1).mean()
    ratio = np.linalg.norm(mu) / per
    assert ratio > 0
    # trap-3: materials + anchor
    for mdl in ('qwen', 'gemma'):
        z = np.load(os.path.join(P31_RES, f'states_{mdl}.npz'))
        dim = P19.LAYERS_BY_MODEL[mdl] and z['H_r'].shape[1]
        assert z['H_r'].shape[0] == 1248 and z['H_r'].shape == \
            z['H_d'].shape
        U_fr, _ = P19.source_subspaces(mdl, P19.LAYERS_BY_MODEL[mdl] - 1)
        U_rc = pca3(z['H_d'].astype(np.float64)
                    - z['H_r'].astype(np.float64))
        for k in range(3):
            assert abs_cos(U_rc[k], U_fr[k]) >= 1.0 - ANCHOR_TOL, (mdl, k)
        # trap-4: ks/kd row reconstruction determinism
        pairs = M314.build_pairs(M314.build_entities())
        ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
        ks = np.array([ks_idx[p['ks']] for p in pairs])
        kd = np.array([ks_idx[p['kd']] for p in pairs])
        assert len(ks) == 1248
        assert set(np.unique(ks)) <= {0, 1, 2}
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    U_fr, _ = P19.source_subspaces(model, nl - 1)
    z = np.load(os.path.join(P31_RES, f'states_{model}.npz'))
    D = z['H_d'].astype(np.float64) - z['H_r'].astype(np.float64)
    U_pca = pca3(D)

    # anchor record
    anchor_dev = max(1.0 - abs_cos(U_pca[k], U_fr[k]) for k in range(3))
    if anchor_dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={anchor_dev}')

    # row structure (P4314 deterministic)
    pairs = M314.build_pairs(M314.build_entities())
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks = np.array([ks_idx[p['ks']] for p in pairs])
    kd = np.array([ks_idx[p['kd']] for p in pairs])

    # centroid axes (P4156 mean-delta口径)
    pooled_mu = D.mean(0)
    pair_mu = {}
    for a, b in PAIRS_W:
        m = (ks == ks_idx[a]) & (kd == ks_idx[b])
        pair_mu[f'{a}->{b}'] = D[m].mean(0)
    pair_mu_cos_pca1 = {k: round(abs_cos(unit(v), U_pca[0]), 4)
                        for k, v in pair_mu.items()}
    pair_mu_cross = {}
    keys = list(pair_mu)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            pair_mu_cross[f'{keys[i]}|{keys[j]}'] = round(
                float(np.dot(unit(pair_mu[keys[i]]),
                             unit(pair_mu[keys[j]]))), 4)

    cos_main = abs_cos(unit(pooled_mu), U_pca[0])
    # energy share of pooled_mu inside PCA3 subspace
    mu_u = unit(pooled_mu)
    e_share = float(((U_pca @ mu_u) ** 2).sum())
    # cancel ratio: |pooled| vs mean per-sentence |delta|
    per_norm = float(np.linalg.norm(D, axis=1).mean())
    cancel = float(np.linalg.norm(pooled_mu)) / per_norm
    # PCA1 variance share
    sv = np.linalg.svd(D, compute_uv=False)
    pca1_share = float(sv[0] ** 2 / (sv ** 2).sum())

    degen = cancel < CANCEL_DEGEN
    if degen:
        verdict = 'CENTROID_DOMINATED'
    elif cos_main >= G_ALIGN:
        verdict = 'CENTROID_IS_PAIR_AXIS'
    elif cos_main < G_SEP:
        verdict = 'CENTROID_PAIR_SEPARATE'
    else:
        verdict = 'CENTROID_PAIR_PARTIAL'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G_ALIGN=G_ALIGN, G_SEP=G_SEP,
                         CANCEL_DEGEN=CANCEL_DEGEN,
                         anchor_dev=float(anchor_dev),
                         cos_pca1_pooled=round(cos_main, 4),
                         energy_share_pca3=round(e_share, 4),
                         cancel_ratio=round(cancel, 4),
                         degen=bool(degen),
                         pca1_var_share=round(pca1_share, 4),
                         pair_mu_cos_pca1=pair_mu_cos_pca1,
                         pair_mu_cross=pair_mu_cross,
                         pooled_mu_norm=round(
                             float(np.linalg.norm(pooled_mu)), 2),
                         per_pair_mean_norm=round(per_norm, 2)))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd,
                        pooled_mu=pooled_mu.astype(np.float32),
                        **{f'pair_mu_{k}': v.astype(np.float32)
                           for k, v in pair_mu.items()})
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} cos(pca1,pooled)={cos_main:.4f} '
        f'cancel={cancel:.4f} e_share={e_share:.4f} '
        f'pca1_share={pca1_share:.4f}')
    log(f'pair_mu cos: {pair_mu_cos_pca1}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
