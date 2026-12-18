# P4375 — rand 逐方向预测准确率几何分解（PREREG v1, 2026-12-16 22:45 冻结）
# 零 GPU 探索性登记：P4372 per_dir_acc × 方向几何特征 Spearman。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4314_m2_subspace_race as M314  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4375_rand_geo')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P70_RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P72_RES = os.path.join(HERE, 'result', 'p4372_rand_coord')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4375_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

N_RAND = 8
G_RHO = 0.35
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def spearman(x, y):
    from scipy.stats import rankdata
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = rankdata(x) - rankdata(x).mean()
    ry = rankdata(y) - rankdata(y).mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def selftest():
    assert N_RAND == 8 and G_RHO == 0.35
    rng = np.random.default_rng(15)
    # trap-1: spearman vs known values
    x = np.arange(10, dtype=np.float64)
    assert abs(spearman(x, x) - 1.0) < 1e-12
    assert abs(spearman(x, x[::-1]) + 1.0) < 1e-12
    y = x + rng.standard_normal(10) * 1e-9
    assert spearman(x, y) > 0.99
    # trap-2: spearman ties robustness (scipy cross-check constant)
    a = np.array([1, 2, 2, 3, 4, 5, 5, 6], dtype=np.float64)
    b = np.array([2, 1, 2, 4, 3, 6, 5, 7], dtype=np.float64)
    from scipy.stats import spearmanr
    assert abs(spearman(a, b) - spearmanr(a, b).statistic) < 1e-9
    # trap-3: inplane energy identity
    U = np.linalg.qr(rng.standard_normal((8, 3)))[0].T
    u = unit(rng.standard_normal(8))
    ip = np.linalg.norm(U.T @ (U @ u))
    assert abs(ip ** 2 + np.linalg.norm(
        u - U.T @ (U @ u)) ** 2 - 1.0) < 1e-10
    log('selftest PASS')


def pair_axes(model):
    z = np.load(os.path.join(HERE, 'result', 'p4314_m2_subspace_race',
                             f'states_{model}.npz'))
    D = z['H_d'].astype(np.float64) - z['H_r'].astype(np.float64)
    pairs = M314.build_pairs(M314.build_entities())
    ks_idx = {w: i for i, w in enumerate(['水果', '动物', '家电'])}
    ks = np.array([ks_idx[q['ks']] for q in pairs])
    kd = np.array([ks_idx[q['kd']] for q in pairs])
    axes = []
    for a in range(3):
        for b in range(a + 1, 3):
            mu = (D[(ks == a) & (kd == b)].mean(0)
                  - D[(ks == b) & (kd == a)].mean(0))
            axes.append(unit(mu))
    return np.stack(axes)


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    rep72 = json.load(open(os.path.join(
        P72_RES, f'report_{model}.json'), encoding='utf-8'))
    per_dir = rep72['gate']['per_dir_acc']
    assert len(per_dir) == 32
    paxes = pair_axes(model)
    raw70 = np.load(os.path.join(P70_RES, f'raw_{model}.npz'))
    ks = raw70['ks'].astype(np.int64)

    feats = {k: [] for k in ('axproj_max', 'axproj_sum',
                             'pair_cos_max', 'u_inplane', 'dose_dir')}
    rows = []
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = z['Hd'].astype(np.float64) - Hr
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        dbar = unit((D[valid] @ U_src.T).mean(0))
        for k in range(N_RAND):
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(
                rng.standard_normal((3, Hr.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            axp = np.abs(U_src @ u)
            pc = np.abs(paxes @ u)
            f = dict(
                axproj_max=float(axp.max()),
                axproj_sum=float(axp.sum()),
                pair_cos_max=float(pc.max()),
                u_inplane=float(np.linalg.norm(U_src.T @ (U_src @ u))),
                dose_dir=float((u @ U_src.T) @ dbar))
            for kk, vv in f.items():
                feats[kk].append(vv)
            rows.append(dict(si=si, k=k, acc=per_dir[(si - 1) * N_RAND + k],
                             **{kk: round(vv, 4) for kk, vv in f.items()}))
    rho = {kk: round(spearman(feats[kk], per_dir), 4)
           for kk in feats}
    best = max(rho, key=lambda kk: abs(rho[kk]))
    verdict = ('GEO_PREDICTOR' if abs(rho[best]) >= G_RHO
               else 'NO_GEO_PREDICTOR')
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        exploratory=True,
        gate=dict(rho=rho, best_feature=best,
                  best_absrho=abs(rho[best]), G_RHO=G_RHO,
                  note='n=32 exploratory; no multiple-test correction'),
        per_dir_rows=rows)
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'{model} rho={rho} best={best}({rho[best]:+.3f}) -> {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'])
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    else:
        main(args.model)
