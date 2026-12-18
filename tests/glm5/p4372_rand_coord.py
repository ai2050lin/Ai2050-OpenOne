# P4372 — rand 塌缩类坐标决策规则检验（PREREG v1, 2026-12-16 22:34 冻结）
# 零 GPU：P4370 raw + P4338 states + P4314 pair_mu + P4369 轴锚。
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

RES = os.path.join(HERE, 'result', 'p4372_rand_coord')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P70_RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P69_RES = os.path.join(HERE, 'result', 'p4369_interf_paircomp')
P31_RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4372_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

N_RAND = 8
C_DOSE = 8.0
D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
G_AX = 0.6
G_COORD = 0.10
CLS_WORDS = ['水果', '动物', '家电']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def abs_cos(a, b):
    return abs(float(np.dot(unit(a), unit(b))))


def selftest():
    assert N_RAND == 8 and C_DOSE == 8.0 and G_AX == 0.6
    assert G_COORD == 0.10
    rng = np.random.default_rng(12)
    # trap-1: separable prototype algebra
    U = np.linalg.qr(rng.standard_normal((6, 2)))[0].T
    p = np.array([[3.0, 0.0], [-3.0, 0.0]]) @ U  # two class positions
    x = np.array([[1.0, 0.0], [-2.0, 0.0]]) @ U
    pred = np.argmax(x @ p.T, axis=1)
    assert list(pred) == [0, 1]
    # trap-2: direction reconstruction determinism (P4370 isomorphic)
    d = 32
    for (si, k) in ((1, 0), (3, 5)):
        r1 = np.random.default_rng(43700 + si * 100 + k)
        Q1 = P19.orthonormal_rows(r1.standard_normal((3, d)))
        r2 = np.random.default_rng(43700 + si * 100 + k)
        Q2 = P19.orthonormal_rows(r2.standard_normal((3, d)))
        assert np.abs(Q1 - Q2).max() < 1e-14
        u = Q1[0] / np.linalg.norm(Q1[0])
        assert abs(np.linalg.norm(u) - 1.0) < 1e-12
    # trap-3: pair_mu antisymmetry on frozen material (both models)
    for mdl in ('qwen', 'gemma'):
        z = np.load(os.path.join(P31_RES, f'states_{mdl}.npz'))
        D = z['H_d'].astype(np.float64) - z['H_r'].astype(np.float64)
        pairs = M314.build_pairs(M314.build_entities())
        ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
        ks = np.array([ks_idx[q['ks']] for q in pairs])
        kd = np.array([ks_idx[q['kd']] for q in pairs])
        mu_ab = D[(ks == 0) & (kd == 1)].mean(0)
        mu_ba = D[(ks == 1) & (kd == 0)].mean(0)
        assert abs_cos(mu_ab, mu_ba) > 0.9, (mdl, 'antisym')
        assert set(np.unique(ks)) == {0, 1, 2}
    log('selftest PASS')


def pair_axes(model):
    """Undirected pair axes from P4314 material (P4367 口径)."""
    z = np.load(os.path.join(P31_RES, f'states_{model}.npz'))
    D = z['H_d'].astype(np.float64) - z['H_r'].astype(np.float64)
    pairs = M314.build_pairs(M314.build_entities())
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks = np.array([ks_idx[q['ks']] for q in pairs])
    kd = np.array([ks_idx[q['kd']] for q in pairs])
    axes = {}
    for a in range(3):
        for b in range(a + 1, 3):
            m_ab = (ks == a) & (kd == b)
            m_ba = (ks == b) & (kd == a)
            mu = D[m_ab].mean(0) - D[m_ba].mean(0)
            axes[f'{a}{b}'] = unit(mu)
    return axes  # keys '01','02','12'


def predict(x, protos, mode):
    if mode == 'proj':
        return np.argmax(x @ protos.T, axis=1)
    dist = ((x[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    return np.argmin(dist, axis=1)


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw70 = np.load(os.path.join(P70_RES, f'raw_{model}.npz'))
    ks = raw70['ks'].astype(np.int64)
    kd = raw70['kd'].astype(np.int64)
    paxes = pair_axes(model)

    # prototypes from step0 baseline coords (PREREG §3)
    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    b0 = z0['Hr'].astype(np.float64) @ U_src.T
    protos = np.stack([b0[ks == c].mean(0) for c in range(3)])

    # per-step baselines + direction coordinates
    x_rand = {}   # (si, k) -> x matrix
    am_rand = {}  # (si, k) -> am
    valid_all = {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        b = Hr @ U_src.T
        base = np.load(os.path.join(
            HERE, 'result', 'p4342_margin_decomp',
            f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        valid_all[si] = valid
        for k in range(N_RAND):
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(
                rng.standard_normal((3, Hr.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            s = (C_DOSE * D0MED_REF[model]) * (u @ U_src.T)
            x_rand[(si, k)] = b + s[None, :]
            am_rand[(si, k)] = raw70[f'{si}:r{k}_am'].astype(np.int64)

    # validity anchor: P4369 axis arms (x coords = b + c·lam²·proj_j e_j)
    p69 = np.load(os.path.join(P69_RES, f'raw_{model}.npz'))
    p40 = np.load(os.path.join(
        HERE, 'result', 'p4340_src_dm', f'raw_{model}.npz'))
    lam_all = {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        z0s = np.load(os.path.join(
            P38_RES, f'states_{model}_step0.npz'))
        D0 = z0s['Hd'].astype(np.float64) - z0s['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        lam_all[si] = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
    ax_acc = {}
    for mode in ('proj', 'near'):
        num, den = 0.0, 0
        for si in range(1, 5):
            z = np.load(os.path.join(
                P38_RES, f'states_{model}_step{si}.npz'))
            b = z['Hr'].astype(np.float64) @ U_src.T
            proj = (z['Hd'].astype(np.float64)
                    - z['Hr'].astype(np.float64)) @ U_src.T
            lam = lam_all[si]
            valid = valid_all[si]
            for j in range(3):
                am = p69[f'{si}:ax{j}_c4_am'].astype(np.int64)
                shift = np.zeros_like(b)
                shift[:, j] = 4.0 * lam ** 2 * proj[:, j]
                x = b + shift
                pred = predict(x, protos, mode)
                num += float((pred == am)[valid].sum())
                den += int(valid.sum())
        ax_acc[mode] = num / den
    rule_ok = max(ax_acc.values()) >= G_AX
    if not rule_ok:
        verdict = 'RULE_INVALID'
        best_mode = max(ax_acc, key=ax_acc.get)
    else:
        best_mode = max(ax_acc, key=ax_acc.get)
        num, den = 0.0, 0
        per_dir = []
        for si in range(1, 5):
            for k in range(N_RAND):
                pred = predict(x_rand[(si, k)], protos, best_mode)
                am = am_rand[(si, k)]
                valid = valid_all[si]
                num += float((pred == am)[valid].sum())
                den += int(valid.sum())
                per_dir.append(round(
                    float((pred == am)[valid].mean()), 4))
        acc = num / den
        # majority baseline over pooled rand am within valid
        all_am = np.concatenate([am_rand[(si, k)][valid_all[si]]
                                 for si in range(1, 5)
                                 for k in range(N_RAND)])
        hist = np.bincount(all_am, minlength=3)
        base_acc = float(hist.max()) / hist.sum()
        verdict = ('COORD_PREDICTS' if acc >= base_acc + G_COORD
                   else 'COORD_FAILS')
        report = dict(
            prereg_sha=PREREG_SHA, model=model, verdict=verdict,
            gate=dict(
                rule_mode=best_mode, ax_anchor_acc={
                    m: round(v, 4) for m, v in ax_acc.items()},
                coord_acc=round(float(acc), 4),
                baseline_majority=round(base_acc, 4),
                margin=round(float(acc - base_acc), 4),
                per_dir_acc=per_dir,
                hist_pool=[int(v) for v in hist]),
            protos=[[round(float(v), 4) for v in p] for p in protos])
        json.dump(report, open(os.path.join(
            RES, f'report_{model}.json'), 'w', encoding='utf-8'),
            ensure_ascii=False, indent=1)
        log(f'{model} mode={best_mode} ax_anchor='
            f'{max(ax_acc.values()):.4f} coord_acc={acc:.4f} '
            f'baseline={base_acc:.4f} -> {verdict}')
        return
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        gate=dict(rule_mode=best_mode,
                  ax_anchor_acc={m: round(v, 4)
                                 for m, v in ax_acc.items()}))
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'{model} ax_anchor={max(ax_acc.values()):.4f} -> {verdict}')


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
