# P4376 — λ² 剂量域「协同」范数分层检验（PREREG v1, 2026-12-16 22:47 冻结）
# 零 GPU：P4371 raw（ax/full c1, λ² 标度）按 full 扰动范数四分位分层。
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4376_syn_norm_strat')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P71_RES = os.path.join(HERE, 'result', 'p4371_dose_synth_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4376_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

G_DIR = 0.15
G_NORM_DROP = 0.15
G_NORM_LO = 0.05
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    assert G_DIR == 0.15 and G_NORM_DROP == 0.15 and G_NORM_LO == 0.05
    # trap-1: quartile banding covers all rows, deterministic
    rng = np.random.default_rng(16)
    x = rng.uniform(0, 10, 101)
    edges = np.quantile(x, [0.25, 0.5, 0.75])
    band = np.digitize(x, edges)
    assert set(np.unique(band)) == {0, 1, 2, 3}
    assert band.shape == x.shape
    # trap-2: band monotonicity in the stratification variable
    for q in range(3):
        assert x[band == q].max() <= x[band == q + 1].max() + 1e-9
    # trap-3: pooled own-rate algebra
    am = np.array([0, 1, 1, 2])
    kd = np.array([1, 1, 2, 2])
    valid = np.array([True, True, True, False])
    assert abs(float((am == kd)[valid].mean()) - 1 / 3) < 1e-12
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    p71 = np.load(os.path.join(P71_RES, f'raw_{model}.npz'))

    n_full_all, own_rec = [], {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = z['Hd'].astype(np.float64) - Hr
        z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        proj = D @ U_src.T
        n_full = np.linalg.norm((lam ** 2)[:, None] * proj, axis=1)
        n_full_all.append(n_full)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        am_full = p71[f'{si}:full_c1_am'].astype(np.int64)
        am_ax = [p71[f'{si}:ax{j}_c1_am'].astype(np.int64)
                 for j in range(3)]
        own_rec[si] = dict(
            valid=valid,
            ok_full=(am_full == kd),
            ok_ax=[(a == kd) for a in am_ax])
    n_cat = np.concatenate(n_full_all)
    edges = np.quantile(n_cat, [0.25, 0.5, 0.75])

    layers = []
    for q in range(4):
        num_f = num_b = den = 0
        best_gap_own = {j: [0.0, 0] for j in range(3)}
        syn_event = syn_den = 0
        for si in range(1, 5):
            z = np.load(os.path.join(
                P38_RES, f'states_{model}_step{si}.npz'))
            Hr = z['Hr'].astype(np.float64)
            D = z['Hd'].astype(np.float64) - Hr
            z0 = np.load(os.path.join(
                P38_RES, f'states_{model}_step0.npz'))
            D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(
                np.float64)
            d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
            ds = np.linalg.norm(D @ U_src.T, axis=1)
            lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
            proj = D @ U_src.T
            n_full = np.linalg.norm((lam ** 2)[:, None] * proj, axis=1)
            band = np.digitize(n_full, edges)
            r = own_rec[si]
            m = r['valid'] & (band == q)
            den += int(m.sum())
            num_f += int(r['ok_full'][m].sum())
            syn_event += int((r['ok_full'] & ~r['ok_ax'][0]
                              & ~r['ok_ax'][1] & ~r['ok_ax'][2])[m].sum())
            syn_den += int(m.sum())
            for j in range(3):
                best_gap_own[j][0] += int(r['ok_ax'][j][m].sum())
                best_gap_own[j][1] += int(m.sum())
        own_f = num_f / den if den else 0.0
        own_ax = {j: (v[0] / v[1] if v[1] else 0.0)
                  for j, v in best_gap_own.items()}
        best_j = max(own_ax, key=own_ax.get)
        gap = own_f - own_ax[best_j]
        layers.append(dict(
            q=q, n=den, own_full=round(own_f, 4),
            best_single_j=best_j,
            own_best_single=round(own_ax[best_j], 4),
            gap=round(gap, 4),
            syn_event_rate=round(syn_event / syn_den if syn_den else 0.0,
                                 4)))
    gaps = [l['gap'] for l in layers]
    if all(g >= G_DIR for g in gaps):
        verdict = 'DIRECTIONAL_SYNERGY'
    elif (max(gaps) - min(gaps) >= G_NORM_DROP
          and min(gaps) < G_NORM_LO):
        verdict = 'NORM_DOMINATED'
    else:
        verdict = 'WEAK_MIXED'
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        gate=dict(
            edges=[round(float(e), 2) for e in edges],
            layers=layers, gaps=gaps,
            G_DIR=G_DIR, G_NORM_DROP=G_NORM_DROP,
            G_NORM_LO=G_NORM_LO))
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'{model} gaps={gaps} -> {verdict}')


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
