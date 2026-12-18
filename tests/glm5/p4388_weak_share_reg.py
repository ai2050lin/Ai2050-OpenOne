# P4388 — WEAK ATTRACTOR SHARE REGRESSION（预测③，零 GPU）
# PREREG v1 冻结 2026-12-16 23:32
# 弱吸引子份额（qwen ax2±/gemma ax0+）vs 句分布特征（c_base/bmargin/ks）回归。
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4388_weak_share_reg')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P80_RES = os.path.join(HERE, 'result', 'p4380_pure_endpoint')

G_RHO = 0.20
G_GAP = 0.25
G_P = 0.05
N_PERM = 2000
N_BOOT = 2000
SEED = 4388
PUR_TOL = 5e-4
WEAK_ARMS = {'qwen': [('ax2+_g8', 2, 1), ('ax2-_g8', 2, 0)],
             'gemma': [('ax0+_g8', 0, 0)]}  # (tag, axis_idx, endpoint_cls)
T0 = time.time()

PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4388_PREREG_v1.md'), 'rb').read()).hexdigest()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def spearman(x, y):
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if d <= 0:
        return float('nan')
    return float((rx * ry).sum() / d)


def selftest():
    assert G_RHO == 0.20 and G_GAP == 0.25 and SEED == 4388
    # trap-1: spearman hand value
    assert abs(spearman([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-12
    # trap-2: per-ks gap hand value
    y = np.array([1, 0, 1, 1, 0, 0])
    ks = np.array([0, 0, 1, 1, 2, 2])
    rates = [float(y[ks == g].mean()) for g in (0, 1, 2)]
    # hand: g0=[1,0]->0.5, g1=[1,1]->1.0, g2=[0,0]->0.0 => gap 1.0
    assert abs(max(rates) - min(rates) - 1.0) < 1e-12
    # trap-3: WEAK_ARMS endpoint refs match P4380 frozen endpoint 表
    r = {'qwen': {'ax2_+': 1, 'ax2_-': 0}, 'gemma': {'ax0_+': 0}}
    for mdl, arms in WEAK_ARMS.items():
        for tag, ax, ep in arms:
            key = f'ax{ax}_{tag[3]}'  # sign at tag position 3
            assert r[mdl][key] == ep, (mdl, key)
    # trap-4: y binary from am==endpoint
    am = np.array([1, 0, 1])
    assert ((am == 1).astype(int) == np.array([1, 0, 1])).all()
    log('selftest PASS')


def parse_key(k):
    a, b = k.split('_')
    return (int(a[2:]), b)


def entity_tab(rows):
    """Descriptive per-entity endpoint rate table (exploratory)."""
    v = np.array(rows['valid']) == 1
    y = np.array(rows['y'])
    ent = np.array(rows['ent'])
    out = {}
    for e in sorted(set(ent.tolist())):
        m = v & (ent == e)
        if m.sum() >= 8:
            out[e] = round(float(y[m].mean()), 4)
    return out


def logistic_tab(rows, rng):
    """Secondary logistic: y ~ c_base + bmargin + ks dummies (IRLS)."""
    v = np.array(rows['valid']) == 1
    y = np.array(rows['y'])[v].astype(np.float64)
    cb = np.array(rows['c_base'])[v]
    bm = np.array(rows['bmargin'])[v]
    ks = np.array(rows['ks'])[v]
    cb = (cb - cb.mean()) / (cb.std() + 1e-12)
    bm = (bm - bm.mean()) / (bm.std() + 1e-12)
    d1 = (ks == 1).astype(np.float64)
    d2 = (ks == 2).astype(np.float64)
    X = np.stack([np.ones_like(cb), cb, bm, d1, d2], axis=1)
    names = ['const', 'c_base', 'bmargin', 'ks1', 'ks2']
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = X @ beta
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        Wd = np.clip(mu * (1 - mu), 1e-9, None)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * Wd[:, None])
        try:
            step = np.linalg.solve(hess + 1e-8 * np.eye(hess.shape[0]),
                                   grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    # permutation p for standardized c_base / bmargin coefficients
    pvals = {}
    for fi, feat in ((1, 'c_base'), (2, 'bmargin')):
        obs = beta[fi]
        cnt = 0
        xf = X[:, fi].copy()
        for _ in range(N_PERM):
            X[:, fi] = xf[rng.permutation(len(xf))]
            b2 = np.zeros(X.shape[1])
            for _ in range(30):
                eta = X @ b2
                mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
                Wd = np.clip(mu * (1 - mu), 1e-9, None)
                try:
                    b2 = b2 + np.linalg.solve(
                        X.T @ (X * Wd[:, None]) + 1e-8 * np.eye(X.shape[1]),
                        X.T @ (y - mu))
                except np.linalg.LinAlgError:
                    break
                if np.linalg.norm(X.T @ (y - mu)) < 1e-8:
                    break
            if abs(b2[fi]) >= abs(obs):
                cnt += 1
        X[:, fi] = xf
        pvals[feat] = dict(coef=round(float(obs), 4),
                           p=round(cnt / N_PERM, 4))
    return dict(names=names, beta=[round(float(b), 4) for b in beta],
                coef_p=pvals, n=int(v.sum()))


def main(model):
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    nl = P19.LAYERS_BY_MODEL[model]
    U_src, _ = P19.source_subspaces(model, nl - 1)
    z80 = np.load(os.path.join(P80_RES, f'raw_{model}.npz'))
    r80 = json.load(open(os.path.join(
        P80_RES, f'report_{model}.json'), encoding='utf-8'))
    # entity per row (seed_rows replication)
    ents = P19.new_entities()
    ent_row = [ents[i % 26][2] for i in range(156)]

    valid = {}
    bmar = {}
    Hr_all = {}
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        valid[si] = np.argmax(base, axis=1) == ks
        others = np.array([[base[i, j] for j in range(3) if j != ks[i]]
                           for i in range(156)])
        bmar[si] = base[np.arange(156), ks] - others.max(axis=1)
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr_all[si] = z['Hr'].astype(np.float64)

    per_arm = {}
    arm_store = {}
    anchors = {}
    for tag, ax, ep in WEAK_ARMS[model]:
        axi = f'ax{ax}_{tag[3]}'  # P4380 purity key: ax<idx>_<sign>
        rows = {k: [] for k in ('y', 'c_base', 'bmargin', 'ks', 'ent',
                                'valid', 'step')}
        a1_dev = 0.0
        shares = []
        steps_tab = []
        for si in range(1, 5):
            am = z80[f'{si}:{tag}_am'].astype(np.int64)
            hist = z80[f'{si}:{tag}_hist'].astype(np.int64)
            y = (am == ep).astype(int)
            v = valid[si]
            # A2 hist integrity (PREREG v1.1: valid-row caliber)
            assert hist.sum() == int(v.sum()) and (hist == np.bincount(
                am[v], minlength=3)).all(), (tag, si)
            cb = Hr_all[si] @ U_src[ax]
            for i in range(156):
                rows['y'].append(int(y[i]))
                rows['c_base'].append(float(cb[i]))
                rows['bmargin'].append(float(bmar[si][i]))
                rows['ks'].append(int(ks[i]))
                rows['ent'].append(ent_row[i])
                rows['valid'].append(int(v[i]))
                rows['step'].append(si)
            # A1 caliber = P4380 frozen: per-step MAJORITY share mean
            # (majority may drift across steps; P4383 [动,动,家,家])
            h = np.bincount(am[v], minlength=3)
            shares.append(float(h.max() / int(v.sum())))
            steps_tab.append(dict(
                step=si, n=int(v.sum()),
                share=round(float(y[v].mean()), 4),
                cbase_med=round(float(np.median(cb[v])), 1),
                bmargin_med=round(float(np.median(bmar[si][v])), 3)))
        a1_dev = abs(float(np.mean(shares)) - r80['gate']['purity'][axi])
        assert a1_dev <= PUR_TOL, (tag, a1_dev, shares)
        anchors[f'A1_{tag}_purdev'] = round(a1_dev, 6)

        v = np.array(rows['valid']) == 1
        y = np.array(rows['y'])
        gates = {}
        for feat, name in (('c_base', 'G-CBASE'), ('bmargin', 'G-BMARGIN')):
            x = np.array(rows[feat])[v]
            yy = y[v]
            rho = spearman(x, yy)
            null = np.array([spearman(x[rng.permutation(len(x))], yy)
                             for _ in range(N_PERM)])
            p = float((np.abs(null) >= abs(rho)).mean())
            idx = np.arange(len(x))
            bs = [spearman(x[s], yy[s]) for s in
                  (rng.choice(idx, len(idx)) for _ in range(N_BOOT))]
            bs = [b for b in bs if not np.isnan(b)]
            gates[name] = dict(
                rho=round(rho, 4), p=round(p, 4), n=int(v.sum()),
                ci=[round(float(np.quantile(bs, 0.025)), 4),
                    round(float(np.quantile(bs, 0.975)), 4)],
                pass_=bool(abs(rho) >= G_RHO and p < G_P))
        # G-KS
        ksv = np.array(rows['ks'])[v]
        rates = {int(g): float(y[v][ksv == g].mean())
                 for g in sorted(set(ksv.tolist()))}
        gap = max(rates.values()) - min(rates.values())
        nullg = []
        for _ in range(N_PERM):
            kp = ksv[rng.permutation(len(ksv))]
            rr = [float(y[v][kp == g].mean()) for g in rates]
            nullg.append(max(rr) - min(rr))
        pg = float((np.array(nullg) >= gap).mean())
        gates['G-KS'] = dict(
            rates={k: round(val, 4) for k, val in rates.items()},
            gap=round(gap, 4), p=round(pg, 4),
            pass_=bool(gap >= G_GAP and pg < G_P))
        passed = sorted(k for k, g in gates.items() if g['pass_'])
        verdict = ('WEAKATTR_SHARE_STRUCTURED[' + ','.join(passed) + ']'
                   if passed else 'WEAKATTR_SHARE_UNRESOLVED')
        per_arm[tag] = dict(
            verdict=verdict, gates=gates, steps_table=steps_tab,
            axis=ax, endpoint=ep,
            entity_table=entity_tab(rows), logistic=logistic_tab(rows, rng))
        arm_store[tag] = rows
        log(f'{tag}: {verdict} ' + json.dumps(
            {k: g for k, g in gates.items()}, default=str))

    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'), prereg_sha=PREREG_SHA,
        ks=ks, ent_row=np.array(ent_row),
        **{f'{tag}_{k}': np.array(armrows[k])
           for (tag, armrows) in arm_store.items() for k in armrows})
    report = dict(
        prereg_sha=PREREG_SHA, model=model,
        arms=per_arm, anchors=anchors,
        gate_constants=dict(G_RHO=G_RHO, G_GAP=G_GAP, G_P=G_P,
                            N_PERM=N_PERM, N_BOOT=N_BOOT, SEED=SEED))
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    overall = ('WEAKATTR_SHARE_STRUCTURED'
               if any('STRUCTURED' in a['verdict'] for a in per_arm.values())
               else 'WEAKATTR_SHARE_UNRESOLVED')
    report['verdict'] = overall
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {overall}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        mdl = a.model
        raw40 = np.load(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert raw40['ks'].shape == (156,)
        z80 = np.load(os.path.join(P80_RES, f'raw_{mdl}.npz'))
        am = z80['1:ax2+_g8_am' if mdl == 'qwen' else '1:ax0+_g8_am']
        assert am.shape == (156,)
        print('SMOKE PASS')
    else:
        main(a.model)
