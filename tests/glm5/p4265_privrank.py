# -*- coding: utf-8 -*-
"""P4265: T-line template-private discriminative subspace rank spectrum
(zero GPU). Main line (b) step 1: after P4263 D6 showed template-private
info survives pooled-w removal, quantify its rank structure and design
the low-rank reset protocol.

Pipeline verbatim P4263 (P84 material, folds arange(f,216,5), y_perms
seed 4256, P4111.ridge_dual_cv/w fixed lam). Bases per layer:
  D_t (12xd per-class ISA-BASE diffs under template t)
  C = mean_t D_t (shared field); R_t = D_t - C (private fields)
  B_sh = SVD Vt of C; B_pr = SVD Vt of stack(R_t); B_ridge = pooled w.
Arms: ridge-w (anchor), sh k=1..6, pr k=1..12, sh1+pr k=1..12.
Metrics per arm: pooled acc+z, per-template internal acc+z, transfer 6.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4111_t15xmodel as P111                            # noqa: E402
import p4108_gcarr as P8108                               # noqa: E402
import p4084_qwrite as P84                                # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4265_privrank')
SEED = 4265
N_PERM_INT = 50
KS_SH = tuple(range(1, 7))
KS_PR = tuple(range(1, 13))
T0 = time.time()


def log(m):
    print(f'[{time.time() - T0:5.0f}s] {m}', flush=True)


MODELS = [
    ('glm9', 'p4020_cone_src/states_all_layers.npy', (26, 32, 38)),
    ('qwen14', 'p4023_xmodel_frame/states_qwen14.npy', (26, 32, 38)),
    ('gemma4', 'p4023_xmodel_frame/states_gemma4.npy', (24, 29, 33)),
]


def load_rows():
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    cond = np.where(P8108.cond_from_keys(keys), 1.0, -1.0)
    tpl = np.array([int(k[1]) for k in keys])
    # NOTE: key field |2 is condition-asymmetric (ISA=gold parent,
    # BASE=fine class) — fine class must come from e2c
    cls = np.array([e2c[k.split('|')[1]] for k in keys])
    isa = np.array([k.split('|')[0].endswith('ISA') for k in keys])
    for k in keys:
        e = k.split('|')[1]
        if k.split('|')[0].endswith('ISA'):
            assert k.split('|')[2] == c2g[e], f'key field {k}'
        else:
            assert k.split('|')[2] == e2c[e], f'key field {k}'
    n = len(keys)
    # trap-D structure: per template per class ISA/BASE counts equal
    for t in (1, 2, 3):
        for c in classes:
            ni = int(((tpl == t) & (cls == c) & isa).sum())
            nb = int(((tpl == t) & (cls == c) & ~isa).sum())
            assert ni == nb and ni >= 1, f'trap-D {t}/{c} {ni}/{nb}'
    return keys, cond, tpl, cls, isa, classes, n


def ortho_rows(Q):
    """Orthonormal basis of the row space of Q (rows may be
    non-orthogonal, e.g. sh1 + pr dirs from different SVDs)."""
    s = np.linalg.svd(Q, compute_uv=True)[1]
    rank = int((s > 1e-10 * max(s[0], 1e-30)).sum())
    Vt = np.linalg.svd(Q, full_matrices=False)[2]
    return Vt[:rank]


def remove_topk(X, V, k):
    """Project out top-k rows of V (unit rows)."""
    if k <= 0:
        return X
    Q = V[:k]
    return X - (X @ Q.T) @ Q


def internal_metrics(Xa, y_t, rows_t, rng):
    folds_t = [np.arange(f, len(rows_t), P111.N_FOLD)
               for f in range(P111.N_FOLD)]
    perms = [rng.permutation(y_t) for _ in range(N_PERM_INT)]
    accs = P111.ridge_dual_cv(Xa[rows_t], [y_t] + perms, folds_t)
    a = float(accs[0])
    mu = float(np.mean(accs[1:]))
    sd = float(np.std(accs[1:])) + 1e-12
    return dict(acc=round(a, 4), null_mu=round(mu, 4),
                null_sd=round(sd, 4), z=round((a - mu) / sd, 3))


def transfer_matrix(Xa, y, tpl):
    out = {}
    for t in (1, 2, 3):
        tr = np.where(tpl == t)[0]
        w = P111.ridge_dual_w(Xa[tr], y[tr])
        for u in (1, 2, 3):
            if u == t:
                continue
            te = np.where(tpl == u)[0]
            pred = np.sign(Xa[te] @ w)
            out[f'{t}->{u}'] = round(float((pred == y[te]).mean()), 4)
    return out


def spectrum(M):
    s = np.linalg.svd(M, compute_uv=False)
    lam = s ** 2
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    cum = np.cumsum(lam) / lam.sum()
    return dict(sv=[round(float(x), 2) for x in s[:12]],
               participation_ratio=round(pr, 4),
               cum_energy=[round(float(x), 4) for x in cum[:12]])


def run_model(mk, rel, layers, keys_data):
    keys, cond, tpl, cls, isa, classes, n = keys_data
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result', rel),
                 mmap_mode='r')
    rng_pool = np.random.default_rng(4256)
    y_perms = [rng_pool.permutation(cond) for _ in range(50)]
    folds = [np.arange(f, n, P111.N_FOLD) for f in range(P111.N_FOLD)]
    rows_t = {t: np.where(tpl == t)[0] for t in (1, 2, 3)}
    y_t = {t: cond[rows_t[t]] for t in (1, 2, 3)}
    rng_int = np.random.default_rng(SEED + {'glm9': 1, 'qwen14': 2,
                                            'gemma4': 3}[mk])
    rep = {'layers': {}}
    for L in layers:
        X = np.asarray(st[L], dtype=np.float64)
        # bases
        D = []
        for t in (1, 2, 3):
            Dt = np.zeros((len(classes), X.shape[1]))
            for ci, c in enumerate(classes):
                ri = np.where((tpl == t) & (cls == c) & isa)[0]
                rb = np.where((tpl == t) & (cls == c) & ~isa)[0]
                Dt[ci] = X[ri].mean(axis=0) - X[rb].mean(axis=0)
            D.append(Dt)
        C = np.mean(D, axis=0)
        Rst = np.vstack([D[t] - C for t in range(3)])
        # trap-B: private fields template-centered
        assert np.abs(Rst.reshape(3, len(classes), -1).mean(axis=0)
                      ).max() < 1e-8, 'trap-B template centering'
        _, _, Vsh = np.linalg.svd(C, full_matrices=False)
        _, _, Vpr = np.linalg.svd(Rst, full_matrices=False)
        w = P111.ridge_dual_w(X, cond)
        wv = w / (np.linalg.norm(w) + 1e-12)
        wv = wv / np.linalg.norm(wv)   # two-pass: L33 gemma state norms
        # ~6.7e4 amplify single-pass residual to 1.3e-6 (trap-C marginal)
        spec = dict(shared=spectrum(C), private=spectrum(Rst))
        arms = {}
        arm_specs = [('ridge1', wv[None, :], 1)]
        arm_specs += [(f'sh{k}', Vsh, k) for k in KS_SH]
        arm_specs += [(f'pr{k}', Vpr, k) for k in KS_PR]
        # s1p: span of {sh1, pr1..k}, orthonormalized (rows from two
        # different SVDs are not mutually orthogonal — raw stack would
        # make the removal operator non-idempotent)
        arm_specs += [(f's1p{k}',
                       ortho_rows(np.vstack([Vsh[:1], Vpr[:k]])),
                       None) for k in KS_PR]
        for an, V, k in arm_specs:
            kk = V.shape[0] if k is None else k
            Xa = remove_topk(X, V, kk)
            assert np.abs(Xa @ V[:kk].T).max() < 1e-6, f'trap-C {an}'
            accs = P111.ridge_dual_cv(Xa, [cond] + y_perms, folds)
            a = float(accs[0])
            mu = float(np.mean(accs[1:]))
            sd = float(np.std(accs[1:])) + 1e-12
            internals = {f'T{t}': internal_metrics(
                Xa, y_t[t], rows_t[t], rng_int) for t in (1, 2, 3)}
            arms[an] = dict(
                k=k, pooled=dict(acc=round(a, 4), null_mu=round(mu, 4),
                                 null_sd=round(sd, 4),
                                 z=round((a - mu) / sd, 3)),
                internal=internals, transfer=transfer_matrix(Xa, cond,
                                                             tpl))
            del Xa
        rep['layers'][str(L)] = dict(spec=spec, arms=arms)
        log(f'{mk} L{L}: sh1 pooled={arms["sh1"]["pooled"]["acc"]} '
            f'pr12_intT1={arms["pr12"]["internal"]["T1"]["acc"]} '
            f's1p4_intT1={arms["s1p4"]["internal"]["T1"]["acc"]}')
        del X
    return rep


def run_main():
    os.makedirs(RES, exist_ok=True)
    keys_data = load_rows()
    prev = json.load(open(os.path.join(
        ROOT, 'tests', 'glm5', 'result', 'p4256_t15_strip',
        'report_main.json'), encoding='utf-8'))
    prev3 = json.load(open(os.path.join(
        ROOT, 'tests', 'glm5', 'result', 'p4263_belowchance',
        'report_main.json'), encoding='utf-8'))
    report_raw = {'meta': {'phase': 4265, 'seed': SEED}, 'models': {}}
    for mk, rel, layers in MODELS:
        report_raw['models'][mk] = run_model(mk, rel, layers, keys_data)
    # raw dump BEFORE anchors (P4239 lesson: anchor block crashed twice
    # in prior runs — never lose 27 min of CV compute again)
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report_raw, f, ensure_ascii=False, indent=1)
    log('raw saved (pre-anchor)')
    # G-R0 anchor: need k=0 pooled acc; recompute directly (cheap)
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              MODELS[2][1]), mmap_mode='r')
    keys, cond, tpl, cls, isa, classes, n = keys_data
    rng_pool = np.random.default_rng(4256)
    y_perms = [rng_pool.permutation(cond) for _ in range(50)]
    folds = [np.arange(f, n, P111.N_FOLD) for f in range(P111.N_FOLD)]
    anchors = {}
    g_r0 = True
    for L in MODELS[2][2]:
        X = np.asarray(st[L], dtype=np.float64)
        a0 = float(P111.ridge_dual_cv(X, [cond], folds)[0])
        pr3 = prev['gemma4']['G_R1']['layers'][str(L)]
        dev0 = abs(a0 - pr3['acc_before'])
        wv = P111.ridge_dual_w(X, cond)
        wv = wv / (np.linalg.norm(wv) + 1e-12)
        wv = wv / np.linalg.norm(wv)   # two-pass, same reason
        Xp = X - np.outer(X @ wv, wv)
        a1 = float(P111.ridge_dual_cv(Xp, [cond], folds)[0])
        dev1 = abs(a1 - pr3['acc_after'])
        ok = dev0 < 1e-3 and dev1 < 1e-3
        g_r0 = g_r0 and ok
        anchors[str(L)] = dict(k0_acc=round(a0, 4),
                               dev_before=round(dev0, 4),
                               ridge_acc=round(a1, 4),
                               dev_after=round(dev1, 4), ok=bool(ok))
        log(f'G-R0 L{L}: k0={a0:.4f} (dev {dev0:.4f}) '
            f'ridge={a1:.4f} (dev {dev1:.4f}) -> {ok}')
    report_raw['G_R0'] = dict(ok=bool(g_r0), detail=anchors)

    # ---- raw dump BEFORE verdict
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report_raw, f, ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- G-P1 (gemma primary): sh1+pr scan internal z
    def gp1(mk):
        res = {}
        for L in MODELS[[m[0] for m in MODELS].index(mk)][2]:
            arms = report_raw['models'][mk]['layers'][str(L)]['arms']
            z4 = [arms[f's1p{k}']['internal'][f'T{t}']['z']
                  for k in (4,) for t in (1, 2, 3)]
            z12 = [arms['s1p12']['internal'][f'T{t}']['z']
                   for t in (1, 2, 3)]
            res[str(L)] = dict(z_at_k4=[round(z, 2) for z in z4],
                               z_at_k12=[round(z, 2) for z in z12])
        low = all(all(z < 2 for z in v['z_at_k4'])
                  for v in res.values())
        diff = all(sum(1 for z in v['z_at_k12'] if z >= 2) >= 2
                   for v in res.values())
        return ('LOW_RANK' if low else 'DIFFUSE' if diff else 'MIXED',
                res)

    v_g, det_g = gp1('gemma4')
    v_glm, det_l = gp1('glm9')
    v_q, det_q = gp1('qwen14')
    verdict = f'PRIVATE_{v_g}_CARRIER' if v_g == 'LOW_RANK' else \
        f'PRIVATE_{v_g}' if v_g != 'MIXED' else 'PRIVATE_RANK_MIXED'
    gates = dict(G_R0=bool(g_r0), G_P1_gemma=v_g, G_P2_glm=v_glm,
                 G_P2_qwen=v_q)
    log(f'G-P1 gemma={v_g} glm={v_glm} qwen={v_q} G-R0={g_r0}')
    log('VERDICT: ' + verdict)
    rep = dict(meta=report_raw['meta'], gates=gates, verdict=verdict,
               detail=dict(gemma=det_g, glm=det_l, qwen=det_q))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('main done')


def run_selftest():
    rng = np.random.default_rng(SEED)
    # trap-A: planted direction + removal reduces acc (P4263 style)
    n, d = 60, 40
    y = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    X = rng.standard_normal((n, d)) * 0.5
    X[:, 7] += y * 2.0
    w = P111.ridge_dual_w(X, y)
    wv = w / np.linalg.norm(w)
    Xp = X - np.outer(X @ wv, wv)
    assert float(np.linalg.norm(Xp @ wv)) < 1e-8, 'trap-C removal'
    folds = [np.arange(f, n, 5) for f in range(5)]
    a0 = P111.ridge_dual_cv(X, [y], folds)[0]
    a1 = P111.ridge_dual_cv(Xp, [y], folds)[0]
    assert a0 > 0.8 and a1 < a0, f'trap-A {a0}->{a1}'
    print(f'trap-A/C planted+removal PASS ({a0:.2f}->{a1:.2f})')
    # trap-B: template centering of private fields
    D = rng.standard_normal((3, 5, 8))
    C = D.mean(axis=0)
    R = D - C
    assert np.abs(R.mean(axis=0)).max() < 1e-10, 'trap-B centering'
    # removal of all rows of Vpr kills projections
    Rst = R.reshape(15, 8)
    _, _, V = np.linalg.svd(Rst, full_matrices=False)
    Xr = Rst - (Rst @ V.T) @ V
    assert np.abs(Xr).max() < 1e-8, 'trap-B full-rank removal'
    print('trap-B template centering + full-rank removal PASS')
    # trap-D: key structure counts
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    tpl = np.array([int(k[1]) for k in keys])
    cls = np.array([e2c[k.split('|')[1]] for k in keys])
    isa = np.array([k.split('|')[0].endswith('ISA') for k in keys])
    for t in (1, 2, 3):
        for c in classes:
            ni = int(((tpl == t) & (cls == c) & isa).sum())
            nb = int(((tpl == t) & (cls == c) & ~isa).sum())
            assert ni == nb and ni >= 1, f'trap-D {t}/{c} {ni}/{nb}'
    assert len(keys) == 216
    print('trap-D key structure PASS (216 rows, 12 classes x 3 tpl)')
    # trap-E: internal folds cover 72 rows exclusively
    rows_t = np.where(tpl == 1)[0]
    assert len(rows_t) == 72
    folds_t = [np.arange(f, 72, 5) for f in range(5)]
    cov = np.concatenate(folds_t)
    assert len(cov) == 72 and len(set(cov.tolist())) == 72
    print('trap-E internal folds PASS')
    print('selftest OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='selftest',
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
