"""P4056 enablement probe: class separability from deep states after
axis-component removal (LOEO ridge probe, zero GPU).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
RES = ROOT / 'tests/glm5/result/p4056_probe'
SEED = 4056
LAYERS = [20, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
LAM = 1.0


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def axis_at(h, i24, e2c, classes):
    mu = h.mean(axis=0)
    hr = h - mu
    rows = []
    for c in classes:
        es = [e for e in sorted(e2c) if e2c[e] == c]
        isa = [i24[f'Q0ISA|{e}'] for e in es]
        base = [i24[f'Q0BASE|{e}'] for e in es]
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    _, _, Vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    return Vt[0].astype(np.float64)


def ridge_fit(X, Y, lam=LAM):
    """X (n,d), Y one-hot (n,k). Returns W (d,k), b (k,)."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    W = np.linalg.solve(A, X.T @ Y)
    b = Y.mean(axis=0) - X.mean(axis=0) @ W
    return W, b


def ridge_pred(X, W, b):
    return X @ W + b


def loeo_acc(X, y, ents, classes):
    """LOEO grouped CV accuracy: folds = 3 entities per class."""
    n, d = X.shape
    k = len(classes)
    Y = np.zeros((n, k))
    ci = {c: i for i, c in enumerate(classes)}
    for i, c in enumerate(y):
        Y[i, ci[c]] = 1.0
    # per-class fold assignment: each class's 3 entities to 3 folds
    pos = {}
    cnt_c = {}
    for e in ents:
        c = y[idx_map[0]] if False else None
    pos = {}
    cc = {}
    for i, e in enumerate(ents):
        c = y[i]
        cc.setdefault(c, 0)
        pos[e] = cc[c]
        cc[c] += 1
    folds = [[e for e in ents if pos[e] == f] for f in range(3)]
    correct = 0
    total = 0
    for test_e in folds:
        te = np.array([e in test_e for e in ents])
        tr = ~te
        W, b = ridge_fit(X[tr], Y[tr])
        pred = ridge_pred(X[te], W, b)
        test_idx = [i for i in range(n) if te[i]]
        pred_cls = [classes[int(np.argmax(p))] for p in pred]
        correct += sum(int(pred_cls[j] == y[i])
                       for j, i in enumerate(test_idx))
        total += len(test_idx)
    return correct / max(total, 1)


def load_data():
    m = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    ents = sorted(e2c)
    classes = sorted(set(e2c.values()))
    isa_rows = [idx[f'Q0ISA|{e}'] for e in ents]
    return st, idx, ents, classes, e2c, isa_rows


def f_ratio(proj, y, classes):
    groups = [proj[[i for i in range(len(y)) if y[i] == c]]
              for c in classes]
    gm = proj.mean()
    between = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    k = len(classes)
    n = len(proj)
    return (between / (k - 1)) / (within / (n - k) + 1e-12)


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    st, idx, ents, classes, e2c, isa_rows = load_data()
    rng = np.random.default_rng(SEED)
    y = [e2c[e] for e in ents]
    res = {'meta': {'phase': 4056, 'layers': LAYERS, 'lam': LAM,
                    'cv': 'LOEO 3-fold (entity-grouped)'}}
    acc = {a: {} for a in ('full', 'noaxis', 'norand')}
    fr = {}
    for L in LAYERS:
        h = np.asarray(st[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        X = hr[isa_rows]
        u = axis_at(h, idx, e2c, classes)
        v = rng.standard_normal(u.shape[0])
        v /= np.linalg.norm(v)
        uc = X @ u
        X_noax = X - np.outer(uc, u)
        vc = X @ v
        X_nor = X - np.outer(vc, v)
        acc['full'][L] = loeo_acc(X, y, ents, classes)
        acc['noaxis'][L] = loeo_acc(X_noax, y, ents, classes)
        acc['norand'][L] = loeo_acc(X_nor, y, ents, classes)
        fr[L] = f_ratio(X @ u, np.asarray(y), classes)
        log(f'L{L}: full={acc["full"][L]:.3f} noaxis='
            f'{acc["noaxis"][L]:.3f} norand={acc["norand"][L]:.3f} '
            f'F_axis={fr[L]:.2f}')
    deep = [L for L in LAYERS if L >= 30]
    d_full = np.array([acc['full'][L] for L in deep])
    d_noax = np.array([acc['noaxis'][L] for L in deep])
    d_nor = np.array([acc['norand'][L] for L in deep])
    drop_axis = d_full - d_noax
    drop_rand = d_full - d_nor
    med_drop = float(np.median(drop_axis))
    g_p1 = bool(med_drop <= 0.02
                and float(np.median(d_noax)) >= float(np.median(d_nor))
                - 0.01)
    g_p1p = bool(float(np.median(d_noax)) < float(np.median(d_nor))
                 - 0.05)
    # axis 1-D vs random-direction F ratio (paired over deep layers)
    f_obs = [fr[L] for L in deep]
    f_rand = {}
    fr_rng = np.random.default_rng(SEED + 1)
    for L in deep:
        h = np.asarray(st[L], dtype=np.float64)
        X = (h - h.mean(axis=0))[isa_rows]
        vals = []
        for _ in range(50):
            vv = fr_rng.standard_normal(X.shape[1])
            vv /= np.linalg.norm(vv)
            vals.append(f_ratio(X @ vv, np.asarray(y), classes))
        f_rand[L] = float(np.median(vals))
    dF = [fr[L] - f_rand[L] for L in deep]
    from math import comb as _comb
    ndF = sum(1 for x in dF if x != 0)
    nposF = sum(1 for x in dF if x > 0)
    kF = max(nposF, ndF - nposF)
    p_axis1d = (sum(_comb(ndF, i) for i in range(kF, ndF + 1))
                / (2 ** ndF) * 2) if ndF else 1.0
    g_p2 = bool(p_axis1d <= 0.05)
    # axis vs rand sign test over deep layers
    from math import comb
    diffs = d_nor - d_noax   # positive = axis removal hurts more
    nd = int((diffs != 0).sum())
    npos = int((diffs > 0).sum())
    k = max(npos, nd - npos)
    p_sign = sum(comb(nd, i) for i in range(k, nd + 1)) / (2 ** nd) \
        * 2 if nd else 1.0
    if g_p1 and not g_p2:
        verdict = 'ENABLE_NOT_STORE'
    elif g_p1 and g_p2:
        verdict = 'ENABLE_NOT_STORE_AXIS1D_STRUCTURE'
    elif g_p1p:
        verdict = 'ENABLE_REVISED_PARTIAL_STORE'
    else:
        verdict = 'MIXED'
    res['acc'] = {a: {L: round(v, 4) for L, v in acc[a].items()}
                  for a in acc}
    res['f_ratio_axis'] = {L: round(v, 3) for L, v in fr.items()}
    res['deep_med'] = {'full': round(float(np.median(d_full)), 4),
                       'noaxis': round(float(np.median(d_noax)), 4),
                       'norand': round(float(np.median(d_nor)), 4)}
    res['drop_axis_med'] = round(med_drop, 4)
    res['axis_vs_rand_sign_p'] = round(p_sign, 4)
    res['axis_1d_sign_p_vs_rand'] = round(p_axis1d, 4)
    res['f_rand_med'] = {L: round(v, 3) for L, v in f_rand.items()}
    res['gates'] = {'G-P1': g_p1, 'G-P1p': g_p1p, 'G-P2': g_p2}
    res['verdict'] = verdict
    res['elapsed_s'] = round(time.time() - t0, 1)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'sign(axis>rand harm) p={p_sign:.4f} axis1D p={p_axis1d:.4f}')
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap1: separable synthetic -> acc 1.0; shuffled -> low
    n, d, k = 36, 64, 12
    centers = rng.standard_normal((k, d)) * 5
    y = [f'c{i % k}' for i in range(n)]
    ents = [f'e{i // k}_{i % k}' for i in range(n)]  # 3 per class
    X = np.stack([centers[int(yi[1:])] + 0.1 * rng.standard_normal(d)
                  for yi in y])
    a = loeo_acc(X, y, ents, sorted(set(y)))
    assert a > 0.95, f'trap1 acc={a}'
    ys = list(rng.permutation(y))
    a2 = loeo_acc(X, ys, ents, sorted(set(y)))
    assert a2 <= 0.3, f'trap1 shuffled acc={a2}'
    log('trap1 separable/shuffled PASS')
    # trap2: axis removal idempotence
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    h = rng.standard_normal(d)
    h1 = h - (h @ u) * u
    h2 = h1 - (h1 @ u) * u
    assert np.linalg.norm(h2 - h1) < 1e-8 and abs(h1 @ u) < 1e-8
    log('trap2 idempotence PASS')
    # trap3: rand reproducibility
    r1 = np.random.default_rng(SEED).standard_normal(d)
    r2 = np.random.default_rng(SEED).standard_normal(d)
    assert abs(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2))
               - 1) < 1e-12
    log('trap3 rand reproducibility PASS')
    # trap4: LOEO folds one-entity-per-class, disjoint cover
    pos = {}
    cc = {}
    for i, e in enumerate(ents):
        c = y[i]
        cc.setdefault(c, 0)
        pos[e] = cc[c]
        cc[c] += 1
    folds = [[e for e in ents if pos[e] == f] for f in range(3)]
    assert sum(len(f) for f in folds) == 36
    for f in folds:
        assert len({y[ents.index(e)] for e in f}) == 12, 'trap4 class mix'
    log('trap4 LOEO coverage PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    st, idx, ents, classes, e2c, isa_rows = load_data()
    h = np.asarray(st[35], dtype=np.float64)
    X = (h - h.mean(axis=0))[isa_rows]
    assert X.shape == (36, 4096) and np.isfinite(X).all()
    u = axis_at(h, idx, e2c, classes)
    assert abs(np.linalg.norm(u) - 1) < 1e-6
    a = loeo_acc(X, [e2c[e] for e in ents], ents, classes)
    log(f'smoke L35 full acc={a:.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
