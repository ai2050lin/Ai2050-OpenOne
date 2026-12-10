# -*- coding: utf-8 -*-
"""P3j (3852): skeleton/perturbation three-factor decomposition (attribute x layer x ask)
on the P3i high-rank material. CPU only, zero GPU.

Prereg: research/glm5/docs/COLOUR_P3J_GLM9_THREEWAY_PREREG_v1.md
- M1 (primary gate): color config cross-ask row-space overlap profile; nulls at L20/L39.
- M2: per-layer balanced two-way SS decomposition (color x ask, size x ask, texture x ask).
- M3: cross-ask PC1 axis-order Spearman profile.
- Cross-check: sigma2/sigma1 must reproduce P3i L20=0.2899 / L39=0.6027.

Layer convention (P3i): L{b} = block b output = npz key H_L{b+1}; L0 here = block 0.
The embedding layer (npz H_L0) is a constant token lookup and is excluded.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tests' / 'gpt5')]

from unaided_colour_p3g_glm9_frameid import COLORS, SIZES, TEXTURES  # noqa: E402
from unaided_colour_p3c_glm9_procrustes import centroids  # noqa: E402

RES = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3j_glm9_threeway'
ASKS = ('color', 'size', 'texture', 'combined')
ATTRS = {'color': list(COLORS), 'size': list(SIZES), 'texture': list(TEXTURES)}
ATTR_SEED = {'color': 0, 'size': 1, 'texture': 2}
PROFILE_BLOCKS = tuple(range(0, 40))       # block outputs; npz key = H_L{b+1}
GATE_BLOCKS = (20, 39)                     # mid vs last-block (P3i frozen gates)
N_PERM = 200
SEED = 38520
PAIRS = [(i, j) for i in range(len(ASKS)) for j in range(i + 1, len(ASKS))]  # 6 pairs


# ---------- pure machinery (array-level, selftestable) ----------

def config_of(X, y, k):
    """Centred class centroids (fp64) from rows X and integer labels y."""
    C = centroids(X.astype(np.float64), y, list(range(k)))
    C -= C.mean(axis=0, keepdims=True)
    return C


def row_space(C):
    """Orthonormal basis of the row space of centred config C -> (d, r)."""
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    r = int((s > s.max() * 1e-10).sum())
    if r < 1:
        return None, 0
    return Vt[:r].T.copy(), r


def space_overlap(Pa, Pb):
    """Frobenius overlap of two column-orthonormal bases, normalised by r."""
    r = min(Pa.shape[1], Pb.shape[1])
    return float(np.linalg.norm(Pa.T @ Pb, 'fro') ** 2 / r) if r else 0.0


def m1_paired_cos(Xs, ym, k, pairs):
    """Mean cross-ask PAIRED-centroid cosine over `pairs` (label-correspondence
    sensitive; the valid permutation null breaks it)."""
    Cs = [config_of(Xs[i], ym[i], k) for i in range(len(ym))]
    vals = []
    for a, b in pairs:
        num = (Cs[a] * Cs[b]).sum(axis=1)
        den = np.linalg.norm(Cs[a], axis=1) * np.linalg.norm(Cs[b], axis=1)
        vals.append(float(np.mean(np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0))))
    return float(np.mean(vals)), vals


def m1_overlap(Xs, ym, k, pairs):
    """Mean cross-ask row-space overlap over `pairs`. Xs[i], ym[i] = rows/labels of ask i."""
    Ps = [row_space(config_of(Xs[i], ym[i], k))[0] for i in range(len(ym))]
    ovs = [space_overlap(Ps[a], Ps[b]) for a, b in pairs]
    return float(np.mean(ovs)), ovs


def m3_axis_rho(Xs, ym, k, pairs):
    """Mean cross-ask Spearman rho of PC1 scores of the centred configs."""
    scores = []
    for i in range(len(ym)):
        C = config_of(Xs[i], ym[i], k)
        _, _, Vt = np.linalg.svd(C, full_matrices=False)
        scores.append(C @ Vt[0])
    rhos = []
    for a, b in pairs:
        ra = np.argsort(np.argsort(scores[a]))
        rb = np.argsort(np.argsort(scores[b]))
        rhos.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(rhos))


def ss_decomp(X, y_a, y_b):
    """Balanced two-way SS decomposition (exact additivity on balanced designs).
    Returns fractions of SS_total for A, B, A:B, residual."""
    X = X.astype(np.float64)
    m = X.mean(axis=0)
    dev = X - m
    ss_total = float((dev ** 2).sum())
    if ss_total <= 0:
        return None

    def ss_between(labels):
        ss = 0.0
        for lab in np.unique(labels):
            g = X[labels == lab]
            ss += len(g) * float(((g.mean(axis=0) - m) ** 2).sum())
        return ss

    ss_a, ss_b = ss_between(y_a), ss_between(y_b)
    ss_cell = 0.0
    for la in np.unique(y_a):
        for lb in np.unique(y_b):
            idx = (y_a == la) & (y_b == lb)
            if idx.any():
                g = X[idx]
                ss_cell += len(g) * float(((g.mean(axis=0) - m) ** 2).sum())
    ss_int = ss_cell - ss_a - ss_b
    ss_resid = ss_total - ss_cell
    return {'a_frac': ss_a / ss_total, 'b_frac': ss_b / ss_total,
            'int_frac': ss_int / ss_total, 'resid_frac': ss_resid / ss_total,
            'additivity_err': abs(ss_a + ss_b + ss_int + ss_resid - ss_total) / ss_total}


def sig_ratio(Ca_c, Cb_c):
    """P3i cross-cov sigma2/sigma1 (fp64). None when rank < 2."""
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca_c, Cb_c], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    if r < 2:
        return None, r
    P = Vt[:r]
    A, B = Ca_c @ P.T, Cb_c @ P.T
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(s[1] / s[0]), r


# ---------- material adapter ----------

def ask_split(rows, attr):
    """(labels, indices): per-ask integer label arrays and their row indices."""
    labels, idxs = [], []
    for ask in ASKS:
        sel = [i for i, r in enumerate(rows) if r['ask'] == ask]
        labels.append(np.array([ATTRS[attr].index(rows[i][attr]) for i in sel]))
        idxs.append(np.array(sel, dtype=int))
    return labels, idxs


def layer_profile(Xs, ym, k, null_rng=None):
    """All metrics for one layer. Xs[i]/ym[i] = rows and labels of ask i.
    null_rng: if given, also compute N_PERM within-arm label-permutation nulls."""
    res = {'m1': None, 'm1_pairs': None, 'm1b': None, 'm3': None,
           'sig_main': None, 'r_main': None}
    res['m1'], res['m1_pairs'] = m1_paired_cos(Xs, ym, k, PAIRS)
    res['m1b'], _ = m1_overlap(Xs, ym, k, PAIRS)
    res['m3'] = m3_axis_rho(Xs, ym, k, PAIRS)
    sig, r = sig_ratio(config_of(Xs[0], ym[0], k), config_of(Xs[3], ym[3], k))
    res['sig_main'], res['r_main'] = sig, r
    if null_rng is not None:
        pm1, pm3 = [], []
        for _ in range(N_PERM):
            yp = [null_rng.permutation(y) for y in ym]
            pm1.append(m1_paired_cos(Xs, yp, k, PAIRS)[0])
            pm3.append(m3_axis_rho(Xs, yp, k, PAIRS))
        a1, a3 = np.array(pm1), np.array(pm3)
        res['m1_null'] = {'mean': float(a1.mean()), 'sd': float(a1.std(ddof=1))}
        res['m3_null'] = {'mean': float(a3.mean()), 'sd': float(a3.std(ddof=1))}
        res['m1_adj'] = (res['m1'] - res['m1_null']['mean']) / max(res['m1_null']['sd'], 1e-12)
        res['m1_gain'] = res['m1'] - res['m1_null']['mean']
        res['m3_adj'] = (res['m3'] - res['m3_null']['mean']) / max(res['m3_null']['sd'], 1e-12)
    return res


def verdict_from(m1_20, m1_39):
    def ok(m):
        return m.get('m1_adj', -1) >= 3.0 and m.get('m1_gain', -1) >= 0.05
    a, b = ok(m1_20), ok(m1_39)
    if a and b:
        return 'SKELETON-ASK-ROBUST'
    if b:
        return 'LATE-LOCK'
    return 'ASK-FRAGILE'


# ---------- synthetic selftest scenarios (dd=64) ----------

def synth(k, n_per_ask, seed, mode):
    """Returns (Xs, ym): per-ask row blocks and labels."""
    rng = np.random.default_rng(seed)
    dd = 64
    X = rng.normal(0, 1.0, dd)[None, :] + rng.normal(0, 0.1, (len(ASKS) * n_per_ask, dd))
    ym, Xs = [], []
    V = rng.normal(0, 1.0, (k, dd)) if mode == 'robust' else None  # shared across asks
    for ai, ask in enumerate(ASKS):
        y = np.array([i % k for i in range(n_per_ask)])
        ym.append(y)
        blk = X[ai * n_per_ask:(ai + 1) * n_per_ask]
        if mode == 'robust':
            for j, lab in enumerate(y):
                blk[j] += 5.0 * V[lab]
        elif mode == 'locked':
            Va = rng.normal(0, 1.0, (k, dd))   # fresh per ask
            for j, lab in enumerate(y):
                blk[j] += 5.0 * Va[lab]
        Xs.append(blk)
    return Xs, ym


def selftest():
    k, n_per = 11, 12  # 4 asks x 12 = 48 rows

    # 1) robust: shared color vectors across asks -> paired cos high, gate passes
    X, ym = synth(k, n_per, 1, 'robust')
    res = layer_profile(X, ym, k, np.random.default_rng(11))
    assert res['m1'] > 0.8, res['m1']
    assert res['m1b'] > 0.95, res['m1b']          # subspace overlap (descriptive)
    assert res['m1_adj'] >= 3 and res['m1_gain'] >= 0.05, (res['m1_adj'], res['m1_gain'])
    assert res['m3'] > 0.9, res['m3']

    # 2) null: no attribute structure -> real overlap at null level, gate fails
    X, ym = synth(k, n_per, 2, 'null')
    res = layer_profile(X, ym, k, np.random.default_rng(12))
    assert abs(res['m1'] - res['m1_null']['mean']) < 3 * res['m1_null']['sd'] + 1e-9, \
        (res['m1'], res['m1_null'])
    assert not (res['m1_adj'] >= 3 and res['m1_gain'] >= 0.05)

    # 3) locked: per-ask distinct subspaces -> verdict ASK-FRAGILE
    X, ym = synth(k, n_per, 3, 'locked')
    res = layer_profile(X, ym, k, np.random.default_rng(13))
    v = verdict_from(res, res)
    assert v == 'ASK-FRAGILE', (v, res['m1'], res['m1_null'])
    assert res['m3'] < 0.5, res['m3']  # axis order not conserved across asks

    # 4) SS additivity identity on random balanced data (44 cells x 6)
    X = np.random.default_rng(4).normal(size=(44 * 6, 32))
    y_a = np.repeat(np.arange(44), 6)
    y_b = np.tile(np.arange(6), 44)
    d = ss_decomp(X, y_a, y_b)
    assert d['additivity_err'] < 1e-9, d
    assert abs(sum(d[k2] for k2 in ('a_frac', 'b_frac', 'int_frac', 'resid_frac')) - 1.0) < 1e-9

    # 5) sig_ratio sanity: rank handling on identical configs
    C = np.random.default_rng(5).normal(size=(10, 32))
    C -= C.mean(0, keepdims=True)
    s, r = sig_ratio(C, C.copy())
    assert r == 9 and 0.0 < s <= 1.0 + 1e-9, (s, r)
    # and a shared-1-dim pair: B = A's first PC only -> sigma2/sigma1 small
    _, sV, Vt = np.linalg.svd(C, full_matrices=False)
    B = np.outer(C @ Vt[0], Vt[0])
    s2, r2 = sig_ratio(C, B)
    assert s2 < 1e-6, (s2, r2)
    print('SELFTEST 5/5 PASSED', flush=True)


# ---------- main ----------

def main(n_perm=None, blocks=None):
    if n_perm is not None:
        global N_PERM, PROFILE_BLOCKS
        N_PERM, PROFILE_BLOCKS = n_perm, blocks
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(RES / 'meta.jsonl', encoding='utf-8')]
    assert len(rows) == 264 and all(r['ask'] in ASKS for r in rows)
    data = np.load(RES / 'activations.npz', allow_pickle=False)

    lab_all, idx_all = {}, {}
    for attr in ATTRS:
        lab_all[attr], idx_all[attr] = ask_split(rows, attr)
    y_askcol = np.array([ASKS.index(r['ask']) for r in rows])
    profile = {}
    for b in PROFILE_BLOCKS:
        X = data[f'H_L{b + 1}']
        Xs = [X[idx_all['color'][ai]] for ai in range(len(ASKS))]
        entry = {}
        for attr in ATTRS:
            k_eff = len(ATTRS[attr])
            do_null = (b in GATE_BLOCKS) and attr in ('color', 'size')
            rng = (np.random.default_rng(SEED + b * 100 + ATTR_SEED[attr])
                   if do_null else None)
            e = layer_profile(Xs, lab_all[attr], k_eff, rng)
            e['ss'] = {kk: round(vv, 6) for kk, vv in
                       ss_decomp(X, np.array([ATTRS[attr].index(r[attr]) for r in rows]),
                                 y_askcol).items()}
            entry[attr] = e
        profile[f'L{b}'] = entry
        c = entry['color']
        sg = c['sig_main']
        line = (f"L{b}: M1={c['m1']:.4f} M3={c['m3']:.3f} "
                f"sig={'None' if sg is None else f'{sg:.4f}'} "
                f"ss(c/a/i)={entry['color']['ss']['a_frac']:.3f}/"
                f"{entry['color']['ss']['b_frac']:.3f}/{entry['color']['ss']['int_frac']:.3f}")
        if 'm1_adj' in c:
            line += (f" | NULL adj={c['m1_adj']:.1f} gain={c['m1_gain']:.4f} "
                     f"m3adj={c['m3_adj']:.1f}")
        print(line, flush=True)

    m1_20 = profile['L20']['color']
    m1_39 = profile['L39']['color']
    verdict = verdict_from(m1_20, m1_39)

    # cross-check with P3i frozen values (machinery reproduction, same npz keys)
    s20 = profile['L20']['color']['sig_main']
    s39 = profile['L39']['color']['sig_main']
    assert s20 is not None and abs(s20 - 0.2899) < 5e-4, s20
    assert s39 is not None and abs(s39 - 0.6027) < 5e-4, s39

    def gate_dump(e):
        keys = ('m1', 'm1_adj', 'm1_gain', 'm3', 'm3_adj')
        return {kk: e[kk] for kk in keys if kk in e}

    report = {
        'verdict': verdict, 'e_class': 'E1', 'phase': 3852,
        'prereg': 'COLOUR_P3J_GLM9_THREEWAY_PREREG_v1.md',
        'gate_color': {'L20': gate_dump(m1_20), 'L39': gate_dump(m1_39)},
        'gate_size': {f'L{b}': gate_dump(profile[f'L{b}']['size']) for b in GATE_BLOCKS},
        'sig_reproduction': {'L20': s20, 'L39': s39},
        'profile': profile,
        'msg': '',
    }
    msgs = {
        'SKELETON-ASK-ROBUST': ('SKELETON-ASK-ROBUST（E1）：颜色构型跨 ask 子空间保守且中层（L20）'
                                '已成型——骨架-扰动分离成立，ask 条件是小扰动而非重写。'),
        'LATE-LOCK': 'LATE-LOCK（E1）：构型仅发射层闭合，中层未成型。',
        'ASK-FRAGILE': 'ASK-FRAGILE（E1）：ask 重写构型，骨架-扰动分离失败。',
    }
    report['msg'] = msgs[verdict]
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding='utf-8')
    print('VERDICT:', verdict, flush=True)
    print(report['msg'], flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(n_perm=20, blocks=(1, 20, 39))
    else:
        main()
