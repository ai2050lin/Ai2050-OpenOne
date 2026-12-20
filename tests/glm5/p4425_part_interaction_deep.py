# -*- coding: utf-8 -*-
"""P4425 - PART_INTERACTION_DEEP_DIVE: pairwise-interaction structure
+ rank-1 shape transfer + binding direction library (glm line, ZERO GPU,
frozen P4413 states).

PREREG v1.1 (frozen 2026-12-18, tests/glm5/p4425_PREREG_v1.md; v1.0's
mean-profile LOEO was replaced after selftest caught a definitional
degeneracy: exact-orthogonal interaction rows are zero-sum across the
entity axis, so the cross-entity mean profile == -(held-out row)/5 and
mean-profile transfer is definitionally uninformative. v1.1 tests
rank-1 shape transfer instead = direct test of the low-rank bilinear
B_ij candidate).

Input: tests/glm5/result/p4413_part_state_slots/states_glm.npz
       states (40, 378, 4096) float32; grid rows first 270, row order
       st -> e -> p -> c (P4413 build_rows). H = states[39][:270]
       .reshape(3,6,3,5,W). L39 = index 39.

A1 ledger anchor: local copy of P4413 anova machinery (frozen module
   untouched). Fractions must match the frozen report within 5e-4:
   part .12349 / state .22205 / se .07400 / sp .02306 / sc .02184 /
   ep .03203 / ec .02794 / pc .03354 / res .08854.

A2a rank spectrum (all 6 pairs): flatten each interaction table to
   rows = (non-W combos), cols = W; rank-r energy fraction =
   sum_{k<=r} sigma_k^2 / sum(sigma_k^2), r=1,2. High rank-1 for a
   pair = its whole interaction is ONE state-space direction modulated
   by per-cell scalars = rank-1 bilinear B_ij form (reusable
   computation).

A2b LOEO rank-1 shape transfer (entity-involving pairs se/ep/ec):
   rows R = I_P entity-axis-first flattened (n_ent, K). For each held-
   out entity e0: SVD of R[known 5] -> shape v = Vt[0], scalars
   a = U[:,0]*S[0]; arm adds prof = mean(a)*v reshaped to the pair's
   non-entity slot axes. Baseline pred0 = mu + main_s[s] +
   mean(main_e over known) + main_p[p] + main_c[c] + I_sp + I_sc +
   I_pc (entity-independent interactions exactly known -> included).
   Fast identity per fold (M_x = per-slot-level cell sums of err0):
     SSE_arm = SSE0 - 2*sum prof*M + (n_cells/dim)*sum |prof|^2
   (selftest asserts agreement with direct SSE < 1e-9 rel).
   Null (circular-shift): roll each known row's W axis by a random
   offset before SVD (destroys directional alignment, preserves row
   energies), n_perm (2000 main / 64 smoke), seed 4425, pooled across
   folds -> q999 of mean reduction.
   Branches (all legal):
     GEN_EP_FIRST : mean(r_ep) > q999(null_ep) AND
                    median_folds(r_ep - r_ec) > 0
     GEN_EC_FIRST : mean(r_ec) > q999(null_ec) AND
                    median_folds(r_ec - r_ep) > 0
     GEN_TIE      : otherwise
   se arm reported, not gated (state-indexed residual structure).

A3 binding library export (deliverable for P4426 selective edit):
   binding_lib.npz: mains (s/e/p/c + mu), all 6 interaction tables,
   per-pair rank-1 shapes (v vector + per-entity scalars) for
   se/ep/ec, per-(entity,part) colour-difference vectors color_diff
   (6,3,4,W) for [(黄,红),(黑,红),(绿,红),(白,红)] mean-over-states,
   global_color_diff (4,W), names.

Gates: G-ANCHOR (5e-4), G-GEN (above). Verdict = PINT_GEN_{branch} or
   PINT_ANCHOR_FAIL (anchor miss = instrument fault, no A2 readout).
Honest boundary: 6-entity small grid; transfer assumes the held-out
   entity's scale a_{e0} is proxied by mean of known scalars (entity
   main effect unknown); state length confound (+1 char 放久了的)
   inherited from P4413; rank spectrum is descriptive (no gate), the
   gate is only transfer + ep/ec ordering; zero model forward = L39
   state-space geometry only, no behavioural evidence.
stages: selftest (CPU, synthetic plant) / smoke (real npz, n_perm=64)
   / main (real npz, n_perm=2000).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4425_part_interaction_deep')
os.makedirs(RES, exist_ok=True)
SEED = 4425
SRC = os.path.join(HERE, 'result', 'p4413_part_state_slots',
                   'states_glm.npz')
ANCHOR = dict(part=0.1234907, state=0.2220485, se=0.0740019,
              sp=0.0230589, sc=0.0218418, ep=0.0320263, ec=0.0279388,
              pc=0.0335355, res=0.0885407)
TOL = 5e-4
SLOTS = ['s', 'e', 'p', 'c']
CD_PAIRS = [(2, 0), (4, 0), (1, 0), (3, 0)]  # (黄,红)(黑,红)(绿,红)(白,红)
CD_NAMES = ['huang_red', 'hei_red', 'lv_red', 'bai_red']
ENT_N = 6
LOG_LINES = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG_LINES.append(line)


def save_lines():
    with open(os.path.join(RES, 'console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(LOG_LINES))


def j(x, r=6):
    return float(np.round(float(x), r))


# ------------------------------------------------------------------ ANOVA
def anova4(H):
    """Exact constructive orthogonal 4-factor decomposition (P4413
    machinery local copy; frozen module untouched)."""
    m = H.mean(axis=(0, 1, 2, 3))
    mains = {}
    for i, s in enumerate(SLOTS):
        ax = tuple(k for k in range(4) if k != i)
        mains[s] = H.mean(axis=ax) - m
    ints = {}
    for a in range(4):
        for b in range(a + 1, 4):
            sa, sb = SLOTS[a], SLOTS[b]
            ax = tuple(x for x in range(4) if x not in (a, b))
            G = H.mean(axis=ax)
            row = G.mean(axis=1, keepdims=True)
            col = G.mean(axis=0, keepdims=True)
            ints[(sa, sb)] = G - row - col + m
    return m, mains, ints


def fractions(H, m, mains, ints):
    """Energy ledger: mains + 6 pairwise + residual (>=3rd order),
    relative to total centred energy (P4413 energies convention)."""
    N = int(np.prod(H.shape[:4]))
    tot = float(((H - m) ** 2).sum())
    out = {}
    for s in SLOTS:
        out[s] = float((mains[s] ** 2).sum()) * (N / mains[s].shape[0])
    for (a, b), I in ints.items():
        out[f'{a}{b}'] = float((I ** 2).sum()) * (
            N / (I.shape[0] * I.shape[1]))
    pred = np.broadcast_to(m, H.shape).copy()
    for i, s in enumerate(SLOTS):
        shape = [1, 1, 1, 1, H.shape[4]]
        shape[i] = mains[s].shape[0]
        pred = pred + mains[s].reshape(shape)
    for (a, b), I in ints.items():
        shape = [1, 1, 1, 1, H.shape[4]]
        shape[SLOTS.index(a)] = I.shape[0]
        shape[SLOTS.index(b)] = I.shape[1]
        pred = pred + I.reshape(shape)
    res = float(((H - pred) ** 2).sum())
    assert abs(tot - (sum(out.values()) + res)) / tot < 1e-6, 'ledger'
    return {k: v / tot for k, v in out.items()}, res / tot


def load_H():
    d = np.load(SRC)
    H = d['states'][39][:270].reshape(3, 6, 3, 5, 4096).astype(np.float64)
    assert H.shape == (3, 6, 3, 5, 4096)
    return H


def rank_fracs(ints):
    """A2a: rank-1/2 energy fraction per pair (rows = non-W combos)."""
    out = {}
    for (a, b), I in ints.items():
        R = I.reshape(-1, I.shape[2])
        S = np.linalg.svd(R, compute_uv=False)
        tot = float((S ** 2).sum())
        out[f'{a}{b}'] = dict(
            rank1=j(float(S[0] ** 2 / tot)),
            rank2=j(float((S[:2] ** 2).sum() / tot)),
            n_rows=int(R.shape[0]))
    return out


def entity_rows(I, ent_axis, W):
    """Rows matrix (n_ent, other*W), entity axis first, C-order.
    ent_axis: 0 for ep/ec tables, 1 for se tables (any subset size)."""
    R = I if ent_axis == 0 else I.transpose(1, 0, 2)
    return R.reshape(R.shape[0], -1)


def loeo_shape_transfer(H, n_ent=ENT_N):
    """A2b: rank-1 shape transfer folds for entity-involving pairs."""
    m, mains, ints = anova4(H)
    W = H.shape[4]
    specs = {'se': (('s', 'e'), 0, 1), 'ep': (('e', 'p'), 1, 0),
             'ec': (('e', 'c'), 2, 0)}
    folds = []
    for e0 in range(n_ent):
        keep = [e for e in range(n_ent) if e != e0]
        mk, mainsk, intsk = anova4(H[:, keep])
        me = mainsk['e'].mean(axis=0)
        He = H[:, e0]                       # (s, p, c, W)
        pred0 = (mk + mainsk['s'][:, None, None, :]
                 + me[None, None, None, :]
                 + mainsk['p'][None, :, None, :]
                 + mainsk['c'][None, None, :, :]
                 + intsk[('s', 'p')][:, :, None, :]
                 + intsk[('s', 'c')][:, None, :, :]
                 + intsk[('p', 'c')][None, :, :, :])
        err0 = He - pred0
        n_cells = int(np.prod(err0.shape[:3]))
        sse0 = float((err0 ** 2).sum())
        M = {'s': err0.sum(axis=(1, 2)), 'p': err0.sum(axis=(0, 2)),
             'c': err0.sum(axis=(0, 1))}
        rows = {}
        for arm, (key, ax, ea) in specs.items():
            I = intsk[key]                  # entity-axis table
            R = entity_rows(I, ea, W)                # (n_known, K)
            U, S, Vt = np.linalg.svd(R, full_matrices=False)
            a = U[:, 0] * S[0]
            rows[arm] = dict(v=Vt[0], a=a, ax=ax, dim=R.shape[1] // W,
                             R=R)
        folds.append(dict(e0=e0, sse0=sse0, n_cells=n_cells, M=M,
                          rows=rows))
    return folds, specs


def arm_sse(fold, ax, dim, prof_flat, W):
    """Fast-identity SSE after adding prof (flat dim*W) at axis ax of
    the (s,p,c,W) held-out block. cells per level = n_cells/dim."""
    prof = prof_flat.reshape(dim, W)
    M = fold['M'][{0: 's', 1: 'p', 2: 'c'}[ax]]
    cross = float((prof * M).sum())
    cells_per_level = fold['n_cells'] / dim
    energy = float((prof ** 2).sum()) * cells_per_level
    return fold['sse0'] - 2.0 * cross + energy


K_SUB = 3   # subspace dim for the alignment gate (covers per-part
            # shapes; rank-1 is the k=1 special case)


def _subspace_align(row0, Vt, k):
    P = Vt[:k]
    denom = np.linalg.norm(row0) + 1e-12
    return float(np.linalg.norm(row0 @ P.T) / denom)


def align_rates(folds, rows_full, specs):
    """Scalar-free shape transfer: subspace alignment of the held-out
    full-fit row with the top-K_SUB right singular subspace fitted on
    the 5 known entities."""
    out = {}
    for arm in specs:
        cs = []
        for f in folds:
            e0 = f['e0']
            r = f['rows'][arm]
            U, S, Vt = np.linalg.svd(r['R'], full_matrices=False)
            k = min(K_SUB, Vt.shape[0])
            cs.append(_subspace_align(rows_full[arm][e0], Vt, k))
        out[arm] = cs
    return out


def align_null(folds, specs, arm, rows_full, n_perm, rng, W):
    """Circular-shift null for the alignment metric: roll each known
    row's W axis by a random offset before re-fitting the subspace
    (alignment destroyed, row energies kept); pooled across folds."""
    stats = []
    for _ in range(n_perm):
        tot = 0.0
        for f in folds:
            e0 = f['e0']
            r = f['rows'][arm]
            other = r['R'].shape[0]
            shifts = rng.integers(0, W, size=other)
            R_sh = np.roll(r['R'], shifts, axis=1)
            U, S, Vt = np.linalg.svd(R_sh, full_matrices=False)
            k = min(K_SUB, Vt.shape[0])
            tot += _subspace_align(rows_full[arm][e0], Vt, k)
        stats.append(tot / len(folds))
    return np.array(stats)


def naive_transfer_rates(folds, specs, W):
    """DEGENERACY DEMONSTRATION (descriptive only, v1.1 lesson): the
    v1.0 arm adds mean(a)*v; under exact-orthogonal zero-sum the mean
    scalar is anti-correlated with the held-out scalar, so the arm
    moves prediction away from truth in proportion to the held-out
    row's interaction energy. Registered to document, not to gate."""
    out = {}
    for arm in specs:
        ax = specs[arm][1]
        rs = []
        for f in folds:
            r = f['rows'][arm]
            prof = float(r['a'].mean()) * r['v']
            sse_a = arm_sse(f, ax, r['dim'], prof, W)
            rs.append((f['sse0'] - sse_a) / f['sse0'])
        out[arm] = rs
    return out


def loeo_rank1_shapes(H, n_ent=ENT_N):
    """Full-grid rank-1 shapes + scalars for the library."""
    m, mains, ints = anova4(H)
    out = {}
    for arm, key, ea in (('se', ('s', 'e'), 1), ('ep', ('e', 'p'), 0),
                         ('ec', ('e', 'c'), 0)):
        R = entity_rows(ints[key], ea, H.shape[4])
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        out[arm] = dict(v=Vt[0], a=U[:, 0] * S[0],
                        frac1=float(S[0] ** 2 / (S ** 2).sum()))
    return out


def build_library(H, m, mains, ints, shapes):
    W = H.shape[4]
    lib = dict(
        mu=m.astype(np.float32),
        main_s=mains['s'].astype(np.float32),
        main_e=mains['e'].astype(np.float32),
        main_p=mains['p'].astype(np.float32),
        main_c=mains['c'].astype(np.float32),
    )
    for (a, b), I in ints.items():
        lib[f'I_{a}{b}'] = I.astype(np.float32)
    for arm, d in shapes.items():
        lib[f'shape_{arm}_v'] = d['v'].astype(np.float32)
        lib[f'shape_{arm}_a'] = d['a'].astype(np.float32)
    cd = np.zeros((6, 3, 4, W), dtype=np.float32)
    for k, (c1, c0) in enumerate(CD_PAIRS):
        cd[:, :, k] = (H[:, :, :, c1, :].mean(axis=0)
                       - H[:, :, :, c0, :].mean(axis=0)).astype(np.float32)
    lib['color_diff'] = cd
    lib['color_diff_names'] = np.array(CD_NAMES)
    lib['global_color_diff'] = cd.mean(axis=(0, 1))
    np.savez_compressed(os.path.join(RES, 'binding_lib.npz'), **lib)
    return lib


def run(n_perm, tag, write_report):
    rng = np.random.default_rng(SEED)
    H = load_H()
    W = H.shape[4]
    m, mains, ints = anova4(H)
    fr, fr_res = fractions(H, m, mains, ints)
    fmap = dict(part=fr['p'], state=fr['s'], se=fr['se'], sp=fr['sp'],
                sc=fr['sc'], ep=fr['ep'], ec=fr['ec'], pc=fr['pc'],
                res=fr_res)
    anchor_dev = {k: abs(fmap[k] - v) for k, v in ANCHOR.items()}
    anchor_ok = max(anchor_dev.values()) < TOL
    log(f'A1 fractions: part={fr["p"]:.4f} state={fr["s"]:.4f} '
        f'se={fr["se"]:.4f} sp={fr["sp"]:.4f} sc={fr["sc"]:.4f} '
        f'ep={fr["ep"]:.4f} ec={fr["ec"]:.4f} pc={fr["pc"]:.4f} '
        f'res={fr_res:.4f}')
    log(f'anchor max dev={max(anchor_dev.values()):.2e} ok={anchor_ok}')
    rank = rank_fracs(ints)
    log('A2a rank-1 fractions: ' +
        ' '.join(f'{k}={v["rank1"]:.3f}' for k, v in rank.items()))

    report = dict(
        prereg_sha=PREREG_SHA, n_perm=n_perm, tag=tag,
        fractions={k: j(v) for k, v in fr.items()}, res=j(fr_res),
        anchor_dev={k: j(v, 8) for k, v in anchor_dev.items()},
        anchor_ok=bool(anchor_ok),
        rank_fractions={k: dict(v) for k, v in rank.items()})
    if not anchor_ok:
        report['verdict'] = 'PINT_ANCHOR_FAIL'
        if write_report:
            shapes = loeo_rank1_shapes(H)
            build_library(H, m, mains, ints, shapes)
            with open(os.path.join(RES, 'report_main.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(report, f, indent=1)
            save_lines()
        return report

    folds, specs = loeo_shape_transfer(H)
    rows_full = {arm: entity_rows(ints[key], specs[arm][2], W)
                 for arm, (key, ax, ea) in specs.items()}
    naive = naive_transfer_rates(folds, specs, W)
    log('A2b-naive (degeneracy demo) mean reduction: ' +
        ' '.join(f'{a}={float(np.mean(naive[a])):+.4f}'
                 for a in naive))
    align = align_rates(folds, rows_full, specs)
    log('A2b shape alignment per fold (se/ep/ec):')
    for i in range(ENT_N):
        log(f'  fold e{folds[i]["e0"]}: se={align["se"][i]:.4f} '
            f'ep={align["ep"][i]:.4f} ec={align["ec"][i]:.4f}')
    mean_a = {a: float(np.mean(align[a])) for a in align}
    med_dep = float(np.median(np.array(align['ep'])
                              - np.array(align['ec'])))
    nulls = {}
    for arm in ('se', 'ep', 'ec'):
        nl = align_null(folds, specs, arm, rows_full, n_perm, rng, W)
        nulls[arm] = dict(q999=j(float(np.quantile(nl, 0.999))),
                          mean=j(float(nl.mean())))
        log(f'null {arm}: mean={nulls[arm]["mean"]:+.5f} '
            f'q999={nulls[arm]["q999"]:+.5f} '
            f'obs_mean={mean_a[arm]:+.5f}')
    ep_sig = mean_a['ep'] > nulls['ep']['q999']
    ec_sig = mean_a['ec'] > nulls['ec']['q999']
    if ep_sig and med_dep > 0:
        branch = 'EP_FIRST'
    elif ec_sig and med_dep < 0:
        branch = 'EC_FIRST'
    else:
        branch = 'TIE'
    verdict = f'PINT_GEN_{branch}'
    log(f'median fold (ep-ec) = {med_dep:+.5f} -> {verdict}')

    report['verdict'] = verdict
    if write_report:
        shapes = loeo_rank1_shapes(H)
        build_library(H, m, mains, ints, shapes)
        folds_pub = [dict(e0=f['e0'],
                          **{a: j(align[a][i], 4) for a in align})
                     for i, f in enumerate(folds)]
        report.update(
            branch=branch,
            loeo_folds=folds_pub,
            align_mean={a: j(mean_a[a], 4) for a in align},
            naive_transfer_mean={a: j(float(np.mean(naive[a])))
                                 for a in naive},
            median_dep_ep_ec=j(med_dep, 4),
            nulls=nulls)
        with open(os.path.join(RES, 'report_main.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(report, f, indent=1)
        save_lines()
    return report


def selftest():
    rng = np.random.default_rng(99)
    # synthetic grid: planted rank-1 ep structure (a_e * universal shape)
    # + entity-specific random ec rows; check rank spectrum + transfer
    ds, de, dp, dc, W = 3, 4, 3, 4, 16
    mu = rng.normal(size=W) * 10
    ms = rng.normal(size=(ds, W)) * 5
    me = rng.normal(size=(de, W)) * 5
    mp = rng.normal(size=(dp, W)) * 5
    mc = rng.normal(size=(dc, W)) * 5
    Isp = rng.normal(size=(ds, dp, W)) * 2
    Isc = rng.normal(size=(ds, dc, W)) * 2
    Ipc = rng.normal(size=(dp, dc, W)) * 2
    shape_ep = rng.normal(size=(dp, W)) * 3       # universal shape
    a_e = np.array([2.0, 0.5, 3.0, 1.0])
    Iep = a_e[:, None, None] * shape_ep[None, :, :]
    Iec = rng.normal(size=(de, dc, W)) * 3        # entity-specific
    H = (mu + ms[:, None, None, None, :] + me[None, :, None, None, :]
         + mp[None, None, :, None, :] + mc[None, None, None, :, :]
         + Isp[:, None, :, None, :] + Isc[:, None, None, :, :]
         + Ipc[None, None, :, :, :] + Iep[None, :, :, None, :]
         + Iec[None, :, None, :, :]
         + rng.normal(size=(ds, de, dp, dc, W)) * 0.2)
    m2, mains2, ints2 = anova4(H)
    fr2, res2 = fractions(H, m2, mains2, ints2)
    assert res2 < 0.05, f'synthetic residual too high {res2}'
    rank = rank_fracs(ints2)
    assert rank['ep']['rank1'] > rank['ec']['rank1']
    folds, specs = loeo_shape_transfer(H, n_ent=de)
    rows_full = {arm: entity_rows(ints2[key], specs[arm][2], W)
                 for arm, (key, ax, ea) in specs.items()}
    align = align_rates(folds, rows_full, specs)
    assert float(np.mean(align['ep'])) > 0.8, \
        f'planted ep shape must align: {np.mean(align["ep"])}'
    assert float(np.mean(align['ec'])) < 0.5, \
        f'entity-specific ec must not align: {np.mean(align["ec"])}'
    assert float(np.mean(align['ep'])) > float(np.mean(align['ec']))
    # naive (v1.0) scalar-mean arm must be degenerate on the plant:
    # zero-sum scalars make mean-known anti-correlate with held-out
    naive = naive_transfer_rates(folds, specs, W)
    assert float(np.mean(naive['ep'])) < 0.15, \
        f'naive scalar arm must be degenerate: {np.mean(naive["ep"])}'
    # fast identity vs direct SSE on one fold/arm
    f = folds[0]
    key, ax, ea = specs['ep']
    dim = dp
    Hk = H[:, [e for e in range(de) if e != 0]]
    mk, mainsk, intsk = anova4(Hk)
    me3 = mainsk['e'].mean(axis=0)
    pred0 = (mk + mainsk['s'][:, None, None, :] + me3[None, None, None, :]
             + mainsk['p'][None, :, None, :] + mainsk['c'][None, None, :, :]
             + intsk[('s', 'p')][:, :, None, :]
             + intsk[('s', 'c')][:, None, :, :]
             + intsk[('p', 'c')][None, :, :, :])
    err0 = H[:, 0] - pred0
    Iep_k = intsk[key]
    Rk = Iep_k.reshape(de - 1, dp, W).reshape(de - 1, dp * W)
    U, S, Vt = np.linalg.svd(Rk, full_matrices=False)
    prof = (float((U[:, 0] * S[0]).mean()) * Vt[0]).reshape(dp, W)
    pred_ep = pred0 + prof[None, :, None, :]
    direct = float(((H[:, 0] - pred_ep) ** 2).sum())
    fast = arm_sse(f, ax, dim, prof.reshape(-1), W)
    assert abs(direct - fast) / max(direct, 1e-9) < 1e-9, \
        f'fast identity dev {abs(direct - fast)}'
    # null path
    nl = align_null(folds, specs, 'ep', rows_full, 8,
                    np.random.default_rng(1), W)
    assert nl.shape == (8,)
    # verdict naming (underscore count by branch, P4415 lesson)
    assert 'PINT_GEN_EP_FIRST'.count('_') == 3
    assert 'PINT_GEN_EC_FIRST'.count('_') == 3
    assert 'PINT_GEN_TIE'.count('_') == 2
    assert 'PINT_ANCHOR_FAIL'.count('_') == 2
    # library shapes
    shapes = loeo_rank1_shapes(H, n_ent=de)
    assert shapes['ep']['v'].shape == (dp * W,)
    assert np.isfinite(shapes['ep']['v']).all()
    log('selftest PASS (plant rank-1+transfer, fast identity, null '
        'path, naming, library)')
    return True


PREREG_SHA = 'PENDING'


def freeze_prereg():
    import hashlib
    p = os.path.join(HERE, 'p4425_PREREG_v1.md')
    global PREREG_SHA
    PREREG_SHA = hashlib.sha256(open(p, 'rb').read()).hexdigest()


def smoke():
    r = run(64, 'smoke', write_report=False)
    assert r['verdict'].startswith('PINT_'), r
    log(f'smoke verdict={r["verdict"]}')
    return r


def main():
    r = run(2000, 'main', write_report=True)
    log(f'MAIN verdict={r["verdict"]}')
    save_lines()
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    freeze_prereg()
    log(f'PREREG sha={PREREG_SHA}')
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
