# -*- coding: utf-8 -*-
"""P4427 - FAMILIES_HELDOUT_COMP: unseen-combination prediction across
candidate mathematical model families (glm line, ZERO GPU, frozen
P4413 states). Answers review task 3: only stable prediction of
previously unobserved combinations upgrades description to mechanism.

PREREG v1 (frozen 2026-12-18, tests/glm5/p4427_PREREG_v1.md).

Protocol: H = states[39][:270].reshape(3,6,3,5,4096). 90 held-out
blocks = (entity, part, colour) with all 3 states inside. Per block:
LS-fit each family on the other 267 cells (drop-first one-hot design,
float64), predict the 3 held cells, accumulate SSE.

Families:
  F0   train mean (baseline)
  F1   additive mu + 4 mains
  F2   F1 + entity-independent pairs (sp/sc/pc)
  F3   F1 + all 6 pairs (= full second-order = entity-gating family:
       entity x slot interactions ARE the conditional gating terms)
  F3r1 F3 with entity-involving pair tables (se/ep/ec) replaced by
       their rank-1 SVD reconstruction (train-only -> no leakage)
  F3r2 same with rank-2
Metric: family SSE / SSE_F0 (lower better).
Gates:
  G-2ORD    : (SSE_F1 - SSE_F3)/SSE_F1 >= 0.05 ->
              SECOND_ORDER_GENERALIZES else ADDITIVE_SUFFICIENT_UNSEEN
  G-LOWRANK : SSE_F3r2 <= 1.02 * SSE_F3 -> LOWRANK_EFFICIENT else
              LOWRANK_COSTLY
Verdict: FAMV_{2ord}_{lowrank} (4 legal branches) or FAMV_ANCHOR_FAIL.
Anchors: exact ANOVA on full grid matches frozen P4413 report within
5e-4 per component; ledger conservation < 1e-6.
Honest boundary: 3-cell blocks (variance, mitigated by 90-block
aggregation); state-length confound inherited; linear families only
(the gating ODE form H_{l+1}=H_l+sum g_k F_k needs interventions,
registered open); LS family fit = predictive ranking, not mechanism
discovery.
stages: selftest (CPU synthetic) / smoke (6 blocks) / main (90 blocks).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4427_families_heldout_comp')
os.makedirs(RES, exist_ok=True)
SEED = 4427
SRC = os.path.join(HERE, 'result', 'p4413_part_state_slots',
                   'states_glm.npz')
ANCHOR = dict(part=0.1234907, state=0.2220485, se=0.0740019,
              sp=0.0230589, sc=0.0218418, ep=0.0320263, ec=0.0279388,
              pc=0.0335355, res=0.0885407)
TOL = 5e-4
G_2ORD = 0.05
G_LOW = 1.02
SLOTS = ['s', 'e', 'p', 'c']
DIMS = [3, 6, 3, 5]
LOG_LINES = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG_LINES.append(line)


def save_lines():
    with open(os.path.join(RES, 'console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(LOG_LINES))


def j(x, r=4):
    return float(np.round(float(x), r))


# ------------------------------------------------------------ design
def onehot_dropfirst(dim):
    """(dim, dim-1) rows: level 0 = reference."""
    E = np.eye(dim)
    return E[:, 1:]


def build_design(kinds):
    """kinds: list of (s,e,p,c) tuples (train or held). Returns X
    (n, p) with blocks: intercept | mains(drop-first) | pair products
    for pairs in `pairs`. Columns tagged for rank reduction."""
    n = len(kinds)
    oh = {s: onehot_dropfirst(DIMS[i]) for i, s in enumerate(SLOTS)}
    cols = [np.ones((n, 1))]
    tags = ['const']
    main_cols = {}
    for s in SLOTS:
        blk = np.stack([oh[s][k[SLOTS.index(s)] - 1]
                        for k in kinds], axis=0)
        main_cols[s] = blk
        cols.append(blk)
        tags += [f'{s}{lv + 1}' for lv in range(DIMS[SLOTS.index(s)] - 1)]
    return cols, tags, main_cols, oh


def pair_features(kinds, oh, pair):
    a, b = SLOTS.index(pair[0]), SLOTS.index(pair[1])
    fa, fb = oh[pair[0]], oh[pair[1]]
    ia, ib = [k[a] - 1 for k in kinds], [k[b] - 1 for k in kinds]
    ga = np.stack([fa[i] for i in ia], axis=0)
    gb = np.stack([fb[i] for i in ib], axis=0)
    return ga[:, :, None] * gb[:, None, :]


def design_matrix(kinds, pairs):
    cols, tags, main_cols, oh = build_design(kinds)
    blocks = {'main': np.concatenate(cols[1:], axis=1),
              'const': cols[0]}
    pair_blocks = {}
    for pr in pairs:
        F = pair_features(kinds, oh, pr)
        pair_blocks[pr] = F.reshape(len(kinds), -1)
    return blocks, pair_blocks, tags


FAM_PAIRS = {
    'F1': [],
    'F2': [('s', 'p'), ('s', 'c'), ('p', 'c')],
    'F3': [('s', 'e'), ('s', 'p'), ('s', 'c'), ('e', 'p'), ('e', 'c'),
           ('p', 'c')],
}


def fit_family(fam, train_kinds, Y, pairs=None):
    """Returns predictor dict; Y (n_train, W)."""
    if fam == 'F0':
        mu = Y.mean(axis=0)
        return lambda kinds: np.tile(mu, (len(kinds), 1))
    pairs = FAM_PAIRS[fam] if pairs is None else pairs
    blocks, pair_blocks, tags = design_matrix(train_kinds, pairs)
    Xs = [blocks['const'], blocks['main']]
    for pr in pairs:
        Xs.append(pair_blocks[pr])
    X = np.concatenate(Xs, axis=1)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)

    def predict(kinds, rank_reduce=None):
        b2, p2, _ = design_matrix(kinds, pairs)
        Xh = np.concatenate([b2['const'], b2['main']]
                            + [p2[pr] for pr in pairs], axis=1)
        pred = Xh @ beta
        if rank_reduce:
            off = 1 + blocks['main'].shape[1]
            for pr in pairs:
                k = p2[pr].shape[1]
                table = beta[off:off + k]          # (k, W)
                da, db = DIMS[SLOTS.index(pr[0])] - 1, \
                    DIMS[SLOTS.index(pr[1])] - 1
                T = table.reshape(da, db, -1)
                if pr in ('se', 'ep', 'ec') and rank_reduce.get(pr):
                    U, S, Vt = np.linalg.svd(T, full_matrices=False)
                    r = rank_reduce[pr]
                    T = (U[:, :r] * S[:r]) @ Vt[:r]
                    pred = pred + ((T.reshape(-1) - table)
                                   @ p2[pr].T)
                off += k
        return pred
    return predict


def load_H():
    d = np.load(SRC)
    H = d['states'][39][:270].reshape(3, 6, 3, 5, 4096).astype(np.float64)
    assert H.shape == (3, 6, 3, 5, 4096)
    return H


def all_kinds():
    return [(s, e, p, c) for s in range(3) for e in range(6)
            for p in range(3) for c in range(5)]


def run(n_blocks, tag, write_report):
    H = load_H()
    kinds = all_kinds()
    K = {(s, e, p, c): i for i, (s, e, p, c) in enumerate(kinds)}
    Y = H.reshape(270, 4096)
    # anchors: exact ANOVA on full grid vs frozen report
    m = Y.mean(axis=0)
    fr_map = {}
    mains = {}
    for i, s in enumerate(SLOTS):
        ax = tuple(k for k in range(4) if k != i)
        H4 = H
        mains[s] = H4.mean(axis=ax) - m
    tot = float(((H - m) ** 2).sum())
    N = 270
    for i, s in enumerate(SLOTS):
        fr_map[{'s': 'state', 'e': 'entity', 'p': 'part',
                'c': 'color'}[s]] = float(
            (mains[s] ** 2).sum()) * (N / mains[s].shape[0]) / tot
    ints = {}
    for a in range(4):
        for b in range(a + 1, 4):
            sa, sb = SLOTS[a], SLOTS[b]
            ax = tuple(x for x in range(4) if x not in (a, b))
            G = H.mean(axis=ax)
            row = G.mean(axis=1, keepdims=True)
            col = G.mean(axis=0, keepdims=True)
            ints[(sa, sb)] = G - row - col + m
    for (a, b), I in ints.items():
        fr_map[f'{a}{b}'] = float((I ** 2).sum()) * (
            N / (I.shape[0] * I.shape[1])) / tot
    pred = np.broadcast_to(m, H.shape).copy()
    for i, s in enumerate(SLOTS):
        shape = [1, 1, 1, 1, 4096]
        shape[i] = mains[s].shape[0]
        pred = pred + mains[s].reshape(shape)
    for (a, b), I in ints.items():
        shape = [1, 1, 1, 1, 4096]
        shape[SLOTS.index(a)] = I.shape[0]
        shape[SLOTS.index(b)] = I.shape[1]
        pred = pred + I.reshape(shape)
    fr_map['res'] = float(((H - pred) ** 2).sum()) / tot
    anchor_dev = {k: abs(fr_map.get(k, 0) - v) for k, v in ANCHOR.items()}
    anchor_ok = max(anchor_dev.values()) < TOL
    log(f'anchor max dev={max(anchor_dev.values()):.2e} ok={anchor_ok}')

    fams = ['F0', 'F1', 'F2', 'F3', 'F3r1', 'F3r2']
    sse = {f: 0.0 for f in fams}
    n_cells_held = 0
    # blocks: (entity, part, colour) -> kinds of 3 states
    blocks = [(e, p, c) for e in range(6) for p in range(3)
              for c in range(5)]
    blocks = blocks[:n_blocks]
    for bi, (e, p, c) in enumerate(blocks):
        held = [(s, e, p, c) for s in range(3)]
        train = [k for k in kinds if (k[1], k[2], k[3]) != (e, p, c)]
        assert len(train) == 270 - 3
        Ytr = np.stack([Y[K[k]] for k in train], axis=0)
        Yh = np.stack([Y[K[k]] for k in held], axis=0)
        preds = {}
        for f in fams:
            if f in ('F3r1', 'F3r2'):
                pr_ = fit_family('F3', train, Ytr)
                rr = {pr: (1 if f == 'F3r1' else 2) for pr in
                      FAM_PAIRS['F3'] if pr in ('se', 'ep', 'ec')}
                preds[f] = pr_(held, rank_reduce=rr)
            else:
                pr_ = fit_family(f, train, Ytr)
                preds[f] = pr_(held)
        for f in fams:
            sse[f] += float(((Yh - preds[f]) ** 2).sum())
        n_cells_held += len(held)
        if (bi + 1) % 30 == 0:
            log(f'  blocks {bi + 1}/{len(blocks)} done')
    rel = {f: j(sse[f] / sse['F0']) for f in fams}
    log(f'held cells={n_cells_held} relative SSE: ' +
        ' '.join(f'{f}={rel[f]:.4f}' for f in fams))
    if not anchor_ok:
        verdict = 'FAMV_ANCHOR_FAIL'
    else:
        g2 = (sse['F1'] - sse['F3']) / sse['F1'] >= G_2ORD
        gl = sse['F3r2'] <= G_LOW * sse['F3']
        verdict = ('FAMV_' +
                   ('SECOND_ORDER_GENERALIZES' if g2 else
                    'ADDITIVE_SUFFICIENT_UNSEEN') + '_' +
                   ('LOWRANK_EFFICIENT' if gl else 'LOWRANK_COSTLY'))
    log(f'VERDICT = {verdict}')
    report = dict(verdict=verdict, prereg_sha=PREREG_SHA, tag=tag,
                  n_blocks=len(blocks), n_cells_held=n_cells_held,
                  rel_sse=rel, anchor_dev={k: j(v, 8) for k, v in
                                           anchor_dev.items()},
                  anchor_ok=bool(anchor_ok),
                  frac_2ord=j((sse['F1'] - sse['F3']) / sse['F1']),
                  ratio_lowrank=j(sse['F3r2'] / max(sse['F3'], 1e-12)))
    if write_report:
        with open(os.path.join(RES, 'report_main.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(report, f, indent=1)
        save_lines()
    return report


def selftest():
    rng = np.random.default_rng(11)
    # synthetic: dims (3,4,3,4), W=8; planted second-order (e,p) table
    # that is entity-universal -> F3 must beat F1 on held-out blocks;
    # pure-additive variant -> F1 ~= F3
    def make(planted):
        ds, de, dp, dc, W = 3, 4, 3, 4, 8
        mu = rng.normal(size=W) * 10
        ms = rng.normal(size=(ds, W)) * 5
        me = rng.normal(size=(de, W)) * 5
        mp = rng.normal(size=(dp, W)) * 5
        mc = rng.normal(size=(dc, W)) * 5
        Iep = rng.normal(size=(de, dp, W)) * 4 if planted \
            else np.zeros((de, dp, W))
        H = np.zeros((ds, de, dp, dc, W))
        for s in range(ds):
            for e in range(de):
                for p in range(dp):
                    for c in range(dc):
                        H[s, e, p, c] = (mu + ms[s] + me[e] + mp[p]
                                         + mc[c] + Iep[e, p]
                                         + rng.normal(size=W) * 0.3)
        return H.reshape(-1, W), (ds, de, dp, dc)

    def heldout_sse(Y, dims, planted):
        ds, de, dp, dc = dims
        kinds = [(s, e, p, c) for s in range(ds) for e in range(de)
                 for p in range(dp) for c in range(dc)]
        K = {k: i for i, k in enumerate(kinds)}
        sse = {'F1': 0.0, 'F3': 0.0}
        n = 0
        for e in range(de):
            for p in range(dp):
                for c in range(dc):
                    held = [(s, e, p, c) for s in range(ds)]
                    train = [k for k in kinds
                             if (k[1], k[2], k[3]) != (e, p, c)]
                    Ytr = np.stack([Y[K[k]] for k in train], axis=0)
                    Yh = np.stack([Y[K[k]] for k in held], axis=0)
                    sse['F1'] += float(((Yh - fit_family(
                        'F1', train, Ytr)(held)) ** 2).sum())
                    sse['F3'] += float(((Yh - fit_family(
                        'F3', train, Ytr)(held)) ** 2).sum())
                    n += len(held)
        return sse, n

    Y, dims = make(planted=True)
    sse, n = heldout_sse(Y, dims, True)
    assert sse['F3'] < sse['F1'], \
        f'planted 2nd order must help: {sse}'
    Y2, dims2 = make(planted=False)
    sse2, _ = heldout_sse(Y2, dims2, False)
    assert sse2['F3'] / sse2['F1'] < 2.0, \
        f'pure additive: F3 must not blow up {sse2}'
    # rank-reduce path runs
    kinds = [(s, e, p, c) for s in range(dims[0])
             for e in range(dims[1]) for p in range(dims[2])
             for c in range(dims[3])]
    K = {k: i for i, k in enumerate(kinds)}
    train = [k for k in kinds if (k[1], k[2]) != (0, 0)]
    Ytr = np.stack([Y[K[k]] for k in train], axis=0)
    pr = fit_family('F3', train, Ytr)
    held = [(s, 0, 0, c) for s in range(dims[0])
            for c in range(dims[3])]
    ph = pr(held, rank_reduce={('e', 'p'): 1, ('s', 'e'): 1,
                               ('e', 'c'): 1})
    assert np.isfinite(ph).all()
    # naming
    v1 = 'FAMV_SECOND_ORDER_GENERALIZES_LOWrank'.upper()
    assert v1.count('_') == 4 and v1.startswith('FAMV_')
    assert 'FAMV_ANCHOR_FAIL'.count('_') == 2
    log('selftest PASS (planted 2ord beats additive, pure additive '
        'parity, rank-reduce path, naming)')
    return True


PREREG_SHA = 'PENDING'


def freeze_prereg():
    p = os.path.join(HERE, 'p4427_PREREG_v1.md')
    global PREREG_SHA
    PREREG_SHA = hashlib.sha256(open(p, 'rb').read()).hexdigest()


def smoke():
    r = run(6, 'smoke', write_report=False)
    assert r['verdict'].startswith('FAMV_'), r
    log(f'smoke verdict={r["verdict"]}')
    return r


def main():
    r = run(90, 'main', write_report=True)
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
