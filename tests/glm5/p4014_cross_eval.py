# -*- coding: utf-8 -*-
"""P4014: cross-fidelity matrix of C1 class operators (LRE-style).

16x16 isa fidelity matrix F[i,j] = mu_cos(operator_i, true deltas of
class j lockbox entities). Tests the "coarse-grained attribute
extractor" hypothesis borrowed from the LRE line (Phase 4013).

Materials: P4007 materials.json (sha ea80f6a8f8dd3698) -- ALREADY
OPENED in P4007; no blind-exam claim here, gates preregistered only.

Prereg: research/glm5/docs/P4014_CROSS_EVAL_PREREG_v1.md
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p4012_t3_exam import capture_states       # noqa: E402  (reuse)

SRC = Path('tests/glm5/result/p4007_t2_composite_exam')
OUT = Path('tests/glm5/result/p4014_cross_eval')
OUT.mkdir(parents=True, exist_ok=True)
MAT_SHA = 'ea80f6a8f8dd3698'
N_LAYERS = 40
MAIN_LAYER = 34
GATE_X1_GAP = 0.10
GATE_X2_GAP = 0.05
N_PERM = 2000
RNG_SEED = 40141


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def fidelity(op, deltas):
    return mu_cos(np.tile(op, (len(deltas), 1)), deltas)


# -------------------------------------------------------------- pipeline
def run_pipeline(mat, states, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    fit = mat['fit']
    lock = ([{'e': d['e'], 'c': d['c'], 'g': d['g']} for d in fit]
            if smoke else mat['lock'])
    dk = 'D|' if smoke else 'DL|'

    classes = sorted({d['c'] for d in fit})
    c2g = {d['c']: d['g'] for d in fit}
    g2doms = sorted(set(c2g.values()))

    # operators: fit-entity delta per class (P4007 conservative)
    ops = {c: S[f'D|{d["e"]}|{d["g"]}'] - S[f'E|{d["e"]}|{d["c"]}']
           for d in fit for c in [d['c']]}

    # true deltas per class (lockbox entities; smoke = fit self-eval)
    delta = {c: [] for c in classes}
    for d in lock:
        delta[d['c']].append(
            S[f'{dk}{d["e"]}|{d["g"]}'] - S[f'E|{d["e"]}|{d["c"]}'])
    delta = {c: np.stack(v) for c, v in delta.items()}

    k = len(classes)
    F = np.zeros((k, k))
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            F[i, j] = fidelity(ops[ci], delta[cj])
    res = {'F_matrix': F.tolist(),
           'classes': classes,
           'class_domain': [c2g[c] for c in classes]}

    diag = np.diag(F).copy()
    off = F[~np.eye(k, dtype=bool)]
    obs_gap = float(diag.mean() - off.mean())
    res['x1_diag_mean'] = float(diag.mean())
    res['x1_offdiag_mean'] = float(off.mean())
    res['x1_gap'] = obs_gap

    if not smoke:
        rng = np.random.default_rng(RNG_SEED)
        # null = reassign operators to random classes: permute ROWS
        # ONLY. (Permuting rows+cols keeps the diagonal set invariant
        # -- degenerate null, p==1 by construction; smoke-v1 trap.)
        cnt = 0
        for _ in range(N_PERM):
            p = rng.permutation(k)
            fp = F[p, :]
            d_ = np.diag(fp).mean()
            o_ = fp[~np.eye(k, dtype=bool)].mean()
            if d_ - o_ >= obs_gap:
                cnt += 1
        p_x1 = (cnt + 1) / (N_PERM + 1)
        res['g_X1'] = {'gap': obs_gap, 'p_perm': p_x1,
                       'pass': bool(obs_gap >= GATE_X1_GAP
                                    and p_x1 < 0.05)}

        # domain block structure: within vs cross domain offdiag
        w, x = [], []
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                if c2g[classes[i]] == c2g[classes[j]]:
                    w.append(F[i, j])
                else:
                    x.append(F[i, j])
        w_med, x_med = float(np.median(w)), float(np.median(x))
        obs2 = w_med - x_med
        pairs = np.array(w + x)
        n_w = len(w)
        cnt2 = 0
        for _ in range(N_PERM):
            idx = rng.permutation(len(pairs))
            if np.median(pairs[idx[:n_w]]) \
                    - np.median(pairs[idx[n_w:]]) >= obs2:
                cnt2 += 1
        p_x2 = (cnt2 + 1) / (N_PERM + 1)
        res['g_X2'] = {'within_med': w_med, 'cross_med': x_med,
                       'gap': obs2, 'p_perm': p_x2,
                       'pass': bool(obs2 >= GATE_X2_GAP and p_x2 < 0.05)}

        # 4x4 domain block means (offdiag entries)
        blocks = {}
        for g1 in g2doms:
            for g2 in g2doms:
                v = [F[i, j] for i in range(k) for j in range(k)
                     if i != j and c2g[classes[i]] == g1
                     and c2g[classes[j]] == g2]
                if v:
                    blocks[f'{g1}->{g2}'] = float(np.mean(v))
        res['domain_block_mean'] = blocks

        # top-10 offdiag pairs
        pairs_all = sorted(
            ((float(F[i, j]), classes[i], classes[j],
              c2g[classes[i]], c2g[classes[j]])
             for i in range(k) for j in range(k) if i != j),
            reverse=True)
        res['top10_offdiag'] = [
            {'f': f, 'op': o, 'target': t, 'dom_op': d1, 'dom_t': d2}
            for f, o, t, d1, d2 in pairs_all[:10]]

        # verdict
        if res['g_X1']['pass'] and res['g_X2']['pass']:
            res['verdict'] = 'DOMAIN_GRAIN_EXTRACTOR'
        elif res['g_X1']['pass']:
            res['verdict'] = 'CLASS_GRAIN_SPECIFIC'
        else:
            res['verdict'] = 'NO_INTERCHANGE'

    # ---- attr 32x32 descriptive ---------------------------------------
    fit_attr = [a for a in mat['attr_pairs'] if a['fit']]
    lock_attr = (fit_attr if smoke
                 else [a for a in mat['attr_pairs'] if not a['fit']])
    ak = 'A|' if smoke else 'AL|'
    ops_a = {(a['c'], a['p']): S[f'A|{a["e"]}|{a["p"]}']
             - S[f'E|{a["e"]}|{a["c"]}'] for a in fit_attr}
    cw_list = sorted(ops_a.keys())
    delta_a = {cw: [] for cw in cw_list}
    for a in lock_attr:
        delta_a[(a['c'], a['p'])].append(
            S[f'{ak}{a["e"]}|{a["p"]}'] - S[f'E|{a["e"]}|{a["c"]}'])
    ka = len(cw_list)
    Fa = np.zeros((ka, ka))
    for i, cwi in enumerate(cw_list):
        for j, cwj in enumerate(cw_list):
            Fa[i, j] = fidelity(ops_a[cwi], np.stack(delta_a[cwj]))
    dia = np.diag(Fa).mean()
    offa = Fa[~np.eye(ka, dtype=bool)].mean()
    # same-class block (attr words of one class)
    same, diff = [], []
    for i in range(ka):
        for j in range(ka):
            if i == j:
                continue
            (same if cw_list[i][0] == cw_list[j][0] else diff).append(
                Fa[i, j])
    res['attr_matrix'] = {
        'k': ka, 'diag_mean': float(dia),
        'offdiag_mean': float(offa),
        'same_class_offdiag_med': float(np.median(same)),
        'diff_class_offdiag_med': float(np.median(diff)),
        'n_same': len(same), 'n_diff': len(diff)}
    return res


# -------------------------------------------------------------- modes
def selftest():
    assert abs(mu_cos(np.array([[1.0, 0.0]]),
                      np.array([[1.0, 0.0]])) - 1.0) < 1e-9
    assert abs(mu_cos(np.array([[1.0, 0.0]]),
                      np.array([[0.0, 1.0]]))) < 1e-9
    # synthetic fidelity matrix: diag dominant
    rng = np.random.default_rng(0)
    ops = rng.normal(size=(4, 8))
    deltas = []
    for i in range(4):
        base = ops[i] + 0.1 * rng.normal(size=(3, 8))
        deltas.append(base)
    F = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            F[i, j] = fidelity(ops[i], deltas[j])
    assert np.diag(F).mean() - F[~np.eye(4, dtype=bool)].mean() > 0.5
    # row-only permutation null on synthetic diag-dominant matrix:
    # p must be small (row+col permutation would give p==1 degenerate)
    rngx = np.random.default_rng(5)
    Fx = np.full((8, 8), 0.1)
    np.fill_diagonal(Fx, 0.9)
    gapx = 0.8
    cntx = 0
    for _ in range(500):
        p = rngx.permutation(8)
        fpx = Fx[p, :]
        if np.diag(fpx).mean() - fpx[~np.eye(8, dtype=bool)].mean() \
                >= gapx:
            cntx += 1
    assert (cntx + 1) / 501 < 0.05, (cntx + 1) / 501
    # permutation determinism
    a1 = np.random.default_rng(7).permutation(10)
    a2 = np.random.default_rng(7).permutation(10)
    assert (a1 == a2).all()
    h = sha256(SRC / 'materials.json')[:16]
    assert h == MAT_SHA, f'materials hash drift: {h}'
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    assert len(mat['fit']) == 16 and len(mat['lock']) == 48
    assert len({d['c'] for d in mat['fit']}) == 16
    print('selftest ok', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        fe = {d['e'] for d in mat['fit']}
        keep = []
        for k in keys:
            parts = k.split('|')
            if parts[0] in ('L', 'AC'):
                keep.append(k)
            elif parts[1] in fe:
                keep.append(k)
        keys = sorted(set(keep))
        assert len(keys) < 200
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states, lr1, lr2 = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), \
        states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = run_pipeline(mat, states, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys),
                   'materials_sha': MAT_SHA,
                   'materials_note': 'P4007 materials (opened 4007); '
                                     'no blind claim, gates prereg only',
                   'engine_sha': '85668be7527cf70d',
                   'prereg': 'P4014_CROSS_EVAL_PREREG_v1.md',
                   'main_layer': MAIN_LAYER,
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    show = ['verdict', 'x1_diag_mean', 'x1_offdiag_mean', 'x1_gap',
            'g_X1', 'g_X2', 'domain_block_mean', 'attr_matrix',
            'top10_offdiag']
    print(json.dumps({k: res.get(k) for k in show},
                     ensure_ascii=False, indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
