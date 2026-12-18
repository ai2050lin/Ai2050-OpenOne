# -*- coding: utf-8 -*-
"""P4274 direction x family semantic matrix: full bank, dual frame.

Extends the P4271 readout-signature census (top6 x 3 fams, cloze
frame) to the FULL direction bank (Vsh 12 + Vpr 36 + rand 6) on BOTH
frames:
  frame A (cloze): h31/hf from frozen captures, 252 rows, pre-gold
  frame B (disc):  states_gemma4.npy[31]/[33], 216 disc sentences,
                   sentence-final readout (post-gold)
Signature operator identical to P4271 pred(): delta = (X31@u)u added
to the final state, margin = gold - lse(other6 parents) via exact
gemma3 RMSNorm + tied lm_head rows (float64, zero GPU).
Gates: G_A anchor (P4271 census bit reproduction on frame A),
G_X cross-frame per-family Spearman rho vs permutation null,
G_R disc-frame extremal masking direction is a bank direction.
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

import p4077_gemmascale as P77          # noqa: E402
import p4266_reset as P66               # noqa: E402
import p4271_signature as P71           # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4274_dirmatrix')
SEED = 4274
P4271D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
P4266D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')
FAMS = ['家电', '乐器', '服装']
N_PERM = 2000


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def build_dirs(dim):
    """Full bank: Vsh 12 + Vpr 36 + rand0-4 (seed 4271 recipe) +
    rand13 (seed 4266). Order preserved from P4271 census for the
    shared subset."""
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    dirs = {}
    for k in range(6):                    # census order (P4271 verbatim)
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    rng = np.random.default_rng(4271)     # rand0-4 exact P4271 recipe
    for k in range(5):
        dirs[f'rand{k}'] = P66.ortho_rows(
            rng.standard_normal((1, dim)))[0]
    for k in range(6, Vsh.shape[0]):
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
    for k in range(Vpr.shape[0]):
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    rng4266 = np.random.default_rng(4266)
    dirs['rand13'] = P66.ortho_rows(
        rng4266.standard_normal((1, dim)))[0]
    assert len(dirs) == Vsh.shape[0] + Vpr.shape[0] + 6 == 54
    return dirs


def spearman_with_ties(a, b):
    """Rank correlation with explicit average ranks (P4252 lesson:
    never rely on enumeration-order-sensitive implementations)."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    # average ranks for ties via unique values
    def avg_rank(v):
        order = np.argsort(v)
        ranks = np.empty(len(v))
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return ranks
    ra, rb = avg_rank(a), avg_rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    if denom < 1e-12:
        return 0.0
    return float((ra * rb).sum() / denom)


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: spearman correctness on noiseless monotone data
    x = rng.standard_normal(50)
    assert abs(spearman_with_ties(x, x) - 1.0) < 1e-12, 'trap-A id'
    assert abs(spearman_with_ties(x, -x) + 1.0) < 1e-12, 'trap-A neg'
    y = 2.0 * x + 1.0
    assert abs(spearman_with_ties(x, y) - 1.0) < 1e-12, 'trap-A lin'
    # ties handled (constant column -> 0)
    assert abs(spearman_with_ties(x, np.zeros(50))) < 1e-12, \
        'trap-A ties'
    log('trap-A spearman PASS')
    # trap-B: frame-A anchor arithmetic on one frozen cell — recompute
    # Vsh0 (census) 家电 signature and compare bit-level to P4271
    _, e2g, es = P77.cloze_rows()
    z = np.load(os.path.join(P4266D, 'captures_A0.npz'))
    zf = np.load(os.path.join(P4271D, 'captures_final.npz'))
    assert [str(x) for x in z['ents']] == es
    assert [str(x) for x in zf['ents']] == es
    W7, norm_w, eps, cids = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(es, e2g)
    h31 = z['h31'].astype(np.float64)
    hf = zf['hf'].astype(np.float64)
    dirs = build_dirs(h31.shape[1])
    rep = json.load(open(os.path.join(P4271D, 'report_main.json'),
                         encoding='utf-8'))
    fam_mask = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    m0 = P71.margins_from_h(hf[rows], W7, norm_w, eps, gcol)
    for name in ('Vsh0', 'Vpr3'):
        u = dirs[name]
        c = h31 @ u
        hfp = hf.copy()
        hfp[rows] += c[rows, None] * u[None, :]
        m1 = P71.margins_from_h(hfp[rows], W7, norm_w, eps, gcol)
        dm = m1 - m0
        for g in FAMS:
            v = float(dm[fam_mask[g]].mean())
            ref = rep['results']['census'][name][g]
            dev = abs(v - ref)
            assert dev == 0.0, f'trap-B {name}x{g} dev={dev}'
    log('trap-B frame-A anchor bit reproduction PASS (Vsh0/Vpr3 x3)')
    # trap-C: disc gold grouping 72/72/72 and coverage
    import p4084_qwrite as P84
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    gcount = {}
    for k in keys:
        ent = k.split('|')[1]
        g = c2g[ent]
        gcount[g] = gcount.get(g, 0) + 1
    assert gcount == {'家电': 72, '乐器': 72, '服装': 72}, \
        f'trap-C disc groups {gcount}'
    assert set(gcount) <= set(P77.PARENTS), 'trap-C groups in PARENTS'
    log(f'trap-C disc grouping PASS {gcount}')
    # trap-D: null determinism (two FRESH generators, same seed)
    r1 = np.random.default_rng(SEED).permutation(10)
    r2 = np.random.default_rng(SEED).permutation(10)
    assert (r1 == r2).all(), 'trap-D seed'
    log('trap-D null seed PASS')
    log('selftest ALL PASS')


# ---------------------------------------------------------------- main

def run_main():
    t0 = time.time()
    _, e2g, es = P77.cloze_rows()
    z = np.load(os.path.join(P4266D, 'captures_A0.npz'))
    zf = np.load(os.path.join(P4271D, 'captures_final.npz'))
    h31A = z['h31'].astype(np.float64)
    hfA = zf['hf'].astype(np.float64)
    W7, norm_w, eps, cids = P71.load_model_arrays()
    rowsA, gcolA = P71.gold_index_vector(es, e2g)
    famA = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    dirs = build_dirs(h31A.shape[1])
    m0A = P71.margins_from_h(hfA[rowsA], W7, norm_w, eps, gcolA)

    def census_frame(X31, Xfin, rows, gold_idx, fam_masks, m0):
        out = {}
        for name, u in dirs.items():
            c = X31 @ u
            Xf = Xfin.copy()
            Xf[rows] += c[rows, None] * u[None, :]
            m1 = P71.margins_from_h(Xf[rows], W7, norm_w, eps,
                                    gold_idx)
            dm = m1 - m0
            out[name] = {g: float(dm[fam_masks[g]].mean())
                         for g in FAMS}
            log(f'{name:6s} ' + ' '.join(
                f'{g}={out[name][g]:+8.3f}' for g in FAMS))
        return out

    log('== frame A (cloze, 252 rows) ==')
    S_A = census_frame(h31A, hfA, rowsA, gcolA, famA, m0A)

    # ---- frame B (disc, sentence-final readout)
    import p4084_qwrite as P84
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    st = np.load(P66.ST_GEMMA, mmap_mode='r')
    X31B = np.asarray(st[31], dtype=np.float64)
    X33B = np.asarray(st[33], dtype=np.float64)
    assert X31B.shape == (216, h31A.shape[1])
    goldB = np.array([P77.PARENTS.index(c2g[k.split('|')[1]])
                      for k in keys])
    rowsB = np.arange(len(keys))
    famB = {g: goldB == P77.PARENTS.index(g) for g in FAMS}
    m0B = P71.margins_from_h(X33B, W7, norm_w, eps, goldB)
    log(f'frame B m0 mean={float(m0B.mean()):.4f} '
        f'(fam means: ' + ' '.join(
            f'{g}={float(m0B[famB[g]].mean()):.4f}' for g in FAMS) + ')')
    log('== frame B (disc, 216 rows) ==')
    S_B = census_frame(X31B, X33B, rowsB, goldB, famB, m0B)

    names = list(dirs.keys())
    raw = {'meta': {'phase': SEED},
           'm0_disc_mean': float(m0B.mean()),
           'S_A': S_A, 'S_B': S_B, 'names': names}
    json.dump(raw, open(os.path.join(RES, 'report_raw.json'), 'w',
                        encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- G_A anchor: census subset vs frozen P4271 report
    rep = json.load(open(os.path.join(P4271D, 'report_main.json'),
                         encoding='utf-8'))
    cenA = rep['results']['census']
    shared = [n for n in cenA if n in dirs]
    max_dev = 0.0
    for n in shared:
        for g in FAMS:
            max_dev = max(max_dev, abs(S_A[n][g] - cenA[n][g]))
    g_a = bool(max_dev == 0.0)
    log(f'G_A anchor: {len(shared)} shared dirs x3 fams, '
        f'max_dev={max_dev:.2e} -> {g_a}')

    # ---- G_X cross-frame per-family Spearman + permutation null
    gx = {}
    for g in FAMS:
        a = np.array([S_A[n][g] for n in names])
        b = np.array([S_B[n][g] for n in names])
        rho = spearman_with_ties(a, b)
        r = np.random.default_rng(SEED)
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            null[i] = spearman_with_ties(a, b[r.permutation(len(b))])
        p = float((null >= rho).mean())
        q95 = float(np.quantile(null, 0.95))
        gx[g] = {'rho': rho, 'p_one_sided': p, 'null95': q95,
                 'pass': bool(rho > q95)}
        log(f'G_X {g}: rho={rho:+.3f} null95={q95:+.3f} '
            f'p={p:.4f} pass={gx[g]["pass"]}')
    g_x = bool(all(gx[g]['pass'] for g in FAMS))

    # ---- G_R disc extremal direction per family is bank direction
    gr = {}
    for g in FAMS:
        b = {n: S_B[n][g] for n in names}
        argmin = min(b, key=b.get)
        gr[g] = {'argmin_S': argmin, 'S': b[argmin],
                 'is_bank': not argmin.startswith('rand')}
        log(f'G_R {g}: extremal masking dir={argmin} '
            f'S={b[argmin]:+.3f} is_bank={gr[g]["is_bank"]}')
    g_r = bool(all(gr[g]['is_bank'] for g in FAMS))

    gates = {'G_A': g_a, 'G_X': g_x, 'G_R': g_r}
    if g_a and g_x and g_r:
        verdict = 'SIGNATURE_MATRIX_FRAME_GENERAL'
    elif g_a and g_x:
        verdict = 'MATRIX_EXTENDED_X_PASS_R_FAIL'
    elif g_a:
        verdict = 'FRAME_BOUND_SIGNATURE'
    else:
        verdict = 'ANCHOR_FAIL'
    log(f'gates: {gates} -> {verdict}')

    # secondary: extremal pair positions cross-frame + rand separation
    sec = {'extremal': {}, 'rand_max_abs': {}, 'bank_max_abs': {}}
    for fr, S in (('A', S_A), ('B', S_B)):
        for g in FAMS:
            b = {n: S[n][g] for n in names}
            sec['extremal'][f'{fr}_{g}'] = {
                'argmin': min(b, key=b.get),
                'S': min(b.values()),
                'argmax': max(b, key=b.get), 'S_max': max(b.values())}
            sec['rand_max_abs'][f'{fr}_{g}'] = max(
                abs(b[n]) for n in names if n.startswith('rand'))
            sec['bank_max_abs'][f'{fr}_{g}'] = max(
                abs(b[n]) for n in names if not n.startswith('rand'))
    # cross-frame position of the P4271 blind pair Vpr3 x 家电
    sec['blind_pair_rank_disc'] = {
        g: int(sorted(names, key=lambda n: S_B[n][g]).index('Vpr3') + 1)
        for g in FAMS}

    out = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
           'G_A_max_dev': max_dev, 'G_X': gx, 'G_R': gr,
           'secondary': sec, 'elapsed': time.time() - t0}
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s verdict={verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
