# -*- coding: utf-8 -*-
"""P4045: (A) common-direction-removed INV1 curve robustness,
(B) cause of GLM's weak frame-to-frame alignment (zero GPU).

Arm A: subtract the cross-class mean operator direction per layer,
recompute INV1(L) and the closed/decoupled gap (G-H1).
Arm B: frame-pair alignment symmetry on 4024's five frames
(shared trunk, suffix-only differences) -> weak alignment is the
frame-conditioning rotation (P4022 ~90 deg), not surface mismatch
(G-H2). G-H3: consistency trap vs 4042 curves.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4045_aligncause'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC42 = ROOT / 'tests/glm5/result/p4042_lanat'
CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
          '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '打击乐器', '管乐器', '键盘乐器']
FRAMES = ['Q0', 'NEUT', 'FILL', 'ASRT', 'COMM']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_4042_inputs():
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys24 = sorted(mat24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    e2c = {p['e']: p['c'] for p in mat24['pairs']}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    c2g = mat30['c2g']
    classes = sorted(c2g)
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    return st24, keys24, st30, keys30, c2g, classes, ce


def curves_all(st24, keys24, st30, keys30, c2g, classes, ce):
    """Returns ent_op[L][c], op_c[L][c] (not normalized)."""
    i24 = {k: i for i, k in enumerate(keys24)}
    i30 = {k: i for i, k in enumerate(keys30)}
    nL = st24.shape[0]
    ent, ops = {}, {}
    for L in range(nL):
        h24 = np.asarray(st24[L], dtype=np.float64)
        h30 = np.asarray(st30[L], dtype=np.float64)
        ent[L] = {}
        ops[L] = {}
        for c in classes:
            d = np.mean([h24[i24[f'Q0ISA|{e}']] - h24[i24[f'Q0BASE|{e}']]
                         for e in ce[c]], axis=0)
            ent[L][c] = d
            ops[L][c] = (h30[i30[f'CISA|{c}|{c2g[c]}']]
                         - h30[i30[f'CBASE|{c}|{c}']])
    return ent, ops


def inv1_curves(ent, ops, classes, common_removed=False):
    nL = len(ent)
    curves = {c: [] for c in classes}
    for L in range(nL):
        ec = {c: ent[L][c] for c in classes}
        oc = {c: ops[L][c] for c in classes}
        if common_removed:
            e_bar = np.mean([ec[c] for c in classes], axis=0)
            o_bar = np.mean([oc[c] for c in classes], axis=0)
            ec = {c: ec[c] - e_bar for c in classes}
            oc = {c: oc[c] - o_bar for c in classes}
        for c in classes:
            e = ec[c]
            e = e / max(np.linalg.norm(e), 1e-12)
            curves[c].append(cos(e, oc[c]))
    return {c: np.array(v) for c, v in curves.items()}


def gap_stats(curves):
    cm = np.median([curves[c] for c in CLOSED], axis=0)
    dm = np.median([curves[c] for c in DECOUPLED], axis=0)
    gap = cm - dm
    return gap, float(np.median(gap[30:]))


def frame_alignment_matrix(st24, keys24, e2c, classes, ce):
    """Per-layer frame-pair alignment of frame ops (GLM, 4024)."""
    idx = {k: i for i, k in enumerate(keys24)}
    pairs = list(itertools.combinations(FRAMES, 2))
    nL = st24.shape[0]
    mat = {f'{a}-{b}': [] for a, b in pairs}
    for L in range(nL):
        h = np.asarray(st24[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        fops = {}
        for f in FRAMES:
            v = []
            for c in classes:
                isa = [idx[f'{f}ISA|{e}'] for e in ce[c]]
                base = [idx[f'{f}BASE|{e}'] for e in ce[c]]
                v.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
            fops[f] = np.mean(v, axis=0)
        for a, b in pairs:
            mat[f'{a}-{b}'].append(cos(fops[a], fops[b]))
    return mat, pairs


def surface_overlap():
    """Trunk-token overlap across the five frames (4024)."""
    mat = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    heads = {}
    for f in FRAMES:
        heads[f] = S[f'{f}ISA|三角铁']
    trunks = {}
    for f in FRAMES:
        s = heads[f]
        assert s.startswith('三角铁是一种乐器'), s
        trunks[f] = '三角铁是一种乐器'
    all_same = len(set(trunks.values())) == 1
    tails = {f: heads[f][len('三角铁是一种乐器'):] for f in FRAMES}
    return {'trunk_shared': all_same, 'tails': tails}


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(45)
    hid, ncls = 16, 6
    # trap 1: common direction removal recovers class-specific coupling
    common = rng.normal(size=hid)
    spec = [rng.normal(size=hid) for _ in range(ncls)]
    ent = {0: {f'c{i}': spec[i] + common for i in range(ncls)}}
    ops = {0: {f'c{i}': spec[i] - common for i in range(ncls)}}
    cur0 = inv1_curves(ent, ops, [f'c{i}' for i in range(ncls)],
                       common_removed=False)
    cur1 = inv1_curves(ent, ops, [f'c{i}' for i in range(ncls)],
                       common_removed=True)
    # after removal: ent' = spec, op' = spec -> cos = 1 (up to norm)
    assert all(v[0] > 0.99 for v in cur1.values()), cur1
    # before removal: polluted by common
    assert any(v[0] < 0.99 for v in cur0.values())
    log('trap1 ok')
    # trap 2: translation invariance of differences (subtracting the
    # same vector v from all rows leaves pairwise differences intact)
    X = rng.normal(size=(20, hid))
    v = rng.normal(size=hid)
    D1 = X[:10] - X[10:]
    D2 = (X + v)[:10] - (X + v)[10:]
    assert np.abs(D1 - D2).max() < 1e-9
    log('trap2 ok')
    # trap 3: cos identities
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    # trap 4: key completeness
    keys24 = sorted(json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))['sentences'].keys())
    assert len(keys24) == 360
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    assert st24.shape == (40, 360, 4096)
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    st24, keys24, st30, keys30, c2g, classes, ce = load_4042_inputs()
    ent, ops = curves_all(st24, keys24, st30, keys30, c2g, classes, ce)

    # G-H3: original curves consistency trap vs 4042 report
    ref = json.loads((SRC42 / 'report_main.json').read_text(
        encoding='utf-8'))['curves']
    orig = inv1_curves(ent, ops, classes, common_removed=False)
    diffs = [abs(float(orig[c][L]) - ref[c][L])
             for c in classes for L in range(len(orig[c]))]
    max_d = float(max(diffs))
    g_h3 = bool(max_d < 1e-6)

    # G-H1: common-direction-removed gap retention
    prim = inv1_curves(ent, ops, classes, common_removed=True)
    gap0, deep0 = gap_stats(orig)
    gap1, deep1 = gap_stats(prim)
    g_h1 = bool(deep1 >= 0.5 * deep0)

    # G-H2: frame alignment symmetry + weak-level domain
    mat, pairs = frame_alignment_matrix(st24, keys24, None, classes, ce)
    Ls = st24.shape[0]
    q0_pairs = [f'{a}-{b}' for a, b in pairs
                if (a == 'Q0') != (b == 'Q0')]
    ss_pairs = [f'{a}-{b}' for a, b in pairs
                if a != 'Q0' and b != 'Q0']

    def med_over(mat_, keys_, lo, hi):
        vals = [float(np.median(mat_[k][lo:hi])) for k in keys_]
        return float(np.median(vals))
    q0_med = med_over(mat, q0_pairs, 25, Ls)
    ss_med = med_over(mat, ss_pairs, 25, Ls)
    all_deep_med = med_over(mat, [f'{a}-{b}' for a, b in pairs], 25, Ls)
    g_h2 = bool(abs(ss_med - q0_med) < 0.10
                and 0.0 <= all_deep_med <= 0.35)
    surf = surface_overlap()

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'frames': FRAMES},
        'g_h3_max_diff': max_d,
        'gap_deep_orig': deep0, 'gap_deep_common_removed': deep1,
        'gap_curves': {'orig': [round(float(x), 6) for x in gap0],
                       'common_removed': [round(float(x), 6) for x in gap1]},
        'frame_align_deep_med_q0suffix': q0_med,
        'frame_align_deep_med_suffixsuffix': ss_med,
        'frame_align_deep_med_all': all_deep_med,
        'surface': surf,
        'gates': {'G-H1': g_h1, 'G-H2': g_h2, 'G-H3': g_h3},
    }
    n = sum(report['gates'].values())
    report['verdict'] = ('ALIGNCAUSE_PASS' if n == 3 else
                         'ALIGNCAUSE_PARTIAL' if n == 2 else
                         'ALIGNCAUSE_REJECT' if n <= 1 and g_h3 else
                         'PIPELINE_ERROR_GH3_FAIL')
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'g_h3_diff={max_d:.2e} deep_gap orig={deep0:.3f} '
        f'common_removed={deep1:.3f}')
    log(f'frame deep med: q0-suf={q0_med:.3f} suf-suf={ss_med:.3f} '
        f'all={all_deep_med:.3f} trunk_shared={surf["trunk_shared"]}')
    log(f'gates={report["gates"]} verdict={report["verdict"]}')
    log(f'report -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
