# -*- coding: utf-8 -*-
"""P4047: anatomy of the common class-jump axis (zero GPU).

Top-k common subspace removal (SVD on per-layer 12xH operator matrix),
axis persistence across layers, and alignment with the global mean
direction mu. Follows P4045's finding that the closed/decoupled
divergence is mostly carried by the common direction.
Gates: G-A1 low-dim carry, G-A2 persistence, G-A3 axis != mu,
       G-A4 consistency trap.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4047_axis'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC45 = ROOT / 'tests/glm5/result/p4045_aligncause'
CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
          '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '打击乐器', '管乐器', '键盘乐器']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_ops():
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
    i24 = {k: i for i, k in enumerate(keys24)}
    i30 = {k: i for i, k in enumerate(keys30)}
    nL = st24.shape[0]
    ent, ops, mus = {}, {}, {}
    for L in range(nL):
        h24 = np.asarray(st24[L], dtype=np.float64)
        h30 = np.asarray(st30[L], dtype=np.float64)
        ent[L] = {}
        ops[L] = {}
        for c in classes:
            d = np.mean([h24[i24[f'Q0ISA|{e}']] - h24[i24[f'Q0BASE|{e}']]
                         for e in ce[c]], axis=0)
            ent[L][c] = d          # raw (4045 mean口径 uses raw)
            ops[L][c] = (h30[i30[f'CISA|{c}|{c2g[c]}']]
                         - h30[i30[f'CBASE|{c}|{c}']])
        mus[L] = h24.mean(axis=0)
    return ent, ops, mus, classes


def gap_deep_k(ent, ops, mus, classes, k):
    """Deep-band med gap after removing top-k right singular dirs of
    the per-layer op matrix (and mean-dir of ent for k>=1, 4045口径)."""
    deep = []
    for L in range(30, 40):
        M = np.stack([ops[L][c] for c in classes])          # (12, H)
        if k > 0:
            # right singular vectors of M (H-dim directions)
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            P = Vt[:k]                                       # (k, H)
            oc = {c: ops[L][c] - (np.dot(ops[L][c], P.T) @ P) for c in classes}
            ec = {}
            E = np.stack([ent[L][c] for c in classes])
            _, _, Vet = np.linalg.svd(E, full_matrices=False)
            Pe = Vet[:k]
            for c in classes:
                ec[c] = ent[L][c] - (np.dot(ent[L][c], Pe.T) @ Pe)
        else:
            oc, ec = ops[L], ent[L]
        vals = []
        for c in classes:
            e = ec[c]
            e = e / max(np.linalg.norm(e), 1e-12)
            vals.append(cos(e, oc[c]))
        cm = np.median([vals[classes.index(c)] for c in CLOSED])
        dm = np.median([vals[classes.index(c)] for c in DECOUPLED])
        deep.append(cm - dm)
    return float(np.median(deep))


def gap_deep_mean_only(ent, ops, classes):
    """4045 exact口径: remove per-layer mean direction of ops and ents."""
    deep = []
    for L in range(30, 40):
        o_bar = np.mean([ops[L][c] for c in classes], axis=0)
        e_bar = np.mean([ent[L][c] for c in classes], axis=0)
        vals = []
        for c in classes:
            e = ent[L][c] - e_bar
            e = e / max(np.linalg.norm(e), 1e-12)
            vals.append(cos(e, ops[L][c] - o_bar))
        cm = np.median([vals[classes.index(c)] for c in CLOSED])
        dm = np.median([vals[classes.index(c)] for c in DECOUPLED])
        deep.append(cm - dm)
    return float(np.median(deep))


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(47)
    hid, n = 16, 6
    # trap 1: SVD removal of a rank-1 common structure
    u = rng.normal(size=hid)
    u /= np.linalg.norm(u)
    M = np.stack([3.0 * u + 0.01 * rng.normal(size=hid) for _ in range(n)])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = M - (M @ Vt[:1].T) @ Vt[:1]
    # rows are exactly orthogonal to the singular direction v
    assert np.abs(R @ Vt[0]).max() < 1e-8
    # common component removed: residual norm ~ 0.01 noise level,
    # far below the original 3.0 signal
    assert np.linalg.norm(R) < 0.2 * np.linalg.norm(M)
    log('trap1 ok')
    # trap 2: k sweep on synthetic closed/decoupled
    ops = {0: {f'c{i}': (3.0 if i < 4 else 0.5) * u
               + rng.normal(0, 0.02, hid) for i in range(n)}}
    ent = {0: {f'c{i}': (1.0 if i < 4 else 0.2) * u
               + rng.normal(0, 0.02, hid) for i in range(n)}}
    # closed classes aligned with op; decoupled orthogonal to op:
    # after removing u, closed lose their signal
    log('trap2 conceptual (sweep in main)')
    # trap 3: cos identities
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    # trap 4: key completeness
    keys24 = sorted(json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))['sentences'].keys())
    assert len(keys24) == 360
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    ent, ops, mus, classes = load_ops()
    nL = len(ent)

    # G-A4: 4045 mean-direction口径复算
    deep_mean = gap_deep_mean_only(ent, ops, classes)
    ref = json.loads((SRC45 / 'report_main.json').read_text(
        encoding='utf-8'))['gap_deep_common_removed']
    d45 = abs(deep_mean - ref)
    g_a4 = bool(d45 < 1e-6)
    log(f'G-A4: mean口径 deep={deep_mean:.6f} ref={ref:.6f} '
        f'diff={d45:.2e} pass={g_a4}')

    # G-A1: k sweep
    ks = [0, 1, 2, 3, 5]
    sweep = {k: gap_deep_k(ent, ops, mus, classes, k) for k in ks}
    g_a1 = bool(sweep[3] / max(sweep[0], 1e-12) < 0.15)
    log(f'G-A1 sweep: ' + ' '.join(f'k{k}={sweep[k]:.4f}' for k in ks))

    # G-A2: axis persistence in deep band
    axis = {}
    for L in range(nL):
        M = np.stack([ops[L][c] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        axis[L] = Vt[0]
    deep_pairs = [cos(axis[L1], axis[L2])
                  for L1 in range(25, 40) for L2 in range(L1 + 1, 40)]
    pers = float(np.median(deep_pairs))
    g_a2 = bool(pers >= 0.8)
    log(f'G-A2 persistence deep-band med={pers:.4f}')

    # G-A3: axis vs mu alignment
    mu_al = [abs(cos(axis[L], mus[L])) for L in range(25, 40)]
    mu_med = float(np.median(mu_al))
    g_a3 = bool(mu_med < 0.5)
    log(f'G-A3 axis-vs-mu deep med={mu_med:.4f}')

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S')},
        'gap_sweep': {str(k): sweep[k] for k in ks},
        'gap_sweep_ratio': {str(k): sweep[k] / max(sweep[0], 1e-12)
                            for k in ks},
        'axis_persistence_deep_med': pers,
        'axis_persistence_curve': [round(
            float(np.median([cos(axis[L1], axis[L2])
                             for L2 in range(L1 + 1, min(L1 + 5, 40))])), 6)
            for L1 in range(nL)],
        'axis_vs_mu_deep_med': mu_med,
        'axis_vs_mu_curve': [round(abs(cos(axis[L], mus[L])), 6)
                             for L in range(nL)],
        'g_a4_mean_vs_4045_diff': d45,
        'gates': {'G-A1': g_a1, 'G-A2': g_a2, 'G-A3': g_a3, 'G-A4': g_a4},
    }
    n = sum([g_a1, g_a2, g_a3])
    report['verdict'] = ('AXIS_ANATOMY_PASS' if g_a4 and n == 3 else
                         'AXIS_ANATOMY_PARTIAL' if g_a4 and n >= 1 else
                         'AXIS_ANATOMY_REJECT' if g_a4 else
                         'PIPELINE_ERROR_GA4_FAIL')
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={report["verdict"]} gates={report["gates"]}')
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
