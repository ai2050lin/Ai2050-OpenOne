# -*- coding: utf-8 -*-
"""P4049: cross-frame stability of the common class-jump axis (zero GPU).

Rebuild the axis from the 4020 family (T1/T2/T3 templates, ISA-BASE
entity-level diffs, different vocab) and align it layer-wise with the
4024/4030 family axis (4047口径). Gates: G-C1 |cos| stability,
G-C2 signed consistency, G-C3 4047 consistency trap, G-C4 random trap.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4049_xframe'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC47 = ROOT / 'tests/glm5/result/p4047_axis'


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_ops_2430():
    """4047口径: per-layer 12xH class-level CISA-CBASE matrix."""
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
    ops = {}
    for L in range(nL):
        h30 = np.asarray(st30[L], dtype=np.float64)
        ops[L] = {c: (h30[i30[f'CISA|{c}|{c2g[c]}']]
                      - h30[i30[f'CBASE|{c}|{c}']]) for c in classes}
    return ops, classes


def load_diffs_20():
    """4020 entity-level ISA-BASE diffs and class-level aggregation."""
    mat = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    st = np.load(SRC20 / 'states_all_layers.npy', mmap_mode='r')
    i20 = {k: i for i, k in enumerate(keys)}
    nL = st.shape[0]
    nD = len(mat['pairs'])
    diffs, meta = {}, []
    for j, pr in enumerate(mat['pairs']):
        meta.append((pr['e'], pr['c'], pr['g'], pr['tpl']))
    def key(kind, e, tail, tpl):
        return f'{tpl}{kind}|{e}|{tail}'
    classes = sorted({c for _, c, _, _ in meta})
    for L in range(nL):
        h = np.asarray(st[L], dtype=np.float64)
        D = np.empty((nD, h.shape[1]), dtype=np.float64)
        for j, (e, c, g, tpl) in enumerate(meta):
            D[j] = (h[i20[key('ISA', e, g, tpl)]]
                    - h[i20[key('BASE', e, c, tpl)]])
        diffs[L] = D
    return diffs, meta, classes


def axis_of(M):
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[0].astype(np.float64)


def selftest():
    log('selftest begin')
    rng = np.random.default_rng(49)
    H = 64
    # trap 1: SVD top axis of a noisy shared-direction matrix is stable
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    M1 = np.stack([2.0 * u + 0.01 * rng.normal(size=H) for _ in range(108)])
    M2 = np.stack([1.5 * u + 0.01 * rng.normal(size=H) for _ in range(60)])
    # SVD sign is arbitrary -> compare via |cos|
    assert abs(abs(cos(axis_of(M1), axis_of(M2))) - 1) < 0.05
    log('trap1 ok')
    # trap 2: orthogonal shared directions give |cos| ~ 0
    v = rng.normal(size=H)
    v -= (np.dot(v, u) / np.linalg.norm(u)) * u
    v /= np.linalg.norm(v)
    M3 = np.stack([2.0 * v + 0.01 * rng.normal(size=H) for _ in range(108)])
    assert abs(cos(axis_of(M1), axis_of(M3))) < 0.2
    log('trap2 ok')
    # trap 3: 4020 key completeness (216 sentences, ISA/BASE paired)
    mat = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = set(mat['sentences'].keys())
    for pr in mat['pairs']:
        assert f"{pr['tpl']}ISA|{pr['e']}|{pr['g']}" in keys
        assert f"{pr['tpl']}BASE|{pr['e']}|{pr['c']}" in keys
    assert len(keys) == 216
    # trap 4: 4047 consistency of the 2430 axis
    ops, classes = load_ops_2430()
    axis = {L: axis_of(np.stack([ops[L][c] for c in classes]))
            for L in range(40)}
    pairs = [cos(axis[L1], axis[L2])
             for L1 in range(25, 40) for L2 in range(L1 + 1, 40)]
    pers = float(np.median(pairs))
    ref = json.loads((SRC47 / 'report_main.json').read_text(
        encoding='utf-8'))['axis_persistence_deep_med']
    d = abs(pers - ref)
    assert d < 1e-6, f'trap4 fail {pers} vs {ref}'
    log(f'trap4 ok (pers={pers:.6f})')
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    t0 = time.time()
    ops, classes = load_ops_2430()
    axis2430 = {L: axis_of(np.stack([ops[L][c] for c in classes]))
                for L in range(40)}
    diffs, meta, classes20 = load_diffs_20()
    log(f'4020: {len(meta)} diffs, {len(classes20)} parent classes')
    axis20 = {L: axis_of(diffs[L]) for L in range(40)}
    # class-level auxiliary口径
    axis20c = {}
    for L in range(40):
        rows = [np.mean([diffs[L][j] for j, m2 in enumerate(meta)
                         if m2[1] == c], axis=0) for c in classes20]
        axis20c[L] = axis_of(np.stack(rows))

    # random-direction null vs axis20
    rng = np.random.default_rng(49)
    rand_abs = []
    for _ in range(200):
        g = rng.normal(size=4096)
        g /= np.linalg.norm(g)
        L = int(rng.integers(25, 40))
        rand_abs.append(abs(cos(g, axis20[L])))
    rand_med = float(np.median(rand_abs))
    log(f'random-null |cos| med={rand_med:.4f}')

    # alignment curves
    curve_abs, curve_signed, curve_cls = [], [], []
    for L in range(40):
        curve_abs.append(round(abs(cos(axis20[L], axis2430[L])), 6))
        curve_cls.append(round(abs(cos(axis20c[L], axis2430[L])), 6))
        # sign-normalized signed cos
        m2430 = np.mean([ops[L][c] for c in classes], axis=0)
        m20 = np.mean(diffs[L], axis=0)
        a = axis2430[L] if cos(axis2430[L], m2430) >= 0 else -axis2430[L]
        b = axis20[L] if cos(axis20[L], m20) >= 0 else -axis20[L]
        curve_signed.append(round(cos(a, b), 6))
    deep_abs = [curve_abs[L] for L in range(25, 40)]
    deep_signed = [curve_signed[L] for L in range(25, 40)]
    g_c1 = bool(float(np.median(deep_abs)) >= 0.5)
    g_c2 = bool(float(np.median(deep_signed)) >= 0.5)
    g_c4 = bool(rand_med < 0.1)

    # G-C3
    axis_raw = {L: axis_of(np.stack([ops[L][c] for c in classes]))
                for L in range(40)}
    pairs = [cos(axis_raw[L1], axis_raw[L2])
             for L1 in range(25, 40) for L2 in range(L1 + 1, 40)]
    pers = float(np.median(pairs))
    ref = json.loads((SRC47 / 'report_main.json').read_text(
        encoding='utf-8'))['axis_persistence_deep_med']
    g_c3 = bool(abs(pers - ref) < 1e-6)
    log(f'G-C1 deep |cos| med={np.median(deep_abs):.4f} pass={g_c1}')
    log(f'G-C2 deep signed med={np.median(deep_signed):.4f} pass={g_c2}')
    log(f'G-C3 pers diff={abs(pers-ref):.2e} pass={g_c3}')
    log(f'G-C4 rand med={rand_med:.4f} pass={g_c4}')

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'n4020': len(meta)},
        'curve_abs_202430': curve_abs,
        'curve_signed_202430': curve_signed,
        'curve_abs_20c_202430': curve_cls,
        'deep_abs_med': float(np.median(deep_abs)),
        'deep_signed_med': float(np.median(deep_signed)),
        'deep_cls_med': float(np.median(
            [curve_cls[L] for L in range(25, 40)])),
        'rand_abs_med': rand_med,
        'pers_check': {'recomputed': pers, 'ref': ref},
        'gates': {'G-C1': g_c1, 'G-C2': g_c2, 'G-C3': g_c3, 'G-C4': g_c4},
    }
    verdict = ('AXIS_CROSSFRAME_STABLE' if all([g_c1, g_c2, g_c3, g_c4])
               else 'AXIS_CROSSFRAME_UNSTABLE' if not g_c1 and g_c3 and g_c4
               else 'AXIS_CROSSFRAME_PARTIAL')
    report['verdict'] = verdict
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
