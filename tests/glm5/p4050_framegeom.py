# -*- coding: utf-8 -*-
"""P4050: is the frame-conditioning rotation about the skeleton axis?

Frame ops = 4045口径 (mu-removed, class-aggregated, ISA-BASE). Delta
between frame ops tested for orthogonality to the skeleton axis
(4048/4049: is-a template-skeleton axis). Gates: G-D1 Delta perp axis,
G-D2 random trap, G-D3 4045 consistency trap.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4050_framegeom'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC45 = ROOT / 'tests/glm5/result/p4045_aligncause'
FRAMES = ['Q0', 'NEUT', 'FILL', 'ASRT', 'COMM']


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_inputs():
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
    return keys24, st24, keys30, st30, classes, ce


def frame_ops(h, i24, classes, ce, f):
    """4045口径: mu-removed class-aggregated frame op."""
    mu = h.mean(axis=0)
    hr = h - mu
    v = []
    for c in classes:
        isa = [i24[f'{f}ISA|{e}'] for e in ce[c]]
        base = [i24[f'{f}BASE|{e}'] for e in ce[c]]
        v.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    return np.mean(v, axis=0)


def axis30(st30, keys30, classes, c2g):
    """4047口径 skeleton axis per layer (raw op matrix SVD Vt[0],
    sign-normalized to mean_op)."""
    i30 = {k: i for i, k in enumerate(keys30)}
    nL = st30.shape[0]
    axis, ops = {}, {}
    for L in range(nL):
        h = np.asarray(st30[L], dtype=np.float64)
        M = np.stack([h[i30[f'CISA|{c}|{c2g[c]}']]
                      - h[i30[f'CBASE|{c}|{c}']] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        a = Vt[0].astype(np.float64)
        m = M.mean(axis=0)
        axis[L] = a if cos(a, m) >= 0 else -a
        ops[L] = M
    return axis, ops


def selftest():
    log('selftest begin')
    rng = np.random.default_rng(51)
    H = 64
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    # orthonormal frame of the perp space
    B = rng.normal(size=(H - 1, H))
    B -= np.outer(B @ u, u)
    Q, _ = np.linalg.qr(B.T)          # Q: (H, H-1), orthonormal cols
    J = np.linalg.qr(rng.normal(size=(H - 1, H - 1)))[0]
    def rot_perp(v):
        a_ = np.dot(v, u)
        perp = v - a_ * u
        return a_ * u + Q @ (J @ (Q.T @ perp))
    # trap 1: pure rotation about u -> delta perp u
    n = 20
    X = rng.normal(size=(n, H)) + 2.0 * u      # has u-component
    Y = np.stack([rot_perp(x) for x in X])
    D = Y - X
    med = float(np.median([abs(cos(D[i], u)) for i in range(n)]))
    assert med < 0.05, f'trap1 fail med={med}'
    log(f'trap1 ok (rotation delta perp u, med={med:.4f})')
    # trap 2: translation along u -> |cos| ~ 1
    Y2 = X + 1.5 * u
    D2 = Y2 - X
    med2 = float(np.median([abs(cos(D2[i], u)) for i in range(n)]))
    assert med2 > 0.9, f'trap2 fail med={med2}'
    log(f'trap2 ok (translation along u, med={med2:.4f})')
    # trap 3: 4045 frame-alignment consistency
    keys24, st24, keys30, st30, classes, ce = load_inputs()
    i24 = {k: i for i, k in enumerate(keys24)}
    pairs = list(itertools.combinations(FRAMES, 2))
    raw_cos = {}
    for L in range(st24.shape[0]):
        h = np.asarray(st24[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        fops = {}
        for f in FRAMES:
            v = []
            for c in classes:
                isa = [i24[f'{f}ISA|{e}'] for e in ce[c]]
                base = [i24[f'{f}BASE|{e}'] for e in ce[c]]
                v.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
            fops[f] = np.mean(v, axis=0)
        for a, b in pairs:
            raw_cos.setdefault(f'{a}-{b}', []).append(cos(fops[a], fops[b]))
    # 4045 med_over口径: per-pair median over L, then median over pairs
    def med_over(d_, keys_):
        return float(np.median([float(np.median(d_[k][25:40]))
                                for k in keys_]))
    q0_pairs = [f'{a}-{b}' for a, b in pairs
                if (a == 'Q0') != (b == 'Q0')]
    ref = json.loads((SRC45 / 'report_main.json').read_text(
        encoding='utf-8'))['frame_align_deep_med_q0suffix']
    d = abs(med_over(raw_cos, q0_pairs) - ref)
    assert d < 1e-6, (f'trap3 fail {med_over(raw_cos, q0_pairs)} '
                      f'vs {ref}')
    log(f'trap3 ok (q0-suf deep med diff={d:.2e})')
    # trap 4: cos identity
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    t0 = time.time()
    keys24, st24, keys30, st30, classes, ce = load_inputs()
    axis, ops30 = axis30(st30, keys30, classes, json.loads(
        (SRC30 / 'materials.json').read_text(encoding='utf-8'))['c2g'])
    i24 = {k: i for i, k in enumerate(keys24)}
    pairs = list(itertools.combinations(FRAMES, 2))
    nL = st24.shape[0]

    rng = np.random.default_rng(51)
    rand_dirs = [g / np.linalg.norm(g)
                 for g in rng.normal(size=(200, 4096))]

    delta_cos = {f'{a}-{b}': [] for a, b in pairs}
    delta_rand = {f'{a}-{b}': [] for a, b in pairs}
    proj_keep = {f'{a}-{b}': [] for a, b in pairs}
    cos_perp = {f'{a}-{b}': [] for a, b in pairs}
    raw_cos = {f'{a}-{b}': [] for a, b in pairs}
    fops_all = {}
    for L in range(nL):
        h = np.asarray(st24[L], dtype=np.float64)
        fops = {f: frame_ops(h, i24, classes, ce, f) for f in FRAMES}
        fops_all[L] = {f: fops[f].tolist() for f in FRAMES}
        u = axis[L]
        for a, b in pairs:
            D = fops[b] - fops[a]
            delta_cos[f'{a}-{b}'].append(abs(cos(D, u)))
            delta_rand[f'{a}-{b}'].append(float(np.median(
                [abs(cos(D, g)) for g in rand_dirs])))
            pa, pb = abs(np.dot(fops[a], u)), abs(np.dot(fops[b], u))
            proj_keep[f'{a}-{b}'].append(
                abs(pa - pb) / max((pa + pb) / 2, 1e-12))
            fa = fops[a] - np.dot(fops[a], u) * u
            fb = fops[b] - np.dot(fops[b], u) * u
            cos_perp[f'{a}-{b}'].append(cos(fa, fb))
            raw_cos[f'{a}-{b}'].append(cos(fops[a], fops[b]))

    def deep_med(d):
        return float(np.median([v for Ls in d for v in Ls[25:40]]))

    deep_all = float(np.median([v for Ls in delta_cos.values()
                                for v in Ls[25:40]]))
    deep_rand = float(np.median([v for Ls in delta_rand.values()
                                 for v in Ls[25:40]]))
    deep_keep = float(np.median([v for Ls in proj_keep.values()
                                 for v in Ls[25:40]]))
    g_d1 = bool(deep_all <= 0.15)
    g_d2 = bool(deep_rand <= 0.05)
    # G-D3: 4045 med_over口径 (per-pair med over L, then med over pairs)
    ref = json.loads((SRC45 / 'report_main.json').read_text(
        encoding='utf-8'))['frame_align_deep_med_q0suffix']
    q0_pairs = [f'{a}-{b}' for a, b in pairs
                if (a == 'Q0') != (b == 'Q0')]
    deep_q0 = float(np.median([float(np.median(raw_cos[k][25:40]))
                               for k in q0_pairs]))
    g_d3 = bool(abs(deep_q0 - ref) < 1e-6)
    log(f'G-D1 |cos(Delta,u)| deep med={deep_all:.4f} pass={g_d1}')
    log(f'G-D2 rand med={deep_rand:.4f} pass={g_d2}')
    log(f'G-D3 q0-suf deep={deep_q0:.6f} ref={ref:.6f} pass={g_d3}')
    log(f'proj-keep deep med={deep_keep:.4f}')

    per_pair = {f'{a}-{b}': {
        'delta_u_deep_med': round(float(np.median(
            delta_cos[f'{a}-{b}'][25:40])), 6),
        'proj_keep_deep_med': round(float(np.median(
            proj_keep[f'{a}-{b}'][25:40])), 6),
        'cos_deep_med': round(float(np.median(
            raw_cos[f'{a}-{b}'][25:40])), 6),
        'cosperp_deep_med': round(float(np.median(
            cos_perp[f'{a}-{b}'][25:40])), 6),
    } for a, b in pairs}
    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S')},
        'delta_u_deep_med_all': deep_all,
        'rand_deep_med': deep_rand,
        'proj_keep_deep_med': deep_keep,
        'q0suffix_deep_med': deep_q0,
        'per_pair_deep': per_pair,
        'gates': {'G-D1': g_d1, 'G-D2': g_d2, 'G-D3': g_d3},
    }
    if g_d1 and g_d2 and g_d3:
        verdict = 'ROTATION_ABOUT_AXIS'
    elif g_d2 and g_d3 and deep_all >= 0.4:
        verdict = 'TRANSLATION_DOMINANT'
    elif g_d2 and g_d3:
        verdict = 'ROTATION_TILTED'
    else:
        verdict = 'ROTATION_INCONCLUSIVE'
    report['verdict'] = verdict
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time()-t0:.0f}s')
    # persist frame ops for follow-up phases
    np.save(RES / 'frame_ops.npy',
            np.array([[fops_all[L][f] for f in FRAMES]
                      for L in range(nL)]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
