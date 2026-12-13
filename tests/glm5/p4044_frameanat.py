# -*- coding: utf-8 -*-
"""P4044: three-model frame-to-frame operator alignment layer curves
(zero GPU).

GLM (p4024, 5 frames) and qwen/gemma (p4023, 3 templates): per-layer
per-class frame-pair alignment of class operators in the residual
domain. Locates gemma's collapse band and GLM closed/decoupled
divergence along depth.
Gates: G-F1 gemma collapse exists, G-F2 band matches 4021 (L8-22),
       G-F3 GLM group divergence deep vs shallow, G-F4 consistency trap.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4044_frameanat'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
SRC41 = ROOT / 'tests/glm5/result/p4041_resdom'
CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
          '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '打击乐器', '管乐器', '键盘乐器']
FRAMES = ['Q0', 'NEUT', 'FILL', 'ASRT', 'COMM']
REF_LAYER = {'qwen14': 34, 'gemma4': 29}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def glm_curves():
    mat = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    assert len(keys) == 360
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    classes = sorted({p['c'] for p in mat['pairs']})
    assert set(CLOSED + DECOUPLED) == set(classes)
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    for c in classes:
        assert len(ce[c]) == 3
    align = {c: [] for c in classes}
    nL = st.shape[0]
    for L in range(nL):
        h = np.asarray(st[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        for c in classes:
            ops = []
            for f in FRAMES:
                isa = [idx[f'{f}ISA|{e}'] for e in ce[c]]
                base = [idx[f'{f}BASE|{e}'] for e in ce[c]]
                ops.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
            cs = [cos(ops[a], ops[b])
                  for a, b in itertools.combinations(range(len(FRAMES)), 2)]
            align[c].append(float(np.median(cs)))
        log(f'GLM L{L} done') if L % 10 == 0 else None
    return {c: np.array(v) for c, v in align.items()}


def xmodel_curves(model):
    mat = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                      'materials.json').read_text(encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    assert len(keys) == 216
    c2es, e2c, c2g = {}, {}, {}
    for p in mat['pairs']:
        c2es.setdefault(p['c'], set()).add(p['e'])
        e2c[p['e']] = p['c']
        c2g[p['c']] = p['g']
    st = np.load(SRC23 / f'states_{model}.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    align = {c: [] for c in sorted(c2es)}
    nL = st.shape[0]
    for L in range(nL):
        h = np.asarray(st[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        for c in sorted(c2es):
            ents = sorted(c2es[c])
            ops = []
            for t in ('T1', 'T2', 'T3'):
                isa = [idx[f'{t}ISA|{e}|{c2g[c]}'] for e in ents]
                base = [idx[f'{t}BASE|{e}|{c}'] for e in ents]
                ops.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
            cs = [cos(ops[a], ops[b])
                  for a, b in itertools.combinations(range(3), 2)]
            align[c].append(float(np.median(cs)))
    return {c: np.array(v) for c, v in align.items()}


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(44)
    hid, nL, ncls = 16, 6, 4
    # synthetic: 2 classes stable across "frames", 2 collapsing
    base_dirs = [rng.normal(size=hid) for _ in range(ncls)]
    align = {f'c{i}': [] for i in range(ncls)}
    for L in range(nL):
        for i in range(ncls):
            amp = 1.0 if i < 2 else max(0.0, 1.0 - L / (nL - 1))
            ops = [amp * base_dirs[i] + 0.05 * rng.normal(size=hid)
                   for _ in range(3)]
            cs = [cos(ops[a], ops[b])
                  for a, b in itertools.combinations(range(3), 2)]
            align[f'c{i}'].append(float(np.median(cs)))
    curves = {c: np.array(v) for c, v in align.items()}
    stable = np.median([curves[f'c{i}'] for i in range(2)], axis=0)
    coll = np.median([curves[f'c{i}'] for i in range(2, 4)], axis=0)
    assert stable[-1] > 0.9 and coll[-1] < 0.6
    # cos identities
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    # mu invariance
    X = rng.normal(size=(30, 8))
    mu = X.mean(axis=0)
    r1 = float(np.median(np.linalg.norm(X - mu, axis=1)))
    X2 = X + 50.0
    mu2 = X2.mean(axis=0)
    r2 = float(np.median(np.linalg.norm(X2 - mu2, axis=1)))
    assert abs(r1 - r2) < 1e-9
    # key completeness
    m24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    k24 = sorted(m24['sentences'].keys())
    assert len(k24) == 360 and len({k.split('|')[0] for k in k24}) == 10
    m20 = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                      'materials.json').read_text(encoding='utf-8'))
    assert len(sorted(m20['sentences'].keys())) == 216
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    glm = glm_curves()
    log('GLM curves done')
    qw = xmodel_curves('qwen14')
    log('qwen curves done')
    gm = xmodel_curves('gemma4')
    log('gemma curves done')

    def med_group(curves, cls):
        return np.median([curves[c] for c in cls], axis=0)

    # G-F1 / G-F2: gemma collapse band
    gmed = med_group(gm, CLOSED + DECOUPLED)
    valley = int(np.argmin(gmed))
    peak = float(np.max(gmed[:valley + 1]))
    vmin = float(gmed[valley])
    g_f1 = bool((peak - vmin) / max(peak, 1e-12) >= 0.5)
    g_f2 = bool(8 <= valley <= 22)
    # G-F3: GLM group divergence deep vs shallow
    gcm = med_group(glm, CLOSED)
    gdm = med_group(glm, DECOUPLED)
    gap = gcm - gdm
    shallow = float(np.median(gap[1:9]))
    deep = float(np.median(gap[30:]))
    g_f3 = bool(deep > shallow + 0.20)
    # G-F4: consistency trap vs 4041 stab at ref layers
    r41 = json.loads((SRC41 / 'report_main.json').read_text(
        encoding='utf-8'))
    diffs = {}
    for m, curves, Lref in (('qwen14', qw, 34), ('gemma4', gm, 29)):
        q = r41['models'][m]['quantities']['stab']
        for c, v in q.items():
            diffs[f'{m}|{c}'] = abs(float(curves[c][Lref]) - v)
    max_d = max(diffs.values())
    g_f4 = bool(max_d < 1e-9)
    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'frames_glm': FRAMES,
                 'ref_layers': REF_LAYER,
                 'n_layers': {'glm': glm[next(iter(glm))].shape[0],
                              'qwen14': qw[next(iter(qw))].shape[0],
                              'gemma4': gm[next(iter(gm))].shape[0]}},
        'curves': {m: {c: [round(float(x), 6) for x in v]
                       for c, v in cv.items()}
                   for m, cv in (('glm', glm), ('qwen14', qw),
                                 ('gemma4', gm))},
        'gemma_valley_layer': valley, 'gemma_peak': peak,
        'gemma_valley': vmin,
        'glm_gap_shallow_med': shallow, 'glm_gap_deep_med': deep,
        'g_k4_max_diff': max_d,
        'gates': {'G-F1': g_f1, 'G-F2': g_f2, 'G-F3': g_f3, 'G-F4': g_f4},
    }
    if g_f4:
        n = sum([g_f1, g_f2, g_f3])
        report['verdict'] = ('FRAMEANAT_PASS' if n == 3 else
                             'FRAMEANAT_PARTIAL' if n >= 1 else
                             'FRAMEANAT_REJECT')
    else:
        report['verdict'] = 'PIPELINE_ERROR_GF4_FAIL'
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'gemma valley L{valley} ({vmin:.3f} vs peak {peak:.3f}) '
        f'GLM gap shallow={shallow:.3f} deep={deep:.3f} '
        f'g_f4_diff={max_d:.2e}')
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
