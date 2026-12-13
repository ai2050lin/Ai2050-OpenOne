# -*- coding: utf-8 -*-
"""P4042: layer-wise anatomy of INV1 -- where do closed/decoupled classes
diverge along depth (zero GPU).

Data: p4024_eqsuf states_all_layers (360 sents, Q0 frames, GLM4-9B)
      p4030_chain states_new39 (39 chain sents, GLM4-9B)
INV1(L,c) = cos(ent_op_L(c), op_c_L(c)).
Gates: G-K1 divergence exists, G-K2 not an embedding-level artifact,
       G-K3 consistency trap vs 4030 report at L=34.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4042_lanat'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
L34 = 34
CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
          '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '打击乐器', '管乐器', '键盘乐器']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_all():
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
    assert set(CLOSED + DECOUPLED) == set(classes), classes
    # key completeness
    for c in classes:
        ce = sorted(e for e in e2c if e2c[e] == c)
        assert len(ce) == 3, (c, ce)
        for e in ce:
            assert f'Q0ISA|{e}' in set(keys24) and f'Q0BASE|{e}' in set(keys24)
        assert f'CISA|{c}|{c2g[c]}' in set(keys30)
        assert f'CBASE|{c}|{c}' in set(keys30)
    return (st24, keys24, e2c, st30, keys30, c2g, classes)


def inv1_curve(st24, keys24, e2c, st30, keys30, c2g, classes):
    """INV1(L, c) for L=1..39 plus L0."""
    i24 = {k: i for i, k in enumerate(keys24)}
    i30 = {k: i for i, k in enumerate(keys30)}
    n_layers = st24.shape[0]
    curves = {c: [] for c in classes}
    for L in range(n_layers):
        h24 = np.asarray(st24[L], dtype=np.float64)
        h30 = np.asarray(st30[L], dtype=np.float64)
        for c in classes:
            ce = sorted(e for e in e2c if e2c[e] == c)
            d_ent = np.mean([h24[i24[f'Q0ISA|{e}']] - h24[i24[f'Q0BASE|{e}']]
                             for e in ce], axis=0)
            d_ent = d_ent / max(np.linalg.norm(d_ent), 1e-12)
            op_c = h30[i30[f'CISA|{c}|{c2g[c]}']] \
                - h30[i30[f'CBASE|{c}|{c}']]
            curves[c].append(cos(d_ent, op_c))
    return {c: np.array(v) for c, v in curves.items()}


def analyze(curves):
    Ls = np.arange(len(next(iter(curves.values()))))
    closed_med = np.median([curves[c] for c in CLOSED], axis=0)
    dec_med = np.median([curves[c] for c in DECOUPLED], axis=0)
    gap = closed_med - dec_med
    # G-K1
    l_star = None
    for L in Ls:
        if gap[L] >= 0.30:
            tail = gap[L:]
            if float(np.median(tail)) >= 0.20:
                l_star = int(L)
                break
    g_k1 = l_star is not None
    # G-K2
    g_k2 = bool(gap[1] < 0.15 and gap[2] < 0.15)
    return {'gap': gap.tolist(), 'closed_med': closed_med.tolist(),
            'dec_med': dec_med.tolist(), 'L_star': l_star,
            'gates': {'G-K1': g_k1, 'G-K2': g_k2}}


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    hid, nL = 32, 8
    # synthetic: ent_op planted on layer >=4 aligned to op for closed,
    # random for decoupled
    op_c = rng.normal(size=(nL, 12, hid))
    ent_dir = {}
    for i, c in enumerate(range(12)):
        v = rng.normal(size=hid)
        if c < 8:  # closed
            base = op_c[6, i] + 0.0
            ent_dir[c] = base + 0.05 * rng.normal(size=hid)
        else:
            ent_dir[c] = rng.normal(size=hid)
    st24 = np.zeros((nL, 2 * 12, hid))
    st30 = np.zeros((nL, 2 * 12, hid))
    for L in range(nL):
        for i in range(12):
            st30[L, 2 * i] = op_c[L, i]
            st30[L, 2 * i + 1] = rng.normal(size=hid)
            if L >= 4:
                st24[L, 2 * i] = ent_dir[i]
                st24[L, 2 * i + 1] = rng.normal(size=hid)
            else:
                st24[L, 2 * i] = rng.normal(size=hid)
                st24[L, 2 * i + 1] = rng.normal(size=hid)
    # emulate loader contract via direct curve computation
    curves = {}
    for i in range(12):
        c = f'c{i}'
        row = []
        for L in range(nL):
            d_ent = st24[L, 2 * i].astype(np.float64)
            d_ent = d_ent / max(np.linalg.norm(d_ent), 1e-12)
            row.append(cos(d_ent, st30[L, 2 * i].astype(np.float64)))
        curves[c] = np.array(row)
    closed = [f'c{i}' for i in range(8)]
    dec = [f'c{i}' for i in range(8, 12)]
    cm = np.median([curves[c] for c in closed], axis=0)
    dm = np.median([curves[c] for c in dec], axis=0)
    gap = cm - dm
    assert gap[:4].max() < 0.3, gap[:4]
    assert gap[6] > 0.5, gap[6]
    log(f'trap1 gap curve ok (gap[6]={gap[6]:.3f})')

    # trap 2: cos identities
    a = rng.normal(size=16)
    b = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    assert abs(cos(a, -a) + 1) < 2e-12

    # trap 3: layer indexing -- single-layer match of known vector
    v = rng.normal(size=hid)
    st24v = np.zeros((nL, 1, hid))
    st24v[3, 0] = v
    assert np.allclose(np.asarray(st24v[3][0]), v)
    assert not np.allclose(np.asarray(st24v[2][0]), v)

    # trap 4: ent_op normalization identical to 4030 formula
    d = rng.normal(size=hid)
    n1 = d / max(np.linalg.norm(d), 1e-12)
    assert abs(np.linalg.norm(n1) - 1.0) < 1e-12

    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main(smoke=False):
    log(f'main begin smoke={smoke}')
    st24, keys24, e2c, st30, keys30, c2g, classes = load_all()
    curves = inv1_curve(st24, keys24, e2c, st30, keys30, c2g, classes)
    res = analyze(curves)
    # G-K3 consistency trap vs 4030 report at L=34
    ref = json.loads((SRC30 / 'report_main.json').read_text(
        encoding='utf-8'))['cos_inv1_per_class']
    diffs = {c: abs(float(curves[c][L34]) - ref[c]) for c in classes}
    max_d = max(diffs.values())
    g_k3 = bool(max_d < 1e-6)
    res['gates']['G-K3'] = g_k3
    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'smoke': smoke, 'L34': L34,
                 'sha24': hashlib.sha256(
                     (SRC24 / 'states_all_layers.npy').read_bytes()
                 ).hexdigest()[:16] if not smoke else 'skipped'},
        'curves': {c: [round(float(x), 6) for x in v]
                   for c, v in curves.items()},
        'gap': [round(float(x), 6) for x in res['gap']],
        'closed_med': [round(float(x), 6) for x in res['closed_med']],
        'dec_med': [round(float(x), 6) for x in res['dec_med']],
        'L_star': res['L_star'],
        'g_k3_max_diff': max_d,
        'gates': res['gates'],
    }
    if g_k3:
        n = sum([res['gates']['G-K1'], res['gates']['G-K2']])
        report['verdict'] = ('LANAT_DIVIDE_PASS' if n == 2 else
                             'LANAT_DIVIDE_PARTIAL' if n == 1 else
                             'LANAT_DIVIDE_REJECT')
    else:
        report['verdict'] = 'PIPELINE_ERROR_GK3_FAIL'
    out = RES / ('report_smoke.json' if smoke else 'report_main.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'gates={report["gates"]} L*={res["L_star"]} '
        f'g_k3_max_diff={max_d:.2e} verdict={report["verdict"]}')
    log(f'report -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(smoke=(a.stage == 'smoke'))
