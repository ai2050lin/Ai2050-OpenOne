#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4295 VERT_SOURCE_LOC — locate the layers where the vertical (⊥u)
component of the qwen propagation delta is produced. Zero-GPU offline
reanalysis of P4292 delta npz (entry + s34..s39, f16).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(HERE, 'result', 'p4295_vert_source')
SRC92 = os.path.join(HERE, 'result', 'p4292_qprop_trace')
SRC82 = os.path.join(HERE, 'result', 'p4282_qport')

LAYERS_CAP = [34, 35, 36, 37, 38, 39]
FAMS = ['乐器', '家电', '服装']
ANCHOR = dict(cos={36: 1.0, 37: 0.9465, 38: 0.8741, 39: 0.8256},
              amp={36: 1.0, 37: 1.0999, 38: 1.1902, 39: 1.2970})
ANCHOR_TOL = 5e-3

log_lines = []
T0 = time.time()


def log(msg):
    line = f'[{time.time() - T0:6.1f}s] {msg}'
    log_lines.append(line)
    print(line, flush=True)


def report_save(name, obj):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)


def load_u():
    Vsh = np.load(os.path.join(SRC82, 'bank_Vsh.npy'))
    u = Vsh[2].astype(np.float64)
    return u / np.linalg.norm(u)


def row_fam():
    """Family label per row (same derivation as P4292: p4266 build_cloze
    entity -> domain via its e2g map stored implicitly in prompt order)."""
    import p4266_reset as P66
    # zero-GPU: rebuild prompt meta only (no model needed for text part)
    meta = json.load(open(os.path.join(SRC92, 'report_main.json'),
                          encoding='utf-8'))
    # P4292 saved row families? Fallback: recompute from P66 text builder
    raise RuntimeError('placeholder — see main()')


def decompose(D, vhat):
    """D (n,W) -> q (n,), Dperp (n,W)."""
    q = D @ vhat
    Dp = D - np.outer(q, vhat)
    return q, Dp


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')
    W = 128
    u = rng.standard_normal(W)
    u /= np.linalg.norm(u)
    v = rng.standard_normal(W)
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    # st1 exact decomposition
    D = np.outer(np.array([2.0, -3.0]), u) + np.outer([0.5, 1.5], v)
    q, Dp = decompose(D, u)
    assert np.abs(q - np.array([2.0, -3.0])).max() < 1e-12
    assert np.abs(Dp - np.outer([0.5, 1.5], v)).max() < 1e-12
    assert np.abs(Dp @ u).max() < 1e-12
    log('st1 decompose exact OK')
    # st2 step identity
    S = rng.standard_normal((5, 40, W))
    steps = [S[i + 1] - S[i] for i in range(4)]
    total = S[-1] - S[0]
    assert np.abs(sum(steps) - total).max() < 1e-12
    log('st2 step identity OK')
    # st3 mirror cos symmetry
    a, b = rng.standard_normal(W), rng.standard_normal(W)
    ca = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    cb = abs(b @ a) / (np.linalg.norm(b) * np.linalg.norm(a))
    assert abs(ca - cb) < 1e-12
    log('st3 mirror symmetry OK')
    # st4 f16 roundtrip error on unit vectors
    x = rng.standard_normal(W)
    x /= np.linalg.norm(x)
    x16 = x.astype(np.float16).astype(np.float64)
    dev = float(np.abs(x16 - x).max())
    assert dev < 5e-3, dev
    log(f'st4 f16 roundtrip dev={dev:.2e} OK')
    report_save('selftest.json', dict(status='PASS', n_tests=4))
    log('--- selftest PASS (4 tests)')


# ---------------------------------------------------------------- smoke
def smoke():
    log('--- smoke begin (GPU-free)')
    d = np.load(os.path.join(SRC92, 'delta_rem_Vsh2.npz'))
    u = load_u()
    s36 = d['s36'].astype(np.float64)
    q, Dp = decompose(s36, u)
    cos = np.abs(s36 @ u) / (np.linalg.norm(s36, axis=1) + 1e-12)
    log(f'smoke s36 mean cos={float(np.mean(cos)):.4f} '
        f'q mean={float(q.mean()):.2f}')
    assert np.isfinite(q).all() and np.isfinite(Dp).all()
    log('--- smoke PASS')


# ---------------------------------------------------------------- main
def fam_rows():
    """Row -> family labels, mirroring P4292 row_fam = e2g[prompt.entity].

    252 rows = 36 entities x 7 parent prompts, entities in sorted(e2g)
    order, 7 consecutive rows per entity.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'p77', os.path.join(HERE, 'p4077_gemmascale.py'))
    m77 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m77)
    _m20, e2g, es = m77.cloze_rows()
    rows = []
    for e in es:
        rows += [e2g[e]] * 7
    rows = np.array(rows)
    assert len(rows) == 252
    return rows


def main():
    log('--- main begin (zero GPU)')
    u = load_u()
    rowg = fam_rows()
    log(f'rows={len(rowg)} fams={sorted(set(rowg))}')

    arms = {}
    for an, fn in (('rem_Vsh2', 'delta_rem_Vsh2.npz'),
                   ('inj_Vsh2', 'delta_inj_Vsh2.npz'),
                   ('rem_rand0', 'delta_rem_rand0.npz')):
        d = np.load(os.path.join(SRC92, fn))
        arms[an] = {k: d[k].astype(np.float64)
                    for k in ('entry', 's34', 's35', 's36', 's37', 's38',
                              's39')}
        log(f'{an} loaded')

    # G-ZERO: pre-intervention rows are zero
    for an in arms:
        z = max(float(np.abs(arms[an]['s34']).max()),
                float(np.abs(arms[an]['s35']).max()))
        assert z == 0.0, f'G-ZERO fail {an} pre-layer dev={z}'
    log('G-ZERO PASS (s34=s35=0 all arms)')

    # G-ANCHOR: family-mean-vector criterion (exact P4292 metrics path)
    ur = u
    ent = rowg == '乐器'
    D_rem = {b: arms['rem_Vsh2'][f's{b}'] for b in LAYERS_CAP}
    entv0 = arms['rem_Vsh2']['entry'][ent].mean(0)
    en0 = float(np.linalg.norm(entv0))
    for b in (36, 37, 38, 39):
        mv = D_rem[b][ent].mean(0)
        cs = abs(float(mv @ ur)) / (np.linalg.norm(mv) + 1e-12)
        amp = float(np.linalg.norm(mv) / (en0 + 1e-12))
        dc = abs(cs - ANCHOR['cos'][b])
        da = abs(amp - ANCHOR['amp'][b])
        log(f'anchor L{b}: cos={cs:.4f} (dev {dc:.1e}) '
            f'amp={amp:.4f} (dev {da:.1e})')
        assert dc <= ANCHOR_TOL and da <= ANCHOR_TOL, \
            f'G-ANCHOR fail L{b} dc={dc} da={da}'
    log('G-ANCHOR PASS')
    E = float(entv0 @ (ur * np.linalg.norm(np.load(
        os.path.join(SRC82, 'bank_Vsh.npy'))[2].astype(np.float64))))
    log(f'E(entry u-coefficient, 乐器)={E:.3f}')

    # step decomposition (family-mean vector per step)
    seq = ['entry'] + [f's{b}' for b in LAYERS_CAP[2:]]  # entry,36..39
    steps = {}
    for an in ('rem_Vsh2', 'inj_Vsh2', 'rem_rand0'):
        steps[an] = {}
        for i in range(1, len(seq)):
            a, b = seq[i - 1], seq[i]
            for grp, sel in (('乐器', ent), ('all', np.ones(252, bool))):
                mv = (arms[an][b] - arms[an][a])[sel].mean(0)
                q = float(mv @ ur)
                Dpp = mv - q * ur
                nperp = float(np.linalg.norm(Dpp))
                steps[an][f'{a}->{b}:{grp}'] = dict(q=q, nperp=nperp)
    log('step decomposition done (family-mean vectors)')
    for k, v in steps['rem_Vsh2'].items():
        if k.endswith(':乐器'):
            log(f"rem_Vsh2 {k}: q={v['q']:+.2f} nperp={v['nperp']:.2f}")

    # vertical main layer (乐器 family, per-step nperp)
    fam_steps = [f'{seq[i - 1]}->{seq[i]}' for i in range(1, len(seq))]
    rel = np.array([steps['rem_Vsh2'][f'{k}:乐器']['nperp']
                    for k in fam_steps])
    main_layer_idx = int(np.argmax(rel))
    conc = bool(rel[main_layer_idx] > 2 * float(np.median(rel)))
    loc = fam_steps[main_layer_idx]
    g_loc = f"CONCENTRATED@{loc}" if conc else 'DIFFUSE'
    log(f'G-LOC: main step={loc} nperp={rel[main_layer_idx]:.2f} '
        f'median={float(np.median(rel)):.2f} -> {g_loc}')

    # mirror: cos(perp delta rem, perp delta inj) family-mean vectors
    mirror = {}
    for k in fam_steps:
        a, b = k.split('->')
        Dr = (arms['rem_Vsh2'][b] - arms['rem_Vsh2'][a])[ent].mean(0)
        Di = (arms['inj_Vsh2'][b] - arms['inj_Vsh2'][a])[ent].mean(0)
        qr = float(Dr @ ur)
        qi = float(Di @ ur)
        Dpr = Dr - qr * ur
        Dpi = Di - qi * ur
        c = abs(float(Dpr @ Dpi) /
                (np.linalg.norm(Dpr) * np.linalg.norm(Dpi) + 1e-12))
        mirror[k] = c
        log(f'mirror {k}: |cos|={c:.4f}')
    g_mirror = 'MIRROR' if mirror[loc] >= 0.8 else 'ARMSPLIT'

    # rand contrast (乐器 family at main step)
    rmain = steps['rem_rand0'][f'{loc}:乐器']['nperp']
    vmain = steps['rem_Vsh2'][f'{loc}:乐器']['nperp']
    log(f'rand contrast at {loc}: Vsh2={vmain:.2f} rand0={rmain:.2f}')

    verdict = f'VERT_{g_loc}_{g_mirror}'
    log(f'VERDICT: {verdict}')
    report_save('report_main.json', dict(
        verdict=verdict, steps=steps, mirror=mirror, g_loc=g_loc,
        g_mirror=g_mirror, main_step=loc,
        rand_ratio=float(vmain / (rmain + 1e-12)),
        anchor=ANCHOR,
        meta=dict(phase='p4295', elapsed=time.time() - T0)))

    with open(os.path.join(RES, 'main_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()


if __name__ == '__main__':
    main_cli()
