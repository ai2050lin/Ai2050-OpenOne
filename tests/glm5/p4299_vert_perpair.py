#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4299 VERT_ENTUNIT — per-ENTITY heterogeneity of the qwen vertical
cascade (offline recompute from P4292 f16 delta archive).

v1.1: P4292 delta rows are entity-constant BY CONSTRUCTION (ro column =
prefix-last position; 7 parent prompts share the prefix; decoder
causality => identical states). Valid statistical unit = entity
(first-row delta, 36 units). v1 pair-level protocol void, kept archived.

Zero GPU. Zero-decision rule: anchor/const fail -> REPRO_FAIL.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4299_vert_perpair')
SRC92 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4292_qprop_trace')
P4282D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4282_qport')
FAM = '乐器'
ANCHOR_TOL = 2e-3

os.makedirs(RES, exist_ok=True)
T0 = time.time()
LOGF = os.path.join(RES, 'run_log.txt')

LAYERS = ['entry', 's36', 's37', 's38', 's39']


def log(msg):
    line = '[%s][%7.1fs] %s' % (time.strftime('%H:%M:%S'),
                                time.time() - T0, msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def load_u():
    return np.load(os.path.join(P4282D, 'bank_Vsh.npy'))[2].astype(np.float64)


def fam_rows():
    """P4295 fam_rows verbatim: 252 rows = 36 entities x 7, es order."""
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
    return rows, es


def decompose(d, u):
    n2 = float(u @ u)
    q = d @ u / n2
    return q, d - np.outer(q, u)


def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(2)
    u = rng.standard_normal(16)
    u /= np.linalg.norm(u)
    # st1: decompose round trip
    d = rng.standard_normal((4, 16))
    q, dp = decompose(d, u)
    assert np.abs(np.outer(q, u) + dp - d).max() < 1e-12, 'st1'
    log('st1 decompose OK')
    # st2: entity first-row extraction (7 identical rows -> first row
    # equals the mean exactly)
    x = rng.standard_normal((5, 16))
    blk = np.repeat(x[:1], 7, axis=0)
    assert np.abs(blk[0] - blk.mean(0)).max() < 1e-12, 'st2 first-row identity'
    log('st2 first-row identity OK')
    # st3: sign-stable fraction stat
    a = np.array([1.0, -2.0, 3.0])
    b = np.array([2.0, 1.0, -1.0])
    frac = float(np.mean(np.sign(a) == np.sign(b)))
    assert abs(frac - 1 / 3) < 1e-12, 'st3 sign frac'
    log('st3 sign frac OK')
    # st4: f16 load dtype
    z = rng.standard_normal((3, 4)).astype(np.float16)
    assert z.astype(np.float64).dtype == np.float64
    log('st4 f16 OK')
    log('--- selftest PASS')


def smoke():
    log('--- smoke begin (zero GPU)')
    rowg, es = fam_rows()
    d = np.load(os.path.join(SRC92, 'delta_rem_Vsh2.npz'))
    # constructivity check: entities bit-identical except the unique
    # 3-token entity (ent 34, 鱼尾裙) which forms 2 constant segments
    n_ok = 0
    for i, e in enumerate(es):
        blk = d['entry'][i * 7:(i + 1) * 7].astype(np.float64)
        dev = float(np.abs(blk - blk[0]).max())
        if dev == 0.0:
            n_ok += 1
        else:
            assert i == 34, f'unexpected non-constant entity {i} {e}'
            uniq = np.unique(blk, axis=0)
            assert len(uniq) == 2, f'ent34 not 2-seg ({len(uniq)})'
    assert n_ok == 35, f'expect 35 constant entities, got {n_ok}'
    log(f'constructivity: {n_ok}/36 bit-identical, ent34 2-seg registered')
    rep92 = json.load(open(os.path.join(SRC92, 'report_main.json'),
                           encoding='utf-8'))
    assert 'metrics' in rep92 and 'rem_Vsh2' in rep92['metrics']
    log('--- smoke PASS')


def main():
    log('--- main begin (zero GPU)')
    u = load_u()
    rowg, es = fam_rows()
    rep92 = json.load(open(os.path.join(SRC92, 'report_main.json'),
                           encoding='utf-8'))
    fam_of_ent = np.array([rowg[i * 7] for i in range(36)])
    ent_row = np.array([i * 7 for i in range(36)])   # first row per entity

    # ---- G-CONST: intra-entity identity (constructivity, all arms/layers)
    # 35/36 entities must be bit-identical; the unique 3-token entity
    # (鱼尾裙) splits into 2 constant segments across batch chunks (bf16
    # padding-environment effect) — registered, excluded from const gate.
    specials = {}
    n_const = 0
    for an in ('rem_Vsh2', 'inj_Vsh2', 'rem_rand0'):
        d = np.load(os.path.join(SRC92, f'delta_{an}.npz'))
        for k in LAYERS:
            full = d[k].astype(np.float64)
            for i in range(36):
                blk = full[i * 7:(i + 1) * 7]
                if float(np.abs(blk - blk[0]).max()) == 0.0:
                    continue
                # allow: exactly 2 constant segments (chunk split)
                uniq = np.unique(blk, axis=0)
                if len(uniq) == 2:
                    specials[(an, k, i)] = '2-seg'
                else:
                    specials[(an, k, i)] = 'SEG>2'
    n_const = 36 * len(LAYERS) * 3 - len(specials)
    ok_special = all(v == '2-seg' for v in specials.values()) and \
        all(k[2] == 34 for k in specials)
    g_const = bool(ok_special and n_const >= 35 * len(LAYERS) * 3)
    log(f'G_CONST: {n_const} bit-identical blocks, specials='
        f'{len(specials)} (all ent34 2-seg={ok_special}) -> {g_const}')

    # ---- entity-unit deltas + family-mean anchor metrics
    inst_mask = fam_of_ent == FAM            # 乐器 entity units
    arms = {}
    for an in ('rem_Vsh2', 'inj_Vsh2', 'rem_rand0'):
        d = np.load(os.path.join(SRC92, f'delta_{an}.npz'))
        E = {k: d[k][ent_row].astype(np.float64) for k in LAYERS}
        # family-mean over 乐器 entity units (== P4292 row-level mean:
        # repeated rows do not change the mean)
        m = {}
        ent_norm = float(np.linalg.norm(E['entry'][inst_mask].mean(0)))
        for k in LAYERS:
            mv = E[k][inst_mask].mean(0)
            nrm = float(np.linalg.norm(mv))
            m[f'cos{k}'] = float(abs(mv @ u) /
                                 (nrm * np.linalg.norm(u) + 1e-12))
            m[f'amp{k}'] = float(nrm / (ent_norm + 1e-12))
        arms[an] = dict(E=E, fam_metrics=m)

    # ---- G-ANCHOR vs P4292 frozen report
    m92 = rep92['metrics']['rem_Vsh2'][FAM]
    anchor_dev = {}
    for k in ('s36', 's37', 's38', 's39'):
        b92 = k[1:]
        dc = abs(arms['rem_Vsh2']['fam_metrics'][f'cos{k}'] -
                 m92[f'cos{b92}'])
        da = abs(arms['rem_Vsh2']['fam_metrics'][f'amp{k}'] -
                 m92[f'amp{b92}'])
        anchor_dev[k] = max(dc, da)
        log(f'anchor {k}: cos_dev={dc:.2e} amp_dev={da:.2e}')
    g_anchor = bool(max(anchor_dev.values()) <= ANCHOR_TOL)
    log(f'G_ANCHOR: max_dev={max(anchor_dev.values()):.2e} -> {g_anchor}')

    # ---- entity-unit per-layer raw values (save FIRST)
    entunit = {}
    for an in ('rem_Vsh2', 'inj_Vsh2', 'rem_rand0'):
        E = arms[an]['E']
        rows = {}
        ent_norms = np.linalg.norm(E['entry'], axis=1)
        for i in range(1, len(LAYERS)):
            a, b = LAYERS[i - 1], LAYERS[i]
            Dp = E[b] - E[a]                      # (36, 5120)
            q, Dpp = decompose(Dp, u)
            nperp = np.linalg.norm(Dpp, axis=1)
            rows[f'{a}->{b}'] = dict(
                q=q.tolist(), nperp=nperp.tolist(),
                rel=(nperp / (ent_norms + 1e-12)).tolist())
        # full-span q per layer
        qfull = {}
        for k in LAYERS:
            qf, _ = decompose(E[k], u)
            qfull[k] = qf.tolist()
        entunit[an] = dict(steps=rows, q_full=qfull,
                           fam=fam_of_ent.tolist())
    report_save('entunit_raw.json', dict(units=36, layers=LAYERS,
                                         entunit=entunit))
    log('entunit_raw.json saved')

    # ---- entity-unit mirror: rem vs inj perp (step deltas)
    pp_mirror = {}
    for i in range(1, len(LAYERS)):
        a, b = LAYERS[i - 1], LAYERS[i]
        Er = arms['rem_Vsh2']['E']
        Ei = arms['inj_Vsh2']['E']
        Drp = Er[b] - Er[a]
        Dip = Ei[b] - Ei[a]
        _, Dpr = decompose(Drp, u)
        _, Dpi = decompose(Dip, u)
        num = np.abs(np.sum(Dpr * Dpi, axis=1))
        den = np.linalg.norm(Dpr, axis=1) * np.linalg.norm(Dpi, axis=1) \
            + 1e-12
        pp_mirror[f'{a}->{b}'] = (num / den).tolist()
        log(f'ent-mirror {a}->{b}: median={float(np.median(num / den)):.4f}')
    med_mirror = float(np.median(
        [c for k in pp_mirror for c in pp_mirror[k]]))
    g_mirror = bool(med_mirror >= 0.8)
    log(f'G_EMIRROR: entity |cos| median={med_mirror:.4f} -> '
        f'{"EMIRROR" if g_mirror else "EHETERO"}')

    # ---- entity-unit Q stability: full-span Q@s39 vs Q@entry
    q_entry = {}
    q39 = {}
    for an in ('rem_Vsh2', 'inj_Vsh2'):
        _, qe = decompose(arms[an]['E']['entry'], u)
        _, q9 = decompose(arms[an]['E']['s39'], u)
        q_entry[an] = arms[an]['E']['entry'] @ u / float(u @ u)
        q39[an] = arms[an]['E']['s39'] @ u / float(u @ u)
    same = float(np.mean(np.sign(q_entry['rem_Vsh2']) ==
                         np.sign(q39['rem_Vsh2'])))
    g_qstable = bool(same >= 0.9)
    log(f'G_QSTABLE: entity sign(Q39==Qentry) frac={same:.3f} -> '
        f'{"QSTABLE" if g_qstable else "QMIX"}')

    # ---- rand contrast (entity-unit rel median per step)
    ratios = {}
    for key in entunit['rem_Vsh2']['steps']:
        rv = float(np.median(entunit['rem_Vsh2']['steps'][key]['rel']))
        rr = float(np.median(entunit['rem_rand0']['steps'][key]['rel']))
        ratios[key] = rv / (rr + 1e-12)
        log(f'rand ratio {key}: Vsh2={rv:.4f} rand0={rr:.4f} '
            f'ratio={ratios[key]:.1f}')
    min_ratio = min(ratios.values())
    g_rand = bool(min_ratio >= 3.0)
    log(f'G_RAND: min ratio={min_ratio:.1f} -> '
        f'{"RANDOK" if g_rand else "RANDACT"}')

    if not g_anchor or not g_const:
        verdict = 'REPRO_FAIL'
    else:
        verdict = 'VERT_ENTUNIT_%s_%s_%s' % (
            'EMIRROR' if g_mirror else 'EHETERO',
            'QSTABLE' if g_qstable else 'QMIX',
            'RANDOK' if g_rand else 'RANDACT')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, anchor_dev=anchor_dev, g_anchor=g_anchor,
        g_const=g_const,
        fam_metrics={an: arms[an]['fam_metrics'] for an in arms},
        pp_mirror={k: dict(median=float(np.median(v)),
                           min=float(np.min(v)), max=float(np.max(v)))
                   for k, v in pp_mirror.items()},
        pp_mirror_median=med_mirror,
        q_sign_frac=same, rand_ratios=ratios,
        gates=dict(G_ANCHOR=g_anchor, G_CONST=g_const,
                   G_EMIRROR=g_mirror, G_QSTABLE=g_qstable,
                   G_RAND=g_rand),
        meta=dict(phase='p4299', prereg='v1.1', units=36,
                  elapsed=time.time() - T0)))
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
