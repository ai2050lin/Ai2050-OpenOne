# -*- coding: utf-8 -*-
"""P4267 zero-GPU: demasking bimodal decomposition + L33 buffer triage.

Frame A: is the sh1@1 entity-level bimodality (P4266) parent-specific
(A1), margin-geometry (A2), or projection-lever (A3)?
Frame B: is the L31->L33 behavioral buffering natural attenuation of
the component (B1) or readout insensitivity (B2)?
Post-hoc observational phase on P4266 captures — no independent
confirmation claim (PREREG v1).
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4267_bimodal')
SEED = 4267
P4266 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: entity alignment across sources
    rep = json.load(open(os.path.join(P4266, 'report_main.json'),
                         encoding='utf-8'))
    z = np.load(os.path.join(P4266, 'captures_A0.npz'))
    ents_r = rep['results']['ents']
    ents_z = [str(x) for x in z['ents']]
    m20, e2g, es = P77.cloze_rows()
    assert ents_r == ents_z, 'trap-A report/npz ents'
    assert sorted(ents_r) == sorted(es), 'trap-A cloze_rows ents'
    assert all(e in e2g for e in ents_r), 'trap-A e2g coverage'
    log('trap-A entity alignment PASS (36)')
    # trap-B: parent grouping completeness 3x12
    from collections import Counter
    cnt = Counter(e2g[e] for e in ents_r)
    assert cnt == {'乐器': 12, '家电': 12, '服装': 12}, f'trap-B {cnt}'
    log('trap-B parent grouping PASS')
    # trap-C: projection / ratio on synthetic
    h = rng.standard_normal((10, 6))
    Q, _ = np.linalg.qr(rng.standard_normal((6, 2)))
    Q = Q.T                                   # (2,6) orthonormal rows
    p = h @ Q.T
    resid = h - p @ Q
    assert np.abs(resid @ Q.T).max() < 1e-12, 'trap-C residual ortho'
    assert np.abs(resid + p @ Q - h).max() < 1e-12, 'trap-C identity'
    r1 = np.linalg.norm(p, axis=1)
    h2 = h * 0.5
    ratio = np.linalg.norm(h2 @ Q.T, axis=1) / np.maximum(r1, 1e-12)
    assert np.allclose(ratio, 0.5), 'trap-C ratio'
    log('trap-C projection/ratio PASS')
    # trap-D: classification thresholds
    def classify(x):
        return 'B1' if x < 0.5 else ('B2' if x > 0.8 else 'PARTIAL')
    assert classify(0.3) == 'B1' and classify(0.9) == 'B2' \
        and classify(0.65) == 'PARTIAL'
    log('trap-D threshold logic PASS')
    log('selftest ALL PASS')


# ---------------------------------------------------------------- main

def run_main():
    t0 = time.time()
    rep = json.load(open(os.path.join(P4266, 'report_main.json'),
                         encoding='utf-8'))
    z = np.load(os.path.join(P4266, 'captures_A0.npz'))
    h31 = z['h31'].astype(np.float64)
    h33 = z['h33'].astype(np.float64)
    ent_seq = [str(x) for x in z['ent_seq']]
    ents = [str(x) for x in z['ents']]
    m20, e2g, _es = P77.cloze_rows()
    res = rep['results']
    m0 = np.array(res['m0'])

    # per-prompt-row -> per-entity aggregation helper
    def ent_vals(vals):
        out = {}
        for e in ents:
            rows = [i for i, ee in enumerate(ent_seq) if ee == e]
            out[e] = vals[rows]
        return out

    raw = {'meta': {'phase': SEED, 'post_hoc': True}, 'frameA': {},
           'frameB': {}}

    # ---------------- Frame A: bimodal decomposition
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh31, Vpr31 = P66.build_bases(31, keys_data)
    vsh1 = Vsh31[0]
    proj_row = np.abs(h31 @ vsh1)              # (252,) per prompt row
    proj_ent = np.array([float(np.median(ent_vals(proj_row)[e]))
                         for e in ents])

    arms_a = {}
    for an in ('L31/sh1_1', 'L31/sh1_05', 'L31/s1p4_1', 'L31/rand13_1',
               'L31/pr12_1'):
        dm = np.array(res['arms'][an]['dm'])
        groups = {}
        for g in ('家电', '乐器', '服装'):
            members = [i for i, e in enumerate(ents) if e2g[e] == g]
            d = dm[members]
            groups[g] = {'members': [ents[i] for i in members],
                         'dm': dm[members].tolist(),
                         'mean': float(d.mean()),
                         'med': float(np.median(d)),
                         'pos_rate': float((d > 0).mean())}
        elec, rest = groups['家电'], {**groups['乐器'], **groups['服装']}
        # union of non-electric
        rest_idx = [i for i, e in enumerate(ents) if e2g[e] != '家电']
        d_rest = dm[rest_idx]
        rec = {'groups': groups,
               'elec_mean': groups['家电']['mean'],
               'rest_mean': float(d_rest.mean()),
               'rest_med': float(np.median(d_rest)),
               'rest_pos_rate': float((d_rest > 0).mean()),
               'spearman_dm_m0': spearman(dm, m0),
               'spearman_dm_proj': spearman(dm, proj_ent)}
        arms_a[an] = rec
        log(f'A {an}: elec={rec["elec_mean"]:+.3f} '
            f'rest={rec["rest_mean"]:+.3f} '
            f'rho(m0)={rec["spearman_dm_m0"]:+.3f} '
            f'rho(proj)={rec["spearman_dm_proj"]:+.3f}')
    raw['frameA'] = {'proj_ent': proj_ent.tolist(), 'arms': arms_a}

    # m0 tertile subgroups for sh1_1 (geometry view)
    dm_sh1 = np.array(res['arms']['L31/sh1_1']['dm'])
    order = np.argsort(m0)
    tert = {}
    for name, sl in (('lo12', slice(0, 12)), ('mid12', slice(12, 24)),
                     ('hi12', slice(24, 36))):
        idx = order[sl]
        tert[name] = {'ents': [ents[i] for i in idx],
                      'dm_mean': float(dm_sh1[idx].mean())}
    raw['frameA']['m0_tertiles_sh1_1'] = tert
    log(f'A m0-tertile dm(sh1@1): '
        + ' '.join(f'{k}={v["dm_mean"]:+.3f}' for k, v in tert.items()))

    # gates Frame A (classification, preregistered thresholds)
    rec11 = arms_a['L31/sh1_1']
    g_a1 = rec11['elec_mean'] >= 3.0 and rec11['rest_mean'] <= -1.0
    g_a2 = abs(rec11['spearman_dm_m0']) >= 0.5
    g_a3 = abs(rec11['spearman_dm_proj']) >= 0.5
    log(f'G-A1={g_a1} G-A2={g_a2} G-A3={g_a3}')

    # ---------------- Frame B: L31->L33 buffer triage
    for L, hl_key, tag in ((31, 'h31', '31'), (33, 'h33', '33')):
        Vsh, Vpr = P66.build_bases(L, keys_data)
        Q = P66.s1p_basis(Vsh, Vpr, 4)
        rr = np.linalg.norm(
            {'h31': h31, 'h33': h33}[hl_key] @ Q.T, axis=1)
        raw['frameB'][f'row_norm_s1p4_L{tag}'] = rr.tolist()
        VshQ = Vsh[:1]
        rr1 = np.linalg.norm(
            {'h31': h31, 'h33': h33}[hl_key] @ VshQ.T, axis=1)
        raw['frameB'][f'row_norm_sh1_L{tag}'] = rr1.tolist()
    ratio_s1p4 = (np.array(raw['frameB']['row_norm_s1p4_L33'])
                  / np.maximum(np.array(
                      raw['frameB']['row_norm_s1p4_L31']), 1e-12))
    ratio_sh1 = (np.array(raw['frameB']['row_norm_sh1_L33'])
                 / np.maximum(np.array(
                     raw['frameB']['row_norm_sh1_L31']), 1e-12))
    med4 = float(np.median(ratio_s1p4))
    med1 = float(np.median(ratio_sh1))
    # sh1 direction cosine across layers (diagnostic)
    Vsh33, _ = P66.build_bases(33, keys_data)
    cos_sh1_31_33 = float(Vsh31[0] @ Vsh33[0])
    raw['frameB']['cos_sh1_L31_L33'] = cos_sh1_31_33

    def classify(x):
        return 'B1_SELF_ATTENUATE' if x < 0.5 else (
            'B2_READOUT_INSENSITIVE' if x > 0.8 else 'BUFFER_PARTIAL')
    cls4, cls1 = classify(med4), classify(med1)
    log(f'B s1p4 ratio med={med4:.3f} -> {cls4}; '
        f'sh1 ratio med={med1:.3f} -> {cls1}; '
        f'cos(sh1_L31,sh1_L33)={cos_sh1_31_33:+.3f}')
    raw['frameB']['median_ratio_s1p4'] = med4
    raw['frameB']['median_ratio_sh1'] = med1
    raw['frameB']['class_s1p4'] = cls4
    raw['frameB']['class_sh1'] = cls1

    # ---- raw dump BEFORE verdict
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- verdict
    a_side = ('PARENT_SPECIFIC' if g_a1 else
              'MARGIN_GEOMETRY' if g_a2 else
              'PROJECTION_LEVER' if g_a3 else 'BIMODAL_OPEN')
    if g_a1 and (g_a2 or g_a3):
        a_side += '+PARTIAL_ALT'
    b_side = cls4
    verdict = f'{a_side}_x_{b_side}'
    gates = {'G_A1': bool(g_a1), 'G_A2': bool(g_a2), 'G_A3': bool(g_a3)}
    log('VERDICT: ' + verdict)
    out = {'meta': raw['meta'], 'gates': gates, 'verdict': verdict,
           'frameA': raw['frameA'], 'frameB': {k: v for k, v in
                                               raw['frameB'].items()
                                               if not k.endswith(
                                                   '_L31') and
                                               not k.endswith('_L33')},
           'elapsed': time.time() - t0}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s -> report_main.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
