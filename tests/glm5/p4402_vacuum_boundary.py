# -*- coding: utf-8 -*-
"""P4402 VACUUM COLLAPSE GAMMA-BOUNDARY (zero GPU).

Dose boundary of the vacuum-collapse window (P4398): mutual-destruction
share across gamma {1,2,4,8}, lower-bound indicator layer ks2, aggregate
peak = composition artifact refinement. Frozen raw only: g1 (P4399),
g2 (P4395), g4/g8 (P4387), delta_only from P4387 (gamma-independent).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RES = os.path.join(HERE, 'result', 'p4402_vacuum_boundary')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4402_vacuum_boundary_PREREG_v1.md'), 'rb').read()).hexdigest()

GAMMAS = (1, 2, 4, 8)
STEPS = (1, 2, 3, 4)
SRC = {1: 'result/p4399_gamma1_dose/raw_qwen.npz',
       2: 'result/p4395_gamma2_dose/raw_qwen.npz',
       4: 'result/p4387_push_delta/raw_qwen.npz',
       8: 'result/p4387_push_delta/raw_qwen.npz'}
G_OPP = 0.95
G_KS2 = 0.3
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_core():
    r40 = np.load(os.path.join(HERE, 'result/p4340_src_dm/raw_qwen.npz'))
    ks = r40['ks'].astype(np.int64)
    kd = r40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(HERE, 'result/p4374_wrongdonor_ctrl/raw_qwen.npz'))
    wrong = z74['wrong'].astype(np.int64)
    dc = kd[wrong]
    z87 = np.load(os.path.join(HERE, SRC[4]))
    base = {s: np.load(os.path.join(P42_RES, f'base_qwen_step{s}.npz'))
            ['base'].astype(np.float64) for s in STEPS}
    zs = {g: np.load(os.path.join(HERE, p)) for g, p in SRC.items()}
    return ks, dc, zs, z87, base


def oppose_share(z, z87, base, g, s, d2):
    sm = z[f'{s}:sumM_g{g}_am'].astype(np.int64)
    esc = d2 & (sm == 0)
    n = int(esc.sum())
    if n == 0:
        return None, 0
    Dp = z[f'{s}:pushM_g{g}_logits'].astype(np.float64) - base[s]
    Dd = z87[f'{s}:delta_only_logits'].astype(np.float64) - base[s]
    return float(((Dp[esc][:, 2] < 0) & (Dd[esc][:, 1] < 0)).mean()), n


def selftest():
    # toy: oppose on escape rows
    Dp = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    Dd = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    esc = np.array([True, False])
    assert float(((Dp[esc][:, 2] < 0) & (Dd[esc][:, 1] < 0)).mean()) == 1.0
    # toy: ks2 strata rate
    sm = np.array([0, 0, 1, 1])
    d2m = np.array([True, True, True, True])
    ksg = np.array([2, 2, 1, 1])
    assert abs(float((sm[d2m & (ksg == 2)] == 0).mean()) - 1.0) < 1e-12
    log('selftest PASS')


def smoke():
    ks, dc, zs, z87, base = load_core()
    assert dc.shape == (156,)
    for g in GAMMAS:
        assert zs[g][f'1:sumM_g{g}_am'].shape == (156,)
    assert '1:delta_only_logits' in z87.files
    log('SMOKE PASS')


def main():
    os.makedirs(RES, exist_ok=True)
    ks, dc, zs, z87, base = load_core()
    d2 = dc == 2
    d0 = dc == 0
    gates = {}
    # --- G-OPPOSE-UNIV ---
    opp_tab = {}
    ok_opp = True
    for g in GAMMAS:
        sh, n = oppose_share(zs[g], z87, base, g, 1, d2)
        opp_tab[f'g{g}'] = dict(share=round(sh, 4), n_esc=n)
        ok_opp &= (sh >= G_OPP)
    gates['G_OPPOSE_UNIV'] = dict(passed=bool(ok_opp), gate=G_OPP,
                                  table=opp_tab,
                                  detail='escape-row mutual-destruction share across gamma (step1)')
    # --- G-WINDOW-LOWER (ks2 stratum step1) ---
    ks2_tab = {}
    for g in GAMMAS:
        sm = zs[g][f'1:sumM_g{g}_am'].astype(np.int64)
        m = d2 & (ks == 2)
        ks2_tab[f'g{g}'] = round(float((sm[m] == 0).mean()), 4)
    g_lower = bool(ks2_tab['g1'] <= G_KS2 and ks2_tab['g1'] < ks2_tab['g2'])
    gates['G_WINDOW_LOWER'] = dict(
        passed=g_lower, gate=dict(g1_le=G_KS2, g1_lt_g2=True), table=ks2_tab,
        detail='ks2 stratum step1 escape rate: lower-bound indicator layer')
    # --- G-WINDOW-UPPER-COMP (pooled dc2 peak + dc0 monotone) ---
    dc2_tab, dc0_tab, agg_tab = {}, {}, {}
    for g in GAMMAS:
        e2, e0, ea = [], [], []
        for s in STEPS:
            sm = zs[g][f'{s}:sumM_g{g}_am'].astype(np.int64)
            ea.append(sm == 0)
            e2.append(d2 & (sm == 0))
            e0.append(d0 & (sm == 0))
        dc2_tab[f'g{g}'] = round(float(np.concatenate(e2).mean()), 4)
        dc0_tab[f'g{g}'] = round(float(np.concatenate(e0).mean()), 4)
        agg_tab[f'g{g}'] = round(float(np.concatenate(ea).mean()), 4)
    seq0 = [dc0_tab[f'g{g}'] for g in GAMMAS]
    g_upper = bool(dc2_tab['g4'] > dc2_tab['g8'] and
                   all(seq0[i] > seq0[i + 1] for i in range(3)))
    gates['G_WINDOW_UPPER_COMP'] = dict(
        passed=g_upper, table=dict(dc2=dc2_tab, dc0=dc0_tab, agg=agg_tab),
        detail='aggregate g8 fall = dual-composition decay (dc2 peak + dc0 monotone), not mechanism failure')
    # --- support S1: step2 strata ---
    s1_tab = {}
    for g in GAMMAS:
        sm = zs[g][f'2:sumM_g{g}_am'].astype(np.int64)
        s1_tab[f'g{g}'] = {f'ks{c}': round(float(
            (sm[d2 & (ks == c)] == 0).mean()), 4) for c in range(3)}
    gates['S1_STEP2'] = dict(registered=True, table=s1_tab,
                             detail='step2 ks strata across gamma (registered)')
    # --- support S2: single-arm endpoint rates across gamma ---
    s2_tab = {}
    for g in GAMMAS:
        pp = zs[g][f'1:pushP_g{g}_am'].astype(np.int64)
        pm = zs[g][f'1:pushM_g{g}_am'].astype(np.int64)
        s2_tab[f'g{g}'] = dict(pushP_ep=round(float((pp == 2).mean()), 4),
                               pushM_ep=round(float((pm == 1).mean()), 4))
    gates['S2_SINGLE_ARM'] = dict(registered=True, table=s2_tab,
                                  detail='push arm endpoint rates across gamma (registered)')
    # --- support S3: aggregate vs strata contrast (peak artifact) ---
    gates['S3_AGG_VS_STRATA'] = dict(
        registered=True, table=dict(agg=agg_tab, dc2=dc2_tab),
        detail='aggregate gamma=4 peak vs dc2-stratum peak (artifact refinement)')
    # --- anchors ---
    anchors = dict(
        A1_oppose_g8=opp_tab['g8']['share'],
        A1_esc_g8_n=opp_tab['g8']['n_esc'],
        A1_ok=bool(opp_tab['g8']['share'] == 1.0 and opp_tab['g8']['n_esc'] == 47),
        A2_ks2_g1=ks2_tab['g1'], A2_ok=bool(abs(ks2_tab['g1'] - 0.1923) < 5e-5),
        A3_dc2_g4=dc2_tab['g4'], A3_ok=bool(abs(dc2_tab['g4'] - 0.1731) < 5e-5),
        A3_dc0_g8=dc0_tab['g8'], A3_dc0_ok=bool(abs(dc0_tab['g8'] - 0.1250) < 5e-5))
    verdict = None
    if gates['G_OPPOSE_UNIV']['passed'] and gates['G_WINDOW_LOWER']['passed'] \
            and gates['G_WINDOW_UPPER_COMP']['passed']:
        verdict = 'VACUUM_WINDOW_BOUND_1_2'
    elif not gates['G_OPPOSE_UNIV']['passed']:
        verdict = 'MECHANISM_GAMMA_DEPENDENT'
    elif not gates['G_WINDOW_LOWER']['passed']:
        verdict = 'NO_LOWER_BOUND_G1'
    else:
        verdict = 'UPPER_CLOSURE_REAL'
    report = dict(verdict=verdict, prereg_sha=PREREG_SHA, gates=gates,
                  anchors=anchors)
    # raw rows first
    rows = dict(ks=ks, dc=dc)
    for g in GAMMAS:
        for s in STEPS:
            rows[f'g{g}_s{s}_sumM_am'] = zs[g][f'{s}:sumM_g{g}_am'].astype(np.int8)
    np.savez_compressed(os.path.join(RES, 'raw_qwen.npz'), **rows)
    with open(os.path.join(RES, 'report_qwen.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}')
    for gk, gv in gates.items():
        log(f'  {gk}: passed={gv.get("passed")}')
    log(f'  anchors: {anchors}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
