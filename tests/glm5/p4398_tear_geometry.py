# -*- coding: utf-8 -*-
"""P4398 DC2 TEAR ROW GEOMETRY — vacuum collapse test (zero GPU).

P4394 v1.2 early-step regime mechanization: dc2 rows escaping to class 0
under sumM g8 step1 = mutually-assured destruction of the two pulled
endpoints (push kills class 2, delta kills class 1), class 0 survives as
an untouched bystander (no directional pull; consistent with P4394
pushM 0/208 non-attractor). All data from frozen raw.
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

RES = os.path.join(HERE, 'result', 'p4398_tear_geometry')
P87_RES = os.path.join(HERE, 'result', 'p4387_push_delta')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P74_RES = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')

PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4398_tear_geometry_PREREG_v1.md'), 'rb').read()).hexdigest()

G_OPPOSE = 0.9
G_ADDFAIL = 0.8
G_KS1 = 0.1
G_KSOTH = 0.7
G_CTRL = 0.05
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_core():
    z = np.load(os.path.join(P87_RES, 'raw_qwen.npz'))
    r40 = np.load(os.path.join(P40_RES, 'raw_qwen.npz'))
    ks = r40['ks'].astype(np.int64)
    kd = r40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P74_RES, 'raw_qwen.npz'))
    wrong = z74['wrong'].astype(np.int64)
    # dc caliber = kd[wrong] (P4394 v1.2; ks[wrong] forbidden)
    dc = kd[wrong]
    base = {}
    for s in (1, 2, 3, 4):
        base[s] = np.load(os.path.join(
            P42_RES, f'base_qwen_step{s}.npz'))['base'].astype(np.float64)
    return z, ks, dc, base


def deltas(z, base, s, gtag):
    b = base[s]
    sm = z[f'{s}:sumM_g{gtag}_logits'].astype(np.float64)
    pm = z[f'{s}:pushM_g{gtag}_logits'].astype(np.float64)
    do = z[f'{s}:delta_only_logits'].astype(np.float64)
    Ds = sm - b
    Dp = pm - b
    Dd = do - b
    e = Ds - Dp - Dd
    return Ds, Dp, Dd, e, sm, b


def gate_table(Ds, Dp, Dd, e, esc):
    """Row-level gate stats on escape rows. Returns dict of shares."""
    n = int(esc.sum())
    if n == 0:
        return dict(n=0)
    opp = (Dp[esc][:, 2] < 0) & (Dd[esc][:, 1] < 0)
    addf = e[esc][:, 0] > 0
    return dict(
        n=n,
        oppose=round(float(opp.mean()), 4),
        addfail=round(float(addf.mean()), 4),
        e0_med=round(float(np.median(e[esc][:, 0])), 4),
        ds0_med=round(float(np.median(Ds[esc][:, 0])), 4),
        add0_med=round(float(np.median(Dp[esc][:, 0] + Dd[esc][:, 0])), 4),
        e_med_abs=[round(float(x), 4) for x in
                   np.median(np.abs(e[esc]), axis=0)])


def analyze(z, ks, dc, base):
    gates = {}
    d2 = dc == 2
    # --- G-OPPOSE + G-ADD-FAIL (step1 g8 primary) ---
    Ds1, Dp1, Dd1, e1, sm1, b1 = deltas(z, base, 1, 8)
    esc1 = d2 & (z['1:sumM_g8_am'].astype(np.int64) == 0)
    t1 = gate_table(Ds1, Dp1, Dd1, e1, esc1)
    gates['G_OPPOSE'] = dict(passed=bool(t1.get('n') and t1['oppose'] >= G_OPPOSE),
                             gate=G_OPPOSE, table=t1,
                             detail='esc rows: push suppresses c2 & delta suppresses c1')
    gates['G_ADD_FAIL'] = dict(passed=bool(t1.get('n') and t1['addfail'] >= G_ADDFAIL),
                               gate=G_ADDFAIL, table=t1,
                               detail='esc rows: interaction term on class0 positive')
    # --- G-KS-STRAT (step1) ---
    strat = {}
    for c in range(3):
        m = d2 & (ks == c)
        strat[f'ks{c}'] = dict(n=int(m.sum()),
                               rate=round(float(
                                   (z['1:sumM_g8_am'].astype(np.int64)[m] == 0).mean()), 4))
    c_ks = (strat['ks1']['rate'] <= G_KS1
            and strat['ks0']['rate'] >= G_KSOTH
            and strat['ks2']['rate'] >= G_KSOTH)
    gates['G_KS_STRAT'] = dict(passed=bool(c_ks),
                               gate=dict(ks1_le=G_KS1, others_ge=G_KSOTH),
                               table=strat,
                               detail='step1 escape rate by ks (baseline-depth exemption)')
    # --- G-CTRL-SAME (sumP same-direction control) ---
    amp1 = z['1:sumP_g8_am'].astype(np.int64)
    ctrl_rate = float((amp1[d2] == 0).mean())
    gates['G_CTRL_SAME'] = dict(
        passed=bool(ctrl_rate <= G_CTRL), gate=G_CTRL,
        rate=round(ctrl_rate, 4), n=int(d2.sum()),
        dist=[int((amp1[d2] == c).sum()) for c in range(3)],
        detail='sumP g8 dc2 rows escape rate (same-direction control)')
    # --- support S1: step2 retest ---
    Ds2, Dp2, Dd2, e2, sm2, b2 = deltas(z, base, 2, 8)
    esc2 = d2 & (z['2:sumM_g8_am'].astype(np.int64) == 0)
    t2 = gate_table(Ds2, Dp2, Dd2, e2, esc2)
    strat2 = {f'ks{c}': round(float(
        (z['2:sumM_g8_am'].astype(np.int64)[d2 & (ks == c)] == 0).mean()), 4)
        for c in range(3)}
    gates['S1_STEP2'] = dict(registered=True, table=dict(gate_stats=t2,
                              ks_strat=strat2),
                             detail='step2 retest (registered, decay expected)')
    # --- support S2: g4 dose ---
    Ds4, Dp4, Dd4, e4, sm4, b4 = deltas(z, base, 1, 4)
    esc4 = d2 & (z['1:sumM_g4_am'].astype(np.int64) == 0)
    t4 = gate_table(Ds4, Dp4, Dd4, e4, esc4)
    gates['S2_G4'] = dict(registered=True, table=t4,
                          detail='g4 dose support at step1 (registered)')
    # --- support S3: single-arm reference on dc2 rows ---
    pm1am = z['1:pushM_g8_am'].astype(np.int64)
    do1am = z['1:delta_only_am'].astype(np.int64)
    s3 = dict(
        pushM_esc_dist=[int((pm1am[esc1] == c).sum()) for c in range(3)],
        pushM_keep_dist=[int((pm1am[d2 & ~esc1] == c).sum()) for c in range(3)],
        delta_esc_dist=[int((do1am[esc1] == c).sum()) for c in range(3)],
        delta_keep_dist=[int((do1am[d2 & ~esc1] == c).sum()) for c in range(3)])
    gates['S3_SINGLE_ARM'] = dict(registered=True, table=s3,
                                  detail='single-arm landing on esc vs keep dc2 rows')
    # --- support S5: vacuum composition (S4 e spectrum inside t1/t2/t4) ---
    gates['S5_VACUUM_COMP'] = dict(
        registered=True, table=dict(step1=dict(
            add0_med=t1.get('add0_med'), ds0_med=t1.get('ds0_med'),
            e0_med=t1.get('e0_med'))),
        detail='directional suppression compensated by interaction lift')
    # --- anchors ---
    anchors = dict(
        A1_esc_n=int(esc1.sum()),
        A2_ks_dist=[int((ks[esc1] == c).sum()) for c in range(3)],
        A3_sumP_dist=[int((amp1[d2] == c).sum()) for c in range(3)],
        A4_e0_med=t1.get('e0_med'))
    anchors['A1_ok'] = bool(anchors['A1_esc_n'] == 47)
    anchors['A2_ok'] = bool(anchors['A2_ks_dist'] == [24, 0, 23])
    anchors['A3_ok'] = bool(anchors['A3_sumP_dist'] == [0, 0, 78])
    anchors['A4_ok'] = bool(abs(anchors['A4_e0_med'] - 3.125) < 5e-5)
    # --- verdict ---
    verdict = None
    if not gates['G_CTRL_SAME']['passed']:
        verdict = 'CTRL_FAIL'
    elif (gates['G_OPPOSE']['passed'] and gates['G_ADD_FAIL']['passed']
            and gates['G_KS_STRAT']['passed']):
        verdict = 'TEAR_VACUUM_COLLAPSE'
    elif not (gates['G_OPPOSE']['passed'] and gates['G_ADD_FAIL']['passed']):
        verdict = 'TEAR_GEOM_ALT'
    else:
        verdict = 'TEAR_MIXED'
    return dict(verdict=verdict, gates=gates, anchors=anchors,
                prereg_sha=PREREG_SHA)


def selftest():
    # toy 1: oppose sign
    Dp = np.array([[1.0, 0.5, -2.0], [0.0, 0.0, 0.0]])
    Dd = np.array([[0.1, -3.0, 1.0], [0.0, 0.0, 0.0]])
    esc = np.array([True, False])
    opp = (Dp[esc][:, 2] < 0) & (Dd[esc][:, 1] < 0)
    assert float(opp.mean()) == 1.0
    # toy 2: interaction identity
    b = np.array([1.0, 2.0, 3.0])
    sm = np.array([4.0, 1.0, 0.5])
    pm = np.array([0.5, 3.0, 0.2])
    do = np.array([1.2, 0.3, 4.0])
    e = (sm - b) - (pm - b) - (do - b)
    assert abs(e[0] - (4.0 - 0.5 - 1.2 + 1.0)) < 1e-12  # = sm-pm-do+b
    # toy 3: ks stratify
    am = np.array([1, 1, 0, 0])
    ksg = np.array([1, 1, 0, 2])
    assert abs(float((am[ksg == 1] == 0).mean()) - 0.0) < 1e-12
    assert abs(float((am[ksg == 0] == 0).mean()) - 1.0) < 1e-12
    # toy 4: same-direction control
    amp = np.array([2, 2, 2, 1])
    d2m = np.array([True, True, True, False])
    assert float((amp[d2m] == 0).mean()) == 0.0
    print('SELFTEST PASS')


def smoke():
    z, ks, dc, base = load_core()
    assert ks.shape == (156,) and dc.shape == (156,)
    assert z['1:sumM_g8_logits'].shape == (156, 3)
    assert base[1].shape == (156, 3)
    assert (z['1:sumP_g8_am'].astype(np.int64) >= 0).all()
    print('SMOKE PASS')


def main():
    os.makedirs(RES, exist_ok=True)
    z, ks, dc, base = load_core()
    r = analyze(z, ks, dc, base)
    # raw rows first (先落盘纪律)
    rows = dict(ks=ks, dc=dc)
    for s in (1, 2):
        Ds, Dp, Dd, e, sm, b = deltas(z, base, s, 8)
        rows[f's{s}_Ds'] = Ds.astype(np.float32)
        rows[f's{s}_Dp'] = Dp.astype(np.float32)
        rows[f's{s}_Dd'] = Dd.astype(np.float32)
        rows[f's{s}_e'] = e.astype(np.float32)
        rows[f's{s}_sumM_am'] = z[f'{s}:sumM_g8_am'].astype(np.int8)
        rows[f's{s}_sumP_am'] = z[f'{s}:sumP_g8_am'].astype(np.int8)
    np.savez_compressed(os.path.join(RES, 'raw_qwen.npz'), **rows)
    with open(os.path.join(RES, 'report_qwen.json'), 'w',
              encoding='utf-8') as f:
        json.dump(r, f, indent=1, default=str)
    log(f"P4398 verdict: {r['verdict']}")
    for gk, gv in r['gates'].items():
        log(f"  {gk}: passed={gv.get('passed')}")
    log(f"  anchors: {r['anchors']}")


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
