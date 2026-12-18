# -*- coding: utf-8 -*-
"""P4394 CLASS0 THIRD STATE ESCAPE — qwen sumM 第三态逃逸机制定位（零 GPU）.

H-A 吸引子拉走 vs H-B 内容赢+方向弱侧阈控。数据全复用冻结 raw。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4394_class0_escape')
P87_RES = os.path.join(HERE, 'result', 'p4387_push_delta')
P74_RES = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
PREREG_SHA = 'c7084d6583604a324e71a3979eb2ed128bf36a32c7d496afff3953df6ee49028'

EP_M = 1          # qwen sumM 端点类
STEPS = (1, 2, 3, 4)
TAU_GRID = (-4, -3, -2, -1, 0, 1, 2)
G_REGIME = 0.9    # v1.2: step1 dc2 share / step4 dc0 share
G_DC0_LATE = 0.7  # v1.2: dc0 rows step4 content-win
G_PUSH = 0.02     # pushM g8 逃逸率门
G_RATIO_DC2 = 3.0  # v1.2: dc2-row mep split ratio
MEP_TAU = 1.0     # 主分层 tau


def log(msg):
    print(msg, flush=True)


def load_material():
    z = np.load(os.path.join(P87_RES, 'raw_qwen.npz'))
    r40 = np.load(os.path.join(P87_RES.replace('p4387_push_delta',
                                               'p4340_src_dm'), 'raw_qwen.npz'))
    ks = r40['ks'].astype(np.int64)
    kd = r40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P74_RES, 'raw_qwen.npz'))
    wrong = z74['wrong'].astype(np.int64)
    # PREREG v1.1: content class of D[wrong[j]] = kd[wrong[j]] (delta_only
    # hit 0.81-0.99 vs ks[wrong] 0.00-0.16; P4395 v1.1勘误连带)
    dc = kd[wrong]
    return z, ks, dc


def base_step(s):
    b = np.load(os.path.join(P42_RES, f'base_qwen_step{s}.npz'))['base']
    return b.astype(np.float64)


def mep1_of(b):
    oth = b.copy()
    oth[np.arange(b.shape[0]), EP_M] = -1e9
    return b[np.arange(b.shape[0]), EP_M] - oth.max(axis=1)


def analyze(z, ks, dc):
    gates = {}
    # --- G-REGIME-SHIFT (v1.2 primary) ---
    regime = {}
    for g in (8, 4):
        for s in STEPS:
            sm = z[f'{s}:sumM_g{g}_am'].astype(np.int64)
            esc = sm == 0
            n = int(esc.sum())
            regime[f'g{g}_s{s}'] = dict(
                n=n,
                dc2_share=round(float((dc[esc] == 2).mean()), 4) if n else None,
                dc0_share=round(float((dc[esc] == 0).mean()), 4) if n else None)
    c_rs1 = regime['g8_s1']['dc2_share'] >= G_REGIME
    c_rs4 = regime['g8_s4']['dc0_share'] >= G_REGIME
    gates['G_REGIME_SHIFT'] = dict(
        passed=bool(c_rs1 and c_rs4), gate=G_REGIME, table=regime,
        detail='escape-row dc2 share step1 / dc0 share step4 (g8)')
    # --- G-DC0-LATE (v1.2) ---
    dc0_late = {}
    for g in (8, 4):
        sm4 = z[f'4:sumM_g{g}_am'].astype(np.int64)
        m = dc == 0
        dc0_late[f'g{g}'] = dict(n=int(m.sum()),
                                 win=int((sm4[m] == 0).sum()),
                                 rate=round(float((sm4[m] == 0).mean()), 4))
    gates['G_DC0_LATE'] = dict(
        passed=bool(all(v['rate'] >= G_DC0_LATE for v in dc0_late.values())),
        gate=G_DC0_LATE, table=dc0_late,
        detail='dc0 rows sumM content-win rate at step4')
    # --- G-PUSH-CTL ---
    push_esc = {}
    for g in (8, 4):
        tot = 0
        for s in STEPS:
            pm = z[f'{s}:pushM_g{g}_am'].astype(np.int64)
            m = dc == 0
            e = int((pm[m] == 0).sum())
            push_esc[f'g{g}_s{s}'] = e
            if g == 8:
                tot += e
    gates['G_PUSH_CTL'] = dict(
        passed=bool(tot / (52 * 4) <= G_PUSH), gate=G_PUSH,
        table=push_esc, detail='pushM g8 dc0 rows escape count (pool /208)')
    # --- G-MEP-DC2 (v1.2) + G-MEP all-rows (support) ---
    escs, meps, d2s = [], [], []
    for s in STEPS:
        b = base_step(s)
        sm = z[f'{s}:sumM_g8_am'].astype(np.int64)
        escs.append((sm == 0).astype(np.int64))
        meps.append(mep1_of(b))
        d2s.append((dc == 2).astype(bool))
    e = np.concatenate(escs)
    m = np.concatenate(meps)
    d2 = np.concatenate(d2s)
    hi = (m >= MEP_TAU) & d2
    lo = (m < MEP_TAU) & d2
    r_hi = float(e[hi].mean())
    r_lo = float(e[lo].mean())
    gates['G_MEP_DC2'] = dict(
        passed=bool(r_lo / max(r_hi, 1e-12) >= G_RATIO_DC2),
        gate=dict(tau=MEP_TAU, ratio=G_RATIO_DC2),
        rate_hi=round(r_hi, 4), n_hi=int(hi.sum()),
        rate_lo=round(r_lo, 4), n_lo=int(lo.sum()),
        ratio=round(r_lo / max(r_hi, 1e-12), 4),
        detail='dc2 rows only: escape rate by baseline endpoint margin')
    # support: all-rows tau grid (v1.0 G-MEP retained as support)
    tau_tab = []
    for tau in TAU_GRID:
        hh = m >= tau
        tau_tab.append(dict(tau=tau,
                            rate_hi=round(float(e[hh].mean()), 4),
                            rate_lo=round(float(e[~hh].mean()), 4),
                            n_hi=int(hh.sum())))
    gates['G_MEP_ALL_SUPPORT'] = dict(
        table=tau_tab, registered=True,
        detail='all-rows pooled tau grid (v1.0 gate demoted to support)')
    # --- G-GEO (exploratory, no gate) ---
    z0 = np.load(os.path.join(P38_RES, 'states_qwen_step0.npz'))
    Hr = z0['Hr'].astype(np.float64)
    U_src, _ = P19.source_subspaces('qwen', 39)
    cg = np.stack([Hr[ks == g].mean(axis=0) for g in range(3)])
    mu = Hr.mean(axis=0)
    geo = {}
    for g in range(3):
        v = cg[g] - mu
        v = v / np.linalg.norm(v)
        geo[f'c{g}_minus_mu'] = [round(float(abs(v @ U_src[j])), 4)
                                 for j in range(3)]
    for (ga, gb) in ((0, 1), (0, 2), (1, 2)):
        v = cg[ga] - cg[gb]
        v = v / np.linalg.norm(v)
        geo[f'pair_{ga}{gb}'] = [round(float(abs(v @ U_src[j])), 4)
                                 for j in range(3)]
    gates['G_GEO'] = dict(exploratory=True, table=geo,
                          detail='|cos| of class centroid deltas vs U_src axes')
    # --- anchors ---
    anchors = {}
    sm1 = z['1:sumM_g8_am'].astype(np.int64)
    anchors['A1_esc_n'] = int((sm1 == 0).sum())
    anchors['A1_ok'] = bool(anchors['A1_esc_n'] == 47)
    anchors['A2_dc0_n'] = int((dc == 0).sum())
    anchors['A2_ok'] = bool(anchors['A2_dc0_n'] == 52)
    anchors['A3_dc2_n_hi'] = int(hi.sum())
    anchors['A3_rate_hi_recheck'] = round(r_hi, 6)
    # v1.2: dc2 rows mep>=1 n==103 (frozen calibration)
    anchors['A3_ok'] = bool(anchors['A3_dc2_n_hi'] == 103)
    # --- steps table (dual caliber) ---
    steps_tab = []
    for s in STEPS:
        sm = z[f'{s}:sumM_g8_am'].astype(np.int64)
        esc = sm == 0
        steps_tab.append(dict(
            step=s,
            esc_n=int(esc.sum()),
            esc_rate=round(float(esc.mean()), 4),
            dc2_share=round(float((dc[esc] == 2).mean()), 4) if esc.any() else None,
            dc0_share=round(float((dc[esc] == 0).mean()), 4) if esc.any() else None))
    verdict = None
    if (gates['G_REGIME_SHIFT']['passed'] and gates['G_DC0_LATE']['passed']
            and gates['G_PUSH_CTL']['passed']
            and gates['G_MEP_DC2']['passed']):
        verdict = 'ESCAPE_REGIMESHIFT_THRESH'
    elif not gates['G_PUSH_CTL']['passed']:
        verdict = 'ESCAPE_ATTRACTOR_CANDIDATE'
    else:
        verdict = 'MIXED_PARTIAL'
    return dict(verdict=verdict, gates=gates, anchors=anchors,
                steps_table=steps_tab,
                prereg_sha=PREREG_SHA)


def selftest():
    # v1.2 toy: escape-row dc2 share
    sm = np.array([0, 1, 0, 1, 2, 1])
    dc = np.array([2, 1, 2, 0, 1, 2])
    esc = sm == 0
    assert abs(float((dc[esc] == 2).mean()) - 1.0) < 1e-12
    # dc0-late toy
    sm4 = np.array([0, 0, 1, 1, 2, 1])
    dc0 = np.array([0, 0, 1, 2, 1, 2]) == 0
    assert abs(float((sm4[dc0] == 0).mean()) - 1.0) < 1e-12
    # dc2-only mep split toy: hi group lower escape
    e = np.array([0, 1, 1, 0, 0, 0])
    mm = np.array([2.0, 0.5, -1.0, 2.0, 3.0, 1.5])
    d2 = np.array([True, True, True, False, False, True])
    hi = (mm >= 1.0) & d2
    lo = (mm < 1.0) & d2
    # rows 0(mep2,esc0) in hi; rows 1,2 in lo (esc1,esc1)
    assert abs(float(e[hi].mean()) - 0.0) < 1e-12
    assert abs(float(e[lo].mean()) - 1.0) < 1e-12
    # mep1 computation
    b = np.array([[3.0, 1.0, 2.0], [1.0, 4.0, 0.5]])
    oth = b.copy()
    oth[np.arange(2), EP_M] = -1e9
    mep = b[np.arange(2), EP_M] - oth.max(axis=1)
    assert abs(mep[0] - (-2.0)) < 1e-12 and abs(mep[1] - 3.0) < 1e-12
    # centroid geometry toy: orthogonal axes
    cg = np.eye(3) * 4.0
    mu = np.zeros(3)
    U = np.eye(3)
    for g in range(3):
        v = cg[g] - mu
        v = v / np.linalg.norm(v)
        assert abs(abs(v @ U[g]) - 1.0) < 1e-12
    print('SELFTEST PASS')


def smoke():
    z, ks, dc = load_material()
    assert ks.shape == (156,) and dc.shape == (156,)
    sm = z['1:sumM_g8_am']
    assert sm.shape == (156,)
    b = base_step(1)
    assert b.shape == (156, 3)
    z0 = np.load(os.path.join(P38_RES, 'states_qwen_step0.npz'))
    assert z0['Hr'].shape == (156, 5120)
    print('SMOKE PASS')


def main(model):
    assert model == 'qwen', 'P4394 is qwen-only (frozen raw caliber)'
    os.makedirs(RES, exist_ok=True)
    z, ks, dc = load_material()
    r = analyze(z, ks, dc)
    # 先落盘 raw（rows 级）再 report
    rows = {}
    for s in STEPS:
        sm = z[f'{s}:sumM_g8_am'].astype(np.int64)
        b = base_step(s)
        rows[f's{s}_sumM_am'] = sm
        rows[f's{s}_mep1'] = mep1_of(b).astype(np.float32)
    rows['ks'] = ks
    rows['dc'] = dc
    np.savez_compressed(os.path.join(RES, 'raw_qwen.npz'), **rows)
    with open(os.path.join(RES, 'report_qwen.json'), 'w',
              encoding='utf-8') as f:
        json.dump(r, f, indent=1, default=str)
    log(f"P4394 verdict: {r['verdict']}")
    for gk, gv in r['gates'].items():
        log(f"  {gk}: passed={gv.get('passed')}")
    log(f"  anchors: {r['anchors']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main(a.model)
