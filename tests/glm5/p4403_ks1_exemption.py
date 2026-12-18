# -*- coding: utf-8 -*-
"""P4403 KS1 EXEMPTION QUANTITATIVE RULE (zero GPU).

Mechanization of the P4398 ks1 exemption: additive margin-net rule works
descriptively for landing (cf-argmax), but the ks1 stratum itself is
protected by the interaction term specifically (additive rule FAILS on
ks1 rows while e_1>0 always). Frozen raw only.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RES = os.path.join(HERE, 'result', 'p4403_ks1_exemption')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4403_ks1_exemption_PREREG_v1.md'), 'rb').read()).hexdigest()

G_ACC = 0.85
G_DRHO = -0.10
G_E1 = 0.9
G_COMP = 0.5
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_step(s):
    r40 = np.load(os.path.join(HERE, 'result/p4340_src_dm/raw_qwen.npz'))
    ks = r40['ks'].astype(np.int64)
    kd = r40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(HERE, 'result/p4374_wrongdonor_ctrl/raw_qwen.npz'))
    wrong = z74['wrong'].astype(np.int64)
    dc = kd[wrong]
    z = np.load(os.path.join(HERE, 'result/p4387_push_delta/raw_qwen.npz'))
    base = np.load(os.path.join(P42_RES, f'base_qwen_step{s}.npz'))['base'].astype(np.float64)
    sm = z[f'{s}:sumM_g8_logits'].astype(np.float64)
    pm = z[f'{s}:pushM_g8_logits'].astype(np.float64)
    do = z[f'{s}:delta_only_logits'].astype(np.float64)
    am = z[f'{s}:sumM_g8_am'].astype(np.int64)
    Dp = pm - base
    Dd = do - base
    Ds = sm - base
    e = Ds - Dp - Dd
    return ks, dc, base, Dp, Dd, Ds, e, am


def selftest():
    # toy: cf pred vs esc accuracy
    base = np.array([[1.0, 2.0, 0.5], [0.5, 3.0, 0.2]])
    Dp = np.zeros((2, 3))
    Dd = np.array([[0.0, -2.0, 0.0], [0.0, 0.0, 0.0]])
    cf = base + Dp + Dd
    pred = (cf.argmax(1) == 0).astype(int)
    esc = np.array([1, 0])
    assert float((pred == esc).mean()) == 1.0
    # toy: spearman difference sign
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0, 0, 1, 1])
    r1 = st.spearmanr(x, y).statistic
    assert r1 > 0
    log('selftest PASS')


def smoke():
    ks, dc, base, Dp, Dd, Ds, e, am = load_step(1)
    assert ks.shape == (156,) and base.shape == (156, 3)
    assert (am >= 0).all()
    log('SMOKE PASS')


def main():
    os.makedirs(RES, exist_ok=True)
    ks, dc, base, Dp, Dd, Ds, e, am = load_step(1)
    d2 = dc == 2
    esc = (am[d2] == 0).astype(int)
    # --- G-RULE-EFFICACY ---
    cf = base + Dp + Dd
    pred_esc = (cf.argmax(1) == 0).astype(int)
    acc = float((pred_esc[d2] == esc).mean())
    match = float((cf[d2].argmax(1) == am[d2]).mean())
    g_acc = bool(acc >= G_ACC)
    # --- G-RANK-INCR ---
    mep = base[:, 1] - np.maximum(base[:, 0], base[:, 2])
    comp = (base[:, 1] - base[:, 0]) + (Dd[:, 1] - Dd[:, 0]) + (Dp[:, 1] - Dp[:, 0])
    rho_mep = float(st.spearmanr(mep[d2], esc).statistic)
    rho_comp = float(st.spearmanr(comp[d2], esc).statistic)
    g_rho = bool((rho_comp - rho_mep) <= G_DRHO)
    # --- G-KS1-INTERACT ---
    m1 = d2 & (ks == 1)
    e1_pos = float((e[m1][:, 1] > 0).mean())
    comp_pos = float((comp[m1] > 0).mean())
    g_ks1 = bool(e1_pos >= G_E1 and comp_pos <= G_COMP)
    verdict = ('EXEMPTION_INTERACTION_PROTECT' if (g_acc and g_rho and g_ks1)
               else ('RULE_FAIL_DESCR_ONLY' if not g_acc
                     else 'EXEMPTION_ADDITIVE'))
    # --- S1/S3: step2 decay ---
    ks2_, dc2_, base2, Dp2, Dd2, Ds2, e2_, am2 = load_step(2)
    cf2 = base2 + Dp2 + Dd2
    esc2 = (am2[d2] == 0).astype(int)
    acc2 = float(((cf2.argmax(1) == 0).astype(int)[d2] == esc2).mean())
    match2 = float((cf2[d2].argmax(1) == am2[d2]).mean())
    e1_med_s1 = [round(float(x), 4) for x in np.median(e[m1], axis=0)]
    e1_med_s2 = [round(float(x), 4) for x in np.median(e2_[m1], axis=0)]
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_RULE_EFFICACY=dict(passed=g_acc, gate=G_ACC, acc=round(acc, 4)),
            G_RANK_INCR=dict(passed=g_rho, gate=G_DRHO,
                             rho_mep=round(rho_mep, 4),
                             rho_comp=round(rho_comp, 4),
                             delta=round(rho_comp - rho_mep, 4)),
            G_KS1_INTERACT=dict(passed=g_ks1, gate=dict(e1_ge=G_E1, comp_le=G_COMP),
                                e1_pos=round(e1_pos, 4),
                                comp_pos=round(comp_pos, 4))),
        anchors=dict(
            A1_esc_n=int(esc.sum()), A1_ok=bool(int(esc.sum()) == 47),
            A2_acc=round(acc, 4), A2_ok=bool(abs(acc - 0.8974) < 5e-5),
            A3_rho_comp=round(rho_comp, 4),
            A3_ok=bool(abs(rho_comp - (-0.8279)) < 5e-4)),
        support=dict(
            S0_deltanet_rho=-0.8384,
            S1_argmax_match=dict(step1=round(match, 4), step2=round(match2, 4)),
            S2_ks1_e_med=dict(step1=e1_med_s1, step2=e1_med_s2),
            S3_step2_cf_acc=round(acc2, 4)))
    # raw rows first
    rows = dict(ks=ks, dc=dc, esc=esc.astype(np.int8),
                cf_argmax=cf[d2].argmax(1).astype(np.int8),
                mep=mep.astype(np.float32),
                comp=comp.astype(np.float32))
    for s in (1, 2):
        _, _, b_, Dp_, Dd_, Ds_, e_, _ = load_step(s)
        rows[f's{s}_e'] = e_.astype(np.float32)
        rows[f's{s}_sumM_am'] = np.load(os.path.join(
            HERE, 'result/p4387_push_delta/raw_qwen.npz'))[f'{s}:sumM_g8_am'].astype(np.int8)
    np.savez_compressed(os.path.join(RES, 'raw_qwen.npz'), **rows)
    with open(os.path.join(RES, 'report_qwen.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}')
    log(f'  G_RULE_EFFICACY acc={acc:.4f}  G_RANK_INCR d_rho={rho_comp-rho_mep:.4f}')
    log(f'  G_KS1_INTERACT e1_pos={e1_pos:.4f} comp_pos={comp_pos:.4f}')
    log(f'  anchors: {report["anchors"]}')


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
