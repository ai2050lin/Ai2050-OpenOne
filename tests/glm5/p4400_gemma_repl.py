# -*- coding: utf-8 -*-
"""P4400 GEMMA DOUBLE-REGIME REPLICATION TEST (zero GPU).

P4394 v1.2 qwen escape double-regime replicated on gemma? Unified escape
caliber: sumM_am not in {endpoint class, dc class}. All data frozen
(P4387 gemma+qwen raw).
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
import p4387_push_delta as P87  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4400_gemma_repl')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4400_gemma_repl_PREREG_v1.md'), 'rb').read()).hexdigest()

STEPS = (1, 2, 3, 4)
G_REPL_RATE = 0.02
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_dc(model):
    r40 = np.load(os.path.join(P87.P40_RES, f'raw_{model}.npz'))
    kd = r40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P87.P74_RES, f'raw_{model}.npz'))
    wrong = z74['wrong'].astype(np.int64)
    return kd[wrong]


def selftest():
    # unified escape caliber toy: endpoint=0, dc=2 -> escape = am not in {0,2}
    am = np.array([0, 2, 1, 0])
    dcv = np.array([2, 2, 2, 0])
    ep = 0
    esc = (am != ep) & (am != dcv)
    assert esc.tolist() == [False, False, True, False]
    # gemma cfg
    assert P87.PUSH_CFG['gemma'] == (1, 1, 0)
    log('selftest PASS')


def smoke():
    z = np.load(os.path.join(P87.RES, 'raw_gemma.npz'))
    assert z['1:sumM_g8_am'].shape == (156,)
    dc = load_dc('gemma')
    assert dc.shape == (156,)
    log('SMOKE PASS')


def main():
    os.makedirs(RES, exist_ok=True)
    zg = np.load(os.path.join(P87.RES, 'raw_gemma.npz'))
    zq = np.load(os.path.join(P87.RES, 'raw_qwen.npz'))
    dcg = load_dc('gemma')
    dcq = load_dc('qwen')
    EP_M_G, EP_P_G = P87.PUSH_CFG['gemma'][2], P87.PUSH_CFG['gemma'][1]  # 0, 1
    EP_P_Q = P87.PUSH_CFG['qwen'][1]  # 2

    # --- G-REPL-ABSENT: gemma sumM_g8 unified escape ---
    esc_g8, esc_g4, epM_rates = [], [], []
    for s in STEPS:
        sm = zg[f'{s}:sumM_g8_am'].astype(np.int64)
        esc_g8.append((sm != EP_M_G) & (sm != dcg))
        sm4 = zg[f'{s}:sumM_g4_am'].astype(np.int64)
        esc_g4.append((sm4 != EP_M_G) & (sm4 != dcg))
        pm = zg[f'{s}:pushM_g8_am'].astype(np.int64)
        epM_rates.append(float((pm == EP_M_G).mean()))
    n8 = int(np.concatenate(esc_g8).sum())
    n4 = int(np.concatenate(esc_g4).sum())
    rate8 = n8 / 624.0
    g_repl = bool(rate8 <= G_REPL_RATE)
    g_push = bool(all(r == 1.0 for r in epM_rates))
    # A2a: non-endpoint caliber (v1.1 erratum split)
    n_nonend_g4 = int(np.concatenate(
        [(zg[f'{s}:sumM_g4_am'].astype(np.int64) != EP_M_G)
         for s in STEPS]).sum())
    # --- G-SYM-PUSHP: pushP on dc==EP_P rows, both models ---
    sym = {}
    for s in STEPS:
        pp_g = zg[f'{s}:pushP_g8_am'].astype(np.int64)
        m_g = dcg == EP_P_G
        pp_q = zq[f'{s}:pushP_g8_am'].astype(np.int64)
        m_q = dcq == EP_P_Q
        sym[f's{s}'] = dict(gemma=round(float((pp_g[m_g] == EP_P_G).mean()), 4),
                            qwen=round(float((pp_q[m_q] == EP_P_Q).mean()), 4))
    g_sym = bool(all(v['gemma'] == 1.0 and v['qwen'] == 1.0
                     for v in sym.values()))
    verdict = ('REPLICATION_ABSENT_MODEL_SPECIFIC' if g_repl
               else 'REPLICATION_PARTIAL')
    # --- S1: g4 escape row detail ---
    m4 = np.concatenate(esc_g4)
    steps_arr = np.concatenate([np.full(156, s) for s in STEPS])
    s1_rows = []
    for i in np.where(m4)[0]:
        s1_rows.append(dict(step=int(steps_arr[i]), dc=int(dcg[i % 156]),
                            ks_landing=int(np.concatenate(
                                [zg[f'{s}:sumM_g4_am'].astype(np.int64)
                                 for s in STEPS])[i])))
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_REPL_ABSENT=dict(passed=g_repl, gate=G_REPL_RATE,
                               n_esc_g8=n8, rate_g8=round(rate8, 4),
                               n_esc_g4=n4, rate_g4=round(n4 / 624.0, 4)),
            G_PUSH_DETERMINED=dict(passed=g_push,
                                   rates=[round(r, 4) for r in epM_rates]),
            G_SYM_PUSHP=dict(passed=g_sym, table=sym)),
        anchors=dict(
            A1_g8_esc=n8, A1_ok=bool(n8 == 0),
            A2a_g4_nonendpoint=n_nonend_g4, A2a_ok=bool(n_nonend_g4 == 4),
            A2b_g4_esc_unified=n4, A2b_ok=bool(n4 == 0),
            A3_pushM_ep1=bool(g_push), A3_ok=bool(g_push),
            A4_sym_all_1=bool(g_sym), A4_ok=bool(g_sym)),
        support=dict(
            S1_g4_escape_rows=s1_rows,
            S2_qwen_ref=dict(sumM_g8_escape=0.2532, step1_esc_n=47),
            S3_note='gemma delta_only hit 0.551 below gate (P4374); not recomputed'))
    # raw rows first
    rows = dict(dcg=dcg, dcq=dcq)
    for s in STEPS:
        rows[f's{s}_g_sumM_am'] = zg[f'{s}:sumM_g8_am'].astype(np.int8)
        rows[f's{s}_g4_sumM_am'] = zg[f'{s}:sumM_g4_am'].astype(np.int8)
        rows[f's{s}_g_pushP_am'] = zg[f'{s}:pushP_g8_am'].astype(np.int8)
        rows[f's{s}_q_pushP_am'] = zq[f'{s}:pushP_g8_am'].astype(np.int8)
    np.savez_compressed(os.path.join(RES, 'raw_dual.npz'), **rows)
    with open(os.path.join(RES, 'report_dual.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}')
    log(f'  G_REPL_ABSENT: g8 esc {n8}/624 ({rate8:.4f}), g4 esc {n4}/624')
    log(f'  G_PUSH_DETERMINED: {epM_rates}')
    log(f'  G_SYM_PUSHP: {sym}')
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
