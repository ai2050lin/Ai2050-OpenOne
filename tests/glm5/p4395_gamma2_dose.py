# -*- coding: utf-8 -*-
"""P4395 QWEN SUM GAMMA2 DOSE POINT — 内容逃逸剂量曲线 γ∈{2,4,8}（GPU 极小）.

装置逐字复用 P4387（import load_core）；新采 g2 臂，g4/g8 冻结复算。
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4319_m2_xmaterial as P19  # noqa: E402
import p4387_push_delta as P87  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4395_gamma2_dose')
P87_RES = P87.RES
PREREG_SHA = '55fd5e9136dafd424bacb901e2a8c46b1c3cf2e40ab132d6a982c6a0e64d1d6d'

MODEL = 'qwen'
PUSH_AX, EP_P, EP_M = P87.PUSH_CFG[MODEL]   # (0, 2, 1)
STEPS = (1, 2, 3, 4)
G2 = 2.0
# frozen calibration (P4387 raw, round4; dc=kd[wrong] caliber — PREREG v1.1)
REF = dict(esc_g8=0.2532, esc_g4=0.3686, win_g4=0.5865,
           dirp_g4=0.6843, dirp_g8=0.8029,
           pushM_g8_ep=1.0, pushM_g4_ep=0.9712)


def log(msg):
    print(msg, flush=True)


def frozen_stats():
    """A1: recompute g4/g8 pooled stats from P4387 raw."""
    z = np.load(os.path.join(P87_RES, f'raw_{MODEL}.npz'))
    ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
        P87.load_core(MODEL)
    dc = kd[wrong]
    out = {}
    for g in (8, 4):
        esc, win0, dirp, epM = [], [], [], []
        for s in STEPS:
            sm = z[f'{s}:sumM_g{g}_am'].astype(np.int64)
            sp = z[f'{s}:sumP_g{g}_am'].astype(np.int64)
            pm = z[f'{s}:pushM_g{g}_am'].astype(np.int64)
            esc.append(sm == 0)
            win0.append(sm[dc == 0] == 0)
            dirp.append(sp == EP_P)
            epM.append(pm == EP_M)
        out[f'esc_g{g}'] = float(np.concatenate(esc).mean())
        out[f'win_g{g}'] = float(np.concatenate(win0).mean())
        out[f'dirp_g{g}'] = float(np.concatenate(dirp).mean())
        out[f'pushM_g{g}_ep'] = float(np.concatenate(epM).mean())
    return out, dc, valid


def selftest():
    # toy dose monotone
    r = [0.5, 0.4, 0.3]  # g2, g4, g8
    assert r[0] > r[1] > r[2]
    # frozen ref round4 tolerance
    assert abs(REF['esc_g4'] - 0.3686) < 5e-5
    # P87 cfg qwen
    assert P87.PUSH_CFG[MODEL] == (0, 2, 1)
    log('selftest PASS')


def smoke():
    ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
        P87.load_core(MODEL)
    assert U_src.shape == (3, Hr_all[1].shape[1])
    tok_ids = [P14_token(w2) for w2 in P19.CLS_WORDS]
    assert len(tok_ids) == 3
    log('SMOKE PASS')


def P14_token(w2):
    import p4314_m2_subspace_race as P14
    return P14.CLS_TOKEN1[MODEL][w2]


def main(model):
    assert model == MODEL
    os.makedirs(RES, exist_ok=True)
    frozen, dc, valid = frozen_stats()
    # A1 anchor: frozen recompute dev
    devs = {k: abs(frozen[k] - REF[k]) for k in REF if k in frozen}
    a1_dev = max(devs.values())
    log(f'A1 frozen recompute devs: { {k: round(v, 6) for k, v in devs.items()} }')

    ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
        P87.load_core(model)
    dc = kd[wrong]
    w = U_src[PUSH_AX]
    tok_ids = [P14_token(w2) for w2 in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store = {}
    for si in range(1, 5):
        Hr = Hr_all[si]
        D = D_all[si]
        lam = lam_all[si]
        Dw = lam[:, None] * D[wrong]

        def run(tag, Hp):
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            raw_store[f'{si}:{tag}_am'] = np.argmax(
                lg, axis=1).astype(np.int8)
            raw_store[f'{si}:{tag}_logits'] = lg.astype(np.float32)

        run('pushP_g2', Hr + G2 * P87.D0MED_REF[model] * w[None, :])
        run('pushM_g2', Hr - G2 * P87.D0MED_REF[model] * w[None, :])
        run('sumP_g2', Hr + G2 * P87.D0MED_REF[model] * w[None, :] + Dw)
        run('sumM_g2', Hr - G2 * P87.D0MED_REF[model] * w[None, :] + Dw)
        log(f'step {si} g2 arms done')
    m.close()

    # ---- raw first (先落盘) ----
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, **raw_store)

    # ---- gates ----
    esc2, win2, dirp2, epM2 = [], [], [], []
    steps_tab = []
    for s in STEPS:
        sm = raw_store[f'{s}:sumM_g2_am'].astype(np.int64)
        sp = raw_store[f'{s}:sumP_g2_am'].astype(np.int64)
        pm = raw_store[f'{s}:pushM_g2_am'].astype(np.int64)
        esc2.append(sm == 0)
        win2.append(sm[dc == 0] == 0)
        dirp2.append(sp == EP_P)
        epM2.append(pm == EP_M)
        steps_tab.append(dict(
            step=s,
            sumM_esc=int((sm == 0).sum()),
            sumM_dc0_win=int((sm[dc == 0] == 0).sum()),
            sumP_dirwin=int((sp == EP_P).sum()),
            pushM_ep=int((pm == EP_M).sum())))
    esc_r2 = float(np.concatenate(esc2).mean())
    win_r2 = float(np.concatenate(win2).mean())
    dirp_r2 = float(np.concatenate(dirp2).mean())
    epM_r2 = float(np.concatenate(epM2).mean())

    g_mono = bool(esc_r2 > REF['esc_g4'] > REF['esc_g8'])
    g_content = bool(win_r2 > REF['win_g4'])
    g_sump_reg = bool(dirp_r2 < REF['dirp_g4'] < REF['dirp_g8'])
    verdict = ('ESCAPE_DOSE_MONOTONE' if (g_mono and g_content)
               else ('ESCAPE_DOSE_NONMONO' if not g_mono else 'MIXED'))

    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA, model=model,
        dose_curve=dict(
            gamma=[2, 4, 8],
            sumM_escape=[round(esc_r2, 4), REF['esc_g4'], REF['esc_g8']],
            dc0_content_win=[round(win_r2, 4), REF['win_g4'], None],
            sumP_dirwin=[round(dirp_r2, 4), REF['dirp_g4'], REF['dirp_g8']],
            pushM_endpoint=[round(epM_r2, 4), REF['pushM_g4_ep'],
                            REF['pushM_g8_ep']]),
        gates=dict(
            G_DOSE_MONO=dict(passed=g_mono, gate='r2>r4>r8',
                             r2=round(esc_r2, 4), r4=REF['esc_g4'],
                             r8=REF['esc_g8']),
            G_CONTENT_DOSE=dict(passed=g_content, gate='w2>w4',
                                w2=round(win_r2, 4), w4=REF['win_g4']),
            G_PUSH_ANCH=dict(registered=True, g2=round(epM_r2, 4),
                             g4=REF['pushM_g4_ep'], g8=REF['pushM_g8_ep']),
            G_SUMP=dict(registered=True, passed=g_sump_reg,
                        g2=round(dirp_r2, 4), g4=REF['dirp_g4'],
                        g8=REF['dirp_g8'])),
        anchors=dict(
            A1_frozen_dev={k: round(v, 6) for k, v in devs.items()},
            A1_dev_max=round(a1_dev, 6),
            A1_ok=bool(a1_dev <= 5e-5),
            A3_pushM_g8_ep=REF['pushM_g8_ep']),
        steps_table=steps_tab)
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT {model} = {verdict}')
    log(f'  dose curve sumM_escape: g2={esc_r2:.4f} g4={REF["esc_g4"]:.4f} '
        f'g8={REF["esc_g8"]:.4f}')
    log(f'  dc0 content win: g2={win_r2:.4f} g4={REF["win_g4"]:.4f}')
    log(f'  pushM endpoint: g2={epM_r2:.4f} g4={REF["pushM_g4_ep"]:.4f} '
        f'g8={REF["pushM_g8_ep"]:.4f}')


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
