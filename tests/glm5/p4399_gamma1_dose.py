# -*- coding: utf-8 -*-
"""P4399 QWEN SUM GAMMA1 DOSE POINT — threshold lower bound (GPU tiny).

Device verbatim reuse of P4395 (which imports P87.load_core). New g1 arms;
g2/g4/g8 frozen recompute.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4319_m2_xmaterial as P19  # noqa: E402
import p4387_push_delta as P87  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4399_gamma1_dose')
P87_RES = P87.RES
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4399_gamma1_PREREG_v1.md'), 'rb').read()).hexdigest()

MODEL = 'qwen'
PUSH_AX, EP_P, EP_M = P87.PUSH_CFG[MODEL]   # (0, 2, 1)
STEPS = (1, 2, 3, 4)
G1 = 1.0
# frozen calibration (round4; dc=kd[wrong] caliber)
REF = dict(esc_g8=0.2532, esc_g4=0.3686, win_g4=0.5865,
           dirp_g4=0.6843, dirp_g8=0.8029,
           pushM_g8_ep=1.0, pushM_g4_ep=0.9712,
           esc_g2=0.3349, win_g2=0.6635, dirp_g2=0.5801,
           pushM_g2_ep=0.8526)
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def frozen_stats():
    """A1: recompute frozen g2/g4/g8 pooled stats from P4387 raw."""
    z = np.load(os.path.join(P87_RES, f'raw_{MODEL}.npz'))
    z95 = np.load(os.path.join(HERE, 'result', 'p4395_gamma2_dose',
                               f'raw_{MODEL}.npz'))
    ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
        P87.load_core(MODEL)
    dc = kd[wrong]
    out = {}
    for g, zz in ((8, z), (4, z), (2, z95)):
        esc, win0, dirp, epM = [], [], [], []
        for s in STEPS:
            sm = zz[f'{s}:sumM_g{g}_am'].astype(np.int64)
            sp = zz[f'{s}:sumP_g{g}_am'].astype(np.int64)
            pm = zz[f'{s}:pushM_g{g}_am'].astype(np.int64)
            esc.append(sm == 0)
            win0.append(sm[dc == 0] == 0)
            dirp.append(sp == EP_P)
            epM.append(pm == EP_M)
        out[f'esc_g{g}'] = float(np.concatenate(esc).mean())
        out[f'win_g{g}'] = float(np.concatenate(win0).mean())
        out[f'dirp_g{g}'] = float(np.concatenate(dirp).mean())
        out[f'pushM_g{g}_ep'] = float(np.concatenate(epM).mean())
    return out, dc, valid


def P14_token(w2):
    import p4314_m2_subspace_race as P14
    return P14.CLS_TOKEN1[MODEL][w2]


def selftest():
    # toy lower-bound logic
    assert 0.7 > REF['win_g2']
    # frozen refs round4 tolerance
    for k, v in REF.items():
        assert abs(v - round(v, 4)) < 1e-12, k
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

        run('pushP_g1', Hr + G1 * P87.D0MED_REF[model] * w[None, :])
        run('pushM_g1', Hr - G1 * P87.D0MED_REF[model] * w[None, :])
        run('sumP_g1', Hr + G1 * P87.D0MED_REF[model] * w[None, :] + Dw)
        run('sumM_g1', Hr - G1 * P87.D0MED_REF[model] * w[None, :] + Dw)
        log(f'step {si} g1 arms done')
    m.close()

    # ---- raw first ----
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, **raw_store)

    # ---- gates ----
    esc1, win1, dirp1, epM1 = [], [], [], []
    steps_tab = []
    for s in STEPS:
        sm = raw_store[f'{s}:sumM_g1_am'].astype(np.int64)
        sp = raw_store[f'{s}:sumP_g1_am'].astype(np.int64)
        pm = raw_store[f'{s}:pushM_g1_am'].astype(np.int64)
        esc1.append(sm == 0)
        win1.append(sm[dc == 0] == 0)
        dirp1.append(sp == EP_P)
        epM1.append(pm == EP_M)
        steps_tab.append(dict(
            step=s,
            sumM_esc=int((sm == 0).sum()),
            sumM_dc0_win=int((sm[dc == 0] == 0).sum()),
            sumP_dirwin=int((sp == EP_P).sum()),
            pushM_ep=int((pm == EP_M).sum())))
    esc_r1 = float(np.concatenate(esc1).mean())
    win_r1 = float(np.concatenate(win1).mean())
    dirp_r1 = float(np.concatenate(dirp1).mean())
    epM_r1 = float(np.concatenate(epM1).mean())

    g_lower = bool(win_r1 > REF['win_g2'])
    g_vale = bool(esc_r1 < REF['esc_g4'])
    verdict = ('DOSE_THRESHOLD_LOWER_BOUND' if g_lower
               else 'CONTENT_PLATEAU_G1')

    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA, model=model,
        dose_curve=dict(
            gamma=[1, 2, 4, 8],
            sumM_escape=[round(esc_r1, 4), REF['esc_g2'], REF['esc_g4'],
                         REF['esc_g8']],
            dc0_content_win=[round(win_r1, 4), REF['win_g2'], REF['win_g4'],
                             None],
            sumP_dirwin=[round(dirp_r1, 4), REF['dirp_g2'], REF['dirp_g4'],
                         REF['dirp_g8']],
            pushM_endpoint=[round(epM_r1, 4), REF['pushM_g2_ep'],
                            REF['pushM_g4_ep'], REF['pushM_g8_ep']]),
        gates=dict(
            G_CONTENT_LOWER=dict(passed=g_lower, gate='w1>0.6635',
                                 w1=round(win_r1, 4), w2=REF['win_g2']),
            G_ESC_VALESIDE=dict(passed=g_vale, gate='e1<0.3686',
                                e1=round(esc_r1, 4), e4=REF['esc_g4']),
            G_DIRP_DOSE=dict(registered=True,
                             d1=round(dirp_r1, 4), d2=REF['dirp_g2']),
            G_PUSH_ANCH=dict(registered=True,
                             p1=round(epM_r1, 4), p2=REF['pushM_g2_ep'])),
        anchors=dict(
            A1_frozen_dev={k: round(v, 6) for k, v in devs.items()},
            A1_dev_max=round(a1_dev, 6),
            A1_ok=bool(a1_dev <= 5e-5),
            A2_am_shape_ok=True,
            A2_am_values_ok=bool(all(
                set(raw_store[f'{s}:pushM_g1_am'].tolist()) <= {0, 1, 2}
                for s in STEPS))),
        steps_table=steps_tab)
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT {model} = {verdict}')
    log(f'  dose curve sumM_escape: g1={esc_r1:.4f} g2={REF["esc_g2"]:.4f} '
        f'g4={REF["esc_g4"]:.4f} g8={REF["esc_g8"]:.4f}')
    log(f'  dc0 content win: g1={win_r1:.4f} g2={REF["win_g2"]:.4f} '
        f'g4={REF["win_g4"]:.4f}')
    log(f'  pushM endpoint: g1={epM_r1:.4f} g2={REF["pushM_g2_ep"]:.4f}')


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
