#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4205 ALIGN_SPLIT_GENERIC — split P4193's direction-alignment channel into
generic (cone-absorption, rand-matched) vs content-specific components.
Zero GPU: pure offline recomputation of frozen P4182 goldrow_data.

Anchors: same-arm exponents == P4193 frozen; rand@2.0 align == P4204 frozen.
Verdict: GENERIC_DOMINANT / MIXED_ALIGN / SPECIFIC_DOMINANT (+ selectivity).
"""
import hashlib
import json
import os
import time

import numpy as np
from safetensors.torch import safe_open
from transformers import AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4205_align_split')
P4182 = os.path.join(RES, 'p4182_r5a_gain_dose')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
RAND_DOSES = [0.5, 1.0, 2.0]
EPS = 1.5625e-07


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def slope(doses, vals):
    x = np.log(np.asarray(doses, dtype=np.float64))
    y = np.log(np.asarray(vals, dtype=np.float64) + 1e-12)
    return float(np.polyfit(x, y, 1)[0])


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(P4182, 'goldrow_data.npz'))
    m20 = json.load(open(os.path.join(RES, 'p4020_cone_src',
                                      'materials.json'), encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    n = len(es)
    gj = np.array([PARENTS.index(e2g[e]) for e in es])
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    gold_tok = np.array(cand)[gj]
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    wg_unit = Wg[cand] / np.linalg.norm(Wg[cand], axis=1, keepdims=True)
    wu = wg_unit[gj]                                   # (n, d) per entity

    def rmsn(h):
        return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS) * \
            gamma[None, :]

    h39b = z['h39_base'].astype(np.float64)
    hnb = rmsn(h39b)
    lb = z['logits_base'].astype(np.float64)          # (n, vocab) gold rows
    gidx = np.arange(n)
    oth_mask = np.ones((n, 7), bool)
    oth_mask[gidx, gj] = False

    def arm_align(arm, d):
        dn = rmsn(z[f'h39_{arm}_{d}'].astype(np.float64)) - hnb
        cs = (dn * wu).sum(-1) / (np.linalg.norm(dn, axis=1) + 1e-12)
        return cs

    def arm_behav(arm, d):
        lg = z[f'lg_{arm}_{d}'].astype(np.float64)[:, cand]
        dl = lg - lb[:, cand]
        return dl[gidx, gj], dl[oth_mask], \
            dl[oth_mask].reshape(n, 6).max(1)

    rep = {'phase': 4205, 'n_ent': n, 'elapsed_s': None}
    anchors = {}

    # ---- E1: same-arm anchor (P4193 reproduction) ------------------------
    behav, disps, aligns = [], [], []
    for d in DOSES:
        dlog, _, _ = arm_behav('same', str(d))
        behav.append(float(np.median(np.abs(dlog))))
        dn = rmsn(z[f'h39_same_{str(d)}'].astype(np.float64)) - hnb
        disps.append(float(np.median(np.linalg.norm(dn, axis=1))))
        cs = arm_align('same', str(d))
        aligns.append(float(np.median(np.abs(cs))))
    a_s = slope(DOSES, behav)
    bd_s = slope(DOSES, disps)
    ba_s = slope(DOSES, aligns)
    ref = json.load(open(os.path.join(RES, 'p4193_r1a_readout_decomp',
                                      'report_partA.json')))
    ex = ref['exponents']
    d_a = abs(a_s - ex['alpha_behav'])
    d_bd = abs(bd_s - ex['beta_disp'])
    d_ba = abs(ba_s - ex['beta_align'])
    g_a1 = bool(d_a <= 0.02 and d_bd <= 0.02 and d_ba <= 0.02)
    # rand@2.0 align anchor (P4204)
    cs_r2 = arm_align('rand', '2.0')
    r2_med = float(np.median(cs_r2))
    g_a1 = bool(g_a1 and abs(r2_med - (-0.0407)) <= 0.005)
    anchors['g_a1'] = {'d_alpha': round(d_a, 4), 'd_disp': round(d_bd, 4),
                       'd_align': round(d_ba, 4), 'rand_d2': round(r2_med, 4),
                       'pass': g_a1}
    log(f'G-A1: dAlpha={d_a:.4f} dDisp={d_bd:.4f} dAlign={d_ba:.4f} '
        f'rand@2.0={r2_med:+.4f} pass={g_a1}')
    if not g_a1:
        log('ANCHOR FAIL (G-A1) — abort')
        rep['verdict'] = 'ANCHOR_FAIL'
        rep['anchors'] = anchors
        json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                            encoding='utf-8'), indent=1)
        return

    # ---- E2: matched-dose align split ------------------------------------
    split = {}
    for d in ('1.0', '2.0'):
        cs_s = arm_align('same', d)
        cs_r = arm_align('rand', d)
        ms, mr = float(np.median(cs_s)), float(np.median(cs_r))
        fs, fr = float(np.mean(cs_s > 0)), float(np.mean(cs_r > 0))
        split[d] = {'same': round(ms, 4), 'rand': round(mr, 4),
                    'frac_pos_same': round(fs, 2), 'frac_pos_rand': round(fr, 2),
                    'generic_share': round(abs(mr) / max(abs(ms), 1e-12), 3),
                    'signed_residual': round(ms - mr, 4)}
    g_a2 = bool(all(split[d]['frac_pos_same'] <= 0.10
                    and split[d]['frac_pos_rand'] <= 0.10
                    for d in ('2.0',)))
    share2 = split['2.0']['generic_share']
    if share2 >= 0.8:
        v_align = 'GENERIC_DOMINANT'
    elif share2 <= 0.5:
        v_align = 'SPECIFIC_DOMINANT'
    else:
        v_align = 'MIXED_ALIGN'
    log(f"E2: {json.dumps(split)} frac_gate={g_a2} share@2.0={share2} "
        f"-> {v_align}")

    # ---- E3: rand-arm dose exponents (grid caveat: 0.5-2.0) ---------------
    rb, rd, ra = [], [], []
    for d in RAND_DOSES:
        dlog, _, _ = arm_behav('rand', str(d))
        rb.append(float(np.median(np.abs(dlog))))
        dn = rmsn(z[f'h39_rand_{str(d)}'].astype(np.float64)) - hnb
        rd.append(float(np.median(np.linalg.norm(dn, axis=1))))
        ra.append(float(np.median(np.abs(arm_align('rand', str(d))))))
    a_r = slope(RAND_DOSES, rb)
    bd_r = slope(RAND_DOSES, rd)
    ba_r = slope(RAND_DOSES, ra)
    log(f'E3 rand exponents (grid 0.5-2.0): alpha={a_r:.3f} '
        f'disp={bd_r:.3f} align={ba_r:.3f}')

    # ---- E4: behavior selectivity curve -----------------------------------
    sel = {}
    for arm, dgrid in (('same', DOSES), ('rand', RAND_DOSES)):
        sel[arm] = {}
        for d in dgrid:
            dlog, oth, maxoth = arm_behav(arm, str(d))
            gm, om, mo = (float(np.median(dlog)), float(np.median(oth)),
                          float(np.median(maxoth)))
            ratio = abs(gm) / max(abs(om), 1e-12) if om != 0 else None
            sel[arm][str(d)] = {
                'gold_med': round(gm, 3), 'others_med': round(om, 3),
                'maxother_med': round(mo, 3),
                'select_ratio': round(ratio, 2) if ratio else None,
                'maxother_pos': bool(mo > 0)}
    # selectivity crossover: first dose where maxother goes negative
    cross = {}
    for arm in ('same', 'rand'):
        xs = [d for d in sel[arm] if not sel[arm][d]['maxother_pos']]
        cross[arm] = min(float(x) for x in xs) if xs else None
    log(f'E4 selectivity crossover maxother<0: same@{cross["same"]} '
        f'rand@{cross["rand"]}')

    # ---- E5: content-specific behavioral component ------------------------
    dspec = {}
    for d in ('1.0', '2.0'):
        dls, dl_s_oth, _ = arm_behav('same', d)
        dlr, dl_r_oth, _ = arm_behav('rand', d)
        dspec[d] = {'gold_same_minus_rand':
                    round(float(np.median(dls - dlr)), 3),
                    'oth_same_minus_rand':
                    round(float(np.median(dl_s_oth - dl_r_oth)), 3)}
    d_exps = {}
    for key in ('gold_same_minus_rand', 'oth_same_minus_rand'):
        vals = [abs(dspec[d][key]) for d in ('1.0', '2.0')]
        d_exps[key] = round(slope([1.0, 2.0], vals), 3)
    log(f'E5 specific behavioral: {json.dumps(dspec)} exps={d_exps}')

    # ---- E6: P4193 alpha share decomposition ------------------------------
    # generic = rand-matched part; specific residual = signed residual channel
    e6 = {'alpha_rand_grid_caveat': round(a_r, 3),
          'alpha_same': round(a_s, 3),
          'beta_align_generic_share_d2': split['2.0']['generic_share'],
          'beta_align_specific_residual_d2': split['2.0']['signed_residual'],
          'specific_residual_exp': d_exps['gold_same_minus_rand']}
    # verdict assembly
    sel_ok = bool(cross['same'] is None or cross['same'] > cross['rand'])
    verdict = f'{v_align}'
    if v_align == 'GENERIC_DOMINANT' and sel_ok and \
            dspec['2.0']['gold_same_minus_rand'] > 0:
        verdict = 'ALIGN_GENERIC_SELECTIVITY_AND_RESIDUAL_SPECIFIC'
    rep['verdict'] = verdict
    rep['anchors'] = anchors
    rep['E1_same_exponents'] = {'alpha': round(a_s, 3),
                                'disp': round(bd_s, 3),
                                'align': round(ba_s, 3),
                                'ref': {k: ex[k] for k in
                                        ('alpha_behav', 'beta_disp',
                                         'beta_align')}}
    rep['E2_split'] = split
    rep['E3_rand_exponents'] = {'alpha': round(a_r, 3), 'disp': round(bd_r, 3),
                                'align': round(ba_r, 3)}
    rep['E4_selectivity'] = {'curve': sel, 'maxother_crossover': cross,
                             'same_selectivity_holds': sel_ok}
    rep['E5_specific_behavioral'] = {'diff': dspec, 'exponents': d_exps}
    rep['E6_alpha_share'] = e6
    rep['gates'] = {'g_a1': g_a1, 'g_a2_frac': g_a2}
    rep['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                        encoding='utf-8'), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(OUT, 'align_curves.npz'),
                        same_signed=np.stack([arm_align('same', str(d))
                                              for d in DOSES]),
                        rand_signed=np.stack([arm_align('rand', str(d))
                                              for d in RAND_DOSES]),
                        doses=np.array(DOSES), rand_doses=np.array(RAND_DOSES))
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    main()
