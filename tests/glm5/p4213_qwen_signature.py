#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4213 QWEN_SIGNATURE_SEARCH — search for qwen's OWN content-specific
behavioral signatures (no glm template): rank stability (S-A), competitor
switch rate (S-C), margin tail structure (S-B). Zero GPU on frozen P4208
lg_cand.npz (qwen) and P4182 lg arrays (glm).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from transformers import AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4213_qwen_signature')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = ['0.125', '0.25', '0.5', '1.0', '2.0', '4.0']
RAND_DOSES = ['0.5', '1.0', '2.0']
SMOKE = '--smoke' in sys.argv


def log(msg):
    print(msg, flush=True)
    tag = 'smoke_log.txt' if SMOKE else 'run_log.txt'
    with open(os.path.join(OUT, tag), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def kendall_tau_selftest():
    x = np.array([1, 2, 3, 4, 5, 6, 7])
    assert abs(stats.kendalltau(x, x[::-1]).statistic + 1.0) < 1e-12
    assert abs(stats.kendalltau(x, x).statistic - 1.0) < 1e-12
    return True


def ranks(cand_logit_row):
    """rank of each cand token within the 7 (0=highest logit)."""
    order = np.argsort(-cand_logit_row)
    r = np.empty(len(order), int)
    r[order] = np.arange(len(order))
    return r


def arm_ranks(lg_cand_arm):
    """(n,7) -> (n,7) per-entity cand ranks."""
    return np.stack([ranks(row) for row in lg_cand_arm])


def analyze_model(name, lgb, lgs, gold_j):
    """lgb: (n,7) base; lgs: {arm_d: (n,7)}. Returns signature tables."""
    n = lgb.shape[0]
    gi = np.arange(n)
    oth_mask = np.ones((n, 7), bool)
    oth_mask[gi, gold_j] = False
    rb = arm_ranks(lgb)
    # base non-gold argmax (position index within cand)
    oth_lgb = np.where(oth_mask, lgb, -np.inf)
    argmax_b = oth_lgb.argmax(1)

    out = {'rank': {}, 'swap': {}, 'margin': {}}
    sw_store = {}
    for key, lg in lgs.items():
        dl = lg - lgb
        gold = dl[gi, gold_j]
        maxoth = dl[oth_mask].reshape(n, 6).max(1)
        margin = gold - maxoth
        ra = arm_ranks(lg)
        taus = np.array([stats.kendalltau(rb[i], ra[i]).statistic
                         for i in range(n)])
        oth_lg = np.where(oth_mask, dl, -np.inf)
        argmax_a = oth_lg.argmax(1)
        sw = (argmax_a != argmax_b)
        out['rank'][key] = {
            'tau_med': round(float(np.median(taus)), 4),
            'tau_iqr': [round(float(np.percentile(taus, 25)), 4),
                        round(float(np.percentile(taus, 75)), 4)],
            'taus': taus}
        out['swap'][key] = {'rate': round(float(sw.mean()), 4)}
        sw_store[key] = sw
        out['margin'][key] = {
            'p10': round(float(np.percentile(margin, 10)), 3),
            'p50': round(float(np.median(margin)), 3),
            'p90': round(float(np.percentile(margin, 90)), 3)}
    # paired same-vs-rank tests at common doses
    tests = {}
    for d in RAND_DOSES:
        t_same = out['rank'][f'same_{d}']['taus']
        t_rand = out['rank'][f'rand_{d}']['taus']
        w = stats.wilcoxon(t_same, t_rand, alternative='two-sided',
                           zero_method='wilcox')
        sw_s = sw_store[f'same_{d}']
        sw_r = sw_store[f'rand_{d}']
        diff_sw = sw_s.astype(int) - sw_r.astype(int)
        if np.all(diff_sw == 0):
            swap_p = 1.0
        else:
            mc = stats.wilcoxon(diff_sw, alternative='two-sided',
                                zero_method='wilcox')
            swap_p = float(mc.pvalue) if np.isfinite(mc.pvalue) else 1.0
        tests[d] = {'rank_p': round(float(w.pvalue), 5),
                    'rank_med_diff': round(float(np.median(t_same - t_rand)),
                                           4),
                    'swap_p': round(swap_p, 5),
                    'swap_rate_same': out['swap'][f'same_{d}']['rate'],
                    'swap_rate_rand': out['swap'][f'rand_{d}']['rate']}
    out['tests'] = tests
    log(f'[{name}] paired same-vs-rand tests: {json.dumps(tests)}')
    return out


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rep = {'phase': 4213, 'smoke': SMOKE}
    log(f'--- P4213 start smoke={SMOKE} ---')
    assert kendall_tau_selftest()
    log('kendall tau selftest PASS (+1/-1)')

    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es_all = sorted(e2g)
    es = es_all if not SMOKE else es_all[:8]
    row_ix = np.array([es_all.index(e) for e in es])
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    anchors, ok = {}, True

    # ---------- glm ----------
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose', 'goldrow_data.npz'))
    tok = AutoTokenizer.from_pretrained(MODEL_GLM, local_files_only=True,
                                        trust_remote_code=True)
    cand_ids_g = np.array([tok.encode(g, add_special_tokens=False)[0]
                           for g in PARENTS])
    lgb_g = z['logits_base'][row_ix][:, cand_ids_g].astype(np.float64)
    lgs_g = {a: z[f'lg_{a}'][row_ix][:, cand_ids_g].astype(np.float64)
             for a in [f'same_{d}' for d in DOSES] +
                      [f'rand_{d}' for d in RAND_DOSES]}

    # G-A1: margins vs P4205 E4 (main only)
    def margins_arr(dl):
        n = dl.shape[0]
        gi = np.arange(n)
        om = np.ones(dl.shape, bool)
        om[gi, gold_j] = False
        gold = dl[gi, gold_j]
        maxoth = dl[om].reshape(n, 6).max(1)
        return float(np.median(gold)), float(np.median(maxoth))

    if not SMOKE:
        r4205 = json.load(open(os.path.join(RES, 'p4205_align_split',
                                            'report_main.json'),
                               encoding='utf-8'))
        g1 = True
        for arm, doses in (('same', ['1.0', '2.0']),
                           ('rand', ['0.5', '1.0', '2.0'])):
            for d in doses:
                gm, mm = margins_arr(lgs_g[f'{arm}_{d}'] - lgb_g)
                ref = r4205['E4_selectivity']['curve'][arm][d]
                g1 &= (abs(gm - ref['gold_med']) <= 6e-4 and
                       abs(mm - ref['maxother_med']) <= 6e-4)
        anchors['g_a1'] = bool(g1)
        ok &= g1
        log(f'G-A1 glm margins anchor pass={g1}')
    else:
        anchors['g_a1'] = 'skipped_smoke'
        log('G-A1 skipped in smoke')

    glm_res = analyze_model('glm', lgb_g, lgs_g, gold_j)
    for k in glm_res['rank']:
        glm_res['rank'][k].pop('taus')

    # ---------- qwen ----------
    lq = np.load(os.path.join(RES, 'p4208_qwen_selectivity', 'lg_cand.npz'))
    lgb_q = lq['base'][row_ix]
    lgs_q = {k: lq[k][row_ix] for k in lq.files
             if k.startswith(('same_', 'rand_'))}

    # G-A2: margins vs P4208 margin_curves (delta, main only)
    if not SMOKE:
        r4208 = json.load(open(os.path.join(RES, 'p4208_qwen_selectivity',
                                            'report_main.json'),
                               encoding='utf-8'))
        g2 = True
        for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
            for d in doses:
                gm, mm = margins_arr(lgs_q[f'{arm}_{d}'] - lgb_q)
                ref = r4208['margin_curves'][arm][d]
                g2 &= (abs(gm - ref['gold_med']) <= 6e-4 and
                       abs(mm - ref['maxother_med']) <= 6e-4)
        anchors['g_a2'] = bool(g2)
        ok &= g2
        log(f'G-A2 qwen margins anchor pass={g2}')
    else:
        anchors['g_a2'] = 'skipped_smoke'
        log('G-A2 skipped in smoke')

    qwen_res = analyze_model('qwen', lgb_q, lgs_q, gold_j)
    for k in qwen_res['rank']:
        qwen_res['rank'][k].pop('taus')

    # ---------- verdict (S-A four-cell) ----------
    if SMOKE:
        verdict = 'SMOKE'
    else:
        sig = {}
        for name, res in (('glm', glm_res), ('qwen', qwen_res)):
            ps = [res['tests'][d]['rank_p'] for d in RAND_DOSES]
            ds = [res['tests'][d]['rank_med_diff'] for d in RAND_DOSES]
            sig[name] = {'all_p_lt_01': all(p < 0.01 for p in ps),
                         'any_p_lt_01': any(p < 0.01 for p in ps),
                         'all_pos_diff': all(x > 0 for x in ds),
                         'med_diffs': ds}
        gs, qs_ = sig['glm'], sig['qwen']
        if gs['all_p_lt_01'] and gs['all_pos_diff'] and \
                qs_['all_p_lt_01'] and qs_['all_pos_diff']:
            verdict = 'RANK_SELECTIVITY_UNIVERSAL'
        elif gs['any_p_lt_01'] and gs['all_pos_diff'] and \
                not qs_['any_p_lt_01']:
            verdict = 'RANK_SELECTIVITY_GLM_ONLY'
        elif qs_['any_p_lt_01'] and qs_['all_pos_diff'] and \
                not gs['any_p_lt_01']:
            verdict = 'RANK_SELECTIVITY_QWEN_ONLY'
        else:
            verdict = 'RANK_SELECTIVITY_ABSENT_OR_DIVERGENT'
        log(f'significance: {json.dumps(sig)}')
    log(f'VERDICT: {verdict}')

    rep.update({'verdict': verdict, 'anchors': anchors, 'glm': glm_res,
                'qwen': qwen_res, 'elapsed_s': round(time.time() - t0, 1)})
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        h = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read())\
            .hexdigest()
        with open(os.path.join(OUT, 'script_sha.txt'), 'w') as f:
            f.write(h + '\n')
    log(f'done {rep["elapsed_s"]}s')


if __name__ == '__main__':
    main()
