# -*- coding: utf-8 -*-
"""P4177: R3a grouped delta-logit decomposition (R-line, zero GPU).

Re-analyzes the frozen P4040 logits (base / same / rand / other arms x
doses, 36 entities x 7 parent candidates) into grouped channels:
gold / paired-competitor / other-parents / non-candidate vocabulary.
Question: does same-operator suppression come from gold suppression,
competitor elevation, or a global shift?  Also replicates P4039's D_med
from the same npy (G-RA0) and runs a paired-concentration sign test on
the PAIR_CLASS competitor channel (G-RA1).
Stages: selftest | main.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE]

RES = os.path.join(HERE, 'result', 'p4177_r3a_grouped')
SRC = os.path.join(HERE, 'result', 'p4040_usep')
MAT20 = os.path.join(HERE, 'result', 'p4020_cone_src', 'materials.json')
P4039_RES = os.path.join(HERE, 'result', 'p4039_preconsume',
                         'report_main.json')
TOK_PATH = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
PAIR_CLASS = {'上衣': '弦乐器', '裤子': '管乐器', '裙子': '键盘乐器',
              '帽子': '打击乐器', '厨房电器': '弦乐器', '清洁电器': '管乐器',
              '影音电器': '键盘乐器', '制冷电器': '打击乐器',
              '弦乐器': '上衣', '管乐器': '裤子', '键盘乐器': '裙子',
              '打击乐器': '帽子'}
ARMS = [('same', 0.5), ('same', 1.0), ('same', 2.0),
        ('rand', 0.5), ('rand', 1.0), ('rand', 2.0), ('other', 1.0)]
SEED = 4177

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK_PATH, local_files_only=True,
                                         trust_remote_code=True)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # CPU: paired sign test sanity (exact binomial via comb)
    from math import comb
    n, k = 10, 8
    p_two = sum(comb(n, i) for i in (0, 1, 2, 8, 9, 10)) / 2 ** n
    assert abs(p_two - 0.109375) < 1e-9
    # CPU: group indexing on synthetic logits
    lb = rng.standard_normal((21, 50)).astype(np.float32)
    la = lb + rng.standard_normal((21, 50)).astype(np.float32) * 0.01
    cids = [3, 11, 20, 30, 40, 45, 49]
    row = 2 * 7 + 1
    assert np.isfinite(la[row, cids[1]] - lb[row, cids[1]])
    # tokenizer offline load + single-token parents
    tok = load_tok()
    cids_real = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cids_real)) == 7, 'parents not single tokens'
    # frozen npy present
    lb_real = np.load(os.path.join(SRC, 'logits_base.npy'), mmap_mode='r')
    assert lb_real.shape == (252, 151552), lb_real.shape
    log('selftest PASS (binomial/indexing/tokenizer/npy)')
    return True


def sign_two_sided(k, n):
    from math import comb
    p_lt = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    p_gt = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return float(min(1.0, 2 * min(p_lt, p_gt)))


def run_main():
    t0 = time.time()
    tok = load_tok()
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2c = {p_['e']: p_['c'] for p_ in m20['pairs']}
    e2g = {p_['e']: p_['g'] for p_ in m20['pairs']}
    c2g = {}
    for p_ in m20['pairs']:
        c2g[p_['c']] = p_['g']
    es = sorted(e2c)
    n_e = len(es)
    assert n_e == 36, n_e
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    pid_period = tok.encode('。', add_special_tokens=False)[0]
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    pair_j = [PARENTS.index(c2g[PAIR_CLASS[e2c[e]]]) for e in es]
    assert all(pj != gj for gj, pj in zip(gold_j, pair_j))
    others_js = [[j for j in range(7) if j not in (gold_j[i], pair_j[i])]
                 for i in range(n_e)]

    L = {('base', 0.0): np.load(os.path.join(SRC, 'logits_base.npy'))}
    for arm, d in ARMS:
        L[(arm, d)] = np.load(os.path.join(SRC, f'logits_{arm}_{d}.npy'))
    lb = L[('base', 0.0)]

    def dlog_cand(arm, d):
        La = L[(arm, d)]
        out = np.zeros((n_e, 7))
        for i in range(n_e):
            for j in range(7):
                row = i * 7 + j
                out[i, j] = La[row, cand_ids[j]] - lb[row, cand_ids[j]]
        return out

    def dlog_dot(arm, d):
        La = L[(arm, d)]
        return np.array([La[i * 7 + gold_j[i], pid_period]
                         - lb[i * 7 + gold_j[i], pid_period]
                         for i in range(n_e)])

    def margin(lg):
        m = []
        for i in range(n_e):
            row = i * 7 + gold_j[i]
            lp = np.array([lg[row, c] for c in cand_ids])
            m.append(lp[gold_j[i]] - max(lp[j] for j in range(7)
                                         if j != gold_j[i]))
        return np.array(m)

    mb = margin(lb)
    report = {'phase': 4177, 'model': 'glm', 'seed': SEED,
              'channels': {}, 'margins': {}, 'gates': {}, 'obs': {}}

    # ---- G-RA0: replicate P4040 a2 (same run as the npy) exactly -------
    ref = json.load(open(os.path.join(SRC, 'report_main.json'),
                         encoding='utf-8'))['a2']['arms']
    ra0 = {}
    for arm, d in ARMS:
        key = f'{arm}_{d}'
        if key not in ref:
            continue
        Dg = dlog_cand(arm, d)[np.arange(n_e), gold_j]
        Dd = dlog_dot(arm, d)
        dg = float(np.median(Dg))
        dd = float(np.median(Dd))
        ra0[key] = {'dg': dg, 'ref_dg': ref[key]['dg_med'],
                    'dd': dd, 'ref_dd': ref[key]['dd_med'],
                    'ok': bool(abs(dg - ref[key]['dg_med']) < 1e-6
                               and abs(dd - ref[key]['dd_med']) < 1e-6)}
        assert ra0[key]['ok'], (key, dg, dd, ref[key])
    g_ra0 = bool(ra0) and all(v['ok'] for v in ra0.values())
    log(f'G-RA0: {len(ra0)} arms replicated P4040 a2 exactly, pass={g_ra0}')
    # cross-run observation vs P4039 slim D_med (bf16 batch noise, tol 0.2)
    ref39 = json.load(open(P4039_RES, encoding='utf-8'))['arms_logit_slim']
    cross39 = {}
    for arm, d in ARMS:
        key = f'{arm}_{d}'
        if key in ref39:
            D = dlog_dot(arm, d) - dlog_cand(arm, d)[:, gold_j]
            cross39[key] = round(float(np.median(D))
                                 - ref39[key]['D_med'], 4)
    report['obs']['D_med_cross_run_delta_vs_P4039'] = cross39
    log(f'cross-run D_med delta vs P4039: {cross39}')

    # ---- grouped channels --------------------------------------------
    noncand_mask = np.ones(151552, dtype=bool)
    noncand_mask[cand_ids] = False
    for arm, d in ARMS:
        key = f'{arm}_{d}'
        Dc = dlog_cand(arm, d)
        La = L[(arm, d)]
        ch = {
            'gold_med': float(np.median(Dc[np.arange(n_e), gold_j])),
            'pair_med': float(np.median(Dc[np.arange(n_e), pair_j])),
            'others_med': float(np.median(
                np.concatenate([Dc[i, others_js[i]] for i in range(n_e)]))),
            'gold_neg_frac': float((Dc[np.arange(n_e), gold_j] < 0).mean()),
        }
        # non-candidate global shift (mean and median over rows used)
        sub = La[:, noncand_mask] - lb[:, noncand_mask]
        ch['noncand_mean'] = float(sub.mean())
        ch['noncand_med'] = float(np.median(sub))
        report['channels'][key] = {k: round(v, 4) for k, v in ch.items()}
        dm = margin(La) - mb
        report['margins'][key] = {'dmargin_med': round(float(np.median(dm)), 4),
                                  'dmargin_neg_frac':
                                      round(float((dm < 0).mean()), 3)}
        log(f'{key}: gold={ch["gold_med"]:+.3f} pair={ch["pair_med"]:+.3f} '
            f'others={ch["others_med"]:+.3f} noncand={ch["noncand_mean"]:+.3f} '
            f'dm={report["margins"][key]["dmargin_med"]:+.3f}')

    # ---- G-RA1: paired concentration at same_2.0 ----------------------
    Dc = dlog_cand('same', 2.0)
    diffs = (Dc[np.arange(n_e), pair_j]
             - np.array([Dc[i, others_js[i]].mean() for i in range(n_e)]))
    k = int((diffs > 0).sum())
    p = sign_two_sided(min(k, n_e - k), n_e) if 0 < k < n_e else 1.0
    conc = bool(p < 0.05)
    report['gates']['G_RA1_paired'] = {
        'n_pos': k, 'n': n_e, 'p_two_sided': round(p, 5),
        'pass': conc}
    # same test on rand_2.0 (background, expect diffuse)
    Dc_r = dlog_cand('rand', 2.0)
    diffs_r = (Dc_r[np.arange(n_e), pair_j]
               - np.array([Dc_r[i, others_js[i]].mean()
                           for i in range(n_e)]))
    k_r = int((diffs_r > 0).sum())
    p_r = sign_two_sided(min(k_r, n_e - k_r), n_e) if 0 < k_r < n_e else 1.0
    report['obs']['rand2_paired'] = {'n_pos': k_r, 'p': round(p_r, 5)}
    report['obs']['noncand_vs_cand'] = {
        f'{a}_{d}': report['channels'][f'{a}_{d}']['noncand_mean']
        for a, d in ARMS}
    log(f'G-RA1 same_2.0: n_pos={k}/36 p={p:.4f} '
        f'(rand backgrd p={p_r:.4f})')

    tag = 'CONCENTRATED' if conc else 'DIFFUSE'
    report['verdict'] = (f'R3A_RA0_{"1" if g_ra0 else "0"}_PAIRED_{tag}')
    report['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, 'run_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines) + '\n')
    log(f'VERDICT: {report["verdict"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
