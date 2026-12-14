# -*- coding: utf-8 -*-
"""P4178: R3b common-mode hypothesis formal gates (R-line, zero GPU).

Frozen prediction (P4170 R3b): injection raises the candidate-family
common mode without raising margin.  Tested on the frozen P4040 logits
(same data as P4177).  Interfaces with the W-line P4159 identity
(write-side mean = axis = common mode): this phase is its readout-side
behavioral test.
Stages: selftest | main.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4178_r3b_commonmode')
SRC = os.path.join(HERE, 'result', 'p4040_usep')
MAT20 = os.path.join(HERE, 'result', 'p4020_cone_src', 'materials.json')
TOK_PATH = os.path.abspath(os.path.join(HERE, '..', '..', 'models', 'hf',
                                        'glm4-9b-chat-hf'))
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
ARMS = [('same', 0.5), ('same', 1.0), ('same', 2.0),
        ('rand', 0.5), ('rand', 1.0), ('rand', 2.0), ('other', 1.0)]
SEED = 4178

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def sign_two_sided(k, n):
    from math import comb
    p_lt = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    p_gt = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return float(min(1.0, 2 * min(p_lt, p_gt)))


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK_PATH, local_files_only=True,
                                         trust_remote_code=True)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # CPU: logsumexp margin vs hard-max margin consistency on synthetic
    lp7 = rng.standard_normal(7).astype(np.float64)
    ci = 2
    others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
    omax = others.max()
    soft = lp7[ci] - (np.log(np.exp(others - omax).sum()) + omax)
    hard = lp7[ci] - others.max()
    assert soft <= hard + 1e-12 and soft > hard - 1.0
    # CPU: mean-vs-median sanity
    x = rng.standard_normal(36)
    assert abs(np.mean(x) - np.median(x)) < 1.0
    # frozen npy + tokenizer
    lb = np.load(os.path.join(SRC, 'logits_base.npy'), mmap_mode='r')
    assert lb.shape == (252, 151552)
    tok = load_tok()
    cids = [tok.encode(g, add_special_tokens=False) for g in PARENTS]
    assert all(len(c) == 1 for c in cids), 'parents not single tokens'
    log('selftest PASS (margin/median/npy/tokenizer)')
    return True


def run_main():
    t0 = time.time()
    tok = load_tok()
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p_['e']: p_['g'] for p_ in m20['pairs']}
    es = sorted(e2g)
    n_e = len(es)
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    gold_j = [PARENTS.index(e2g[e]) for e in es]

    lb = np.load(os.path.join(SRC, 'logits_base.npy'))
    idx7 = np.tile(np.arange(7), n_e)                    # row -> candidate j
    rows_of = np.arange(n_e)[:, None] * 7 + np.arange(7)[None, :]
    cand_mat = np.tile(np.array(cand_ids), n_e)          # row -> token id

    def margins(L):
        """P4040 A3 口径: lp_gold - logsumexp(other 6 candidates)."""
        rows = L.shape[0]
        mx = L.max(axis=1, keepdims=True)
        lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
        lp = L[np.arange(rows), cand_mat] - lse
        lp7 = lp.reshape(n_e, 7)
        out = []
        for i in range(n_e):
            ci = gold_j[i]
            others = np.concatenate([lp7[i, :ci], lp7[i, ci + 1:]])
            omax = others.max()
            out.append(lp7[i, ci]
                       - (np.log(np.exp(others - omax).sum()) + omax))
        return np.array(out)

    def per_row_gold(L):
        return np.array([L[i * 7 + gold_j[i], cand_ids[gold_j[i]]]
                         for i in range(n_e)])

    mb, mg_b = margins(lb), per_row_gold(lb)
    # non-candidate mean per row (global shift)
    nc_mask = np.ones(lb.shape[1], dtype=bool)
    nc_mask[cand_ids] = False
    lb_nc = lb[:, nc_mask].mean(1)

    report = {'phase': 4178, 'model': 'glm', 'seed': SEED,
              'arms': {}, 'gates': {}, 'obs': {}}
    arms_res = {}
    for arm, d in ARMS:
        key = f'{arm}_{d}'
        L = np.load(os.path.join(SRC, f'logits_{arm}_{d}.npy'))
        delta = L[np.arange(L.shape[0]), cand_mat] \
            - lb[np.arange(L.shape[0]), cand_mat]
        cm = delta.reshape(n_e, 7).mean(1)               # common mode per ent
        dm = margins(L) - mb
        nc = (L[:, nc_mask].mean(1) - lb_nc).reshape(n_e, 7).mean(1)
        res = {'cm_med': round(float(np.median(cm)), 4),
               'cm_neg_frac': round(float((cm < 0).mean()), 3),
               'dmargin_med': round(float(np.median(dm)), 4),
               'noncand_med': round(float(np.median(nc)), 4),
               'cm_spec_med': round(float(np.median(cm - nc)), 4)}
        arms_res[key] = res
        report['arms'][key] = res
        log(f'{key}: cm={res["cm_med"]:+.3f} dm={res["dmargin_med"]:+.3f} '
            f'nc={res["noncand_med"]:+.3f} cm_spec={res["cm_spec_med"]:+.3f}')

    # ---- formal gates at same_1.0 --------------------------------------
    L = np.load(os.path.join(SRC, 'logits_same_1.0.npy'))
    delta = L[np.arange(L.shape[0]), cand_mat] \
        - lb[np.arange(L.shape[0]), cand_mat]
    cm = delta.reshape(n_e, 7).mean(1)
    dm = margins(L) - mb
    k_pos = int((cm > 0).sum())
    p_cm = sign_two_sided(min(k_pos, n_e - k_pos), n_e) \
        if 0 < k_pos < n_e else 1.0
    g_rb1 = bool(float(np.median(cm)) > 0 and p_cm < 0.05)
    dm_med = float(np.median(dm))
    g_rb2 = bool(dm_med >= 0)
    report['gates'] = {
        'G_RB1_commmod_rises': {'cm_med': round(float(np.median(cm)), 4),
                                'n_pos': k_pos, 'p': round(p_cm, 5),
                                'pass': g_rb1},
        'G_RB2_margin_held': {'dmargin_med': round(dm_med, 4),
                              'pass': g_rb2}}
    tag_cm = 'RISES' if g_rb1 else 'NOT_RISING'
    tag_m = 'HELD' if g_rb2 else 'FALLS'
    report['verdict'] = f'R3B_CM_{tag_cm}_MARGIN_{tag_m}'
    # dose ladder observation (same arm): cm vs dm monotonicity
    cms = [arms_res[f'same_{d}']['cm_med'] for d in (0.5, 1.0, 2.0)]
    dms = [arms_res[f'same_{d}']['dmargin_med'] for d in (0.5, 1.0, 2.0)]
    report['obs'] = {
        'same_cm_ladder': cms, 'same_dmargin_ladder': dms,
        'cm_monotone_down': bool(cms[0] > cms[1] > cms[2]),
        'other_arm_signature': {
            'gold_delta_med': round(float(
                np.median(per_row_gold(np.load(os.path.join(
                    SRC, 'logits_other_1.0.npy'))) - mg_b)), 4)}}
    log(f'verdict: {report["verdict"]}  cm ladder={cms} dm ladder={dms}')
    report['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, 'run_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
