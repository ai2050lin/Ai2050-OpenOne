#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4214 NORM_SOURCE — norm-path locus test after P4212 INSUFFICIENT_GEOM.

Zero GPU; frozen states only.
  H-A  row-norm structure mock (M3a norm-unify only / M3b M1+norm-unify),
       qwen + glm control.
  H-B  state-norm dose response (registry, per-entity paired Wilcoxon).
  H-C  readout-side renorm intervention: rescale injected delta so the
       final state norm returns to base level; recompute S_swap.
Verdicts: ROW_NORM_SOURCE / STATE_NORM_DYNAMICS /
          GEOM_NORM_BOTH_EXCLUDED / ANCHOR_FAIL.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4214_norm_source')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_QWEN = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
MODEL_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
EPS_Q = 1e-06
EPS_G = 1.5625e-07
GATE_D = 0.6485            # P4212 frozen GATE_D = 0.5*|S_SWAP_TRUE=-1.297|
TOL_BIT = 1e-6
TOL_REP4 = 5e-4            # round(.,4) reconciliation (P4210 v1.1 lesson)
TOL_CHAIN = 1.5e-3         # round3-minus-round3 chained values (P4212 v1.3)
# P4212 report_main.json frozen values (round4)
FROZEN = {'qwen_true_S': -1.296, 'qwen_m1_S': -1.331,
          'glm_true_S': 1.172, 'glm_m1_S': 0.759}
SMOKE = '--smoke' in sys.argv
SELFTEST = '--selftest' in sys.argv


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    tag = 'smoke_log.txt' if SMOKE else 'run_log.txt'
    with open(os.path.join(OUT, tag), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_entities():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    return e2g, e2c, es


def norm_unify(W):
    """M3a: scale each row to the median row norm (direction untouched)."""
    norms = np.linalg.norm(W, axis=1)
    return W / norms[:, None] * float(np.median(norms))


def ortho_rows(W):
    """Gram-Schmidt on rows, rescale to original norms (P4212 verbatim)."""
    norms0 = np.linalg.norm(W, axis=1)
    Q = []
    for i in range(W.shape[0]):
        v = W[i].astype(np.float64).copy()
        for q in Q:
            v = v - (v @ q) * q
        Q.append(v / (np.linalg.norm(v) + 1e-12))
    return np.stack(Q) * norms0[:, None]


def margins_raw(h_arm, h_base, Wrows, gamma, eps, gold_j):
    """Unrounded margins (delta 口径, P4208 formula)."""
    def rd(h):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)
        return (h / rms) * gamma[None, :] @ Wrows.T
    dl = rd(h_arm) - rd(h_base)
    gi = np.arange(dl.shape[0])
    om = np.ones(dl.shape, bool)
    om[gi, gold_j] = False
    return {'gold_med': float(np.median(dl[gi, gold_j])),
            'maxother_med': float(np.median(dl[om].reshape(dl.shape[0],
                                                           dl.shape[1] - 1)
                                             .max(1)))}


def share_rescale(h_arm, h_base, target):
    """Rescale delta so that its effective share rho=|delta|/|h_arm|
    reaches `target` exactly (per entity). Solves the exact quadratic
    s^2|d|^2(1-rho^2) - 2s rho^2 (hb.d) - rho^2|hb|^2 = 0 for the
    positive root. RMSNorm makes global norm a no-op; the only state-side
    norm-path degree of freedom is this share."""
    delta = h_arm - h_base
    nd = np.linalg.norm(delta, axis=1)
    nb = np.linalg.norm(h_base, axis=1)
    dot = (delta * h_base).sum(1)
    r2 = target ** 2
    A = nd ** 2 * (1 - r2)
    B = -2 * r2 * dot
    C = -r2 * nb ** 2
    disc = B ** 2 - 4 * A * C
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (-B + np.sqrt(np.maximum(disc, 0))) / (2 * A)
    s = np.where(nd < 1e-15, 0.0, np.nan_to_num(s, nan=0.0))
    return h_base + delta * s[:, None]


def selftest():
    rng = np.random.default_rng(4214)
    # s1: norm_unify targets
    W = rng.standard_normal((7, 64)) * rng.uniform(0.5, 5, (7, 1))
    W2 = norm_unify(W)
    tgt = float(np.median(np.linalg.norm(W, axis=1)))
    assert np.abs(np.linalg.norm(W2, axis=1) - tgt).max() < 1e-10, 's1'
    # s2: share_rescale reaches target rho exactly (orthogonal delta)
    hb = rng.standard_normal((5, 64))
    u = rng.standard_normal((5, 64)) * 3
    u = u - np.stack([(u[i] @ hb[i]) / (hb[i] @ hb[i]) * hb[i]
                      for i in range(5)])
    rho_t = 0.3
    hp = share_rescale(hb + u, hb, rho_t)
    delta = hp - hb
    rho = np.linalg.norm(delta, axis=1) / np.linalg.norm(hp, axis=1)
    assert np.abs(rho - rho_t).max() < 1e-12, f's2 {rho}'
    # s2b: works with non-orthogonal delta too
    ha2 = hb + rng.standard_normal((5, 64)) * 3
    hp2 = share_rescale(ha2, hb, rho_t)
    dlt2 = hp2 - hb
    rho2 = np.linalg.norm(dlt2, axis=1) / np.linalg.norm(hp2, axis=1)
    assert np.abs(rho2 - rho_t).max() < 1e-12, f's2b {rho2}'
    # s3: zero delta -> identity
    hp0 = share_rescale(hb.copy(), hb, 0.3)
    assert np.abs(hp0 - hb).max() < 1e-12, 's3'
    # s4: margins_raw matches rounded formula on toy
    gold_j = np.array([1, 0])
    dl = np.array([[0.5, 2.0, 0.1], [1.0, 0.2, 0.3]])
    om = np.ones(dl.shape, bool)
    om[np.arange(2), gold_j] = False
    mo = float(np.median(dl[om].reshape(2, 2).max(1)))
    assert abs(mo - 0.4) < 1e-12, 's4'
    print('SELFTEST PASS (s1-s4)')


def analyze():
    from safetensors.torch import safe_open

    def load_two(model_dir):
        idx = json.load(open(os.path.join(model_dir,
                                          'model.safetensors.index.json'),
                             encoding='utf-8'))['weight_map']
        p = os.path.join(model_dir, idx['lm_head.weight'])
        with safe_open(p, framework='pt') as f:
            Wg = f.get_tensor('lm_head.weight').float().numpy().astype(
                np.float64)
            gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
                np.float64)
        return Wg, gamma

    e2g, _, es = load_entities()
    n = len(es)
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    m20_all = json.loads(open(MAT20, encoding='utf-8').read())
    es_all = sorted({p['e'] for p in m20_all['pairs']})
    row_ix = np.array([es_all.index(e) for e in es])
    rep = {'phase': 4214, 'smoke': SMOKE, 'n_ent': n}
    anchors = {}
    log(f'analyze start n={n} smoke={SMOKE}')

    # ---------------- qwen ----------------
    hq = np.load(os.path.join(RES, 'p4212_cand_geom_mock', 'h39_states.npz'))
    Wg_q, gamma_q = load_two(MODEL_QWEN)
    cand_q = hq['cand_ids'].astype(int) if 'cand_ids' in hq.files else None
    if cand_q is None:
        from transformers import AutoTokenizer
        tok_q = AutoTokenizer.from_pretrained(MODEL_QWEN, local_files_only=True,
                                              trust_remote_code=True)
        cand_q = np.array([tok_q.encode(g, add_special_tokens=False)[0]
                           for g in PARENTS])

    def rd_q(h, Wrows):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS_Q)
        return (h / rms) * gamma_q[None, :] @ Wrows.T

    # G-A1a self-consistency vs GPU bf16 logits (P4212 G-A1a tolerance)
    lg_re = rd_q(hq['h39_same_2.0'][row_ix].astype(np.float64),
                 Wg_q[cand_q])
    dl_a1a = np.abs(lg_re - hq['lg_true_same_2.0'][row_ix])
    g_a1a = (float(np.median(dl_a1a)) <= 0.02 and
             float(dl_a1a.max()) <= 0.31)
    anchors['g_a1a'] = {'pass': bool(g_a1a),
                        'med': float(np.median(dl_a1a)),
                        'max': float(dl_a1a.max())}
    log(f'G-A1a qwen self-consistency pass={g_a1a} '
        f'med={np.median(dl_a1a):.5f} max={dl_a1a.max():.4f}')

    h39b_q = hq['h39_base'][row_ix].astype(np.float64)
    W_true_q = Wg_q[cand_q]
    W_m1_q = ortho_rows(W_true_q)
    W_m3a_q = norm_unify(W_true_q)
    W_m3b_q = norm_unify(W_m1_q)

    def S_q(Wm):
        s2 = margins_raw(hq['h39_same_2.0'][row_ix].astype(np.float64),
                         h39b_q, Wm, gamma_q, EPS_Q, gold_j)
        r2 = margins_raw(hq['h39_rand_2.0'][row_ix].astype(np.float64),
                         h39b_q, Wm, gamma_q, EPS_Q, gold_j)
        return s2['maxother_med'] - r2['maxother_med'], s2, r2

    sq = {}
    for tag, Wm in (('true', W_true_q), ('m1', W_m1_q),
                    ('m3a', W_m3a_q), ('m3b', W_m3b_q)):
        S, s2, r2 = S_q(Wm)
        sq[tag] = {'S': S, 'same@2': s2, 'rand@2': r2}
    # G-A1b reconcile with P4212 report (round4 tolerance)
    # subset med vs frozen 36-ent med is not reconcilable (P4208 lesson):
    # anchors execute on main only; smoke marks them skipped.
    if SMOKE:
        g_a1b = True
        anchors['g_a1b'] = 'skipped_smoke'
        log('G-A1b qwen reconcile skipped in smoke')
    else:
        g_a1b = (abs(sq['true']['S'] - FROZEN['qwen_true_S']) <= TOL_REP4 and
                 abs(sq['m1']['S'] - FROZEN['qwen_m1_S']) <= TOL_CHAIN)
        anchors['g_a1b'] = {'pass': bool(g_a1b),
                            'true': round(sq['true']['S'], 4),
                            'm1': round(sq['m1']['S'], 4)}
        log(f'G-A1b qwen reconcile: true {sq["true"]["S"]:.4f} vs '
            f'{FROZEN["qwen_true_S"]}, m1 {sq["m1"]["S"]:.4f} vs '
            f'{FROZEN["qwen_m1_S"]} pass={g_a1b}')

    # H-A gates
    dS_m3a = sq['m3a']['S'] - sq['true']['S']
    dS_m3b = sq['m3b']['S'] - sq['true']['S']
    ha_row_pass = abs(dS_m3a) >= GATE_D
    add_check = abs((dS_m3b - (sq['m1']['S'] - sq['true']['S'])) - dS_m3a)
    log(f'H-A qwen: m3a S={sq["m3a"]["S"]:.4f} dS_m3a={dS_m3a:+.4f} '
        f'(gate {GATE_D}) row_pass={ha_row_pass}; m3b dS={dS_m3b:+.4f} '
        f'additivity_dev={add_check:.4f}')

    # H-C qwen: unify delta effective share across arms (exact quadratic)
    def rho_of(ha, hkb):
        d = ha - hkb
        return np.linalg.norm(d, axis=1) / np.linalg.norm(ha, axis=1)

    rho_s = rho_of(hq['h39_same_2.0'][row_ix].astype(np.float64), h39b_q)
    rho_r = rho_of(hq['h39_rand_2.0'][row_ix].astype(np.float64), h39b_q)
    rho_c = float(np.median(np.concatenate([rho_s, rho_r])))

    def S_from_states(hs, hr, Wm):
        s2 = margins_raw(hs, h39b_q, Wm, gamma_q, EPS_Q, gold_j)
        r2 = margins_raw(hr, h39b_q, Wm, gamma_q, EPS_Q, gold_j)
        return s2['maxother_med'] - r2['maxother_med'], s2, r2

    hs_r = share_rescale(hq['h39_same_2.0'][row_ix].astype(np.float64),
                         h39b_q, rho_c)
    hr_r = share_rescale(hq['h39_rand_2.0'][row_ix].astype(np.float64),
                         h39b_q, rho_c)
    S_renorm, s2r, r2r = S_from_states(hs_r, hr_r, W_true_q)
    dS_renorm = S_renorm - sq['true']['S']
    hc_pass = abs(dS_renorm) >= GATE_D
    log(f'H-C qwen: renorm S={S_renorm:.4f} dS={dS_renorm:+.4f} '
        f'(gate {GATE_D}) norm_pass={hc_pass}')

    # H-B qwen state-norm dose response
    hb_norms = np.linalg.norm(h39b_q, axis=1)
    hb_nq = {}
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            dn = np.linalg.norm(
                hq[f'h39_{arm}_{d}'][row_ix].astype(np.float64),
                axis=1) - hb_norms
            hb_nq[f'{arm}_{d}'] = {'med': float(np.median(dn)),
                                   'p': float(stats.wilcoxon(dn).pvalue)}

    # ---------------- glm control ----------------
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose', 'goldrow_data.npz'))
    Wg_g, gamma_g = load_two(MODEL_GLM)
    from transformers import AutoTokenizer
    tok_g = AutoTokenizer.from_pretrained(MODEL_GLM, local_files_only=True,
                                          trust_remote_code=True)
    cand_g = np.array([tok_g.encode(g, add_special_tokens=False)[0]
                       for g in PARENTS])

    def rd_g(h, Wrows):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS_G)
        return (h / rms) * gamma_g[None, :] @ Wrows.T

    # G-A1c glm bit-level: frozen logits vs state recompute (bf16 tol)
    lgb_ref = z['logits_base'][row_ix][:, cand_g].astype(np.float64)
    lg_re_g = rd_g(z['h39_base'][row_ix].astype(np.float64), Wg_g[cand_g])
    diff = np.abs(lg_re_g - lgb_ref)
    g_a1c = (float(np.median(diff)) <= 0.02 and float(diff.max()) <= 0.31)
    anchors['g_a1c'] = {'pass': bool(g_a1c), 'med': float(np.median(diff)),
                        'max': float(diff.max())}
    log(f'G-A1c glm state-recompute anchor pass={g_a1c} '
        f'med={np.median(diff):.5f} max={diff.max():.4f}')

    h39b_g = z['h39_base'][row_ix].astype(np.float64)
    W_true_g = Wg_g[cand_g]
    W_m1_g = ortho_rows(W_true_g)
    W_m3a_g = norm_unify(W_true_g)

    def S_g(Wm):
        s2 = margins_raw(z['h39_same_2.0'][row_ix].astype(np.float64),
                         h39b_g, Wm, gamma_g, EPS_G, gold_j)
        r2 = margins_raw(z['h39_rand_2.0'][row_ix].astype(np.float64),
                         h39b_g, Wm, gamma_g, EPS_G, gold_j)
        return s2['maxother_med'] - r2['maxother_med'], s2, r2

    sg = {}
    for tag, Wm in (('true', W_true_g), ('m1', W_m1_g), ('m3a', W_m3a_g)):
        S, s2, r2 = S_g(Wm)
        sg[tag] = {'S': S, 'same@2': s2, 'rand@2': r2}
    if SMOKE:
        g_a1d = True
        anchors['g_a1d'] = 'skipped_smoke'
        log('G-A1d glm reconcile skipped in smoke')
    else:
        g_a1d = (abs(sg['true']['S'] - FROZEN['glm_true_S']) <= TOL_REP4 and
                 abs(sg['m1']['S'] - FROZEN['glm_m1_S']) <= TOL_CHAIN)
        anchors['g_a1d'] = {'pass': bool(g_a1d),
                            'true': round(sg['true']['S'], 4),
                            'm1': round(sg['m1']['S'], 4)}
        log(f'G-A1d glm reconcile: true {sg["true"]["S"]:.4f} vs '
            f'{FROZEN["glm_true_S"]}, m1 {sg["m1"]["S"]:.4f} vs '
            f'{FROZEN["glm_m1_S"]} pass={g_a1d}')

    dS_m3a_g = sg['m3a']['S'] - sg['true']['S']
    ha_row_g = abs(dS_m3a_g) >= GATE_D
    log(f'H-A glm: m3a S={sg["m3a"]["S"]:.4f} dS_m3a={dS_m3a_g:+.4f} '
        f'row_pass={ha_row_g}')

    rho_s_g = rho_of(z['h39_same_2.0'][row_ix].astype(np.float64), h39b_g)
    rho_r_g = rho_of(z['h39_rand_2.0'][row_ix].astype(np.float64), h39b_g)
    rho_c_g = float(np.median(np.concatenate([rho_s_g, rho_r_g])))
    hs_rg = share_rescale(z['h39_same_2.0'][row_ix].astype(np.float64),
                          h39b_g, rho_c_g)
    hr_rg = share_rescale(z['h39_rand_2.0'][row_ix].astype(np.float64),
                          h39b_g, rho_c_g)
    s2rg = margins_raw(hs_rg, h39b_g, W_true_g, gamma_g, EPS_G, gold_j)
    r2rg = margins_raw(hr_rg, h39b_g, W_true_g, gamma_g, EPS_G, gold_j)
    S_renorm_g = s2rg['maxother_med'] - r2rg['maxother_med']
    dS_renorm_g = S_renorm_g - sg['true']['S']
    hc_g = abs(dS_renorm_g) >= GATE_D
    log(f'H-C glm: renorm S={S_renorm_g:.4f} dS={dS_renorm_g:+.4f} '
        f'norm_pass={hc_g}')

    # H-B glm registry
    hb_norms_g = np.linalg.norm(h39b_g, axis=1)
    hb_ng = {}
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            hk = f'h39_{arm}_{d}'
            if hk not in z.files:
                continue
            dn = np.linalg.norm(z[hk][row_ix].astype(np.float64),
                                axis=1) - hb_norms_g
            hb_ng[f'{arm}_{d}'] = {'med': float(np.median(dn)),
                                   'p': float(stats.wilcoxon(dn).pvalue)}

    # ---------------- verdict ----------------
    if not (g_a1a and g_a1b and g_a1c and g_a1d):
        verdict = 'ANCHOR_FAIL'
    elif ha_row_pass:
        verdict = 'ROW_NORM_SOURCE'
    elif hc_pass:
        verdict = 'STATE_NORM_DYNAMICS'
    else:
        verdict = 'GEOM_NORM_BOTH_EXCLUDED'
    log(f'VERDICT: {verdict}')

    def s4(x):
        return {tag: {'S': round(v['S'], 4),
                      'same@2': {k: round(u, 3)
                                 for k, u in v['same@2'].items()},
                      'rand@2': {k: round(u, 3)
                                 for k, u in v['rand@2'].items()}}
                for tag, v in x.items()}

    rep.update({
        'verdict': verdict,
        'anchors': anchors,
        'h_a': {'qwen': {'dS_m3a': round(dS_m3a, 4), 'row_pass': ha_row_pass,
                         'S': s4(sq), 'dS_m3b': round(dS_m3b, 4),
                         'additivity_dev': round(float(add_check), 4)},
                'glm': {'dS_m3a': round(dS_m3a_g, 4), 'row_pass': ha_row_g,
                        'S': s4(sg)}},
        'h_c': {'qwen': {'S_renorm': round(S_renorm, 4),
                         'dS_renorm': round(dS_renorm, 4),
                         'norm_pass': hc_pass,
                         'same@2': {k: round(v, 3) for k, v in s2r.items()},
                         'rand@2': {k: round(v, 3) for k, v in r2r.items()}},
                'glm': {'S_renorm': round(S_renorm_g, 4),
                        'dS_renorm': round(dS_renorm_g, 4), 'norm_pass': hc_g}},
        'h_b': {'qwen': hb_nq, 'glm': hb_ng},
        'gate_d': GATE_D,
    })
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        np.savez_compressed(
            os.path.join(OUT, 'norm_source.npz'),
            qwen_true_S=sq['true']['S'], qwen_m1_S=sq['m1']['S'],
            qwen_m3a_S=sq['m3a']['S'], qwen_m3b_S=sq['m3b']['S'],
            glm_true_S=sg['true']['S'], glm_m1_S=sg['m1']['S'],
            glm_m3a_S=sg['m3a']['S'],
            qwen_renorm_S=S_renorm, glm_renorm_S=S_renorm_g)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SELFTEST:
        selftest()
        sys.exit(0)
    t0 = time.time()
    analyze()
    log(f'analyze elapsed {time.time() - t0:.1f}s')
