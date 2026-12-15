#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4198 CHAIN_COLLAPSE_LOCALIZATION — localize the 19-step A1 chain norm
collapse (0.0045x, P4197) layer by layer and separate amplitude vs direction.
Zero GPU: everything recomputed from frozen P4186 maps + P4024 states.

Arms: E1 raw chain per-step profile (r_l, step cos, subspace capture q_l,
direction cos vs d39_true); E2 fully-renormalized chain; E2b single-step
renorm repair profile; E4 mechanism regression.  Verdict: AMP_DOMINANT /
DIRECTION_CORRUPTED / MIXED (PREREG).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4198_chain_collapse')
P24 = os.path.join(RES, 'p4024_eqsuf')
P40 = os.path.join(RES, 'p4040_usep')
P42 = os.path.join(RES, 'p4182_r5a_gain_dose')
GOLDZ = os.path.join(RES, 'p4186_d2c_stage_a')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS = 1.5625e-07
L0, L1 = 20, 39
K_SUB = 16
SEED = 4198
SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        write = getattr(f, 'write')
        write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def cos_u(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def apply_map(B, Wl, x):
    return (x @ B) @ Wl @ B.T


def load_common():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es_full = sorted(e2c)
        keep_ix = [es_full.index(e) for e in es_full if e2c[e] in keep_c]
        es = [es_full[i] for i in keep_ix]
    else:
        keep_ix = list(range(len(es)))
    row_ix = [sorted(e2c).index(e) for e in es]
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand)) == 7
    st = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
    m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                          encoding='utf-8').read())
    idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}
    I39 = np.stack([st[39, idx[f'Q0ISA|{e}']] for e in es]).astype(np.float64)
    B39 = np.stack([st[39, idx[f'Q0BASE|{e}']] for e in es]).astype(np.float64)
    I20 = np.stack([st[20, idx[f'Q0ISA|{e}']] for e in es]).astype(np.float64)
    B20 = np.stack([st[20, idx[f'Q0BASE|{e}']] for e in es]).astype(np.float64)
    d39_true = I39 - B39
    d20 = I20 - B20
    return dict(es=es, gold_j=gold_j, cand=cand, d20=d20,
                d39_true=d39_true, keep_ix=keep_ix, row_ix=row_ix,
                B39=B39)


def readout_cand(H, Wg, gamma):
    rms = np.sqrt((H ** 2).mean(-1, keepdims=True) + EPS)
    return (H / rms * gamma[None, :]) @ Wg.T


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: apply_map on synthetic low-rank system recovers truth
    W = 48
    k = 8
    Qr, _ = np.linalg.qr(rng.standard_normal((W, W)))
    B0 = Qr[:, :k]
    M = rng.standard_normal((k, k))
    Z = rng.standard_normal((30, k))
    X = Z @ B0.T
    Y = X @ B0 @ M @ B0.T                       # same subspace chain target
    vtx = np.linalg.svd(X, full_matrices=False)[2]
    B = vtx[:k].T
    Zb, Yb = X @ B, Y @ B
    alpha = 1e-2 * float((Zb ** 2).sum() / Zb.shape[0])
    Wl = np.linalg.solve(Zb.T @ Zb + alpha * np.eye(k), Zb.T @ Yb)
    xt = rng.standard_normal((5, k)) @ B0.T
    pred = apply_map(B, Wl, xt)
    truth = xt @ B0 @ M @ B0.T
    cs = [cos_u(pred[i], truth[i]) for i in range(5)]
    res['s1_map_cos_min'] = min(cs)
    assert min(cs) > 0.99, cs
    # s2: renorm preserves norm
    x = rng.standard_normal((4, W))
    y = apply_map(B, Wl, x)
    ny = np.linalg.norm(y, axis=1)
    y_re = (x / np.linalg.norm(x, axis=1, keepdims=True)
            * (ny / np.maximum(ny, 1e-12))[:, None] * np.linalg.norm(
                x, axis=1, keepdims=True))
    # simpler direct check: renorm(y -> ||x||)
    y2 = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12) \
        * np.linalg.norm(x, axis=1, keepdims=True)
    res['s2_norm_match'] = float(np.abs(np.linalg.norm(y2, axis=1)
                                        - np.linalg.norm(x, axis=1)).max())
    assert res['s2_norm_match'] < 1e-9
    # s3: single-step repair profile length
    assert L1 - L0 == 19
    res['s3_len'] = L1 - L0
    log('selftest PASS: ' + json.dumps(res))
    return res


def run_main():
    t0 = time.time()
    ctx = load_common()
    es, gold_j, cand = ctx['es'], ctx['gold_j'], ctx['cand']
    n = len(es)
    d20, d39_true, B39 = ctx['d20'], ctx['d39_true'], ctx['B39']

    maps = np.load(os.path.join(GOLDZ, 'maps_FILL_loo.npz'))
    Bm = maps['B'][:n].astype(np.float64)          # (n,19,4096,16)
    Wm = maps['W'][:n].astype(np.float64)          # (n,19,16,16)

    # ---- E1 raw chain per-step profile ---------------------------------
    NL = L1 - L0
    r_l = np.zeros((n, NL))
    step_cos = np.zeros((n, NL))
    q_l = np.zeros((n, NL))
    dir_cos = np.zeros((n, NL + 1))
    chain = np.empty((n, 4096))
    for i in range(n):
        x = d20[i].copy()
        dir_cos[i, 0] = cos_u(x, d39_true[i])
        for l in range(NL):
            B, Wl = Bm[i, l], Wm[i, l]
            nx = np.linalg.norm(x)
            q_l[i, l] = np.linalg.norm(B.T @ x) / (nx + 1e-12)
            y = apply_map(B, Wl, x)
            ny = np.linalg.norm(y)
            r_l[i, l] = ny / (nx + 1e-12)
            step_cos[i, l] = cos_u(y, x)
            x = y
            dir_cos[i, l + 1] = cos_u(x, d39_true[i])
        chain[i] = x
    r_med = [round(float(np.median(r_l[:, l])), 3) for l in range(NL)]
    log(f'E1: final norm ratio '
        f'med={np.median(np.linalg.norm(chain, axis=1) / np.linalg.norm(d20, axis=1)):.6f} '
        f'r_l per layer={r_med}')

    # ---- anchors (G-R0) -------------------------------------------------
    from scipy.stats import pearsonr
    arms_f = np.load(os.path.join(GOLDZ, 'arms_main.npz'))
    cos_f = arms_f['cos_A1']
    keep_ix = ctx['keep_ix']
    cos_f_sub = cos_f[keep_ix] if SMOKE else cos_f
    cos_re = np.array([cos_u(chain[i], d39_true[i]) for i in range(n)])
    a1_cos_med_diff = float(np.abs(np.median(cos_re)
                                   - np.median(cos_f_sub)))
    ent_pear = float(pearsonr(cos_re, cos_f_sub).statistic)
    # behavior: exact readout (P4197 convention)
    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg_all = f.get_tensor('lm_head.weight').float().numpy().astype(
            np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    Wg = Wg_all[cand]
    gold_col = np.array(gold_j)
    base_lg = readout_cand(B39, Wg, gamma)[np.arange(n), gold_col]

    def beh(dd):
        lg = readout_cand(B39 + dd, Wg, gamma)
        return lg[np.arange(n), gold_col] - base_lg

    dlog_re = beh(chain)
    dlog_f = np.load(os.path.join(GOLDZ, 'dhat39_main.npz'))
    a1_f = dlog_f['A1'][keep_ix if SMOKE else slice(None)].astype(np.float64)
    dlog_frozen = beh(a1_f)
    med_ratio = float(np.median(np.abs(dlog_re))
                      / max(np.median(np.abs(dlog_frozen)), 1e-12))
    # truth N
    dlog_N = beh(d39_true)
    corr_re = float(pearsonr(dlog_re, dlog_N).statistic)
    corr_frozen = float(pearsonr(dlog_frozen, dlog_N).statistic)
    corr_diff = abs(corr_re - corr_frozen)
    # G-R0 anchor targets from P4197 report (frozen values)
    g1 = bool(a1_cos_med_diff <= 0.01)
    g2 = bool(ent_pear >= 0.99)
    g3 = bool(0.9 <= med_ratio <= 1.1)
    g4 = bool(corr_diff <= 0.05)
    g_r0 = bool(g1 and g2 and g3 and g4)
    log(f'G-R0 anchors: cos_med_diff={a1_cos_med_diff:.4f}(g1={g1}) '
        f'ent_pear={ent_pear:.4f}(g2={g2}) '
        f'med_ratio={med_ratio:.3f}(g3={g3}) '
        f'corr {corr_re:.3f} vs frozen {corr_frozen:.3f} '
        f'diff={corr_diff:.3f}(g4={g4}) pass={g_r0}')
    g_r1 = bool(np.all(np.isfinite(r_l)) and np.all(r_l > 0)
                and np.all(np.isfinite(dir_cos)))

    # ---- E2 fully-renormalized chain ------------------------------------
    chain_ren = np.empty_like(chain)
    for i in range(n):
        x = d20[i].copy()
        nx0 = np.linalg.norm(x)
        for l in range(NL):
            y = apply_map(Bm[i, l], Wm[i, l], x)
            ny = np.linalg.norm(y)
            if ny > 1e-300:
                y = y / ny * np.linalg.norm(x)
            x = y
        chain_ren[i] = x
    dlog_e2 = beh(chain_ren)
    corr_e2 = float(pearsonr(dlog_e2, dlog_N).statistic)
    med_e2 = float(np.median(np.abs(dlog_e2)))
    cos_e2 = float(np.median([cos_u(chain_ren[i], d39_true[i])
                              for i in range(n)]))
    log(f'E2 renorm chain: med|dlog|={med_e2:.4f} corr_N={corr_e2:.3f} '
        f'state_cos_med={cos_e2:.3f}')
    nat_med = float(np.median(np.abs(dlog_N)))
    if corr_e2 >= 0.30 and med_e2 >= 0.5 * nat_med:
        verdict = 'AMP_DOMINANT'
    elif corr_e2 <= 0:
        verdict = 'DIRECTION_CORRUPTED'
    else:
        verdict = 'MIXED'

    # ---- E2b single-step repair profile ---------------------------------
    rep_med = np.zeros(NL)
    rep_corr = np.zeros(NL)
    for l in range(NL):
        out = np.empty((n, 4096))
        for i in range(n):
            x = d20[i].copy()
            for m in range(NL):
                y = apply_map(Bm[i, m], Wm[i, m], x)
                if m == l:
                    ny = np.linalg.norm(y)
                    if ny > 1e-300:
                        y = y / ny * np.linalg.norm(x)
                x = y
            out[i] = x
        dl = beh(out)
        rep_med[l] = float(np.median(np.abs(dl)))
        with np.errstate(invalid='ignore'):
            rep_corr[l] = float(pearsonr(dl, dlog_N).statistic)
    peak = int(np.argmax(rep_med))
    log(f'E2b single-step repair: peak layer l={peak} '
        f'(L{L0 + peak}) med={rep_med[peak]:.4f} '
        f'corr={rep_corr[peak]:.3f}')

    # ---- E4 mechanism diagnostics ---------------------------------------
    log_r = np.log(np.maximum(r_l, 1e-300))
    contr = -log_r.mean(0)                     # per-layer mean contraction (>=0)
    order = np.argsort(contr)[::-1]
    top3_share = float(contr[order[:3]].sum() / max(contr.sum(), 1e-12))
    top3_layers = [int(o) for o in order[:3]]
    # per-layer regression r_l vs q_l (per step, pooled over entities)
    ql = q_l.ravel()
    rl = r_l.ravel()
    slope = float(np.polyfit(ql, rl, 1)[0])
    corr_rq = float(pearsonr(ql, rl).statistic)
    collapse_gradual = bool(top3_share < 0.5)
    log(f'E4: top3 log-contraction share={top3_share:.2f} '
        f'({ "gradual" if collapse_gradual else "cliff"}); '
        f'r~q corr={corr_rq:.3f} slope={slope:.3f}')

    rep = {
        'phase': 4198, 'seed': SEED, 'n': n, 'smoke': SMOKE,
        'verdict': verdict,
        'anchors': {'g_r0': g_r0, 'g1_cos_med_diff': a1_cos_med_diff,
                    'g2_ent_pear': ent_pear, 'g3_med_ratio': med_ratio,
                    'g4_corr_diff': corr_diff,
                    'corr_recalc': corr_re,
                    'corr_frozen': corr_frozen,
                    'g_r1_profile_finite': g_r1},
        'E1': {'r_l_med_per_layer': [round(float(np.median(r_l[:, l])), 4)
                                      for l in range(NL)],
               'step_cos_med_per_layer': [round(float(
                   np.median(step_cos[:, l])), 4) for l in range(NL)],
               'q_l_med_per_layer': [round(float(np.median(q_l[:, l])), 4)
                                     for l in range(NL)],
               'dir_cos_med_per_step': [round(float(
                   np.median(dir_cos[:, s])), 4) for s in range(NL + 1)],
               'final_cos_med': float(np.median(cos_re))},
        'E2': {'med_abs_dlog': med_e2, 'corr_N': corr_e2,
               'state_cos_med': cos_e2, 'nat_med_abs': nat_med},
        'E2b': {'peak_layer': peak, 'peak_med': float(rep_med[peak]),
                'peak_corr': float(rep_corr[peak]),
                'med_per_layer': [round(float(v), 5) for v in rep_med],
                'corr_per_layer': [round(float(v), 4) for v in rep_corr]},
        'E4': {'top3_log_share': top3_share,
               'top3_layers': top3_layers,
               'gradual': collapse_gradual,
               'r_q_corr': corr_rq, 'r_q_slope': slope},
        'dlog_N': [float(x) for x in dlog_N],
        'dlog_E2': [float(x) for x in dlog_e2],
        'elapsed_s': round(time.time() - t0, 1),
    }
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        np.savez_compressed(os.path.join(OUT, 'chain_profile.npz'),
                            r_l=r_l, step_cos=step_cos, q_l=q_l,
                            dir_cos=dir_cos, chain=chain.astype(np.float32),
                            chain_ren=chain_ren.astype(np.float32),
                            rep_med=rep_med, rep_corr=rep_corr,
                            es=np.array(es, dtype='<U16'))
    log(f'verdict: {verdict}; done in {rep["elapsed_s"]:.0f}s')
    return rep


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_selftest()
    run_main()
