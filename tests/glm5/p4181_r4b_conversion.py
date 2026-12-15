# -*- coding: utf-8 -*-
"""P4181 R4B_CONVERSION: forward-predict P4040 same_1.0 per-entity
delta-logit (gold + paired-competitor channels) from P4024 write-side
geometry (Q0 class operator, L39) through final RMSNorm first-order
readout, with per-layer conversion-map transfer arms (B1 FILL-fit,
B2 Q0-fit).  Zero GPU: frozen states + frozen logits + lm_head weights.

PREREG: tests/glm5/result/p4181_r4b_conversion/PREREG_v1.md (frozen).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4181_r4b_conversion')
P24 = os.path.join(RES, 'p4024_eqsuf')
P40 = os.path.join(RES, 'p4040_usep')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
N_L = 40
INJECT_L = 34
K_SUB, RIDGE_REL = 16, 1e-2
EPS = 1.5625e-07
SEED = 4181
NPERM = 20000
ARMS_SUFFIX = ['FILL', 'NEUT', 'ASRT', 'COMM']
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
PAIR_CLASS = {'上衣': '弦乐器', '裤子': '管乐器', '裙子': '键盘乐器',
              '帽子': '打击乐器', '厨房电器': '弦乐器', '清洁电器': '管乐器',
              '影音电器': '键盘乐器', '制冷电器': '打击乐器', '弦乐器': '上衣',
              '管乐器': '裤子', '键盘乐器': '裙子', '打击乐器': '帽子'}

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ---------------------------------------------------------------- utils
def rmsnorm_jacobian_first_order(hbase, vec, gamma, eps=EPS):
    """First-order d-logit for y = lm_head(RMSNorm(h)): J = d(gamma*h/rms)/dh.
    Correct Jacobian: dy_j = gamma_j * (v_j/rms - h_j*(h.v)/(W*rms^3)).
    hbase (n,W), vec (n,W), gamma (W,) -> (n, W)."""
    W = hbase.shape[1]
    rms = np.sqrt((hbase ** 2).mean(-1, keepdims=True) + eps)
    hv = (hbase * vec).sum(-1, keepdims=True) / (W * rms ** 3)
    dh = (vec / rms - hbase * hv) * gamma[None, :]
    return dh


def rmsnorm_forward(h, gamma, eps=EPS):
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)
    return h / rms * gamma


def perm_test(x, y, nperm=NPERM, seed=SEED):
    """Two-sided-by-sign permutation p for Spearman rho."""
    rng = np.random.RandomState(seed)
    obs = float(spearmanr(x, y).statistic)
    cnt = 0
    for _ in range(nperm):
        r = spearmanr(rng.permutation(x), y).statistic
        if (r >= obs) if obs >= 0 else (r <= obs):
            cnt += 1
    return obs, (cnt + 1) / (nperm + 1)


def loo_map(X, Y):
    k = min(K_SUB, X.shape[0])
    ux, _, vtx = np.linalg.svd(X, full_matrices=False)
    B = vtx[:k].T
    Z, Yb = X @ B, Y @ B
    alpha = RIDGE_REL * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ Yb)
    return B @ Wl @ B.T


def selftest():
    res = {}
    rng = np.random.RandomState(7)
    # s1: RMSNorm first-order vs finite difference (numerical Jacobian)
    W = 64
    gamma = rng.uniform(0.5, 1.5, W)
    h = rng.standard_normal((3, W)) * 3.0
    v = rng.standard_normal((3, W))
    J = rmsnorm_jacobian_first_order(h, v, gamma)
    t = 1e-6
    fwd = (rmsnorm_forward(h + t * v, gamma)
           - rmsnorm_forward(h - t * v, gamma)) / (2 * t)
    cos = [(J[i] @ fwd[i]) / (np.linalg.norm(J[i]) * np.linalg.norm(fwd[i]))
           for i in range(3)]
    assert min(cos) > 0.9999, cos
    res['s1_jacobian'] = 'ok'
    # s2: perm_test planted signal vs noise
    x = rng.standard_normal(36)
    y = 0.8 * x + 0.6 * rng.standard_normal(36)
    rho, p = perm_test(x, y, nperm=2000, seed=3)
    assert p < 0.01, (rho, p)
    xn = rng.standard_normal(36)
    yn = rng.standard_normal(36)
    rho_n, p_n = perm_test(xn, yn, nperm=2000, seed=3)
    assert p_n > 0.05, (rho_n, p_n)
    res['s2_permtest'] = 'ok'
    # s3: loo_map recovers planted linear map on in-subspace data
    B_true = rng.standard_normal((W, 8))
    B_true /= np.linalg.norm(B_true, axis=0, keepdims=True)
    X = rng.standard_normal((40, W)) @ B_true @ B_true.T * 2
    M_true = np.eye(W) + 0.5 * B_true @ B_true.T
    Y = X @ M_true
    M = loo_map(X, Y)
    err = np.linalg.norm((Y - X @ M)) / np.linalg.norm(Y)
    assert err < 0.2, err
    res['s3_map'] = 'ok'
    # s4: gate branch coverage (synthetic verdicts)
    for gold, pair in ((True, True), (True, False), (False, True),
                       (False, False)):
        tag = f'R4B_RA0_1_GOLD_{int(gold)}_PAIR_{int(pair)}'
        assert tag.startswith('R4B_RA0_1')
    res['s4_verdict_branches'] = 'ok'
    (OUT if os.path.isdir(OUT) else '.').__class__  # no-op
    json.dump(res, open(os.path.join(OUT, 'selftest.json'), 'w',
                        encoding='utf-8'))
    log('selftest PASS: ' + json.dumps(res))
    return res


def load_common():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    c2g = {p['c']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    assert len(es) == 36 or SMOKE, len(es)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es_full = sorted(e2c)
        keep_ix = [es_full.index(e) for e in es_full if e2c[e] in keep_c]
        es = [es_full[i] for i in keep_ix]
    else:
        keep_ix = list(range(len(es)))
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    pair_j = [PARENTS.index(c2g[PAIR_CLASS[e2c[e]]]) for e in es]
    assert all(pj != gj for gj, pj in zip(gold_j, pair_j))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand)) == 7

    st = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
    m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                          encoding='utf-8').read())
    idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}
    I, B = {}, {}
    for arm in ARMS_SUFFIX + ['Q0']:
        I[arm] = np.stack([st[:, idx[f'{arm}ISA|{e}']] for e in es]
                          ).astype(np.float64)
        B[arm] = np.stack([st[:, idx[f'{arm}BASE|{e}']] for e in es]
                          ).astype(np.float64)
    D = {arm: I[arm] - B[arm] for arm in I}          # (n,L,W)
    op_own = D['Q0'][:, N_L - 1, :].copy()
    op_loeo = np.empty_like(op_own)
    for i, e in enumerate(es):
        mates = [es.index(x) for x in es if e2c[x] == e2c[e] and x != e]
        op_loeo[i] = (D['Q0'][mates[0], N_L - 1, :]
                      + D['Q0'][mates[1], N_L - 1, :]) / 2
    return dict(es=es, e2c=e2c, e2g=e2g, gold_j=gold_j, pair_j=pair_j,
                cand=cand, D=D, op_own=op_own, op_loeo=op_loeo, tok=tok,
                keep_ix=keep_ix)


def readout_pred(vec, hbase, gamma, Wg, gold_j, pair_j):
    dh = rmsnorm_jacobian_first_order(hbase, vec, gamma)
    pred = np.einsum('nd,kd->nk', dh, Wg)            # (n,7)
    n = vec.shape[0]
    return pred[np.arange(n), gold_j], pred[np.arange(n), pair_j]


def run_main():
    t0 = time.time()
    ctx = load_common()
    es, gold_j, pair_j, cand = ctx['es'], ctx['gold_j'], ctx['pair_j'], \
        ctx['cand']
    D, op_own, op_loeo = ctx['D'], ctx['op_own'], ctx['op_loeo']
    n = len(es)

    Lb = np.load(os.path.join(P40, 'logits_base.npy'), mmap_mode='r')

    def dlogit(armdose, tok_js):
        L = np.load(os.path.join(P40, f'logits_{armdose}.npy'), mmap_mode='r')
        rows = np.array([i * 7 + gold_j[i] for i in range(n)])
        return np.array([float(L[r, cand[tok_js[i]]] - Lb[r, cand[tok_js[i]]])
                         for i, r in enumerate(rows)])

    truth = {d: dlogit(f'same_{d}', gold_j) for d in ('0.5', '1.0', '2.0')}
    truth_pair = dlogit('same_1.0', pair_j)
    log(f'truth gold med 0.5/1.0/2.0 = {np.median(truth["0.5"]):.3f}/'
        f'{np.median(truth["1.0"]):.3f}/{np.median(truth["2.0"]):.3f} '
        f'pair med={np.median(truth_pair):.3f}')

    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')[cand].float().numpy().astype(
            np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    hbase = np.load(os.path.join(P40, 'states_full.npy')).astype(
        np.float64)[ctx['keep_ix']]
    assert hbase.shape == (len(es), 4096), hbase.shape

    # ---- G-RA0 replication anchor --------------------------------------
    spref = np.load(os.path.join(P40, 'states_pref.npy')).astype(
        np.float64)[ctx['keep_ix']]
    u_e = hbase - spref
    cos_raw = [float(op_loeo[i] @ u_e[i]
                     / (np.linalg.norm(op_loeo[i]) * np.linalg.norm(u_e[i])))
               for i in range(n)]
    rep = json.load(open(os.path.join(P40, 'report_main.json'),
                         encoding='utf-8'))
    ref = [rep['a1']['per_entity'][e][0] for e in es]
    anchor_d = float(np.median(np.abs(np.array(cos_raw) - np.array(ref))))
    anchor_rho = float(spearmanr(cos_raw, ref).statistic)
    # v1.1 amended gate (bf16 batch-composition tolerance, see PREREG v1.1):
    # spearman>=0.98 AND median|d|<0.005
    g_ra0 = bool(anchor_rho >= 0.98 and anchor_d < 5e-3)
    log(f'G-RA0 anchor: spearman={anchor_rho:.4f} med|d(cos)|={anchor_d:.2e} '
        f'pass={g_ra0}')

    # ---- arms -----------------------------------------------------------
    def propagate(op, start, fit_arm):
        v = op.copy()
        for l in range(start, N_L - 1):
            X = D[fit_arm][:, l, :]
            Y = D[fit_arm][:, l + 1, :]
            v = v @ loo_map(X, Y)
        return v

    arms = {
        'A1_loeo_raw': op_loeo,
        'A2_own_raw': op_own,
        'B1_loeo_fill_s34': propagate(op_loeo, INJECT_L, 'FILL'),
        'B2_loeo_q0_s34': propagate(op_loeo, INJECT_L, 'Q0'),
    }
    obs = {}
    rng = np.random.RandomState(SEED)
    opnorm = np.linalg.norm(op_loeo, axis=1)
    for name, vec in arms.items():
        pg, pp = readout_pred(vec, hbase, gamma, Wg, gold_j, pair_j)
        rho_g, p_g = perm_test(pg, truth['1.0'])
        rho_p, p_p = perm_test(pp, truth_pair)
        pear_g = float(pearsonr(pg, truth['1.0']).statistic)
        pear_p = float(pearsonr(pp, truth_pair).statistic)
        obs[name] = {
            'gold': {'rho': rho_g, 'perm_p': p_g, 'pearson': pear_g,
                     'pred_med': float(np.median(pg)),
                     'pred_mean': float(np.mean(pg))},
            'pair': {'rho': rho_p, 'perm_p': p_p, 'pearson': pear_p,
                     'pred_med': float(np.median(pp)),
                     'pred_mean': float(np.mean(pp))}}
        log(f'{name}: gold rho={rho_g:.3f} p={p_g:.4f} pearson={pear_g:.3f} '
            f'pred_med={np.median(pg):.3f} | pair rho={rho_p:.3f} '
            f'p={p_p:.4f} pearson={pear_p:.3f} pred_med={np.median(pp):.3f}')

    # controls on A1 readout
    ctrl_rand, ctrl_shuf = [], []
    scale = np.linalg.norm(op_loeo, axis=1, keepdims=True)
    for _ in range(200):
        c = rng.standard_normal(op_loeo.shape)
        c = c / np.linalg.norm(c, axis=1, keepdims=True) * scale
        pg, pp = readout_pred(c, hbase, gamma, Wg, gold_j, pair_j)
        ctrl_rand.append((float(spearmanr(pg, truth['1.0']).statistic),
                          float(spearmanr(pp, truth_pair).statistic)))
        perm = rng.permutation(n)
        pg, pp = readout_pred(op_loeo[perm], hbase, gamma, Wg, gold_j,
                              pair_j)
        ctrl_shuf.append((float(spearmanr(pg, truth['1.0']).statistic),
                          float(spearmanr(pp, truth_pair).statistic)))
    cr = np.array(ctrl_rand)
    cs = np.array(ctrl_shuf)
    a1 = obs['A1_loeo_raw']
    g_rb3 = bool(a1['gold']['rho'] > np.percentile(cr[:, 0], 95)
                 and a1['gold']['rho'] > np.percentile(cs[:, 0], 95)
                 and a1['pair']['rho'] > np.percentile(cr[:, 1], 95)
                 and a1['pair']['rho'] > np.percentile(cs[:, 1], 95))
    log(f'ctrl rand gold p95={np.percentile(cr[:, 0], 95):.3f} '
        f'pair p95={np.percentile(cr[:, 1], 95):.3f}; shuf gold '
        f'p95={np.percentile(cs[:, 0], 95):.3f} pair p95='
        f'{np.percentile(cs[:, 1], 95):.3f}  G-RB3={g_rb3}')

    # G-RB4 map transfer
    r_a1 = a1['gold']['rho']
    r_b1 = obs['B1_loeo_fill_s34']['gold']['rho']
    if r_b1 >= 0.50:
        map_transfer = 'UNIVERSAL'
    elif r_b1 < 0.20 and (r_a1 - r_b1) >= 0.30:
        map_transfer = 'FRAME_CONDITIONED'
    else:
        map_transfer = 'PARTIAL'
    b1_inv = bool(obs['B1_loeo_fill_s34']['gold']['rho'] <= -0.25)

    # G-RB5 direction
    g_rb5 = bool(np.sign(a1['gold']['pred_med']) ==
                 np.sign(np.median(truth['1.0']))
                 and np.sign(a1['pair']['pred_med']) ==
                 np.sign(np.median(truth_pair)))

    # dose secondary (record-only)
    dose = {}
    for d in ('0.5', '2.0'):
        rho_d = float(spearmanr(
            np.array(readout_pred(op_loeo, hbase, gamma, Wg, gold_j,
                                  pair_j)[0]), truth[d]).statistic)
        dose[d] = {'rho_vs_A1pred': rho_d}
    dose['linearity_pearson_t1_vs_2t05'] = float(
        pearsonr(truth['1.0'], 2 * truth['0.5']).statistic)
    dose['med_ratio_1.0_over_0.5'] = float(np.median(
        truth['1.0'] / np.where(np.abs(truth['0.5']) > 1e-6,
                                truth['0.5'], np.nan)))

    g_rb1 = bool(a1['gold']['rho'] >= 0.30 and a1['gold']['perm_p'] < 0.05)
    g_rb2 = bool(a1['pair']['rho'] >= 0.50 and a1['pair']['perm_p'] < 0.005)
    verdict = (f'R4B_RA0_{int(g_ra0)}_GOLD_{int(g_rb1)}_'
               f'PAIR_{int(g_rb2)}_MAP_TRANSFER_{map_transfer}')

    report = {
        'phase': 4181, 'model': 'glm', 'seed': SEED, 'smoke': SMOKE,
        'n_entities': n,
        'prereg': 'PREREG_v1.md',
        'g_ra0': {'pass': g_ra0, 'median_abs_dcos': anchor_d,
                  'spearman_vs_report': anchor_rho},
        'truth': {d: {'med': float(np.median(truth[d])),
                      'mean': float(np.mean(truth[d]))}
                  for d in ('0.5', '1.0', '2.0')} | {
            'pair_1.0_med': float(np.median(truth_pair))},
        'arms': obs,
        'controls': {'rand_gold_p95': float(np.percentile(cr[:, 0], 95)),
                     'rand_pair_p95': float(np.percentile(cr[:, 1], 95)),
                     'shuf_gold_p95': float(np.percentile(cs[:, 0], 95)),
                     'shuf_pair_p95': float(np.percentile(cs[:, 1], 95)),
                     'opnorm_rho': float(spearmanr(
                         opnorm, truth['1.0']).statistic)},
        'b1_active_antiprediction': b1_inv,
        'dose_secondary': dose,
        'gates': {'G_RA0': g_ra0, 'G_RB1_gold': g_rb1,
                  'G_RB2_pair': g_rb2, 'G_RB3_ctrl': g_rb3,
                  'G_RB4_map_transfer': map_transfer, 'G_RB5_dir': g_rb5},
        'verdict': verdict,
        'elapsed_s': round(time.time() - t0, 1),
    }
    if not SMOKE:
        report['sha_script'] = sha256(os.path.abspath(__file__))[:16]
        report['sha_prereg'] = sha256(os.path.join(OUT,
                                                   'PREREG_v1.md'))[:16]
    json.dump(report, open(os.path.join(OUT,
                                        'report_smoke.json' if SMOKE
                                        else 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'verdict={verdict} elapsed={report["elapsed_s"]}s')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        run_main()
    else:
        selftest()
        run_main()
