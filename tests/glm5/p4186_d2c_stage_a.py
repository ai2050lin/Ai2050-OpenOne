# -*- coding: utf-8 -*-
"""P4186 D2C Stage A: carrier x exchange-rate dual-factor joint transfer
exam (T-line D2 re-exam, PREREG frozen in P4184).  LOO per entity (n=36):

  A1 dual-factor : per-layer maps M_l^{(-e)} fit on FILL-arm diffs of the
                   other 35 entities (l in [20,39), top-16 subspace ridge
                   rel=1e-2, P4179 convention), composed on own delta_20.
  A2 identity    : delta_hat_39 = delta_34(e) (exchange rate = identity).
  A3 global op   : P4136/P4140 fit_operator (ridge lam=1.0, rank-16 output
                   projection) on train pairs (delta_20 -> delta_39), LOO.
  A4 shuffled    : entity-permuted maps (derangement), applied to delta_20.

Gates (frozen): G-D3a state cos med(A1) >= 0.60 and >= A2+0.15;
G-D3b behavior Pearson >= 0.40 with perm p<0.05 (nperm=20000, seed=4100);
G-D4 med(A3) <= A1-0.20 -> OLD_DOMINATES else COMPARABLE;
G-D5 med(A4) <= A1-0.30 -> CLEAN else DIRTY.
Preflight: P4040 nat endpoint (finite + gap direction), vocab decode
readback, Q0ISA/P4040 frame isomorphism.
Zero GPU: frozen states + frozen logits + lm_head weights.

PREREG: tests/glm5/result/p4184_tline_prereg_freeze/PREREG_D2C_v1.md.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import pearsonr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4186_d2c_stage_a')
P24 = os.path.join(RES, 'p4024_eqsuf')
P40 = os.path.join(RES, 'p4040_usep')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
N_L = 40
L0, L1 = 20, 39                       # maps for l in [20, 39)
K_SUB, RIDGE_REL = 16, 1e-2           # P4179 map convention
RIDGE_LAM, RANK = 1.0, 16             # P4136/P4140 operator convention
EPS = 1.5625e-07
SEED = 4186
PSEED, NPERM = 4100, 20000
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos_u(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb + 1e-12))


def fit_map(X, Y):
    """Top-k-subspace ridge map fit on TRAINING rows only (honest LOO:
    basis from train rows, unlike P4179 eval which used full-X SVD).
    Rank adapts to min(K_SUB, n_train) for smoke subsets."""
    k = min(K_SUB, X.shape[0], X.shape[1])
    vtx = np.linalg.svd(X, full_matrices=False)[2]
    B = vtx[:k].T                                        # (W,k)
    Z, Yb = X @ B, Y @ B
    alpha = RIDGE_REL * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ Yb)
    return B.astype(np.float64), Wl.astype(np.float64)


def apply_map(B, Wl, x):
    return (x @ B) @ Wl @ B.T


def fit_operator(Xs, Ds):
    """P4136/P4140 convention verbatim: dual ridge delta field with
    rank-16 output projection.  O(h) = h + V V^T (Kh (K+lam I)^-1 Ds)."""
    K = Xs @ Xs.T
    A = np.linalg.solve(K + RIDGE_LAM * np.eye(len(Xs)), Ds)     # (n,d)
    _, _, Vt = np.linalg.svd(Ds, full_matrices=False)
    V = Vt[:RANK].T                                              # (d,16)

    def op(h):
        kh = Xs @ h
        d_raw = kh @ A
        return h + V @ (V.T @ d_raw)
    return op


def rmsnorm_jacobian_first_order(hbase, vec, gamma, eps=EPS):
    """P4181 corrected formula (rms^3)."""
    W = hbase.shape[1]
    rms = np.sqrt((hbase ** 2).mean(-1, keepdims=True) + eps)
    hv = (hbase * vec).sum(-1, keepdims=True) / (W * rms ** 3)
    dh = (vec / rms - hbase * hv) * gamma[None, :]
    return dh


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not any(p[i] == i for i in range(n)):
            return p


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: ridge map on synthetic low-rank linear system recovers truth
    # (data regime matches P4179: delta fields strongly low-rank)
    Qr, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    B0 = Qr[:, :8]                               # true 8-dim subspace
    Z0 = rng.standard_normal((40, 8))
    X = Z0 @ B0.T                                # rank-8 inputs
    M = rng.standard_normal((8, 8)) * 0.7
    Y = (Z0 @ M) @ B0.T                          # outputs in span(B0)
    vtx = np.linalg.svd(X, full_matrices=False)[2]
    B = vtx[:8].T
    Z, Yb = X @ B, Y @ B
    alpha = RIDGE_REL * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(8), Z.T @ Yb)
    zt = rng.standard_normal(8)
    xt = zt @ B0.T                               # held-out input in span
    pred_full = apply_map(B, Wl, xt)             # 12-dim (in span(B)=span(B0))
    true_full = (zt @ M) @ B0.T                  # truth, 12-dim
    c = cos_u(pred_full, true_full)
    res['s1_map_cos'] = c
    assert c > 0.999, c
    # s2: rmsnorm jacobian vs finite difference (loose bf16-grade tol)
    h = rng.standard_normal((3, 64)) + 0.5
    v = rng.standard_normal((3, 64))
    gamma = rng.standard_normal(64) + 1.0
    J = rmsnorm_jacobian_first_order(h, v, gamma)
    t = 1e-4

    def nrm(x):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS)
    dh_fd = (nrm(h + t * v) - nrm(h)) / t * gamma[None, :]
    cs = [cos_u(J[i], dh_fd[i]) for i in range(3)]
    res['s2_jac_cos'] = min(cs)
    assert min(cs) > 0.999, cs
    # s3: derangement has no fixed points
    p = derangement(36, rng)
    assert not any(p[i] == i for i in range(36))
    res['s3_derange'] = 'ok'
    # s4: fit_operator recovers linear delta field (n>d regime so the
    # kernel can span the input space; lambda shrinkage ~4% only)
    Xs = rng.standard_normal((25, 15))
    T_true = rng.standard_normal((15, 15)) * 0.5
    Ds = Xs @ T_true - Xs
    op = fit_operator(Xs, Ds)
    xt2 = rng.standard_normal(15)
    d_pred = op(xt2) - xt2
    c2 = cos_u(d_pred, xt2 @ T_true - xt2)
    res['s4_op_cos'] = c2
    assert c2 > 0.95, c2
    log('selftest PASS: ' + json.dumps(res))
    return res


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
        es_full = es
        keep_ix = list(range(len(es)))
    # P4040 row indexing uses the FULL sorted-36 entity order
    row_ix = [es_full.index(e) for e in es]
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
    I, Bst = {}, {}
    for arm in ('FILL', 'Q0'):
        I[arm] = np.stack([st[:, idx[f'{arm}ISA|{e}']] for e in es]
                          ).astype(np.float64)
        Bst[arm] = np.stack([st[:, idx[f'{arm}BASE|{e}']] for e in es]
                            ).astype(np.float64)
    D = {arm: I[arm] - Bst[arm] for arm in I}        # (n, L, W)
    return dict(es=es, e2c=e2c, gold_j=gold_j, cand=cand, D=D, tok=tok,
                keep_ix=keep_ix, row_ix=row_ix, sents24=m24['sentences'])


def preflight(ctx, Lb, row_ix):
    """Endpoint preflight gate (frozen): nat finite + gap direction,
    decode readback, frame isomorphism."""
    es, gold_j, cand = ctx['es'], ctx['gold_j'], ctx['cand']
    n = len(es)
    rows = np.array([row_ix[i] * 7 + gold_j[i] for i in range(n)])
    # decode readback assertion
    dec = [ctx['tok'].decode([cand[j]]).strip() for j in range(7)]
    assert dec == PARENTS, dec
    # nat endpoint: finite + direction (gold dominates other candidates)
    nat = np.array([float(Lb[r, cand[gold_j[i]]]) for i, r in
                    enumerate(rows)])
    oth = np.array([[float(Lb[r, cand[j]]) for j in range(7) if j != g]
                    for r, g in zip(rows, gold_j)])
    gap = nat - np.median(oth, axis=1)
    finite = bool(np.all(np.isfinite(nat)) and np.all(np.isfinite(gap)))
    direction = bool(np.all(gap > 0))
    # frame isomorphism: Q0ISA|e vs P4040 ISA sentence
    frame_ok = all(ctx['sents24'][f'Q0ISA|{e}'].startswith(f'{e}是一种')
                   for e in es)
    ok = bool(finite and direction and frame_ok)
    log(f'preflight: finite={finite} gap_all_pos={direction} '
        f'frame_ok={frame_ok} min_gap={gap.min():.3f} pass={ok}')
    return {'pass': ok, 'finite': finite, 'gap_all_pos': direction,
            'frame_ok': bool(frame_ok), 'min_nat_gap': float(gap.min()),
            'nat_gap': [float(g) for g in gap]}


def run_main():
    t0 = time.time()
    ctx = load_common()
    es, gold_j, cand, D = (ctx['es'], ctx['gold_j'], ctx['cand'], ctx['D'])
    n = len(es)
    row_ix = ctx['row_ix']
    rng = np.random.default_rng(SEED)

    Lb = np.load(os.path.join(P40, 'logits_base.npy'), mmap_mode='r')
    pre = preflight(ctx, Lb, row_ix)

    # ---- fit LOO maps: FILL-arm (main) and Q0-arm (parallel save) -------
    # maps_all[arm][i] = list of (B, Wl) for l in [20,39), fit on other
    # n-1 entities of that arm
    maps_all = {}
    for arm in ('FILL', 'Q0'):
        per_e = []
        for i in range(n):
            m = np.ones(n, dtype=bool)
            m[i] = False
            layer_maps = []
            for l in range(L0, L1):
                layer_maps.append(fit_map(D[arm][m, l, :],
                                          D[arm][m, l + 1, :]))
            per_e.append(layer_maps)
            if i % 6 == 0 or i == n - 1:
                log(f'maps {arm} {i + 1}/{n} elapsed={time.time() - t0:.0f}s')
        maps_all[arm] = per_e

    # ---- arms -----------------------------------------------------------
    d39_true = D['Q0'][:, L1, :]                     # (n,W)
    d20 = D['Q0'][:, L0, :]
    d34 = D['Q0'][:, 34, :]

    # A1 dual-factor chain
    a1 = np.empty((n, D['Q0'].shape[2]))
    for i in range(n):
        x = d20[i].copy()
        for l in range(L0, L1):
            B, Wl = maps_all['FILL'][i][l - L0]
            x = apply_map(B, Wl, x)
        a1[i] = x
    # A2 identity from L34
    a2 = d34.copy()
    # A3 global operator (LOO)
    a3 = np.empty_like(a1)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        Xs = D['Q0'][m, L0, :]
        Ds = D['Q0'][m, L1, :] - Xs
        op = fit_operator(Xs, Ds)
        a3[i] = op(d20[i])
    # A4 shuffled maps (derangement)
    perm = derangement(n, rng)
    a4 = np.empty_like(a1)
    for i in range(n):
        j = perm[i]
        x = d20[i].copy()
        for l in range(L0, L1):
            B, Wl = maps_all['FILL'][j][l - L0]
            x = apply_map(B, Wl, x)
        a4[i] = x

    cos = {k: np.array([cos_u(a[k_i], d39_true[k_i])
                        for k_i in range(n)])
           for k, a in (('A1', a1), ('A2', a2), ('A3', a3), ('A4', a4))}
    med = {k: float(np.median(v)) for k, v in cos.items()}
    log(f'state cos medians: ' +
        ' '.join(f'{k}={v:.4f}' for k, v in med.items()))

    # ---- diagnostics (non-gated; mechanism attribution) -----------------
    # D-x1: Q0-self within-frame chain final cos (parallel-save object)
    dq = np.empty_like(a1)
    for i in range(n):
        x = d20[i].copy()
        for l in range(L0, L1):
            B, Wl = maps_all['Q0'][i][l - L0]
            x = apply_map(B, Wl, x)
        dq[i] = x
    med_q0chain = float(np.median([cos_u(dq[i], d39_true[i])
                                   for i in range(n)]))
    # D-x2: one-step FILL-fit -> Q0 input cos (cross-arm mismatch probe)
    m1 = np.ones(n, dtype=bool)
    m1[0] = False
    B1, W1 = maps_all['FILL'][0][0]
    step1 = [cos_u(apply_map(B1, W1, D['Q0'][i, L0, :]),
                   D['Q0'][i, L0 + 1, :]) for i in range(n)]
    med_step1 = float(np.median(step1))
    # D-x3: cross-arm delta geometry at L20
    xcos20 = [cos_u(D['FILL'][i, L0, :], D['Q0'][i, L0, :])
              for i in range(n)]
    scale20 = float(np.median([np.linalg.norm(D['FILL'][i, L0])
                               / np.linalg.norm(D['Q0'][i, L0])
                               for i in range(n)]))
    log(f'diag: Q0-self chain med={med_q0chain:.4f} '
        f'step1 FILL->Q0 med={med_step1:.4f} '
        f'cross-arm cos L20 med={np.median(xcos20):.4f} '
        f'norm ratio FILL/Q0={scale20:.3f}')

    # ---- behavior readout ------------------------------------------------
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
    assert hbase.shape == (n, 4096), hbase.shape
    rows = np.array([row_ix[i] * 7 + gold_j[i] for i in range(n)])
    truth = np.array([float(np.load(os.path.join(
        P40, 'logits_same_1.0.npy'), mmap_mode='r')[r, cand[g]]
        - Lb[r, cand[g]]) for r, g in zip(rows, gold_j)])
    dh = rmsnorm_jacobian_first_order(hbase, a1, gamma)
    pred_a1 = np.einsum('nd,kd->nk', dh, Wg)[np.arange(n), gold_j]
    log(f'behavior: pred med={np.median(pred_a1):.3f} '
        f'truth med={np.median(truth):.3f}')

    obs = float(pearsonr(pred_a1, truth).statistic)
    prng = np.random.default_rng(PSEED)
    cnt = 0
    for _ in range(NPERM):
        p = prng.permutation(pred_a1)
        if pearsonr(p, truth).statistic >= obs:
            cnt += 1
    pval = (cnt + 1) / (NPERM + 1)
    log(f'G-D3b: pearson={obs:.4f} perm_p={pval:.5f} (nperm={NPERM})')

    # ---- gates -----------------------------------------------------------
    g_d3a = bool(med['A1'] >= 0.60 and med['A1'] >= med['A2'] + 0.15)
    g_d3b = bool(obs >= 0.40 and pval < 0.05)
    g_d4 = bool(med['A3'] <= med['A1'] - 0.20)
    g_d5 = bool(med['A4'] <= med['A1'] - 0.30)
    verdict = (f'D2C_S{int(pre["pass"])}_STATE_'
               f'{"PASS" if g_d3a else "FAIL"}_BEHAV_'
               f'{"PASS" if g_d3b else "FAIL"}_OLD_'
               f'{"DOMINATES" if g_d4 else "COMPARABLE"}_CTRL_'
               f'{"CLEAN" if g_d5 else "DIRTY"}')
    log(f'GATES: D3a={g_d3a} D3b={g_d3b} D4={g_d4} D5={g_d5}')
    log(f'VERDICT: {verdict}')

    # ---- persistence -----------------------------------------------------
    tag = 'smoke' if SMOKE else 'main'
    np.savez_compressed(
        os.path.join(OUT, f'arms_{tag}.npz'),
        cos_A1=cos['A1'], cos_A2=cos['A2'], cos_A3=cos['A3'],
        cos_A4=cos['A4'], pred_a1=pred_a1, truth=truth, perm=perm,
        es=np.array(es, dtype='<U16'))
    np.savez_compressed(os.path.join(OUT, f'dhat39_{tag}.npz'),
                        A1=a1.astype(np.float32), A3=a3.astype(np.float32),
                        A4=a4.astype(np.float32))
    if not SMOKE:
        # parallel save of maps (PREREG: Q0-self within-frame version)
        for arm in ('FILL', 'Q0'):
            Bs = np.stack([np.stack([lm[l][0] for l in range(L1 - L0)])
                           for lm in maps_all[arm]]).astype(np.float32)
            Ws = np.stack([np.stack([lm[l][1] for l in range(L1 - L0)])
                           for lm in maps_all[arm]]).astype(np.float32)
            np.savez(os.path.join(OUT, f'maps_{arm}_loo.npz'),
                     B=Bs, W=Ws)
            log(f'maps {arm} saved: B{Bs.shape} W{Ws.shape}')

    report = {
        'verdict': verdict, 'smoke': SMOKE, 'n': n,
        'preflight': pre,
        'state_cos_median': med,
        'state_cos_per_entity': {k: [float(x) for x in v]
                                 for k, v in cos.items()},
        'behavior': {'pearson': obs, 'perm_p': pval, 'nperm': NPERM,
                     'pred_median': float(np.median(pred_a1)),
                     'truth_median': float(np.median(truth))},
        'gates': {'g_d3a': g_d3a, 'g_d3b': g_d3b, 'g_d4': g_d4,
                  'g_d5': g_d5},
        'diagnostics_nongated': {
            'q0self_chain_cos_med': med_q0chain,
            'fill_step1_to_q0_cos_med': med_step1,
            'cross_arm_delta_cos_L20_med': float(np.median(xcos20)),
            'fill_q0_norm_ratio_L20_med': scale20,
            'q0self_chain_cos': [float(cos_u(dq[i], d39_true[i]))
                                 for i in range(n)]},
        'perm_used': [int(x) for x in perm],
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'done in {report["elapsed_s"]:.0f}s')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SMOKE or '--selftest-only' in sys.argv:
        if '--selftest-only' in sys.argv:
            run_selftest()
        else:
            run_selftest()
            run_main()
    else:
        run_selftest()
        run_main()
