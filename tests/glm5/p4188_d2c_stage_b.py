# -*- coding: utf-8 -*-
"""P4188 D2C Stage B: live injection x prediction reconciliation
(PREREG_D2C_v1 §Stage B, gates G-D6..D9 frozen in P4184).

Per family (POL/TENSE/NUM/CLS, M142 lock frames, glm4-9b):
  capture lock+seen states (last content column persisted) ->
  endpoint precheck (nat >= NAT_GATE, P4165 table) ->
  LOO pair-delta fields (last col) -> per-layer maps l=34..38
  (lock-frame self-fit, per P4186 verdict: frame-internal only) ->
  LOO axis mu^( -e )[34] ->
  arms:
    B1 centroid axis, dose alpha in {0.5,1.0,2.0} * sigma (P4122
       pooled-sd adaptation: sd of index-34 last-col state projections
       onto the family full-mean axis), TRUE single-layer additive
       injection at captured-state index 34 (after block 34), last
       content column, natural propagation 35..39 (P4040 pattern;
       M132 all-layer swap would erase a single-layer comp - registered);
    B2 wrong-family axis (cycle POL->TENSE->NUM->CLS->POL), alpha=1.0;
    B3 matched-norm random x5 (shared per family), alpha=1.0;
    B4 full-swap upper anchor (P4151/P4165 convention, M132 swap,
       donor = seen A-row last-col trajectory, layers 1..39 'last').
  prediction reconciliation (R4b merge point): chain the SAME injected
  vector through the LOO maps -> delta_hat_39 -> final-RMSNorm
  first-order readout (rms^3, P4181) -> predicted delta-gap sign vs
  measured sign at alpha=1.0.

Gates (frozen):
  G-D6 pooled B1 sign agreement >= 0.75 (alpha=1.0);
  G-D7 pooled median |delta-gap| ratio B2/B1(1.0) <= 1/3;
  G-D8 median(|delta-gap|/nat) at alpha=2.0 >= 0.05 AND dose monotonic
       (Spearman(dose, per-family median/nat) >= 0.9);
  G-D9 pooled mean B4 restore (after-base)/nat >= 0.9.

Schedule amendment (registered, no gate change): Stage B was slated for
the 2027-01-09~23 dead-line window first slot; pulled forward to
2026-12-14 on user instruction to continue the queue (GPU <= 3h rule),
after D2C Stage A (P4186) and CARRY preflight (P4187) completed. No
blind-integrity exposure: M142 lockbox opened P4142; all gates
preregistered before any live run.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4132_syn_ladder as M132          # noqa: E402
import p4142_lockbox2_exam as M142       # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4188_d2c_stage_b')
MAT = os.path.join(RES, 'p4142_lockbox2', 'materials_frozen_v1.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')

ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
PAIR_FAM = {'POL': 'TENSE', 'TENSE': 'NUM', 'NUM': 'CLS', 'CLS': 'POL'}
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
DOSES = [0.5, 1.0, 2.0]
N_RAND = 5
LAYERS = 40
INJ_IX = 34                    # comp written at captured-state index 34
K_SUB, RIDGE_REL = 16, 1e-2    # P4179 map convention (rank adapts)
EPS = 1.5625e-07
SEED = 4188
CHUNK = 40

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def fit_map(X, Y):
    k = min(K_SUB, X.shape[0], X.shape[1])
    vtx = np.linalg.svd(X, full_matrices=False)[2]
    B = vtx[:k].T
    Z, Yb = X @ B, Y @ B
    alpha = RIDGE_REL * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ Yb)
    return B.astype(np.float64), Wl.astype(np.float64)


def apply_map(B, Wl, x):
    return (x @ B) @ Wl @ B.T


def unit(x):
    return x / (np.linalg.norm(x) + 1e-12)


def rmsnorm_jacobian_first_order(hbase, vec, gamma, eps=EPS):
    W = hbase.shape[1]
    rms = np.sqrt((hbase ** 2).mean(-1, keepdims=True) + eps)
    hv = (hbase * vec).sum(-1, keepdims=True) / (W * rms ** 3)
    return (vec / rms - hbase * hv) * gamma[None, :]


def probe_ids(fam, tok):
    out = {}
    for side in ('A', 'B'):
        ids = [tok.encode(w, add_special_tokens=False)[0]
               for w in fam[side]
               if len(tok.encode(w, add_special_tokens=False)) == 1]
        assert len(ids) >= 1, f'{side} no probes'
        out[side] = ids
    return out


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: synthetic low-rank map chain recovers truth in-span
    Qr, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    B0 = Qr[:, :6]
    Z0 = rng.standard_normal((12, 6))
    M = rng.standard_normal((6, 6)) * 0.5
    X, Y = Z0 @ B0.T, (Z0 @ M) @ B0.T
    B, Wl = fit_map(X, Y)
    zt = rng.standard_normal(6)
    p = apply_map(B, Wl, zt @ B0.T)
    tv = (zt @ M) @ B0.T
    c = float(p @ tv / (np.linalg.norm(p) * np.linalg.norm(tv) + 1e-12))
    res['s1_chain_cos'] = c
    assert c > 0.99, c
    # s2: jacobian numeric check (rms^3 formula)
    h = rng.standard_normal((2, 64)) + 0.5
    v = rng.standard_normal((2, 64))
    gamma = rng.standard_normal(64) + 1.0
    J = rmsnorm_jacobian_first_order(h, v, gamma)
    tt = 1e-4

    def nrm(x):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS)
    dh = (nrm(h + tt * v) - nrm(h)) / tt * gamma[None, :]
    cs = [float(J[i] @ dh[i] / (np.linalg.norm(J[i])
                               * np.linalg.norm(dh[i]) + 1e-12))
          for i in range(2)]
    assert min(cs) > 0.999, cs
    res['s2_jac'] = 'ok'
    # s3: sign agreement helper
    a = np.array([1.0, -1.0, 2.0])
    b = np.array([0.5, -0.1, -3.0])
    assert float(np.mean(np.sign(a) == np.sign(b))) == 2 / 3
    res['s3_sign'] = 'ok'
    log('selftest PASS: ' + json.dumps(res))
    return res


def inject_forward(model, texts, comp34):
    """True single-layer additive injection: blocks 0..INJ_IX natural,
    add comp34 (n, W) at last content column AFTER block INJ_IX (=
    captured-state index INJ_IX), blocks INJ_IX+1.. natural; logits at
    last position (final norm -> lm_head).  Zero comp = natural forward
    through the identical code path (base readout)."""
    import torch as t
    tok = model.tok
    nn = len(texts)
    ids_list = [tok.encode(s, add_special_tokens=False) for s in texts]
    ids, vb, pos, mask, width = M132._build_batch_w(
        ids_list, tok.pad_token_id, 'cuda', M132.FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    ar = t.arange(nn, device='cuda')
    vadd = t.from_numpy(np.ascontiguousarray(
        comp34.astype(np.float32))).cuda()
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(LAYERS):
            with model.block(b) as layer:
                q, k, vv = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, vv, mask)
                z = z.reshape(nn, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
            if b == INJ_IX:
                xb[ar, lp] += vadd.to(xb.dtype)
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy()


def capture_lastcol(model, texts, suf_len):
    """Captured states, last content column only: (n, L, W) float32."""
    outs = []
    for s in range(0, len(texts), CHUNK):
        _, st = M132._fwd_capture(model, texts[s:s + CHUNK], suf_len)
        outs.append(st[:, :, -1, :])
        log(f'  capture {min(s + CHUNK, len(texts))}/{len(texts)}')
    return np.concatenate(outs, 0).astype(np.float32)


def run_family(model, fams, tok, f, gamma, Wg_full, rng):
    fam = fams[f]
    suf = fam['suf_len']
    pid = probe_ids(fam, tok)
    aid, bid = pid['A'], pid['B']
    nA, nB = len(aid), len(bid)
    n_r_full = len(fam['lock']) // 2
    n_r = min(n_r_full, 8) if SMOKE else n_r_full
    n_s_full = len(fam['seen']) // 2
    n_s = min(n_s_full, 8) if SMOKE else n_s_full
    lock_texts = fam['lock'][:2 * n_r]
    seen_texts = fam['seen'][:2 * n_s]

    log(f'{f}: capture lock {2 * n_r} rows')
    st_lock = capture_lastcol(model, lock_texts, suf)     # (2n_r,L,W)
    log(f'{f}: capture seen {2 * n_s} rows')
    st_seen = capture_lastcol(model, seen_texts, suf)

    base_lg = inject_forward(model, lock_texts,
                             np.zeros((2 * n_r, st_lock.shape[2])))
    g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
    nat = float(g[0::2].mean() - g[1::2].mean())
    g_base_b = g[1::2].copy()
    g_rec_base = float(g[1::2].mean())
    ok = nat >= NAT_GATE[f]
    log(f'{f} precheck nat={nat:.3f} gate={NAT_GATE[f]} pass={ok}')
    if not ok:
        return {'aborted': True, 'reason': 'nat gate', 'nat': nat}

    dL = st_lock[0::2] - st_lock[1::2]                     # (n_r,L,W)
    maps_e, axis_e = [], []
    for i in range(n_r):
        m = np.ones(n_r, dtype=bool)
        m[i] = False
        lms = [fit_map(dL[m, l, :], dL[m, l + 1, :])
               for l in range(INJ_IX, LAYERS - 1)]
        maps_e.append(lms)
        axis_e.append(unit(dL[m, INJ_IX, :].mean(0)))
    mu_full = unit(dL[:, INJ_IX, :].mean(0))
    sigma = float((st_lock[:, INJ_IX, :] @ mu_full).std())
    log(f'{f} sigma={sigma:.4f}')

    texts_b = [lock_texts[r] for r in range(1, 2 * n_r, 2)]

    def run_arm(vecs):
        lgs = []
        for s in range(0, n_r, CHUNK):
            lgs.append(inject_forward(model, texts_b[s:s + CHUNK],
                                      vecs[s:s + CHUNK]))
        lg = np.concatenate(lgs, 0)
        return lg[:, aid].mean(1) - lg[:, bid].mean(1)

    arms, dgap = {}, {}
    for a in DOSES:
        vecs = np.stack([a * sigma * axis_e[i] for i in range(n_r)])
        arms[f'B1_a{a}'] = run_arm(vecs)
        dgap[f'B1_a{a}'] = arms[f'B1_a{a}'] - g_base_b
        log(f'{f} B1 a={a}: med dgap={np.median(dgap[f"B1_a{a}"]):+.4f}')
    pf = PAIR_FAM[f]
    st_pf = capture_lastcol(model, fams[pf]['lock'], fams[pf]['suf_len'])
    npf = st_pf.shape[0] // 2
    d_pf = st_pf[0::2] - st_pf[1::2]
    axis_pf = unit(d_pf[:, INJ_IX, :].mean(0))
    vecs = np.stack([sigma * axis_pf for _ in range(n_r)])
    arms['B2'] = run_arm(vecs)
    dgap['B2'] = arms['B2'] - g_base_b
    log(f'{f} B2 ({pf} axis): med dgap={np.median(dgap["B2"]):+.4f}')
    rand_meds = []
    for r_i in range(N_RAND):
        rv = unit(rng.standard_normal(st_lock.shape[2])) * sigma
        vecs = np.repeat(rv[None], n_r, axis=0)
        arms[f'B3_r{r_i}'] = run_arm(vecs)
        rand_meds.append(float(np.median(arms[f'B3_r{r_i}'] - g_base_b)))
    dgap['B3_rand_med'] = float(np.median(rand_meds))
    log(f'{f} B3 rand med dgap={dgap["B3_rand_med"]:+.4f}')
    # B4 full-swap anchor (P4151/P4165 convention, M132 swap 'last')
    don_lc = np.stack([st_seen[2 * (i % n_s)]
                       for i in range(n_r)])[:, :, None, :]
    lgs = []
    for s in range(0, n_r, CHUNK):
        lgs.append(M132._fwd_swap(model, texts_b[s:s + CHUNK],
                                  np.ascontiguousarray(don_lc[s:s + CHUNK]),
                                  set(range(1, LAYERS)), suf, 'last'))
    lg4 = np.concatenate(lgs, 0)
    g4 = lg4[:, aid].mean(1) - lg4[:, bid].mean(1)
    rec4 = (g4 - g_rec_base) / (nat + 1e-12)
    log(f'{f} B4 full: mean rec={np.mean(rec4):+.4f}')

    # ---- prediction reconciliation (alpha=1.0) ---------------------------
    Wg = np.stack([Wg_full[w] for w in aid + bid])         # (nA+nB, V)
    hbase = st_lock[1::2, LAYERS - 1, :].astype(np.float64)
    pred_dgap = []
    for i in range(n_r):
        x = (sigma * axis_e[i]).astype(np.float64)
        for l in range(INJ_IX, LAYERS - 1):
            B, Wl = maps_e[i][l - INJ_IX]
            x = apply_map(B, Wl, x)
        dh = rmsnorm_jacobian_first_order(hbase[i:i + 1], x[None],
                                          gamma)[0]
        dl = dh @ Wg.T
        pred_dgap.append(float(dl[:nA].mean() - dl[nA:].mean()))
    pred_dgap = np.array(pred_dgap)
    meas = dgap['B1_a1.0']
    agree = float(np.mean(np.sign(pred_dgap) == np.sign(meas)))
    mag_r = (float(spearmanr(np.abs(pred_dgap), np.abs(meas)).statistic)
             if n_r >= 3 else float('nan'))
    log(f'{f} reconciliation: sign agree={agree:.3f} '
        f'mag spearman={mag_r:.3f}')

    return {'nat': nat, 'sigma': sigma, 'n_r': n_r,
            'dgap': {k: ([float(x) for x in v] if isinstance(v, np.ndarray)
                         else v) for k, v in dgap.items()},
            'rec4_mean': float(np.mean(rec4)),
            'rec4_per_entity': [float(x) for x in rec4],
            'pred_dgap': [float(x) for x in pred_dgap],
            'sign_agree': agree, 'mag_spearman': mag_r,
            '_st_lock': st_lock, '_st_seen': st_seen}


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as fh:
        gamma = fh.get_tensor(
            'model.norm.weight').float().numpy().astype(np.float64)
        Wg_full = fh.get_tensor(
            'lm_head.weight').float().numpy().astype(np.float64)

    rng = np.random.default_rng(SEED)
    report = {'phase': 4188, 'model': 'glm', 'smoke': SMOKE,
              'schedule_amendment': 'pulled forward from 2027-01-09~23 '
              'window on user instruction; gates unchanged',
              'families': {}, 'gates': {}}
    all_agree, all_ratio, all_disp, all_rec = [], [], [], []
    dose_fam = {a: [] for a in DOSES}
    fam_res = {}
    for f in ORDER:
        fr = run_family(model, fams, tok, f, gamma, Wg_full, rng)
        if fr.get('aborted'):
            report['families'][f] = fr
            continue
        b1m = np.median(np.abs(np.array(fr['dgap']['B1_a1.0'])))
        b2m = np.median(np.abs(np.array(fr['dgap']['B2'])))
        fr['b2_over_b1'] = float(b2m / max(b1m, 1e-9))
        d2 = np.abs(np.array(fr['dgap']['B1_a2.0'])) / fr['nat']
        fr['disp_med_a2'] = float(np.median(d2))
        for a in DOSES:
            dose_fam[a].append(float(np.median(
                np.array(fr['dgap'][f'B1_a{a}']))) / fr['nat'])
        all_agree.extend([1.0 if np.sign(fr['pred_dgap'][i])
                          == np.sign(fr['dgap']['B1_a1.0'][i]) else 0.0
                          for i in range(fr['n_r'])])
        all_ratio.append(fr['b2_over_b1'])
        all_disp.extend([float(x) for x in d2])
        all_rec.append(fr['rec4_mean'])
        st_lock = fr.pop('_st_lock')
        fr.pop('_st_seen', None)
        fam_res[f] = fr
        report['families'][f] = fr
        np.savez_compressed(
            os.path.join(OUT, f'states_{f}_{"smoke" if SMOKE else "main"}.npz'),
            lock_lastcol=st_lock.astype(np.float32))
        log(f'{f} done: agree={fr["sign_agree"]:.3f} '
            f'b2/b1={fr["b2_over_b1"]:.3f} rec4={fr["rec4_mean"]:+.3f}')

    g_d6 = bool(np.mean(all_agree) >= 0.75)
    g_d7 = bool(np.median(all_ratio) <= 1.0 / 3.0)
    disp_med = float(np.median(all_disp))
    sp = spearmanr(DOSES, [np.median(dose_fam[a]) for a in DOSES])
    g_d8 = bool(disp_med >= 0.05 and sp.statistic >= 0.9)
    g_d9 = bool(np.mean(all_rec) >= 0.9)
    verdict = (f'D2C_LIVE_PRED_{"PASS" if g_d6 else "FAIL"}_SPEC_'
               f'{"PASS" if g_d7 else "FAIL"}_STEER_'
               f'{"PASS" if g_d8 else "FAIL"}_ANCHOR_'
               f'{"PASS" if g_d9 else "FAIL"}')
    report['gates'] = {
        'g_d6_sign_agree_pooled': float(np.mean(all_agree)),
        'g_d7_median_ratio': float(np.median(all_ratio)),
        'g_d8_disp_med': disp_med,
        'g_d8_dose_spearman': float(sp.statistic),
        'g_d9_rec_pooled_mean': float(np.mean(all_rec)),
        'dose_fam_meds': {str(a): [float(x) for x in dose_fam[a]]
                          for a in DOSES},
        'g_d6': g_d6, 'g_d7': g_d7, 'g_d8': g_d8, 'g_d9': g_d9}
    report['verdict'] = verdict
    log(f'GATES: D6={g_d6} D7={g_d7} D8={g_d8} D9={g_d9}')
    log(f'VERDICT: {verdict}')

    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    log(f'done in {time.time() - t0:.0f}s')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_selftest()
    run_main()
