# -*- coding: utf-8 -*-
"""P4085 gemma de-axis gain mechanism (P4077 follow-up).

Why does removing the drift-axis component IMPROVE cloze margin?
G-G1 geometry (axis vs classword subspace), G-G2 component harm
(uc vs margin), G-G4 regression (delta-h toward true classword).
Reuses the frozen P4077 pipeline (engine, cloze, margins, axis).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch  # noqa: E402
import p4077_gemmascale as P77  # noqa: E402  frozen P4077 pipeline

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4085_gmech'
SEED = 4085
N_PERM = 2000
DOSE = 0.4
A0_ANCHOR = -1.8731522493892245  # P4077 frozen A0 margin mean


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def spearman_perm(x, y, n_perm=N_PERM, seed=SEED):
    """Spearman rho + permutation p (two-sided)."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    rho = float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry)
                             + 1e-12))
    rng = np.random.default_rng(seed)
    n = len(x)
    cnt = 0
    for _ in range(n_perm):
        r2 = ry[rng.permutation(n)]
        r2 = r2 - r2.mean()
        v = float((rx @ r2) / (np.linalg.norm(rx) * np.linalg.norm(r2)
                               + 1e-12))
        if abs(v) >= abs(rho) - 1e-12:
            cnt += 1
    p = (cnt + 1) / (n_perm + 1)
    return rho, p


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap1: subspace projection energy
    Q, _ = np.linalg.qr(rng.standard_normal((16, 4)))
    u = rng.standard_normal(16)
    e = float(np.linalg.norm(Q.T @ u) ** 2 / np.linalg.norm(u) ** 2)
    u_in = Q @ rng.standard_normal(4)
    e_in = float(np.linalg.norm(Q.T @ u_in) ** 2
                 / np.linalg.norm(u_in) ** 2)
    assert abs(e_in - 1.0) < 1e-9, f'trap1 in-subspace {e_in}'
    assert 0 <= e <= 1.0001, f'trap1 generic {e}'
    log('trap1 projection energy PASS')
    # trap2: spearman permutation on monotone synthetic
    x = np.arange(50, dtype=np.float64)
    y = x + rng.standard_normal(50) * 0.1
    rho, p = spearman_perm(x, y)
    assert rho > 0.99 and p < 0.01, f'trap2 rho={rho} p={p}'
    y2 = rng.standard_normal(50)
    rho2, p2 = spearman_perm(x, y2)
    assert p2 > 0.05, f'trap2 null p={p2}'
    log(f'trap2 spearman PASS (signal rho={rho:.3f} p={p}; '
        f'null p={p2:.3f})')
    # trap-A: axis determinism via P4065 pipeline
    from p4065_driftsem import load_inputs, compute_axes
    D = load_inputs()
    a1, _ = compute_axes(D)
    a2, _ = compute_axes(D)
    L = 31
    assert np.allclose(a1[L], a2[L], atol=1e-10), 'trap-A axis drift'
    u31 = np.asarray(a1[L], dtype=np.float64)
    assert abs(np.linalg.norm(u31) - 1) < 1e-6, \
        f'trap-A unit {np.linalg.norm(u31)}'
    log('trap-A axis determinism PASS')
    log('selftest ALL PASS')


def build():
    """Returns (model, prompts_meta, es_rows, u31, classword dirs)."""
    from p4065_driftsem import load_inputs, compute_axes
    D = load_inputs()
    axes, _ = compute_axes(D)
    u31 = np.asarray(axes[31], dtype=np.float64)
    model = P77.load_engine()
    prompts_meta, es_rows = P77.build_prompts(model)
    # gemma classword directions, norm-weighted to match the real
    # readout path (logits = decoder.norm(h) @ lm_head)
    import torch
    with torch.no_grad():
        Wu = model.model.lm_head.weight.detach().float().cpu().numpy()
        w = model.decoder.norm.weight.detach().float().cpu().numpy()
    tok = model.tok
    cids = [tok.encode(g, add_special_tokens=False)[0]
            for g in P77.PARENTS]
    assert len(set(cids)) == 7
    assert max(cids) < Wu.shape[0], 'token id out of vocab'
    Wc = Wu[np.asarray(cids)] * w[None, :]
    return model, prompts_meta, es_rows, u31, Wc, cids


def run_arm_states(model, prompts_meta, mode, dirv, dose, inj_l):
    """P4077.run_arm variant: also captures injection-position h (post
    injection at inj_l) and final-layer readout-position state."""
    import torch
    t = model.t
    N_LAYERS = 34
    out_lg, out_rho, out_hinj, out_hfin = [], [], [], []
    inject = (mode != 'none' and dose is not None and dose > 0)
    with t.no_grad():
        for st in range(0, len(prompts_meta), P77BATCH):
            chunk = prompts_meta[st:st + P77BATCH]
            ids_list = [pm['ids'] for pm in chunk]
            ids, vb, pos, mask, width = build_batch(
                ids_list, model.tok.pad_token_id, 'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            ro_t = t.from_numpy(cols).to(ids.device)
            idx_t = t.arange(nn, device=ids.device)
            xb, ang = P77.forward_to(model, ids, pos, mask, width, inj_l)
            if inject:
                h = xb[idx_t, ro_t].float()
                n0 = h.norm(dim=1)
                ut = t.from_numpy(np.ascontiguousarray(
                    np.asarray(dirv, dtype=np.float32))).to(h.device)
                uc = h @ ut
                h2 = h - dose * uc[:, None] * ut[None, :]
                rho = (h2.norm(dim=1) / n0).cpu().numpy()
                assert bool(t.isfinite(h2).all())
                xb[idx_t, ro_t] = h2.to(xb.dtype)
                out_hinj.append(h2.cpu().numpy().astype(np.float32))
            else:
                rho = np.ones(nn)
                out_hinj.append(
                    xb[idx_t, ro_t].float().cpu().numpy()
                    .astype(np.float32))
            # tail with final-state capture
            for b in range(inj_l, N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    h = layer.pre_feedforward_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_hfin.append(hf.cpu().numpy().astype(np.float32))
            out_rho.append(rho)
            log(f'packet {len(out_lg)} n={nn} L{inj_l} {mode} a={dose}')
    return (np.concatenate(out_lg), np.concatenate(out_rho),
            np.concatenate(out_hinj), np.concatenate(out_hfin))


P77BATCH = 72


def run_main():
    t0 = time.time()
    log('main begin (gemma-3-4b light GPU)')
    model, prompts_meta, es_rows, u31, Wc, cids = build()
    log(f'prompts={len(prompts_meta)}')
    L0, rho0, hinj0, hfin0 = run_arm_states(
        model, prompts_meta, 'none', None, 0.0, 31)
    mb = P77.cloze_margins(L0, es_rows, None)
    a0_mean = float(np.mean(mb))
    log(f'A0 margin mean={a0_mean:.10f}')
    assert abs(a0_mean - A0_ANCHOR) < 1e-4, \
        f'trap3 anchor {a0_mean} vs {A0_ANCHOR}'
    log('trap3 P4077 A0 anchor PASS')
    LA, rhoA, hinjA, hfinA = run_arm_states(
        model, prompts_meta, 'axis', u31, DOSE, 31)
    ma = P77.cloze_margins(LA, es_rows, None)
    dm = ma - mb
    log(f'AX margin mean={float(np.mean(ma)):.4f} '
        f'dm mean={np.mean(dm):+.4f}')

    # G-G1: axis vs classword subspace
    rng = np.random.default_rng(SEED)
    Q, _ = np.linalg.qr(Wc.T.astype(np.float64))
    e_u = float(np.linalg.norm(Q.T @ u31) ** 2)
    es_null = np.empty(N_PERM)
    for k in range(N_PERM):
        v = rng.standard_normal(len(u31))
        v /= np.linalg.norm(v)
        es_null[k] = np.linalg.norm(Q.T @ v) ** 2
    z_g1 = (e_u - es_null.mean()) / (es_null.std() + 1e-12)
    g1 = bool(z_g1 >= 2.0)
    log(f'G-G1 e_u={e_u:.5f} null={es_null.mean():.5f}'
        f'+-{es_null.std():.5f} z={z_g1:.2f} -> {g1}')

    # G-G2: uc harm (per-entity mean axis component vs entity margin)
    uc0 = hinj0.astype(np.float64) @ u31
    uc_ent = np.array([float(uc0[r['rows']].mean()) for r in es_rows])
    rho_g2, p_g2 = spearman_perm(uc_ent, mb)
    g2 = bool(rho_g2 < 0 and p_g2 < 0.01)
    log(f'G-G2 spearman(uc_ent, margin)={rho_g2:.4f} p={p_g2:.4f} -> {g2}')

    # G-G4: regression toward true classword
    dh = hfinA.astype(np.float64) - hfin0.astype(np.float64)
    proj_true = np.empty(len(dh))
    for i, r in enumerate(es_rows):
        ci = P77.PARENTS.index(r['g_true'])
        row = Wc[ci].astype(np.float64)
        row = row / np.linalg.norm(row)
        proj_true[r['rows']] = dh[r['rows']] @ row
    agree = float(np.mean(proj_true > 0))
    from scipy import stats as _st
    p_binom = float(_st.binomtest(int((proj_true > 0).sum()),
                                  len(proj_true), 0.5).pvalue)
    rn, pn = spearman_perm(
        np.array([float(np.linalg.norm(dh[r['rows']], axis=1).mean())
                  for r in es_rows]), dm)
    g4a = bool(agree >= 0.6 and p_binom < 0.01)
    g4b = bool(rn > 0 and pn < 0.01)
    g4 = g4a and g4b
    log(f'G-G4a agree={agree:.3f} p_binom={p_binom:.2e} -> {g4a}')
    log(f'G-G4b spearman(||dh||, dm)={rn:.4f} p={pn:.4f} -> {g4b}')

    if g1 and g2:
        verdict = 'DRIFT_PUSHES_OFF_CLASSWORD'
    elif g4:
        verdict = 'REGRESSION_GAIN'
    elif g4a or g4b or g2:
        verdict = 'NONLINEAR_INDIRECT'
    else:
        verdict = 'NO_LINEAR_MECHANISM'
    log(f'VERDICT: {verdict} elapsed={time.time() - t0:.0f}s')
    rep = {'meta': {'phase': 4085, 'n': len(prompts_meta), 'dose': DOSE,
                    'inj_l': 31, 'a0_mean': a0_mean, 'ax_mean':
                    float(np.mean(ma))},
           'gg1': {'e_u': e_u, 'z': z_g1, 'gate': g1},
           'gg2': {'rho': rho_g2, 'p': p_g2, 'gate': g2},
           'gg4': {'agree': agree, 'p_binom': p_binom, 'gate_a': g4a,
                   'rho_norm': rn, 'p_norm': pn, 'gate_b': g4b,
                   'gate': g4},
           'dm': dm.tolist(), 'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    (run_selftest if a.stage == 'selftest' else run_main)()
