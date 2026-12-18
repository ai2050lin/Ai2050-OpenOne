# -*- coding: utf-8 -*-
"""P4278 PC0 carrier GPU causal confirmation.

P4277 found the Vpr1-removal clothing residual (+4.98) is carried at
readout level by PC0 (top PC of the propagated residual d_res; removal
of PC0 from the final state cuts it to -0.76). This phase tests
CAUSALITY on GPU: apply the removal at the L33 ENTRY (h - (h@v)v) and
let the last layer propagate to the final state.

Arms (5): A0 | remVpr1 (L31, reproduction anchor) | pc0rm (L33 only) |
remVpr1_pc0rm | remVpr1_randrm (seed-4278 rand control).

Frozen blind predictions (readout-level, P4277 machine):
  P1 dm(remVpr1_pc0rm) clothing = -11.445  (Delta = -5.74 vs remVpr1)
  P2 rand Delta_clothing = +0.09
  P3 dm(pc0rm alone) clothing = -0.909 (registered; jiad -13.621 noted)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4278_pcarrier')
P4275D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
P4277D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4277_residual')
SEED = 4278
N_LAYERS = 34
A0_1215 = -1.8955500721931458
FAMS = ['家电', '乐器', '服装']
REM_FROZEN = {'家电': 5.530, '乐器': 0.079, '服装': -5.704}
P1_DELTA_CL = -5.74
CAUSAL_WIN = (-8.0, -3.5)
RAND_TOL = 2.0


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def load_dirs(dim):
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    dirs = {}
    for k in range(6):
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    return dirs


# ------------------------------------------------- GPU dual-intervention

def forward_dual(model, prompts_meta, inter_list):
    """inter_list = [(layer, vec, dose), ...] applied at layer ENTRY of
    the readout column; P4269/P4275 operator h -= dose*(h@v)v verbatim.
    Returns (logits, final_h)."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    import p4077_gemmascale as P77
    out_lg, out_hf = [], []
    n = len(prompts_meta)
    with torch.no_grad():
        for st_ in range(0, n, 72):
            chunk = prompts_meta[st_:st_ + 72]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            ro_t = torch.from_numpy(cols).to(ids.device)
            idx_t = torch.arange(nn, device=ids.device)
            first_l = min((l for l, _, _ in inter_list), default=0)
            xb, ang = P77.forward_to(model, ids, pos, mask, width,
                                     first_l)
            h = xb[idx_t, ro_t].float()
            done = []
            for b in range(first_l, N_LAYERS):
                if b == first_l:
                    for l, v, dose in inter_list:
                        if l == first_l and dose != 0.0:
                            vt = torch.from_numpy(np.ascontiguousarray(
                                v.astype(np.float32))).cuda()
                            h = h - dose * ((h @ vt)[:, None] * vt[None, :])
                            assert bool(torch.isfinite(h).all())
                            done.append(l)
                xb = xb.clone()
                xb[idx_t, ro_t] = h.to(xb.dtype)
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    hh = model.mlp_hidden(
                        layer, layer.pre_feedforward_layernorm(pp))
                    xb = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
                if (b + 1) < N_LAYERS:
                    h = xb[idx_t, ro_t].float()
                    for l, v, dose in inter_list:
                        if l == b + 1 and l not in done:
                            vt = torch.from_numpy(np.ascontiguousarray(
                                v.astype(np.float32))).cuda()
                            h = h - dose * ((h @ vt)[:, None] * vt[None, :])
                            assert bool(torch.isfinite(h).all())
                            done.append(l)
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_hf.append(hf.detach().cpu().numpy().astype(np.float32))
            log(f'packet rows={st_ + nn}/{n} inter={inter_list}')
    return (np.concatenate(out_lg), np.concatenate(out_hf))


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    import p4271_signature as P71
    import p4266_reset as P66
    import p4077_gemmascale as P77
    rng = np.random.default_rng(SEED)
    # trap-A: dual-intervention arithmetic
    d = 24
    h = rng.standard_normal((5, d))
    v1 = rng.standard_normal(d)
    v1 /= np.linalg.norm(v1)
    v2 = rng.standard_normal(d)
    v2 /= np.linalg.norm(v2)
    h1 = h - 1.0 * (h @ v1)[:, None] * v1[None, :]
    h2 = h1 - 1.0 * (h1 @ v2)[:, None] * v2[None, :]
    assert np.abs(h2 @ v2).max() < 1e-10, 'trap-A second removal'
    assert np.abs((h2 - h1) + (h1 @ v2)[:, None] * v2[None, :]).max() < 1e-12
    log('trap-A dual removal arithmetic PASS')
    # trap-B: PC0 reproducibility from frozen states
    Z = dict(np.load(os.path.join(P4275D, 'states_final.npz')).items())
    hf0 = Z['hfA0'].astype(np.float64)
    h31 = np.load(os.path.join(P66.RES, 'captures_A0.npz'))[
        'h31'].astype(np.float64)
    dirs = load_dirs(hf0.shape[1])
    u1 = dirs['Vpr1']
    c = h31 @ u1
    sig = -c[:, None] * u1[None, :]
    dt = Z['rem_Vpr1_d1p0'].astype(np.float64)
    d_res = (dt - hf0) - sig
    Xc = d_res - d_res.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    pc0 = Vt[0] / np.linalg.norm(Vt[0])
    pc0_f = np.load(os.path.join(P4277D, 'pc0.npy'))
    cosv = float(abs(pc0 @ pc0_f))
    assert cosv > 0.999999, f'trap-B PC0 mismatch cos={cosv}'
    log(f'trap-B PC0 reproducibility PASS (cos={cosv:.9f})')
    # trap-C: P4277 dev'(PC0) reproduction (frozen report cross-check)
    _, e2g, es = P77.cloze_rows()
    W7, norm_w, eps, _cids = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(es, e2g)
    fam = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    m_bg = P71.margins_from_h((hf0 + sig)[rows], W7, norm_w, eps, gcol)
    dt2 = dt - (dt @ pc0)[:, None] * pc0[None, :]
    m2 = P71.margins_from_h(dt2[rows], W7, norm_w, eps, gcol)
    devp_cl = float((m2 - m_bg)[fam['服装']].mean())
    rep = json.load(open(os.path.join(P4277D, 'report_main.json'),
                         encoding='utf-8'))
    ref = rep['dev_prime']['PC0']
    assert abs(devp_cl - ref) < 1e-9, \
        f'trap-C dev-prime {devp_cl} vs {ref}'
    log(f'trap-C P4277 dev\'(PC0) reproduction PASS ({devp_cl:+.4f})')
    # trap-D: rand determinism
    r1 = np.random.default_rng(SEED).standard_normal(hf0.shape[1])
    r2 = np.random.default_rng(SEED).standard_normal(hf0.shape[1])
    assert np.abs(r1 - r2).max() == 0, 'trap-D rand determinism'
    np.save(os.path.join(RES, 'rand4278.npy'),
            (r1 / np.linalg.norm(r1)).astype(np.float32))
    log('trap-D rand vector deterministic + saved PASS')
    # trap-E: gate window sanity
    assert CAUSAL_WIN[0] < P1_DELTA_CL < CAUSAL_WIN[1], \
        'trap-E prediction outside own window'
    log('trap-E gate window contains prediction PASS')
    log('selftest ALL PASS')


# ---------------------------------------------------------------- main

def run_main(stage_check=False):
    import torch
    from kv_bf_gemma3 import Engine
    import p4269_gainscan as P69
    import p4266_reset as P66
    t0 = time.time()
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    dirs = load_dirs(2560)
    u1 = dirs['Vpr1']
    pc0 = np.load(os.path.join(P4277D, 'pc0.npy')).astype(np.float64)
    vr = np.load(os.path.join(RES, 'rand4278.npy')).astype(np.float64)

    L0, _ = forward_dual(model, pm, [])
    m0, ents = P69.margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_1215)
    log(f'anchor: a0={a0:.10f} dev_vs_1215={dev:.2e}')
    if dev >= 1e-4:
        log('ANCHOR_EVENT -> abort, raw saved only')
        json.dump({'meta': {'phase': SEED}, 'a0': a0, 'dev': dev,
                   'verdict': 'ANCHOR_EVENT'},
                  open(os.path.join(RES, 'report_main.json'), 'w',
                       encoding='utf-8'))
        model.close()
        return

    fam_mask = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}
    arms = {
        'remVpr1': [(31, u1, 1.0)],
        'pc0rm': [(33, pc0, 1.0)],
        'remVpr1_pc0rm': [(31, u1, 1.0), (33, pc0, 1.0)],
        'remVpr1_randrm': [(31, u1, 1.0), (33, vr, 1.0)],
    }
    results = {'ents': ents, 'a0': a0, 'dev_vs_1215': dev, 'arms': {}}
    for an, il in arms.items():
        La, _ = forward_dual(model, pm, il)
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        dm = ma - m0
        results['arms'][an] = {
            'dm': dm.tolist(),
            **{f'{g}': float(dm[fam_mask[g]].mean()) for g in FAMS}}
        log(f'{an}: ' + ' '.join(
            f'{g}={results["arms"][an][g]:+.4f}' for g in FAMS))
    model.close()

    json.dump({'meta': {'phase': SEED}, 'results': results},
              open(os.path.join(RES, 'report_raw.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates
    rep_rem = results['arms']['remVpr1']
    anchor_rem = max(abs(rep_rem[g] - REM_FROZEN[g]) for g in FAMS)
    g_anchor = bool(dev < 1e-4 and anchor_rem <= 0.15)
    dcl = results['arms']['remVpr1_pc0rm']['服装'] - rep_rem['服装']
    g_causal = bool(CAUSAL_WIN[0] <= dcl <= CAUSAL_WIN[1])
    drand = results['arms']['remVpr1_randrm']['服装'] - rep_rem['服装']
    djj_rand = abs(results['arms']['remVpr1_randrm']['家电'] -
                   rep_rem['家电'])
    djj_pc0 = abs(results['arms']['remVpr1_pc0rm']['家电'] -
                  rep_rem['家电'])
    g_rand = bool(abs(drand) <= RAND_TOL and
                  djj_rand < 0.5 * djj_pc0)
    log(f'gates: anchor_rem_dev={anchor_rem:.4f} '
        f'delta_cl_pc0={dcl:+.3f} (win {CAUSAL_WIN}) '
        f'delta_cl_rand={drand:+.3f} djj_rand={djj_rand:.3f} '
        f'djj_pc0={djj_pc0:.3f}')
    gates = {'G_ANCHOR': g_anchor, 'G_CAUSAL': g_causal,
             'G_RAND': g_rand}
    if not g_anchor:
        verdict = 'ANCHOR_EVENT'
    elif not g_rand:
        verdict = 'PC0_CARRIER_CONFOUNDED'
    elif g_causal:
        verdict = 'PC0_CARRIER_CAUSAL_CONFIRMED'
    else:
        verdict = 'PC0_CARRIER_READOUT_ONLY'
    log(f'verdict: {verdict}')

    out = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
           'delta_clothing': {'pc0rm': dcl, 'rand': drand},
           'delta_jiadian': {'pc0rm': djj_pc0, 'rand': djj_rand},
           'pred': {'P1_abs_cl': -11.445, 'P1_delta_cl': P1_DELTA_CL,
                    'P2_delta_cl': 0.09, 'P3_alone_cl': -0.909},
           'results': results, 'elapsed': time.time() - t0}
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s verdict={verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
