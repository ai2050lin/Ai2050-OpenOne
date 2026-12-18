# -*- coding: utf-8 -*-
"""P4269 GPU gain-scan + joint reinjection (gemma, cloze, L31).

(d1) Compare marginal effect of vsh1 injection in INTACT background
vs POST-DAMAGE (s1p4 removed) background — same injected vector
(coeff from pre-op h), so the contrast isolates natural-masking (M1)
vs channel-gain-up (M2).
(d2) Marginal effect of vsh1 injection on pr4-only-removed background
→ dimensional interaction test. NOTE: re-injecting the FULL span
along the same orthonormal basis is an identity op (h-P+P=h), so
(d2) uses pr4-removal background instead — preregistered.
Op: h' = h - dose*(h@Q.T)Q [if Q] + alpha*(h@v31)*v31  (coeff pre-op).
Injection channel no longer nested inside removal branch (P4268 fix).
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

import p4077_gemmascale as P77          # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4269_gainscan')
SEED = 4269
N_LAYERS = 34
A0_1215 = -1.8955500721931458           # 2026-12-15 value (cross-day)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ---------------------------------------------------- pipeline (reuse)

def forward_gain(model, t, prompts_meta, Q, inj_l, dose=1.0,
                 v_res=None, alpha=0.0):
    """P4268 forward_rescue with injection channel DE-nested from the
    removal branch: h' = h - dose*(h@Q.T)Q [if Q] + alpha*(h@v)*v
    (coefficient from PRE-op h, identical vector across backgrounds)."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    out_lg = []
    n = len(prompts_meta)
    qt = None
    if Q is not None and dose != 0.0:
        qt = torch.from_numpy(np.ascontiguousarray(
            Q.astype(np.float32))).cuda()
    vt = None
    if v_res is not None and alpha != 0.0:
        vt = torch.from_numpy(np.ascontiguousarray(
            v_res.astype(np.float32))).cuda()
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
            xb, ang = P77.forward_to(model, ids, pos, mask, width, inj_l)
            h = xb[idx_t, ro_t].float()
            if qt is not None or vt is not None:
                coeff_v = (h @ vt) if vt is not None else None
                if qt is not None:
                    h = h - dose * ((h @ qt.T) @ qt)
                if vt is not None:
                    h = h + alpha * coeff_v[:, None] * vt[None, :]
                assert bool(torch.isfinite(h).all())
            xb = xb.clone()
            xb[idx_t, ro_t] = h.to(xb.dtype)
            for b in range(inj_l, N_LAYERS):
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
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            log(f'packet rows={st_ + nn}/{n} L{inj_l} dose={dose} '
                f'alpha={alpha} Q={"Y" if qt is not None else "N"} '
                f'inj={"Y" if vt is not None else "N"}')
    return np.concatenate(out_lg)


def margins_of(L, prompts_meta, cids, e2g):
    """P4264 verbatim."""
    mx = L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
    lp_all = L - lse[:, None]
    ents = sorted(set(pm['e'] for pm in prompts_meta))
    margins = []
    for e in ents:
        rows = [i for i, pm in enumerate(prompts_meta) if pm['e'] == e]
        g_true = e2g[e]
        ci = P77.PARENTS.index(g_true)
        lp7 = np.array([lp_all[i, cids[j]]
                        for j, i in enumerate(rows)])
        others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
        margins.append(float(lp7[ci] - (np.log(np.exp(others
                        - others.max()).sum()) + others.max())))
    return np.array(margins), ents


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: de-nested op identity — intact injection vector equals
    # the rescue vector used post-damage (same pre-op h, same alpha)
    h = rng.standard_normal((4, 6))
    Qb, _ = np.linalg.qr(rng.standard_normal((6, 3)))
    Q = Qb.T
    v = Q[0]
    pre = h @ v
    dmg_inj = h - 1.0 * ((h @ Q.T) @ Q) + 1.0 * pre[:, None] * v[None, :]
    intact_inj = h + 1.0 * (h @ v)[:, None] * v[None, :]
    injected_vec = (dmg_inj - (h - (h @ Q.T) @ Q))
    assert np.abs(injected_vec - (h @ v)[:, None] * v[None, :]).max() \
        < 1e-12, 'trap-A injected vector identity'
    assert np.abs((dmg_inj - intact_inj)
                  - (-(h @ Q.T) @ Q + pre[:, None] * v[None, :]
                     - (h @ v)[:, None] * v[None, :])).max() < 1e-12
    # v = Q[0] restores only dim 0 of the 3-dim span:
    # dmg_inj = h - P_{Q1,Q2}h (residual private dims stay removed)
    ref = h - (h @ Q[1:].T) @ Q[1:]
    assert np.abs(dmg_inj - ref).max() < 1e-12, \
        'trap-A partial restore identity'
    # full-span reinjection (all rows, original coeffs) IS identity:
    full = h - (h @ Q.T) @ Q + ((h @ Q.T) @ Q)
    assert np.abs(full - h).max() < 1e-12, 'trap-A full-span identity'
    log('trap-A de-nested op PASS')
    # trap-B: pr4-only removal keeps sh1 component
    h2 = h - (h @ Q[1:].T) @ Q[1:]
    assert np.abs(h2 @ Q[0] - h @ Q[0]).max() < 1e-12, \
        'trap-B sh1 kept in prdmg'
    assert np.abs(h2 @ Q[1:].T).max() < 1e-12, 'trap-B pr4 removed'
    log('trap-B pr4-only op PASS')
    # trap-C: parent grouping completeness
    m20, e2g, es = P77.cloze_rows()
    from collections import Counter
    cnt = Counter(e2g[e] for e in es)
    assert cnt == {'乐器': 12, '家电': 12, '服装': 12}, f'trap-C {cnt}'
    log('trap-C parent grouping PASS')
    # trap-D: slope computation on synthetic curves
    xs = np.array([0.25, 0.5, 1.0, 2.0])
    ys = -2.0 * xs * 10.0
    sl = (ys[2] - ys[1]) / (xs[2] - xs[1])
    assert abs(sl - (-20.0)) < 1e-9, 'trap-D slope'
    log('trap-D slope PASS')
    log('selftest ALL PASS')


# --------------------------------------------------------------- smoke

def run_smoke():
    log('smoke begin (gemma, 14 prompts)')
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = build_cloze(model)
    sub = pm[:14]
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    Q = P66.s1p_basis(Vsh, Vpr, 4)
    Qpr = P66.ortho_rows(np.vstack([Vsh[0], Vpr[:4]]))
    v31 = Vsh[0]
    L0 = forward_gain(model, t, sub, None, 31)
    assert np.isfinite(L0).all(), 'smoke nan'
    # intact injection with Q=None (de-nested channel check)
    Li = forward_gain(model, t, sub, None, 31, v_res=v31, alpha=1.0)
    dev_i = float(np.abs(Li - L0).max())
    assert dev_i > 0, 'trap-E intact injection had no effect'
    # dose0 with Q given = A0 bit
    Ld0 = forward_gain(model, t, sub, Q, 31, dose=0.0)
    dev0 = float(np.abs(Ld0 - L0).max())
    assert dev0 == 0.0, f'trap-F dose0 dev={dev0}'
    Ld = forward_gain(model, t, sub, Q, 31, dose=1.0)
    Lp = forward_gain(model, t, sub, Qpr, 31, dose=1.0)
    Lr = forward_gain(model, t, sub, Q, 31, dose=1.0, v_res=v31,
                      alpha=1.0)
    assert np.isfinite(Ld).all() and np.isfinite(Lp).all()
    assert np.isfinite(Lr).all()
    model.close()
    log(f'smoke PASS (dose0 dev={dev0}, intact-inj dev={dev_i:.3f}, '
        f'dmg/prdmg/rescue finite)')


def build_cloze(model):
    import p4266_reset as P66
    return P66.build_cloze(model)


# ---------------------------------------------------------------- main

def run_main():
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    t0 = time.time()
    pm, ent_seq, e2g, cids = build_cloze(model)
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    Q = P66.s1p_basis(Vsh, Vpr, 4)
    Qpr4 = P66.ortho_rows(Vpr[:4])
    v31 = Vsh[0]

    L0 = forward_gain(model, t, pm, None, 31)
    m0, ents = margins_of(L0, pm, cids, e2g)
    a0_mean = float(np.mean(m0))
    dev_crossday = abs(a0_mean - A0_1215)
    anchor_event = dev_crossday >= 1e-4
    log(f'anchor: a0={a0_mean:.10f} dev_vs_1215={dev_crossday:.2e} '
        f'ANCHOR_EVENT={anchor_event} (cross-day expected)')

    par = np.array([e2g[e] for e in ents])
    elec_m = par == '家电'
    rest_m = ~elec_m

    arms = {
        'inj05': dict(Q=None, dose=0.0, v_res=v31, alpha=0.5),
        'inj1': dict(Q=None, dose=0.0, v_res=v31, alpha=1.0),
        'inj2': dict(Q=None, dose=0.0, v_res=v31, alpha=2.0),
        'damage': dict(Q=Q, dose=1.0, v_res=None, alpha=0.0),
        'dmg_inj025': dict(Q=Q, dose=1.0, v_res=v31, alpha=0.25),
        'dmg_inj05': dict(Q=Q, dose=1.0, v_res=v31, alpha=0.5),
        'dmg_inj1': dict(Q=Q, dose=1.0, v_res=v31, alpha=1.0),
        'dmg_inj2': dict(Q=Q, dose=1.0, v_res=v31, alpha=2.0),
        'prdmg': dict(Q=Qpr4, dose=1.0, v_res=None, alpha=0.0),
        'prdmg_inj1': dict(Q=Qpr4, dose=1.0, v_res=v31, alpha=1.0),
    }
    results = {'ents': ents, 'm0': m0.tolist(), 'a0_mean': a0_mean,
               'dev_vs_1215': dev_crossday,
               'anchor_event': bool(anchor_event), 'arms': {}}
    for an, spec in arms.items():
        La = forward_gain(model, t, pm, spec['Q'], 31,
                          dose=spec['dose'], v_res=spec['v_res'],
                          alpha=spec['alpha'])
        ma, _ = margins_of(La, pm, cids, e2g)
        assert ma.shape == (36,) and np.isfinite(ma).all(), f'trap {an}'
        dm = ma - m0
        results['arms'][an] = {
            'dm': dm.tolist(), 'dm_mean': float(dm.mean()),
            'dm_med': float(np.median(dm)),
            'elec_mean': float(dm[elec_m].mean()),
            'rest_mean': float(dm[rest_m].mean()),
            'elec_by_ent': {ents[i]: round(float(dm[i]), 3)
                            for i in range(36) if elec_m[i]}}
        log(f'{an}: dm_mean={results["arms"][an]["dm_mean"]:+.4f} '
            f'elec={results["arms"][an]["elec_mean"]:+.4f} '
            f'rest={results["arms"][an]["rest_mean"]:+.4f}')
        del La

    model.close()

    # ---- raw BEFORE gates/verdict (P4265 lesson)
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump({'meta': {'phase': SEED}, 'results': results}, f,
                  ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates (same-process only)
    E = {an: results['arms'][an]['elec_mean'] for an in arms}
    g_c2 = E['damage'] > 0
    slope_dmg = (E['dmg_inj1'] - E['dmg_inj05']) / 0.5
    slope_int = E['inj1'] - E['inj05']
    if abs(slope_int) < 1e-9:
        ratio1 = float('nan')
        g_d1 = False
    else:
        ratio1 = slope_dmg / slope_int
        g_d1 = 0.75 <= ratio1 <= 1.33
    marg_int = E['inj1'] - E['inj05']        # per-unit-α marginal
    marg_pr = (E['prdmg_inj1'] - E['prdmg'])
    if abs(marg_int) < 1e-9:
        ratio2 = float('nan')
        g_d2 = False
    else:
        ratio2 = marg_pr / marg_int
        g_d2 = 0.75 <= ratio2 <= 1.33
    rec_e = {an: E[an] - E['damage'] for an in
             ('dmg_inj025', 'dmg_inj05', 'dmg_inj1', 'dmg_inj2')}
    xs = np.array([0.25, 0.5, 1.0, 2.0])
    ys = np.array([rec_e['dmg_inj025'], rec_e['dmg_inj05'],
                   rec_e['dmg_inj1'], rec_e['dmg_inj2']])
    alpha_star = None
    for x, y in zip(xs, ys):
        if y < 0:
            alpha_star = float(x)
            break
    segs = [round(float((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])), 3)
            for i in range(3)]
    diag = {'elec': E,
            'slope_dmg_per_alpha': round(float(slope_dmg), 3),
            'slope_int_per_alpha': round(float(slope_int), 3),
            'gain_ratio': None if isinstance(ratio1, float) and
            np.isnan(ratio1) else round(float(ratio1), 3),
            'marg_pr_vs_int': {'intact': round(float(marg_int), 3),
                               'pr4bg': round(float(marg_pr), 3)},
            'inter_ratio': None if isinstance(ratio2, float) and
            np.isnan(ratio2) else round(float(ratio2), 3),
            'recovery_elec': {k: round(float(v), 3)
                              for k, v in rec_e.items()},
            'alpha_star_crossover': alpha_star,
            'recovery_segment_slopes': segs,
            'damage_mean': results['arms']['damage']['dm_mean']}
    gates = {'G_C2': bool(g_c2), 'G_D1': bool(g_d1), 'G_D2': bool(g_d2)}
    log(f'gates: {gates} | ratio1={diag["gain_ratio"]} '
        f'ratio2={diag["inter_ratio"]} alpha*={alpha_star} '
        f'segs={segs}')

    if not g_c2:
        verdict = 'DAMAGE_NOT_REPRODUCED'
    elif g_d1 and g_d2:
        verdict = 'VSH1_NATURAL_MASKING_ADDITIVE'
    elif not g_d1:
        verdict = ('VSH1_GAIN_UP' if ratio1 > 1.33 else
                   'VSH1_GAIN_DOWN')
    else:
        verdict = 'VSH1_MASKING_WITH_DIM_INTERACTION'
    if anchor_event:
        verdict += '+ANCHOR_EVENT'
    log('VERDICT: ' + verdict)
    out = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
           'diag': diag, 'results': results,
           'elapsed': time.time() - t0}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s -> report_main.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
