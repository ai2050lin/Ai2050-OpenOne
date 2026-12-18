# -*- coding: utf-8 -*-
"""P4268 GPU rescue-injection reset closure (gemma, cloze frame, L31).

Tests P4267 frozen blind prediction: after projecting out the joint
span s1p4 at the readout position, re-injecting along the removed
shared direction vsh1 should restore behavior — parent-specifically
(家电 first) and direction-specifically (matched-scalar random
direction control). Op: h' = h - (h@Q.T)Q + a*(h@v31)*v.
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4268_rescue')
SEED = 4268
N_LAYERS = 34
A0_TODAY = -1.8955500721931458          # 2026-12-15 value (cross-day run)
P4266 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ---------------------------------------------------- pipeline (reuse)

def build_cloze(model):
    import p4266_reset as P66
    return P66.build_cloze(model)


def forward_rescue(model, t, prompts_meta, Q, inj_l, dose=1.0,
                   v_res=None, alpha=0.0):
    """P4266 forward_cloze with rescue channel:
    h' = h - dose*(h@Q.T)@Q + alpha*(h@v_res)*v_res
    (coefficient from PRE-projection h)."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    out_lg = []
    n = len(prompts_meta)
    qt = torch.from_numpy(np.ascontiguousarray(
        Q.astype(np.float32))).cuda() if Q is not None else None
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
            if qt is not None:
                coeff_v = (h @ vt) if vt is not None else None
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
            log(f'packet rows={st_ + nn}/{n} L{inj_l} '
                f'dose={dose} alpha={alpha} '
                f'rescue={v_res is not None}')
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
    # trap-A: rescue op on synthetic — coefficient must come from
    # PRE-projection h; v31 in span => post-projection coeff is ~0
    h = rng.standard_normal((4, 6))
    Q, _ = np.linalg.qr(rng.standard_normal((6, 3)))
    Q = Q.T                                     # (3,6) orthonormal
    v = Q[0]                                    # in-span direction
    pre_coeff = h @ v
    h2 = h - (h @ Q.T) @ Q
    assert np.abs(h2 @ v).max() < 1e-12, 'trap-A span removal'
    h3 = h2 + 1.0 * pre_coeff[:, None] * v[None, :]
    ref = h - (h @ Q.T) @ Q + (h @ v)[:, None] * v[None, :]
    assert np.abs(h3 - ref).max() < 1e-12, 'trap-A rescue identity'
    assert np.abs((h3 - h2) @ Q[1:].T).max() < 1e-12, \
        'trap-A private dims untouched'
    log('trap-A rescue op PASS')
    # trap-B: parent grouping completeness
    m20, e2g, es = P77.cloze_rows()
    from collections import Counter
    cnt = Counter(e2g[e] for e in es)
    assert cnt == {'乐器': 12, '家电': 12, '服装': 12}, f'trap-B {cnt}'
    log('trap-B parent grouping PASS')
    # trap-C: rand direction orthonormality via ortho_rows
    import p4266_reset as P66
    r = P66.ortho_rows(rng.standard_normal((1, 8)))
    assert r.shape[0] == 1 and abs(r[0] @ r[0] - 1) < 1e-10
    log('trap-C rand direction PASS')
    log('selftest ALL PASS')


# --------------------------------------------------------------- smoke

def run_smoke():
    log('smoke begin (gemma, 14 prompts, dose0 bit-anchor + rescue)')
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
    v31 = Vsh[0]
    L0 = forward_rescue(model, t, sub, None, 31)
    assert np.isfinite(L0).all(), 'smoke nan'
    Ld0 = forward_rescue(model, t, sub, None, 31, dose=0.0)
    dev0 = float(np.abs(Ld0 - L0).max())
    assert dev0 == 0.0, f'trap-F dose0 dev={dev0}'
    Ldmg = forward_rescue(model, t, sub, Q, 31, dose=1.0)
    assert np.isfinite(Ldmg).all()
    Lr = forward_rescue(model, t, sub, Q, 31, dose=1.0,
                        v_res=v31, alpha=1.0)
    assert np.isfinite(Lr).all()
    model.close()
    log(f'smoke PASS (dose0 dev={dev0}, dmg/rescue finite)')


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
    v31 = Vsh[0]
    rng = np.random.default_rng(SEED)
    r13 = P66.ortho_rows(rng.standard_normal((1, 2560)))[0]

    L0 = forward_rescue(model, t, pm, None, 31)
    m0, ents = margins_of(L0, pm, cids, e2g)
    a0_mean = float(np.mean(m0))
    dev_anchor = abs(a0_mean - A0_TODAY)
    anchor_event = dev_anchor >= 1e-4
    log(f'anchor: a0={a0_mean:.10f} dev={dev_anchor:.2e} '
        f'ANCHOR_EVENT={anchor_event}')

    par = np.array([e2g[e] for e in ents])
    elec_m = par == '家电'
    rest_m = ~elec_m

    arms = {
        'damage': dict(Q=Q, dose=1.0, v_res=None, alpha=0.0),
        'rescue05': dict(Q=Q, dose=1.0, v_res=v31, alpha=0.5),
        'rescue10': dict(Q=Q, dose=1.0, v_res=v31, alpha=1.0),
        'rescueR': dict(Q=Q, dose=1.0, v_res=r13, alpha=1.0),
    }
    results = {'ents': ents, 'm0': m0.tolist(),
               'a0_mean': a0_mean, 'dev_anchor': dev_anchor,
               'anchor_event': bool(anchor_event), 'arms': {}}
    for an, spec in arms.items():
        La = forward_rescue(model, t, pm, spec['Q'], 31,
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

    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump({'meta': {'phase': SEED}, 'results': results}, f,
                  ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates (all same-process relative comparisons)
    dmg = results['arms']['damage']['dm_mean']
    rec = {an: results['arms'][an]['dm_mean'] - dmg
           for an in ('rescue05', 'rescue10', 'rescueR')}
    rec_e = (results['arms']['rescue10']['elec_mean']
             - results['arms']['damage']['elec_mean'])
    rec_r = (results['arms']['rescue10']['rest_mean']
             - results['arms']['damage']['rest_mean'])
    g_r1 = rec['rescue10'] >= 0.3 * abs(dmg)
    g_r2 = rec_e > 0 and rec_r <= 0.3 * rec_e
    g_r3 = rec['rescueR'] <= 0.5 * rec['rescue10']
    diag = {'recovery': rec, 'recovery_elec': rec_e,
            'recovery_rest': rec_r, 'damage_mean': dmg}
    gates = {'G_R1': bool(g_r1), 'G_R2': bool(g_r2), 'G_R3': bool(g_r3)}
    log(f'gates: {gates} | rec10={rec["rescue10"]:+.3f} '
        f'recR={rec["rescueR"]:+.3f} recE={rec_e:+.3f} '
        f'recRest={rec_r:+.3f}')

    if g_r1 and g_r2 and g_r3:
        verdict = 'RESCUE_PARENT_SPECIFIC_CLOSED'
    elif g_r1 and not g_r2:
        verdict = 'RESCUE_NONSPECIFIC'
    elif g_r1 and g_r2:
        verdict = 'RESCUE_LEVER_PARTIAL'
    else:
        verdict = 'RESCUE_INERT'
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
