# -*- coding: utf-8 -*-
"""P4264 isa cloze gain frame-specificity mechanism locate (P4257 target).

Question: why is the cloze de-axis margin gain isa-frame-specific
(P4257: isa dm mean +0.559 heavy-tail; G -0.270 / H -0.671)?
Three candidates (PREREG v1): lexical lever (axis ~ isa skeleton
direction, large projection on isa readout states) / readout-position
distribution / margin geometry (gain concentrated in low-margin tail
entities).
Arms (12, single process, P4085 arm order A0-first):
  isa{A0, loo@.4, loo@.2, loo@.8, tailonly, nontailonly, rand}
  G{A0, loo@.4, loo@.8}  H{A0, loo@.4}
Same-day anchor: P4257 today rerun values (a0, dm_loo bit-level).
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

import p4065_driftsem as P65            # noqa: E402
import p4077_gemmascale as P77          # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4264_isagain')
SEED = 4264
INJ_L = 31
N_LAYERS = 34
A0_TODAY = -1.8955500721931458          # P4257 today rerun (same-day)
P4257_CLOZE = os.path.join(ROOT, 'tests', 'glm5', 'result',
                           'p4257_t9_holdout', 'report_cloze.json')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ------------------------------------------------------------ material

def build_cloze(model, frames=None):
    """frames: None -> P4077 '{e}是一种{g}' ; else fn(e,g)->sentence."""
    m20, e2g, es = P77.cloze_rows()
    tok = model.tok
    cids = [tok.encode(g, add_special_tokens=False)[0]
            for g in P77.PARENTS]
    assert len(set(cids)) == 7
    prompts_meta, ent_seq = [], []
    for e in es:
        prefix_ref = None
        for g in P77.PARENTS:
            s = frames(e, g) if frames else f'{e}是一种{g}'
            full = tok.encode(s, add_special_tokens=False)
            gtok = tok.encode(g, add_special_tokens=False)
            assert full[-len(gtok):] == gtok, f'boundary split {e}|{g}|{s}'
            prefix = full[:-len(gtok)]
            if prefix_ref is None:
                prefix_ref = prefix
            else:
                assert prefix == prefix_ref, \
                    f'prefix differs across parents for {e} ({s})'
            ro = len(full) - len(gtok) - 1
            prompts_meta.append({'ids': full, 'ro': ro, 'e': e,
                                 'g': g})
            ent_seq.append(e)
    return prompts_meta, ent_seq, e2g, cids


def forward_cloze(model, t, prompts_meta, per_row_dir, dose=0.4):
    """P4085-style: forward to inj_l (exclusive), capture h at ro,
    h2 = h - dose*(h@u)u per-row, tail to logits. per_row_dir: (n,d)
    unit float64 or None. Returns (logits, h_capture float32)."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    out_lg = []
    out_h = []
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
            xb, ang = P77.forward_to(model, ids, pos, mask, width, INJ_L)
            h = xb[idx_t, ro_t].float()
            out_h.append(h.detach().cpu().numpy().astype(np.float32))
            if per_row_dir is not None:
                ut = torch.from_numpy(np.ascontiguousarray(
                    per_row_dir[st_:st_ + nn].astype(np.float32))).to(
                        h.device)
                uc = (h * ut).sum(-1, keepdim=True)
                h = h - dose * uc * ut
                assert bool(torch.isfinite(h).all())
            xb = xb.clone()
            xb[idx_t, ro_t] = h.to(xb.dtype)
            for b in range(INJ_L, N_LAYERS):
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
            log(f'cloze packet rows={st_ + nn}/{n} L{INJ_L} dose={dose}')
    return np.concatenate(out_lg), np.concatenate(out_h)


def margins_of(L, prompts_meta, cids, e2g):
    """Per-entity margin, P4077.cloze_margins 口径 (7 rows/entity)."""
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


def load_axes():
    """u_full + 36 LOO axes at L31 from frozen P4020 states (P4257 verbatim)
    + grand-mean common-component diagnostic."""
    D = P65.load_inputs()
    axes_full, _ = P65.compute_axes(D)
    u_full = np.asarray(axes_full[31], dtype=np.float64)
    st, idx, ce, classes, e2c, e2g = (D['st'], D['idx'], D['ce'],
                                      D['classes'], D['e2c'], D['e2g'])
    h = np.asarray(st[31], dtype=np.float64)
    hr = h - h.mean(axis=0)
    rows_all = []
    loo = {}
    for c in classes:
        isa, base = [], []
        for e2 in ce[c]:
            for tp in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{tp}ISA|{e2}|{e2g[e2]}'])
                base.append(idx[f'{tp}BASE|{e2}|{e2c[e2]}'])
        rows_all.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    for e in sorted(e2c):
        rows = []
        for c in classes:
            isa, base = [], []
            for e2 in ce[c]:
                if e2 == e:
                    continue
                for tp in ('T1', 'T2', 'T3'):
                    isa.append(idx[f'{tp}ISA|{e2}|{e2g[e2]}'])
                    base.append(idx[f'{tp}BASE|{e2}|{e2c[e2]}'])
            rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
        loo[e] = P65.axis_from_ops(np.stack(rows))
    rows_all = np.stack(rows_all)
    grand = rows_all.mean(axis=0)
    cos_common = float(u_full @ (grand / np.linalg.norm(grand)))
    return u_full, loo, cos_common


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: removal scale invariance (P4257 verbatim)
    h = rng.standard_normal(8)
    u = rng.standard_normal(8)
    for s in (0.1, 1.0, 100.0):
        u2 = u * s
        r1 = h - (h @ u2) / (u2 @ u2) * u2
        assert abs(r1 @ u) < 1e-9 and abs(np.linalg.norm(r1)
                                          - np.linalg.norm(
            h - (h @ u) / (u @ u) * u)) < 1e-9, f'trap-A scale {s}'
    log('trap-A projout scale-invariance PASS')
    # trap-B: tailonly/nontailonly dir construction
    ents = [f'e{i}' for i in range(6)]
    ent_seq = ['e0', 'e1', 'e2', 'e0', 'e1', 'e2']
    urows = rng.standard_normal((6, 4))
    for e in ent_seq:
        urows[ent_seq.index(e)] /= np.linalg.norm(
            urows[ent_seq.index(e)])
    tail_set = {'e0', 'e2'}
    m_rows = np.array([e in tail_set for e in ent_seq])
    d_t = urows * m_rows[:, None]
    d_n = urows * (~m_rows)[:, None]
    assert np.allclose(d_t + d_n, urows), 'trap-B sum'
    assert all(np.linalg.norm(d_t[i]) == 0 for i in range(6)
               if ent_seq[i] not in tail_set), 'trap-B zero rows'
    assert sum(1 for i in range(6) if np.linalg.norm(d_t[i]) > 0) == 4
    log('trap-B masked-dir construction PASS')
    # trap-C: margins_of synthetic (P4257 trap-D verbatim style)
    pm = [{'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[0]},
          {'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[1]},
          {'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[2]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[0]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[1]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[2]}]
    L = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7],
                         [0.1, 0.2, 0.7], [0.2, 0.7, 0.1],
                         [0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]))
    e2g = {'a': P77.PARENTS[0], 'b': P77.PARENTS[1]}
    m, ents2 = margins_of(L, pm, [0, 1, 2], e2g)
    assert ents2 == ['a', 'b'] and m[0] > m[1], f'trap-C margins {m}'
    log('trap-C margins PASS')
    # trap-D: tail grouping determinism (tertiles)
    m0 = rng.standard_normal(36)
    order = np.argsort(m0)
    tail = set(np.array(ents36(order))[:12].tolist())
    mid = set(np.array(ents36(order))[12:24].tolist())
    hi = set(np.array(ents36(order))[24:].tolist())
    assert len(tail) == 12 and len(mid) == 12 and len(hi) == 12
    assert not (tail & mid) and not (tail & hi) and not (mid & hi)
    assert len(tail | mid | hi) == 36
    log('trap-D tertile grouping PASS')
    # trap-E: per-arm margins shape/finite guard
    for arr in (m,):
        assert arr.shape == (2,) and np.isfinite(arr).all()
    log('trap-E margin guards PASS')
    log('selftest ALL PASS')


def ents36(order):
    return [f'e{i}' for i in order]


# --------------------------------------------------------------- smoke

def run_smoke():
    log('smoke begin (gemma, 14 prompts + dose0 bit-anchor)')
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = build_cloze(model)
    sub = pm[:14]
    L0, h0 = forward_cloze(model, t, sub, None)
    assert np.isfinite(L0).all() and np.isfinite(h0).all(), 'smoke nan'
    Ld0, _ = forward_cloze(model, t, sub, None, dose=0.0)
    dev0 = float(np.abs(Ld0 - L0).max())
    assert dev0 == 0.0, f'trap-F dose0!=A0 dev={dev0}'
    zdir = np.zeros((14, h0.shape[1]))
    Lz, _ = forward_cloze(model, t, sub, zdir)
    devz = float(np.abs(Lz - L0).max())
    assert devz == 0.0, f'zero-dir!=A0 dev={devz}'
    u = np.random.default_rng(1).standard_normal((14, h0.shape[1]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    Lr, _ = forward_cloze(model, t, sub, u, dose=0.4)
    assert np.isfinite(Lr).all(), 'smoke removal nan'
    model.close()
    log(f'smoke PASS (dose0 dev={dev0}, zerodir dev={devz})')


# ---------------------------------------------------------------- main

def run_main():
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    t0 = time.time()
    u_full, loo, cos_common = load_axes()
    log(f'axes ready cos_common(u_full,grand)={cos_common:.4f}')

    frames = {'isa': None,
              'G': lambda e, g: f'{e}属于{g}',
              'H': lambda e, g: f'人们把{e}归入{g}'}
    data = {}
    for fname, fn in frames.items():
        pm, ent_seq, e2g, cids = build_cloze(model, frames=fn)
        log(f'[{fname}] A0 arm')
        L0, h0 = forward_cloze(model, t, pm, None)
        m0, ents = margins_of(L0, pm, cids, e2g)
        urows = np.stack([loo[e] for e in ent_seq])
        rng = np.random.default_rng(SEED)
        rdir = rng.standard_normal(u_full.shape[0])
        rdir /= np.linalg.norm(rdir)
        arms = {'A0': {'dirs': None, 'dose': 0.0}}
        arms['loo'] = {'dirs': urows, 'dose': 0.4}
        if fname == 'isa':
            arms['loo02'] = {'dirs': urows, 'dose': 0.2}
            arms['loo08'] = {'dirs': urows, 'dose': 0.8}
            order = np.argsort(m0)
            tail_set = set(np.array(ents)[order[:12]].tolist())
            mrows = np.array([e in tail_set for e in ent_seq])
            arms['tailonly'] = {'dirs': urows * mrows[:, None],
                                'dose': 0.4}
            arms['nontailonly'] = {'dirs': urows * (~mrows)[:, None],
                                   'dose': 0.4}
            arms['rand'] = {'dirs': np.tile(rdir, (len(pm), 1)),
                            'dose': 0.4}
        elif fname == 'G':
            arms['loo08'] = {'dirs': urows, 'dose': 0.8}
        res_f = {'ents': ents, 'm0': m0.tolist(),
                 'proj_med': float(np.median(np.abs(
                     (h0.astype(np.float64)
                      * urows).sum(axis=1)))),
                 'arms': {}}
        for an, spec in arms.items():
            La, _ = forward_cloze(model, t, pm, spec['dirs'],
                                  dose=spec['dose'])
            ma, _ = margins_of(La, pm, cids, e2g)
            assert ma.shape == (36,) and np.isfinite(ma).all(), \
                f'trap-E {fname}/{an}'
            dm = ma - m0
            res_f['arms'][an] = {'dose': spec['dose'],
                                 'm': ma.tolist(), 'dm': dm.tolist(),
                                 'dm_mean': float(np.mean(dm)),
                                 'dm_med': float(np.median(dm)),
                                 'pos_frac': float((dm > 0).mean())}
            log(f'[{fname}] {an} dose={spec["dose"]} '
                f'dm_mean={res_f["arms"][an]["dm_mean"]:+.4f} '
                f'dm_med={res_f["arms"][an]["dm_med"]:+.4f} '
                f'pos={res_f["arms"][an]["pos_frac"]:.2f}')
        if fname == 'isa':
            a0 = float(np.mean(m0))
            g_a0 = abs(a0 - A0_TODAY) < 1e-4
            log(f'G-A0 a0={a0:.10f} dev={abs(a0 - A0_TODAY):.2e} '
                f'-> {g_a0}')
            res_f['a0'] = a0
            res_f['G_A0'] = bool(g_a0)
            dm_loo = np.array(res_f['arms']['loo']['dm'])
            ref = json.loads(open(P4257_CLOZE, encoding='utf-8').read())
            dm_ref = np.array(ref['dm_loo'])
            dev1 = float(np.abs(dm_loo - dm_ref).max())
            g_a1 = dev1 < 0.05
            log(f'G-A1 dm_loo vs P4257 dev max={dev1:.6f} -> {g_a1}')
            res_f['G_A1'] = bool(g_a1)
            res_f['G_A1_dev'] = dev1
        data[fname] = res_f
        np.savez(os.path.join(RES, f'captures_{fname}.npz'),
                 h=h0.astype(np.float32), ent_seq=np.array(ent_seq),
                 ents=np.array(ents))
    model.close()

    # ---- raw dump BEFORE verdict (P4239 lesson)
    raw = {'meta': {'phase': 4264, 'seed': SEED,
                    'cos_common': cos_common}, 'frames': data}
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)
    log('raw report saved')

    # ---- gates
    di = data['isa']
    dm_loo = np.array(di['arms']['loo']['dm'])
    dm_t = np.array(di['arms']['tailonly']['dm'])
    dm_nt = np.array(di['arms']['nontailonly']['dm'])
    dm02 = np.array(di['arms']['loo02']['dm'])
    dm08 = np.array(di['arms']['loo08']['dm'])
    base_mean = float(np.mean(dm_loo))
    g_m1 = (float(np.mean(dm_t)) > 0
            and float(np.mean(dm_t)) >= 0.7 * base_mean
            and float(np.mean(dm_nt)) < 0.3 * base_mean)
    proj_isa = di['proj_med']
    proj_g = data['G']['proj_med']
    proj_h = data['H']['proj_med']
    lever_proj = proj_isa > 2 * max(proj_g, proj_h)
    r08 = float(np.mean(dm08)) / base_mean if base_mean != 0 else np.nan
    r02 = float(np.mean(dm02)) / base_mean if base_mean != 0 else np.nan
    lever_dose = (1.3 <= r08 <= 3.0) and (0.3 <= r02 <= 0.9)
    g_m2 = bool(lever_proj and lever_dose)
    dmG08 = np.array(data['G']['arms']['loo08']['dm'])
    dmG04 = np.array(data['G']['arms']['loo']['dm'])
    g_m3 = (float(np.mean(dmG08)) <= 0
            and float(np.mean(dmG08)) < 0.5 * base_mean)
    rho = spearman(dm_loo, np.array(di['m0']))
    diag = {'spearman_dm_loo_vs_m0': rho,
            'dm_ratio_08': r08, 'dm_ratio_02': r02,
            'proj_med': {'isa': proj_isa, 'G': proj_g, 'H': proj_h},
            'lever_proj': bool(lever_proj),
            'lever_dose': bool(lever_dose),
            'rand_dm_mean': di['arms']['rand']['dm_mean'],
            'base_mean': base_mean}
    log(f'G-M1={g_m1} G-M2={g_m2} (proj={lever_proj} '
        f'dose={lever_dose} r08={r08:.3f} r02={r02:.3f}) '
        f'G-M3={g_m3} rho={rho:.3f}')

    if g_m1 and g_m2:
        verdict = 'ISA_GAIN_TAIL_PROJECTION_LEVER'
    elif g_m1:
        verdict = 'ISA_GAIN_TAIL_ONLY'
    elif (not g_m1) and g_m3:
        verdict = 'ISA_GAIN_FRAME_INTERACTION'
    else:
        verdict = 'ISA_GAIN_MECHANISM_OPEN'
    gates = {'G_A0': di['G_A0'], 'G_A1': di['G_A1'],
             'G_M1': bool(g_m1), 'G_M2': bool(g_m2),
             'G_M3': bool(g_m3)}
    log('VERDICT: ' + verdict + ' | ' + ' '.join(
        f'{k}={"PASS" if v else "FAIL"}' for k, v in gates.items()))
    rep = {'meta': raw['meta'], 'gates': gates, 'verdict': verdict,
           'diag': diag, 'frames': data,
           'elapsed': time.time() - t0}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f'main done {rep["elapsed"]:.0f}s -> report_main.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
