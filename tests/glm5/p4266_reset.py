# -*- coding: utf-8 -*-
"""P4266 GPU behavioral low-rank subspace reset (gemma primary).

P4265 (PRIVATE_RANK_MIXED) showed representation-level structure:
shared top1 + private top-k joint span removal collapses deep internal
discrimination (below-chance), sh1-only removal demasks. This phase
tests behavioral access: project the joint span to zero at the cloze
readout position (P4264 pipeline verbatim, INJ_L in {31, 33}) and
measure parent-class margins.

Arms/layer: s1p4@{.25,.5,1}, s1p12@1, sh1@{.5,1}, pr12@1, rand13@1;
global: A0@L31, A0@L33, dose0@L31 (bit anchor). Bases rebuilt from
frozen P84 gemma states (P4265 construction verbatim, zero GPU).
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
import p4108_gcarr as P8108             # noqa: E402
import p4084_qwrite as P84              # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')
SEED = 4266
INJ_L = 31
N_LAYERS = 34
A0_TODAY = -1.8955500721931458          # P4257/P4264 same-day (2026-12-15)
ST_GEMMA = os.path.join(ROOT, 'tests', 'glm5', 'result',
                        'p4023_xmodel_frame', 'states_gemma4.npy')
KS_PR = (4, 12)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ------------------------------------------------------------ material

def build_cloze(model, frames=None):
    """P4264 verbatim (P4077 '{e}是一种{g}' cloze prompts)."""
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


def forward_cloze(model, t, prompts_meta, per_row_dir, dose=0.4,
                  inj_l=INJ_L, shared_Q=None):
    """P4264 verbatim, inj_l parameterized. Intervention: either
    per_row_dir (n,d) one direction per prompt row, or shared_Q
    (k,d) joint orthonormal subspace applied to every prompt:
    h - dose*(h@Q.T)@Q. Returns (logits, h)."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    out_lg = []
    out_h = []
    n = len(prompts_meta)
    qt = None
    if shared_Q is not None:
        qt = torch.from_numpy(np.ascontiguousarray(
            shared_Q.astype(np.float32))).cuda()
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
            out_h.append(h.detach().cpu().numpy().astype(np.float32))
            if shared_Q is not None:
                uc = h @ qt.T                       # (nn,k)
                h = h - dose * (uc @ qt)
                assert bool(torch.isfinite(h).all())
            elif per_row_dir is not None:
                ut = torch.from_numpy(np.ascontiguousarray(
                    per_row_dir[st_:st_ + nn].astype(np.float32))).to(
                        h.device)
                uc = (h * ut).sum(-1, keepdim=True)
                h = h - dose * uc * ut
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
            log(f'packet rows={st_ + nn}/{n} L{inj_l} dose={dose}')
    return np.concatenate(out_lg), np.concatenate(out_h)


def margins_of(L, prompts_meta, cids, e2g):
    """P4264 verbatim (P4077 口径)."""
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


# ------------------------------------------------------- bases (P4265)

def ortho_rows(Q):
    """P4265 verbatim."""
    s = np.linalg.svd(Q, compute_uv=True)[1]
    rank = int((s > 1e-10 * max(s[0], 1e-30)).sum())
    Vt = np.linalg.svd(Q, full_matrices=False)[2]
    return Vt[:rank]


def load_rows():
    """P4265 verbatim (fine class from e2c; key field asymmetric)."""
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    cond = np.where(P8108.cond_from_keys(keys), 1.0, -1.0)
    tpl = np.array([int(k[1]) for k in keys])
    cls = np.array([e2c[k.split('|')[1]] for k in keys])
    isa = np.array([k.split('|')[0].endswith('ISA') for k in keys])
    for k in keys:
        e = k.split('|')[1]
        if k.split('|')[0].endswith('ISA'):
            assert k.split('|')[2] == c2g[e], f'key field {k}'
        else:
            assert k.split('|')[2] == e2c[e], f'key field {k}'
    n = len(keys)
    for t in (1, 2, 3):
        for c in classes:
            ni = int(((tpl == t) & (cls == c) & isa).sum())
            nb = int(((tpl == t) & (cls == c) & ~isa).sum())
            assert ni == nb and ni >= 1, f'trap-D {t}/{c} {ni}/{nb}'
    return keys, cond, tpl, cls, isa, classes, n


def build_bases(L, keys_data):
    """P4265 construction verbatim at layer L; returns (Vsh, Vpr)."""
    keys, cond, tpl, cls, isa, classes, n = keys_data
    st = np.load(ST_GEMMA, mmap_mode='r')
    X = np.asarray(st[L], dtype=np.float64)
    D = []
    for t in (1, 2, 3):
        Dt = np.zeros((len(classes), X.shape[1]))
        for ci, c in enumerate(classes):
            ri = np.where((tpl == t) & (cls == c) & isa)[0]
            rb = np.where((tpl == t) & (cls == c) & ~isa)[0]
            Dt[ci] = X[ri].mean(axis=0) - X[rb].mean(axis=0)
        D.append(Dt)
    C = np.mean(D, axis=0)
    Rst = np.vstack([D[t] - C for t in range(3)])
    assert np.abs(Rst.reshape(3, len(classes), -1).mean(axis=0)
                  ).max() < 1e-8, 'trap-B template centering'
    _, _, Vsh = np.linalg.svd(C, full_matrices=False)
    _, _, Vpr = np.linalg.svd(Rst, full_matrices=False)
    return Vsh, Vpr


def s1p_basis(Vsh, Vpr, k):
    """Joint span {sh1, pr1..k}, orthonormalized (P4265 verbatim)."""
    return ortho_rows(np.vstack([Vsh[:1], Vpr[:k]]))


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: removal scale invariance (P4264 verbatim)
    h = rng.standard_normal(8)
    u = rng.standard_normal(8)
    for s in (0.1, 1.0, 100.0):
        u2 = u * s
        r1 = h - (h @ u2) / (u2 @ u2) * u2
        assert abs(r1 @ u) < 1e-9 and abs(np.linalg.norm(r1)
                                          - np.linalg.norm(
            h - (h @ u) / (u @ u) * u)) < 1e-9, f'trap-A scale {s}'
    log('trap-A projout scale-invariance PASS')
    # trap-B: basis construction on synthetic states (mini P84 layout)
    # 3 templates x 2 fine classes x 2 entities x ISA/BASE = 24 rows, d=6
    d = 6
    classes = ['c0', 'c1']
    true_shared = rng.standard_normal(d)
    true_priv = [rng.standard_normal(d) for _ in range(3)]
    X, tpl, cls, isa = [], [], [], []
    ent_of = []
    for t in (1, 2, 3):
        for ci, c in enumerate(classes):
            for e in ('e0', 'e1'):
                base = 0.3 * rng.standard_normal(d)
                for cond_sign, tag in ((1, 'ISA'), (-1, 'BASE')):
                    v = (base + cond_sign * 2.0 * true_shared
                         + cond_sign * 0.5 * true_priv[t - 1])
                    X.append(v)
                    tpl.append(t)
                    cls.append(c)
                    isa.append(tag == 'ISA')
                    ent_of.append(e)
    X = np.array(X)
    tpl = np.array(tpl)
    cls = np.array(cls)
    isa = np.array(isa)
    D = []
    for t in (1, 2, 3):
        Dt = np.zeros((len(classes), d))
        for ci, c in enumerate(classes):
            ri = np.where((tpl == t) & (cls == c) & isa)[0]
            rb = np.where((tpl == t) & (cls == c) & ~isa)[0]
            Dt[ci] = X[ri].mean(axis=0) - X[rb].mean(axis=0)
        D.append(Dt)
    C = np.mean(D, axis=0)
    Rst = np.vstack([D[t] - C for t in range(3)])
    assert np.abs(Rst.reshape(3, len(classes), -1).mean(axis=0)
                  ).max() < 1e-8, 'trap-B centering'
    _, _, Vsh0 = np.linalg.svd(C, full_matrices=False)
    cosC = abs(float(Vsh0[0] @ true_shared)) / np.linalg.norm(
        true_shared)
    assert cosC > 0.95, f'trap-B shared axis cos {cosC}'
    _, _, Vsh = np.linalg.svd(C, full_matrices=False)
    _, _, Vpr = np.linalg.svd(Rst, full_matrices=False)
    Q = s1p_basis(Vsh, Vpr, 2)
    assert Q.shape[0] == 3 and np.abs(Q @ Q.T
                                      - np.eye(3)).max() < 1e-10, \
        'trap-B s1p orthonormal'
    # removal idempotence (P4265 trap-C lesson)
    h6 = rng.standard_normal(d)
    r1 = h6 - (h6 @ Q.T) @ Q
    r2 = r1 - (r1 @ Q.T) @ Q
    assert np.abs(r1 - r2).max() < 1e-12 and abs(r1 @ Q.T).max() < 1e-10
    log('trap-B synthetic basis + idempotence PASS')
    # trap-C: margins_of synthetic (P4264 verbatim)
    pm = [{'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[0]},
          {'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[1]},
          {'ids': [0], 'ro': 0, 'e': 'a', 'g': P77.PARENTS[2]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[0]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[1]},
          {'ids': [0], 'ro': 0, 'e': 'b', 'g': P77.PARENTS[2]}]
    Lg = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7],
                          [0.1, 0.2, 0.7], [0.2, 0.7, 0.1],
                          [0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]))
    e2g = {'a': P77.PARENTS[0], 'b': P77.PARENTS[1]}
    m, ents2 = margins_of(Lg, pm, [0, 1, 2], e2g)
    assert ents2 == ['a', 'b'] and m[0] > m[1], f'trap-C margins {m}'
    log('trap-C margins PASS')
    # trap-D: tertile grouping determinism
    m0 = rng.standard_normal(36)
    order = np.argsort(m0)
    tail = set(order[:12].tolist())
    mid = set(order[12:24].tolist())
    hi = set(order[24:].tolist())
    assert len(tail) == 12 and not (tail & mid) and not (tail & hi)
    log('trap-D tertile grouping PASS')
    # trap-E: shared_Q op emulation — dose0 bit-equal, zero-Q bit-equal,
    # full-dose removes the subspace exactly
    hh = rng.standard_normal((5, 4))
    Q4 = ortho_rows(rng.standard_normal((3, 4)))
    out0 = hh - 0.0 * (hh @ Q4.T) @ Q4
    assert np.abs(out0 - hh).max() == 0.0, 'trap-E dose0'
    full = hh - 1.0 * (hh @ Q4.T) @ Q4
    assert np.abs(full @ Q4.T).max() < 1e-10, 'trap-E full removal'
    Z = np.zeros((3, 4))
    outz = hh - 1.0 * (hh @ Z.T) @ Z
    assert np.abs(outz - hh).max() == 0.0, 'trap-E zero-Q'
    log('trap-E shared_Q op bit-equivalence PASS')
    log('selftest ALL PASS')


# --------------------------------------------------------------- smoke

def run_smoke():
    log('smoke begin (gemma, 14 prompts, L31: dose0/zerodir bit-anchor)')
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
    # real 13-dim ortho removal at both layers, finite
    keys_data = load_rows()
    for L in (31, 33):
        Vsh, Vpr = build_bases(L, keys_data)
        Q = s1p_basis(Vsh, Vpr, 4)
        assert np.abs(Q @ Q.T - np.eye(Q.shape[0])).max() < 1e-8
        Lr, _ = forward_cloze(model, t, sub, None, dose=1.0, inj_l=L,
                              shared_Q=Q)
        assert np.isfinite(Lr).all(), f'smoke removal nan L{L}'
        m0, ents = margins_of(L0, sub, cids, e2g)
        mr, _ = margins_of(Lr, sub, cids, e2g)
        log(f'smoke L{L}: s1p4@1 dm_med='
            f'{float(np.median(mr - m0)):+.4f}')
    a0_mean = float(np.mean(m0))
    log(f'smoke a0_mean(sub)={a0_mean:.6f} (full-set check in main)')
    model.close()
    log('smoke PASS')


# ---------------------------------------------------------------- main

def run_main():
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    t0 = time.time()
    pm, ent_seq, e2g, cids = build_cloze(model)
    n_pm = len(pm)
    keys_data = load_rows()

    bases = {}
    for L in (31, 33):
        Vsh, Vpr = build_bases(L, keys_data)
        bases[L] = {'sh1': Vsh[:1], 's1p4': s1p_basis(Vsh, Vpr, 4),
                    's1p12': s1p_basis(Vsh, Vpr, 12),
                    'pr12': Vpr[:12]}
        for k, Q in bases[L].items():
            assert np.abs(Q @ Q.T - np.eye(Q.shape[0])).max() < 1e-8, \
                f'basis {k} L{L} ortho'
        log(f'bases L{L} ready: s1p4 {bases[L]["s1p4"].shape[0]} rows, '
            f's1p12 {bases[L]["s1p12"].shape[0]} rows')
    rng_r = np.random.default_rng(SEED)
    r13 = {L: ortho_rows(rng_r.standard_normal((13, 2560)))
           for L in (31, 33)}

    # A0 per layer (also bit-anchor cross-layer)
    L0_31, h0_31 = forward_cloze(model, t, pm, None, inj_l=31)
    L0_33, h0_33 = forward_cloze(model, t, pm, None, inj_l=33)
    devXL = float(np.abs(L0_33 - L0_31).max())
    log(f'A0 cross-layer bit dev L33 vs L31 = {devXL}')
    m0, ents = margins_of(L0_31, pm, cids, e2g)
    a0_mean = float(np.mean(m0))
    g_a0_val = abs(a0_mean - A0_TODAY) < 1e-4
    log(f'G-A0 a0_mean={a0_mean:.10f} dev='
        f'{abs(a0_mean - A0_TODAY):.2e} -> {g_a0_val}')
    Ld0, _ = forward_cloze(model, t, pm, None, dose=0.0, inj_l=31)
    dev0 = float(np.abs(Ld0 - L0_31).max())
    g_a0_bit = dev0 == 0.0
    log(f'dose0 bit anchor dev={dev0} -> {g_a0_bit}')

    order = np.argsort(m0)
    tail_set = set(np.array(ents)[order[:12]].tolist())
    mid_set = set(np.array(ents)[order[12:24]].tolist())
    hi_set = set(np.array(ents)[order[24:]].tolist())
    tmasks = {'tail12': np.array([e in tail_set for e in ents]),
              'mid12': np.array([e in mid_set for e in ents]),
              'hi12': np.array([e in hi_set for e in ents])}
    for gn, mk in tmasks.items():
        assert mk.sum() == 12, f'trap-D {gn}'

    arms = {}
    for L in (31, 33):
        for an, dose in (('s1p4_025', 0.25), ('s1p4_05', 0.5),
                         ('s1p4_1', 1.0), ('s1p12_1', 1.0),
                         ('sh1_05', 0.5), ('sh1_1', 1.0),
                         ('pr12_1', 1.0), ('rand13_1', 1.0)):
            arms[(L, an)] = {'dose': dose, 'inj_l': L}
    arms[(31, 'dose0')] = {'dose': 0.0, 'inj_l': 31}

    results = {'ents': ents, 'm0': m0.tolist(), 'a0_mean': a0_mean,
               'dev_cross_layer': devXL, 'arms': {}}
    for (L, an), spec in sorted(arms.items()):
        if an == 'dose0':
            Q, dose = None, 0.0
        else:
            key = ('sh1' if an.startswith('sh1')
                   else 's1p4' if an.startswith('s1p4')
                   else 's1p12' if an.startswith('s1p12')
                   else 'pr12' if an.startswith('pr12') else None)
            Q = r13[L] if an.startswith('rand13') else bases[L][key]
            dose = spec['dose']
        La, _ = forward_cloze(model, t, pm, None, dose=dose,
                              inj_l=spec['inj_l'], shared_Q=Q)
        ma, _ = margins_of(La, pm, cids, e2g)
        assert ma.shape == (36,) and np.isfinite(ma).all(), \
            f'trap-E {L}/{an}'
        dm = ma - m0
        if Q is not None:
            proj_med = float(np.median(np.abs(
                h0_31.astype(np.float64) @ Q.astype(np.float64).T)))
        else:
            proj_med = 0.0
        rec = {'L': L, 'dose': dose,
               'dm': dm.tolist(), 'dm_mean': float(np.mean(dm)),
               'dm_med': float(np.median(dm)),
               'pos_frac': float((dm > 0).mean()),
               'subgroups': {gn: {'dm_mean': float(np.mean(dm[mk])),
                                  'dm_med': float(np.median(dm[mk]))}
                             for gn, mk in tmasks.items()},
               'proj_med': proj_med}
        results['arms'][f'L{L}/{an}'] = rec
        log(f'L{L}/{an} dose={dose} dm_mean={rec["dm_mean"]:+.4f} '
            f'dm_med={rec["dm_med"]:+.4f} pos={rec["pos_frac"]:.2f} '
            f'proj_med={proj_med:.2f}')
        del La
    model.close()
    np.savez(os.path.join(RES, 'captures_A0.npz'),
             h31=h0_31.astype(np.float32), h33=h0_33.astype(np.float32),
             ent_seq=np.array(ent_seq), ents=np.array(ents))

    # ---- raw dump BEFORE gates (P4265 lesson)
    raw = {'meta': {'phase': SEED, 'a0_today': A0_TODAY},
           'results': results}
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates
    def dm_of(key):
        return np.array(results['arms'][key]['dm'])

    dm_s1p4 = dm_of('L31/s1p4_1')
    dm_s1p12 = dm_of('L31/s1p12_1')
    dm_rand = dm_of('L31/rand13_1')
    dm_sh1 = dm_of('L31/sh1_1')
    m4 = float(np.mean(dm_s1p4))
    m12 = float(np.mean(dm_s1p12))
    mr = float(np.mean(dm_rand))
    g_c1 = abs(m4) >= 0.05 and abs(m4) >= 3 * abs(mr)
    g_c2 = (np.sign(m4) == np.sign(m12)
            and abs(m4) >= 0.5 * abs(m12))
    mt_sh = float(results['arms']['L31/sh1_1']['subgroups']
                  ['tail12']['dm_mean'])
    mt_r = float(results['arms']['L31/rand13_1']['subgroups']
                 ['tail12']['dm_mean'])
    g_d1 = mt_sh > 0 and mt_sh > 3 * mt_r
    sf = {}
    for k, rec in results['arms'].items():
        if 's1p12' in k and rec['dm_med'] < 0 and rec['pos_frac'] < 0.2:
            sf[k] = True
    # dose monotonicity record
    dose_curve = [float(results['arms'][k]['dm_mean'])
                  for k in ('L31/s1p4_025', 'L31/s1p4_05', 'L31/s1p4_1')]
    diag = {'dm_s1p4_L31': m4, 'dm_s1p12_L31': m12,
            'dm_rand_L31': mr, 'dose_curve_L31': dose_curve,
            'dose_monotonic': bool(
                np.all(np.diff(np.abs(dose_curve)) >= -0.02)),
            'tail_dm_sh1_1': mt_sh, 'tail_dm_rand': mt_r,
            'sflip_events': sf,
            'L33': {k: results['arms'][k]['dm_mean']
                    for k in results['arms'] if k.startswith('L33/')}}
    gates = {'G_A0_val': bool(g_a0_val), 'G_A0_bit': bool(g_a0_bit),
             'G_C1': bool(g_c1), 'G_C2': bool(g_c2), 'G_D1': bool(g_d1)}
    log(f'gates: {gates} | dose_curve={np.round(dose_curve, 4).tolist()} '
        f'| sflip={list(sf)}')

    if gates['G_A0_val'] and gates['G_A0_bit'] and g_c1 and g_c2:
        verdict = 'SUBSPACE_RESET_BEHAVIORAL_CONFIRMED'
    elif g_c1:
        verdict = 'RESET_HIGH_RANK_REQUIRED'
    elif not g_c1:
        verdict = 'RESET_INERT_BEHAVIORALLY'
    else:
        verdict = 'RESET_RESULT_MIXED'
    if sf:
        verdict += '+SFLIP'
    log('VERDICT: ' + verdict)
    rep = {'meta': raw['meta'], 'gates': gates, 'verdict': verdict,
           'diag': diag, 'results': results,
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
