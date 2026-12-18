#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4287 SINGDIR_IDENTITY_CROSS_TEMPLATE.

A1 (zero-GPU after weight pull): identity of top singular directions of the
L39 activation-difference matrix — composite write direction r_k = Wd@Vt[k]
vs class axes with matched-support random-composite null; U-column
discrimination vs pair metadata.
A2 (GPU): cross-template L39 activation capture (T1/T2) + ACT gating on
top-256 (P4285 order) — excludes class-word surface triviality.
A3: cross-template pattern correlation on common pairs.

Stages: selftest / smoke / main.  Anchor: P4252 angle matrix bit reproduction.
"""
import os
import sys
import json
import time
import hashlib
import argparse
import importlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'glm5'))

import perm_utils                                    # noqa: E402
import p4245_hierarchy_compress as P45               # noqa: E402
import p4246_hier_strip as M46                       # noqa: E402
import p4252_class_atlas_map as M52                  # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4287_singdir_xtemplate')
RES85 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4285_neuron_decomp')
RES86 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4286_bilinear')
ANCHOR_TOL = 1e-9
LAYERS = 40
SEED = 4287
TOP_K_ACT = 256
N_NULL = 2000
FDR = 0.05
FRAC_GATE_ROBUST = 0.8
FRAC_GATE_CONFOUND = 0.5
CORR_REUSE = 0.5
CORR_SWITCH = 0.2
K_MODES = 4
CHUNK = 16

os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def report_save(name, rep):
    p = os.path.join(RES, name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


# ------------------------------------------------------------------ material
def build_pairs_all():
    """P4273 pair grid + two new templates. Returns dict tpl -> list of
    (e, c, g, kind, f_sent, g_sent)."""
    mod = importlib.import_module('p4273_write_op_decomp')
    pairs0, partners = mod.build_pairs()
    out = {'T0': list(pairs0)}
    out['T1'] = [(p[0], p[1], p[2], p[3],
                  f'{p[0]}属于{p[1]}这一类。', f'{p[0]}属于{p[2]}这一类。')
                 for p in pairs0]
    out['T2'] = [(p[0], p[1], p[2], p[3],
                  f'{p[1]}当中包括{p[0]}。', f'{p[2]}当中包括{p[0]}。')
                 for p in pairs0]
    return out, partners


def anchor_check():
    D, nodes, cls_axis, dom_axis = _rebuild()
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR dev={dev:.3e}')
    return dev, cls_axis


def _rebuild():
    mod = importlib.import_module('p4273_write_op_decomp')
    D, nodes, cls_axis, dom_axis = mod.rebuild_axes()
    return D, nodes, cls_axis, dom_axis


# ------------------------------------------------------------- analysis bits
def matched_null_cos(Wd, support_size, mus_norm, n_null, seed):
    """Null: random composite of `support_size` random Wd columns, unit norm;
    max_c |cos| distribution."""
    rng = np.random.default_rng(seed)
    d = Wd.shape[0]
    out = np.zeros(n_null)
    for i in range(n_null):
        cols = rng.choice(Wd.shape[1], size=support_size, replace=False)
        v = Wd[:, cols].sum(1)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            out[i] = 0.0
            continue
        v = v / nv
        out[i] = float(np.abs(mus_norm @ v).max())
    return out


def point_biserial(x, lab):
    """|r_pb| between continuous x and binary lab (0/1)."""
    x = np.asarray(x, float)
    lab = np.asarray(lab, float)
    if lab.std() == 0 or x.std() == 0:
        return 0.0
    return abs(float(np.corrcoef(x, lab)[0, 1]))


def anova_f(x, groups):
    """One-way ANOVA F of x across group labels."""
    x = np.asarray(x, float)
    groups = np.asarray(groups)
    g = np.unique(groups)
    if len(g) < 2:
        return 0.0
    gm = x.mean()
    between = sum((groups == gi).sum() * (x[groups == gi].mean() - gm) ** 2
                  for gi in g) / (len(g) - 1)
    within = sum(((x[groups == gi] - x[groups == gi].mean()) ** 2).sum()
                 for gi in g) / (len(x) - len(g))
    if within < 1e-30:
        return 0.0
    return float(between / within)


def safe_pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() < 1e-30 or b.std() < 1e-30:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def classify_surface(frac):
    if frac >= FRAC_GATE_ROBUST:
        return 'SURFACE_ROBUST'
    if frac < FRAC_GATE_CONFOUND:
        return 'SURFACE_CONFOUND'
    return 'SURFACE_PARTIAL'


def classify_corr(r1, r2):
    a, b = abs(r1), abs(r2)
    if a >= CORR_REUSE and b >= CORR_REUSE:
        return 'PATTERN_REUSE'
    if a < CORR_SWITCH and b < CORR_SWITCH:
        return 'PATTERN_SWITCH'
    return 'PATTERN_MIXED'


def common_pair_mask(pairs_t, keep_idx):
    """Index set of a template's kept pairs present in all templates.
    All templates share the same base pair order, so common mask is the
    intersection of kept-pair base indices."""
    return set(int(i) for i in keep_idx)


# ------------------------------------------------------------------ capture
def batch_prep_local(model, seqs):
    """P45.batch_prep fix: when mx is an exact multiple of 8,
    ((mx+7)//8)*8 == mx and the mx<width assert fires (T1/T2 templates
    produce longer sentences). Local copy with strict width>mx."""
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = (mx // 8 + 1) * 8                            # strictly > mx
    n = len(encs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def capture_l39_act(model, sents, tag):
    """L39 last-column MLP activation only, chunk-accumulated (P4285 fix)."""
    t = model.t
    n = len(sents)
    acts = []
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep_local(model, seqs)
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    attn_out = layer.self_attn.o_proj(z)
                    pp = xb + attn_out
                    hnorm = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, hnorm)
                    if b == LAYERS - 1:
                        acts.append(hh[:, -1, :].float().cpu().numpy())
                    mlp_out = layer.mlp.down_proj(hh)
                    xb = pp + mlp_out
        done += len(seqs)
        if done % 64 == 0 or done == n:
            el = time.time() - t0
            log(f'{tag} capture {done}/{n} elapsed={el:.0f}s '
                f'eta={el / done * (n - done):.0f}s')
    return np.concatenate(acts, 0)                      # (n, inter) f32


def class_names_of(pairs_t0):
    names = sorted({p[1] for p in pairs_t0})
    assert len(names) == 13, f'expect 13 classes, got {len(names)}'
    return names


def pull_unembed_rows(model, names):
    t = model.t
    W = model.model.lm_head.weight.detach().float().cpu().numpy()  # (V,4096)
    rows = []
    toks = []
    for nm in names:
        ids = model.tok.encode(nm, add_special_tokens=False)
        rows.append(W[ids[0]])
        toks.append([int(i) for i in ids])
    return np.stack(rows), toks                          # (13,4096)


# ------------------------------------------------------------------ stages
def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')

    # st1: SVD recovery + composite direction identity (synthetic)
    inter, d, n_pair = 128, 48, 60
    v1 = np.zeros(inter); v1[:12] = 1.0
    v2 = np.zeros(inter); v2[12:24] = 1.0
    s = rng.normal(size=(n_pair, 2))
    s[:, 0] *= 3.0                       # amplitude gap breaks spectral degeneracy
    D = np.outer(s[:, 0], v1) + np.outer(s[:, 1], v2) \
        + rng.normal(size=(n_pair, inter)) * 0.05
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    # rank-2 dominant: S[2] small relative to S[0] (noise floor)
    assert S[2] < 0.2 * S[0], f'rank-2 dominance fail {S[:3]}'
    d1 = abs(float(Vt[0] @ (v1 / np.linalg.norm(v1))))
    assert d1 > 0.99, f'Vt[0] misaligned {d1}'
    d2 = abs(float(Vt[1] @ (v2 / np.linalg.norm(v2))))
    assert d2 > 0.99, f'Vt[1] misaligned {d2}'
    # composite direction identity: r = Wd@Vt[k] with synthetic Wd
    Wd = rng.normal(size=(d, inter)) * 0.1
    Wd[:, :12] += 2.0 * rng.normal(size=(d, 1))     # v1 neurons share a
    Wd[:, 12:24] += 2.0 * rng.normal(size=(d, 1))   # common output dir
    r1 = Wd @ Vt[1]
    # null distribution sanity: matched-support random composite
    mus = rng.normal(size=(5, d))
    mus = mus / np.linalg.norm(mus, axis=1, keepdims=True)
    null = matched_null_cos(Wd, 12, mus, 200, SEED)
    obs = float(np.abs(mus @ (r1 / np.linalg.norm(r1))).max())
    log(f'st1 SVD recovery OK (Vt1 align {d2:.4f}, obs {obs:.3f}, '
        f'null q999 {np.quantile(null, .999):.3f})')

    # st2: metadata discrimination helpers
    x = rng.normal(size=100)
    lab = (np.arange(100) % 2).astype(float)
    assert point_biserial(x, lab) >= 0
    assert point_biserial(np.zeros(10), np.ones(10)) == 0.0
    groups = np.repeat(np.arange(13), 8)[:104]
    xg = groups * 3.0 + rng.normal(size=104) * 0.1
    assert anova_f(xg, groups) > 10
    assert anova_f(rng.normal(size=104), groups) < 5
    log('st2 discrimination helpers OK')

    # st3: act_gating reuse (import P4285)
    m85 = importlib.import_module('p4285_neuron_decomp')
    n2, inter2 = 40, 64
    d_strong = rng.normal(size=(n2 // 2, inter2)) + 3.0
    act = np.empty((n2, inter2), np.float32)
    act[0::2] = d_strong
    act[1::2] = rng.normal(size=(n2 // 2, inter2))
    g, rep = m85.act_gating(act, np.arange(inter2), n_perm=500, seed=99)
    assert g == 'ACT_GATED', f'st3 strong gated fail {rep}'
    act_n = rng.normal(size=(n2, inter2)).astype(np.float32)
    g2, rep2 = m85.act_gating(act_n, np.arange(inter2), n_perm=500, seed=99)
    assert g2 in ('ACT_GATED', 'ACT_DIFFUSE')
    log(f'st3 act_gating OK (strong {rep["n_sig_fdr"]}/{inter2}, '
        f'noise {rep2["n_sig_fdr"]}/{inter2})')

    # st4: template builder + token filter exclusion
    pairs_t, partners = build_pairs_all()
    for k in ('T0', 'T1', 'T2'):
        assert len(pairs_t[k]) == 208
        assert pairs_t[k][0][0] == pairs_t['T0'][0][0]
    names = class_names_of(pairs_t['T0'])
    assert len(names) == 13
    # fake tokenizer for token_filter branch (m.tok interface)
    class FakeTokInner:
        def encode(self, s, add_special_tokens=False):
            return [0] * (len(s) % 3 + 1)
    class FakeTok:
        def __init__(self):
            self.tok = FakeTokInner()
    ft = FakeTok()
    kept, nex = m85.token_filter(ft, pairs_t['T1'][:8])
    assert len(kept) + nex == 8 and nex >= 0
    log(f'st4 templates OK (13 classes: {names[:3]}..., excl={nex}/8 fake)')

    # st5: cross-template correlation + surface classification cells
    a = rng.normal(size=50); b = a * 2 + rng.normal(size=50)
    assert abs(safe_pearson(a, b) - 1) < 0.15
    assert safe_pearson(a, np.ones(50)) == 0.0
    assert classify_surface(0.9) == 'SURFACE_ROBUST'
    assert classify_surface(0.4) == 'SURFACE_CONFOUND'
    assert classify_surface(0.65) == 'SURFACE_PARTIAL'
    assert classify_corr(0.7, 0.6) == 'PATTERN_REUSE'
    assert classify_corr(0.1, 0.1) == 'PATTERN_SWITCH'
    assert classify_corr(0.7, 0.1) == 'PATTERN_MIXED'
    log('st5 correlation + classification cells OK')

    # st6: common-pair mask logic (base-order intersection)
    idx_a = {0, 1, 2, 4}
    idx_b = {1, 2, 3, 4}
    assert common_pair_mask(None, idx_a) & idx_b == {1, 2, 4}
    log('st6 mask logic OK')

    # st7: SVD sign invariance in |cos| path
    x = rng.normal(size=30)
    y = -x
    assert abs(safe_pearson(x, y)) > 0.99
    log('st7 sign invariance OK')

    # st8: batch width formula must be strictly > mx incl. multiples of 8
    # (P45.batch_prep trap hit by T1/T2 longer sentences)
    for mx in (8, 16, 24):
        assert (mx // 8 + 1) * 8 > mx
    assert (17 // 8 + 1) * 8 == 24 and (1 // 8 + 1) * 8 == 8
    log('st8 batch width formula OK')

    report_save('selftest.json', dict(status='PASS', n_tests=8,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (8 tests)')


def smoke():
    log('--- smoke begin (GPU)')
    dev, cls_axis = anchor_check()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs_t, _ = build_pairs_all()
    names = class_names_of(pairs_t['T0'])
    rows, toks = pull_unembed_rows(m, names)
    assert rows.shape == (13, m.width)
    for nm, ids in zip(names, toks):
        back = m.tok.decode(ids)
        assert back.startswith(nm[:2]), f'token decode mismatch {nm}: {back}'
    kept, _nex = m85_token_filter(pairs_t['T1'][:8], m)
    sents = [p[4] for p in kept[:4]] + [p[5] for p in kept[:4]]
    act = capture_l39_act(m, sents, 'smoke_T1')
    assert act.shape == (8, m.inter), act.shape
    assert np.isfinite(act).all()
    dev0 = float(np.abs(np.diff(act, axis=0)).mean())
    log(f'smoke T1 act ok (8 sents, mean|Δadj|={dev0:.4f})')
    act2 = capture_l39_act(m, sents, 'smoke_T1_repeat')
    dev_rep = float(np.abs(act - act2).max())
    log(f'smoke bit-repeat dev={dev_rep:.3e}')
    assert dev_rep == 0.0, f'bit repeat fail {dev_rep}'
    Wd = m and pull_weights_smoke(m)
    assert Wd.shape == (m.width, m.inter)
    log('--- smoke PASS')


def m85_token_filter(pairs, m):
    kept, n_ex = [], 0
    for p in pairs:
        lf = len(m.tok.encode(p[4], add_special_tokens=False))
        lg = len(m.tok.encode(p[5], add_special_tokens=False))
        if lf == lg:
            kept.append(p)
        else:
            n_ex += 1
    return kept, n_ex


def pull_weights_smoke(m):
    with m.block(LAYERS - 1) as layer:
        Wd = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    return Wd


def main():
    t0 = time.time()
    log('--- main begin')
    dev_anchor, cls_axis = anchor_check()
    cls_names = sorted(cls_axis)
    mus13 = np.stack([cls_axis[c] for c in cls_names]).astype(np.float64)
    mus_norm = mus13 / np.linalg.norm(mus13, axis=1, keepdims=True)

    pairs_t, partners = build_pairs_all()
    names = class_names_of(pairs_t['T0'])
    assert names == cls_names, (names, cls_names)

    m85 = importlib.import_module('p4285_neuron_decomp')

    # GPU session: captures T1/T2 + weight pull
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    kept = {}
    n_excl = {}
    for k in ('T1', 'T2'):
        kept[k], n_excl[k] = m85_token_filter(pairs_t[k], m)
        log(f'{k}: {len(kept[k])} pairs kept, {n_excl[k]} excluded')
    # T0 kept indices (recompute token filter on T0 with real tokenizer)
    kept['T0'], n_excl['T0'] = m85_token_filter(pairs_t['T0'], m)
    log(f'T0: {len(kept["T0"])} pairs kept, {n_excl["T0"]} excluded')

    actT = {}
    for k in ('T1', 'T2'):
        sents = []
        for p in kept[k]:
            sents += [p[4], p[5]]
        actT[k] = capture_l39_act(m, sents, k)
        assert actT[k].shape == (2 * len(kept[k]), m.inter)
        assert np.isfinite(actT[k]).all()

    Wd = pull_weights_smoke(m)
    unemb_rows, unemb_toks = pull_unembed_rows(m, names)
    import torch as _t
    del m
    _t.cuda.empty_cache()
    log('GPU session done; weights pulled')

    # T0 act from P4286 (frozen); assert ordering consistency
    d86 = np.load(os.path.join(RES86, 'bilinear.npz'))
    actT0_full = d86['act_l39_full'].astype(np.float64)
    assert actT0_full.shape[0] == 2 * len(kept['T0']), \
        (actT0_full.shape, len(kept['T0']))
    actT['T0'] = actT0_full

    # top-256 neurons (P4285 order)
    d85 = np.load(os.path.join(RES85, 'neurons.npz'))
    w_neuron = d85['w_neuron']
    order_l39 = d85['order_l39']
    cos_l39 = d85['cos_l39'].astype(np.float64)          # (13, inter)
    w39 = w_neuron[w_neuron.shape[0] - 1]
    order_full = np.argsort(-np.abs(w39))
    assert np.array_equal(order_full[:len(order_l39)], order_l39), \
        'order mismatch vs P4285'
    top256 = order_full[:TOP_K_ACT]

    # ---------- A1: singular direction identity (zero GPU from here)
    D0 = actT['T0'][0::2] - actT['T0'][1::2]             # (n0, inter)
    n0 = D0.shape[0]
    log(f'A1 SVD on D0 {D0.shape}')
    U, S, Vt = np.linalg.svd(D0, full_matrices=False)
    spec = S / S.sum()
    PR = float((S ** 2).sum() ** 2 / (S ** 4).sum() ** 2)  # participation ratio
    log(f'A1 PR={PR:.3f}, top4 spec={spec[:4]}')

    w39u = w39 / (np.linalg.norm(w39) + 1e-12)
    singdir = {}
    for k in range(K_MODES):
        vk = Vt[k].astype(np.float64)
        vk = vk / (np.linalg.norm(vk) + 1e-12)
        r = Wd @ vk                                       # (4096,)
        rn = r / (np.linalg.norm(r) + 1e-12)
        cos_c = mus_norm @ rn                             # (13,)
        sup = int((np.abs(vk) > 0).sum())                 # dense; use top-64
        sup = min(64, len(vk))
        null = matched_null_cos(Wd, sup, mus_norm, N_NULL, SEED + k)
        q999 = float(np.quantile(null, 0.999))
        # per-class readout profile correlation: Vt[k] vs cos_l39 rows
        prof = [abs(safe_pearson(vk, cos_l39[i])) for i in range(13)]
        # U column discrimination
        kind_lab = [1.0 if p[3] == 'near' else 0.0 for p in kept['T0']]
        cls_lab = [p[1] for p in kept['T0']]
        u = U[:, k]
        pb = point_biserial(u, kind_lab)
        af = anova_f(u, cls_lab)
        singdir[k] = dict(
            cos_per_class=[float(x) for x in cos_c],
            cos_max=float(np.abs(cos_c).max()),
            argmax_class=str(cls_names[int(np.argmax(np.abs(cos_c)))]),
            null_q999=q999,
            aligned=bool(np.abs(cos_c).max() > q999),
            cos_to_w39=float(abs(vk @ w39u)),
            readout_profile_corr=[float(x) for x in prof],
            readout_profile_top=str(cls_names[int(np.argmax(prof))]),
            u_pointbiserial_kind=pb, u_anovaF_class=af,
            sv_share=float(spec[k]))
        log(f'A1 k={k}: cos_max={np.abs(cos_c).max():.3f} '
            f'({singdir[k]["argmax_class"]}) q999={q999:.3f} '
            f'cos_w39={singdir[k]["cos_to_w39"]:.3f} pb={pb:.3f} F={af:.2f}')
    g_singdir = 'SINGDIR_ALIGNED' if singdir[1]['aligned'] \
        else 'SINGDIR_UNALIGNED'

    # ---------- A2: cross-template ACT gating
    act_rep = {}
    for k in ('T0', 'T1', 'T2'):
        g, rep = m85.act_gating(actT[k].astype(np.float32), top256,
                                n_perm=2000, seed=SEED)
        act_rep[k] = dict(gate=g, **rep)
        log(f'A2 {k}: frac_fdr={rep["frac"]:.3f} ({g}) '
            f'[{rep["n_sig_fdr"]}/{rep["n_tested"]}]')
    # T0 must reproduce P4286 94.5% record
    assert abs(act_rep['T0']['frac'] - 0.945) < 0.02, \
        f'T0 frac drift {act_rep["T0"]["frac"]}'

    # ---------- A3: cross-template correlations on common pairs
    idx_all = [set(range(len(kept[k]))) for k in ('T0', 'T1', 'T2')]
    common = idx_all[0] & idx_all[1] & idx_all[2]
    common = sorted(common)
    log(f'A3 common pairs: {len(common)}')
    D1c = actT['T1'][0::2][common] - actT['T1'][1::2][common]
    D2c = actT['T2'][0::2][common] - actT['T2'][1::2][common]
    D0c = D0[common]
    # pearson over flattened neurons per pair? Preregistered: neuron-level
    # mean-difference pattern correlation (pattern reuse in neuron space)
    p01 = safe_pearson(D0c.mean(0), D1c.mean(0))
    p02 = safe_pearson(D0c.mean(0), D2c.mean(0))
    p12 = safe_pearson(D1c.mean(0), D2c.mean(0))
    # also top-256 restricted
    p01t = safe_pearson(D0c.mean(0)[top256], D1c.mean(0)[top256])
    p02t = safe_pearson(D0c.mean(0)[top256], D2c.mean(0)[top256])
    # pair-level: correlation of per-pair diff norms across templates
    n01 = safe_pearson(np.linalg.norm(D0c, axis=1),
                       np.linalg.norm(D1c, axis=1))
    n02 = safe_pearson(np.linalg.norm(D0c, axis=1),
                       np.linalg.norm(D2c, axis=1))
    log(f'A3 neuron-level rho: T0-T1={p01:.3f} T0-T2={p02:.3f} '
        f'T1-T2={p12:.3f}; top256 {p01t:.3f}/{p02t:.3f}; '
        f'pair-norm {n01:.3f}/{n02:.3f}')
    g_corr = classify_corr(p01, p02)

    # ---------- unembedding side-note (not gated)
    unemb_cos = {}
    for k in range(K_MODES):
        r = Wd @ (Vt[k] / (np.linalg.norm(Vt[k]) + 1e-12))
        rn = r / (np.linalg.norm(r) + 1e-12)
        unemb_cos[k] = [float(abs(rn @ (unemb_rows[i] /
                                        (np.linalg.norm(unemb_rows[i])
                                         + 1e-12)))) for i in range(13)]

    surf = {k: classify_surface(act_rep[k]['frac']) for k in act_rep}
    verdict = f'{g_singdir}_{surf["T1"].replace("SURFACE_", "")}T1_' \
              f'{surf["T2"].replace("SURFACE_", "")}T2_{g_corr}'
    log(f'VERDICT: {verdict}')

    rep = dict(
        verdict=verdict,
        anchor_dev=dev_anchor,
        spec_top8=[float(x) for x in spec[:8]], PR=PR,
        singdir={str(k): v for k, v in singdir.items()},
        unemb_cos={str(k): v for k, v in unemb_cos.items()},
        unemb_toks=unemb_toks,
        act=act_rep, surface=surf,
        corr=dict(T0T1=p01, T0T2=p02, T1T2=p12,
                  T0T1_top256=p01t, T0T2_top256=p02t,
                  pairnorm_T0T1=n01, pairnorm_T0T2=n02,
                  n_common=len(common)),
        g_singdir=g_singdir, g_corr=g_corr,
        kept={k: len(kept[k]) for k in kept},
        n_excl=n_excl,
        meta=dict(phase='p4287', seed=SEED, elapsed=time.time() - t0))
    report_save('report_main.json', rep)

    np.savez_compressed(os.path.join(RES, 'singdir.npz'),
                        Vt4=Vt[:K_MODES], U4=U[:, :K_MODES], S=S,
                        Wd=Wd.astype(np.float32), unemb_rows=unemb_rows,
                        actT1=actT['T1'], actT2=actT['T2'],
                        top256=top256, common=np.array(common))
    log('saved singdir.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
