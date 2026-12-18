# -*- coding: utf-8 -*-
"""P4273 - WRITE_OPERATOR_DECOMP: component attribution + head OV-subspace
alignment + subspace KO (glm write-side L1+L2+L2.5).

PREREG v1 (frozen 2026-12-16 00:35, tests/glm5/p4273_PREREG_v1.md).
Question: which parameters/components implement the write operation along
the centroid axes mu_f (causally confirmed by P4156 injection, 98.6%
recovery)?
  H1 (component concentration): write effect (Delta h . mu_f) concentrated
      in few layers x single component type.
  H2 (low-rank OV implementation): at least one head's W_OV output subspace
      has a top singular direction significantly aligned with mu_f
      (|cos| > random null q999) - "the axis is not stored, it is computed
      by the OV singular direction on the fly".
  H3 (subspace causality): KO of the aligned subspace reduces axis write by
      >=10% (P4143 displacement convention). H3 failure limits the claim to
      ALIGN_OBS_ONLY, does not negate H1/H2 observations.
Materials (frozen pipelines): P4246 leaf sentences '{e}是一种{c}。' (104),
partner classes g1/g2 = nearest/farthest neighbors of c in the P4252 frozen
13-class angle submatrix (deterministic); partner sentences '{e}是一种{g}。';
token-count unequal pairs excluded+counted. mu_f = P4246 strip_axes cls_axis
(rebuilt from frozen states, anchor-reproduced, L39).
Analyses:
  A1 write amount W(l; pair) = (h^f - h^g).mu_f, per layer, last column.
  A2 component decomposition: hooks capture per-head attn residual
     contributions oh(l,h) and MLP output per layer; w(l,c) = mean_pairs
     (out_c^f - out_c^g).mu_f; conservation: sum_c w vs A1 state diff
     (rel err <= 1e-3, selftest).
  A3 concentration class (fixed rule): top component |w| share of sum |w|
     at the top layer: >=0.6 CONCENTRATED / 0.4-0.6 MIXED / <0.4 DIFFUSE.
  A4 OV alignment: per head in the write band (top-10 attn-write layers),
     W_OV^h = W_O^h @ W_V^{g(h)}; left singular directions via
     SVD(A^h = W_O^h @ (U_g S_g)) since W_OV W_OV^T = A A^T exactly
     (rows of Vt orthonormal, rank 128 = head_dim); |cos(u_top, mu_f)|;
     null = 2000 random unit vectors (seed 4273), q999.
  A5 subspace KO: project out u from the aligned head's contribution,
     re-run forwards; displacement rec = (after - base) / nat with base =
     random-head KO control arm (same head count, their own top-1 OV
     directions), nat = pre-KO write amount; specific reduction
     red = 1 - rec >= 10% -> KOSUB_SUPPORT.
Gates: G-ANCHOR (angle matrix bit reproduction +-1e-6, abort on fail);
  G-ALIGN (>=1 head q999 AND in global top-10 write heads -> ALIGN_HIT
  else ALIGN_MISS); G-KOSUB (>=10% -> KOSUB_SUPPORT else KOSUB_OBS_ONLY).
Verdict: WRITE_DECOMP_{ATTN|MLP}_{CONCENTRATED|MIXED|DIFFUSE} +
  ALIGN_{HIT|MISS} + KOSUB_{SUPPORT|OBS_ONLY}. All branches legal.
stages: selftest (CPU) / smoke / main (GPU).
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4245_hierarchy_compress as P45   # noqa: E402
import p4246_hier_strip as M46           # noqa: E402
import p4252_class_atlas_map as M52      # noqa: E402

RES = os.path.join(HERE, 'result', 'p4273_write_op_decomp')
os.makedirs(RES, exist_ok=True)
SEED = 4273
LAYERS = P45.LAYERS
CHUNK = 48
WB_LO, WB_HI = 18, 40          # write band layers [18, 39]
N_PERM = 2000
ANCHOR_TOL = 1e-6
CONSERV_TOL = 1e-3
TOP_SHARE = (0.6, 0.4)
KOSUB_GATE = 0.10
N_WRITE_HEADS = 10             # global top-10 write heads for G-ALIGN
N_WRITE_BAND_LAYERS = 10       # write band = top-10 attn-write layers
N_KO_MAX = 8                   # max aligned heads to KO

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


# ------------------------------------------------------------------ anchor
def rebuild_axes():
    """Rebuild P4246 strip_axes + angle matrix anchor (bit reproduction)."""
    bundle = M46.load_bundle(M46.RES, 'glm', LAYERS - 1)
    nodes, amap = M52.node_sets(bundle)
    D, C = M52.angle_matrix(nodes, amap)
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    return D, nodes, cls_axis, dom_axis


def anchor_check():
    D, nodes, cls_axis, dom_axis = rebuild_axes()
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e} > {ANCHOR_TOL} '
                           '(pipeline break; abort, do NOT continue)')
    log(f'G-ANCHOR pass dev={dev:.3e}')
    return dev, nodes, cls_axis, dom_axis


# ------------------------------------------------------------------ materials
def build_pairs():
    """104 leaf (entity, class) pairs x 2 partner classes (nearest/farthest
    from P4252 13-class angle submatrix). Returns (pairs, sents) where each
    pair = (e, c, g, kind) with sentence pair f/g; partner kind nearest or
    farthest."""
    D, nodes, cls_axis, dom_axis = rebuild_axes()
    cls_nodes = [nd for nd in nodes if nd[0] == 'cls']
    assert len(cls_nodes) == 13
    idx = {nd[2]: i for i, nd in enumerate(cls_nodes)}
    Dc = np.zeros((13, 13))
    for i, ni in enumerate(cls_nodes):
        for j, nj in enumerate(cls_nodes):
            if i != j:
                Dc[i, j] = D[nodes.index(ni), nodes.index(nj)]
    partners = {}
    for c in idx:
        row = Dc[idx[c]].copy()
        row[idx[c]] = np.inf
        g_near = cls_nodes[int(np.argmin(row))][2]
        row[idx[c]] = -np.inf
        g_far = cls_nodes[int(np.argmax(row))][2]
        partners[c] = (g_near, g_far)
    pairs = []
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                for gi, g in enumerate(partners[c]):
                    pairs.append((e, c, g, 'near' if gi == 0 else 'far',
                                  f'{e}是一种{c}。', f'{e}是一种{g}。'))
    assert len(pairs) == 208
    return pairs, partners


def material_check(tok, pairs):
    seen = set()
    for p in pairs:
        for s in (p[4], p[5]):
            if s in seen:
                continue
            seen.add(s)
            enc = tok.encode(s, add_special_tokens=False)
            assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'
    log(f'material OK ({len(seen)} unique sentences)')


# ------------------------------------------------------------------ capture
def capture_components(model, sents, mus_t, tag):
    """Per-layer last-column capture: per-head attn contributions projected
    onto mu (per sentence mu index), MLP contribution, layer output state.
    Returns w_head (LAYERS, n, 32), w_mlp (LAYERS, n), w_state (LAYERS, n)
    float32 numpy; pair sentences kept in the same chunk (pairs adjacent)."""
    t = model.t
    n = len(sents)
    heads = model.heads
    hd = model.width // heads
    w_head = np.zeros((LAYERS, n, heads), np.float32)
    w_mlp = np.zeros((LAYERS, n), np.float32)
    w_state = np.zeros((LAYERS, n), np.float32)
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        assert bool(vb[:, -1].all())
        mu = mus_t[st:st + len(seqs)]           # (b, 4096) on GPU
        hb = []
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    wo = layer.self_attn.o_proj.weight          # (4096, 32*hd)
                    wo_last = wo[:, -128:]                       # last column row-proj
                    # per-head contribution to the last column: (b,hd)@W_o_h.T
                    # W_o_h = wo[:, h*hd:(h+1)*hd].T -> (hd, 4096)
                    head_proj = []
                    for h in range(heads):
                        zh = z[:, -1, h * hd:(h + 1) * hd]        # (b, hd)
                        Wh = wo[:, h * hd:(h + 1) * hd].T         # (hd, 4096)
                        head_proj.append((zh @ Wh * mu).sum(-1))  # (b,)
                    w_head[b, st:st + len(seqs)] = t.stack(head_proj, -1
                                                           ).float().cpu().numpy()
                    attn_out = layer.self_attn.o_proj(z)
                    pp = xb + attn_out
                    hnorm = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, hnorm)
                    mlp_out = layer.mlp.down_proj(hh)
                    w_mlp[b, st:st + len(seqs)] = (
                        (mlp_out[:, -1, :] * mu).sum(-1)).float().cpu().numpy()
                    xb = pp + mlp_out
                w_state[b, st:st + len(seqs)] = (
                    (xb[:, -1, :] * mu).sum(-1)).float().cpu().numpy()
        done += len(seqs)
        el = time.time() - t0
        log(f'{tag} capture {done}/{n} elapsed={el:.0f}s '
            f'eta={el / done * (n - done):.0f}s')
    assert np.isfinite(w_state).all()
    return w_head, w_mlp, w_state


def ga0(model, sents, mus_t):
    s1 = capture_components(model, sents[:6], mus_t[:6], 'ga0_r1')
    s2 = capture_components(model, sents[:6], mus_t[:6], 'ga0_r2')
    devs = [float(np.abs(a - b).max())
            for a, b in zip(s1, s2)]
    assert max(devs) == 0.0, f'G-A0 fail {devs}'
    return max(devs)


# ------------------------------------------------------------------ A4 OV
def ov_top_dirs(model, layers, heads_list):
    """Top left-singular direction of W_OV^h = W_O^h @ W_V^{g(h)} per head,
    computed as SVD(A^h) with A^h = W_O^h @ (U_g S_g): W_OV W_OV^T =
    W_O Vg Vg^T W_O^T = A A^T exactly (Vg rows orthonormal rank 128).
    Returns dict (layer, head) -> u (4096,) float32 on CPU."""
    t = model.t
    heads = model.heads
    hd = model.width // heads
    kv = model.groups                       # heads per kv group = 16
    out = {}
    for b in layers:
        with model.block(b) as layer:
            wo = layer.self_attn.o_proj.weight.float()      # (4096, 32*hd)
            wv = layer.self_attn.k_proj.weight.float()      # (kv*hd, 4096)
            wv_g = wv.view(-1, hd, model.width)             # (kv, hd, 4096)
            for h in heads_list:
                g = h // kv
                Wv = wv_g[g]                                # (hd, 4096)
                # SVD of Wv (hd,4096): U(hd,hd), S, Vt(hd,4096)
                U, S, Vt = t.linalg.svd(Wv, full_matrices=False)
                A = wo[:, h * hd:(h + 1) * hd] @ (U * S)    # (4096, hd)
                with t.no_grad():
                    Ua, Sa, _ = t.linalg.svd(A, full_matrices=False)
                    out[(b, h)] = Ua[:, 0].float().cpu().numpy()
    return out


def align_scores(us, mus):
    """|cos(u, mu_f)| for each head-dir against all 13 class axes."""
    out = {}
    for key, u in us.items():
        u = u / (np.linalg.norm(u) + 1e-12)
        out[key] = {c: float(abs(u @ (m / (np.linalg.norm(m) + 1e-12))))
                    for c, m in mus.items()}
    return out


def null_q999(width, mus, n=N_PERM, seed=SEED):
    """Random-unit-vector |cos| null against each class axis (seed 4273)."""
    rng = np.random.default_rng(seed)
    null = {c: [] for c in mus}
    for _ in range(n):
        v = rng.standard_normal(width)
        v /= np.linalg.norm(v)
        for c, m in mus.items():
            null[c].append(abs(v @ (m / np.linalg.norm(m))))
    return {c: float(np.quantile(np.array(v), 0.999)) for c, v in null.items()}


# ------------------------------------------------------------------ A5 KO
def capture_ko(model, sents, mus_t, ko_heads_dirs, tag):
    """Re-run forwards with the given head contributions projected out of
    their aligned direction u: contribution_h -= (contribution_h . u) u.
    Only the last column projections are needed."""
    t = model.t
    heads = model.heads
    hd = model.width // heads
    n = len(sents)
    w_state = np.zeros((LAYERS, n), np.float32)
    ko = [(b, h, t.tensor(u, device='cuda', dtype=t.float32))
          for (b, h), u in ko_heads_dirs.items()]
    ko_by_layer = {}
    for b, h, u in ko:
        ko_by_layer.setdefault(b, []).append((h, u))
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        mu = mus_t[st:st + len(seqs)]
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    attn_out = layer.self_attn.o_proj(z)
                    for h, u in ko_by_layer.get(b, []):
                        zh = z[:, -1, h * hd:(h + 1) * hd]           # (b,hd)
                        Wh = layer.self_attn.o_proj.weight[:,
                                                           h * hd:(h + 1) * hd].T
                        contrib = (zh @ Wh).float()                  # (b,4096)
                        cproj = (contrib @ u.unsqueeze(-1)) * \
                            u.unsqueeze(0)
                        attn_out[:, -1, :] -= cproj.to(attn_out.dtype)
                    pp = xb + attn_out
                    hnorm = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, hnorm)
                    xb = pp + layer.mlp.down_proj(hh)
                w_state[b, st:st + len(seqs)] = (
                    (xb[:, -1, :] * mu).sum(-1)).float().cpu().numpy()
        log(f'{tag} ko capture {st + len(seqs)}/{n}')
    return w_state


# ------------------------------------------------------------------ analysis
def analyze(w_head, w_mlp, w_state, pairs, mus, us, nulls, cls_axis):
    """Preregistered analyses. Returns report dict."""
    n_heads = w_head.shape[2]
    # A1 write amounts per pair per layer (state diff projection; the g
    # sentence is projected on the pair's f-class axis, so the diff equals
    # (h^f - h^g).mu_f exactly)
    W1 = np.zeros((LAYERS, len(pairs)), np.float32)
    st_f = w_state[:, 0::2]          # pairs adjacent: f then g
    st_g = w_state[:, 1::2]
    W1 = st_f - st_g                 # (LAYERS, 208) already mu-projected
    # NOTE: w_state projected with per-sentence mu = mu_{c_true}; g sentence
    # uses the same mu (pair's f-class axis), so diff = (h^f-h^g).mu_f. OK.

    # A2 component decomposition: mean over pairs of (comp^f - comp^g).mu_f
    wh_f, wh_g = w_head[:, 0::2, :], w_head[:, 1::2, :]
    wm_f, wm_g = w_mlp[:, 0::2], w_mlp[:, 1::2]
    w_attn = (wh_f - wh_g).mean(axis=1)          # (LAYERS, 32)
    w_mlp_m = (wm_f - wm_g).mean(axis=1)         # (LAYERS,)
    comp_sum = w_attn.sum(1, keepdims=True) + w_mlp_m[:, None]
    a1_mean = W1.mean(axis=1)                    # (LAYERS,)
    cum = np.cumsum(comp_sum[:, 0])
    cons_cum = float(np.abs(cum - a1_mean).max() /
                     (np.abs(a1_mean).max() + 1e-12))
    log(f'A2 conservation cum rel={cons_cum:.2e}')
    # layer-increment conservation: comp_sum[l] vs state diff increment
    inc = np.diff(w_state.mean(axis=1), axis=0, prepend=0)  # approx
    # (embedding layer state = layer0 output; increment conv handled by cum)

    # A3 concentration at top layer (fixed rule, preregistered)
    l_top = int(np.argmax(np.abs(comp_sum[:, 0])))
    comps = np.concatenate([w_attn[l_top], w_mlp_m[l_top:l_top + 1]])
    share = float(np.abs(comps).max() / (np.abs(comps).sum() + 1e-12))
    comp_type = 'ATTN' if int(np.argmax(np.abs(comps))) < n_heads else 'MLP'
    conc = ('CONCENTRATED' if share >= TOP_SHARE[0] else
            'MIXED' if share >= TOP_SHARE[1] else 'DIFFUSE')

    # A4 OV alignment (write band = top-10 attn-write layers)
    attn_layer_e = np.abs(w_attn).sum(1)         # (LAYERS,)
    band = list(np.argsort(-attn_layer_e[WB_LO:WB_HI])[:N_WRITE_BAND_LAYERS]
                + WB_LO)
    log(f'write band layers={band}')
    hl = [(l, h) for l in band for h in range(n_heads)]
    us_band = {k: us[k] for k in hl if k in us}
    scores = align_scores(us_band, mus)
    # global top-10 write heads by |w_attn(l,h)| within band
    flat = [(float(abs(w_attn[l, h])), l, h) for l, h in hl]
    flat.sort(reverse=True)
    top_heads = [(l, h) for _, l, h in flat[:N_WRITE_HEADS]]
    align_hits = []
    for (l, h) in top_heads:
        for c, q in nulls.items():
            if scores[(l, h)][c] > q:
                align_hits.append((l, h, c, scores[(l, h)][c], q))
    g_align = 'ALIGN_HIT' if align_hits else 'ALIGN_MISS'

    # A5 KO (if hit): KO aligned heads (up to N_KO_MAX, by |cos| desc)
    ko_report = None
    if align_hits:
        align_hits.sort(key=lambda x: -x[3])
        ko_sel = align_hits[:N_KO_MAX]
        ko_dirs = {(l, h): us[(l, h)] for (l, h, _c, _s, _q) in ko_sel}
        # KO arm: re-run all pair sentences with hit heads KO'd
        ko_state = capture_ko(model=MODEL_REF[0], sents=MODEL_REF[1],
                              mus_t=MODEL_REF[2],
                              ko_heads_dirs=ko_dirs, tag='ko_hit')
        W_after = ko_state[:, 0::2] - ko_state[:, 1::2]
        # control arm: same head count, random heads (seed 4273+7), their
        # own top-1 OV directions
        rng = np.random.default_rng(SEED + 7)
        all_h = [(l, h) for l in range(WB_LO, WB_HI) for h in range(n_heads)]
        cand = [x for x in all_h if x not in ko_dirs]
        rand_heads = [cand[i] for i in
                      rng.choice(len(cand), size=len(ko_dirs), replace=False)]
        us_rand = ov_top_dirs(MODEL_REF[0], [l for l, _ in rand_heads],
                              [h for _, h in rand_heads])
        rand_dirs = {(l, h): us_rand[(l, h)] for (l, h) in rand_heads}
        rand_state = capture_ko(model=MODEL_REF[0], sents=MODEL_REF[1],
                                mus_t=MODEL_REF[2],
                                ko_heads_dirs=rand_dirs, tag='ko_rand')
        W_rand = rand_state[:, 0::2] - rand_state[:, 1::2]
        # PREREG v1.1 (revision, registered in MEMO; v1 literal formula
        # (after-base)/nat with nat = |W|.mean mixes a between-arm
        # difference with an absolute level -> meaningless red=0.999;
        # both verdicts kept on file). Correct semantics:
        #   nat    = signed mean write amount before KO
        #   after  = signed mean write amount after aligned-head KO
        #   base   = signed mean write amount after random-head KO (control)
        #   red_abs  = (nat - after) / |nat|   -- gate criterion (H3)
        #   red_spec = (base - after) / |nat|  -- specificity vs control
        nat = float(W1[WB_LO:WB_HI].mean())
        after = float(W_after[WB_LO:WB_HI].mean())
        base = float(W_rand[WB_LO:WB_HI].mean())
        red_abs = (nat - after) / (abs(nat) + 1e-12)
        red_spec = (base - after) / (abs(nat) + 1e-12)
        rec_disp = (after - base) / (abs(nat) + 1e-12)   # P4143 displacement
        g_kosub = ('KOSUB_SUPPORT' if red_abs >= KOSUB_GATE
                   else 'KOSUB_OBS_ONLY')
        ko_report = dict(n_heads=len(ko_dirs), heads=[list(x[:2]) for x
                                                      in ko_sel],
                         nat=nat, base=base, after=after,
                         red_abs=red_abs, red_spec=red_spec,
                         rec_disp=rec_disp,
                         g_kosub=g_kosub)
        log(f'A5 KO nat={nat:.4f} base={base:.4f} after={after:.4f} '
            f'red_abs={red_abs:.4f} red_spec={red_spec:.4f}')
    verdict = (f'WRITE_DECOMP_{comp_type}_{conc}_'
               f'{g_align}_'
               f'{ko_report["g_kosub"] if ko_report else "KOSUB_NA"}')
    out = dict(a1_mean_per_layer=[float(x) for x in a1_mean],
               w_attn_top_layer=[float(x) for x in w_attn[l_top]],
               w_mlp_top=float(w_mlp_m[l_top]), top_layer=l_top,
               top_share=share, comp_type=comp_type, concentration=conc,
               cons_cum=cons_cum, band_layers=band,
               top_heads=[list(x) for x in top_heads],
               align_scores_top={f'{l},{h}': scores[(l, h)]
                                 for (l, h) in top_heads},
               nulls_q999=nulls, align_hits=[[l, h, c, s, q]
                                             for (l, h, c, s, q)
                                             in align_hits],
               g_align=g_align, ko=ko_report, verdict=verdict)
    return out, W1, w_attn, w_mlp_m


MODEL_REF = [None, None, None]


# ------------------------------------------------------------------ stages
def smoke():
    import torch as _t
    pairs, partners = build_pairs()
    dev, nodes, cls_axis, dom_axis = anchor_check()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, pairs)
    # OV dir smoke on one layer
    us = ov_top_dirs(m, [20], [0, 1])
    for k, u in us.items():
        assert u.shape == (m.width,) and np.isfinite(u).all()
    log(f'smoke OV dirs OK {list(us)[:2]}')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    t0 = time.time()
    pairs, partners = build_pairs()
    dev, nodes, cls_axis, dom_axis = anchor_check()
    cls_names = sorted(cls_axis)
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, pairs)
    # token-count alignment: pairs with unequal f/g lengths excluded+counted
    n_before = len(pairs)
    pairs_kept = []
    for p in pairs:
        lf = len(m.tok.encode(p[4], add_special_tokens=False))
        lg = len(m.tok.encode(p[5], add_special_tokens=False))
        if lf == lg:
            pairs_kept.append(p)
    n_excluded = n_before - len(pairs_kept)
    log(f'token alignment: kept={len(pairs_kept)} excluded={n_excluded} '
        f'of {n_before}')
    pairs = pairs_kept
    sents = []
    mus_t = []
    for p in pairs:
        sents += [p[4], p[5]]
        mus_t.append(cls_names.index(p[1]))
    mus_idx = mus_t
    # per-sentence mu index: f and g share the pair's f-class axis
    mu_per_sent = []
    for p in pairs:
        mu_per_sent += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(cls_axis[cls_names[i]]),
                                 dtype=_t.float32) for i in mu_per_sent]
                      ).cuda()
    dev0 = ga0(m, sents, mu_gpu)
    log(f'G-A0 dev={dev0}')
    w_head, w_mlp, w_state = capture_components(m, sents, mu_gpu, 'glm')
    log(f'capture done ({time.time() - t0:.0f}s)')
    np.savez_compressed(os.path.join(RES, 'components.npz'),
                        w_head=w_head, w_mlp=w_mlp, w_state=w_state,
                        mu_per_sent=np.array(mu_per_sent),
                        pairs=[[p[0], p[1], p[2], p[3]] for p in pairs])
    # A4 param-level OV dirs (write band computed after A2/A3 in analyze;
    # capture all band candidates' dirs here: layers 18-39 all heads)
    log('ov svd start')
    us = ov_top_dirs(m, list(range(WB_LO, WB_HI)),
                     list(range(m.heads)))
    log(f'ov svd done ({len(us)} heads)')
    MODEL_REF[0], MODEL_REF[1], MODEL_REF[2] = m, sents, mu_gpu
    nulls = null_q999(m.width, cls_axis)
    rep, W1, w_attn, w_mlp_m = analyze(w_head, w_mlp, w_state, pairs,
                                       cls_axis, us, nulls, cls_axis)
    rep['meta'] = dict(phase='p4273', seed=SEED, n_pairs=len(pairs),
                       n_pairs_before=n_before, n_excluded=n_excluded,
                       anchor_dev=dev, ga0_dev=dev0,
                       partners={k: list(v) for k, v in partners.items()},
                       elapsed=time.time() - t0)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'VERDICT {rep["verdict"]} elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(0)
    L, nh, W = 6, 4, 32

    # 1) component decomposition conservation on synthetic states
    # per-sentence component series; state = cumsum of component sums
    n_sent, n_pairs = 8, 4
    comps = rng.normal(size=(L, n_sent, nh + 1)).astype(np.float32)
    state = np.cumsum(comps, axis=0)             # (L, n, nh+1)
    # pair diff mean over pairs, per component
    cf, cg = comps[:, 0::2, :], comps[:, 1::2, :]
    w_c = (cf - cg).mean(axis=1)                 # (L, nh+1)
    sf, sg = state[:, 0::2, :], state[:, 1::2, :]
    W1 = (sf - sg).mean(axis=1).sum(-1)          # (L,)
    comp_sum = w_c.sum(axis=1)
    cum = np.cumsum(comp_sum)
    rel = float(np.abs(cum - W1).max() / (np.abs(W1).max() + 1e-12))
    assert rel <= 1e-6, f'conservation fail {rel}'
    log(f'st1 conservation OK (rel={rel:.2e})')

    # 2) concentration classification three cells
    def classify(vals):
        share = float(np.abs(vals).max() / (np.abs(vals).sum() + 1e-12))
        return ('CONCENTRATED' if share >= 0.6 else
                'MIXED' if share >= 0.4 else 'DIFFUSE'), share
    assert classify([10.0, 1.0, 1.0, 1.0])[0] == 'CONCENTRATED'
    assert classify([5.0, 4.0, 1.5, 1.5])[0] == 'MIXED'
    assert classify([2.0, 2.0, 2.0, 2.0])[0] == 'DIFFUSE'
    log('st2 concentration cells OK')

    # 3) token-count exclusion branch (synthetic)
    lens = [(3, 3), (3, 4), (4, 4), (5, 6)]
    keep = [i for i, (a, b) in enumerate(lens) if a == b]
    assert keep == [0, 2]
    log('st3 token exclusion OK')

    # 4) OV left-singular direction identity: SVD(A) left vec == SVD(Wo@Wv)
    #    left vec, on small random matrices with the real shapes
    #    (hidden=16, head_dim=8, GQA group block W_V^g is (hd, hidden))
    Wo = rng.normal(size=(16, 8))                # (hidden, hd) = W_O^h
    Wv = rng.normal(size=(8, 16))                # (hd, hidden) = W_V^g
    U, S, Vt = np.linalg.svd(Wv, full_matrices=False)
    A = Wo @ (U * S)                             # (hidden, hd)
    u1 = np.linalg.svd(A, full_matrices=False)[0][:, 0]
    WOV = Wo @ Wv                                 # (hidden, hidden)
    u2 = np.linalg.svd(WOV, full_matrices=False)[0][:, 0]
    d = min(abs(float(u1 @ u2)), abs(float(-u1 @ u2)))
    assert d > 0.9999, f'OV identity fail {d}'
    log('st4 OV SVD identity OK')

    # 5) null q999 scale: random unit vectors vs fixed axis in width 4096
    mus = {'x': rng.standard_normal(4096)}
    nq = null_q999(4096, mus, n=500, seed=5)
    assert 0.001 < nq['x'] < 0.15, nq
    log(f'st5 null scale OK (q999={nq["x"]:.4f})')

    # 6) anchor abort branch
    try:
        def fake():
            D = np.full((18, 18), 0.5)
            Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
            dev = float(np.abs(D - Df).max())
            if dev > ANCHOR_TOL:
                raise RuntimeError('G-ANCHOR FAIL (synthetic)')
        saved = rebuild_axes
        globals()['rebuild_axes'] = fake
        try:
            anchor_check()
            raise AssertionError('anchor abort did not trigger')
        except RuntimeError as e:
            assert 'G-ANCHOR' in str(e)
        finally:
            globals()['rebuild_axes'] = saved
        log('st6 anchor abort branch OK')
    except Exception as e:
        globals()['rebuild_axes'] = rebuild_axes
        raise

    # 7) KO projection zeroing: contribution projected out of u loses its
    #    u-component exactly
    u = rng.standard_normal(32)
    u /= np.linalg.norm(u)
    c = rng.standard_normal(32)
    c2 = c - (c @ u) * u
    assert abs(float(c2 @ u)) < 1e-10
    log('st7 KO projection OK')

    # 8) build_pairs structure (partner derivation deterministic, 208 pairs)
    pairs, partners = build_pairs()
    assert len(pairs) == 208
    kinds = set(p[3] for p in pairs)
    assert kinds == {'near', 'far'}
    for p in pairs:
        assert p[2] in partners[p[1]]
    log('st8 pairs structure OK')
    log('selftest ALL PASS')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
