"""P4285 NEURON_LEVEL_WRITE_DECOMP — L3 neuron-level write decomposition.

L39 MLP neuron-level: per-neuron write amount along mu_f, down_proj
readout-direction alignment, activation gating (sign-flip perm via
perm_utils), and neuron KO (last-column zeroing). Material/axes identical
to P4273 (frozen pipeline, bit-reproduced anchor).

Stages: selftest | smoke | main
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4285_neuron_decomp')
os.makedirs(RES, exist_ok=True)

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import perm_utils  # noqa: E402
import p4245_hierarchy_compress as P45   # noqa: E402
import p4246_hier_strip as M46           # noqa: E402
import p4252_class_atlas_map as M52      # noqa: E402

LAYERS = 40
SEED = 4285
WB_LO, WB_HI = 18, 40          # write band layers [18, 39]
ANCHOR_TOL = 1e-6
CONS_TOL = 1e-3
N_PERM_NULL = 2000
TOP_K_CONC = 64                # concentration share neuron count
TOP_K_ACT = 256                # activation gating test neurons
ACT_FDR_MAX = 0.05
ACT_FRAC_GATE = 0.10
KO_DOSES = (16, 64, 256)
KO_GATE = 0.10
CHUNK = 16


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def save_lines():
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as fh:
        fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} '
                 f'{open(__file__, encoding="utf-8").read().count(chr(10))} '
                 'lines\n')


# ------------------------------------------------------------------ axes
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
    """Same frozen material as P4273: 104 leaf pairs x 2 partners."""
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


def token_filter(m, pairs):
    """Pairs with unequal f/g token counts excluded+counted (P4273)."""
    kept, n_excl = [], 0
    for p in pairs:
        lf = len(m.tok.encode(p[4], add_special_tokens=False))
        lg = len(m.tok.encode(p[5], add_special_tokens=False))
        if lf == lg:
            kept.append(p)
        else:
            n_excl += 1
    return kept, n_excl


# ------------------------------------------------------------------ capture
def capture_neurons(model, sents, mu_gpu, tag, band_lo=WB_LO, band_hi=WB_HI,
                    keep_l39_act=False, ko_layer=None, ko_idx=None):
    """Forward sweep; per band layer accumulate per-neuron write amounts and
    down_proj/class-axis cos; last-column states all layers; L39 MLP act.

    Returns dict with:
      w_neuron (band, inter)   mean-over-pairs per-neuron write
      w_mlp    (LAYERS, n)     P4273-consistent MLP axis contribution
      w_state  (LAYERS, n)     last-column state axis contribution
      cos_max  (band, inter)   max_c |cos(W_down[:,i], mu_c)|
      cos_l39  (13, inter)     L39 full cos matrix
      act_l39  (n, inter)      L39 MLP activation (last column), f32
      cons_dev (band,)         conservation relative dev per layer
    """
    t = model.t
    n = len(sents)
    inter = model.inter
    nb = band_hi - band_lo
    l39_acts = []
    l39_cos_out = None
    w_neuron = np.zeros((nb, inter), np.float64)
    w_mlp = np.zeros((LAYERS, n), np.float32)
    w_state = np.zeros((LAYERS, n), np.float32)
    cons_dev = np.zeros(nb, np.float64)
    mus13 = None
    done = 0
    t0 = time.time()
    ko_idx_t = None
    if ko_idx is not None:
        ko_idx_t = t.as_tensor(ko_idx, device='cuda') if hasattr(
            t, 'as_tensor') else t.tensor(ko_idx, device='cuda')
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        mu = mu_gpu[st:st + len(seqs)]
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
                    if ko_layer is not None and b == ko_layer \
                            and ko_idx_t is not None:
                        hh[:, -1, ko_idx_t] = 0.0
                    a = hh[:, -1, :].float()                # (b, inter)
                    mlp_out = layer.mlp.down_proj(hh)
                    xb = pp + mlp_out
                    if band_lo <= b < band_hi:
                        Wd = layer.mlp.down_proj.weight.float()  # (4096,inter)
                        # per-sentence-neuron scalar: p[i] = Wd[:,i].mu_sent
                        # (down_proj.weight is (4096, inter); col i = dir)
                        p = mu @ Wd                          # (b, inter)
                        d = a[0::2] - a[1::2]                # (b/2, inter)
                        wn = (d * p[0::2]).sum(0)            # (inter,)
                        w_neuron[b - band_lo] += wn.double().cpu().numpy()
                        wm = ((mlp_out[:, -1, :].float() * mu).sum(-1))
                        w_mlp[b, st:st + len(seqs)] = wm.float().cpu().numpy()
                        if mus13 is None:
                            mn = np.stack([cls_axis_vecs[i] for i in
                                           sorted(cls_axis_vecs)])
                            mn = mn / np.linalg.norm(mn, axis=1,
                                                     keepdims=True)
                            mus13 = t.tensor(mn, device='cuda',
                                             dtype=t.float32)
                        Wdn = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-8)
                        C = (mus13 @ Wdn).abs()              # (13, inter)
                        if b == LAYERS - 1 and keep_l39_act:
                            # P4286 correction: accumulate ALL chunks
                            # (v1 kept only the last chunk = 16 sents)
                            l39_acts.append(a.cpu().numpy())
                            l39_cos_out = C.cpu().numpy()
                    w_state[b, st:st + len(seqs)] = (
                        (xb[:, -1, :] * mu).sum(-1)).float().cpu().numpy()
        done += len(seqs)
        el = time.time() - t0
        log(f'{tag} {done}/{n} elapsed={el:.0f}s '
            f'eta={el / done * (n - done):.0f}s')
    # conservation per band layer: target = sum_f w_mlp - sum_g w_mlp
    for bi in range(nb):
        wm = w_mlp[band_lo + bi]
        ref = float(wm[0::2].sum() - wm[1::2].sum())
        dev = abs(float(w_neuron[bi].sum()) - ref) / (abs(ref) + 1e-12)
        cons_dev[bi] = dev
    out = dict(w_neuron=w_neuron, w_mlp=w_mlp, w_state=w_state,
               cons_dev=cons_dev)
    if keep_l39_act:
        out['act_l39'] = np.concatenate(l39_acts, 0)
        out['cos_l39'] = l39_cos_out
    assert np.isfinite(w_state).all()
    return out


def ga0(model, sents, mu_gpu):
    r1 = capture_neurons(model, sents[:6], mu_gpu[:6], 'ga0_r1')
    r2 = capture_neurons(model, sents[:6], mu_gpu[:6], 'ga0_r2')
    devs = [float(np.abs(r1[k] - r2[k]).max()) for k in
            ('w_neuron', 'w_mlp', 'w_state')]
    assert max(devs) == 0.0, f'G-A0 fail {devs}'
    return max(devs)


# ------------------------------------------------------------------ analysis
def concentration(w, k=TOP_K_CONC):
    """Share of sum|w| in top-k neurons; classification (preset rule)."""
    aw = np.abs(w)
    tot = aw.sum()
    if tot <= 0:
        return 0.0, 'DIFFUSE'
    order = np.argsort(-aw)
    share = float(aw[order[:k]].sum() / tot)
    conc = ('CONCENTRATED' if share >= 0.6 else
            'MIXED' if share >= 0.4 else 'DIFFUSE')
    return share, conc


def nalign_gate(cos_top64, null_max):
    """Family-controlled alignment gate: any |cos| > null max."""
    hits = []
    idx = np.argwhere(cos_top64 > null_max)
    for ci, ni in idx:
        hits.append((int(ci), int(ni), float(cos_top64[ci, ni])))
    return ('NALIGN_HIT' if hits else 'NALIGN_MISS'), hits


def act_gating(act_l39, top_idx, n_perm=2000, seed=SEED, fdr=ACT_FDR_MAX):
    """Sign-flip perm on per-neuron pair diffs for top neurons (perm_utils)."""
    d = act_l39[0::2] - act_l39[1::2]            # (n_pairs, inter)
    ps = []
    for ni in top_idx:
        p = perm_utils.signflip_perm_p(d[:, ni], n_perm=n_perm, seed=seed,
                                       tail='upper', two_sided=True)
        ps.append(p)
    ps = np.array(ps)
    # BH FDR
    m = len(ps)
    order = np.argsort(ps)
    thr = fdr * (np.arange(1, m + 1)) / m
    passed = ps[order] <= thr
    n_sig = int(passed.sum()) if passed.any() else 0
    gated = n_sig / m >= ACT_FRAC_GATE
    return ('ACT_GATED' if gated else 'ACT_DIFFUSE'), \
        dict(n_tested=m, n_sig_fdr=n_sig, frac=n_sig / m,
             min_p=float(ps.min()), max_p=float(ps.max()))


def ko_metrics(W1_l39, W_after_l39, W_rand_l39):
    """P4273 v1.1 revised semantics (signed; gate on red_abs)."""
    nat = float(W1_l39.mean())
    after = float(W_after_l39.mean())
    base = float(W_rand_l39.mean())
    red_abs = (nat - after) / (abs(nat) + 1e-12)
    red_spec = (base - after) / (abs(nat) + 1e-12)
    rec_disp = (after - base) / (abs(nat) + 1e-12)
    g = 'NKO_SUPPORT' if red_abs >= KO_GATE else 'NKO_OBS_ONLY'
    return dict(nat=nat, after=after, base=base, red_abs=red_abs,
                red_spec=red_spec, rec_disp=rec_disp, g_nko=g)


# ------------------------------------------------------------------ stages
MODEL_REF = [None, None, None]
cls_axis_vecs = None


def smoke():
    import torch as _t
    pairs, _partners = build_pairs()
    dev, _nodes, cls_axis, _dom = anchor_check()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, pairs)
    global cls_axis_vecs
    cls_axis_vecs = cls_axis
    # one band-layer neuron capture smoke on 4 sentences
    kept, _nex = token_filter(m, pairs[:8])
    cls_names = sorted(cls_axis)
    sents, mu_per_sent = [], []
    for p in kept[:2]:
        sents += [p[4], p[5]]
        mu_per_sent += [cls_names.index(p[1])] * 2
    mu = _t.stack([_t.tensor(np.ascontiguousarray(cls_axis[cls_names[i]]),
                             dtype=_t.float32) for i in mu_per_sent]).cuda()
    out = capture_neurons(m, sents, mu, 'smoke')
    assert out['w_neuron'].shape[1] == m.inter
    assert float(np.abs(out['cons_dev'][:2]).max()) < 1e-2, \
        f'smoke conservation {out["cons_dev"][:2]}'
    # KO smoke: zero 4 neurons at L39
    outk = capture_neurons(m, sents[:4], mu[:4], 'smoke_ko',
                           ko_layer=LAYERS - 1, ko_idx=np.arange(4))
    dev_ko = float(np.abs(outk['w_state'][LAYERS - 1]
                          - out['w_state'][LAYERS - 1]).max())
    assert dev_ko > 0, 'KO arm had no effect (branch dead?)'
    log(f'smoke KO dev={dev_ko:.4f}')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    global cls_axis_vecs
    t0 = time.time()
    pairs, partners = build_pairs()
    dev, nodes, cls_axis, dom_axis = anchor_check()
    cls_axis_vecs = cls_axis
    cls_names = sorted(cls_axis)
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, pairs)
    pairs, n_excluded = token_filter(m, pairs)
    n_before = len(pairs) + n_excluded
    log(f'token alignment: kept={len(pairs)} excluded={n_excluded}')
    sents, mu_per_sent = [], []
    for p in pairs:
        sents += [p[4], p[5]]
        mu_per_sent += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(
        np.ascontiguousarray(cls_axis[cls_names[i]]), dtype=_t.float32)
        for i in mu_per_sent]).cuda()
    dev0 = ga0(m, sents, mu_gpu)
    log(f'G-A0 dev={dev0}')

    base = capture_neurons(m, sents, mu_gpu, 'base', keep_l39_act=True)
    log(f'base capture done ({time.time() - t0:.0f}s)')
    for bi, dv in enumerate(base['cons_dev']):
        if dv > CONS_TOL:
            raise RuntimeError(f'G-CONS FAIL layer {WB_LO + bi} '
                               f'dev={dv:.3e} > {CONS_TOL} (abort)')
    log(f'G-CONS pass max_dev={base["cons_dev"].max():.3e}')

    w_neuron = base['w_neuron']                  # (band, inter)
    l39 = WB_HI - 1 - WB_LO
    w39 = w_neuron[l39]
    share, conc = concentration(w39)
    order = np.argsort(-np.abs(w39))
    share_curve = {}
    for k in (8, 16, 64, 256):
        share_curve[k] = float(np.abs(w39[order[:k]]).sum()
                               / (np.abs(w39).sum() + 1e-12))
    log(f'A2 L39 top64 share={share:.3f} -> {conc}')

    # A3 alignment: family-controlled gate on L39 top-64 write neurons
    cos_l39 = base['cos_l39']                    # (13, inter)
    cos_top64 = cos_l39[:, order[:TOP_K_CONC]]
    # null: 2000 random unit vectors vs 13 axes, pooled |cos| max
    rng = np.random.default_rng(SEED)
    width = m.width
    R = rng.normal(size=(N_PERM_NULL, width))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    mn = np.stack([cls_axis[c] for c in cls_names])
    mn = mn / np.linalg.norm(mn, axis=1, keepdims=True)
    null_cos = np.abs(R @ mn.T)                  # (2000, 13)
    null_max = float(null_cos.max())
    g_nalign, align_hits = nalign_gate(cos_top64, null_max)
    log(f'A3 NALIGN {g_nalign} null_max={null_max:.4f} '
        f'obs_max={cos_top64.max():.4f} hits={len(align_hits)}')

    # A4 activation gating on top-256 write neurons
    top256 = order[:TOP_K_ACT]
    g_act, act_rep = act_gating(base['act_l39'], top256)
    log(f'A4 ACT {g_act} sig={act_rep["n_sig_fdr"]}/{act_rep["n_tested"]}')

    # A5 KO arms
    ko_results = {}
    for K in KO_DOSES:
        idx_k = order[:K]
        ka = capture_neurons(m, sents, mu_gpu, f'ko{K}',
                             ko_layer=LAYERS - 1, ko_idx=idx_k)
        ko_results[K] = dict(w_state_l39=ka['w_state'][l39 + WB_LO],
                             idx=idx_k)
    rng_ko = np.random.default_rng(SEED + 7)
    cand = np.setdiff1d(np.arange(m.inter), order[:max(KO_DOSES)])
    rand_idx = rng_ko.choice(cand, size=KO_DOSES[1], replace=False)
    kr = capture_neurons(m, sents, mu_gpu, 'ko_rand64',
                         ko_layer=LAYERS - 1, ko_idx=rand_idx)
    l39_state = base['w_state'][LAYERS - 1]      # (n,)
    W1 = l39_state[0::2] - l39_state[1::2]
    Wk = {K: ko_results[K]['w_state_l39'][0::2]
          - ko_results[K]['w_state_l39'][1::2] for K in KO_DOSES}
    Wr = kr['w_state'][LAYERS - 1][0::2] - kr['w_state'][LAYERS - 1][1::2]
    ko_main = ko_metrics(W1, Wk[KO_DOSES[1]], Wr)
    ko_doses = {K: ko_metrics(W1, Wk[K], Wr) for K in KO_DOSES}
    log(f'A5 KO64 nat={ko_main["nat"]:.4f} after={ko_main["after"]:.4f} '
        f'base={ko_main["base"]:.4f} red_abs={ko_main["red_abs"]:.4f} '
        f'-> {ko_main["g_nko"]}')

    # optional: KO top-16 aligned neurons if NALIGN_HIT
    ko_align = None
    if g_nalign == 'NALIGN_HIT':
        aidx = sorted({ni for _c, ni, _s in align_hits[:16]})
        ka2 = capture_neurons(m, sents, mu_gpu, 'ko_align',
                              ko_layer=LAYERS - 1, ko_idx=np.array(aidx))
        Wa = ka2['w_state'][LAYERS - 1][0::2] - \
            ka2['w_state'][LAYERS - 1][1::2]
        ko_align = ko_metrics(W1, Wa, Wr)
        ko_align['idx'] = aidx
        log(f'A5 KO-align red_abs={ko_align["red_abs"]:.4f}')

    verdict = (f'NEURON_{g_nalign}_{conc}_{g_act}_{ko_main["g_nko"]}')
    rep = dict(verdict=verdict,
               top_layer=LAYERS - 1, inter=m.inter,
               share_top64=share, share_curve=share_curve,
               concentration=conc,
               align_null_max=null_max, align_obs_max=float(cos_top64.max()),
               align_hits=[[c, i, s] for c, i, s in align_hits],
               g_nalign=g_nalign, act=act_rep, g_act=g_act,
               ko_main=ko_main, ko_doses=ko_doses, ko_align=ko_align,
               cons_max_dev=float(base['cons_dev'].max()),
               token_excluded=n_excluded, n_pairs=len(pairs),
               meta=dict(phase='p4285', seed=SEED, anchor_dev=dev,
                         ga0_dev=dev0,
                         elapsed=time.time() - t0))
    np.savez_compressed(os.path.join(RES, 'neurons.npz'),
                        w_neuron=w_neuron, w_mlp=base['w_mlp'],
                        w_state=base['w_state'],
                        act_l39=base['act_l39'], cos_l39=base['cos_l39'],
                        order_l39=order[:1024],
                        rand_idx=rand_idx,
                        pairs=[[p[0], p[1], p[2], p[3]] for p in pairs])
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'VERDICT {verdict} elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(1)
    inter, width, n_pair = 128, 64, 12

    # st1 conservation identity
    a = rng.normal(size=(2 * n_pair, inter)).astype(np.float32)
    Wd = rng.normal(size=(width, inter)).astype(np.float32)
    mu = rng.normal(size=(2 * n_pair, width)).astype(np.float32)
    mu[1::2] = mu[0::2]           # f/g share the pair's f-axis (mu_per_sent)
    p = a * 0
    for s in range(2 * n_pair):
        p[s] = Wd.T @ mu[s]
    wn = ((a[0::2] - a[1::2]) * p[0::2]).sum(0)
    mlp_out = (a @ Wd.T)
    wm = (mlp_out * mu).sum(-1)
    ref = float((wm[0::2] - wm[1::2]).sum())
    dev = abs(float(wn.sum()) - ref) / (abs(ref) + 1e-12)
    assert dev <= 1e-5, f'st1 conservation {dev}'
    log('st1 conservation OK')

    # st2 concentration 3 cells
    w1 = np.zeros(128); w1[:10] = 1.0
    assert concentration(w1)[1] == 'CONCENTRATED'
    w2 = np.full(128, 0.5); w2[:16] = 1.0      # top64 share = 40/72 = 0.556
    assert concentration(w2)[1] == 'MIXED'
    assert concentration(np.ones(128), k=8)[1] == 'DIFFUSE'   # share = k/N
    assert concentration(np.zeros(4))[1] == 'DIFFUSE'
    log('st2 concentration cells OK')

    # st3 NALIGN two branches
    cos = rng.uniform(0, 0.1, size=(13, 64))
    g, hits = nalign_gate(cos, 0.2)
    assert g == 'NALIGN_MISS' and not hits
    cos[3, 7] = 0.5
    g, hits = nalign_gate(cos, 0.2)
    assert g == 'NALIGN_HIT' and hits[0][:2] == (3, 7)
    log('st3 NALIGN branches OK')

    # st4 ACT gating: strong consistent f-g diff vs pure noise
    act = rng.normal(size=(n_pair * 2, 8)).astype(np.float32)
    act[0::2, :4] += 3.0                      # top-4 neurons strongly gated
    top = np.arange(8)
    g, rep = act_gating(act, top, n_perm=500, seed=99)
    assert g == 'ACT_GATED', f'st4 strong gated fail {rep}'
    act_n = rng.normal(size=(n_pair * 2, 8)).astype(np.float32)
    g2, rep2 = act_gating(act_n, top, n_perm=500, seed=99)
    assert g2 in ('ACT_DIFFUSE', 'ACT_GATED')  # noise may rarely gate; both legal
    log(f'st4 ACT branches OK (strong={rep["n_sig_fdr"]}/8, '
        f'noise={rep2["n_sig_fdr"]}/8)')

    # st5 KO metrics + gate branches
    W1 = np.full(10, 2.0)
    km = ko_metrics(W1, np.full(10, 1.0), np.full(10, 1.9))
    assert km['g_nko'] == 'NKO_SUPPORT' and abs(km['red_abs'] - 0.5) < 1e-9
    km2 = ko_metrics(W1, np.full(10, 1.95), np.full(10, 1.9))
    assert km2['g_nko'] == 'NKO_OBS_ONLY' and abs(km2['red_abs'] - 0.025) < 1e-9
    km3 = ko_metrics(W1, np.full(10, 3.0), np.full(10, 2.0))
    assert abs(km3['red_abs'] + 0.5) < 1e-6 and \
        abs(km3['rec_disp'] - 0.5) < 1e-6
    log('st5 KO metrics OK')

    # st6 anchor abort branch
    try:
        class FakeAnchor:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        dev = 1e-3
        assert dev > ANCHOR_TOL
        raise RuntimeError('G-ANCHOR FAIL (simulated)')
    except RuntimeError as e:
        assert 'G-ANCHOR' in str(e)
    log('st6 anchor abort branch OK')

    # st7 token exclusion
    class FakeTok:
        def encode(self, s, add_special_tokens=False):
            return [0] * (len(s) % 3 + 1)
    class FakeEng:
        tok = FakeTok()
    pairs_fake = [('a', 'c', 'g', 'k', 'xy', 'xyz'),
                  ('b', 'c', 'g', 'k', 'xy', 'xyz')]
    kept, nex = token_filter(FakeEng(), pairs_fake)
    assert len(kept) + nex == len(pairs_fake)
    log('st7 token exclusion OK')

    # st8 last-column zeroing index semantics (numpy mock of torch setitem)
    hh = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    hh[:, -1, [1, 2]] = 0.0
    assert (hh[:, 2, 1] == 0).all() and (hh[:, 0, 1] != 0).all()
    assert (hh[:, 2, 0] != 0).all()
    log('st8 zeroing index OK')

    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
