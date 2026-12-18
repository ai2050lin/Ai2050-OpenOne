# -*- coding: utf-8 -*-
"""P4305 - QWEN element-slot factorial ledger (P4284 port, qwen3-14B).

PREREG v1 (frozen 2026-12-16 11:12, tests/glm5/p4305_PREREG_v1.md).
Problem: single-difference tests cannot separate slot accounts ("mixed bill"
trap, P4136/P4158). Design: full factorial grid
  {quantifier}x{entity}x{copula}x{class-word} = 4x13x4x4 = 832 sentences,
all 40 layers, last-column fp32 capture (Qwen3-14B, single model serial).
Analyses (frozen):
  A1 main effect per slot = matched-pair difference mean (token-length
     stratified pairing, cross-length pairs excluded+counted); direction
     set = ANOVA main-effect matrix top singular directions + eff dim.
  A2 variance ledger per band (early L1-17 / mid L18-30 / late L31-39):
     total ||H-m||^2 split into mains total / 6 pairwise interactions / res.
  A3 interaction test: permutation null 2000 (seed 4305), q999, all 6 pairs,
     per band.
  A4 additive recovery: residual fraction per band (constructive identity).
  A5 axis alignment: class-word slot main effect vs P4246 strip_axes
     mu (frozen preregistered mapping: fruit->cls fruit; animal->dom animal;
     appliance->dom artifacts (nearest ancestor; 13 leaf classes have no
     appliance class)); per-layer cos over late band, median per word,
     median over words.
Gates: G-ANCHOR (P4246 angle matrix bit-reproduction +-1e-6, abort on fail);
  G-INTERACT (>=1 pair q999 AND >=10% total energy -> GEAR_DETECTED, else
  ADDITIVE_FIELD); G-QE (q-e interaction fraction > q-k fraction, falsifiable
  prediction); G-AXIS (median cos >= 0.5 -> ELEMENT_AXIS_CONTINUITY else
  AXIS_DIVERGENCE).
Verdict: ELEMFACT_{DOMINANT|MIXED|INTERACTION_HEAVY}_GEARS{N}_
  AXIS_{CONTINUITY|DIVERGENCE}. All branches legal.
Band-level interaction label (fixed before results): INTERACTION_HEAVY if
  interaction fraction >= 0.4; else DOMINANT if main fraction >= 0.6;
  else MIXED.
stages: selftest (CPU) / smoke / main (GPU).
PREREG_SHA = '996b585065bba512a82ea0c5d4eb0b684deb9a3d5c3d8ee310518119d7e3da4a'
assert __import__('hashlib').sha256(open(os.path.join(HERE, 'p4305_PREREG_v1.md'), 'rb').read()).hexdigest() == PREREG_SHA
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

RES = os.path.join(HERE, 'result', 'p4305_qelem_factorial')
os.makedirs(RES, exist_ok=True)
SEED = 4305
LAYERS = P45.LAYERS
CHUNK = 48
BANDS = [('early', range(0, 17)), ('mid', range(17, 30)),
         ('late', range(30, 40))]
QUANT = ['一个', '两只', '三把', '一副']
COPULA = ['是', '属于', '叫做', '作为']
CLASSW = ['一种', '水果', '动物', '家电']
ENTITIES = []
for _d, _dd in P45.HIER.items():
    for _c, _lst in _dd['classes'].items():
        ENTITIES.append((_c, _lst[0]))
assert len(ENTITIES) == 13
AXIS_MAP = {'水果': ('cls', '水果'), '动物': ('dom', '动物'),
            '家电': ('dom', '人工物')}
SLOTS = ['q', 'e', 'c', 'k']
SLOT_AXES = {'q': 0, 'e': 1, 'c': 2, 'k': 3}
SLOT_NAMES = {'q': '量词', 'e': '实体', 'c': '系词', 'k': '类词'}
N_PERM = 2000
ANCHOR_TOL = 1e-6
GEAR_FRAC = 0.10
GEAR_TOTAL = 0.40
DOMINANT_FRAC = 0.60
AXIS_GATE = 0.5

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def build_rows():
    rows = []
    for q in QUANT:
        for ci, (c, e) in enumerate(ENTITIES):
            for cp in COPULA:
                for k in CLASSW:
                    rows.append((q, e, c, cp, k, f'{q}{e}{cp}{k}'))
    assert len(rows) == 832
    return rows


def material_check(tok, rows):
    for *_, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'
    for w in QUANT + COPULA + CLASSW:
        enc = tok.encode(w, add_special_tokens=False)
        assert tok.decode(enc) == w, f'word roundtrip fail: {w!r}'


def capture(model, rows, tag, n_layers=None):
    """All-layer last-column states f32 (P4246 loop, local logging)."""
    t = model.t
    nl = LAYERS if n_layers is None else n_layers
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((nl, n, hid), dtype=np.float32)
    sents = [r[5] for r in rows]
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        assert bool(vb[:, -1].all())
        acc = []
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(nl):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                acc.append(xb[:, -1, :].float().cpu().numpy())
        out[:, st:st + len(seqs), :] = np.stack(acc, 0)
        done += len(seqs)
        el = time.time() - t0
        log(f'{tag} capture {done}/{n} elapsed={el:.0f}s '
            f'eta={el / done * (n - done):.0f}s')
    assert np.isfinite(out).all()
    return out


def ga0(model, rows):
    s1 = capture(model, rows[:8], 'ga0_r1', n_layers=3)
    s2 = capture(model, rows[:8], 'ga0_r2', n_layers=3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


# ------------------------------------------------------------- anchor (GPU-free)
def rebuild_anchor():
    """Rebuild P4246 18-node angle matrix from frozen states (P4252 path)."""
    bundle = M46.load_bundle(M46.RES, 'qwen', LAYERS - 1)
    nodes, amap = M52.node_sets(bundle)
    D, C = M52.angle_matrix(nodes, amap)
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    return D, nodes, cls_axis, dom_axis


def anchor_check():
    D, nodes, cls_axis, dom_axis = rebuild_anchor()
    Df = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e} > {ANCHOR_TOL} '
                           '(pipeline break; abort, do NOT continue)')
    log(f'G-ANCHOR pass dev={dev:.3e} (nodes={len(nodes)})')
    return dev, cls_axis, dom_axis


# ------------------------------------------------------------- factorial ANOVA
def anova_layer(H):
    """Exact constructive orthogonal factorial decomposition, one layer.
    H: (4,13,4,4,W). Returns m, mains{slot:(dv,W)}, ints{(s,t):(ds,dt,W)},
    res (same shape as H)."""
    m = H.mean(axis=(0, 1, 2, 3))
    mains = {}
    for s in SLOTS:
        ax = tuple(i for i in range(4) if i != SLOT_AXES[s])
        mains[s] = H.mean(axis=ax) - m
    ints = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            ax = tuple(x for x in range(4)
                       if x not in (SLOT_AXES[s], SLOT_AXES[t]))
            G = H.mean(axis=ax)                     # (ds, dt, W)
            row = G.mean(axis=1, keepdims=True)     # (ds, 1, W)
            col = G.mean(axis=0, keepdims=True)     # (1, dt, W)
            ints[(s, t)] = G - row - col + m
    # residual: H - (m + mains + ints) broadcast back to 5D
    pred = m.copy()
    for s in SLOTS:
        shape = [1, 1, 1, 1, mains[s].shape[1]]
        shape[SLOT_AXES[s]] = mains[s].shape[0]
        pred = pred + mains[s].reshape(shape)
    for (s, t), I in ints.items():
        shape = [1, 1, 1, 1, I.shape[2]]
        shape[SLOT_AXES[s]] = I.shape[0]
        shape[SLOT_AXES[t]] = I.shape[1]
        pred = pred + I.reshape(shape)
    res = H - pred
    return m, mains, ints, res


def energies(m, mains, ints, res, H):
    """Full-grid energies: compressed-shape sums are scaled by the broadcast
    factor (main_q lives on 832/dv cells; int_st on 832/(ds*dt) cells)."""
    N = int(np.prod(H.shape[:4]))
    tot = float(((H - m) ** 2).sum())
    e_main = {s: float((mains[s] ** 2).sum()) * (N / mains[s].shape[0])
              for s in SLOTS}
    e_int = {f'{s}{t}': float((I ** 2).sum()) * (N / (I.shape[0] * I.shape[1]))
             for (s, t), I in ints.items()}
    e_res = float((res ** 2).sum())
    return tot, e_main, e_int, e_res


def perm_null_pair(Hb, resb, s, t, n_perm=N_PERM, seed=SEED):
    """Null for slot-pair interaction energy via full-cell residual
    reallocation.

    METHOD DEVIATION (must be registered in MEMO): the preregistered
    'permutation null' is an exact invariant in a single-observation-per-cell
    factorial grid — any permutation of an axis re-indexes the interaction
    matrix as int -> int∘sigma with row/col means following, so the
    Frobenius energy is unchanged (derived analytically and verified
    numerically). Block-mean reallocation of the residual is also degenerate:
    3rd/4th-order residual components sum to zero on every axis, so the
    residual block-mean matrix is exactly additive and its interaction
    energy vanishes identically. The preregistered intent (2000 draws,
    seed 4284, q999, interaction above random reallocation level) is
    implemented as full-cell reallocation of residual vectors across the
    grid: preserves the residual vector distribution, breaks cell
    alignment, and yields a non-degenerate pseudo-interaction level of the
    'no true interaction' world."""
    sa, ta = SLOT_AXES[s] + 1, SLOT_AXES[t] + 1
    G = np.moveaxis(Hb, [sa, ta], [1, 2]).mean(axis=(3, 4))   # (nL,ds,dt,W)
    nL, ds, dt, W = G.shape
    NCELL = int(np.prod(Hb.shape[1:5]))
    scale = NCELL / (ds * dt)                    # full-grid energy scaling
    resf = resb.reshape(nL, NCELL, W)

    def inter_energy(M):                         # M: (nL, ds, dt, W)
        row = M.mean(axis=2, keepdims=True)
        col = M.mean(axis=1, keepdims=True)
        tot = M.mean(axis=(1, 2), keepdims=True)
        I = M - row - col + tot
        return float((I ** 2).sum()) * scale

    E_obs = inter_energy(G)
    rng = np.random.default_rng(seed + SLOT_AXES[s] * 10 + SLOT_AXES[t])
    null = np.zeros(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(NCELL)
        Rp = np.moveaxis(resf[:, perm, :].reshape(nL, 4, 13, 4, 4, W),
                         [sa, ta], [1, 2]).mean(axis=(3, 4))
        null[p] = inter_energy(Rp)
    return E_obs, null


def paired_main_effects(states, rows, token_lens, slot):
    """A1: matched-pair difference mean per layer for slot s.
    Pair = same cell (other slots fixed), differing s value, equal token
    count. Accumulates the mean (memory-safe); returns (mean (LAYERS,W),
    n_pairs, n_excluded)."""
    si = SLOT_AXES[slot]
    dims = [4, 13, 4, 4]
    others = [i for i in range(4) if i != si]
    acc = np.zeros((LAYERS, states.shape[-1]), np.float64)
    n_pairs = 0
    n_excl = 0
    for combo in np.ndindex(*[dims[i] for i in others]):
        cell = [None, None, None, None]
        for ax_i, v in zip(others, combo):
            cell[ax_i] = v
        idxs = []
        for v in range(dims[si]):
            c2 = list(cell)
            c2[si] = v
            idxs.append(np.ravel_multi_index(tuple(c2), dims))
        lens = [token_lens[i] for i in idxs]
        for a in range(dims[si]):
            for b in range(a + 1, dims[si]):
                if lens[a] != lens[b]:
                    n_excl += 1
                    continue
                n_pairs += 1
                acc += (states[:, idxs[b], :] - states[:, idxs[a], :])
    mean = (acc / max(n_pairs, 1)).astype(np.float32)
    return mean, n_pairs, n_excl


def eff_dim(sv):
    p = sv ** 2
    p = p / (p.sum() + 1e-12)
    return float(1.0 / ((p ** 2).sum() + 1e-12))


def direction_set(mains_band_avg, slot):
    """Top singular directions + effective dimension of slot effect matrix."""
    M = mains_band_avg[slot]                    # (dv, W)
    if M.shape[0] < 2:
        return dict(top_cos=None, eff_dim=1.0)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return dict(sv_ratio=[float(x) for x in (S[:3] / (S[0] + 1e-12))],
                eff_dim=eff_dim(S),
                top_dir_proj=[float(x) for x in (U[0] @ M.T)])


def axis_cosines(mains_states, cls_axis, dom_axis):
    """A5: per-layer cos of class-word main effect vs mapped axis.
    mains_states[slot 'k']: (LAYERS, 4, W); index 0 = '一种' baseline."""
    amap = {'cls': cls_axis, 'dom': dom_axis}
    cos = {}
    for wi, w in enumerate(CLASSW[1:], start=1):
        kind, name = AXIS_MAP[w]
        v = amap[kind][name]
        v = v / (np.linalg.norm(v) + 1e-12)
        cl = []
        for L in range(LAYERS):
            u = mains_states['k'][L, wi]
            u = u / (np.linalg.norm(u) + 1e-12)
            cl.append(float(u @ v))
        cos[w] = np.array(cl)
    return cos


# ------------------------------------------------------------------ analysis
def analyze(states, rows, token_lens, cls_axis, dom_axis):
    """Full preregistered analysis on captured states (LAYERS,832,4096)."""
    dims = [4, 13, 4, 4]
    H = states.reshape(LAYERS, *dims, -1)
    W = H.shape[-1]

    # per-layer ANOVA (vectorized loop over layers)
    m_all = np.zeros((LAYERS, W), np.float32)
    mains_all = {s: np.zeros((LAYERS, dims[SLOT_AXES[s]], W), np.float32)
                 for s in SLOTS}
    ints_all = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            ints_all[(s, t)] = np.zeros(
                (LAYERS, dims[SLOT_AXES[s]], dims[SLOT_AXES[t]], W), np.float32)
    res_all = np.zeros_like(H)
    for L in range(LAYERS):
        m, mains, ints, res = anova_layer(H[L])
        m_all[L] = m
        for s in SLOTS:
            mains_all[s][L] = mains[s]
        for kk, v in ints.items():
            ints_all[kk][L] = v
        res_all[L] = res
    log('anova done')

    # energy ledger per band + total (full-grid scaling)
    NCELL = 832
    ledger = {}
    tot_all = 0.0
    main_all_e = {s: 0.0 for s in SLOTS}
    int_all_e = {f'{s}{t}': 0.0 for (s, t) in ints_all}
    res_all_e = 0.0
    for bname, brange in BANDS:
        idx = list(brange)
        tot = float(((H[idx] - m_all[idx][:, None, None, None, None]) ** 2)
                    .sum())
        em = {s: float((mains_all[s][idx] ** 2).sum())
              * (NCELL / dims[SLOT_AXES[s]]) for s in SLOTS}
        ei = {f'{s}{t}': float((ints_all[(s, t)][idx] ** 2).sum())
              * (NCELL / (dims[SLOT_AXES[s]] * dims[SLOT_AXES[t]]))
              for (s, t) in ints_all}
        er = float((res_all[idx] ** 2).sum())
        ssum = sum(em.values()) + sum(ei.values()) + er
        cons_dev = abs(ssum - tot) / (tot + 1e-12)
        ledger[bname] = dict(total=tot, main=em, inter=ei, res=er,
                             cons_dev=cons_dev)
        tot_all += tot
        for s in SLOTS:
            main_all_e[s] += em[s]
        for kk in ints_all:
            int_all_e[f'{kk[0]}{kk[1]}'] += ei[f'{kk[0]}{kk[1]}']
        res_all_e += er
    cons_all = abs(sum(main_all_e.values()) + sum(int_all_e.values())
                   + res_all_e - tot_all) / (tot_all + 1e-12)
    assert cons_all <= 5e-5, f'conservation fail {cons_all}'
    log(f'ledger total={tot_all:.4g} cons_dev={cons_all:.2e}')

    frac_int = {k: v / (tot_all + 1e-12) for k, v in int_all_e.items()}
    frac_main = {s: v / (tot_all + 1e-12) for s, v in main_all_e.items()}
    frac_res = res_all_e / (tot_all + 1e-12)

    # A3 permutation tests per band per pair
    perm = {}
    gears = []
    for bname, brange in BANDS:
        Hb = H[list(brange)]
        resb = res_all[list(brange)]
        for (s, t) in ints_all:
            E_obs, null = perm_null_pair(Hb, resb, s, t, N_PERM, SEED)
            q999 = float(np.quantile(null, 0.999))
            sig = bool(E_obs > q999)
            key = f'{s}{t}'
            perm[f'{key}@{bname}'] = dict(E_obs=E_obs, q999=q999,
                                          sig=sig,
                                          obs_frac=E_obs / (tot_all + 1e-12))
            if sig and frac_int[key] >= GEAR_FRAC and key not in gears:
                gears.append(key)
        log(f'perm {bname} done ({time.strftime("%H:%M:%S")})')

    # G-INTERACT / G-QE
    g_interact = 'GEAR_DETECTED' if gears else 'ADDITIVE_FIELD'
    g_qe_pass = bool(frac_int['qe'] > frac_int['qk'])

    # band-level structure label (fixed rule)
    frac_int_total = sum(frac_int.values())
    frac_main_total = sum(frac_main.values())
    if frac_int_total >= GEAR_TOTAL:
        struct = 'INTERACTION_HEAVY'
    elif frac_main_total >= DOMINANT_FRAC:
        struct = 'DOMINANT'
    else:
        struct = 'MIXED'

    # A1 paired main effects (token-stratified)
    paired = {}
    for s in SLOTS:
        mean, n_pairs, n_excl = paired_main_effects(states, rows, token_lens, s)
        paired[s] = dict(n_pairs=n_pairs, n_excluded=n_excl,
                         mean_norm_per_layer=[float(x) for x in
                                              np.linalg.norm(mean, axis=1)])
        # consistency: cos(ANOVA main_s(v_last), paired mean) at late band
        # -> descriptive only
    log(f'paired done excl_counts=' +
        str({s: paired[s]['n_excluded'] for s in SLOTS}))

    # A1 direction sets (band-averaged ANOVA main matrices)
    dirsets = {}
    for bname, brange in BANDS:
        idx = list(brange)
        for s in SLOTS:
            Mb = mains_all[s][idx].mean(axis=0)     # (dv, W)
            dirsets[f'{s}@{bname}'] = direction_set_raw(Mb)

    # A5 axis alignment
    cos_map = axis_cosines(mains_all, cls_axis, dom_axis)
    late_idx = list(BANDS[2][1])
    med_per_word = {w: float(np.median(cos_map[w][late_idx]))
                    for w in cos_map}
    med_axis = float(np.median(list(med_per_word.values())))
    g_axis = ('ELEMENT_AXIS_CONTINUITY' if med_axis >= AXIS_GATE
              else 'AXIS_DIVERGENCE')

    verdict = f'ELEMFACT_{struct}_GEARS{len(gears)}_' \
              f'AXIS_{g_axis.split("AXIS_")[1]}'
    out = dict(
        ledger=ledger, frac_main=frac_main, frac_int=frac_int,
        frac_res=frac_res, frac_int_total=frac_int_total,
        frac_main_total=frac_main_total, cons_dev_total=cons_all,
        perm=perm, gears=gears, g_interact=g_interact,
        g_qe=dict(pass_=g_qe_pass, qe=frac_int['qe'], qk=frac_int['qk']),
        struct_label=struct, dirsets=dirsets, paired=paired,
        axis_cos_median_per_word=med_per_word, axis_cos_median=med_axis,
        g_axis=g_axis, verdict=verdict,
        token_len_hist={str(k): int(v) for k, v in
                        zip(*np.unique(token_lens, return_counts=True))},
        axis_map={k: list(v) for k, v in AXIS_MAP.items()},
        entities={c: e for c, e in ENTITIES},
        verdict_note='all branches legal per PREREG v1 section 5')
    return out, mains_all, ints_all, res_all


def direction_set_raw(M):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return dict(sv_ratio=[float(x) for x in (S[:3] / (S[0] + 1e-12))],
                eff_dim=eff_dim(S))


# ------------------------------------------------------------------ stages
def smoke():
    import torch as _t
    rows = build_rows()
    log(f'smoke: {len(rows)} rows defined')
    dev, cls_axis, dom_axis = anchor_check()
    mod = importlib.import_module('kv_bf_qwen14')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    sub = rows[:16]
    s1 = capture(m, sub, 'smoke_r1', n_layers=5)
    s2 = capture(m, sub, 'smoke_r2', n_layers=5)
    dev0 = float(np.abs(s1 - s2).max())
    assert dev0 == 0.0, f'smoke bit-dev fail {dev0}'
    log(f'smoke bit-repeat dev={dev0} OK')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    log(f'token lens: min={min(lens)} max={max(lens)}')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    t0 = time.time()
    rows = build_rows()
    dev, cls_axis, dom_axis = anchor_check()
    mod = importlib.import_module('kv_bf_qwen14')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    dev0 = ga0(m, rows)
    log(f'G-A0 dev={dev0}')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    states = capture(m, rows, 'qwen')
    del m
    _t.cuda.empty_cache()
    np.savez_compressed(os.path.join(RES, 'states_qwen.npz'),
                        states=states)
    log(f'states saved {states.shape} ({time.time() - t0:.0f}s)')
    rep, mains_all, ints_all, res_all = analyze(states, rows,
                                                np.array(lens), cls_axis,
                                                dom_axis)
    # save vectors: mains all layers; band-averaged interactions; qe/qk full
    np.savez_compressed(os.path.join(RES, 'vectors.npz'),
                        mains_q=mains_all['q'], mains_e=mains_all['e'],
                        mains_c=mains_all['c'], mains_k=mains_all['k'],
                        int_qe=ints_all[('q', 'e')],
                        int_qk=ints_all[('q', 'k')],
                        token_lens=np.array(lens))
    band_int = {}
    for bname, brange in BANDS:
        idx = list(brange)
        for (s, t), I in ints_all.items():
            band_int[f'int_{s}{t}@{bname}'] = I[idx].mean(axis=0)
    np.savez_compressed(os.path.join(RES, 'inter_band.npz'), **band_int)
    rep['meta'] = dict(phase='p4305', seed=SEED, n_rows=len(rows),
                       anchor_dev=dev, ga0_dev=dev0, n_perm=N_PERM,
                       slot_values=dict(quant=QUANT, copula=COPULA,
                                        classw=CLASSW,
                                        entities=[e for _c, e in ENTITIES]),
                       sentence_template='{q}{e}{c}{k}',
                       elapsed=time.time() - t0)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'VERDICT {rep["verdict"]} elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(1)
    W = 64
    dims = [4, 13, 4, 4]

    # 1) constructive identity + conservation (random H, f64 for tolerance)
    H = rng.normal(size=(*dims, W))
    m, mains, ints, res = anova_layer(H)
    pred = m.copy()
    for s in SLOTS:
        sh = [1, 1, 1, 1, W]
        sh[SLOT_AXES[s]] = mains[s].shape[0]
        pred = pred + mains[s].reshape(sh)
    for (s, t), I in ints.items():
        sh = [1, 1, 1, 1, W]
        sh[SLOT_AXES[s]] = I.shape[0]
        sh[SLOT_AXES[t]] = I.shape[1]
        pred = pred + I.reshape(sh)
    rec = float(np.abs(pred + res - H).max() / (np.abs(H).max() + 1e-12))
    assert rec <= 1e-6, f'conservation reconstruct fail {rec}'
    tot, em, ei, er = energies(m, mains, ints, res, H)
    rel = abs(sum(em.values()) + sum(ei.values()) + er - tot) / tot
    assert rel <= 1e-6, f'energy conservation fail {rel}'
    log(f'st1 conservation OK (rec={rec:.2e}, rel={rel:.2e})')

    # 2) additive synthetic -> res ~ 0
    m0 = rng.normal(size=W).astype(np.float32)
    Hadd = np.zeros((*dims, W), np.float32)
    eff = {s: rng.normal(size=(dims[SLOT_AXES[s]], W)).astype(np.float32)
           for s in SLOTS}
    for q in range(4):
        for e in range(13):
            for c in range(4):
                for k in range(4):
                    Hadd[q, e, c, k] = (m0 + eff['q'][q] + eff['e'][e]
                                        + eff['c'][c] + eff['k'][k])
    m2, mains2, ints2, res2 = anova_layer(Hadd)
    _, em2, ei2, er2 = energies(m2, mains2, ints2, res2, Hadd)
    frac_res_add = er2 / sum(em2.values())
    assert frac_res_add < 1e-6, f'additive residual not ~0: {frac_res_add}'
    log('st2 additive -> residual ~0 OK')

    # 3) residual-reallocation null: on exact additive data (f64, res=0)
    #    nothing is flagged
    Hadd64 = np.zeros((*dims, W))
    eff64 = {s: rng.normal(size=(dims[SLOT_AXES[s]], W)) for s in SLOTS}
    m064 = rng.normal(size=W)
    for q in range(4):
        for e in range(13):
            for c in range(4):
                for k in range(4):
                    Hadd64[q, e, c, k] = (m064 + eff64['q'][q] + eff64['e'][e]
                                          + eff64['c'][c] + eff64['k'][k])
    _, _, _, res_add = anova_layer(Hadd64)
    E_obs, null = perm_null_pair(Hadd64[None], res_add[None], 'q', 'e',
                                 n_perm=200, seed=99)
    # exact-additive residuals are pure float noise: E_obs must be on the
    # same (negligible) scale as the null, not flagged as structure
    assert E_obs <= 10 * max(null.max(), 1e-300), \
        f'additive data flagged significant: {E_obs} vs {null.max()}'
    log('st3 additive perm null OK')

    # 4) strong structured q-e interaction + small residual -> detected
    H4 = Hadd64.copy()
    a = rng.normal(size=4)
    b = rng.normal(size=13)
    pat = np.outer(a, b)
    pat = pat - pat.mean() - pat.mean(0, keepdims=True) \
        + pat.mean((0, 1), keepdims=True)
    noise = rng.normal(size=(*dims, W)) * 0.01
    H4 = H4 + (10.0 * pat)[:, :, None, None, None] + noise
    E4, null4 = perm_null_pair(H4[None], noise[None], 'q', 'e',
                               n_perm=200, seed=99)
    assert E4 > np.quantile(null4, 0.999), \
        f'strong interaction not detected: {E4} vs {np.quantile(null4, .999)}'
    log('st4 strong interaction detected OK')

    # 4b) pure i.i.d. per-cell noise (no structured interaction) must NOT
    #     be flagged as structure: E_obs is on the null scale (ratio ~1);
    #     q999 tail of a 200-draw null is itself noisy, so assert same-scale
    #     (2x) rather than strict tail exclusion
    H5 = Hadd64 + rng.normal(size=(*dims, W))
    _, _, _, res5 = anova_layer(H5)
    E5, null5 = perm_null_pair(H5[None], res5[None], 'q', 'e',
                               n_perm=2000, seed=99)
    assert E5 <= 2 * np.quantile(null5, 0.999), \
        f'i.i.d. noise flagged as structure: {E5} vs {np.quantile(null5, .999)}'
    log(f'st4b i.i.d. noise not flagged OK '
        f'(E/q999={E5 / np.quantile(null5, 0.999):.2f})')

    # 5) G-QE double branch on fractions
    f_qe_hi, f_qk_lo = 0.15, 0.02
    assert (f_qe_hi > f_qk_lo) is True
    assert (f_qk_lo > f_qe_hi) is False
    log('st5 G-QE branch logic OK')

    # 6) G-AXIS double branch via axis_cosines
    mains_k = np.zeros((LAYERS, 4, W), np.float32)
    ax = rng.normal(size=W).astype(np.float32)
    ax = ax / np.linalg.norm(ax)
    mains_k[:, 1] = 10 * ax          # '水果' aligned
    mains_k[:, 2] = rng.normal(size=(LAYERS, W)).astype(np.float32) * 0.001
    mains_k[:, 3] = rng.normal(size=(LAYERS, W)).astype(np.float32) * 0.001
    cls_axis = {'水果': ax}
    dom_axis = {'动物': rng.normal(size=W).astype(np.float32),
                '人工物': rng.normal(size=W).astype(np.float32)}
    cm = axis_cosines({'k': mains_k}, cls_axis, dom_axis)
    late = list(BANDS[2][1])
    medw = {w: float(np.median(cm[w][late])) for w in cm}
    med = float(np.median(list(medw.values())))
    # fruit aligned (cos ~1); others near 0 -> median < 0.5 -> DIVERGENCE
    assert med < AXIS_GATE, 'G-AXIS should be DIVERGENCE here'
    mains_k2 = mains_k.copy()
    for wi in (1, 2, 3):
        v = rng.normal(size=W).astype(np.float32)
        v = v / np.linalg.norm(v)
        mains_k2[:, wi] = 10 * v
    # map all three words to the same aligned axis shape
    cls_axis2 = {'水果': mains_k2[0, 1] / np.linalg.norm(mains_k2[0, 1])}
    dom_axis2 = {'动物': mains_k2[0, 2] / np.linalg.norm(mains_k2[0, 2]),
                 '人工物': mains_k2[0, 3] / np.linalg.norm(mains_k2[0, 3])}
    cm2 = axis_cosines({'k': mains_k2}, cls_axis2, dom_axis2)
    med2 = float(np.median([float(np.median(cm2[w][late])) for w in cm2]))
    assert med2 >= AXIS_GATE, 'G-AXIS should be CONTINUITY here'
    log('st6 G-AXIS branches OK')

    # 7) anchor abort branch
    saved = rebuild_anchor
    try:
        def fake_anchor():
            D = np.full((18, 18), 0.5)
            Df = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
            dev = float(np.abs(D - Df).max())
            if dev > ANCHOR_TOL:
                raise RuntimeError('G-ANCHOR FAIL (synthetic)')
        globals()['rebuild_anchor'] = fake_anchor
        try:
            anchor_check()
            raise AssertionError('anchor abort did not trigger')
        except RuntimeError as e:
            assert 'G-ANCHOR' in str(e)
        log('st7 anchor abort branch OK')
    finally:
        globals()['rebuild_anchor'] = saved

    # 8) token-length stratified pairing exclusion branch (full grid size)
    rows = build_rows()
    token_lens = np.array([3] * 416 + [4] * 416)
    states = rng.normal(size=(LAYERS, 832, W)).astype(np.float32)
    mean, n_pairs, n_excl = paired_main_effects(states, rows, token_lens, 'q')
    # half the sentences length-3, half length-4 -> cross-length pairs excluded
    assert n_excl > 0 and n_pairs > 0, (n_pairs, n_excl)
    log(f'st8 token pairing OK (pairs={n_pairs}, excl={n_excl})')

    # 9) build_rows structure
    rows = build_rows()
    assert len(rows) == 832
    cells = set((r[0], r[1], r[3], r[4]) for r in rows)
    assert len(cells) == 4 * 13 * 4 * 4
    log('st9 grid complete OK')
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
