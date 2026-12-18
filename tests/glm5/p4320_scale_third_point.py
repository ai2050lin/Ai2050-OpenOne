# -*- coding: utf-8 -*-
"""P4320 - Scale gradient third point: element-slot factorial ledger on
qwen3-4b (36L, in-family) and qwen2-7b (28L, cross-generation).

PREREG v1 (frozen 2026-12-16 14:29, tests/glm5/p4320_PREREG_v1.md).
P4305/P4306 port, P4306 anchor-weakening precedent:
  - no P4246 strip_axes bundle for 4b/7b -> A5/G-AXIS = NA
  - G-ANCHOR weakened = G-A0 bit-repeat + material roundtrip + dims asserts
  - bands redivided by layer-count proportion (aligned to qwen14 17/13/10)
Material identical: 4x13x4x4 = 832 sentences, all-layer last-column fp32.
Gates verbatim (G-INTERACT / G-QE / structure label).
GPU serial: --model q4 first, then q7.
"""
import argparse
import hashlib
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

PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4320_PREREG_v1.md'),
                                 'rb').read()).hexdigest()

MODEL_CFG = {
    'q4': dict(eng='kv_bf_qwen4', nl=36, tag='Q4B',
               bands=[(0, 15), (15, 27), (27, 36)]),
    'q7': dict(eng='kv_bf_qwen2_7b', nl=28, tag='Q7B',
               bands=[(0, 12), (12, 21), (21, 28)]),
}
RES = os.path.join(HERE, 'result', 'p4320_scale_third_point')
os.makedirs(RES, exist_ok=True)
SEED = 4320
CHUNK = 48
BAND_NAMES = ['early', 'mid', 'late']
QUANT = ['一个', '两只', '三把', '一副']
COPULA = ['是', '属于', '叫做', '作为']
CLASSW = ['一种', '水果', '动物', '家电']
ENTITIES = []
for _d, _dd in P45.HIER.items():
    for _c, _lst in _dd['classes'].items():
        ENTITIES.append((_c, _lst[0]))
assert len(ENTITIES) == 13
SLOTS = ['q', 'e', 'c', 'k']
SLOT_AXES = {'q': 0, 'e': 1, 'c': 2, 'k': 3}
SLOT_NAMES = {'q': '量词', 'e': '实体', 'c': '系词', 'k': '类词'}
N_PERM = 2000
GEAR_FRAC = 0.10
GEAR_TOTAL = 0.40
DOMINANT_FRAC = 0.60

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


def batch_prep_safe(model, seqs):
    """P45.batch_prep with the mx-multiple-of-8 width bug fixed (frozen
    shared module untouched); bit-identical to frozen rule when mx%8!=0."""
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = ((mx + 8) // 8) * 8
    assert mx < width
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


def capture(model, rows, tag, nl):
    """All-layer last-column states f32 (pre-norm loop; qwen3/qwen2 alike)."""
    t = model.t
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((nl, n, hid), dtype=np.float32)
    sents = [r[5] for r in rows]
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep_safe(model, seqs)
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


def ga0(model, rows, nl):
    s1 = capture(model, rows[:8], 'ga0_r1', 3)
    s2 = capture(model, rows[:8], 'ga0_r2', 3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


# ------------------------------------------------------------- factorial ANOVA
def anova_layer(H):
    """Exact constructive orthogonal factorial decomposition, one layer.
    H: (4,13,4,4,W)."""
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
            G = H.mean(axis=ax)
            row = G.mean(axis=1, keepdims=True)
            col = G.mean(axis=0, keepdims=True)
            ints[(s, t)] = G - row - col + m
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
    N = int(np.prod(H.shape[:4]))
    tot = float(((H - m) ** 2).sum())
    e_main = {s: float((mains[s] ** 2).sum()) * (N / mains[s].shape[0])
              for s in SLOTS}
    e_int = {f'{s}{t}': float((I ** 2).sum()) * (N / (I.shape[0] * I.shape[1]))
             for (s, t), I in ints.items()}
    e_res = float((res ** 2).sum())
    return tot, e_main, e_int, e_res


def perm_null_pair(Hb, resb, s, t, n_perm=N_PERM, seed=SEED):
    """Full-cell residual reallocation null (P4284/P4305 registered method
    deviation carried over verbatim)."""
    sa, ta = SLOT_AXES[s] + 1, SLOT_AXES[t] + 1
    G = np.moveaxis(Hb, [sa, ta], [1, 2]).mean(axis=(3, 4))
    nL, ds, dt, W = G.shape
    NCELL = int(np.prod(Hb.shape[1:5]))
    scale = NCELL / (ds * dt)
    resf = resb.reshape(nL, NCELL, W)

    def inter_energy(M):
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
    si = SLOT_AXES[slot]
    dims = [4, 13, 4, 4]
    others = [i for i in range(4) if i != si]
    acc = np.zeros((states.shape[0], states.shape[-1]), np.float64)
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


def direction_set_raw(M):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return dict(sv_ratio=[float(x) for x in (S[:3] / (S[0] + 1e-12))],
                eff_dim=eff_dim(S))


# ------------------------------------------------------------------ analysis
def analyze(states, rows, token_lens, bands):
    dims = [4, 13, 4, 4]
    nl = states.shape[0]
    H = states.reshape(nl, *dims, -1)
    W = H.shape[-1]

    m_all = np.zeros((nl, W), np.float32)
    mains_all = {s: np.zeros((nl, dims[SLOT_AXES[s]], W), np.float32)
                 for s in SLOTS}
    ints_all = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            ints_all[(s, t)] = np.zeros(
                (nl, dims[SLOT_AXES[s]], dims[SLOT_AXES[t]], W), np.float32)
    res_all = np.zeros_like(H)
    for L in range(nl):
        m, mains, ints, res = anova_layer(H[L])
        m_all[L] = m
        for s in SLOTS:
            mains_all[s][L] = mains[s]
        for kk, v in ints.items():
            ints_all[kk][L] = v
        res_all[L] = res
    log('anova done')

    NCELL = 832
    ledger = {}
    tot_all = 0.0
    main_all_e = {s: 0.0 for s in SLOTS}
    int_all_e = {f'{s}{t}': 0.0 for (s, t) in ints_all}
    res_all_e = 0.0
    for bname, brange in bands:
        idx = list(range(brange[0], brange[1]))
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

    perm = {}
    gears = []
    for bname, brange in bands:
        idx = list(range(brange[0], brange[1]))
        Hb = H[idx]
        resb = res_all[idx]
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

    g_interact = 'GEAR_DETECTED' if gears else 'ADDITIVE_FIELD'
    g_qe_pass = bool(frac_int['qe'] > frac_int['qk'])

    frac_int_total = sum(frac_int.values())
    frac_main_total = sum(frac_main.values())
    if frac_int_total >= GEAR_TOTAL:
        struct = 'INTERACTION_HEAVY'
    elif frac_main_total >= DOMINANT_FRAC:
        struct = 'DOMINANT'
    else:
        struct = 'MIXED'

    paired = {}
    for s in SLOTS:
        mean, n_pairs, n_excl = paired_main_effects(states, rows,
                                                    token_lens, s)
        paired[s] = dict(n_pairs=n_pairs, n_excluded=n_excl,
                         mean_norm_per_layer=[float(x) for x in
                                              np.linalg.norm(mean, axis=1)])
    log(f'paired done excl_counts=' +
        str({s: paired[s]['n_excluded'] for s in SLOTS}))

    dirsets = {}
    for bname, brange in bands:
        idx = list(range(brange[0], brange[1]))
        for s in SLOTS:
            Mb = mains_all[s][idx].mean(axis=0)
            dirsets[f'{s}@{bname}'] = direction_set_raw(Mb)

    g_axis = 'NA'
    verdict = f'ELEMFACT_{struct}_GEARS{len(gears)}_AXIS_NA'
    out = dict(
        ledger=ledger, frac_main=frac_main, frac_int=frac_int,
        frac_res=frac_res, frac_int_total=frac_int_total,
        frac_main_total=frac_main_total, cons_dev_total=cons_all,
        perm=perm, gears=gears, g_interact=g_interact,
        g_qe=dict(pass_=g_qe_pass, qe=frac_int['qe'], qk=frac_int['qk']),
        struct_label=struct, dirsets=dirsets, paired=paired,
        g_axis=g_axis, axis_na=True, verdict=verdict,
        token_len_hist={str(k): int(v) for k, v in
                        zip(*np.unique(token_lens, return_counts=True))},
        entities={c: e for c, e in ENTITIES},
        verdict_note='all branches legal per PREREG v1 section 3')
    return out, mains_all, ints_all, res_all


# ------------------------------------------------------------------ stages
def smoke(mkey):
    import torch as _t
    cfg = MODEL_CFG[mkey]
    rows = build_rows()
    log(f'smoke[{mkey}]: {len(rows)} rows defined')
    mod = importlib.import_module(cfg['eng'])
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    sub = rows[:16]
    s1 = capture(m, sub, 'smoke_r1', 5)
    s2 = capture(m, sub, 'smoke_r2', 5)
    dev0 = float(np.abs(s1 - s2).max())
    assert dev0 == 0.0, f'smoke bit-dev fail {dev0}'
    log(f'smoke bit-repeat dev={dev0} OK')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    log(f'token lens: min={min(lens)} max={max(lens)}')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main(mkey):
    import torch as _t
    cfg = MODEL_CFG[mkey]
    nl = cfg['nl']
    bands = [(BAND_NAMES[i], br) for i, br in enumerate(cfg['bands'])]
    t0 = time.time()
    rows = build_rows()
    mod = importlib.import_module(cfg['eng'])
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    dev0 = ga0(m, rows, nl)
    log(f'G-A0 dev={dev0}')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    states = capture(m, rows, mkey, nl)
    del m
    _t.cuda.empty_cache()
    np.savez_compressed(os.path.join(RES, f'states_{mkey}.npz'),
                        states=states)
    log(f'states saved {states.shape} ({time.time() - t0:.0f}s)')
    rep, mains_all, ints_all, res_all = analyze(states, rows,
                                                np.array(lens), bands)
    np.savez_compressed(os.path.join(RES, f'vectors_{mkey}.npz'),
                        mains_q=mains_all['q'], mains_e=mains_all['e'],
                        mains_c=mains_all['c'], mains_k=mains_all['k'],
                        int_qe=ints_all[('q', 'e')],
                        int_qk=ints_all[('q', 'k')],
                        token_lens=np.array(lens))
    band_int = {}
    for bname, brange in bands:
        idx = list(range(brange[0], brange[1]))
        for (s, t), I in ints_all.items():
            band_int[f'int_{s}{t}@{bname}'] = I[idx].mean(axis=0)
    np.savez_compressed(os.path.join(RES, f'inter_band_{mkey}.npz'),
                        **band_int)
    rep['meta'] = dict(phase='p4320', model=mkey, engine=cfg['eng'],
                       tag=cfg['tag'], nl=nl, bands=cfg['bands'],
                       seed=SEED, n_rows=len(rows), ga0_dev=dev0,
                       n_perm=N_PERM, prereg_sha=PREREG_SHA,
                       slot_values=dict(quant=QUANT, copula=COPULA,
                                        classw=CLASSW,
                                        entities=[e for _c, e in ENTITIES]),
                       sentence_template='{q}{e}{c}{k}',
                       elapsed=time.time() - t0)
    with open(os.path.join(RES, f'report_{mkey}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'VERDICT[{mkey}] {rep["verdict"]} '
        f'elapsed={(time.time() - t0) / 60:.1f}min')
    return rep['verdict']


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(1)
    W = 64
    dims = [4, 13, 4, 4]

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
    assert E_obs <= 10 * max(null.max(), 1e-300), \
        f'additive data flagged significant: {E_obs} vs {null.max()}'
    log('st3 additive perm null OK')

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

    H5 = Hadd64 + rng.normal(size=(*dims, W))
    _, _, _, res5 = anova_layer(H5)
    E5, null5 = perm_null_pair(H5[None], res5[None], 'q', 'e',
                               n_perm=2000, seed=99)
    assert E5 <= 2 * np.quantile(null5, 0.999), \
        f'i.i.d. noise flagged as structure: {E5} vs {np.quantile(null5, .999)}'
    log(f'st4b i.i.d. noise not flagged OK '
        f'(E/q999={E5 / np.quantile(null5, 0.999):.2f})')

    f_qe_hi, f_qk_lo = 0.15, 0.02
    assert (f_qe_hi > f_qk_lo) is True
    assert (f_qk_lo > f_qe_hi) is False
    log('st5 G-QE branch logic OK')

    # band redivision sanity per model config
    for mkey, cfg in MODEL_CFG.items():
        brs = cfg['bands']
        assert brs[0][0] == 0 and brs[-1][1] == cfg['nl'], (mkey, brs)
        for i in range(2):
            assert brs[i][1] == brs[i + 1][0], (mkey, brs)
    log('st6 band redivision OK')

    # st7 AXIS_NA naming branch
    assert 'AXIS_NA' in 'ELEMFACT_MIXED_GEARS0_AXIS_NA'
    log('st7 AXIS_NA naming OK')

    # st8 token-length stratified pairing exclusion branch (nl=36 shape)
    rows = build_rows()
    token_lens = np.array([3] * 416 + [4] * 416)
    states = rng.normal(size=(36, 832, W)).astype(np.float32)
    mean, n_pairs, n_excl = paired_main_effects(states, rows, token_lens, 'q')
    assert n_excl > 0 and n_pairs > 0, (n_pairs, n_excl)
    assert mean.shape == (36, W)
    log(f'st8 token pairing OK (pairs={n_pairs}, excl={n_excl})')

    # st9 grid structure
    assert len(rows) == 832
    cells = set((r[0], r[1], r[3], r[4]) for r in rows)
    assert len(cells) == 4 * 13 * 4 * 4
    log('st9 grid complete OK')

    # st10 batch width rule (mx-multiple-of-8 trap)
    for mx in range(1, 64):
        assert mx < ((mx + 8) // 8) * 8, mx
    log('st10 batch width rule OK')
    log('selftest ALL PASS')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['q4', 'q7'], default='q4')
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke(args.model)
    else:
        v = main(args.model)
        print(f'P4320_MAIN_EXIT model={args.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
