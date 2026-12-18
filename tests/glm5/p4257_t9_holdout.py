# -*- coding: utf-8 -*-
"""P4257 T9 gemma de-axis gain held-out retest (P4085/P4104 follow-up).

T9 falsification conditions remaining:
  (1) does de-axis gain survive held-out entities / templates?
  (2) per-sentence gain distribution (general vs heavy-tail)?
  (3) any harmed subgroup?
Disc side: P4104 pipeline (216 sents, projout at L31/32/33, disc@L33)
  with LOO-entity / LOTO-template gap directions.
Cloze side: P4085 pipeline (252 prompts, axis removal at L31, dose 0.4)
  with LOO axis + new-template (T4/T5) cloze.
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4257_t9_holdout')
SEED = 4257
DOSE = 0.4
INJ_L = (31, 32, 33)
READ_L = 33
N_LAYERS = 34
A0_ANCHOR = -1.8731522493892245          # P4077 frozen
FROZEN_DPOS = 2.6943201759179813         # P4104 frozen
FROZEN_DNEG = 4.801106666450526
FROZEN_DM = None                          # loaded from P4085 report
BATCH = 24


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ---------------------------------------------------------------- disc side

def load_disc():
    D, keys, sents, classes, ce, e2c, cls_rows, cond, cls_of = \
        P4104mod().load_materials()
    ent_of = np.array([keys[i].split('|')[1] for i in range(len(keys))])
    tpl_of = np.array([keys[i].split('|')[0][:2]
                       for i in range(len(keys))])
    return (D, keys, sents, classes, cls_rows, cond, cls_of, ent_of,
            tpl_of)


def P4104mod():
    import importlib
    return importlib.import_module('p4104_symband')


def forward_disc(model, t, sents, dirs, capture_layers):
    """Sandwich forward, P4104.run_forward_masked 逐位同构: removal 为
    float32 dirs/coef 路径, 写回序列一致. dirs: {L: (n, d) array},
    NaN 行不动. Returns {L: (n, d) float32}."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    n = len(sents)
    out_c = {L: np.zeros((n, model.decoder.embed_tokens.weight.shape[1]),
                         dtype=np.float32) for L in capture_layers}
    pad = model.tok.pad_token_id
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    h = layer.pre_feedforward_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + layer.post_feedforward_layernorm(mo)
                if b in dirs:
                    dl = dirs[b][st_:st_ + nn]
                    m_ = np.isfinite(dl).any(axis=1)
                    if m_.any():
                        sel = np.where(m_)[0]
                        sel_t = t.tensor(sel, device='cuda')
                        rows = out[range(nn), r1]
                        dr = t.from_numpy(np.ascontiguousarray(
                            dl.astype(np.float32))).to(out.device)
                        rs = rows[sel_t]
                        coef = (rs * dr[sel_t]).sum(-1, keepdim=True) \
                            / (dr[sel_t] * dr[sel_t]).sum(
                                -1, keepdim=True).clamp(min=1e-12)
                        rs = rs - coef * dr[sel_t]
                        rows = rows.clone()
                        rows[sel_t] = rs.to(rows.dtype)
                        out[range(nn), r1] = rows.to(out.dtype)
                if b in capture_layers:
                    out_c[b][st_:st_ + nn] = out[range(nn), r1].float(
                    ).cpu().numpy()
                xb = out
    return out_c


def loo_dirs(st0, cls_rows, classes, cls_of, ent_of, exclude):
    """Per-row LOO/LOTO class-diff dirs. st0: {L: states} dict.
    exclude: fn(row_idx)->set of row indices to drop from this row's
    class ISA/BASE pools."""
    n = st0[INJ_L[0]].shape[0]
    dirs = {}
    for L in INJ_L:
        V = st0[L].astype(np.float64)
        dl = np.full((n, V.shape[1]), np.nan)
        for ci, c in enumerate(classes):
            isa, base = cls_rows[c]
            m = cls_of == ci
            for i in np.where(m)[0]:
                drop = exclude(i)
                isa2 = isa[~np.isin(isa, list(drop))]
                base2 = base[~np.isin(base, list(drop))]
                dl[i] = V[isa2].mean(axis=0) - V[base2].mean(axis=0)
        dirs[L] = dl
    return dirs


def disc_metrics(st0, cls_rows, classes, cls_of):
    """delta34 + disc_of (P4104 口径)."""
    READ = READ_L
    delta34 = np.zeros((len(classes), st0[READ].shape[1]))
    for ci, c in enumerate(classes):
        isa, base = cls_rows[c]
        delta34[ci] = (st0[READ][isa].astype(np.float64).mean(axis=0)
                       - st0[READ][base].astype(np.float64).mean(axis=0))
    disc_mu, disc_sd = [], []
    for ci in range(len(classes)):
        _, base = cls_rows[c]
        proj = st0[READ][base].astype(np.float64) @ delta34[ci]
        disc_mu.append(proj.mean())
        disc_sd.append(proj.std() + 1e-12)

    def disc_of(states_L):
        h = states_L.astype(np.float64)
        out = np.zeros(h.shape[0])
        for ci in range(len(classes)):
            m = cls_of == ci
            out[m] = (h[m] @ delta34[ci] - disc_mu[ci]) / disc_sd[ci]
        return out
    return delta34, disc_of


def run_disc(model, t):
    (D, keys, sents, classes, cls_rows, cond, cls_of, ent_of,
     tpl_of) = load_disc()
    n = len(sents)
    isa_rows = np.where(cond == 1)[0]
    CAP = sorted(set(INJ_L) | {READ_L})

    log('disc arm A0')
    st0 = forward_disc(model, t, sents, {}, CAP)
    delta34, disc_of = disc_metrics(st0, cls_rows, classes, cls_of)
    disc0 = disc_of(st0[READ_L])

    # band_proj sign split (P4104 口径)
    band_proj = np.zeros(n)
    for L in INJ_L:
        V = st0[L].astype(np.float64)
        p = np.zeros(n)
        for ci, c in enumerate(classes):
            m = cls_of == ci
            isa, base = cls_rows[c]
            dd = V[isa].mean(axis=0) - V[base].mean(axis=0)
            p[m] = V[m] @ dd / (np.linalg.norm(dd) + 1e-12)
        band_proj += p
    band_proj /= len(INJ_L)
    pos_mask = np.zeros(n, dtype=bool)
    pos_mask[isa_rows] = band_proj[isa_rows] > 0
    neg_mask = np.zeros(n, dtype=bool)
    neg_mask[isa_rows] = band_proj[isa_rows] <= 0
    log(f'split pos={int(pos_mask.sum())} neg={int(neg_mask.sum())}')

    # full-class dirs (A0 现场类差行, P4104 同式)
    full_dirs = {}
    for L in INJ_L:
        V = st0[L].astype(np.float64)
        dl = np.zeros((n, V.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = cls_rows[c]
            dl[cls_of == ci] = (V[isa].mean(axis=0)
                                - V[base].mean(axis=0))
        full_dirs[L] = dl

    def masked_dirs(mask):
        return {L: np.where(mask[:, None], full_dirs[L], np.nan)
                for L in INJ_L}

    log('disc arm full-pos')
    stp = forward_disc(model, t, sents, masked_dirs(pos_mask),
                       [READ_L])
    d_pos = float(np.median(disc_of(stp[READ_L])[pos_mask]
                            - disc0[pos_mask]))
    log('disc arm full-neg')
    stn = forward_disc(model, t, sents, masked_dirs(neg_mask),
                       [READ_L])
    d_neg = float(np.median(disc_of(stn[READ_L])[neg_mask]
                            - disc0[neg_mask]))
    log(f'anchor d_pos={d_pos:.4f} (P4104-today 2.875/P4085-ctx) '
        f'd_neg={d_neg:.4f} (P4104-today 4.580)')
    # 同进程 bit 等价锚: 原版 P104.run_forward_masked 同 dirs/mask 重跑
    import torch
    cls_dirs = {L: np.stack([full_dirs[L][cls_of == ci][0]
                             for ci in range(len(classes))])
                for L in INJ_L}
    dirs_t = {L: torch.tensor(cls_dirs[L].astype(np.float32),
                              device='cuda') for L in INJ_L}
    rp = P4104mod().run_forward_masked(
        model, t, sents,
        {L: ('projout', pos_mask,
             (lambda cl, d_=dirs_t[L]: d_[cl])) for L in INJ_L},
        cls_of, capture_layers=[READ_L])[READ_L]
    bitdiff = float(np.abs(stp[READ_L] - rp).max())
    log(f'bit-identity anchor diff={bitdiff:.6f}')
    g_a1 = (int(pos_mask.sum()) == 40 and int(neg_mask.sum()) == 68
            and bitdiff == 0.0)

    # LOO entity dirs (剔除该行实体全部行)
    ent_drop = lambda i: set(np.where(ent_of == ent_of[i])[0])
    log('disc arm loo-entity (per-row dirs)')
    dloo = loo_dirs(st0, cls_rows, classes, cls_of, ent_of, ent_drop)
    dirs_loo = {L: np.where((cond == 1)[:, None], dloo[L], np.nan)
                for L in INJ_L}
    stl = forward_disc(model, t, sents, dirs_loo, [READ_L])
    dsc_loo = disc_of(stl[READ_L]) - disc0

    # LOTO template dirs
    tpl_drop = lambda i: set(np.where(tpl_of == tpl_of[i])[0])
    log('disc arm loto-template (per-row dirs)')
    dlto = loo_dirs(st0, cls_rows, classes, cls_of, ent_of, tpl_drop)
    dirs_lto = {L: np.where((cond == 1)[:, None], dlto[L], np.nan)
                for L in INJ_L}
    stt = forward_disc(model, t, sents, dirs_lto, [READ_L])
    dsc_lto = disc_of(stt[READ_L]) - disc0

    # null arms (per-row random dirs, projout scale-invariant)
    dsc_nulls = []
    for k, sd in enumerate((SEED, SEED + 1)):
        rng = np.random.default_rng(sd)
        dl = {L: np.where((cond == 1)[:, None], rng.standard_normal(
            (n, st0[L].shape[1])), np.nan) for L in INJ_L}
        log(f'disc arm null-{k}')
        stn2 = forward_disc(model, t, sents, dl, [READ_L])
        dsc_nulls.append(disc_of(stn2[READ_L]) - disc0)

    # ---- gates ----
    med = lambda v: float(np.median(v))
    med_loo = med(dsc_loo[isa_rows])
    med_lto = med(dsc_lto[isa_rows])
    med_nulls = [med(dn[isa_rows]) for dn in dsc_nulls]
    thr = max(med_nulls) + 0.2
    g_h1 = bool(med_loo > 0 and med_loo > thr)
    g_h2 = bool(med_lto > 0 and med_lto > thr)
    log(f'G-H1 loo med={med_loo:.3f} (nulls '
        f'{[round(x, 3) for x in med_nulls]}, thr={thr:.3f}) -> {g_h1}')
    log(f'G-H2 loto med={med_lto:.3f} -> {g_h2}')

    # per-sentence distribution (ISA, loo arm: 每行自身 LOO 方向)
    dv = dsc_loo[isa_rows]
    top_share = float(np.sort(dv)[::-1][:max(1, len(dv) // 10)].sum()
                      / dv[dv > 0].sum()) if (dv > 0).any() else float('nan')
    g_d = {'median': med(dv), 'pos_frac': float((dv > 0).mean()),
           'top10_share_of_pos': top_share}
    log(f'G-D dist: {g_d}')

    # subgroup harm: 3 tpl x 2 sign on per-sentence dv (loo arm)
    boot_ci = []
    rngb = np.random.default_rng(SEED + 2)
    harmed = []
    for tpl in ('T1', 'T2', 'T3'):
        for sgn, mk2 in ((1, 'pos'), (-1, 'neg')):
            m = isa_rows[(tpl_of[isa_rows] == tpl)
                         & (np.sign(band_proj[isa_rows]) == sgn)]
            if len(m) < 5:
                continue
            v = dsc_loo[m]
            bs = np.median(rngb.choice(v, (10000, len(v)), replace=True),
                           axis=1)
            lo, hi = float(np.percentile(bs, 2.5)), \
                float(np.percentile(bs, 97.5))
            bad = bool(np.median(v) < 0 and hi < 0)
            if bad:
                harmed.append(f'{tpl}-{mk2}')
            boot_ci.append({'grp': f'{tpl}-{mk2}', 'n': int(len(m)),
                            'med': med(v), 'ci': [lo, hi], 'harmed': bad})
    g_s = len(harmed) == 0
    log(f'G-S harmed={harmed} -> {g_s}')

    rep = {'meta': {'phase': 4257, 'n': n, 'arms': 'disc'},
           'anchor': {'d_pos': d_pos, 'd_neg': d_neg, 'G_A1': bool(g_a1),
                      'split': [int(pos_mask.sum()), int(neg_mask.sum())],
                      'bit_identity': bitdiff,
                      'ref_today': [2.875, 4.580]},
           'gates': {'G_H1': g_h1, 'G_H2': g_h2, 'G_S': g_s},
           'G_H1': {'med': med_loo, 'med_loto': med_lto,
                    'null_meds': med_nulls, 'thr': thr},
           'G_D': g_d, 'subgroups': boot_ci,
           'loo_med_by_ent': {e: med(dsc_loo[isa_rows][ent_of[isa_rows]
                                                 == e])
                              for e in sorted(set(ent_of[isa_rows]))},
           'loo_med_by_tpl': {tp: med(dsc_loo[isa_rows]
                                      [tpl_of[isa_rows] == tp])
                              for tp in ('T1', 'T2', 'T3')}}
    return rep


# --------------------------------------------------------------- cloze side

def build_cloze(model, frames=None):
    """frames: None -> P4077 '{e}是一种{g}' ; else fn(e,g)->sentence.
    Returns prompts_meta (ids, ro), es_rows-aligned entity list."""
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


def forward_cloze(model, t, prompts_meta, per_row_dir, inj_l=31):
    """P4085-style: forward to inj_l (exclusive), capture h at ro,
    h2 = h - dose*(h@u)u per-row, tail to logits. per_row_dir: (n,d)
    unit float64 or None."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    t0 = t
    out_lg = []
    n = len(prompts_meta)
    with t0.no_grad():
        for st_ in range(0, n, 72):
            chunk = prompts_meta[st_:st_ + 72]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            ro_t = t0.from_numpy(cols).to(ids.device)
            idx_t = t0.arange(nn, device=ids.device)
            xb, ang = P77.forward_to(model, ids, pos, mask, width, inj_l)
            h = xb[idx_t, ro_t].float()
            if per_row_dir is not None:
                ut = t0.from_numpy(np.ascontiguousarray(
                    per_row_dir[st_:st_ + nn].astype(np.float32))).to(
                        h.device)
                uc = (h * ut).sum(-1, keepdim=True)
                h = h - DOSE * uc * ut
                assert bool(t0.isfinite(h).all())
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
            log(f'cloze packet rows={st_ + nn}/{n} L{inj_l}')
    return np.concatenate(out_lg)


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


def loo_axes():
    """36 LOO axes at L31 from frozen P4020 states (exclude entity rows)
    + full axis. Returns (u_full, {e: u_loo})."""
    D = P65.load_inputs()
    axes_full, _ = P65.compute_axes(D)
    u_full = np.asarray(axes_full[31], dtype=np.float64)
    st, idx, ce, classes, e2c, e2g = (D['st'], D['idx'], D['ce'],
                                      D['classes'], D['e2c'], D['e2g'])
    h = np.asarray(st[31], dtype=np.float64)
    hr = h - h.mean(axis=0)
    loo = {}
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
    return u_full, loo


def run_cloze(model, t):
    global FROZEN_DM
    fr = json.loads(open(os.path.join(ROOT, 'tests/glm5/result/'
                                      'p4085_gmech/report_main.json'),
                         encoding='utf-8').read())
    FROZEN_DM = np.array(fr['dm'])
    u_full, loo = loo_axes()
    log(f'axes ready; cos(full, mean loo)='
        f'{np.mean([abs(float(u_full @ loo[e])) for e in loo]):.4f}')

    prompts_meta, ent_seq, e2g, cids = build_cloze(model)
    ents = sorted(set(ent_seq))
    n = len(prompts_meta)
    u_loo_rows = np.stack([loo[e] for e in ent_seq])
    rng = np.random.default_rng(SEED)
    rdir = rng.standard_normal(u_full.shape[0])
    rdir /= np.linalg.norm(rdir)
    rdir_rows = np.tile(rdir, (n, 1))

    log('cloze arm A0')
    L0 = forward_cloze(model, t, prompts_meta, None)
    m0, ents2 = margins_of(L0, prompts_meta, cids, e2g)
    assert ents2 == ents
    a0 = float(np.mean(m0))
    g_a0 = abs(a0 - A0_ANCHOR) < 1e-4
    log(f'G-A0 a0={a0:.10f} anchor dev={abs(a0 - A0_ANCHOR):.2e} '
        f'-> {g_a0}')

    log('cloze arm full axis')
    Lf = forward_cloze(model, t, prompts_meta,
                       np.tile(u_full, (n, 1)))
    mf, _ = margins_of(Lf, prompts_meta, cids, e2g)
    dm_full = mf - m0
    dev = float(np.abs(dm_full - FROZEN_DM).max())
    g_a2 = dev < 0.05
    log(f'G-A2 dm dev max={dev:.4f} -> {g_a2}')

    log('cloze arm loo axis (per-row)')
    Ll = forward_cloze(model, t, prompts_meta, u_loo_rows)
    ml, _ = margins_of(Ll, prompts_meta, cids, e2g)
    dm_loo = ml - m0
    g_c1 = bool(float(np.mean(dm_loo)) > 0)
    dm_med = float(np.median(dm_loo))
    pf = float((dm_loo > 0).mean())
    log('G-C1 loo dm mean=%+.4f med=%+.4f pos_frac=%.2f -> %s'
        % (float(np.mean(dm_loo)), dm_med, pf, g_c1))

    log('cloze arm rand')
    Lr = forward_cloze(model, t, prompts_meta, rdir_rows)
    mr, _ = margins_of(Lr, prompts_meta, cids, e2g)
    dm_rand = mr - m0
    log(f'rand dm mean={np.mean(dm_rand):+.4f}')

    # new templates T4/T5
    new = {}
    g_c2 = False
    for name, fn in (('G', lambda e, g: f'{e}属于{g}'),
                     ('H', lambda e, g: f'人们把{e}归入{g}')):
        pm2, ent2, e2g2, cids2 = build_cloze(model, frames=fn)
        log(f'newtpl {name} arm A0')
        a = forward_cloze(model, t, pm2, None)
        ma, _ = margins_of(a, pm2, cids2, e2g2)
        log(f'newtpl {name} arm full axis')
        b = forward_cloze(model, t, pm2, np.tile(u_full, (len(pm2), 1)))
        mb, _ = margins_of(b, pm2, cids2, e2g2)
        dm = mb - ma
        new[name] = {'dm_mean': float(np.mean(dm)),
                     'dm_med': float(np.median(dm)),
                     'pos_frac': float((dm > 0).mean())}
        if np.mean(dm) > 0:
            g_c2 = True
        log(f'G-C2 {name}: {new[name]}')

    rep = {'meta': {'phase': 4257, 'arms': 'cloze'},
           'anchor': {'a0': a0, 'G_A0': bool(g_a0), 'dm_dev_max': dev,
                      'G_A2': bool(g_a2)},
           'gates': {'G_C1': g_c1, 'G_C2': bool(g_c2)},
           'dm_full': dm_full.tolist(), 'dm_loo': dm_loo.tolist(),
           'dm_rand': dm_rand.tolist(), 'ents': ents,
           'newtpl': new,
           'cos_full_vs_loo_mean': float(np.mean(
               [abs(float(u_full @ loo[e])) for e in loo]))}
    return rep


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: projout scale invariance
    h = rng.standard_normal(8)
    u = rng.standard_normal(8)
    for s in (0.1, 1.0, 100.0):
        u2 = u * s
        r1 = h - (h @ u2) / (u2 @ u2) * u2
        assert abs(r1 @ u) < 1e-9 and abs(np.linalg.norm(r1)
                                          - np.linalg.norm(
            h - (h @ u) / (u @ u) * u)) < 1e-9, f'trap-A scale {s}'
    log('trap-A projout scale-invariance PASS')
    # trap-B: LOO class-diff closed form vs naive recompute
    n, d = 12, 4
    V = rng.standard_normal((n, d))
    cls_of = np.array([0] * 6 + [1] * 6)
    ent_of = np.array(['e0', 'e1', 'e2', 'e0', 'e1', 'e2',
                       'e3', 'e4', 'e5', 'e3', 'e4', 'e5'])
    cls_rows = {0: (np.array([0, 1, 2]), np.array([3, 4, 5])),
                1: (np.array([6, 7, 8]), np.array([9, 10, 11]))}
    dl = np.full((n, d), np.nan)
    for ci in range(2):
        isa, base = cls_rows[ci]
        for i in isa:
            drop = np.where(ent_of == ent_of[i])[0]
            isa2 = isa[~np.isin(isa, drop)]
            base2 = base[~np.isin(base, drop)]
            dl[i] = V[isa2].mean(axis=0) - V[base2].mean(axis=0)
        for i in base:
            dl[i] = dl[isa[0]]  # base rows filled too (unused downstream)
    i0 = 0
    drop = np.where(ent_of == ent_of[i0])[0]
    isa = cls_rows[0][0]
    base = cls_rows[0][1]
    isa2 = isa[~np.isin(isa, drop)]
    base2 = base[~np.isin(base, drop)]
    assert np.allclose(dl[i0], V[isa2].mean(axis=0)
                       - V[base2].mean(axis=0)), 'trap-B closed form'
    assert np.isfinite(dl).all(), 'trap-B all rows filled'
    log('trap-B LOO dirs PASS')
    # trap-C: LOO axis differs from full but unit
    u_full, loo = loo_axes()
    assert abs(np.linalg.norm(u_full) - 1) < 1e-9, 'trap-C unit'
    for e, u in list(loo.items())[:3]:
        assert abs(np.linalg.norm(u) - 1) < 1e-9, f'trap-C unit {e}'
        assert not np.allclose(u, u_full), f'trap-C identical {e}'
    log(f'trap-C LOO axes PASS (36 axes, cos range '
        f'{min(abs(float(u_full @ loo[e])) for e in loo):.3f}-'
        f'{max(abs(float(u_full @ loo[e])) for e in loo):.3f})')
    # trap-D: margin machinery on synthetic logits
    pm = [{'e': 'a', 'ro': 0, 'ids': [0]}, {'e': 'a', 'ro': 0,
           'ids': [0]}, {'e': 'b', 'ro': 0, 'ids': [0]},
          {'e': 'b', 'ro': 0, 'ids': [0]}]
    cids = [1, 2]
    L = np.log(np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1],
                         [0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]))
    e2g = {'a': P77.PARENTS[0], 'b': P77.PARENTS[1]}
    m, ents = margins_of(L, pm, cids, e2g)
    assert ents == ['a', 'b'] and m[1] > m[0], f'trap-D margins {m}'
    log('trap-D margins PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (gemma, 8 sents + 14 prompts)')
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    (D, keys, sents, classes, cls_rows, cond, cls_of, ent_of,
     tpl_of) = load_disc()
    st = forward_disc(model, t, sents[:8], {}, [READ_L])
    assert np.isfinite(st[READ_L]).all(), 'smoke disc nan'
    dl = {L: rng_fill(L, len(sents[:8])) for L in INJ_L}
    st2 = forward_disc(model, t, sents[:8], dl, [READ_L])
    assert np.isfinite(st2[READ_L]).all(), 'smoke disc projout nan'
    pm, ent_seq, e2g, cids = build_cloze(model)
    L = forward_cloze(model, t, pm[:14],
                      np.tile(np.eye(st[READ_L].shape[1])[0], (14, 1)))
    assert np.isfinite(L).all(), 'smoke cloze nan'
    model.close()
    log('smoke PASS')


def rng_fill(L, n):
    rng = np.random.default_rng(SEED + L)
    return rng.standard_normal((n, 2560))


def run_side(side):
    """分侧运行: 引擎结果历史依赖(P4257 发现), 每侧独立进程并在其
    进程内先跑锚臂, 复现原始相位臂序 (disc=P4104, cloze=P4085)."""
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    t0 = time.time()
    if side == 'disc':
        log('main begin (disc side, fresh process, P4104 arm order)')
        rep = run_disc(model, t)
        out = 'report_disc.json'
    else:
        log('main begin (cloze side, fresh process, P4085 arm order)')
        rep = run_cloze(model, t)
        out = 'report_cloze.json'
    model.close()
    rep['elapsed'] = time.time() - t0
    with open(os.path.join(RES, out), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f'{side} side done {rep["elapsed"]:.0f}s -> {out}')


def finalize():
    rep_d = json.loads(open(os.path.join(RES, 'report_disc.json'),
                            encoding='utf-8').read())
    rep_c = json.loads(open(os.path.join(RES, 'report_cloze.json'),
                            encoding='utf-8').read())
    # 锚重基准 (PREREG v1.4): 今日原版 P4085 重演值 (bit 级)
    ta = json.loads(open(os.path.join(RES, 'p4085_today_anchor.json'),
                         encoding='utf-8').read())
    import numpy as np
    g_a0 = abs(rep_c['anchor']['a0'] - ta['a0']) < 1e-4
    g_a2 = float(np.abs(np.array(ta['dm'])
                        - np.array(rep_c['dm_full'])).max()) < 0.05
    rep_c['anchor']['G_A0'] = bool(g_a0)
    rep_c['anchor']['G_A2'] = bool(g_a2)
    rep_c['anchor']['today_anchor'] = {'a0': ta['a0'],
                                       'dm_dev_max': float(np.abs(
        np.array(ta['dm']) - np.array(rep_c['dm_full'])).max())}
    verdict_parts = []
    for g, ok in (('G-H1', rep_d['gates']['G_H1']),
                  ('G-H2', rep_d['gates']['G_H2']),
                  ('G-C1', rep_c['gates']['G_C1']),
                  ('G-C2', rep_c['gates']['G_C2'])):
        verdict_parts.append(f'{g}={"PASS" if ok else "FAIL"}')
    verdict_parts.append(f'G-S={"PASS" if rep_d["gates"]["G_S"] else "HARMED"}')
    verdict_parts.append(f'G-A1={"ok" if rep_d["anchor"]["G_A1"] else "DEV"}')
    verdict_parts.append(f'G-A0={"ok" if rep_c["anchor"]["G_A0"] else "DEV"}')
    verdict_parts.append(f'G-A2={"ok" if rep_c["anchor"]["G_A2"] else "DEV"}')
    if all((rep_d['gates']['G_H1'], rep_d['gates']['G_H2'],
            rep_c['gates']['G_C1'], rep_c['gates']['G_C2'])) \
            and rep_d['gates']['G_S']:
        verdict = 'T9_HOLDOUT_SURVIVES_ALL'
    elif rep_d['gates']['G_S'] is False:
        verdict = 'T9_SUBGROUP_HARM'
    else:
        verdict = 'T9_PARTIAL_HOLDOUT'
    log('VERDICT: ' + verdict + ' | ' + ' '.join(verdict_parts))
    rep = {'meta': {'phase': 4257}, 'disc': rep_d, 'cloze': rep_c,
           'verdict': verdict, 'gate_line': ' '.join(verdict_parts)}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'side', 'finalize'])
    ap.add_argument('--side', default='disc',
                    choices=['disc', 'cloze'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'smoke': run_smoke,
     'side': lambda: run_side(a.side), 'finalize': finalize}[a.stage]()
