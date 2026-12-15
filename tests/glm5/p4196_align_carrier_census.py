#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4196 ALIGN_CARRIER_CENSUS — carrier census of the L34-39 gold-alignment
channel (heads + MLP units): first-order attribution patching + true
zero-ablation KO confirmation.

Protocol replicates P4182 exactly (252 cloze rows, BATCH=72, ops LOEO
r_off=2, all-row injection).  Targets: T_align = sum_i (delta_norm39_i .
w_gold_i); T_behav = sum_i dlogit_gold_i.  Census domain: blocks 34-39
(6x32 heads, 6x13696 MLP units).
PREREG: tests/glm5/result/p4196_align_carrier_census/PREREG_v1.md
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4196_align_carrier_census')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
P40 = os.path.join(RES, 'p4040_usep')
GOLDZ = os.path.join(RES, 'p4182_r5a_gain_dose', 'goldrow_data.npz')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
N_LAYERS = 40
INJECT_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
GAIN3 = [4131, 1643, 12551]
SEED = 4196
EPS = 1.5625e-07
DOSES_A = (1.0, 4.0)
N_HEADS, HEAD_DIM, INTER = 32, 128, 13696
TL = list(range(INJECT_L, N_LAYERS))

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def rmsnorm_np(h, gamma):
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
    return h / rms * gamma[None, :]


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def selftest():
    rng = np.random.default_rng(SEED)
    r = {}
    # s1: zero-ablation attribution identity on a linear model
    a = rng.standard_normal((5, 7))
    w = rng.standard_normal(7)
    T = float((a @ w).sum())
    grad = np.tile(w, (5, 1))
    pred = float(-(grad * a).sum())
    assert abs(pred - (-T)) < 1e-9
    r['s1_attr_identity'] = 'ok'
    x = rng.standard_normal(50)
    assert abs(spearman(x, x) - 1.0) < 1e-9 and spearman(x, -x) < -0.99
    r['s2_spearman'] = 'ok'
    h = rng.standard_normal((3, 16)) * 3
    gamma = rng.uniform(0.5, 1.5, 16)
    assert np.allclose(rmsnorm_np(h, gamma), rmsnorm_np(3.7 * h, gamma),
                       atol=1e-8)
    r['s3_rmsnorm'] = 'ok'
    log('selftest PASS ' + json.dumps(r))
    return r


def iter_packets(model, sentences):
    pad = model.tok.pad_token_id
    for st in range(0, len(sentences), BATCH):
        chunk = sentences[st:st + BATCH]
        ids_list = [model.tok.encode(s, add_special_tokens=False)
                    for s in chunk]
        ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
        r = width - 2
        assert bool(vb[:, r].all())
        yield st, ids, pos, mask, width, r


def forward_packet(model, ids, pos, mask, width, add_vecs, dose, ko=None,
                   grad_tail=False):
    """Blocks 0..33 no-grad, inject at r (all rows), tail 34..39.
    Returns (h39r (nn,4096) fp32 tensor, lg (nn,vocab) fp32 tensor,
    acts [(kind, layer, tensor)] when grad_tail)."""
    t = model.t
    nn = ids.shape[0]
    r = width - 2
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(INJECT_L):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
        vt = t.from_numpy(np.ascontiguousarray(
            np.asarray(add_vecs, dtype=np.float32))).cuda()
        xb[range(nn), r] = xb[range(nn), r] + (dose * vt).to(xb.dtype)
    if grad_tail:
        xb = xb.detach().requires_grad_(True)
    acts = []
    for b in TL:
        with model.block(b) as layer:
            if grad_tail:
                for p in layer.parameters():
                    p.requires_grad_(False)
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            if ko is not None and ko[0] == 'head' and ko[1] == b:
                z = z.clone()
                z[..., ko[2] * HEAD_DIM:(ko[2] + 1) * HEAD_DIM] = 0
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            if ko is not None and ko[0] == 'mlp' and ko[1] == b:
                hh = hh.clone()
                hh[..., ko[2]] = 0
            if grad_tail:
                acts.append(('head', b, z))
                acts.append(('mlp', b, hh))
            xb = pp + layer.mlp.down_proj(hh)
    h39r = xb[range(nn), r].float()
    lg = model.logits(xb[:, r]).float()
    return h39r, lg, acts


def run_nograd(model, sentences, add_vecs, dose, ko=None):
    """Full pass without grad.  Returns (h39 (nn,4096) np, lg (nn,vocab) np)."""
    t = model.t
    H, L = [], []
    with t.no_grad():
        for st, ids, pos, mask, width, r in iter_packets(model, sentences):
            av = add_vecs[st:st + ids.shape[0]]
            h39r, lg, _ = forward_packet(model, ids, pos, mask, width, av,
                                         dose, ko, grad_tail=False)
            H.append(h39r.cpu().numpy())
            L.append(lg.cpu().numpy())
    return np.concatenate(H), np.concatenate(L)


def gold_local(gold_rows, st, n):
    loc = [i - st for i in gold_rows if st <= i < st + n]
    glb = [i for i in gold_rows if st <= i < st + n]
    return np.array(loc, dtype=np.int64), np.array(glb, dtype=np.int64)


def attribution(model, sentences, add_vecs, dose, gold_rows, gamma_t, wg_t,
                h39b_t, lg_base_gold_t, gold_tok_t):
    """Grad pass over all packets; accumulates first-order zero-ablation
    attribution for T_align and T_behav over blocks 34-39 units."""
    t = model.t
    a = {}
    for k in ('head', 'mlp', 'head_b', 'mlp_b'):
        for l in TL:
            a[(k, l)] = np.zeros(N_HEADS if k.startswith('head') else INTER)
    c_all, dlog_all = [], []
    npk = (len(sentences) + BATCH - 1) // BATCH
    pk = 0
    for st, ids, pos, mask, width, r in iter_packets(model, sentences):
        pk += 1
        av = add_vecs[st:st + ids.shape[0]]
        h39r, lg, acts = forward_packet(model, ids, pos, mask, width, av,
                                        dose, None, grad_tail=True)
        gi, gg = gold_local(gold_rows, st, ids.shape[0])
        gi_t = t.as_tensor(gi).cuda()
        ent_t = t.as_tensor(gg).cuda() // 7
        dn = rmsnorm_t(h39r[gi_t], gamma_t) - h39b_t[ent_t]
        c_i = (dn * wg_t[ent_t]).sum(-1)
        T_align = c_i.sum()
        dlog_i = lg[gi_t, gold_tok_t[ent_t]] - lg_base_gold_t[ent_t]
        T_behav = dlog_i.sum()
        tens = [x[2] for x in acts]
        g_a = t.autograd.grad(T_align, tens, retain_graph=True,
                              allow_unused=True)
        g_b = t.autograd.grad(T_behav, tens, retain_graph=False,
                              allow_unused=True)
        for (kind, l, act), ga, gb in zip(acts, g_a, g_b):
            if ga is not None:
                contrib = -(ga.float() * act.float()).sum(dim=(0, 1))
                if kind == 'head':
                    contrib = contrib.view(N_HEADS, HEAD_DIM).sum(-1)
                a[('head' if kind == 'head' else 'mlp', l)] += \
                    contrib.detach().cpu().numpy()
            if gb is not None:
                contrib = -(gb.float() * act.float()).sum(dim=(0, 1))
                if kind == 'head':
                    contrib = contrib.view(N_HEADS, HEAD_DIM).sum(-1)
                a[('head_b' if kind == 'head' else 'mlp_b', l)] += \
                    contrib.detach().cpu().numpy()
        c_all.append(c_i.detach().cpu().numpy())
        dlog_all.append(dlog_i.detach().cpu().numpy())
        log(f'  dose {dose} packet {pk}/{npk}')
    return a, np.concatenate(c_all), np.concatenate(dlog_all)


def rmsnorm_t(h, gamma):
    import torch
    rms = torch.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
    return h / rms * gamma[None, :]


def main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子'}
        es = [e for e in es if e2c[e] in keep_c]
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'entities={len(es)} heads={model.heads}')

    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')[cand_ids].float().numpy()
        gamma_np = f.get_tensor('model.norm.weight').float().numpy()
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    wg_unit = Wg[gold_j] / np.linalg.norm(Wg[gold_j], axis=1, keepdims=True)
    z = np.load(GOLDZ)
    h39b_normed = rmsnorm_np(z['h39_base'].astype(np.float64),
                             gamma_np)              # (36,4096) frozen ref
    lg_base_frozen = z['logits_base'].astype(np.float64)
    h39same1_frozen = z['h39_same_1.0'].astype(np.float64)
    n_ent = len(es)
    if not SMOKE:
        assert n_ent == 36 and h39b_normed.shape[0] == 36

    gold_tok_arr = np.array(cand_ids)[np.array(gold_j)]
    # ---- ops exactly as P4040/P4182 -------------------------------------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    Dstate = {}
    with model.t.no_grad():
        for st, ids, pos, mask, width, r in iter_packets(model, sents):
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    zz = model.attention(layer, q, k, v, mask)
                    zz = zz.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(zz)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            out = xb[range(nn), r].float().detach().cpu().numpy()
            for j in range(nn):
                Dstate[keys[st + j]] = out[j]
    ops = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        ops[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]) / 2
    log('ops reconstructed')

    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    veccloth = np.concatenate([np.tile(ops[e], (7, 1)) for e in es], axis=0)

    # ---- base pass (G-A0 anchor) -----------------------------------------
    _, Lb = run_nograd(model, cloze, np.zeros_like(veccloth), 1.0)
    Lb_ref = np.load(os.path.join(P40, 'logits_base.npy'))
    g_diff = np.abs(Lb[gold_rows] - Lb_ref[gold_rows])
    base_dmed, base_dmax = float(np.median(g_diff)), float(g_diff.max())
    log(f'base anchor: med={base_dmed:.4f} max={base_dmax:.4f}')

    # ---- attribution passes (Part A) -------------------------------------
    t = model.t
    import torch
    gamma_t = torch.from_numpy(gamma_np.astype(np.float32)).cuda()
    wg_t = torch.from_numpy(wg_unit.astype(np.float32)).cuda()
    h39b_t = torch.from_numpy(h39b_normed.astype(np.float32)).cuda()
    gold_tok_t = torch.as_tensor(
        np.array(cand_ids)[np.array(gold_j)]).cuda()
    lg_base_gold_t = torch.from_numpy(
        lg_base_frozen[np.arange(len(gold_rows)),
                       np.array(cand_ids)[np.array(gold_j)]
                       ].astype(np.float32)).cuda()
    attr, full = {}, {}
    h39_live = {}
    for d in DOSES_A:
        a, c_all, dlog_all = attribution(model, cloze, veccloth, d,
                                         gold_rows, gamma_t, wg_t, h39b_t,
                                         lg_base_gold_t, gold_tok_t)
        attr[d] = a
        full[d] = {'c': c_all, 'dlog': dlog_all}
        log(f'attribution d={d} done: T_align={c_all.sum():.4f} '
            f'T_behav={dlog_all.sum():.4f}')
    # G-A2 state anchor (dose 1.0 live vs frozen) — main only (smoke entity
    # order differs from the frozen 36-entity table, pairing not meaningful)
    h39_live_1, _ = run_nograd(model, cloze, veccloth, 1.0)
    h39_live[1.0] = h39_live_1
    if SMOKE:
        s2_cos = s2_rel = None
        g_a2 = None
        log('SMOKE: G-A2 skipped (batch composition differs)')
    else:
        cosr = (h39_live_1[gold_rows] * h39same1_frozen).sum(1) / (
            np.linalg.norm(h39_live_1[gold_rows], axis=1)
            * np.linalg.norm(h39same1_frozen, axis=1) + 1e-12)
        rel = np.linalg.norm(h39_live_1[gold_rows] - h39same1_frozen,
                             axis=1) / (
            np.linalg.norm(h39same1_frozen, axis=1) + 1e-12)
        s2_cos, s2_rel = float(np.median(cosr)), float(np.median(rel))
        g_a2 = bool(s2_cos >= 0.999 and s2_rel <= 0.02)
        log(f'G-A2 state anchor: cos_med={s2_cos:.6f} relL2_med={s2_rel:.6f} '
            f'pass={g_a2}')

    # ---- candidate selection + KO (Part B) --------------------------------
    head_key = np.concatenate([attr[4.0][('head', l)] for l in TL])
    mlp_key = np.concatenate([attr[4.0][('mlp', l)] for l in TL])
    head_order = np.argsort(-np.abs(head_key))
    mlp_order = np.argsort(-np.abs(mlp_key))

    def unpack_head(flat_ix):
        li, h = divmod(int(flat_ix), N_HEADS)
        return ('head', TL[li], h)

    def unpack_mlp(flat_ix):
        li, u = divmod(int(flat_ix), INTER)
        return ('mlp', TL[li], u)

    rng = np.random.default_rng(SEED)
    cands = [unpack_head(i) for i in head_order[:6]]
    cands += [unpack_mlp(i) for i in mlp_order[:6]]
    cands.append(('mlp', 38, GAIN3[0]))
    cands.append(('head', 38, 27))
    cands.append(('head', rng.integers(INJECT_L, N_LAYERS),
                  int(rng.integers(0, N_HEADS))))
    cands.append(('mlp', int(rng.integers(INJECT_L, N_LAYERS)),
                  int(rng.integers(0, INTER))))
    cands.append(unpack_head(head_order[-1]))
    cands.append(unpack_mlp(mlp_order[-1]))
    cands = [(str(c[0]), int(c[1]), int(c[2])) for c in cands]
    seen = set()
    cands = [c for c in cands
             if not (c in seen or seen.add(c))]
    log(f'KO candidates ({len(cands)}): {cands}')

    ko_res = []
    h39b_ent = h39b_normed if not SMOKE else h39b_normed[:n_ent]
    for c in cands:
        rec = {'unit': c}
        for d in DOSES_A:
            h39_ko, lg_ko = run_nograd(model, cloze, veccloth, d, ko=c)
            dn = rmsnorm_np(h39_ko[gold_rows].astype(np.float64),
                            gamma_np) - h39b_ent
            c_ko = (dn * wg_unit).sum(-1)
            dlog_ko = np.array([lg_ko[r, g] - lg_base_frozen[i, g]
                                for i, (r, g) in
                                enumerate(zip(gold_rows, gold_tok_arr))])
            rec[f'd{d}'] = {
                'dT_align': float(c_ko.sum() - full[d]['c'].sum()),
                'dT_behav': float(dlog_ko.sum() - full[d]['dlog'].sum()),
                'pred_align': float(attr[d][('head' if c[0] == 'head'
                                             else 'mlp', c[1])][c[2]]),
                'pred_behav': float(attr[d][('head_b' if c[0] == 'head'
                                             else 'mlp_b', c[1])][c[2]])}
        ko_res.append(rec)
        log(f'KO {c}: dT_align(d4)={rec["d4.0"]["dT_align"]:+.4f} '
            f'pred={rec["d4.0"]["pred_align"]:+.4f}')

    # ---- gates ------------------------------------------------------------
    pa = spearman([abs(r['d4.0']['pred_align']) for r in ko_res],
                  [abs(r['d4.0']['dT_align']) for r in ko_res])
    pa1 = spearman([abs(r['d1.0']['pred_align']) for r in ko_res],
                   [abs(r['d1.0']['dT_align']) for r in ko_res])
    sg4 = float(np.mean([np.sign(r['d4.0']['pred_align'])
                         == np.sign(r['d4.0']['dT_align'])
                         for r in ko_res]))
    sg1 = float(np.mean([np.sign(r['d1.0']['pred_align'])
                         == np.sign(r['d1.0']['dT_align'])
                         for r in ko_res]))
    g_a1 = bool(max(pa, pa1) >= 0.5 and max(sg4, sg1) >= 0.6)
    g_a0 = bool(base_dmed <= 0.05 and base_dmax <= 0.5)
    pear = medd = None
    if not SMOKE:
        Ls_ref = np.load(os.path.join(P40, 'logits_same_1.0.npy'))
        truth = np.array([float(Ls_ref[r, g] - Lb_ref[r, g])
                          for r, g in zip(gold_rows, gold_tok_arr)])
        _, Lg1 = run_nograd(model, cloze, veccloth, 1.0)
        ours_d = np.array([float(Lg1[r, g] - Lb[r, g])
                           for r, g in zip(gold_rows, gold_tok_arr)])
        from scipy.stats import pearsonr
        pear = float(pearsonr(ours_d, truth).statistic)
        medd = float(abs(np.median(ours_d) - np.median(truth)))
        g_a0 = bool(g_a0 and pear >= 0.95 and medd <= 0.2)
        log(f'G-A0 behav anchor: pear={pear:.4f} med_diff={medd:.4f} '
            f'pass={g_a0}')

    # concentration labels (heads, |attr_align@d4|)
    total_h = np.abs(head_key).sum() + 1e-12
    total_m = np.abs(mlp_key).sum() + 1e-12
    top1_h = float(np.abs(head_key)[head_order[0]] / total_h)
    top8_h = float(np.abs(head_key)[head_order[:8]].sum() / total_h)
    top1_m = float(np.abs(mlp_key)[mlp_order[0]] / total_m)
    top8_m = float(np.abs(mlp_key)[mlp_order[:8]].sum() / total_m)
    lab_h = ('TOP1' if top1_h >= 0.20 else 'TOP8' if top8_h >= 0.50
             else 'DISTRIBUTED')
    lab_m = ('TOP1' if top1_m >= 0.20 else 'TOP8' if top8_m >= 0.50
             else 'DISTRIBUTED')
    # layer profile
    prof_h = {str(l): float(np.abs(attr[4.0][('head', l)]).sum())
              for l in TL}
    prof_m = {str(l): float(np.abs(attr[4.0][('mlp', l)]).sum())
              for l in TL}

    verdict = (f'CARRIER_ANCHOR_{int(g_a0)}_ATTR_{int(g_a1)}_HEAD_{lab_h}'
               f'_MLP_{lab_m}')
    rep = {
        'phase': 4196, 'model': 'glm', 'seed': SEED, 'smoke': SMOKE,
        'n_entities': n_ent, 'census_layers': TL,
        'anchors': {'base_med': base_dmed, 'base_max': base_dmax,
                    'state_cos_med': s2_cos, 'state_rel_med': s2_rel,
                    'g_a0': g_a0, 'g_a2': g_a2},
        'attr_valid': {'spearman_d4': pa, 'spearman_d1': pa1,
                       'sign_d4': sg4, 'sign_d1': sg1, 'g_a1': g_a1},
        'concentration': {'head_top1': top1_h, 'head_top8': top8_h,
                          'mlp_top1': top1_m, 'mlp_top8': top8_m,
                          'label_head': lab_h, 'label_mlp': lab_m},
        'layer_profile_abs_align_d4': {'head': prof_h, 'mlp': prof_m},
        'T_full': {str(d): {'T_align': float(full[d]['c'].sum()),
                            'T_behav': float(full[d]['dlog'].sum())}
                   for d in DOSES_A},
        'ko': ko_res,
        'verdict': verdict,
        'elapsed_s': round(time.time() - t0, 1),
    }
    if not SMOKE:
        rep['sha_script'] = sha256(os.path.abspath(__file__))[:16]
        rep['sha_prereg'] = sha256(os.path.join(
            OUT, 'PREREG_v1.md'))[:16]
    json.dump(rep, open(os.path.join(
        OUT, 'report_smoke.json' if SMOKE else 'report_main.json'), 'w',
        encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    if not SMOKE:
        np.savez_compressed(os.path.join(OUT, 'attr_scores.npz'),
                            **{f'head_align_d{d}':
                               np.concatenate([attr[d][('head', l)]
                                               for l in TL])
                               for d in DOSES_A},
                            **{f'mlp_align_d{d}':
                               np.concatenate([attr[d][('mlp', l)]
                                               for l in TL])
                               for d in DOSES_A},
                            **{f'head_behav_d{d}':
                               np.concatenate([attr[d][('head_b', l)]
                                               for l in TL])
                               for d in DOSES_A},
                            **{f'mlp_behav_d{d}':
                               np.concatenate([attr[d][('mlp_b', l)]
                                               for l in TL])
                               for d in DOSES_A},
                            c_full_d1=full[1.0]['c'],
                            c_full_d4=full[4.0]['c'],
                            dlog_full_d1=full[1.0]['dlog'],
                            dlog_full_d4=full[4.0]['dlog'])
    log(f'verdict={verdict} elapsed={rep["elapsed_s"]}s')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        main()
    else:
        selftest()
        main()
