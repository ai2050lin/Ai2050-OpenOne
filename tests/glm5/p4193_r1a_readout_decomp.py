#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4193 R1A_READOUT_DECOMP — readout-side nonlinearity channel decomposition.

Part A (zero GPU, P4182 frozen goldrow_data): anchor + dose exponents of
  raw norm / normalized displacement / angle / behavior / margin.
Part B (light GPU): h34 tangential vs radial counterfactual arms
  (P4040-style single-layer injection, full 252-row batch).
Gates frozen in tests/glm5/result/p4193_r1a_readout_decomp/PREREG_v1.md.
"""
import json
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
RES = 'tests/glm5/result'
OUT = os.path.join(RES, 'p4193_r1a_readout_decomp')
os.makedirs(OUT, exist_ok=True)
EPS = 1.5625e-07
MODEL_DIR = 'models/hf/glm4-9b-chat-hf'
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
B_DOSES = [1.0, 2.0, 4.0]
LOGF = os.path.join(OUT, 'run_log.txt')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def slope(doses, vals):
    """Least-squares log-log slope of median vals vs doses."""
    x = np.log(np.asarray(doses, dtype=np.float64))
    y = np.log(np.asarray(vals, dtype=np.float64) + 1e-12)
    return float(np.polyfit(x, y, 1)[0])


def selftest():
    rng = np.random.default_rng(4193)
    r = {}
    # s1 slope recovery
    d = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    vals = [0.1 * (x ** 1.5) for x in d]
    assert abs(slope(d, vals) - 1.5) < 1e-6
    r['s1_slope'] = 'ok'
    # s2 rmsnorm scale invariance
    from p4181_r4b_conversion import rmsnorm_forward
    h = rng.standard_normal((3, 16))
    gamma = rng.uniform(0.5, 1.5, 16)
    assert np.allclose(rmsnorm_forward(3.7 * h, gamma),
                       rmsnorm_forward(h, gamma), atol=1e-8)
    r['s2_scale_inv'] = 'ok'
    # s3 radial/tangential split
    g = h / np.linalg.norm(h, axis=1, keepdims=True)
    D = rng.standard_normal((3, 16))
    rad = (D * g).sum(-1, keepdims=True) * g
    assert np.allclose(((D - rad) * g).sum(-1), 0, atol=1e-9)
    r['s3_split'] = 'ok'
    log('selftest PASS ' + json.dumps(r))
    return r


def load_weights(cand):
    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')[cand].float().numpy().astype(
            np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    return Wg, gamma


def rmsnorm(h, gamma):
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
    return h / rms * gamma[None, :]


def part_a():
    from p4181_r4b_conversion import rmsnorm_forward
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose/goldrow_data.npz'))
    gold_rows = z['gold_rows']
    h39_base = z['h39_base'].astype(np.float64)
    # entity/parent structure (P4040 convention)
    m20 = json.load(open(os.path.join(RES, 'p4020_cone_src/materials.json'),
                         encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    assert len(es) == 36
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    gold_tok = np.array(cand)[np.array(gold_j)]
    Wg, gamma = load_weights(cand)

    rep = {'anchor': {}, 'exponents': {}, 'margin': {}}
    # A1 anchor: recompute readout from h39 vs frozen logits (gold rows,
    # 7 candidate columns)
    amed, amax = [], []
    for d in DOSES:
        h39_d = z[f'h39_same_{d}'].astype(np.float64)
        lg_saved = z[f'lg_same_{d}'].astype(np.float64)
        lg_recomp = rmsnorm_forward(h39_d, gamma) @ Wg.T
        diff = np.abs(lg_recomp - lg_saved[np.arange(36)[:, None], cand])
        amed.append(float(np.median(diff)))
        amax.append(float(diff.max()))
    a1 = bool(max(amed) <= 0.05 and max(amax) <= 0.50)
    rep['anchor'] = {'median_max': max(amed), 'max_max': max(amax),
                     'pass': a1}
    log(f'A1 anchor: med={max(amed):.4f} max={max(amax):.4f} pass={a1}')

    # dose exponents
    behav, norms, disps, thetas = [], [], [], []
    hnorm_base = np.linalg.norm(h39_base, axis=1)
    hn_base = rmsnorm_forward(h39_base, gamma)
    for d in DOSES:
        h39_d = z[f'h39_same_{d}'].astype(np.float64)
        lg_d = z[f'lg_same_{d}'].astype(np.float64)
        lg_b = z['logits_base'].astype(np.float64)
        dlog = lg_d[np.arange(36), gold_tok[np.arange(36)]] - \
            lg_b[np.arange(36), gold_tok[np.arange(36)]]
        behav.append(float(np.median(np.abs(dlog))))
        norms.append(float(np.median(np.linalg.norm(h39_d, axis=1)
                                     / hnorm_base)))
        dn = rmsnorm_forward(h39_d, gamma) - hn_base
        disps.append(float(np.median(np.linalg.norm(dn, axis=1))))
        cos = (h39_d * h39_base).sum(1) / (
            np.linalg.norm(h39_d, axis=1) * hnorm_base + 1e-12)
        thetas.append(float(np.median(np.arccos(np.clip(cos, -1, 1)))))
        # margin structure
        do_all = lg_d - lg_b
        oth = []
        for i in range(36):
            ocols = [cand[j] for j in range(7) if j != gold_j[i]]
            oth.append(float(np.median(do_all[i, ocols])))
        rep['margin'][str(d)] = {'gold_med': float(np.median(dlog)),
                                 'others_med': float(np.median(oth)),
                                 'margin_med': float(np.median(
                                     dlog - np.array(oth)))}
    a_b = slope(DOSES, behav)
    b_norm = slope(DOSES, norms)
    b_disp = slope(DOSES, disps)
    b_theta = slope(DOSES, thetas)
    b_margin = slope(DOSES, [abs(rep['margin'][str(d)]['margin_med'])
                             for d in DOSES])
    # failure-action diagnostics (PREREG §1: third-channel registration)
    dnorms, aligns = [], []
    for d in DOSES:
        h39_d = z[f'h39_same_{d}'].astype(np.float64)
        dnorms.append(float(np.median(np.linalg.norm(h39_d - h39_base,
                                                     axis=1))))
        dn = rmsnorm_forward(h39_d, gamma) - hn_base
        wg = Wg[gold_j]                              # (36,7) gold rows
        wg_unit = wg / (np.linalg.norm(wg, axis=1, keepdims=True) + 1e-12)
        cs = (dn * wg_unit).sum(-1) / (np.linalg.norm(dn, axis=1) + 1e-12)
        aligns.append(float(np.median(np.abs(cs))))
    b_dnorm = slope(DOSES, dnorms)
    b_align = slope(DOSES, aligns)
    rep['exponents'] = {'alpha_behav': round(a_b, 3),
                        'beta_norm_ratio': round(b_norm, 3),
                        'beta_dnorm': round(b_dnorm, 3),
                        'beta_disp': round(b_disp, 3),
                        'beta_theta': round(b_theta, 3),
                        'beta_align': round(b_align, 3),
                        'align_additivity': round(b_disp + b_align, 3)}
    g_r2 = bool(abs(b_disp - a_b) <= 0.35 and b_norm <= b_disp - 0.20)
    rep['gates'] = {'a1': a1, 'r1a2_disp': g_r2,
                    'beta_margin': round(b_margin, 3)}
    log(f'exponents: behav={a_b:.3f} norm={b_norm:.3f} disp={b_disp:.3f} '
        f'theta={b_theta:.3f} margin={b_margin:.3f} pass={g_r2}')
    json.dump(rep, open(os.path.join(OUT, 'report_partA.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    return rep


def part_b():
    """h34 tangential/radial counterfactual (GPU)."""
    sys.path[:0] = ['tests/gpt5', 'tests/glm5']
    from p3962_d2_qwen14_cross import build_batch
    from kv_bf_glm9 import Engine
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose/goldrow_data.npz'))
    gold_rows = z['gold_rows']
    h34_base = z['h34_base'].astype(np.float64)
    m20 = json.load(open(os.path.join(RES, 'p4020_cone_src/materials.json'),
                         encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    model = Engine()
    tok = model.tok
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    gold_tok = np.array(cand)[np.array(gold_j)]
    lg_base = np.load(os.path.join(RES, 'p4040_usep/logits_base.npy'),
                      mmap_mode='r')
    N_LAYERS = 40
    BATCH = 72
    t = model.t

    def fwd_inject(comp36):
        """comp36 (36,4096) added at gold rows' position r after 34 blocks."""
        lgs = []
        with t.no_grad():
            pad = tok.pad_token_id
            for st in range(0, len(cloze), BATCH):
                chunk = cloze[st:st + BATCH]
                ids_list = [tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
                r = width - 2
                assert bool(vb[:, r].all())
                nn = ids.shape[0]
                xb = model.decoder.embed_tokens(ids).cuda()
                ang = model.rope(xb, pos)
                for b in range(34):
                    with model.block(b) as layer:
                        q, k, v = model.qkv(layer, xb, ang)
                        zz = model.attention(layer, q, k, v, mask)
                        zz = zz.reshape(nn, width, -1)
                        pp = xb + layer.self_attn.o_proj(zz)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
                # inject comps at gold rows within this packet
                rows_local = [i for i in range(st, min(st + BATCH, len(cloze)))
                              if i in set(gold_rows.tolist())]
                if rows_local:
                    comp = np.zeros((nn, 4096), dtype=np.float32)
                    for i in rows_local:
                        gi = gold_rows.tolist().index(i)
                        comp[i - st] = comp36[gi]
                    vt = t.from_numpy(comp).to(xb.device)
                    xb[range(nn), r] += vt.to(xb.dtype)
                for b in range(34, N_LAYERS):
                    with model.block(b) as layer:
                        q, k, v = model.qkv(layer, xb, ang)
                        zz = model.attention(layer, q, k, v, mask)
                        zz = zz.reshape(nn, width, -1)
                        pp = xb + layer.self_attn.o_proj(zz)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
                lgs.append(model.logits(xb[:, r]).float().detach()
                           .cpu().numpy())
                log(f'  packet {st // BATCH + 1}/'
                    f'{(len(cloze) + BATCH - 1) // BATCH}')
        return np.concatenate(lgs, 0)[gold_rows]

    rep = {'arms': {}}
    med_rat_t, med_rat_r = [], []
    for d in B_DOSES:
        h34_d = z[f'h34_same_{d}'].astype(np.float64)
        D = h34_d - h34_base
        g = h34_base / (np.linalg.norm(h34_base, axis=1, keepdims=True)
                        + 1e-12)
        rad = (D * g).sum(-1, keepdims=True) * g
        tan = D - rad
        lg_ref = np.load(os.path.join(
            RES, 'p4182_r5a_gain_dose/goldrow_data.npz'))[
                f'lg_same_{d}'].astype(np.float64)[
                    np.arange(36), gold_tok[np.arange(36)]]
        lg_bref = np.load(os.path.join(RES, 'p4040_usep/logits_base.npy'),
                          mmap_mode='r')[np.array(gold_rows)]\
            .astype(np.float64)[np.arange(36), gold_tok[np.arange(36)]]
        truth = lg_ref - lg_bref
        arm_res = {}
        full_dl = None
        for name, comp in (('full', D), ('radial', rad), ('tang', tan)):
            lg = fwd_inject(comp.astype(np.float32))
            dl = lg[np.arange(36), gold_tok[np.arange(36)]] - \
                lg_bref[np.arange(36)]
            if name == 'full':
                full_dl = dl
            arm_res[name] = {'med': float(np.median(dl)),
                             'abs_med': float(np.median(np.abs(dl)))}
            log(f'  d={d} {name}: med={np.median(dl):.3f} '
                f'absmed={np.median(np.abs(dl)):.3f} (truth med '
                f'{np.median(truth):.3f})')
        arm_res['truth_abs_med'] = float(np.median(np.abs(truth)))
        arm_res['anchor_med_absdiff'] = float(np.median(
            np.abs(full_dl - truth)))
        rep['arms'][str(d)] = arm_res
        med_rat_t.append(arm_res['tang']['abs_med']
                         / max(arm_res['full']['abs_med'], 1e-9))
        med_rat_r.append(arm_res['radial']['abs_med']
                         / max(arm_res['full']['abs_med'], 1e-9))
    anchors = [rep['arms'][str(d)]['anchor_med_absdiff'] for d in B_DOSES]
    g_b0 = bool(max(anchors) <= 0.50)
    g_r4 = bool(float(np.median(med_rat_t)) >= 0.70
                and float(np.median(med_rat_r)) <= 0.30)
    rep['gates'] = {'b0_anchor_med': [round(x, 4) for x in anchors],
                    'b0': g_b0,
                    'tang_ratio': [round(x, 3) for x in med_rat_t],
                    'rad_ratio': [round(x, 3) for x in med_rat_r],
                    'r1a4': g_r4}
    log(f'G-B0 anchor: med_absdiff={anchors} pass={g_b0}')
    log(f'G-R1a-4: tang={np.median(med_rat_t):.3f} '
        f'rad={np.median(med_rat_r):.3f} pass={g_r4}')
    log(f'G-R1a-4: tang={np.median(med_rat_t):.3f} '
        f'rad={np.median(med_rat_r):.3f} pass={g_r4}')
    json.dump(rep, open(os.path.join(OUT, 'report_partB.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    return rep


if __name__ == '__main__':
    selftest()
    if '--part-a' in sys.argv:
        part_a()
    elif '--part-b' in sys.argv:
        part_b()
    else:
        part_a()
        part_b()
