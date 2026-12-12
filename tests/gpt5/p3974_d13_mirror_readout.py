# -*- coding: utf-8 -*-
"""P3974 (D13): mirror-steepness readout localization.
Where downstream is the mirror (=-off) penalty/gain read out?
GLM4-9B (mirror pain +1.7942 prototype, 3967 frozen): E1 layer curve of
mirror injection site, E2 cancel injection (+off) at downstream layers,
E3 mirror-response units (|dHH|xdown @L37 between KO16 and MI@36 arms).
gemma-3-4b in-band (mirror gain -0.7481, 3972 frozen): E1g layer curve +
E2g cancel (observation), symbol-flip comparison.
Prereg: research/glm5/docs/P3974_D13_MIRROR_READOUT_PREREG_v1.md
Discipline: engine shas asserted (GLM from 3967 freeze, gemma 3970 freeze).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402
from p3966_d6_sent_offset import unit_scores                   # noqa: E402

OUT = Path('tests/gpt5/result/p3974_d13_mirror_readout')
GLM_ENGINE_SHA = None          # filled from 3967 freeze below
GEMMA_ENGINE_SHA = ('c6d9a194960088559eb0371fb426351b9825bb97d720791ea'
                    '116a5e1e5597dd2')
ANCH_G_KO16 = -0.1078
ANCH_G_MIRROR = 1.7942
ANCH_KO16 = -0.6799            # gemma in-band
ANCH_MIRROR = -0.7481
GEMMA_TOP16 = [5898, 4762, 1514, 6341, 7183, 9971, 9690, 9234,
               6520, 4578, 7704, 9574, 6213, 3446, 8295, 9926]
ANCHOR_TOP1 = 9054.0
SEED = 39741
MI_LAYERS_G = [28, 30, 32, 34, 36, 38]
CANCEL_LAYERS_G = [37, 38, 39]
MI_LAYERS_K = [16, 20, 24, 28, 32]
K_SITE = 32                    # gemma injection site (per 3972)
G_ANCH_KO = 0.02
G_ANCH_MIR = 0.15
G_M1 = 0.5
G_M2 = 0.3
G_M3 = 0.5
G_M4 = 0.15
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def loss_forward_inj2(model, prompts, ko_layer=None, ko_idx=None,
                      ko_layer2=None, ko_idx2=None, off_layer=None,
                      off_rows=None, off_layer2=None, off_rows2=None,
                      batch=None):
    """p3966 CE protocol + two KO sites + TWO offset injection layers."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = batch or p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    with t.no_grad():
        for st in range(0, n, B):
            chunk = list(range(st, min(st + B, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            is_p0 = (pos == 0) & vb
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            orows = (np.stack([off_rows[i] for i in chunk])
                     if off_rows is not None else None)
            orows2 = (np.stack([off_rows2[i] for i in chunk])
                      if off_rows2 is not None else None)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        idx = t.as_tensor(np.asarray(ko_idx),
                                          device=hh.device)
                        hh[:, :, idx] = 0
                    if b == ko_layer2 and ko_idx2 is not None:
                        hh = hh.clone()
                        idx2 = t.as_tensor(np.asarray(ko_idx2),
                                           device=hh.device)
                        hh[:, :, idx2] = 0
                    xb = pp + layer.mlp.down_proj(hh)
                    for ol, orw in ((off_layer, orows),
                                    (off_layer2, orows2)):
                        if b == ol and orw is not None:
                            p0r, p0c = is_p0.nonzero(as_tuple=True)
                            off_t = t.as_tensor(orw, dtype=xb.dtype,
                                                device=xb.device)
                            xb = xb.clone()
                            xb[p0r, p0c] += off_t
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            tot_tok += int(row_tok.sum())
            tot_ce += float(ce.sum())
    return dict(loss=round(tot_ce / max(tot_tok, 1), 4))


def capture_hh_inj(model, seqs, hh_layer, ko_layer=None, ko_idx=None,
                   off_layer=None, off_rows=None):
    """HH@pos0 at hh_layer with optional KO and offset injection."""
    t = model.t
    enc = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    n = len(enc)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(enc):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    is_p0 = (pos == 0) & vb
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    cap = None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        orows = (np.stack(off_rows) if off_rows is not None else None)
        for b in range(hh_layer + 1):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(n, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                if b == ko_layer and ko_idx is not None:
                    hh = hh.clone()
                    idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                    hh[:, :, idx] = 0
                xb = pp + layer.mlp.down_proj(hh)
                if b == off_layer and orows is not None:
                    off_t = t.as_tensor(orows, dtype=xb.dtype,
                                        device=xb.device)
                    xb = xb.clone()
                    xb[p0r, p0c] += off_t
                if b == hh_layer:
                    cap = hh[p0r, p0c].detach().cpu().float().numpy()
    return cap


def g_loss_inj2(model, prompts, ko_layer=None, ko_idx=None,
                ko_layer2=None, ko_idx2=None, off_layer=None,
                off_rows=None, off_layer2=None, off_rows2=None):
    """Gemma in-band (BOS, pos1-keyed) CE with two offset injections.
    Mirrors p3972.loss_forward_inj_pos1 structure."""
    from p3970_d9_fourth_model import g_fwd_layer
    t = model.t
    n = len(prompts)
    bos = model.tok.bos_token_id
    enc = [[bos] + model.tok.encode(p, add_special_tokens=False)
           for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    with t.no_grad():
        for st in range(0, n, B):
            chunk = list(range(st, min(st + B, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            is_p1 = (pos == 1) & vb
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            o1 = (np.stack([off_rows[i] for i in chunk])
                  if off_rows is not None else None)
            o2 = (np.stack([off_rows2[i] for i in chunk])
                  if off_rows2 is not None else None)
            for b in range(len(model.layers)):
                if b == off_layer:
                    xb, _, _ = g_fwd_layer(
                        model, b, xb, ang, mask, ko_layer=ko_layer,
                        ko_idx=ko_idx, ko_layer2=ko_layer2, ko_idx2=ko_idx2,
                        off_layer=b, off_rows=o1, is_p0=is_p1)
                elif b == off_layer2:
                    xb, _, _ = g_fwd_layer(
                        model, b, xb, ang, mask, ko_layer=ko_layer,
                        ko_idx=ko_idx, ko_layer2=ko_layer2, ko_idx2=ko_idx2,
                        off_layer=b, off_rows=o2, is_p0=is_p1)
                else:
                    xb, _, _ = g_fwd_layer(
                        model, b, xb, ang, mask, ko_layer=ko_layer,
                        ko_idx=ko_idx, ko_layer2=ko_layer2, ko_idx2=ko_idx2,
                        off_layer=None, off_rows=None, is_p0=is_p1)
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            tot_tok += int(row_tok.sum())
            tot_ce += float(ce.sum())
    return dict(loss=round(tot_ce / max(tot_tok, 1), 4))


def g_pos1_states(model, prompts, n_layers, ko_layer=None, ko_idx=None):
    """Gemma pos1 out-states per layer (BOS batch). (L, n, d) f32."""
    from p3970_d9_fourth_model import g_fwd_layer
    t = model.t
    bos = model.tok.bos_token_id
    enc = [[bos] + model.tok.encode(p, add_special_tokens=False)
           for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    n = len(enc)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(enc):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    is_p1 = (pos == 1) & vb
    pc = is_p1.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    out = []
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            xb, _, _ = g_fwd_layer(model, b, xb, ang, mask,
                                   ko_layer=ko_layer, ko_idx=ko_idx)
            out.append(xb[pc[0], pc[1]].detach().cpu().float().numpy())
    return np.stack(out)


def main(smoke=False):
    global T0, GLM_ENGINE_SHA
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, mi_layers_g=MI_LAYERS_G,
                           cancel_layers_g=CANCEL_LAYERS_G,
                           mi_layers_k=MI_LAYERS_K, smoke=smoke))
    # engine shas from prior freezes
    for ln in Path('tests/gpt5/result/p3967_d7_direction_terrain_freeze.txt') \
            .read_text().splitlines():
        if ln.startswith('engine_glm_v2='):
            GLM_ENGINE_SHA = ln.split('=', 1)[1].strip()
    sha_glm = hashlib.sha256(
        Path('tests/glm5/kv_bf_glm9.py').read_bytes()).hexdigest()
    sha_k = hashlib.sha256(
        Path('tests/glm5/kv_bf_gemma3.py').read_bytes()).hexdigest()
    assert sha_k == GEMMA_ENGINE_SHA, 'gemma engine drift'
    res['frozen'].update(glm_engine_sha=sha_glm, gemma_engine_sha=sha_k)
    rng = np.random.default_rng(SEED)
    # ================= PART G: GLM4-9B =================
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        assert sha_glm[:16] == GLM_ENGINE_SHA, \
            'GLM engine drift vs 3967 freeze'
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        res['frozen']['top16_g_head'] = top16g[:4]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=4,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi36 = -off36
        res['g_off_norm'] = round(
            float(np.linalg.norm(off36, axis=1).mean()), 1)
        arms_g = [('NAT', dict()),
                  ('KO16', dict(ko_layer=4, ko_idx=top16g))]
        for L in MI_LAYERS_G:
            arms_g.append((f'MI@{L}', dict(ko_layer=4, ko_idx=top16g,
                                           off_layer=L, off_rows=rows(mi36))))
        for L2 in CANCEL_LAYERS_G:
            arms_g.append((f'MI@36+CAN@{L2}',
                           dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                                off_rows=rows(mi36), off_layer2=L2,
                                off_rows2=rows(off36))))
        # E3: mirror-response units at L37
        hh_ko = capture_hh_inj(gm, neutral, 37, ko_layer=4, ko_idx=top16g)
        hh_mi = capture_hh_inj(gm, neutral, 37, ko_layer=4, ko_idx=top16g,
                               off_layer=36, off_rows=rows(mi36))
        m_units, m_scores = unit_scores(gm, 37, hh_ko, hh_mi)
        res['G_mirror_units'] = dict(top16=m_units[:16],
                                     score_head=m_scores[:16])
        rng2 = np.random.default_rng(SEED + 1)
        rand_u = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        arms_g += [
            ('MI@36+KOd16@37', dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                                    off_rows=rows(mi36), ko_layer2=37,
                                    ko_idx2=m_units[:16])),
            ('MI@36+KOd4@37', dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                                   off_rows=rows(mi36), ko_layer2=37,
                                   ko_idx2=m_units[:4])),
            ('MI@36+KORAND16@37', dict(ko_layer=4, ko_idx=top16g,
                                       off_layer=36, off_rows=rows(mi36),
                                       ko_layer2=37, ko_idx2=rand_u)),
        ]
        res['G_arms'] = {}
        for aname, kw in arms_g:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms_g if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART K: gemma-3-4b in-band =================
    from kv_bf_gemma3 import Engine as KEngine
    km = KEngine()
    try:
        assert km.tok.bos_token_id == 2 and len(km.layers) == 34
        natk = g_pos1_states(km, neutral, len(km.layers))
        kok = g_pos1_states(km, neutral, len(km.layers), ko_layer=11,
                            ko_idx=GEMMA_TOP16)
        off32 = (natk[K_SITE] - kok[K_SITE]).astype(np.float64)
        mi32 = -off32
        res['k_off_norm'] = round(
            float(np.linalg.norm(off32, axis=1).mean()), 1)
        arms_k = [('NAT', dict()),
                  ('KO16', dict(ko_layer=11, ko_idx=GEMMA_TOP16))]
        for L in MI_LAYERS_K:
            arms_k.append((f'MI@{L}', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                           off_layer=L, off_rows=rows(mi32))))
        arms_k.append(('MI@32+CAN@33',
                       dict(ko_layer=11, ko_idx=GEMMA_TOP16, off_layer=K_SITE,
                            off_rows=rows(mi32), off_layer2=33,
                            off_rows2=rows(off32))))
        res['K_arms'] = {}
        for aname, kw in arms_k:
            lr = g_loss_inj2(km, neutral, **kw)
            res['K_arms'][aname] = lr
            print(f'K {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natk_loss = res['K_arms']['NAT']['loss']
        res['K_d'] = {a: round(res['K_arms'][a]['loss'] - natk_loss, 4)
                      for a, _ in arms_k if a != 'NAT'}
        print('K d:', json.dumps(res['K_d']), flush=True)
    finally:
        km.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        gd, kd = res['G_d'], res['K_d']
        # anchors
        res['anchor'] = dict(
            ko16=gd['KO16'], mirror=gd['MI@36'],
            ko16_ok=abs(gd['KO16'] - ANCH_G_KO16) <= G_ANCH_KO,
            mirror_ok=abs(gd['MI@36'] - ANCH_G_MIRROR) <= G_ANCH_MIR)
        if not res['anchor']['ko16_ok']:
            fails.append('G-anchor-ko16')
        if not res['anchor']['mirror_ok']:
            fails.append('G-anchor-mirror')
        if not abs(kd['KO16'] - ANCH_KO16) <= 0.05:
            fails.append('K-anchor-ko16')
        if not abs(kd['MI@32'] - ANCH_MIRROR) <= 0.08:
            fails.append('K-anchor-mirror')
        # G-M1 layer curve
        curve = {L: gd[f'MI@{L}'] for L in MI_LAYERS_G}
        res['g_layer_curve'] = curve
        peak_l = max(curve, key=lambda L: abs(curve[L]))
        up_min = min(abs(curve[L]) for L in MI_LAYERS_G if L <= 34)
        res['g_m1'] = dict(peak_layer=peak_l, peak_d=curve[peak_l],
                           up_min=round(up_min, 4),
                           ratio=round(up_min / max(abs(curve[36]), 1e-6), 3))
        if not (peak_l == 36
                and up_min < G_M1 * abs(curve[36])):
            fails.append('G-M1')
        # G-M2 cancel localization
        pain = gd['MI@36'] - gd['KO16']
        cans = {L: round(gd[f'MI@36+CAN@{L}'] - gd['KO16'], 4)
                for L in CANCEL_LAYERS_G}
        res['g_m2'] = dict(pain=round(pain, 4), residual=cans)
        best_l = min(cans, key=lambda L: abs(cans[L]))
        ok2 = abs(cans[best_l]) <= G_M2 * abs(pain)
        res['g_m2'].update(best_layer=best_l,
                           elim=round(1 - abs(cans[best_l]) / abs(pain), 3),
                           ok=bool(ok2))
        if not ok2:
            fails.append('G-M2')
        # G-M3 mirror-response units
        pain_m = gd['MI@36'] - gd['KO16']
        res_ko = gd['MI@36+KOd16@37'] - gd['KO16']
        res_rand = gd['MI@36+KORAND16@37'] - gd['KO16']
        res['g_m3'] = dict(kod16_residual=round(res_ko, 4),
                           kod4_residual=round(gd['MI@36+KOd4@37']
                                               - gd['KO16'], 4),
                           rand_residual=round(res_rand, 4))
        ok3 = (abs(res_ko) <= G_M3 * abs(pain_m)
               and abs(res_rand) > G_M3 * abs(pain_m))
        res['g_m3']['ok'] = bool(ok3)
        if not ok3:
            fails.append('G-M3')
        # G-M4 gemma layer curve non-flat
        curvek = {L: kd[f'MI@{L}'] for L in MI_LAYERS_K}
        res['k_layer_curve'] = curvek
        spread = max(abs(v) for v in curvek.values()) - \
            min(abs(v) for v in curvek.values())
        res['g_m4'] = dict(spread=round(spread, 4), threshold=G_M4,
                           ok=bool(spread >= G_M4))
        if not spread >= G_M4:
            fails.append('G-M4')
    res['verdict'] = ('SMOKE-SKIP' if smoke else
                      ('ALL-PASS' if not fails else 'FAILED'))
    res['failed_gates'] = fails
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    print(f'done: {res["verdict"]} failed={fails} '
          f'wall={res["wall_min"]}min', flush=True)
    return res


def selftest():
    import torch
    # mirror vector structure
    off = np.array([[1.0, -2.0], [3.0, 0.5]])
    mi = -off
    assert np.allclose(mi, -off)
    # two-injection layer routing logic
    layers_hit = []
    for b in range(5):
        for ol in (2, 4):
            if b == ol:
                layers_hit.append(b)
    assert layers_hit == [2, 4]
    # G-M1 logic
    curve = {28: 0.1, 30: 0.2, 32: 0.3, 34: 0.4, 36: 1.8, 38: 0.0}
    peak = max(curve, key=lambda L: abs(curve[L]))
    up_min = min(abs(curve[L]) for L in curve if L <= 34)
    assert peak == 36 and up_min < 0.5 * abs(curve[36])
    # G-M2 elimination formula
    pain = 1.79 - (-0.11)
    resid = 0.4
    assert (1 - abs(resid) / abs(pain)) > 0.7
    # G-M3 residual logic
    assert abs(0.4) <= 0.5 * abs(pain) and abs(1.0) > 0.5 * abs(pain)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
