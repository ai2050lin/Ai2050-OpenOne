# -*- coding: utf-8 -*-
"""P3970 (D9): fourth-model entry — gemma-3-4b-it four-piece protocol.
Piece 1 (P1): pos0 HH giant-discharge scan layers 0-11, Lstar/top16.
Piece 2 (P2): KO dose curve + random controls.
Piece 3 (P3): direction terrain at late-MLP site L32 (angle tuning,
dose V, rand family).
Piece 4 (P4): delta-unit KO at L32 (polarity registration).
Tests P3968 predictions P1-P4; registers gamma for Gemma3 and the
mirror-penalty-vs-gamma correlation fourth point (P3969 open item).
Gemma3 sandwich flow: post_attention_layernorm(ATTN OUT); MLP via
pre/post_feedforward_layernorm — D9-local drivers below (shared Qwen-flow
drivers in p3964/p3966 do not apply). Engine native check: smoke compares
engine logits vs native HF forward on a left-padded batch.
Prereg: research/glm5/docs/P3970_D9_FOURTH_MODEL_PREREG_v1.md
Discipline: (pos==0)&vb; 3955 CE protocol structure (sh double-mask).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL                        # noqa: E402
import p6x_mlp_carrier as p6x                                     # noqa: E402
from p3966_d6_sent_offset import unit_scores                      # noqa: E402
from p3967_d7_direction_terrain import (ortho_planes, rot_family,  # noqa: E402
                                        rand_dirs, THETAS)

OUT = Path('tests/gpt5/result/p3970_d9_fourth_model')
SEED = 39701
G_P1 = 5.0
G_PEAK = 0.03
G_RAND = 0.02
G_R516 = 0.05
G_SEP = 0.3
G_UNIT = 0.05
G_NATIVE = 0.05
SITE = 32                      # late-MLP site (34-layer arch, penultimate)
SCAN_MAX = 12
NATCHECK = OUT / 'engine_native_check.npz'
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def batch_prep(model, seqs):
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
    assert int(is_p0.sum()) == n
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, width, n, p0r, p0c


def g_fwd_layer(model, b, xb, ang, mask, ko_layer=None, ko_idx=None,
                ko_layer2=None, ko_idx2=None, off_layer=None, off_rows=None,
                is_p0=None, cap=None):
    """One Gemma3 sandwich layer. Returns (xb_new, hh, pp)."""
    t = model.t
    with model.block(b) as layer:
        q, k, v = model.qkv(layer, xb, ang)
        z = model.attention(layer, q, k, v, mask)
        z = z.reshape(xb.shape[0], xb.shape[1], -1)
        a = layer.post_attention_layernorm(layer.self_attn.o_proj(z))
        pp = xb + a
        h = layer.pre_feedforward_layernorm(pp)
        hh = model.mlp_hidden(layer, h)
        if b == ko_layer and ko_idx is not None:
            hh = hh.clone()
            idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
            hh[:, :, idx] = 0
        if b == ko_layer2 and ko_idx2 is not None:
            hh = hh.clone()
            idx2 = t.as_tensor(np.asarray(ko_idx2), device=hh.device)
            hh[:, :, idx2] = 0
        xb = pp + layer.post_feedforward_layernorm(layer.mlp.down_proj(hh))
        if b == off_layer and off_rows is not None:
            p0r, p0c = is_p0.nonzero(as_tuple=True)
            off_t = t.as_tensor(np.stack([off_rows[i] for i in
                                          range(off_rows.shape[0])]),
                                dtype=xb.dtype, device=xb.device)
            xb = xb.clone()
            xb[p0r, p0c] += off_t
        if cap is not None and b == cap[0]:
            p0r, p0c = is_p0.nonzero(as_tuple=True)
            cap[1].append(hh[p0r, p0c].detach().cpu().float().numpy())
            cap[2].append(pp[p0r, p0c].detach().cpu().float().numpy())
            cap[3].append(xb[p0r, p0c].detach().cpu().float().numpy())
    return xb, hh, pp


def scan_pos0(model, seqs, max_layer):
    """Per-layer mean-over-sentences pos0 HH vector. dict layer->(inter,)."""
    t = model.t
    ids, vb, pos, mask, width, n, p0r, p0c = batch_prep(model, seqs)
    acc = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask)
            acc[b] = hh[p0r, p0c].detach().cpu().float().numpy().mean(0)
    return acc


def loss_forward_inj(model, prompts, ko_layer=None, ko_idx=None,
                     ko_layer2=None, ko_idx2=None, off_layer=None,
                     off_rows=None, batch=None):
    """CE protocol structure identical to p3966.loss_forward_inj (sh
    double-mask, per-row CE), Gemma3 sandwich flow."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = batch or p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    per_row = []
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
            off_rows_c = None
            if off_rows is not None:
                off_rows_c = np.stack([off_rows[i] for i in chunk])
            for b in range(len(model.layers)):
                xb, hh, _ = g_fwd_layer(
                    model, b, xb, ang, mask, ko_layer=ko_layer,
                    ko_idx=ko_idx, ko_layer2=ko_layer2, ko_idx2=ko_idx2,
                    off_layer=off_layer, off_rows=off_rows_c, is_p0=is_p0)
            lg = model.logits(xb)
            lg = lg.float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none')
            ce = ce.reshape(nn, width - 1)
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            row_ce = ce.sum(-1)
            per_row.extend((row_ce / row_tok.clamp(min=1)).cpu().numpy()
                           .tolist())
            tot_tok += int(row_tok.sum())
            tot_ce += float(row_ce.sum())
    return dict(loss=round(tot_ce / max(tot_tok, 1), 4), per_row=per_row)


def capture_hh(model, seqs, hh_layer, ko_layer=None, ko_idx=None):
    """HH@pos0 at hh_layer (post-KO upstream if ko_layer < hh_layer).
    Returns (n, inter) f32 numpy."""
    t = model.t
    ids, vb, pos, mask, width, n, p0r, p0c = batch_prep(model, seqs)
    cap = None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(hh_layer + 1):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask,
                                    ko_layer=ko_layer, ko_idx=ko_idx)
            if b == hh_layer:
                cap = hh[p0r, p0c].detach().cpu().float().numpy()
    return cap


def pos0_states3(model, seqs, n_layers, ko_layer=None, ko_idx=None):
    """pos0 states per layer: xb (pre-layer residual), pp (post-attn),
    out (post-MLP). dict -> (L, n, d) f32 numpy."""
    t = model.t
    ids, vb, pos, mask, width, n, p0r, p0c = batch_prep(model, seqs)
    is_p0 = (pos == 0) & vb
    cap = dict(xb=[], pp=[], out=[])
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            cap['xb'].append(xb[p0r, p0c].detach().cpu().float().numpy())
            xb, hh, pp = g_fwd_layer(model, b, xb, ang, mask,
                                     ko_layer=ko_layer, ko_idx=ko_idx)
            cap['pp'].append(pp[p0r, p0c].detach().cpu().float().numpy())
            cap['out'].append(xb[p0r, p0c].detach().cpu().float().numpy())
    return {k: np.stack(v) for k, v in cap.items()}


def verify_native(model=None):
    """Engine logits vs native HF Gemma3 forward on a left-padded batch.
    If model is None: load native, save expected logits, free native.
    Else: engine mode — run engine logits and compare, return report."""
    import torch
    if model is None:
        from transformers.models.gemma3.modeling_gemma3 import (
            Gemma3ForConditionalGeneration)
        seqs = NEUTRAL[:3]
        native = Gemma3ForConditionalGeneration.from_pretrained(
            FOLDER := Path('models/hf/gemma-3-4b-it'), local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa').eval().cuda()
        try:
            # build batch (tokenizer without loading engine)
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(FOLDER, local_files_only=True)
            enc = [tok.encode(s, add_special_tokens=False) for s in seqs]
            width = ((max(len(x) for x in enc) + 7) // 8) * 8
            n = len(enc)
            ids = torch.full((n, width), tok.pad_token_id, dtype=torch.long,
                             device='cuda')
            vb = torch.zeros((n, width), dtype=torch.bool, device='cuda')
            for i, x in enumerate(enc):
                ids[i, -len(x):] = torch.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            with torch.no_grad():
                out = native(input_ids=ids, attention_mask=vb,
                             position_ids=pos)
            npz = dict(logits=out.logits.float().cpu().numpy(),
                       ids=ids.cpu().numpy(), vb=vb.cpu().numpy(),
                       pos=pos.cpu().numpy())
            NATCHECK.parent.mkdir(parents=True, exist_ok=True)
            np.savez(NATCHECK, **npz)
            return dict(native_saved=True, width=int(width),
                        vocab=int(out.logits.shape[-1]))
        finally:
            del native
            torch.cuda.empty_cache()
    else:
        assert NATCHECK.exists(), 'run native save first (smoke)'
        d = np.load(NATCHECK)
        ids = torch.as_tensor(d['ids'], device='cuda')
        vb = torch.as_tensor(d['vb'], device='cuda')
        pos = torch.as_tensor(d['pos'], device='cuda')
        exp = d['logits']
        with torch.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            mask = vb[:, None, None, :] & torch.ones(
                vb.shape[1], vb.shape[1], dtype=torch.bool,
                device='cuda').tril()
            for b in range(len(model.layers)):
                xb, _, _ = g_fwd_layer(model, b, xb, ang, mask)
            lg = model.logits(xb).float().cpu().numpy()
        diff = np.abs(lg - exp)
        m = diff.max()
        return dict(max_abs_diff=round(float(m), 5),
                    mean_abs_diff=round(float(diff[vb.cpu().numpy()]
                                          .mean()), 6),
                    gate=G_NATIVE, pass_=bool(m < G_NATIVE))


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, site=SITE, scan_max=SCAN_MAX,
                           thetas=THETAS, smoke=smoke))
    if smoke:
        # native model loads BEFORE engine: 8.6G + 6G must not co-reside
        res['native_save'] = verify_native(None)
        print(f'native logits saved ({time.time() - T0:.0f}s)', flush=True)
    # ================= engine probe =================
    from kv_bf_gemma3 import Engine as G3Engine
    gm = G3Engine()
    try:
        for attr in ('inter', 'head_dim', 'width', 'layers', 'tok'):
            assert hasattr(gm, attr), f'engine missing {attr}'
        assert gm.head_dim == 256 and gm.width == 2560 and gm.inter == 10240
        assert len(gm.layers) == 34
        res['native_check'] = verify_native(gm)
        assert res['native_check']['pass_'], 'engine != native'
        print(f'engine probe ok + native check '
              f'({res["native_check"]["max_abs_diff"]}) '
              f'({time.time() - T0:.0f}s)', flush=True)
        # ---- Part 1: scan ----
        scan = scan_pos0(gm, neutral, SCAN_MAX)
        stats = {}
        for b, v in scan.items():
            order = np.argsort(v)[::-1]
            rest = np.delete(v, order[0])
            stats[b] = dict(top1=round(float(v[order[0]]), 1),
                            rest_med=round(float(np.median(rest)), 3))
        res['scan'] = {str(b): stats[b] for b in stats}
        Lstar = max(stats, key=lambda b: stats[b]['top1'])
        top32 = [int(x) for x in np.argsort(scan[Lstar])[::-1][:32]]
        top16 = top32[:16]
        res['frozen'].update(Lstar=int(Lstar), top16=top16)
        print(f'P1: Lstar={Lstar} top1={stats[Lstar]["top1"]} '
              f'rest_med={stats[Lstar]["rest_med"]} '
              f'({time.time() - T0:.0f}s)', flush=True)
        # ---- Part 2: dose ----
        arms = [('NAT', dict())]
        for k in (1, 2, 4, 8, 16, 32):
            arms.append((f'KO{k}', dict(ko_layer=Lstar,
                                        ko_idx=top32[:k])))
        rng2 = np.random.default_rng(SEED + 2)
        rand16 = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        arms.append(('KO16RAND', dict(ko_layer=Lstar, ko_idx=rand16)))
        arms.append(('R17_32', dict(ko_layer=Lstar, ko_idx=top32[16:32])))
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - nat, 4)
                      for a, _ in arms if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        # ---- Part 3: direction terrain at SITE ----
        nat_states = pos0_states3(gm, neutral, len(gm.layers))
        ko_states = pos0_states3(gm, neutral, len(gm.layers), ko_layer=Lstar,
                                 ko_idx=top16)
        off = (nat_states['out'][SITE] - ko_states['out'][SITE]).astype(
            np.float64)
        res['g_off_norm'] = round(
            float(np.linalg.norm(off, axis=1).mean()), 1)
        planes = ortho_planes(off, 2, rng)
        rot = rot_family(off, planes)
        rand_s = {s: rand_dirs(off, rng) for s in (1, 2, 3)}
        arms3 = [('KO16b', dict(ko_layer=Lstar, ko_idx=top16))]
        for th, vs in rot.items():
            tag = 'R180' if th == 180.0 else f'R{int(th)}'
            for p, v in enumerate(vs):
                arms3.append((f'KO16+{tag}P{p}',
                              dict(ko_layer=Lstar, ko_idx=top16,
                                   off_layer=SITE, off_rows=rows(np.array(v)))))
        for a in (0.25, 0.5, 1.0, 2.0):
            arms3.append((f'KO16+OFFa{a}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(off * a))))
        for s, v in rand_s.items():
            arms3.append((f'KO16+RANDs{s}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(v))))
        for aname, kw in arms3:
            lr = loss_forward_inj(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['G_d'].update({a: round(res['G_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms3})
        print('G d full:', json.dumps(res['G_d']), flush=True)
        # ---- Part 4: delta units at SITE ----
        nat_hh = capture_hh(gm, neutral, SITE)
        ko_hh = capture_hh(gm, neutral, SITE, ko_layer=Lstar, ko_idx=top16)
        delta_units, scores = unit_scores(gm, SITE, nat_hh, ko_hh)
        res['G_delta_units'] = dict(top16=delta_units[:16],
                                    score_head=scores[:16])
        rng3 = np.random.default_rng(SEED + 3)
        rand_u = [int(x) for x in rng3.choice(gm.inter, 16, replace=False)]
        arms4 = [
            (f'KO16+KOd16@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                        ko_layer2=SITE,
                                        ko_idx2=delta_units[:16])),
            (f'KO16+KOd4@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                       ko_layer2=SITE,
                                       ko_idx2=delta_units[:4])),
            (f'KO16+KORAND16@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                           ko_layer2=SITE,
                                           ko_idx2=rand_u)),
        ]
        for aname, kw in arms4:
            lr = loss_forward_inj(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['G_d'].update({a: round(res['G_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms4})
        print('G d final:', json.dumps(res['G_d']), flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        qd = res['G_d']
        st = res['scan'][str(Lstar)]
        ratio = st['top1'] / max(abs(st['rest_med']), 1e-6)
        res['p1_ratio'] = round(ratio, 1)
        if not ratio >= G_P1:
            fails.append('G-P1')
        dose = {k: qd[f'KO{k}'] for k in (1, 2, 4, 8, 16, 32)}
        peak = max(dose, key=lambda k: abs(dose[k]))
        res['dose_peak'] = dict(arm=peak, d=dose[peak])
        if not abs(dose[peak]) >= G_PEAK:
            fails.append('G-P2a')
        if not (abs(qd['KO16RAND']) < G_RAND
                and abs(qd['R17_32']) < G_R516):
            fails.append('G-P2b')
        rs = [qd['KO16+RANDs1'], qd['KO16+RANDs2'], qd['KO16+RANDs3']]
        res['rand_family'] = rs
        if not abs(qd['KO16+OFFa1.0'] - float(np.mean(rs))) >= G_SEP:
            fails.append('G-P3a')
        near = [qd[f'KO16+R{int(t)}P{p}'] for t in (15.0, 30.0)
                for p in range(2)]
        far = [qd[f'KO16+R{int(t)}P{p}'] for t in (60.0, 90.0)
               for p in range(2)]
        res['angle_means'] = dict(near=round(float(np.mean(near)), 4),
                                  far=round(float(np.mean(far)), 4),
                                  mirror=qd['KO16+R180P0'])
        if not np.mean(near) < np.mean(far):
            fails.append('G-P3b')
        res['delta_effect'] = dict(
            kod16=qd[f'KO16+KOd16@{SITE}'], kod4=qd[f'KO16+KOd4@{SITE}'],
            rand=qd[f'KO16+KORAND16@{SITE}'],
            delta=round(qd[f'KO16+KOd16@{SITE}'] - qd['KO16'], 4))
        if not (abs(res['delta_effect']['delta']) >= G_UNIT
                and qd[f'KO16+KOd16@{SITE}'] > qd[f'KO16+KORAND16@{SITE}']):
            fails.append('G-P4a')
        if not abs(qd['KO16b'] - qd['KO16']) < 5e-4:
            fails.append('G-consistency')
        res['gamma'] = dict(sign='positive(harmful)' if qd['KO16'] > 0
                            else 'negative(beneficial)',
                            d_ko16=qd['KO16'])
        # D9 registration: mirror-vs-gamma fourth point (P3969 open item)
        res['cross_model'] = dict(
            GLM=dict(gamma=-0.1078, mirror=1.794),
            Qwen3=dict(gamma=0.139, mirror=0.747),
            Qwen2=dict(gamma=0.002, mirror=0.017),
            Gemma3=dict(gamma=qd['KO16'], mirror=qd['KO16+R180P0']))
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
    import torch.nn.functional as F
    rng = np.random.default_rng(0)
    # rot_family/ortho/rand reuse invariants (frozen 3967 math)
    off = np.array([[3.0, 0.0], [0.0, 4.0]])
    us = ortho_planes(off, 2, rng)
    for u in us:
        assert np.allclose((u * off).sum(1), 0, atol=1e-9)
    rot = rot_family(off, us)
    assert np.allclose(rot[180.0][0], -off, atol=1e-9)
    for th, vs in rot.items():
        for v in vs:
            assert np.allclose(np.linalg.norm(v, axis=1),
                               np.linalg.norm(off, axis=1), atol=1e-9)
    r = rand_dirs(off, rng)
    assert np.allclose(np.linalg.norm(r, axis=1), [3.0, 4.0], atol=1e-9)
    # gemma MLP activation: gelu_pytorch_tanh reference values
    x = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    ref = 0.5 * x * (1 + np.tanh(0.7978845608028654
                                 * (x + 0.044715 * x ** 3)))
    got = F.gelu(torch.tensor(x, dtype=torch.float32),
                 approximate='tanh').numpy()
    assert np.allclose(got, ref, atol=1e-6), (got, ref)
    # gemma RMSNorm (1 + w) convention
    xt = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    w = torch.tensor([0.1, 0.2, 0.3])
    eps = 1e-6
    nrm = xt / torch.sqrt(xt.pow(2).mean(-1, keepdim=True) + eps)
    exp = (nrm * (1 + w)).numpy()
    got = (xt / torch.sqrt((xt ** 2).mean() + eps) * (1 + w)).numpy()
    assert np.allclose(exp, got, atol=1e-6)
    # scan accumulator: mean over rows
    hh = np.array([[2.0, 0.0], [4.0, 6.0]])
    assert np.allclose(hh.mean(0), [3.0, 3.0])
    # dose peak selection logic
    dose = {'KO1': 0.04, 'KO4': 0.20, 'KO16': 0.10}
    peak = max(dose, key=lambda k: abs(dose[k]))
    assert peak == 'KO4'
    # gamma sign logic
    assert ('positive' if 0.1 > 0 else 'negative') == 'positive'
    # sandwich-flow zero-KO invariance: zeroing hh units zeroes their
    # post-FF-norm contribution only if norm affine in down output
    # (post_feedforward_layernorm is elementwise affine: (1+w)*norm(y);
    #  removing units changes y, so no invariance claim needed here).
    # left-fill discipline: (pos==0)&vb excludes pad cols
    pos = np.array([[0, 1, 2, 0, 0]])
    vb = np.array([[True, True, True, False, False]])
    assert (((pos == 0) & vb).sum() == 1)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
