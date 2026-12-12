# -*- coding: utf-8 -*-
"""P3975 (D14): readout-form decomposition of the GLM mirror penalty.
3974 localized the mirror-pain readout to L36->L37 (inject@36 only,
cancel@37 input, not carried by L37 HH units). This phase splits the
path from L37 exit to loss:
E1 position ledger: CE increment at the pos0 prediction column vs all
   other columns (direct read vs attention spread).
E2 incremental attribution: per-layer dAttn/dMlp @pos0 for NAT/KO16/MI.
E3 pos0 module disconnection: zero the pos0-row attention output or MLP
   output at L38/L39, with and without MI, to localize the carrier.
Prereg: research/glm5/docs/P3975_D14_READOUT_FORM_PREREG_v1.md
Discipline: GLM engine sha == 3974 freeze (85668be7...).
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

OUT = Path('tests/gpt5/result/p3975_d14_readout_form')
GLM_ENGINE_SHA16 = '85668be7527cf70d'
ANCH_G_KO16 = -0.1078
ANCH_G_MIRROR = 1.7942
SEED = 39751
CUT_LAYERS = [38, 39]
G_R1 = 0.2
G_R2 = 0.5
G_R3 = 1.0
NOISE_FLOOR = 0.02
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def loss_core(model, prompts, ko_layer=None, ko_idx=None,
              off_layer=None, off_rows=None, attn_cut=None,
              mlp_cut=None, per_col=False):
    """CE protocol (p3966 structure) + pos0-module cuts + optional
    per-column CE ledger. attn_cut/mlp_cut: layer indices where the
    pos0-row module output is zeroed."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = batch = p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    row_blocks = []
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
            p0r, p0c = is_p0.nonzero(as_tuple=True)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            orows = (np.stack([off_rows[i] for i in chunk])
                     if off_rows is not None else None)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if attn_cut is not None and b in attn_cut:
                        z = z.clone()
                        z[p0r, p0c] = 0
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if ko_layer is not None and b == ko_layer and \
                            ko_idx is not None:
                        hh = hh.clone()
                        idx = t.as_tensor(np.asarray(ko_idx),
                                          device=hh.device)
                        hh[:, :, idx] = 0
                    mo = layer.mlp.down_proj(hh)
                    if mlp_cut is not None and b in mlp_cut:
                        mo = mo.clone()
                        mo[p0r, p0c] = 0
                    xb = pp + mo
                    if off_layer is not None and b == off_layer and \
                            orows is not None:
                        off_t = t.as_tensor(orows, dtype=xb.dtype,
                                            device=xb.device)
                        xb = xb.clone()
                        xb[p0r, p0c] += off_t
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
            if per_col:
                row_blocks.append((ce * sh.float()).cpu().numpy())
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            tot_tok += int(row_tok.sum())
            tot_ce += float(ce.sum())
    out = dict(loss=round(tot_ce / max(tot_tok, 1), 4))
    if per_col:
        out['row_ce'] = np.vstack(row_blocks)
    return out


def pos0_states3_inj(model, seqs, n_layers, ko_layer=None, ko_idx=None,
                     off_layer=None, off_rows=None):
    """3964 pos0_states3 + MI injection at off_layer (pos0 cols).
    Returns dict of (L, n, d) f32: xb/pp/out."""
    t = model.t
    ids, vb, pos, mask, width = __import__(
        'p3962_d2_qwen14_cross').build_batch(
        seqs, model.tok.pad_token_id, 'cuda')
    is_p0 = (pos == 0) & vb
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    nn = ids.shape[0]
    cap = dict(xb=[], pp=[], out=[])
    orows = np.stack(off_rows) if off_rows is not None else None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            cap['xb'].append(xb[p0r, p0c].detach().cpu().float().numpy())
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                if ko_layer is not None and b == ko_layer and \
                        ko_idx is not None:
                    hh = hh.clone()
                    idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                    hh[:, :, idx] = 0
                mo = layer.mlp.down_proj(hh)
                xb2 = pp + mo
                if off_layer is not None and b == off_layer and \
                        orows is not None:
                    off_t = t.as_tensor(orows, dtype=xb.dtype,
                                        device=xb.device)
                    xb2 = xb2.clone()
                    xb2[p0r, p0c] += off_t
            cap['pp'].append(pp[p0r, p0c].detach().cpu().float().numpy())
            cap['out'].append(xb2[p0r, p0c].detach().cpu().float().numpy())
            xb = xb2
    return {k: np.stack(v) for k, v in cap.items()}


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, cut_layers=CUT_LAYERS, smoke=smoke))
    sha = hashlib.sha256(
        Path('tests/glm5/kv_bf_glm9.py').read_bytes()).hexdigest()
    assert sha[:16] == GLM_ENGINE_SHA16, 'GLM engine drift vs 3974 freeze'
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        res['frozen']['top16_head'] = top16g[:4]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=4,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi36 = -off36
        res['off_norm'] = round(
            float(np.linalg.norm(off36, axis=1).mean()), 1)
        arms = [
            ('NAT', dict()),
            ('KO16', dict(ko_layer=4, ko_idx=top16g)),
            ('MI@36', dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                           off_rows=rows(mi36))),
        ]
        for L in CUT_LAYERS:
            arms.append((f'MI+noAttn@{L}',
                         dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                              off_rows=rows(mi36), attn_cut=[L])))
            arms.append((f'MI+noMlp@{L}',
                         dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                              off_rows=rows(mi36), mlp_cut=[L])))
            arms.append((f'noAttn@{L}',
                         dict(ko_layer=4, ko_idx=top16g, attn_cut=[L])))
            arms.append((f'noMlp@{L}',
                         dict(ko_layer=4, ko_idx=top16g, mlp_cut=[L])))
        res['arms'] = {}
        for aname, kw in arms:
            lr = loss_core(gm, neutral, **kw)
            res['arms'][aname] = lr
            print(f'{aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = res['arms']['NAT']['loss']
        res['d'] = {a: round(res['arms'][a]['loss'] - nat, 4)
                    for a, _ in arms if a != 'NAT'}
        print('d:', json.dumps(res['d']), flush=True)
        # E1 position ledger (per-row per-column CE)
        kc = loss_core(gm, neutral, ko_layer=4, ko_idx=top16g, per_col=True)
        mc = loss_core(gm, neutral, ko_layer=4, ko_idx=top16g, off_layer=36,
                       off_rows=rows(mi36), per_col=True)
        d_rows = mc['row_ce'] - kc['row_ce']
        ids, vb, pos, mask, width = __import__(
            'p3962_d2_qwen14_cross').build_batch(
            enc_g, gm.tok.pad_token_id, 'cuda')
        is_p0 = (pos == 0) & vb
        p0r, p0c = is_p0.nonzero(as_tuple=True)
        # ce col j = CE(logits col j -> target col j+1): pos0 col c maps
        # to ce col c (its target is the pos1 token at c+1)
        p0_cols = p0c.cpu().numpy()
        s0 = float(sum(d_rows[i, c] for i, c in enumerate(p0_cols)))
        tot = float(np.nansum(d_rows))
        ratio0 = (abs(s0) / (abs(tot) + NOISE_FLOOR))
        res['ledger'] = dict(pos0_col_ce=round(s0, 4),
                             total_ce=round(tot, 4),
                             ratio0=round(ratio0, 4),
                             n_pos0_rows=int(len(p0_cols)))
        print('ledger:', json.dumps(res['ledger']), flush=True)
        # E2 attribution capture
        mi_states = pos0_states3_inj(gm, enc_g, len(gm.layers),
                                     ko_layer=4, ko_idx=top16g,
                                     off_layer=36, off_rows=rows(mi36))
        d_attn = (mi_states['pp'] - gko['pp']).astype(np.float64)
        d_mlp = (mi_states['out'] - mi_states['pp']).astype(np.float64)
        res['attribution'] = {
            str(L): dict(d_attn_norm=round(
                float(np.linalg.norm(d_attn[L], axis=1).mean()), 1),
                d_mlp_norm=round(
                float(np.linalg.norm(d_mlp[L], axis=1).mean()), 1))
            for L in range(35, min(40, len(gm.layers)))}
        print('attribution:', json.dumps(res['attribution']), flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        d = res['d']
        res['anchor'] = dict(
            ko16=d['KO16'], mirror=d['MI@36'],
            ko16_ok=abs(d['KO16'] - ANCH_G_KO16) <= 0.02,
            mirror_ok=abs(d['MI@36'] - ANCH_G_MIRROR) <= 0.15)
        if not res['anchor']['ko16_ok']:
            fails.append('G-anchor-ko16')
        if not res['anchor']['mirror_ok']:
            fails.append('G-anchor-mirror')
        # G-R1
        res['g_r1'] = dict(ratio0=res['ledger']['ratio0'],
                           threshold=G_R1,
                           form=('direct' if res['ledger']['ratio0'] >= 0.5
                                 else ('spread'
                                       if res['ledger']['ratio0'] < 0.2
                                       else 'mixed')),
                           ok=bool(res['ledger']['ratio0'] >= G_R1))
        if not res['g_r1']['ok']:
            fails.append('G-R1')
        # G-R2 module localization
        pain = d['MI@36'] - d['KO16']
        cuts = {}
        for L in CUT_LAYERS:
            for m in ('noAttn', 'noMlp'):
                incr = abs(d[f'MI+{m}@{L}'] - d[f'{m}@{L}'])
                cuts[f'{m}@{L}'] = round(incr, 4)
        best = min(cuts, key=lambda k: cuts[k])
        ok2 = cuts[best] <= G_R2 * abs(pain)
        res['g_r2'] = dict(pain=round(pain, 4), increments=cuts,
                           best=best,
                           elim=round(1 - cuts[best] / abs(pain), 3),
                           ok=bool(ok2))
        if not ok2:
            fails.append('G-R2')
        # G-R3 cut-control safety
        ctrl = {f'{m}@{L}': d[f'{m}@{L}'] for L in CUT_LAYERS
                for m in ('noAttn', 'noMlp')}
        res['g_r3'] = dict(controls=ctrl,
                           ok=bool(all(abs(v) < G_R3 for v in ctrl.values())))
        if not res['g_r3']['ok']:
            fails.append('G-R3')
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
    import numpy as np
    # position ledger mask: pos0 col c maps to ce col c
    d_rows = np.array([[0.1, 2.0, 0.3], [0.1, 0.2, 5.0]])
    p0_cols = np.array([1, 2])
    s0 = float(np.sum([d_rows[i, c] for i, c in enumerate(p0_cols)]))
    tot = float(d_rows.sum())
    assert abs(s0 - 7.0) < 1e-9 and abs(tot - 7.7) < 1e-9
    ratio0 = abs(s0) / (abs(tot) + 0.02)
    assert 0.95 > ratio0 > 0.5
    assert 0.95 > ratio0 > 0.5
    # cut increment logic
    pain = 1.7942 - (-0.1078)
    cuts = {'noMlp@38': 0.8, 'noAttn@38': 1.5}
    best = min(cuts, key=lambda k: cuts[k])
    assert cuts[best] <= 0.5 * abs(pain)
    # noise floor
    assert abs(0.0) / (abs(0.0) + 0.02) == 0.0
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
