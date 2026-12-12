"""P3985 / D22: attribute the residual ~30.5% penalty + gradient-based
harm/compensation unit localization.

Arms (NEUTRAL domain): NAT/KO16/ZERO/MI@1/FGAIN/ZREST/FGAIN_ZREST/ZALL.
FGAIN_ZREST = GAIN3 pinned to NAT baseline + all other 13693 units
zeroed (L38 output replaced by 'natural GAIN3 + zero').
ZALL = all units zeroed (== 3975 mlp_cut, cross-check).
Gradient localization: CE gradient wrt hh@38 pos0 under MI@1;
unit effect e_u = dhh_u * g_u; GAIN3 must appear in top10 harm
(self-consistency), top16 harm/compensation lists reported.
Frozen lists from 3979/3983 (do not edit).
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
from p3974_d13_mirror_readout import (rows, loss_forward_inj2,  # noqa: E402
                                      capture_hh_inj)

OUT = Path('tests/gpt5/result/p3985_d22_attrib_grad')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = 'c79335a93d888cce'
GAIN3 = [4131, 1643, 12551]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
G_Z1_MIN = 0.85
G_Z2_MIN = 0.70
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loss_freeze2(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
                 fz_layer, fz_groups):
    """CE protocol, multi-group hh clamp/zero at fz_layer pos0.
    fz_groups = [(units, vals_or_None), ...]; vals None -> zero."""
    import torch
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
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
            for j, ci in enumerate(chunk):
                x = enc[ci]
                ids[j, -len(x):] = t.tensor(x, device='cuda')
                vb[j, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            is_p0 = (pos == 0) & vb
            p0r, p0c = is_p0.nonzero(as_tuple=True)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            orows = (np.stack([off_rows[ci] for ci in chunk])
                     if off_rows is not None else None)
            groups = [(np.asarray(u),
                       None if v is None else
                       np.stack([v[ci] for ci in chunk]))
                      for u, v in fz_groups]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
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
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
                    if b == fz_layer and fz_groups:
                        hh = hh.clone()
                        for u, vals in groups:
                            uidx = t.as_tensor(u, device=hh.device)
                            if vals is None:
                                hh[p0r[:, None], p0c[:, None],
                                   uidx[None, :]] = 0
                            else:
                                fv = t.as_tensor(
                                    vals, dtype=hh.dtype,
                                    device=hh.device)
                                hh[p0r[:, None], p0c[:, None],
                                   uidx[None, :]] = fv
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == off_layer and orows is not None:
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
            ce = ce * sh.float()
            tot_tok += int(sh.sum())
            tot_ce += float(ce.sum())
    return dict(loss=round(tot_ce / max(tot_tok, 1), 4))


def grad_localize(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
                  fz_layer, batch=4):
    """CE gradient wrt hh at fz_layer pos0 under MI@1.
    Truncated backward: all layers <= fz_layer run under no_grad;
    hh at fz_layer becomes a detached leaf (requires_grad) so the
    backward graph is hh -> down -> logits -> CE only. Returns
    g (n, inter) float64 at pos0 rows."""
    import torch
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    inter = model.decoder.layers[0].mlp.down_proj.in_features
    g_all = np.zeros((n, inter), dtype=np.float64)
    for st in range(0, n, batch):
        chunk = list(range(st, min(st + batch, n)))
        nn = len(chunk)
        ids = t.full((nn, width), model.tok.pad_token_id,
                     dtype=t.long, device='cuda')
        vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
        for j, ci in enumerate(chunk):
            x = enc[ci]
            ids[j, -len(x):] = t.tensor(x, device='cuda')
            vb[j, -len(x):] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        is_p0 = (pos == 0) & vb
        p0r, p0c = is_p0.nonzero(as_tuple=True)
        mask = vb[:, None, None, :] & t.ones(
            width, width, dtype=t.bool, device='cuda').tril()
        orows = np.stack([off_rows[ci] for ci in chunk])
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        saved = {}
        for b in range(len(model.decoder.layers)):
            with model.block(b) as layer:
                if b <= fz_layer:
                    with t.no_grad():
                        q, k, v = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q, k, v, mask)
                        z = z.reshape(nn, width, -1)
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        if b == ko_layer and ko_idx is not None:
                            hh = hh.clone()
                            kidx = t.as_tensor(np.asarray(ko_idx),
                                               device=hh.device)
                            hh[:, :, kidx] = 0
                        pp = pp.detach()
                        if b == fz_layer:
                            hh = hh.detach().requires_grad_(True)
                            saved['hh'] = hh
                else:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
                if b == off_layer and orows is not None:
                    off_t = t.as_tensor(orows, dtype=xb.dtype,
                                        device=xb.device)
                    xb = xb.clone()
                    xb[p0r, p0c] = xb[p0r, p0c] + off_t
        lg = model.logits(xb).float()
        sh = vb[:, 1:] & vb[:, :-1]
        tgt = ids[:, 1:]
        ce = t.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]),
            tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
        ce = (ce * sh.float()).sum()
        ce.backward()
        g = saved['hh'].grad[p0r, p0c].float().cpu().numpy()
        for j, ci in enumerate(chunk):
            g_all[ci] = g[j]
        del lg, ce
        model.decoder.zero_grad(set_to_none=True)
        import torch as _t
        _t.cuda.empty_cache()
    return g_all


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    n_mat = len(neutral)
    res = dict(mode='smoke' if smoke else 'main', n_mat=n_mat,
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3985_D22_ATTRIB_GRAD_PREREG_'
                   'v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        top16g = [int(x) for x in eo[:16]]
        assert int(eo[0]) == 8833
        enc = [gm.tok.encode(s, add_special_tokens=False)
               for s in neutral]
        gnat = pos0_states3(gm, enc, len(gm.layers))
        gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        hh_nat = capture_hh_inj(gm, neutral, AMP_LAYER)
        hh_inj = capture_hh_inj(gm, neutral, AMP_LAYER,
                                ko_layer=KO_LAYER, ko_idx=top16g,
                                off_layer=36, off_rows=rows(1.0 * mi))
        inter = hh_nat.shape[1]
        rest = [u for u in range(inter) if u not in GAIN3]
        # ---------- loss arms ----------
        arms = [('NAT', None),
                ('KO16', [(None, None)]),
                ('ZERO', None),
                ('MI@1', None)]
        lr = {}
        lr['NAT'] = loss_freeze2(gm, neutral, KO_LAYER, None, 36, None,
                                 AMP_LAYER, [])
        lr['KO16'] = loss_freeze2(gm, neutral, KO_LAYER, top16g, 36,
                                  None, AMP_LAYER, [])
        lr['ZERO'] = loss_freeze2(gm, neutral, KO_LAYER, top16g, 36,
                                  rows(0 * mi), AMP_LAYER, [])
        lr['MI@1'] = loss_freeze2(gm, neutral, KO_LAYER, top16g, 36,
                                  rows(1.0 * mi), AMP_LAYER, [])
        for a in ('NAT', 'KO16', 'ZERO', 'MI@1'):
            res[a] = lr[a]['loss']
            print(f'A {a}: loss={lr[a]["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = lr['NAT']['loss']
        mir = lr['MI@1']['loss'] - natg
        res['d'] = {a: round(lr[a]['loss'] - natg, 4)
                    for a in lr}
        arms2 = [
            ('FGAIN', [(GAIN3, hh_nat[:, GAIN3])]),
            ('ZREST', [(rest, None)]),
            ('FGAIN_ZREST', [(GAIN3, hh_nat[:, GAIN3]), (rest, None)]),
            ('ZALL', [(list(range(inter)), None)]),
        ]
        for a, gr in arms2:
            lr[a] = loss_freeze2(gm, neutral, KO_LAYER, top16g, 36,
                                 rows(1.0 * mi), AMP_LAYER, gr)
            res[a] = lr[a]['loss']
            res['d'][a] = round(lr[a]['loss'] - natg, 4)
            print(f'A {a}: d={res["d"][a]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        for a in ('FGAIN', 'ZREST', 'FGAIN_ZREST', 'ZALL'):
            res[f'rate_{a}'] = round((mir - res['d'][a]) / mir, 4) \
                if abs(mir) > 1e-9 else None
        # ---------- gradient localization ----------
        g_ce = grad_localize(gm, neutral, KO_LAYER, top16g, 36,
                             rows(1.0 * mi), AMP_LAYER)
        dhh = hh_inj.astype(np.float64) - hh_nat.astype(np.float64)
        eff = (dhh * g_ce).mean(axis=0)     # (inter,) signed
        order = np.argsort(-np.abs(eff))
        top_harm = [int(u) for u in order if eff[u] > 0][:16]
        top_comp = [int(u) for u in order if eff[u] < 0][:16]
        res['grad'] = dict(
            top_harm=top_harm,
            harm_vals={str(u): round(float(eff[u]), 4)
                       for u in top_harm},
            top_comp=top_comp,
            comp_vals={str(u): round(float(eff[u]), 4)
                       for u in top_comp},
            gain3_rank={str(u): int(np.where(order == u)[0][0])
                        for u in GAIN3},
            gain3_in_top10=[int(u) for u in GAIN3
                            if np.where(order == u)[0][0] < 10],
            comp_sum=round(float(eff[eff < 0].sum()), 2),
            harm_sum=round(float(eff[eff > 0].sum()), 2))
        print(f'grad done ({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = res['fails'] = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        res['anchor'] = dict(
            ko16=res['d']['KO16'], mi1=res['d']['MI@1'],
            zero=res['d']['ZERO'],
            ok=(abs(res['d']['KO16'] - ANCH_KO) <= 0.02
                and abs(res['d']['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['ZERO'] - res['KO16']) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        r1 = res['rate_FGAIN_ZREST']
        res['g_z1'] = dict(rate=r1, ok=bool(r1 is not None
                                            and r1 >= G_Z1_MIN))
        if not res['g_z1']['ok']:
            fails.append('G-Z1')
        r2 = res['rate_ZALL']
        res['g_z2'] = dict(rate=r2, ok=bool(r2 is not None
                                            and r2 >= G_Z2_MIN))
        if not res['g_z2']['ok']:
            fails.append('G-Z2')
        r0 = res['grad']['gain3_rank']['4131']
        e0 = res['grad']['harm_vals'].get('4131')
        res['g_grad'] = dict(u4131_rank=r0, u4131_eff=e0,
                             ok=bool(r0 == 0 and e0 is not None
                                     and e0 > 0))
        res['verdict'] = ('ALL-PASS' if not fails
                          else 'FAILED [' + ', '.join(fails) + ']')
    else:
        res['verdict'] = 'SMOKE'
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', res['verdict'], f'wall={res["wall_min"]}min',
          flush=True)
    return res


def selftest():
    import numpy as np
    # multi-group clamp index arithmetic on toy arrays
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    gains = [1]
    rest = [u for u in range(4) if u not in gains]
    assert rest == [0, 2, 3]
    b = a.copy()
    b[:, :, gains] = 99.0
    b[:, :, rest] = 0.0
    assert (b[:, :, 1] == 99).all() and b.sum() == 2 * 3 * 99
    # zero branch must touch pos rows only (n=2 rows; row0 is pos0)
    c = a.copy()
    pos_rows = np.array([0])
    c[pos_rows[:, None], np.array([0, 0, 0])[None, :],
      np.array([0, 1, 2])[None, :]] = 0
    assert (c[1] == a[1]).all(), 'non-pos rows must be untouched'
    # gradient effect sign convention
    dhh = np.array([[1.0, -2.0]])
    g = np.array([[3.0, 1.0]])
    eff = (dhh * g).mean(axis=0)
    assert eff[0] > 0 and eff[1] < 0
    assert sorted(GAIN3) == sorted([4131, 1643, 12551])
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
