"""P3982 / D20: up-path (hh output) freeze to separate mirror-penalty
carrier after 3981 G-CI falsified gate-freeze necessity.

H-UP: clamping L38 TOP16 unit OUTPUTS (hh) back to NAT baselines
during mirror injection removes >=50% of the penalty -> carrier =
TOP16 output deviation; gate clamp (3981) kept up free to respond,
hh clamp freezes the composite output. FU8/FUrand = selectivity
controls. Part2: natural-state L38 KO spectrum (TOP16/CLAMP8/RAND16).
Part3 (descriptive): pre-MLP h fine grid norm/cos curves.
Frozen lists from 3976/3978/3979 reports (do not edit).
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
from p3979_d18_clamp_params import capture_h_pre_inj           # noqa: E402

OUT = Path('tests/gpt5/result/p3982_d20_upfreeze')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = 'adfd1ad5a076e769'
ALPHAS_FINE = [0.40, 0.44, 0.48, 0.50, 0.52, 0.56, 0.60]
TOP16 = [4131, 1643, 7361, 7887, 12551, 62, 11392, 13637, 2031, 722,
         11864, 424, 5462, 1799, 11557, 11991]
CLAMP8 = [7887, 11392, 2031, 11864, 424, 5462, 11557, 11991]
RAND16 = [3473, 976, 5847, 5047, 4392, 14, 10757, 11382, 7266, 5071,
          10170, 11695, 2423, 5210, 11243, 11386]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
G_UP_MIN = 0.5         # FU16 must remove >=50% of mirror penalty
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loss_freeze_hh(model, prompts, ko_layer, ko_idx, off_layer,
                   off_rows, fz_layer, fz_units, fz_vals):
    """CE protocol with KO@ko_layer pos0 + offset injection + hh clamp
    at fz_layer pos0 (unit outputs pinned to per-sample NAT baseline)."""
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
            orows = np.stack([off_rows[ci] for ci in chunk])
            fvals = np.stack([fz_vals[ci] for ci in chunk])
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
                    if b == fz_layer and fz_units is not None:
                        hh = hh.clone()
                        fidx = t.as_tensor(fz_units, device=hh.device)
                        fv = t.as_tensor(fvals, dtype=hh.dtype,
                                         device=hh.device)
                        hh[p0r[:, None], p0c[:, None],
                           fidx[None, :]] = fv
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


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    n_mat = len(neutral)
    res = dict(mode='smoke' if smoke else 'main', n_mat=n_mat,
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3982_D20_UPFREEZE_PREREG_'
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
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]      # L4 bias-field units
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['g_inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        # ---------- anchors ----------
        arms = [('NAT', dict()),
                ('KO16', dict(ko_layer=KO_LAYER, ko_idx=top16g)),
                ('ZERO', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                              off_layer=36, off_rows=rows(0 * mi))),
                ('MI@1', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                              off_layer=36, off_rows=rows(1.0 * mi)))]
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'A {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms}
        # ---------- NAT hh baseline at L38 ----------
        hh_nat = capture_hh_inj(gm, neutral, AMP_LAYER)
        # ---------- Part1: hh freeze under MI@1 ----------
        fz = {}
        for tag, units in [('FU16', TOP16), ('FU8', CLAMP8),
                           ('FUrand', RAND16)]:
            lr = loss_freeze_hh(gm, neutral, KO_LAYER, top16g, 36,
                                rows(1.0 * mi), AMP_LAYER, units,
                                hh_nat[:, units])
            fz[tag] = round(lr['loss'] - natg, 4)
            print(f'P1 {tag}: d={fz[tag]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['freeze_d'] = fz
        # ---------- Part2: natural-state L38 KO spectrum ----------
        ko38 = {}
        for tag, units in [('TOP16', TOP16), ('CLAMP8', CLAMP8),
                           ('RAND16', RAND16)]:
            lr = loss_forward_inj2(gm, neutral, ko_layer=AMP_LAYER,
                                   ko_idx=units)
            ko38[tag] = round(lr['loss'] - natg, 4)
            print(f'P2 KO38 {tag}: d={ko38[tag]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['ko38_d'] = ko38
        # ---------- Part3: pre-MLP h fine grid (descriptive) ----------
        h_nat_pre = capture_h_pre_inj(gm, neutral, AMP_LAYER)
        hn = np.linalg.norm(h_nat_pre.astype(np.float64), axis=1)
        hgrid = {}
        for a in ALPHAS_FINE:
            h_in = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                     ko_layer=KO_LAYER, ko_idx=top16g,
                                     off_layer=36, off_rows=rows(a * mi))
            x = h_in.astype(np.float64)
            nrm = np.linalg.norm(x, axis=1)
            cs = float((x * h_nat_pre.astype(np.float64)).sum(1).mean()
                       / max(float((nrm * hn).mean()), 1e-9))
            hgrid[str(a)] = dict(norm_ratio=round(
                float((nrm / np.maximum(hn, 1e-9)).mean()), 4),
                cos_mean=round(cs, 4))
            print(f'P3 a={a}: nr={hgrid[str(a)]["norm_ratio"]} '
                  f'cos={hgrid[str(a)]["cos_mean"]} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['h_grid'] = hgrid
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        gd = res['G_d']
        res['anchor'] = dict(
            ko16=gd['KO16'], mi1=gd['MI@1'], zero=gd['ZERO'],
            ok=(abs(gd['KO16'] - ANCH_KO) <= 0.02
                and abs(gd['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['G_arms']['ZERO']['loss']
                        - res['G_arms']['KO16']['loss']) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        mir = gd['MI@1']
        u16_rate = (mir - res['freeze_d']['FU16']) / mir if mir > 0 else 0
        urand_rate = ((mir - res['freeze_d']['FUrand']) / mir
                      if mir > 0 else 0)
        res['g_up'] = dict(u16_rate=round(u16_rate, 4),
                           u8_d=res['freeze_d']['FU8'],
                           urand_rate=round(urand_rate, 4),
                           ok=bool(u16_rate >= G_UP_MIN
                                   and urand_rate < u16_rate))
        if not res['g_up']['ok']:
            fails.append('G-UP')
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
    # clamp indexing + KO overlay order check (toy)
    import torch
    hh = torch.arange(24.).reshape(2, 3, 4)
    p0r = torch.tensor([0, 1])
    p0c = torch.tensor([2, 2])
    idx = torch.tensor([1, 3])
    vals = torch.tensor([[100., 200.], [300., 400.]])
    h2 = hh.clone()
    h2[p0r[:, None], p0c[:, None], idx[None, :]] = vals
    assert h2[0, 2, 1] == 100 and h2[1, 2, 3] == 400
    assert h2[0, 2, 0] == hh[0, 2, 0]
    # frozen lists intact
    assert TOP16[:4] == [4131, 1643, 7361, 7887]
    assert sorted(CLAMP8) == sorted([7887, 11392, 2031, 11864, 424,
                                     5462, 11557, 11991])
    assert len(RAND16) == 16
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
