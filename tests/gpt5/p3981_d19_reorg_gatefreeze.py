"""P3981 / D19: alpha~0.5 global reorganization (fine grid) + gate
freeze causal intervention.

H-R: the alpha~0.5 coincidence (3976 clearance valley, 3979 rand-group
gate spike, clamped-group threshold crossing) is a coherent band event
across materials, not a mean artifact.
H-CI: clamping CLAMP8 gate activations back to NAT baseline during
mirror injection removes >=50% of the mirror penalty -> gate shutdown
is the necessary carrier.

Arms: anchors NAT/KO16/ZERO/MI@1; Part1 fine grid alphas (MI loss +
pre-MLP capture each); Part2 MI@1 + gate freeze {FF=CLAMP8, FR=RAND16,
FO=OPEN5}.
Frozen lists from 3979 report.json (do not edit).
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
from p3974_d13_mirror_readout import rows, loss_forward_inj2   # noqa: E402
from p3979_d18_clamp_params import capture_h_pre_inj           # noqa: E402

OUT = Path('tests/gpt5/result/p3981_d19_reorg_gatefreeze')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '90c13a90c1d21ba2'
ALPHAS_FINE = [0.40, 0.44, 0.48, 0.50, 0.52, 0.56, 0.60]
CLAMP8 = [7887, 11392, 2031, 11864, 424, 5462, 11557, 11991]
OPEN5 = [7361, 62, 13637, 722, 1799]
GAIN3 = [4131, 1643, 12551]
RAND16 = [3473, 976, 5847, 5047, 4392, 14, 10757, 11382, 7266, 5071,
          10170, 11695, 2423, 5210, 11243, 11386]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
T0 = 0.0
G_R1_N = 9            # >=9/12 materials with in-band local max
G_CI_MIN = 0.5        # FF must remove >=50% of mirror penalty
BAND_LO, BAND_HI = 0.44, 0.56


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def silu(x):
    return x / (1.0 + np.exp(-x))


def loss_freeze_gate(model, prompts, ko_layer, ko_idx, off_layer,
                     off_rows, gate_units, gate_vals):
    """CE protocol with KO@pos0 + offset injection + gate activation
    freeze at AMP_LAYER pos0 (silu(gate_u) pinned to per-sample NAT
    baseline values for gate_units)."""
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
            gvals = np.stack([gate_vals[ci] for ci in chunk])
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    uc = layer.mlp.gate_up_proj(h)
                    g, up = uc.chunk(2, dim=-1)
                    act = layer.mlp.activation_fn(g)
                    if b == AMP_LAYER and gate_units is not None:
                        act = act.clone()
                        idx = t.as_tensor(gate_units, device=act.device)
                        vals = t.as_tensor(gvals, dtype=act.dtype,
                                           device=act.device)
                        act[p0r[:, None], p0c[:, None],
                            idx[None, :]] = vals
                    hh = act * up
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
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
    sha_p = sha256('research/glm5/docs/P3981_D19_REORG_GATEFREEZE_'
                   'PREREG_v1.md')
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
        top16g = [int(x) for x in eo[:16]]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['g_inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        with gm.block(AMP_LAYER) as layer:
            Wg = layer.mlp.gate_up_proj.weight.detach().float().cpu()\
                .numpy()
        inter = Wg.shape[0] // 2
        Wgate = Wg[:inter]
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
        # ---------- NAT pre-MLP capture for gate freeze baselines ----------
        h_nat = capture_h_pre_inj(gm, neutral, AMP_LAYER)
        act_nat = silu(h_nat.astype(np.float64) @ Wgate.T)   # (n, inter)
        # ---------- Part1: fine grid ----------
        gpre_rand_mat = np.zeros((n_mat, len(ALPHAS_FINE)))
        dalpha = {}
        clamp_onsets = {u: None for u in CLAMP8}
        for ia, a in enumerate(ALPHAS_FINE):
            lr = loss_forward_inj2(gm, neutral, ko_layer=KO_LAYER,
                                   ko_idx=top16g, off_layer=36,
                                   off_rows=rows(a * mi))
            dalpha[a] = round(lr['loss'] - natg, 4)
            h_in = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                     ko_layer=KO_LAYER, ko_idx=top16g,
                                     off_layer=36, off_rows=rows(a * mi))
            gpre = h_in.astype(np.float64) @ Wgate.T      # (n, inter)
            rm = gpre[:, RAND16].mean(axis=1)             # per material
            gpre_rand_mat[:, ia] = rm
            for u in CLAMP8:
                if clamp_onsets[u] is None and \
                        bool((gpre[:, u] > -5.0).any()):
                    clamp_onsets[u] = a
            print(f'P1 a={a}: d={dalpha[a]:.4f} '
                  f'rand_mean={rm.mean():.2f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['d_alpha'] = {str(a): dalpha[a] for a in ALPHAS_FINE}
        res['rand_gate_curve'] = {str(a): {
            'mean': round(float(gpre_rand_mat[:, ia].mean()), 3),
            'per_mat': [round(float(x), 2)
                        for x in gpre_rand_mat[:, ia]]}
            for ia, a in enumerate(ALPHAS_FINE)}
        res['clamp_onsets'] = {str(u): v for u, v in
                               clamp_onsets.items()}
        # gain3 gate curves
        res['gain3_gate'] = {}
        for u in GAIN3:
            res['gain3_gate'][str(u)] = {}
        for ia, a in enumerate(ALPHAS_FINE):
            h_in = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                     ko_layer=KO_LAYER, ko_idx=top16g,
                                     off_layer=36, off_rows=rows(a * mi))
            gpre = h_in.astype(np.float64) @ Wgate.T
            for u in GAIN3:
                res['gain3_gate'][str(u)][str(a)] = round(
                    float(gpre[:, u].mean()), 2)
        # ---------- Part2: gate freeze ----------
        fr = {}
        for tag, units in [('FF', CLAMP8), ('FR', RAND16),
                           ('FO', OPEN5)]:
            lr = loss_freeze_gate(gm, neutral, KO_LAYER, top16g, 36,
                                  rows(1.0 * mi), units,
                                  act_nat[:, units])
            fr[tag] = round(lr['loss'] - natg, 4)
            print(f'P2 {tag}: d={fr[tag]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['freeze_d'] = fr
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
        # G-R1: group-level peak in band + per-material in-band local max
        curve = [res['rand_gate_curve'][str(a)]['mean']
                 for a in ALPHAS_FINE]
        gp = int(np.argmax(curve))
        peak_a = ALPHAS_FINE[gp]
        n_hit = 0
        for m in range(res['n_mat']):
            vals = [res['rand_gate_curve'][str(a)]['per_mat'][m]
                    for a in ALPHAS_FINE]
            in_band = [i for i, a in enumerate(ALPHAS_FINE)
                       if BAND_LO <= a <= BAND_HI]
            bmax = max(vals[i] for i in in_band)
            if bmax > vals[0] and bmax > vals[-1]:
                n_hit += 1
        res['g_r1'] = dict(peak_alpha=peak_a, n_mat_hit=n_hit,
                           ok=bool(BAND_LO <= peak_a <= BAND_HI
                                   and n_hit >= G_R1_N))
        if not res['g_r1']['ok']:
            fails.append('G-R1')
        # G-CI: FF removes >=50% of MI@1 penalty; FR < FF
        mir = gd['MI@1']
        ff_rate = (mir - fr['FF']) / mir if mir > 0 else 0.0
        fr_rate = (mir - fr['FR']) / mir if mir > 0 else 0.0
        res['g_ci'] = dict(ff_rate=round(ff_rate, 4),
                           fr_rate=round(fr_rate, 4),
                           fo_d=fr['FO'],
                           ok=bool(ff_rate >= G_CI_MIN
                                   and fr_rate < ff_rate))
        if not res['g_ci']['ok']:
            fails.append('G-CI')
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
    # silu and gate-freeze indexing logic on a toy tensor
    import torch
    x = np.array([[-2.0, 0.0, 3.0]])
    y = silu(x)
    assert abs(y[0, 0] - (-0.238405844)) < 1e-5
    assert abs(y[0, 1]) < 1e-9
    # freeze assignment shape logic
    act = torch.arange(12.).reshape(2, 2, 3)
    idx = torch.tensor([1, 2])
    vals = torch.tensor([[10., 11.], [20., 21.]])
    r0 = torch.tensor([0, 1])
    c0 = torch.tensor([1, 1])
    a2 = act.clone()
    a2[r0[:, None], c0[:, None], idx[None, :]] = vals
    assert a2[0, 1, 1] == 10 and a2[1, 1, 2] == 21
    # band logic
    a = [0.40, 0.44, 0.48, 0.50, 0.52, 0.56, 0.60]
    in_band = [i for i, v in enumerate(a) if 0.44 <= v <= 0.56]
    assert in_band == [1, 2, 3, 4, 5]
    assert CLAMP8 == [7887, 11392, 2031, 11864, 424, 5462, 11557, 11991]
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
