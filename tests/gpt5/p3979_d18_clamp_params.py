# -*- coding: utf-8 -*-
"""P3979 (D18): hard-clamp parameter-level localization.
H-CLAMP: the plateaus found in P3978 (e.g. unit 7887 stuck at
-164.77 for alpha>=0.5) are SiLU negative-side gate shutdowns:
injection drives gate pre-activation deeply negative, SiLU(g)~=0,
unit output -> 0, hence Delta_act_u(large alpha) = -base_u.
Test: capture A = L38 MLP intermediate hh (3978 protocol); capture B
= L38 pre-MLP input h (post_attention_layernorm output), same arms.
Gate pre-activation computed offline: g_u = gate_proj[u,:] @ h where
gate_proj = gate_up_proj.weight[:inter] (fused, chunk(2) order).
Gates: G-A anchors; G-C1(v2) plateau = -base inside clamped group
(gate(4)<=-5), |clamped|>=8/16; G-C3(v2) rand16 clamped <= 2.
Descriptive: tri-class (clamped/opened/gain), unit 4131 valley (gate
shape), rand16 mean gate shape.
Prereg: research/glm5/docs/P3979_D18_CLAMP_PARAMS_PREREG_v1.md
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
from p3974_d13_mirror_readout import (
    rows, loss_forward_inj2, capture_hh_inj, ANCH_G_KO16,
    ANCH_G_MIRROR)

OUT = Path('tests/gpt5/result/p3979_d18_clamp_params')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '14a3c3769109a112'   # 16-hex prefix, prereg v2 revision
ALPHAS = [0.25, 0.5, 1.0, 2.0, 4.0]
TOP16 = [4131, 1643, 7361, 7887, 12551, 62, 11392, 13637, 2031, 722,
         11864, 424, 5462, 1799, 11557, 11991]     # frozen 3976/3978
NEG8 = [7361, 7887, 62, 11392, 13637, 2031, 11864, 11991]
POS8 = [4131, 1643, 12551, 722, 424, 5462, 1799, 11557]
RAND16 = [3473, 976, 5847, 5047, 4392, 14, 10757, 11382, 7266, 5071,
          10170, 11695, 2423, 5210, 11243, 11386]
AMP_LAYER = 38
KO_LAYER = 4
G_C_MIN = 8               # clamped group >= 8/16 (v2)
G_RAND_MAX = 2            # rand16 clamped <= 2 (v2 selectivity)
G_GATE = -5.0             # SiLU(-5) ~ -0.034
G_C1_TOL = 0.05
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def capture_h_pre_inj(model, seqs, cap_layer, ko_layer=None, ko_idx=None,
                      off_layer=None, off_rows=None):
    """Pre-MLP input capture at cap_layer, pos0 rows. Same structure as
    p3974.capture_hh_inj, but caps h = post_attention_layernorm(pp)
    (the exact input of model.mlp_hidden) instead of hh."""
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
    orows = (np.stack(off_rows) if off_rows is not None else None)
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(cap_layer + 1):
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
                if b == cap_layer:
                    cap = h[p0r, p0c].detach().cpu().float().numpy()
    return cap


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3979_D18_CLAMP_PARAMS_PREREG_'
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
        # gate/up weights (fused gate_up, chunk(2): first half = gate)
        with gm.block(AMP_LAYER) as layer:
            Wg = layer.mlp.gate_up_proj.weight.detach().float().cpu()\
                .numpy()
        inter = Wg.shape[0] // 2
        Wgate = Wg[:inter]                     # (inter, hidden)
        # ---------- loss arms (anchors) ----------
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
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms}
        # ---------- capture A: intermediate hh ----------
        hh_ko = capture_hh_inj(gm, neutral, AMP_LAYER, ko_layer=KO_LAYER,
                               ko_idx=top16g)
        base_u = hh_ko.astype(np.float64).mean(0)      # (inter,)
        dact = {}
        for a in ALPHAS:
            hh = capture_hh_inj(gm, neutral, AMP_LAYER, ko_layer=KO_LAYER,
                                ko_idx=top16g, off_layer=36,
                                off_rows=rows(a * mi))
            d = (hh - hh_ko).astype(np.float64).mean(0)
            dact[a] = d
            print(f'hh A{a}: done ({time.time() - T0:.0f}s)', flush=True)
        # ---------- capture B: pre-MLP input h ----------
        h_ko = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                 ko_layer=KO_LAYER, ko_idx=top16g)
        gpre = {}
        for a in ALPHAS:
            hh_in = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                      ko_layer=KO_LAYER, ko_idx=top16g,
                                      off_layer=36, off_rows=rows(a * mi))
            gpre[a] = (hh_in @ Wgate.T).astype(np.float64).mean(0)
            print(f'pre A{a}: done ({time.time() - T0:.0f}s)', flush=True)
        # ---------- per-unit tables ----------
        units = TOP16 + RAND16
        tab = {}
        for u in units:
            tab[str(u)] = dict(
                base=round(float(base_u[u]), 2),
                dact={str(a): round(float(dact[a][u]), 2) for a in ALPHAS},
                gate={str(a): round(float(gpre[a][u]), 2) for a in ALPHAS})
        res['units'] = tab
        # ---------- verdict stats (v2, prereg revision) ----------
        # 3978's NEG8/POS8 sign split was falsified by smoke as a
        # confound (sign = -base sign, not functional class). v2:
        # clamped = units with gate(4) <= -5; require 100% plateau
        # identity inside clamped, |clamped| >= 8/16; rand16 <= 2.
        clamped, c1_hits = [], []
        for u in TOP16:
            if gpre[4.0][u] <= G_GATE:
                clamped.append(u)
                c1_hits.append(bool(
                    abs(dact[4.0][u] + base_u[u])
                    <= G_C1_TOL * abs(base_u[u])))
        rand_clamped = int(sum(
            1 for u in RAND16 if gpre[4.0][u] <= G_GATE))
        res['clamped_units'] = clamped
        res['G_c1'] = dict(n_clamped=len(clamped),
                           n_hit=int(sum(c1_hits)),
                           all_hit=bool(all(c1_hits)),
                           ok=bool(all(c1_hits) and len(clamped) >= G_C_MIN))
        res['G_c3'] = dict(rand_clamped=rand_clamped,
                           ok=bool(rand_clamped <= G_RAND_MAX))
        # tri-class table (descriptive): clamped / opened(base~0) /
        # gain(rest)
        tri = dict(clamped=list(clamped), opened=[], gain=[])
        for u in TOP16:
            if u in clamped:
                continue
            b = base_u[u]
            (tri['opened'] if abs(b) < 1.0 else tri['gain']).append(u)
        res['tri_class'] = tri
        # descriptive: 4131 gate shape, rand16 mean gate
        res['u4131_gate'] = {str(a): round(float(gpre[a][4131]), 2)
                             for a in ALPHAS}
        res['rand_gate_mean'] = {str(a): round(
            float(np.mean([gpre[a][u] for u in RAND16])), 2)
            for a in ALPHAS}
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
        if not res['G_c1']['ok']:
            fails.append('G-C1')
        if not res['G_c3']['ok']:
            fails.append('G-C3')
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
    # SiLU negative side: x*sigmoid(x)
    def silu(x):
        return x / (1.0 + np.exp(-x))
    assert abs(silu(-5.0)) < 0.04                  # engineering zero
    assert abs(silu(-8.0)) < 0.004
    assert silu(2.0) > 1.7                          # positive side ~id
    # plateau = -base identity logic
    plateau, base = -164.77, 164.9
    assert abs(plateau + base) <= 0.05 * abs(base)
    # chunk order: first half gate
    w = np.arange(10).reshape(10, 1)
    g, u = w[:5], w[5:]
    assert g[0, 0] == 0 and u[0, 0] == 5
    # v2 verdict logic: clamped group identity + selectivity
    gate4 = {1: -91.0, 2: -126.0, 3: 26.0}
    dact4 = {1: -149.39, 2: -144.67, 3: -107.0}
    base = {1: 149.39, 2: 144.67, 3: 0.0}
    clamped = [k for k in gate4 if gate4[k] <= -5.0]
    hits = [k for k in clamped
            if abs(dact4[k] + base[k]) <= 0.05 * abs(base[k])]
    assert clamped == [1, 2] and hits == [1, 2]
    assert all(dact4[k] + base[k] <= 0.05 * abs(base[k])
               for k in clamped)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
