# -*- coding: utf-8 -*-
"""P3964 (S5/D4): Qwen dose heterogeneity (16 singles decomposition) +
residual-stream increment attribution of GLM late-layer amplification vs
Qwen convergence + new-model entry protocol doc (Part3, no GPU).
R1: Qwen3-14B neutral-loss arms NAT/KO{1,2,4,8,16,32}/R17_32/KOr1..16/
    KO16RAND — tests whether the harmful effect (3962: +0.196@KO4) is
    carried by specific units and whether any compensating (d<0) units
    exist inside the family.
R2: per-layer pos0 residual increments (attn vs MLP contributions) on
    GLM4-9B and Qwen3-14B — attributes the late-layer amplification
    (3963: GLM 0.79->1.82, Qwen 0.97->0.64).
Frozen inputs: Qwen Lstar/top16/rand16 from 3962 report.json (ISO0 order
re-derived and asserted equal); GLM L4/top16 via 3955 energy_order.
Prereg: research/glm5/docs/P3964_S5_D4_DOSE_HETERO_PREREG_v1.md
Discipline: (pos==0)&vb only; left-pad traps per MEMORY index.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order        # noqa: E402
import p6x_mlp_carrier as p6x                                   # noqa: E402
import p6c_isa_expanded as p6cA                                 # noqa: E402
from p3962_d2_qwen14_cross import (build_batch, forward_pass,    # noqa: E402
                                   loss_forward, scan)

OUT = Path('tests/gpt5/result/p3964_d4_dose_hetero')
SEED = 39641
RPT = Path('tests/gpt5/result/p3962_d2_qwen14_cross/report.json')
ANCH_KO16 = 0.099          # 3962 frozen d(KO16)
G_ANCH, G_RAND = 0.03, 0.02
G_DOM = 0.70               # G-D4e single-module dominance in L30-39 window
LATE = slice(30, 40)       # GLM late window (40 layers)
T0 = 0.0


def pos0_states3(model, seqs, n_layers, ko_layer=None, ko_idx=None):
    """Capture pos0-column states per layer: xb (pre-attn residual),
    pp (post-attn residual), out (post-MLP residual). Returns dict of
    (L, n, d) f32 numpy. KO zeroes HH units at ko_layer (all cols)."""
    t = model.t
    ids, vb, pos, mask, width = build_batch(seqs, model.tok.pad_token_id,
                                            'cuda')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == len(seqs), 'each row must have one pos0 col'
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    cap = dict(xb=[], pp=[], out=[])
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            cap['xb'].append(xb[p0r, p0c].detach().cpu().float().numpy())
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(z.shape[0], z.shape[1], -1)
                pp = xb + layer.self_attn.o_proj(z)
                cap['pp'].append(pp[p0r, p0c].detach().cpu().float().numpy())
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                if (ko_layer is not None and b == ko_layer
                        and ko_idx is not None):
                    hh = hh.clone()
                    idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                    hh[:, :, idx] = 0
                out = pp + layer.mlp.down_proj(hh)
                cap['out'].append(out[p0r, p0c].detach().cpu().float()
                                  .numpy())
                xb = out
    return {k: np.stack(v) for k, v in cap.items()}


def attribution(nat, ko):
    """Per-layer contribution displacements + D(out) curve.
    Residual linearity: D_out(l) growth = cumsum of da+dm increments."""
    da = np.linalg.norm((ko['pp'] - ko['xb']).mean(1)
                        - (nat['pp'] - nat['xb']).mean(1), axis=1)
    dm = np.linalg.norm((ko['out'] - ko['pp']).mean(1)
                        - (nat['out'] - nat['pp']).mean(1), axis=1)
    den = np.linalg.norm(nat['out'].mean(1), axis=1)
    D = np.linalg.norm(ko['out'].mean(1) - nat['out'].mean(1),
                       axis=1) / (den + 1e-8)
    return (da.round(4).tolist(), dm.round(4).tolist(), D.round(4).tolist())


def run_loss_arms(model, neutral, lstar, order, top16, rand16, singles,
                  tag=''):
    arms = [('NAT', None), ('KO1', order[:1]), ('KO2', order[:2]),
            ('KO4', order[:4]), ('KO8', order[:8]), ('KO16', top16),
            ('KO32', order[:32]), ('R17_32', order[16:32]),
            ('KO16RAND', rand16)]
    arms += [(f'KOr{r + 1}', [int(order[r])]) for r in range(singles)]
    res = {}
    for aname, idx in arms:
        lr = loss_forward(model, neutral, ko_layer=lstar, ko_idx=idx)
        res[aname] = dict(loss=lr['loss'], per_row=lr['per_row'])
        print(f'{tag}{aname}: loss={lr["loss"]:.4f} '
              f'({time.time() - T0:.0f}s)', flush=True)
    return res


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    n_singles = 4 if smoke else 16
    r62 = json.loads(RPT.read_text(encoding='utf-8'))
    Lstar = r62['P1']['Lstar']
    top16 = r62['P1']['top16']
    rand16 = r62['P1']['rand16']
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(Lstar=Lstar, top16=top16, rand16=rand16))
    # ================= PART Q: Qwen3-14B bf16 =================
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    try:
        mat = p6x.true_material(p6cA, qm, smoke)
        ents = mat['iso']
        pad = qm.tok.pad_token_id
        enc_iso = [qm.tok.encode(e, add_special_tokens=False)
                   for e in ents]
        p0m, _ = scan(qm, enc_iso, pad)
        order = [int(x) for x in np.argsort(p0m[Lstar])[::-1]]
        if smoke:
            print(f'Q order(smoke subset) head: {order[:8]} '
                  f'(frozen top16 compared only in main)', flush=True)
        elif order[:16] != top16:
            raise AssertionError('ISO0 order does not match frozen top16 — '
                                 'abort before loss arms')
        res['order_head'] = order[:20]
        print(f'Q order re-derived, matches frozen top16 '
              f'({time.time() - T0:.0f}s)', flush=True)
        # ---- R1 loss arms ----
        res['Q_arms'] = run_loss_arms(qm, neutral, Lstar, order, top16,
                                      rand16, n_singles, 'Q ')
        nat = res['Q_arms']['NAT']['loss']
        res['Q_d'] = {a: round(res['Q_arms'][a]['loss'] - nat, 4)
                      for a in res['Q_arms'] if a != 'NAT'}
        print('Q d:', json.dumps(res['Q_d']), flush=True)
        # ---- R2 decomposition captures ----
        enc_n = [qm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        qnat = pos0_states3(qm, enc_n, len(qm.layers))
        qko = pos0_states3(qm, enc_n, len(qm.layers), ko_layer=Lstar,
                           ko_idx=top16)
        da, dm, D = attribution(qnat, qko)
        res['Q_attr'] = dict(da=da, dm=dm, D_out=D)
        print(f'Q attr done ({time.time() - T0:.0f}s)', flush=True)
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART G: GLM4-9B =================
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        mat = p6x.true_material(p6cA, gm, False)
        eo = energy_order(gm, mat['iso'], 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        rngg = np.random.default_rng(SEED)
        rand16g = [int(x) for x in rngg.choice(np.asarray(eo[64:]), 16,
                                               replace=False)]
        res['frozen']['top16_g_head'] = top16g[:4]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=4,
                           ko_idx=top16g)
        da, dm, D = attribution(gnat, gko)
        res['G_attr'] = dict(da=da, dm=dm, D_out=D)
        print(f'G attr done ({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        d = res['Q_d']
        if not d['KO4'] > d['KO16']:
            fails.append('G-D4a')
        if not abs(d['KO16'] - ANCH_KO16) < G_ANCH:
            fails.append('G-D4f')
        neg = sum(1 for r in range(n_singles)
                  if d[f'KOr{r + 1}'] < 0)
        res['Q_neg_singles'] = neg
        if not neg >= 3:
            fails.append('G-D4b')
        s4 = d['KO4'] - sum(d[f'KOr{r + 1}'] for r in range(4))
        res['Q_S4'] = round(s4, 4)
        if not s4 > 0:
            fails.append('G-D4c')
        if not abs(d['KO16RAND']) < G_RAND:
            fails.append('G-D4d')
        ga = sum(res['G_attr']['da'][LATE])
        gm_ = sum(res['G_attr']['dm'][LATE])
        res['G_late'] = dict(attn=round(float(ga), 4),
                             mlp=round(float(gm_), 4))
        if not max(ga, gm_) >= G_DOM * (ga + gm_):
            fails.append('G-D4e')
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
    # attribution identity: ko = nat + delta_mlp at layer 1 only
    L, n, d = 3, 2, 4
    nat = dict(xb=np.zeros((L, n, d)), pp=np.zeros((L, n, d)),
               out=np.zeros((L, n, d)))
    for b in range(L):
        nat['pp'][b] = nat['xb'][b] + 1.0          # attn contrib = 1s
        nat['out'][b] = nat['pp'][b] + 2.0         # mlp contrib = 2s
        if b + 1 < L:
            nat['xb'][b + 1] = nat['out'][b]
    ko = {k: v.copy() for k, v in nat.items()}
    ko['out'][1] += np.array([0., 3., 0., 0.])     # extra mlp delta
    ko['xb'][2] = ko['out'][1]
    ko['pp'][2] = ko['xb'][2] + 1.0
    ko['out'][2] = ko['pp'][2] + 2.0
    da, dm, D = attribution(nat, ko)
    assert da == [0.0, 0.0, 0.0], da
    assert dm[0] == 0.0 and abs(dm[1] - 3.0) < 1e-6 and dm[2] == 0.0, dm
    assert abs(D[1] - 3.0 / np.linalg.norm(nat['out'][1].mean(0))) < 1e-6, D
    # G-D4e window arithmetic
    da_l = [0.0] * 30 + [0.3] * 10
    dm_l = [0.0] * 30 + [0.1] * 10
    A, M = sum(da_l[30:40]), sum(dm_l[30:40])
    assert max(A, M) >= G_DOM * (A + M)
    da_l2 = [0.0] * 30 + [0.2] * 10
    dm_l2 = [0.0] * 30 + [0.2] * 10
    A2, M2 = sum(da_l2[30:40]), sum(dm_l2[30:40])
    assert not max(A2, M2) >= G_DOM * (A2 + M2), 'dispersed must fail'
    # S4 superadditivity arithmetic
    d = {'KO4': 0.196, 'KOr1': 0.03, 'KOr2': 0.02, 'KOr3': 0.02,
         'KOr4': 0.02}
    assert round(d['KO4'] - sum(d[f'KOr{r + 1}'] for r in range(4)),
                 4) == 0.106
    # pos0 discipline on CPU batch
    import torch
    ids, vb, pos, mask, width = build_batch([[1, 2, 3], [4, 5]], 0, 'cpu')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == 2
    assert is_p0[0, 5] and is_p0[1, 6]
    # singles arm naming/coverage: ranks 1..16 distinct, inside top16
    order = list(range(100, 116))
    singles = [[order[r]] for r in range(16)]
    assert len({x for a in singles for x in a}) == 16
    assert singles[0] == [100] and singles[15] == [115]
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
