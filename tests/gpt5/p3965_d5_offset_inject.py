# -*- coding: utf-8 -*-
"""P3965 (S5/D5): causal localization of the late-layer MLP increment.
H (from 3964): GLM KO benefit depends on the L36-37 MLP amplification
('settlement'); Qwen L37-38 reverse increment is a compensation attempt.
Intervention: inject off(l) = mean_NAT(out_l@pos0) - mean_KO16(out_l@pos0)
after block l's down_proj on pos0 columns — cancels that layer's KO net
increment (mean sense), then re-measures neutral loss.
GLM loss re-implemented with the FROZEN p3955 CE protocol (sh = vb[:,1:]
& vb[:,:-1]); anchor gate G-D5d must pass before direction gates.
Part2 (descriptive): Qwen unit readout (down_proj col -> engine logits)
for 4 compensating (negative-d) vs 4 strongest positive units.
Prereg: research/glm5/docs/P3965_S5_D5_OFFSET_INJECT_PREREG_v1.md
Discipline: (pos==0)&vb; KO = HH zeroing; serial Qwen -> GLM.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order        # noqa: E402
import p6x_mlp_carrier as p6x                                   # noqa: E402
from p3962_d2_qwen14_cross import build_batch                    # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                    # noqa: E402
from p3955_s35_value_precision import loss_forward as loss_3955  # noqa: E402

OUT = Path('tests/gpt5/result/p3965_d5_offset_inject')
SEED = 39651
RPT64 = Path('tests/gpt5/result/p3964_d4_dose_hetero/report.json')
ANCH_G_NAT, ANCH_G_D = 4.0336, -0.1078
G_ANCH_NAT, G_ANCH_D = 0.001, 0.005
G_SPEC = 0.03
G_GLM_MOVE, G_Q_MOVE = 0.05, 0.03
NEG_R = (8, 10, 15, 16)
POS_R = (1, 2, 9, 14)
T0 = 0.0


def loss_forward_inj(model, prompts, ko_layer=None, ko_idx=None,
                     off_layer=None, off_vec=None, batch=None):
    """CE protocol identical to p3955.loss_forward (sh double-mask),
    KO zeroing parameterized to ko_layer, plus optional post-MLP offset
    injection on pos0 columns at off_layer."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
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
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == off_layer and off_vec is not None:
                        p0r, p0c = is_p0.nonzero(as_tuple=True)
                        xb = xb.clone()
                        xb[p0r, p0c] += off_vec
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


def make_offsets(model, neutral, ko_layer, ko_idx, layers):
    """Capture out@pos0 for NAT and KO16, return {l: off_vec np.array}."""
    enc = [model.tok.encode(s, add_special_tokens=False)
           for s in neutral]
    nat = pos0_states3(model, enc, len(model.layers))
    ko = pos0_states3(model, enc, len(model.layers), ko_layer=ko_layer,
                      ko_idx=ko_idx)
    offs = {}
    for l in layers:
        offs[l] = (nat['out'][l].mean(0) - ko['out'][l].mean(0)).round(4)
    return offs, dict(nat_D=None)


def unit_top_tokens(model, layer_idx, units):
    """down_proj column -> engine logits path (final norm + lm_head)."""
    import torch
    t = model.t
    with model.block(layer_idx) as layer:
        W = layer.mlp.down_proj.weight          # (d, inter)
    res = {}
    with t.no_grad():
        for u in units:
            v = W[:, int(u)].detach().cuda().to(torch.bfloat16)
            lg = model.logits(v[None, None, :])[0, 0].float()
            top = lg.topk(10).indices.cpu().tolist()
            res[int(u)] = [model.tok.decode([i]) for i in top]
    return res


def run_arms(model, neutral, arms, tag=''):
    res = {}
    for aname, kw in arms:
        lr = loss_forward_inj(model, neutral, **kw)
        res[aname] = lr
        print(f'{tag}{aname}: loss={lr["loss"]:.4f} '
              f'({time.time() - T0:.0f}s)', flush=True)
    return res


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    r64 = json.loads(RPT64.read_text(encoding='utf-8'))
    Lstar_q = r64['frozen']['Lstar']
    top16q = r64['frozen']['top16']
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(Lstar_q=Lstar_q, top16_q=top16q))
    # ================= PART Q: Qwen3-14B =================
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    try:
        offs, _ = make_offsets(qm, neutral, Lstar_q, top16q,
                               layers=[10, 37, 38])
        for l, v in offs.items():
            res[f'off_q_{l}'] = dict(norm=round(float(np.linalg.norm(v)), 2))
        print(f'Q offsets ready ({time.time() - T0:.0f}s)', flush=True)

        def vec(l):
            return torch.tensor(offs[l], dtype=torch.float32, device='cuda')
        arms_q = [
            ('NAT', dict()),
            ('KO16', dict(ko_layer=Lstar_q, ko_idx=top16q)),
            ('KO16+OFF37', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=37, off_vec=vec(37))),
            ('KO16+OFF38', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=38, off_vec=vec(38))),
            ('KO16+OFF10', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=10, off_vec=vec(10))),
            ('NAT+OFF37', dict(off_layer=37, off_vec=vec(37))),
        ]
        res['Q_arms'] = run_arms(qm, neutral, arms_q, 'Q ')
        nat = res['Q_arms']['NAT']['loss']
        res['Q_d'] = {a: round(res['Q_arms'][a]['loss'] - nat, 4)
                      for a in res['Q_arms'] if a != 'NAT'}
        print('Q d:', json.dumps(res['Q_d']), flush=True)
        # Part2 readout: negative vs positive units (descriptive)
        neg_u = [top16q[r - 1] for r in NEG_R]
        pos_u = [top16q[r - 1] for r in POS_R]
        res['Q_readout'] = dict(
            neg=unit_top_tokens(qm, Lstar_q, neg_u),
            pos=unit_top_tokens(qm, Lstar_q, pos_u))
        print(f'Q readout done ({time.time() - T0:.0f}s)', flush=True)
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART G: GLM4-9B =================
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        # GLM family via frozen 3955 protocol
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        res['frozen']['top16_g_head'] = top16g[:4]
        offs_g, _ = make_offsets(gm, neutral, 4, top16g, layers=[10, 36])
        for l, v in offs_g.items():
            res[f'off_g_{l}'] = dict(norm=round(float(np.linalg.norm(v)), 2))

        def vecg(l):
            return torch.tensor(offs_g[l], dtype=torch.float32,
                                device='cuda')
        arms_g = [
            ('NAT', dict()),
            ('KO16', dict(ko_layer=4, ko_idx=top16g)),
            ('KO16+OFF36', dict(ko_layer=4, ko_idx=top16g,
                                off_layer=36, off_vec=vecg(36))),
            ('KO16+OFF10', dict(ko_layer=4, ko_idx=top16g,
                                off_layer=10, off_vec=vecg(10))),
            ('NAT+OFF36', dict(off_layer=36, off_vec=vecg(36))),
        ]
        res['G_arms'] = run_arms(gm, neutral, arms_g, 'G ')
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a in res['G_arms'] if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        # anchor: inj implementation vs frozen 3955 loss_forward, bitwise
        a_nat = loss_3955(gm, neutral)['loss']
        a_ko = loss_3955(gm, neutral, ko_idx=top16g)['loss']
        res['G_anchor'] = dict(frozen_nat=a_nat, frozen_ko16=a_ko,
                               inj_nat=natg,
                               nat_match=abs(natg - a_nat) <= G_ANCH_NAT,
                               d=round(a_ko - a_nat, 4))
        print(f'G anchor: frozen_nat={a_nat} inj_nat={natg} '
              f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        # G-D5d protocol alignment (both engines)
        if not res['G_anchor']['nat_match']:
            fails.append('G-D5d-nat')
        if not abs(res['G_anchor']['d'] - ANCH_G_D) < G_ANCH_D:
            fails.append('G-D5d-d')
        if not abs(res['G_arms']['NAT']['loss'] - ANCH_G_NAT) <= G_ANCH_NAT:
            fails.append('G-D5d-frozennat')
        gd, qd = res['G_d'], res['Q_d']
        if not abs(qd['KO16'] - 0.0993) < 0.02:
            fails.append('G-D5d-q')
        # G-D5a GLM settlement direction
        if not gd['KO16+OFF36'] > gd['KO16'] + G_GLM_MOVE:
            fails.append('G-D5a')
        # G-D5b GLM layer specificity
        if not abs(gd['KO16+OFF10'] - gd['KO16']) < G_SPEC:
            fails.append('G-D5b')
        # G-D5c Qwen rescue direction
        if not max(qd['KO16+OFF37'], qd['KO16+OFF38']) > qd['KO16'] + G_Q_MOVE:
            fails.append('G-D5c')
        # G-D5e injection self-noise
        if not (abs(qd['NAT+OFF37']) < G_SPEC
                and abs(gd['NAT+OFF36']) < G_SPEC):
            fails.append('G-D5e')
        # G-D5f Qwen layer specificity
        if not abs(qd['KO16+OFF10'] - qd['KO16']) < G_SPEC:
            fails.append('G-D5f')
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
    # offset injection math: synthetic linear stream
    d = 4
    nat_out = np.zeros((3, 2, d))
    nat_out[:] = np.array([1., 2., 3., 4.])
    ko_out = nat_out.copy()
    ko_out[2] += np.array([0.5, 0., 0., 0.])
    off = (nat_out[2].mean(0) - ko_out[2].mean(0))
    assert np.allclose(off, [-0.5, 0., 0., 0.])
    injected = ko_out[2] + off
    assert np.allclose(injected.mean(0), nat_out[2].mean(0))
    # CE double-mask semantics: row [A B C], shifted pairs need both cols
    vb = torch.tensor([[True, True, True]])
    sh = vb[:, 1:] & vb[:, :-1]
    assert sh.all()
    vb2 = torch.tensor([[False, True, True]])
    sh2 = vb2[:, 1:] & vb2[:, :-1]
    assert sh2.tolist() == [[False, True]], 'first valid col excluded'
    # (pos==0)&vb discipline
    from p3962_d2_qwen14_cross import build_batch
    ids, vb, pos, mask, width = build_batch([[1, 2, 3], [4, 5]], 0, 'cpu')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == 2
    # unit selection mapping: KOr{k} -> top16[k-1]
    top16 = list(range(100, 116))
    assert [top16[r - 1] for r in NEG_R] == [107, 109, 114, 115]
    # anchor tolerance arithmetic
    assert abs(4.0336 - ANCH_G_NAT) <= G_ANCH_NAT
    assert abs(-0.1078 - ANCH_G_D) < G_ANCH_D
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
