# -*- coding: utf-8 -*-
"""P3963 (S5/D3): cross-model compensation-window comparison + CRN
temperature dimension + NF4 precision control.
R1: per-layer pos0-column residual displacement NAT vs KO16 vs KO16RAND,
    same protocol on Qwen3-14B (bf16 layer-stream) and GLM4-9B — tests
    whether GLM's L33-38 compensation (3947/3954) is absent in Qwen3
    (3962: KO harmful there).
R2: CRN T=0.7 sampling specificity (3960 protocol port) on Qwen3.
R3: NF4 (bitsandbytes) neutral-loss KO sign check on Qwen3.
Frozen inputs: Qwen3 family (L6/top16/rand16) from p3962 report.json;
GLM family (L4, energy_order top16, n8833==8833 assert).
Prereg: research/glm5/docs/P3963_S5_D3_COMPENSATION_PREREG_v1.md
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
                                   loss_forward, gen_ce, divergence,
                                   make_prefix, rand_ids)

OUT = Path('tests/gpt5/result/p3963_d3_compensation')
SEED = 39631
T = 0.7
MAX_NEW = 24
RPT = Path('tests/gpt5/result/p3962_d2_qwen14_cross/report.json')
G_C_GLM, G_RANDFLOOR = 0.25, 0.05
G_LOSS_ANCH, LOSS_ANCH = 0.03, -0.1078
G_T_DIFF, G_T_MIN, G_T_CE = 0.30, 0.5, 0.15


def pos0_states(model, seqs, n_layers, ko_layer=None, ko_idx=None):
    """Post-attention residual state at each row's pos0 column, per block.
    Returns (L, n, d) f32 numpy. KO zeroes HH units at ko_layer (all cols)."""
    t = model.t
    ids, vb, pos, mask, width = build_batch(seqs, model.tok.pad_token_id,
                                            'cuda')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == len(seqs), 'each row must have one pos0 col'
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    caps = []
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(z.shape[0], z.shape[1], -1)
                pp = xb + layer.self_attn.o_proj(z)
                caps.append(pp[p0r, p0c].detach().cpu().float().numpy())
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                if (ko_layer is not None and b == ko_layer
                        and ko_idx is not None):
                    hh = hh.clone()
                    idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                    hh[:, :, idx] = 0
                xb = pp + layer.mlp.down_proj(hh)
    return np.stack(caps)


def disp_curve(nat, ko):
    """D(l) = ||mean_KO(l)-mean_NAT(l)|| / ||mean_NAT(l)|| per layer."""
    mn = nat.mean(1)
    mk = ko.mean(1)
    num = np.linalg.norm(mk - mn, axis=1)
    den = np.linalg.norm(mn, axis=1)
    return (num / (den + 1e-8)).round(4).tolist()


def comp_index(D, lstar):
    """C = (D_peak - D_final)/D_peak, peak over [lstar+2, L-2]."""
    seg = D[lstar + 2:len(D) - 1]
    peak = max(seg) if seg else 0.0
    return round((peak - D[-1]) / (peak + 1e-8), 4)


def generate_crn(model, prompts, max_new, rng, temp=T, ko_layer=None,
                 ko_idx=None):
    """CRN temperature sampling: shared Gumbel noise flow (3960 protocol)."""
    t = model.t
    seqs = [list(model.tok.encode(p, add_special_tokens=False))
            for p in prompts]
    plens = [len(x) for x in seqs]
    with t.no_grad():
        for step in range(max_new):
            ids, vb, pos, mask, width = build_batch(
                seqs, model.tok.pad_token_id, 'cuda')
            xb, _ = forward_pass(model, ids, vb, pos, mask, len(model.layers),
                                 ko_layer, ko_idx)
            lg = model.logits(xb[:, -1:, :])[:, -1].float()
            noise = rng.gumbel(size=(len(seqs), lg.shape[-1]))
            nxt = ((lg / temp)
                   + t.as_tensor(noise, device=lg.device)).argmax(-1)
            for i in range(len(seqs)):
                seqs[i].append(int(nxt[i]))
            if step % 6 == 5:
                print(f'  crn step {step + 1}/{max_new} '
                      f'({time.time() - T0:.0f}s)', flush=True)
    return seqs, plens


def comp_block(engine_tag, model, enc_neutral, lstar, top16, rand16,
               n_layers):
    """R1 for one engine: pos0 displacement curves + C indices."""
    arms = {}
    for aname, idx in (('NAT', None), ('KO16', top16),
                       ('KO16RAND', rand16)):
        arms[aname] = pos0_states(model, enc_neutral, n_layers,
                                  ko_layer=lstar, ko_idx=idx)
        print(f'{engine_tag} {aname}: captured ({time.time() - T0:.0f}s)',
              flush=True)
    out = dict(D_KO16=disp_curve(arms['NAT'], arms['KO16']),
               D_KO16RAND=disp_curve(arms['NAT'], arms['KO16RAND']),
               C_KO16=comp_index(disp_curve(arms['NAT'], arms['KO16']),
                                 lstar),
               C_KO16RAND=comp_index(disp_curve(arms['NAT'],
                                                arms['KO16RAND']), lstar))
    return out


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    r62 = json.loads(RPT.read_text(encoding='utf-8'))
    Lstar_q = r62['P1']['Lstar']
    top16q, rand16q = r62['P1']['top16'], r62['P1']['rand16']
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(Lstar_q=Lstar_q, top16_q=top16q,
                           rand16_q=rand16q))
    import torch
    # ================= PART Q: Qwen3-14B bf16 =================
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    try:
        enc_q = [qm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        cq = comp_block('Q', qm, enc_q, Lstar_q, top16q, rand16q,
                        len(qm.layers))
        res['Q_comp'] = cq
        # ---- R2 CRN ----
        pref = make_prefix(qm.tok, 32)
        mat = p6x.true_material(p6cA, qm, smoke)
        ents_rows = mat['iso'][:8] if smoke else mat['iso']
        prompts = [pref + e for e in ents_rows]
        crn = {}
        for aname, idx in (('NAT-T0.7', None), ('KO16-T0.7', top16q),
                           ('KO16RAND-T0.7', rand16q)):
            rng = np.random.default_rng(SEED)
            seqs, plens = generate_crn(qm, prompts, MAX_NEW if not smoke
                                       else 4, rng, ko_layer=Lstar_q,
                                       ko_idx=idx)
            crn[aname] = dict(seqs=seqs, plens=plens)
            crn[aname]['ce'] = round(gen_ce(qm, seqs, plens,
                                            MAX_NEW if not smoke else 4), 4)
            print(f'Q {aname}: ce={crn[aname]["ce"]} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = crn['NAT-T0.7']
        for aname in ('KO16-T0.7', 'KO16RAND-T0.7'):
            crn[aname]['div'] = divergence(nat['seqs'], crn[aname]['seqs'],
                                           nat['plens'])
            del crn[aname]['seqs']
        del nat['seqs']
        for k in crn:
            crn[k].pop('plens', None)
        res['Q_crn'] = crn
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART N: NF4 =================
    nfm = None
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        folder = 'models/hf/Qwen3-14B-bnb-nf4'
        nfm = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, torch_dtype=torch.bfloat16).eval()
        ntok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        if ntok.pad_token_id is None:
            ntok.pad_token = ntok.eos_token
        nfm.cuda()

        def nf4_loss(ko_idx=None, mlp=None):
            enc = [ntok.encode(s, add_special_tokens=False)
                   for s in neutral]
            width = ((max(len(x) for x in enc) + 7) // 8) * 8
            ids = torch.full((len(enc), width), ntok.pad_token_id,
                             dtype=torch.long)
            am = torch.zeros((len(enc), width), dtype=torch.long)
            for i, x in enumerate(enc):
                ids[i, -len(x):] = torch.tensor(x)
                am[i, -len(x):] = 1
            pos_ids = (am.cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                out = nfm(input_ids=ids.cuda(),
                          attention_mask=am.cuda(),
                          position_ids=pos_ids.cuda())
                lg = out.logits.float()
                ce = torch.nn.functional.cross_entropy(
                    lg[:, :-1].reshape(-1, lg.shape[-1]),
                    ids[:, 1:].cuda().reshape(-1), reduction='none')
                ce = ce.view(len(enc), width - 1)
                ok = am[:, 1:].bool().cuda()
            return round(float(ce[ok].sum() / ok.sum()), 4)

        mlp6 = nfm.model.layers[Lstar_q].mlp
        nat_nf4 = nf4_loss()
        orig_fwd = mlp6.forward

        def ko_forward(hidden_states, _idx=top16q):
            hh = (mlp6.act_fn(mlp6.gate_proj(hidden_states))
                  * mlp6.up_proj(hidden_states))
            hh[:, :, _idx] = 0
            return mlp6.down_proj(hh)

        mlp6.forward = ko_forward
        ko_nf4 = nf4_loss()
        mlp6.forward = orig_fwd
        res['Q_nf4'] = dict(nat=nat_nf4, ko16=ko_nf4,
                            d=round(ko_nf4 - nat_nf4, 4))
        print(f'NF4 NAT={nat_nf4} KO16={ko_nf4} '
              f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        del nfm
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
        cg = comp_block('G', gm, enc_g, 4, top16g, rand16g,
                        len(gm.layers))
        res['G_comp'] = cg
        # loss anchor with the FROZEN 3955 protocol (KO hardwired at block 4,
        # identical CE to 3954/3959 anchors); v2 correction — smoke v1 showed
        # the reimplemented loss_forward has a different CE protocol
        # (NAT 4.3759 vs frozen 4.0336) and cannot anchor-compare.
        from p3955_s35_value_precision import loss_forward as loss_fwd_3955
        natg = loss_fwd_3955(gm, neutral)
        kog = loss_fwd_3955(gm, neutral, ko_idx=top16g)
        res['G_loss'] = dict(nat=natg['loss'], ko16=kog['loss'],
                             d=round(kog['loss'] - natg['loss'], 4))
        print(f'G NAT={natg["loss"]} KO16={kog["loss"]} '
              f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        cg, cq = res['G_comp'], res['Q_comp']
        if not cq['C_KO16'] < cg['C_KO16']:
            fails.append('G-D3b')
        if not cg['C_KO16'] >= G_C_GLM:
            fails.append('G-D3a')
        if not (cq['D_KO16RAND'][-1] <= G_RANDFLOOR
                and cg['D_KO16RAND'][-1] <= G_RANDFLOOR):
            fails.append('G-D3c')
        if not abs(res['G_loss']['d'] - LOSS_ANCH) < G_LOSS_ANCH:
            fails.append('G-D3d')
        crn = res['Q_crn']
        dv = crn['KO16-T0.7']['div']['div_frac']
        dr = crn['KO16RAND-T0.7']['div']['div_frac']
        if not dv - dr >= G_T_DIFF:
            fails.append('G-D3e')
        if not dv >= G_T_MIN:
            fails.append('G-D3f')
        if not crn['KO16-T0.7']['ce'] <= crn['NAT-T0.7']['ce'] + G_T_CE:
            fails.append('G-D3g')
        if not res['Q_nf4']['d'] > 0:
            fails.append('G-D3h')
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
    # disp_curve synthetic
    nat = np.zeros((3, 2, 4))
    nat[:] = np.array([1.0, 0.0, 0.0, 0.0])
    ko = nat.copy()
    ko[1, :, 0] = 2.0                      # layer1 displacement
    D = disp_curve(nat, ko)
    assert abs(D[0]) < 1e-8 and abs(D[1] - 1.0) < 1e-8 and D[2] < 1e-8, D
    # comp_index
    assert comp_index([0.0, 1.0, 1.0, 0.1], 0) == 0.9
    assert comp_index([0.0, 0.0, 0.0, 0.0], 0) == 0.0
    assert comp_index([0.0, 0.2, 0.6, 0.6], 0) == 0.0, 'no fall => C=0'
    # pos0 selection discipline on CPU batch
    import torch
    ids, vb, pos, mask, width = build_batch([[1, 2, 3], [4, 5]], 0, 'cpu')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == 2
    # CRN determinism: same rng seed => same sampled tokens
    lg = torch.tensor([[1.0, 2.0, 3.0]])
    n1 = np.random.default_rng(7).gumbel(size=(1, 3))
    n2 = np.random.default_rng(7).gumbel(size=(1, 3))
    a1 = ((lg / 0.7 + torch.tensor(n1)).argmax(-1))
    a2 = ((lg / 0.7 + torch.tensor(n2)).argmax(-1))
    assert int(a1[0]) == int(a2[0])
    # loss anchoring arithmetic
    assert abs((-0.108) - LOSS_ANCH) < G_LOSS_ANCH
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
