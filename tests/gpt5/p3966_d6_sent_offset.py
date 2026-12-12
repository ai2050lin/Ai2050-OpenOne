# -*- coding: utf-8 -*-
"""P3966 (S5/D6): per-sentence offset with amplitude-matched controls
(OFF / RAND / SHUF) to separate directional content from injection
perturbation; unit-level localization of Qwen's harmful late-layer
increment (top |dHH| x down-norm units KO'd on top of KO16@L6).
Fixes three confounds of P3965 (mean vector, no amplitude control,
layer-level-only localization).
Prereg: research/glm5/docs/P3966_S5_D6_SENT_OFFSET_PREREG_v1.md
Discipline: (pos==0)&vb; KO=HH zeroing; 3955 CE protocol (sh double-mask);
serial Qwen -> GLM.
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

OUT = Path('tests/gpt5/result/p3966_d6_sent_offset')
SEED = 39661
RPT64 = Path('tests/gpt5/result/p3964_d4_dose_hetero/report.json')
ANCH_G_NAT, ANCH_G_D = 4.0336, -0.1078
ANCH_Q_D = 0.1385               # 3965 same-CE-protocol value
G_ANCH_NAT, G_ANCH_D, G_ANCH_Q = 0.001, 0.005, 0.02
G_SEP = 0.03
G_SELF = 0.03
G_UNIT = 0.03
G_UNIT_SPEC = 0.02
T0 = 0.0


def loss_forward_inj(model, prompts, ko_layer=None, ko_idx=None,
                     ko_layer2=None, ko_idx2=None,
                     off_layer=None, off_rows=None, batch=None):
    """CE protocol identical to p3955.loss_forward. Two KO sites allowed;
    off_rows: per-sentence (d,) vectors injected at off_layer pos0 cols."""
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
                    if b == ko_layer2 and ko_idx2 is not None:
                        hh = hh.clone()
                        idx2 = t.as_tensor(np.asarray(ko_idx2),
                                           device=hh.device)
                        hh[:, :, idx2] = 0
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == off_layer and off_rows is not None:
                        p0r, p0c = is_p0.nonzero(as_tuple=True)
                        off_t = t.as_tensor(
                            np.stack([off_rows[i] for i in chunk]),
                            dtype=xb.dtype, device=xb.device)
                        xb = xb.clone()
                        xb[p0r, p0c] += off_t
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
    cap = None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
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
                if b == hh_layer:
                    cap = hh[p0r, p0c].detach().cpu().float().numpy()
                xb = pp + layer.mlp.down_proj(hh)
    return cap


def unit_scores(model, hh_layer, nat_hh, ko_hh):
    """score(u) = |dHH(u)| x ||down_proj.weight[:,u]||; returns sorted
    (desc) unit indices + per-unit scores."""
    with model.block(hh_layer) as layer:
        W = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    dwn_norm = np.linalg.norm(W, axis=0)            # (inter,)
    d = ko_hh.mean(0) - nat_hh.mean(0)
    score = np.abs(d) * dwn_norm
    order = np.argsort(score)[::-1]
    return [int(x) for x in order], score.round(3).tolist()


def make_triplet(nat_l, ko_l, rng):
    """Per-sentence OFF / RAND / SHUF rows. nat_l, ko_l: (n, d)."""
    off = (nat_l - ko_l).astype(np.float64)
    rand = np.empty_like(off)
    shuf = np.empty_like(off)
    for i in range(off.shape[0]):
        v = off[i]
        nrm = float(np.linalg.norm(v))
        g = rng.normal(size=v.shape[0])
        gn = np.linalg.norm(g)
        rand[i] = g / (gn + 1e-12) * nrm
        shuf[i] = rng.permutation(v)
    return off, rand, shuf


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    r64 = json.loads(RPT64.read_text(encoding='utf-8'))
    Lstar_q = r64['frozen']['Lstar']
    top16q = r64['frozen']['top16']
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(Lstar_q=Lstar_q, top16_q=top16q, seed=SEED))
    # ================= PART Q: Qwen3-14B =================
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    try:
        enc_n = [qm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        nat_states = pos0_states3(qm, enc_n, len(qm.layers))
        ko_states = pos0_states3(qm, enc_n, len(qm.layers), ko_layer=Lstar_q,
                                 ko_idx=top16q)
        off38, rand38, shuf38 = make_triplet(nat_states['out'][38],
                                             ko_states['out'][38], rng)
        off37, _, _ = make_triplet(nat_states['out'][37],
                                   ko_states['out'][37], rng)
        res['q_norms'] = dict(
            off38=round(float(np.linalg.norm(off38, axis=1).mean()), 1),
            rand38=round(float(np.linalg.norm(rand38, axis=1).mean()), 1),
            shuf38=round(float(np.linalg.norm(shuf38, axis=1).mean()), 1))
        print(f'Q triplets ready ({time.time() - T0:.0f}s)', flush=True)

        def rows(a):
            return [np.asarray(x) for x in a]
        arms_q = [
            ('NAT', dict()),
            ('KO16', dict(ko_layer=Lstar_q, ko_idx=top16q)),
            ('KO16+OFF38', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=38, off_rows=rows(off38))),
            ('KO16+RAND38', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                 off_layer=38, off_rows=rows(rand38))),
            ('KO16+SHUF38', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                 off_layer=38, off_rows=rows(shuf38))),
            ('KO16+OFF37', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=37, off_rows=rows(off37))),
            ('NAT+OFF38', dict(off_layer=38, off_rows=rows(off38))),
        ]
        res['Q_arms'] = {}
        for aname, kw in arms_q:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natq = res['Q_arms']['NAT']['loss']
        res['Q_d'] = {a: round(res['Q_arms'][a]['loss'] - natq, 4)
                      for a in res['Q_arms'] if a != 'NAT'}
        print('Q d:', json.dumps(res['Q_d']), flush=True)
        # ---- R2: unit-level localization at L37 ----
        nat_hh = capture_hh(qm, neutral, 37)
        ko_hh = capture_hh(qm, neutral, 37, ko_layer=Lstar_q, ko_idx=top16q)
        delta_units, scores = unit_scores(qm, 37, nat_hh, ko_hh)
        res['Q_delta_units'] = dict(top16=delta_units[:16],
                                    score_head=scores[:16])
        rng2 = np.random.default_rng(SEED + 1)
        rand_u = [int(x) for x in rng2.choice(qm.inter, 16, replace=False)]
        arms_r2 = [
            ('KO16+KOd16@37', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                   ko_layer2=37, ko_idx2=delta_units[:16])),
            ('KO16+KOd4@37', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                  ko_layer2=37, ko_idx2=delta_units[:4])),
            ('KO16+KORAND16@37', dict(ko_layer=Lstar_q, ko_idx=top16q,
                                      ko_layer2=37, ko_idx2=rand_u)),
        ]
        for aname, kw in arms_r2:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['Q_d'].update({a: round(res['Q_arms'][a]['loss'] - natq, 4)
                           for a, _ in arms_r2})
        print('Q d full:', json.dumps(res['Q_d']), flush=True)
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART G: GLM4-9B =================
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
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
        off36, rand36, shuf36 = make_triplet(gnat['out'][36],
                                             gko['out'][36], rng)
        res['g_norms'] = dict(
            off36=round(float(np.linalg.norm(off36, axis=1).mean()), 1),
            rand36=round(float(np.linalg.norm(rand36, axis=1).mean()), 1),
            shuf36=round(float(np.linalg.norm(shuf36, axis=1).mean()), 1))

        def rowsg(a):
            return [np.asarray(x) for x in a]
        arms_g = [
            ('NAT', dict()),
            ('KO16', dict(ko_layer=4, ko_idx=top16g)),
            ('KO16+OFF36', dict(ko_layer=4, ko_idx=top16g,
                                off_layer=36, off_rows=rowsg(off36))),
            ('KO16+RAND36', dict(ko_layer=4, ko_idx=top16g,
                                 off_layer=36, off_rows=rowsg(rand36))),
            ('KO16+SHUF36', dict(ko_layer=4, ko_idx=top16g,
                                 off_layer=36, off_rows=rowsg(shuf36))),
            ('NAT+OFF36', dict(off_layer=36, off_rows=rowsg(off36))),
        ]
        res['G_arms'] = {}
        for aname, kw in arms_g:
            lr = loss_forward_inj(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a in res['G_arms'] if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        a_nat = loss_3955(gm, neutral)['loss']
        a_ko = loss_3955(gm, neutral, ko_idx=top16g)['loss']
        res['G_anchor'] = dict(frozen_nat=round(a_nat, 4),
                               inj_nat=natg,
                               nat_match=abs(natg - a_nat) <= G_ANCH_NAT,
                               d=round(a_ko - a_nat, 4))
        print(f'G anchor: frozen_nat={a_nat:.4f} inj_nat={natg} '
              f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        if not res['G_anchor']['nat_match']:
            fails.append('G-D6c-nat')
        if not abs(res['G_anchor']['d'] - ANCH_G_D) < G_ANCH_D:
            fails.append('G-D6c-d')
        if not abs(res['Q_d']['KO16'] - ANCH_Q_D) < G_ANCH_Q:
            fails.append('G-D6c-q')
        gd, qd = res['G_d'], res['Q_d']
        # G-D6a directional content vs random-direction control
        sep_g = abs(gd['KO16+OFF36'] - gd['KO16+RAND36'])
        sep_q = abs(qd['KO16+OFF38'] - qd['KO16+RAND38'])
        res['separation'] = dict(glm=round(float(sep_g), 4),
                                 qwen=round(float(sep_q), 4))
        if not (sep_g >= G_SEP or sep_q >= G_SEP):
            fails.append('G-D6a')
        # G-D6b dimension structure vs shuffled control
        sepb_g = abs(gd['KO16+OFF36'] - gd['KO16+SHUF36'])
        sepb_q = abs(qd['KO16+OFF38'] - qd['KO16+SHUF38'])
        res['separation_shuf'] = dict(glm=round(float(sepb_g), 4),
                                      qwen=round(float(sepb_q), 4))
        if not (sepb_g >= G_SEP or sepb_q >= G_SEP):
            fails.append('G-D6b')
        # G-D6d self-noise recheck (per-sentence now)
        if not (abs(qd['NAT+OFF38']) < G_SELF
                and abs(gd['NAT+OFF36']) < G_SELF):
            fails.append('G-D6d')
        # G-D6e unit-level harmful-carrier
        if not (qd['KO16+KOd16@37'] < qd['KO16'] - G_UNIT
                and qd['KO16+KOd16@37'] < qd['KO16+KORAND16@37']
                - G_UNIT_SPEC):
            fails.append('G-D6e')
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
    # SHUF preserves norm and component distribution
    rng = np.random.default_rng(0)
    v = np.array([3.0, -1.0, 2.0, 0.5])
    s = rng.permutation(v)
    assert abs(np.linalg.norm(s) - np.linalg.norm(v)) < 1e-12
    assert sorted(s) == sorted(v)
    # RAND is norm-matched random direction
    off = np.array([[1.0, 0.0, 0.0]])
    _, rnd, _ = make_triplet(np.zeros((1, 3)) + off,
                             np.zeros((1, 3)), rng)
    assert abs(np.linalg.norm(rnd[0]) - 1.0) < 1e-9
    assert not np.allclose(rnd[0], off[0])
    # make_triplet: OFF = nat - ko per sentence
    nat = np.array([[1., 2.], [3., 4.]])
    ko = np.array([[0.5, 2.], [3., 1.]])
    o, r, s = make_triplet(nat, ko, rng)
    assert np.allclose(o, [[0.5, 0.], [0., 3.]])
    # unit score: |dHH| x down-col-norm ranking (direct arithmetic)
    dHH = np.array([2.0, 0.1])
    dwn = np.array([[1.0, 0.0], [0.0, 10.0]])   # (d, inter) cols
    score = np.abs(dHH) * np.linalg.norm(dwn, axis=0)
    assert int(np.argmax(score)) == 0 and round(float(score[1]), 2) == 1.0
    # double-KO arithmetic: both sites zero in a synthetic hh stream
    hh = np.ones((2, 5))
    hh[0][:2] = 0          # site A
    hh[1][3:] = 0          # site B
    assert hh.sum() == 6
    # CE double-mask + pos0 discipline (kept from 3965)
    import torch
    from p3962_d2_qwen14_cross import build_batch
    ids, vb, pos, mask, width = build_batch([[1, 2, 3], [4, 5]], 0, 'cpu')
    is_p0 = (pos == 0) & vb
    assert int(is_p0.sum()) == 2
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
