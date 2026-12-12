# -*- coding: utf-8 -*-
"""P3969 (D8): third-model entry — Qwen2-7B four-piece protocol.
Piece 1 (P1): pos0 HH giant-discharge scan layers 0-11, Lstar/top16.
Piece 2 (P2): KO dose curve + random controls.
Piece 3 (P3): direction terrain at late-MLP site L26 (angle tuning,
dose V, rand family).
Piece 4 (P4): delta-unit KO at L26 (polarity registration).
Tests P3968 predictions P1-P4; registers gamma for Qwen2-7B.
Prereg: research/glm5/docs/P3969_D8_THIRD_MODEL_PREREG_v1.md
Discipline: (pos==0)&vb; 3955 CE protocol via p3966.loss_forward_inj.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL                        # noqa: E402
import p6x_mlp_carrier as p6x                                     # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                     # noqa: E402
from p3966_d6_sent_offset import (loss_forward_inj, capture_hh,   # noqa: E402
                                  unit_scores)
from p3967_d7_direction_terrain import (ortho_planes, rot_family,  # noqa: E402
                                        rand_dirs, THETAS)

OUT = Path('tests/gpt5/result/p3969_d8_third_model')
SEED = 39691
G_P1 = 5.0
G_PEAK = 0.03
G_RAND = 0.02
G_R516 = 0.05
G_SEP = 0.3
G_UNIT = 0.05
SITE = 26                      # late-MLP site (28-layer arch)
SCAN_MAX = 12
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def scan_pos0(model, seqs, max_layer):
    """One-pass scan: per-layer mean-over-sentences pos0 HH vector.
    Returns dict layer -> (inter,) f32 numpy."""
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
    acc = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(n, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                acc[b] = hh[p0r, p0c].detach().cpu().float().numpy().mean(0)
                xb = pp + layer.mlp.down_proj(hh)
    return acc


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, site=SITE, scan_max=SCAN_MAX,
                           thetas=THETAS))
    # ================= engine probe + Part 1 =================
    from kv_bf_qwen2_7b import Engine as Q2Engine
    qm = Q2Engine()
    try:
        # attribute-face probe (3962/3967 lesson)
        for attr in ('inter', 'head_dim', 'width', 'layers', 'tok'):
            assert hasattr(qm, attr), f'engine missing {attr}'
        assert qm.head_dim == qm.width // qm.heads == 128
        assert len(qm.layers) == 28
        print(f'engine probe ok (layers={len(qm.layers)}, '
              f'width={qm.width}, inter={qm.inter}, '
              f'{time.time() - T0:.0f}s)', flush=True)
        scan = scan_pos0(qm, neutral, SCAN_MAX)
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
        rand16 = [int(x) for x in rng2.choice(qm.inter, 16, replace=False)]
        arms.append(('KO16RAND', dict(ko_layer=Lstar, ko_idx=rand16)))
        arms.append(('R17_32', dict(ko_layer=Lstar, ko_idx=top32[16:32])))
        res['Q_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = res['Q_arms']['NAT']['loss']
        res['Q_d'] = {a: round(res['Q_arms'][a]['loss'] - nat, 4)
                      for a, _ in arms if a != 'NAT'}
        print('Q d:', json.dumps(res['Q_d']), flush=True)
        # ---- Part 3: direction terrain at SITE ----
        enc_n = [qm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        nat_states = pos0_states3(qm, enc_n, len(qm.layers))
        ko_states = pos0_states3(qm, enc_n, len(qm.layers), ko_layer=Lstar,
                                 ko_idx=top16)
        off = (nat_states['out'][SITE] - ko_states['out'][SITE]).astype(
            np.float64)
        res['q_off_norm'] = round(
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
                                   off_layer=SITE, off_rows=rows(v))))
        for a in (0.25, 0.5, 1.0, 2.0):
            arms3.append((f'KO16+OFFa{a}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(off * a))))
        for s, v in rand_s.items():
            arms3.append((f'KO16+RANDs{s}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(v))))
        for aname, kw in arms3:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['Q_d'].update({a: round(res['Q_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms3})
        print('Q d full:', json.dumps(res['Q_d']), flush=True)
        # ---- Part 4: delta units at SITE ----
        nat_hh = capture_hh(qm, neutral, SITE)
        ko_hh = capture_hh(qm, neutral, SITE, ko_layer=Lstar, ko_idx=top16)
        delta_units, scores = unit_scores(qm, SITE, nat_hh, ko_hh)
        res['Q_delta_units'] = dict(top16=delta_units[:16],
                                    score_head=scores[:16])
        rng3 = np.random.default_rng(SEED + 3)
        rand_u = [int(x) for x in rng3.choice(qm.inter, 16, replace=False)]
        arms4 = [
            ('KO16+KOd16@26', dict(ko_layer=Lstar, ko_idx=top16,
                                   ko_layer2=SITE, ko_idx2=delta_units[:16])),
            ('KO16+KOd4@26', dict(ko_layer=Lstar, ko_idx=top16,
                                  ko_layer2=SITE, ko_idx2=delta_units[:4])),
            ('KO16+KORAND16@26', dict(ko_layer=Lstar, ko_idx=top16,
                                      ko_layer2=SITE, ko_idx2=rand_u)),
        ]
        for aname, kw in arms4:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['Q_d'].update({a: round(res['Q_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms4})
        print('Q d final:', json.dumps(res['Q_d']), flush=True)
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        qd = res['Q_d']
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
            kod16=qd['KO16+KOd16@26'], kod4=qd['KO16+KOd4@26'],
            rand=qd['KO16+KORAND16@26'],
            delta=round(qd['KO16+KOd16@26'] - qd['KO16'], 4))
        if not (abs(res['delta_effect']['delta']) >= G_UNIT
                and qd['KO16+KOd16@26'] > qd['KO16+KORAND16@26']):
            fails.append('G-P4a')
        if not abs(qd['KO16b'] - qd['KO16']) < 5e-4:
            fails.append('G-consistency')
        res['gamma'] = dict(sign='positive(harmful)' if qd['KO16'] > 0
                            else 'negative(beneficial)',
                            d_ko16=qd['KO16'])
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
    rng = np.random.default_rng(0)
    # rot_family/ortho/rand reuse invariants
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
    # scan accumulator: mean over rows
    hh = np.array([[2.0, 0.0], [4.0, 6.0]])
    assert np.allclose(hh.mean(0), [3.0, 3.0])
    # dose peak selection logic
    dose = {'KO1': 0.04, 'KO4': 0.20, 'KO16': 0.10}
    peak = max(dose, key=lambda k: abs(dose[k]))
    assert peak == 'KO4'
    # gamma sign logic
    assert ('positive' if 0.1 > 0 else 'negative') == 'positive'
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
