# -*- coding: utf-8 -*-
"""P3972 (D11): pos1-family retest — full P3970 protocol keyed to the
content-first (pos1) discharge family under BOS (in-distribution).
P3971 found the family relocates to pos1@L11 (top1=9054) when BOS is
present; P3971's arms were anchored to the tiny pos0 family (6.6@L0),
leaving the Theta-absence arbitration (H1 OOD vs H2 true absence)
indeterminate. This phase re-anchors: family scan (pos==1)&vb, KO order
= that family's energy order, off injection at pos1 columns, delta-unit
capture at pos1@SITE. CE protocol / arms / gates verbatim P3970.
Prereg: research/glm5/docs/P3972_D11_POS1_FAMILY_PREREG_v1.md
Discipline: engine sha asserted == P3970 frozen; P3971 pos1 anchor check.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL                        # noqa: E402
import p6x_mlp_carrier as p6x                                     # noqa: E402
from p3966_d6_sent_offset import unit_scores                      # noqa: E402
from p3967_d7_direction_terrain import (ortho_planes, rot_family,  # noqa: E402
                                        rand_dirs, THETAS)
from p3970_d9_fourth_model import g_fwd_layer                     # noqa: E402
from p3971_d10_bos_control import bos_batch_prep                  # noqa: E402

OUT = Path('tests/gpt5/result/p3972_d11_pos1_family')
ENGINE_SHA = 'c6d9a194960088559eb0371fb426351b9825bb97d720791ea116a5e1e5597dd2'
P3971_TOP1 = 9054.0            # pos1@L11 anchor from p3971 report
SEED = 39721
G_P1 = 5.0
G_PEAK = 0.03
G_RAND = 0.02
G_R516 = 0.05
G_SEP = 0.3
G_UNIT = 0.05
G_ANCHOR = 0.05                # rel tol vs p3971 pos1 anchor
SITE = 32
SCAN_MAX = 12
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def scan_pos1(model, seqs, max_layer):
    """Per-layer mean HH at pos1 (content-first). dict layer->(inter,)."""
    t = model.t
    ids, vb, pos, mask, width, n, _, pc1 = bos_batch_prep(model, seqs)
    acc = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask)
            acc[b] = hh[pc1[0], pc1[1]].detach().cpu().float().numpy() \
                .mean(0)
    return acc


def loss_forward_inj_pos1(model, prompts, ko_layer=None, ko_idx=None,
                          ko_layer2=None, ko_idx2=None, off_layer=None,
                          off_rows=None, batch=None):
    """P3970 CE protocol structure; BOS batch; off injected at pos1 cols."""
    t = model.t
    n = len(prompts)
    bos = model.tok.bos_token_id
    enc = [[bos] + model.tok.encode(p, add_special_tokens=False)
           for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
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
            is_p1 = (pos == 1) & vb
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            off_rows_c = None
            if off_rows is not None:
                off_rows_c = np.stack([off_rows[i] for i in chunk])
            for b in range(len(model.layers)):
                xb, hh, _ = g_fwd_layer(
                    model, b, xb, ang, mask, ko_layer=ko_layer,
                    ko_idx=ko_idx, ko_layer2=ko_layer2, ko_idx2=ko_idx2,
                    off_layer=off_layer, off_rows=off_rows_c, is_p0=is_p1)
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


def capture_hh_pos1(model, seqs, hh_layer, ko_layer=None, ko_idx=None):
    """HH@pos1(content-first) at hh_layer; (n, inter) f32 numpy."""
    t = model.t
    ids, vb, pos, mask, width, n, _, pc1 = bos_batch_prep(model, seqs)
    cap = None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(hh_layer + 1):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask,
                                    ko_layer=ko_layer, ko_idx=ko_idx)
            if b == hh_layer:
                cap = hh[pc1[0], pc1[1]].detach().cpu().float().numpy()
    return cap


def pos1_states3(model, seqs, n_layers, ko_layer=None, ko_idx=None):
    """pos1 states per layer: xb/pp/out; dict -> (L, n, d) f32."""
    t = model.t
    ids, vb, pos, mask, width, n, _, pc1 = bos_batch_prep(model, seqs)
    cap = dict(xb=[], pp=[], out=[])
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            cap['xb'].append(xb[pc1[0], pc1[1]].detach().cpu().float()
                             .numpy())
            xb, hh, pp = g_fwd_layer(model, b, xb, ang, mask,
                                     ko_layer=ko_layer, ko_idx=ko_idx)
            cap['pp'].append(pp[pc1[0], pc1[1]].detach().cpu().float()
                             .numpy())
            cap['out'].append(xb[pc1[0], pc1[1]].detach().cpu().float()
                              .numpy())
    return {k: np.stack(v) for k, v in cap.items()}


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, site=SITE, scan_max=SCAN_MAX,
                           thetas=THETAS, smoke=smoke,
                           anchor_p3971=P3971_TOP1))
    sha = hashlib.sha256(
        Path('tests/glm5/kv_bf_gemma3.py').read_bytes()).hexdigest()
    assert sha == ENGINE_SHA, f'engine sha drift: {sha}'
    from kv_bf_gemma3 import Engine as G3Engine
    gm = G3Engine()
    try:
        assert gm.tok.bos_token_id == 2 and len(gm.layers) == 34
        print(f'engine probe ok (sha match) ({time.time() - T0:.0f}s)',
              flush=True)
        # ---- Part 1: pos1 scan ----
        scan = scan_pos1(gm, neutral, SCAN_MAX)
        stats = {}
        for b, v in scan.items():
            order = np.argsort(v)[::-1]
            rest = np.delete(v, order[0])
            stats[b] = dict(top1=round(float(v[order[0]]), 1),
                            rest_med=round(float(np.median(rest)), 3))
        res['scan_pos1'] = {str(b): stats[b] for b in stats}
        Lstar = max(stats, key=lambda b: stats[b]['top1'])
        top32 = [int(x) for x in np.argsort(scan[Lstar])[::-1][:32]]
        top16 = top32[:16]
        res['frozen'].update(Lstar=int(Lstar), top16=top16)
        if not smoke:
            dev = abs(stats[Lstar]['top1'] - P3971_TOP1) / P3971_TOP1
            res['anchor_dev'] = round(dev, 4)
            assert dev < G_ANCHOR, f'pos1 anchor mismatch: {dev}'
        print(f'P1: pos1 Lstar={Lstar} top1={stats[Lstar]["top1"]} '
              f'rest_med={stats[Lstar]["rest_med"]} '
              f'({time.time() - T0:.0f}s)', flush=True)
        # ---- Part 2: dose ----
        arms = [('NAT', dict())]
        for k in (1, 2, 4, 8, 16, 32):
            arms.append((f'KO{k}', dict(ko_layer=Lstar,
                                        ko_idx=top32[:k])))
        rng2 = np.random.default_rng(SEED + 2)
        rand16 = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        arms.append(('KO16RAND', dict(ko_layer=Lstar, ko_idx=rand16)))
        arms.append(('R17_32', dict(ko_layer=Lstar, ko_idx=top32[16:32])))
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj_pos1(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - nat, 4)
                      for a, _ in arms if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        # ---- Part 3: direction terrain at SITE (pos1-keyed) ----
        nat_states = pos1_states3(gm, neutral, len(gm.layers))
        ko_states = pos1_states3(gm, neutral, len(gm.layers),
                                 ko_layer=Lstar, ko_idx=top16)
        off = (nat_states['out'][SITE] - ko_states['out'][SITE]).astype(
            np.float64)
        res['g_off_norm'] = round(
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
                                   off_layer=SITE,
                                   off_rows=rows(np.array(v)))))
        for a in (0.25, 0.5, 1.0, 2.0):
            arms3.append((f'KO16+OFFa{a}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(off * a))))
        for s, v in rand_s.items():
            arms3.append((f'KO16+RANDs{s}',
                          dict(ko_layer=Lstar, ko_idx=top16,
                               off_layer=SITE, off_rows=rows(v))))
        for aname, kw in arms3:
            lr = loss_forward_inj_pos1(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['G_d'].update({a: round(res['G_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms3})
        print('G d full:', json.dumps(res['G_d']), flush=True)
        # ---- Part 4: delta units at SITE (pos1-keyed) ----
        nat_hh = capture_hh_pos1(gm, neutral, SITE)
        ko_hh = capture_hh_pos1(gm, neutral, SITE, ko_layer=Lstar,
                                ko_idx=top16)
        delta_units, scores = unit_scores(gm, SITE, nat_hh, ko_hh)
        res['G_delta_units'] = dict(top16=delta_units[:16],
                                    score_head=scores[:16])
        rng3 = np.random.default_rng(SEED + 3)
        rand_u = [int(x) for x in rng3.choice(gm.inter, 16, replace=False)]
        arms4 = [
            (f'KO16+KOd16@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                        ko_layer2=SITE,
                                        ko_idx2=delta_units[:16])),
            (f'KO16+KOd4@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                       ko_layer2=SITE,
                                       ko_idx2=delta_units[:4])),
            (f'KO16+KORAND16@{SITE}', dict(ko_layer=Lstar, ko_idx=top16,
                                           ko_layer2=SITE,
                                           ko_idx2=rand_u)),
        ]
        for aname, kw in arms4:
            lr = loss_forward_inj_pos1(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['G_d'].update({a: round(res['G_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms4})
        print('G d final:', json.dumps(res['G_d']), flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        qd = res['G_d']
        st = res['scan_pos1'][str(Lstar)]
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
            kod16=qd[f'KO16+KOd16@{SITE}'], kod4=qd[f'KO16+KOd4@{SITE}'],
            rand=qd[f'KO16+KORAND16@{SITE}'],
            delta=round(qd[f'KO16+KOd16@{SITE}'] - qd['KO16'], 4))
        if not (abs(res['delta_effect']['delta']) >= G_UNIT
                and qd[f'KO16+KOd16@{SITE}'] > qd[f'KO16+KORAND16@{SITE}']):
            fails.append('G-P4a')
        if not abs(qd['KO16b'] - qd['KO16']) < 5e-4:
            fails.append('G-consistency')
        res['gamma'] = dict(sign='positive(harmful)' if qd['KO16'] > 0
                            else 'negative(beneficial)',
                            d_ko16=qd['KO16'])
        res['hypothesis'] = ('H1-OOD-restored'
                             if 'G-P3a' not in fails and 'G-P3b' not in fails
                             else 'H2-true-absence')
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
    rng = np.random.default_rng(0)
    # pos1 anchor logic
    is_p1 = torch.tensor([[False, True, False, False]])
    pos = torch.tensor([[0, 1, 2, 0]])
    vb = torch.tensor([[True, True, True, False]])
    assert (((pos == 1) & vb) == is_p1).all()
    # rot/ortho/rand invariants (frozen 3967 math)
    off = np.array([[3.0, 0.0], [0.0, 4.0]])
    us = ortho_planes(off, 2, rng)
    for u in us:
        assert np.allclose((u * off).sum(1), 0, atol=1e-9)
    rot = rot_family(off, us)
    assert np.allclose(rot[180.0][0], -off, atol=1e-9)
    r = rand_dirs(off, rng)
    assert np.allclose(np.linalg.norm(r, axis=1), [3.0, 4.0], atol=1e-9)
    # gate logic
    assert not (0.001 >= 0.3) and (0.31 >= 0.3)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
