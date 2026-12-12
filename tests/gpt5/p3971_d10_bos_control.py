# -*- coding: utf-8 -*-
"""P3971 (D10): BOS sensitivity control — gemma-3-4b-it in-distribution
arbitration of the P3970 Theta-absence. Sole protocol change: prepend BOS
to every sentence (pos0 = BOS position); KO/injection/readout stay keyed
to pos0. Gates identical to P3970 + G-NAT in-distribution confirmation
(NAT_BOS <= NAT_noBOS - 0.5, anchor read from p3970 report.json).
Secondary registration: pos1 (content-first) scan.
Prereg: research/glm5/docs/P3971_D10_BOS_CONTROL_PREREG_v1.md
Discipline: (pos==0)&vb anchors BOS; engine sha asserted == p3970 frozen.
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

OUT = Path('tests/gpt5/result/p3971_d10_bos_control')
D9_RPT = Path('tests/gpt5/result/p3970_d9_fourth_model/report.json')
ENGINE_SHA = 'c6d9a194960088559eb0371fb426351b9825bb97d720791ea116a5e1e5597dd2'
SEED = 39711
G_NAT = 0.5
G_P1 = 5.0
G_PEAK = 0.03
G_RAND = 0.02
G_R516 = 0.05
G_SEP = 0.3
G_UNIT = 0.05
SITE = 32
SCAN_MAX = 12
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def bos_batch_prep(model, seqs):
    t = model.t
    bos = model.tok.bos_token_id
    enc = [[bos] + model.tok.encode(s, add_special_tokens=False)
           for s in seqs]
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
    is_p1 = (pos == 1) & vb
    assert int(is_p0.sum()) == n and int(is_p1.sum()) == n
    p0r, p0c = is_p0.nonzero(as_tuple=True)
    p1r, p1c = is_p1.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, width, n, (p0r, p0c), (p1r, p1c)


def scan_bos(model, seqs, max_layer):
    """Per-layer mean HH at pos0 (BOS) and pos1 (content-first)."""
    t = model.t
    ids, vb, pos, mask, width, n, pc0, pc1 = bos_batch_prep(model, seqs)
    acc0 = {b: None for b in range(max_layer)}
    acc1 = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask)
            acc0[b] = hh[pc0[0], pc0[1]].detach().cpu().float().numpy() \
                .mean(0)
            acc1[b] = hh[pc1[0], pc1[1]].detach().cpu().float().numpy() \
                .mean(0)
    return acc0, acc1


def loss_forward_inj_bos(model, prompts, ko_layer=None, ko_idx=None,
                         ko_layer2=None, ko_idx2=None, off_layer=None,
                         off_rows=None, batch=None):
    """P3970 CE protocol structure; BOS-prepended batch."""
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
            is_p0 = (pos == 0) & vb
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
                    off_layer=off_layer, off_rows=off_rows_c, is_p0=is_p0)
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


def capture_hh_bos(model, seqs, hh_layer, ko_layer=None, ko_idx=None):
    """HH@pos0(BOS) at hh_layer; (n, inter) f32 numpy."""
    t = model.t
    ids, vb, pos, mask, width, n, pc0, _ = bos_batch_prep(model, seqs)
    cap = None
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(hh_layer + 1):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask,
                                    ko_layer=ko_layer, ko_idx=ko_idx)
            if b == hh_layer:
                cap = hh[pc0[0], pc0[1]].detach().cpu().float().numpy()
    return cap


def pos0_states3_bos(model, seqs, n_layers, ko_layer=None, ko_idx=None):
    """pos0(BOS) states per layer: xb/pp/out; dict -> (L, n, d) f32."""
    t = model.t
    ids, vb, pos, mask, width, n, pc0, _ = bos_batch_prep(model, seqs)
    cap = dict(xb=[], pp=[], out=[])
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            cap['xb'].append(xb[pc0[0], pc0[1]].detach().cpu().float()
                             .numpy())
            xb, hh, pp = g_fwd_layer(model, b, xb, ang, mask,
                                     ko_layer=ko_layer, ko_idx=ko_idx)
            cap['pp'].append(pp[pc0[0], pc0[1]].detach().cpu().float()
                             .numpy())
            cap['out'].append(xb[pc0[0], pc0[1]].detach().cpu().float()
                              .numpy())
    return {k: np.stack(v) for k, v in cap.items()}


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    d9 = json.loads(D9_RPT.read_text(encoding='utf-8'))
    nat_nobos = d9['G_arms']['NAT']['loss']
    rng = np.random.default_rng(SEED)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, site=SITE, scan_max=SCAN_MAX,
                           thetas=THETAS, smoke=smoke,
                           nat_nobos=nat_nobos))
    # ================= engine probe (sha asserted) =================
    sha = hashlib.sha256(
        (Path('tests/glm5/kv_bf_gemma3.py')).read_bytes()).hexdigest()
    assert sha == ENGINE_SHA, f'engine sha drift: {sha}'
    from kv_bf_gemma3 import Engine as G3Engine
    gm = G3Engine()
    try:
        assert gm.tok.bos_token_id == 2
        assert gm.head_dim == 256 and gm.width == 2560
        assert len(gm.layers) == 34
        print(f'engine probe ok (sha match) ({time.time() - T0:.0f}s)',
              flush=True)
        # ---- Part 1: dual scan (pos0=BOS, pos1=content-first) ----
        scan0, scan1 = scan_bos(gm, neutral, SCAN_MAX)

        def stats_of(acc):
            st = {}
            for b, v in acc.items():
                order = np.argsort(v)[::-1]
                rest = np.delete(v, order[0])
                st[b] = dict(top1=round(float(v[order[0]]), 1),
                             rest_med=round(float(np.median(rest)), 3))
            return st
        st0, st1 = stats_of(scan0), stats_of(scan1)
        res['scan_pos0_BOS'] = {str(b): st0[b] for b in st0}
        res['scan_pos1_content'] = {str(b): st1[b] for b in st1}
        Lstar = max(st0, key=lambda b: st0[b]['top1'])
        top32 = [int(x) for x in np.argsort(scan0[Lstar])[::-1][:32]]
        top16 = top32[:16]
        res['frozen'].update(Lstar=int(Lstar), top16=top16)
        print(f'P1: BOS-pos Lstar={Lstar} top1={st0[Lstar]["top1"]} '
              f'rest_med={st0[Lstar]["rest_med"]}; '
              f'content-pos1 top1={max(s["top1"] for s in st1.values())} '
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
            lr = loss_forward_inj_bos(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - nat, 4)
                      for a, _ in arms if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        # ---- Part 3: direction terrain at SITE ----
        nat_states = pos0_states3_bos(gm, neutral, len(gm.layers))
        ko_states = pos0_states3_bos(gm, neutral, len(gm.layers),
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
            lr = loss_forward_inj_bos(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['G_d'].update({a: round(res['G_arms'][a]['loss'] - nat, 4)
                           for a, _ in arms3})
        print('G d full:', json.dumps(res['G_d']), flush=True)
        # ---- Part 4: delta units at SITE ----
        nat_hh = capture_hh_bos(gm, neutral, SITE)
        ko_hh = capture_hh_bos(gm, neutral, SITE, ko_layer=Lstar,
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
            lr = loss_forward_inj_bos(gm, neutral, **kw)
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
        # G-NAT: in-distribution confirmation
        res['nat_drop'] = round(nat_nobos - nat, 4)
        if not nat <= nat_nobos - G_NAT:
            fails.append('G-NAT')
        st = res['scan_pos0_BOS'][str(Lstar)]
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
                             if ('G-P3a' not in fails
                                 and 'G-P3b' not in fails)
                             else 'H2-true-absence' if nat <= nat_nobos - G_NAT
                             else 'INDETERMINATE')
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
    # BOS prepend logic: pos0=BOS, pos1=content-first
    bos = 2
    encs = [[bos] + [5, 6, 7], [bos] + [8, 9]]
    t = torch
    width = ((max(len(x) for x in encs) + 7) // 8) * 8
    n = len(encs)
    ids = t.full((n, width), 0, dtype=t.long)
    vb = t.zeros((n, width), dtype=t.bool)
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x)
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    is_p0 = (pos == 0) & vb
    is_p1 = (pos == 1) & vb
    assert int(is_p0.sum()) == n and int(is_p1.sum()) == n
    r0, c0 = is_p0.nonzero(as_tuple=True)
    r1, c1 = is_p1.nonzero(as_tuple=True)
    assert ids[r0, c0].tolist() == [2, 2]          # both BOS at pos0
    assert ids[r1, c1].tolist() == [5, 8]          # content-first at pos1
    # rot/ortho/rand invariants (frozen 3967 math)
    off = np.array([[3.0, 0.0], [0.0, 4.0]])
    us = ortho_planes(off, 2, rng)
    for u in us:
        assert np.allclose((u * off).sum(1), 0, atol=1e-9)
    rot = rot_family(off, us)
    assert np.allclose(rot[180.0][0], -off, atol=1e-9)
    # dose peak + gamma sign + NAT gate logic
    dose = {'KO1': 0.01, 'KO32': 0.20}
    assert max(dose, key=lambda k: abs(dose[k])) == 'KO32'
    assert not (9.0 <= 9.1503 - 0.5) and (8.5 <= 9.1503 - 0.5)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
