# -*- coding: utf-8 -*-
"""P3955 (S3.5): value-precision dose curve + top5-64 heterogeneity +
RR multi-value repeat for the #8833-family pos0 compensated-sink.
Reuses P3954 frozen machinery (loss_forward / NEUTRAL / energy_order).
Prereg: research/glm5/docs/P3955_S35_VALUE_PRECISION_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
from p3952_s0_perpos import load_family                          # noqa: E402
from p3954_s3_bias_register import (NEUTRAL, VOCABS, energy_order)  # noqa: E402

OUT = Path('tests/gpt5/result/p3955_s35_value_precision')
SEED = 39551
DELTAS = [-0.20, -0.10, -0.05, -0.01, 0.01, 0.05, 0.10, 0.20]
SINGLES = list(range(5, 17))            # energy ranks 5..16
RR_SCALES = [0.5, 0.8, 1.2, 2.0]
RR_SEEDS = [1, 2, 3]
# gates
G_MICRO, G_WIDE, G_KEEP = 0.10, 0.30, 0.0   # |d1%| <, |d20%| >, d1% < NAT
G_MED, G_STD, G_RATIO, G_GRP = 0.0, 0.01, 3.0, -0.01
G_EXPLO, G_MID = 1.0, 0.5


def loss_forward(model, prompts, ko_idx=None, ko_pos0_only=False,
                 inject_idx=None, inject_val=None, batch=None,
                 want_pos0_hh=False, n8833=None):
    """P3955 corrected version of p3954.loss_forward: pos0 columns are
    identified by (pos == 0) & vb (left padding fills pad pos with 0 too,
    which contaminated p3954 pos0 capture and RV injection)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    B = batch or p6x.BATCH
    tot_tok, tot_ce, tot_early, tot_rest = 0, 0.0, 0.0, 0.0
    n_early, n_rest = 0, 0
    per_row = []
    pos0_hh = []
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
            is_p0 = (pos == 0) & vb                    # real pos0 only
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
                    if b == 4 and (ko_idx is not None
                                   or inject_idx is not None):
                        hh = hh.clone()
                        if ko_idx is not None:
                            idx = t.as_tensor(np.asarray(ko_idx),
                                              device=hh.device)
                            if ko_pos0_only:
                                p0r, p0c = is_p0.nonzero(as_tuple=True)
                                hh[p0r[:, None], p0c[:, None],
                                   idx[None, :]] = 0
                            else:
                                hh[:, :, idx] = 0
                        if inject_idx is not None:
                            p0m = is_p0.nonzero(as_tuple=True)
                            hh[p0m[0], p0m[1], inject_idx] = float(
                                inject_val)
                    if (b == 4 and want_pos0_hh
                            and inject_idx is None):
                        p0m = is_p0.nonzero(as_tuple=True)
                        pos0_hh.extend(hh[p0m[0], p0m[1], n8833].detach(
                            ).float().cpu().numpy().tolist())
                    xb = pp + layer.mlp.down_proj(hh)
            lg = model.logits(xb)                       # (nn, width, V)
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
            per_row.extend((row_ce / row_tok.clamp(min=1)).cpu().numpy(
                ).tolist())
            lp = (pos[:, 1:] - 0)
            early_m = (lp >= 1) & (lp <= 8) & sh
            rest_m = (lp > 8) & sh
            tot_early += float(ce[early_m].sum())
            tot_rest += float(ce[rest_m].sum())
            n_early += int(early_m.sum())
            n_rest += int(rest_m.sum())
            tot_tok += int(row_tok.sum())
            tot_ce += float(row_ce.sum())
    return dict(loss=tot_ce / max(tot_tok, 1),
                early=tot_early / max(n_early, 1),
                rest=tot_rest / max(n_rest, 1),
                n_tokens=tot_tok, per_row=per_row,
                pos0_hh=(pos0_hh if want_pos0_hh else None))


def gate_g4(res, v):
    st = res[v]
    neu = st['neutral']
    nat = neu['NAT']['loss']
    ko16 = neu['KO16']['loss']
    fails = []
    # G4a value-precision dose curve
    d_inj = {d: neu[f'KO16+{d:+}']['loss'] - ko16 for d in DELTAS}
    a_micro = max(abs(d_inj[-0.01]), abs(d_inj[0.01]))
    a_wide = max(abs(d_inj[-0.20]), abs(d_inj[0.20]))
    mono = (abs(d_inj[-0.01]) < abs(d_inj[-0.05]) < abs(d_inj[-0.10])
            and abs(d_inj[0.01]) < abs(d_inj[0.05]) < abs(d_inj[0.10]))
    ok_a = (a_micro < G_MICRO and a_wide > G_WIDE and mono
            and max(neu['KO16+{:+}'.format(-0.01)]['loss'],
                    neu['KO16+{:+}'.format(0.01)]['loss']) < nat)
    if not ok_a:
        fails.append('G4a')
    # G4b heterogeneity
    d_s = [neu[f'KOr{r}']['loss'] - nat for r in SINGLES]
    med = float(np.median(d_s))
    std = float(np.std(d_s))
    mx = float(np.max(np.abs(d_s)))
    grp = (neu['KO17-32']['loss'] - nat, neu['KO33-64']['loss'] - nat)
    ok_b = (med < G_MED and std > G_STD and mx > G_RATIO * max(abs(med),
            1e-9) and grp[0] >= G_GRP and grp[1] >= G_GRP)
    if not ok_b:
        fails.append('G4b')
    # G4c RR multi-value
    rr = {s: [neu[f'RR{s}x{sd}']['loss'] - nat for sd in RR_SEEDS]
          for s in RR_SCALES}
    ok_c = (min(rr[0.5]) > G_EXPLO and min(rr[2.0]) > G_EXPLO
            and max(rr[0.8]) < G_MID and max(rr[1.2]) < G_MID
            and np.mean(rr[0.5]) > np.mean(rr[0.8])
            and np.mean(rr[2.0]) > np.mean(rr[1.2]))
    if not ok_c:
        fails.append('G4c')
    vd = dict(g4='G4-PASS' if not fails else 'G4-FAILED',
              failed=fails,
              d_inj={str(d): round(x, 4) for d, x in d_inj.items()},
              singles={r: round(x, 4) for r, x in zip(SINGLES, d_s)},
              grp17_32=round(grp[0], 4), grp33_64=round(grp[1], 4),
              rr={str(s): [round(x, 4) for x in rr[s]] for s in RR_SCALES})
    return vd, fails


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, _rank0 = load_family()          # NOTE: second return = rank 0
    n8833 = int(fam['A'][0])             # real neuron id (== 8833)
    assert n8833 == 8833
    rng = np.random.default_rng(SEED)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    from kv_bf_glm9 import Engine
    model = Engine()
    res = {}
    try:
        for tag, mod, V in VOCABS:
            full = (tag == 'A') and not smoke
            if smoke and tag == 'B':
                continue
            mat = p6x.true_material(mod, model, smoke)
            e_order = energy_order(model, mat['iso'], n8833)
            assert int(e_order[0]) == n8833
            top16 = [int(x) for x in e_order[:16]]
            top64 = [int(x) for x in e_order[:64]]
            rank = {int(x): i + 1 for i, x in enumerate(e_order)}
            pool = [int(x) for x in e_order[64:]]
            rand16 = [int(x) for x in rng.choice(pool, 16, replace=False)]
            nat = loss_forward(model, neutral, want_pos0_hh=True,
                               n8833=n8833)
            v_neutral = float(np.median(nat['pos0_hh']))
            st = dict(V=V, v_neutral=round(v_neutral, 2),
                      neutral={}, meta=dict(
                          top16=top16[:4] + ['...'],
                          rand16=rand16[:4] + ['...']))
            # ---- full arm set (A) or copy set (B) ----
            arms = [('NAT', nat)]
            if full:
                arms += [
                    ('KO16', dict(ko_idx=top16)),
                    ('KO16-RAND', dict(ko_idx=rand16)),
                ]
                for d in DELTAS:
                    arms.append((f'KO16+{d:+}',
                                 dict(ko_idx=top16, inject_idx=n8833,
                                      inject_val=v_neutral * (1 + d))))
                for r in SINGLES:
                    nid = int(e_order[r - 1])
                    arms.append((f'KOr{r}', dict(ko_idx=[nid])))
                g32 = [int(x) for x in e_order[16:32]]
                g33 = [int(x) for x in e_order[32:64]]
                arms += [('KO17-32', dict(ko_idx=g32)),
                         ('KO33-64', dict(ko_idx=g33))]
                for s in RR_SCALES:
                    for sd in RR_SEEDS:
                        srng = np.random.default_rng(SEED + sd)
                        val = v_neutral * s * float(
                            srng.uniform(0.9, 1.1))
                        arms.append((f'RR{s}x{sd}',
                                     dict(ko_idx=top16, inject_idx=n8833,
                                          inject_val=val)))
            else:
                arms += [('KO16', dict(ko_idx=top16))]
                srng = np.random.default_rng(SEED + 1)
                arms.append(('RR2.0x1', dict(
                    ko_idx=top16, inject_idx=n8833,
                    inject_val=v_neutral * 2.0 * float(
                        srng.uniform(0.9, 1.1)))))
            for aname, kw in arms:
                r = kw if aname == 'NAT' else loss_forward(model, neutral,
                                                           **kw)
                r = dict(r)
                r.pop('per_row', None)
                r.pop('pos0_hh', None)
                st['neutral'][aname] = r
                print(f'{tag} {aname}: loss={r["loss"]:.4f}', flush=True)
            res[tag] = st
            if not full:
                break
        # ---- verdicts ----
        if not smoke:
            vd, fails = gate_g4(res, 'A')
            res['A']['verdict'] = vd
            print(f'A {vd["g4"]} failed={fails}', flush=True)
            # G4d replication check on B (copy arms only)
            a_ko = (res['A']['neutral']['KO16']['loss']
                    - res['A']['neutral']['NAT']['loss'])
            b_ko = (res['B']['neutral']['KO16']['loss']
                    - res['B']['neutral']['NAT']['loss'])
            b_rr = res['B']['neutral']['RR2.0x1']['loss']
            b_nat = res['B']['neutral']['NAT']['loss']
            vd_b = dict(g4='G4d-' + ('PASS' if (abs(b_ko - a_ko) < 0.03
                        and b_rr > b_nat + 1.0) else 'FAILED'),
                        d_ko_a=round(a_ko, 4), d_ko_b=round(b_ko, 4),
                        b_rr_over_nat=round(b_rr - b_nat, 4))
            res['B']['verdict'] = vd_b
            print(f'B {vd_b["g4"]}', flush=True)
        else:
            for v in res:
                res[v]['verdict'] = dict(g4='SMOKE-SKIP', failed=[])
    finally:
        model.close()
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    # synthetic G4-PASS case
    nat, ko16 = 4.0, 3.90
    d_inj = {-0.20: 0.45, -0.10: 0.20, -0.05: 0.10, -0.01: 0.03,
             0.01: 0.04, 0.05: 0.12, 0.10: 0.22, 0.20: 0.50}
    neu = {'NAT': dict(loss=nat), 'KO16': dict(loss=ko16),
           'KO16+{:+}'.format(-0.01): dict(loss=ko16 + 0.03),
           'KO16+{:+}'.format(0.01): dict(loss=ko16 + 0.04)}
    for d, x in d_inj.items():
        neu[f'KO16+{d:+}'] = dict(loss=ko16 + x)
    singles = [-0.005] * 11 + [-0.06]
    for r, x in zip(range(5, 17), singles):
        neu[f'KOr{r}'] = dict(loss=nat + x)
    neu['KO17-32'] = dict(loss=nat + 0.005)
    neu['KO33-64'] = dict(loss=nat + 0.008)
    rr = {0.5: 1.5, 0.8: 0.3, 1.2: 0.4, 2.0: 3.0}
    for s, base in rr.items():
        for sd in (1, 2, 3):
            neu[f'RR{s}x{sd}'] = dict(loss=nat + base * (1 + 0.01 * sd))
    res = {'A': dict(neutral=neu), 'B': dict(neutral=neu)}
    vd, f = gate_g4(res, 'A')
    assert vd['g4'] == 'G4-PASS' and f == [], (vd, f)
    # G4a fails: micro perturbation already large
    r2 = json.loads(json.dumps(res))
    r2['A']['neutral']['KO16+{:+}'.format(0.01)]['loss'] = ko16 + 0.20
    vd, f = gate_g4(r2, 'A')
    assert 'G4a' in f, (vd, f)
    # G4b fails: singles median positive (KO hurts)
    r3 = json.loads(json.dumps(res))
    for r in range(5, 17):
        r3['A']['neutral'][f'KOr{r}']['loss'] = nat + 0.02
    vd, f = gate_g4(r3, 'A')
    assert 'G4b' in f, (vd, f)
    # G4c fails: 0.5x does not explode
    r4 = json.loads(json.dumps(res))
    for sd in (1, 2, 3):
        r4['A']['neutral'][f'RR0.5x{sd}']['loss'] = nat + 0.4
    vd, f = gate_g4(r4, 'A')
    assert 'G4c' in f, (vd, f)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
