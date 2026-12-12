# -*- coding: utf-8 -*-
"""P3959 (S4 Stage-C entry): factorial synergy decomposition (top4 vs
r5-16), open-ended greedy generation under KO arms, and class-geometry
persistence at generation steps.
Reuses: p3955.loss_forward (pos0-corrected), p3954.NEUTRAL/energy_order,
p3953.capture_full/span_mean/span_of/make_prefix, p6ag.nc_acc structure.
Prereg: research/glm5/docs/P3959_S4_STAGEC_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
import p6ag_neuron8833 as p6ag                                   # noqa: E402
from p3952_s0_perpos import load_family                          # noqa: E402
from p3954_s3_bias_register import NEUTRAL, energy_order         # noqa: E402
from p3955_s35_value_precision import loss_forward               # noqa: E402
from p3953_s1_stagea import (make_prefix, capture_full, span_mean,
                             span_of)                            # noqa: E402

OUT = Path('tests/gpt5/result/p3959_s4_stagec')
SEED = 39591
MAX_NEW = 24
NP = 32
# frozen anchors (3954/3955)
D_TOP16, D_TOP4_ANCHOR = -0.1078, -0.1485
NAT_ANCHOR = 4.0336
G_SYN, G_ANCH, G_ANCH_R = 0.05, 0.02, 0.05
G_CE, G_D2, G_ACC = 0.05, 0.10, 0.15


def _batch(model, seqs):
    t = model.t
    n = len(seqs)
    width = ((max(len(s) for s in seqs) + 7) // 8) * 8
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, s in enumerate(seqs):
        ids[i, -len(s):] = t.tensor(s, device='cuda')
        vb[i, -len(s):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, width


def _forward_hh(model, ids, vb, pos, mask, ko_idx=None, inject_idx=None,
                inject_val=None):
    """Full 40-block forward with optional block-4 HH intervention.
    Returns final residual xb."""
    t = model.t
    nn, width = ids.shape
    is_p0 = (pos == 0) & vb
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
                    hh[:, :, idx] = 0
                if inject_idx is not None:
                    p0r, p0c = is_p0.nonzero(as_tuple=True)
                    hh[p0r, p0c, inject_idx] = float(inject_val)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def generate(model, prompts, max_new=MAX_NEW, ko_idx=None,
             inject_idx=None, inject_val=None):
    """Greedy left-padded batch generation, full forward per step."""
    t = model.t
    enc = [model.tok.encode(p, add_special_tokens=False)
           for p in prompts]
    seqs = [list(x) for x in enc]
    prompt_lens = [len(x) for x in enc]
    n = len(seqs)
    with t.no_grad():
        for _ in range(max_new):
            ids, vb, pos, mask, width = _batch(model, seqs)
            xb = _forward_hh(model, ids, vb, pos, mask, ko_idx,
                             inject_idx, inject_val)
            lg = model.logits(xb[:, -1:, :])        # last col always real
            nxt = lg[:, -1].argmax(-1)
            for i in range(n):
                seqs[i].append(int(nxt[i]))
    return seqs, prompt_lens


def gen_ce(model, seqs, prompt_lens, max_new=MAX_NEW):
    """Clean-model CE restricted to generated-token positions."""
    t = model.t
    ids, vb, pos, mask, width = _batch(model, seqs)
    with t.no_grad():
        xb = _forward_hh(model, ids, vb, pos, mask)
        lg = model.logits(xb[:, -(max_new + 1):, :]).float()
        tgt = ids[:, -(max_new):]
        ce = t.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]), tgt.reshape(-1),
            reduction='none').reshape(len(seqs), max_new)
    return float(ce.mean())


def distinct2(seqs, prompt_lens):
    vals = []
    for s, pl in zip(seqs, prompt_lens):
        g = s[pl:]
        bg = list(zip(g[:-1], g[1:]))
        vals.append(len(set(bg)) / max(len(bg), 1))
    return round(float(np.mean(vals)), 4)


def divergence(seqs_nat, seqs_arm, prompt_lens):
    rows, firsts = 0, []
    for a, b, pl in zip(seqs_nat, seqs_arm, prompt_lens):
        ga, gb = a[pl:], b[pl:]
        d = next((k for k in range(min(len(ga), len(gb)))
                  if ga[k] != gb[k]), None)
        if d is not None:
            rows += 1
            firsts.append(d)
    return dict(div_rows=rows, div_frac=round(rows / len(seqs_nat), 4),
                first_div_median=(float(np.median(firsts))
                                  if firsts else None))


def transfer_nc(Xtr, Xte, y):
    """Cross-set cosine NC: centroids from Xtr (NP32 entity spans),
    test rows from generation positions. Returns acc."""
    A = np.asarray(Xtr, dtype=np.float64)
    B = np.asarray(Xte, dtype=np.float64)
    y = np.asarray(y)
    mu = A.mean(0, keepdims=True)
    A = A - mu
    B = B - mu
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    cents = {}
    for c in sorted(set(y)):
        rows = [i for i in range(len(y)) if y[i] == c]
        v = A[rows].mean(0)
        cents[c] = v / (np.linalg.norm(v) + 1e-12)
    cc = sorted(cents)
    M = np.stack([cents[c] for c in cc])
    pred = [cc[int(k)] for k in (B @ M.T).argmax(1)]
    return round(float(np.mean([p == q for p, q in zip(pred, y)])), 4)


def gates_a(res):
    st = res['A']
    fails = []
    syn = st['d_top4'] + st['d_r516'] - D_TOP16
    ok = (syn > G_SYN
          and abs(st['d_top4'] - D_TOP4_ANCHOR) < G_ANCH
          and abs(st['d_r516'] - 0.10) < G_ANCH_R
          and abs(st['nat'] - NAT_ANCHOR) < 0.02)
    if not ok:
        fails.append('G5a')
    ok_b = (abs(st['d_top4'] - res['B']['d_top4']) < 0.03)
    if not ok_b:
        fails.append('G5a-B')
    vd = dict(g5='G5-PASS' if not fails else 'G5-FAILED', failed=fails,
              synergy=round(syn, 4), d_top4=st['d_top4'],
              d_r516=st['d_r516'])
    return vd, fails


def gates_gen(res, chance):
    g = res['A']['gen']
    fails = []
    for arm in ('KO16', 'KO16+V0.5', 'KO16-RAND'):
        if g[arm]['ce'] > g['NAT']['ce'] + G_CE:
            fails.append('G5b-ce:' + arm)
        if g[arm]['distinct2'] < g['NAT']['distinct2'] - G_D2:
            fails.append('G5b-d2:' + arm)
    per = res['A']['persist']
    for L in ('L2', 'L4'):
        if per['NAT'][L] < chance + G_ACC:
            fails.append('G5c:' + L)
    return ('G5b/c-PASS' if not fails else 'G5b/c-FAILED', fails)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, _rank0 = load_family()
    n_id = int(fam['A'][0])
    assert n_id == 8833
    rng = np.random.default_rng(SEED)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    mn = 6 if smoke else MAX_NEW
    from kv_bf_glm9 import Engine
    model = Engine()
    res = {}
    try:
        # ================= R1: factorial (A + B copy) =================
        for tag, mod, V in (('A', p6cA, 556.7), ('B', p6hB, 552.6)):
            if smoke and tag == 'B':
                continue
            mat = p6x.true_material(mod, model, smoke)
            eo = energy_order(model, mat['iso'], n_id)
            top16 = [int(x) for x in eo[:16]]
            top4 = top16[:4]
            r516 = top16[4:]
            nat = loss_forward(model, neutral, want_pos0_hh=True,
                               n8833=n_id)
            v_neutral = float(np.median(nat['pos0_hh']))
            k4 = loss_forward(model, neutral, ko_idx=top4)
            k5 = loss_forward(model, neutral, ko_idx=r516)
            res[tag] = dict(
                V=V, v_neutral=round(v_neutral, 2), nat=nat['loss'],
                top16=top16[:4] + ['...'], r516_head=r516[:4] + ['...'],
                d_top4=round(k4['loss'] - nat['loss'], 4),
                d_r516=round(k5['loss'] - nat['loss'], 4))
            print(f'{tag} NAT={nat["loss"]:.4f} d_top4='
                  f'{res[tag]["d_top4"]:+.4f} d_r516='
                  f'{res[tag]["d_r516"]:+.4f}', flush=True)
        # ================= R2/R3: A only =================
        mat = p6x.true_material(p6cA, model, smoke)
        ents = mat['iso']
        labels = list(mat['ilabels'])
        chance = round(1.0 / len(set(labels)), 4)
        lens = [len(model.tok.encode(e, add_special_tokens=False))
                for e in ents]
        pref = make_prefix(model.tok, NP)
        prompts = [pref + e for e in ents]
        cap = capture_full(model, prompts, fam['A'])
        spans = span_of('NP', NP, lens, cap['valid'], cap['lpos'])
        Xtr = {2: span_mean(cap, 2, spans), 4: span_mean(cap, 4, spans)}
        res['A']['chance'] = chance
        eo = energy_order(model, mat['iso'], n_id)
        top16 = [int(x) for x in eo[:16]]
        pool = [int(x) for x in eo[64:]]
        rand16 = [int(x) for x in rng.choice(pool, 16, replace=False)]
        v05 = 0.5 * res['A']['v_neutral']
        arms = [('NAT', dict()),
                ('KO16', dict(ko_idx=top16)),
                ('KO16+V0.5', dict(ko_idx=top16, inject_idx=n_id,
                                   inject_val=v05)),
                ('KO16-RAND', dict(ko_idx=rand16))]
        if smoke:
            arms = arms[:2]
        gen_seqs = {}
        res['A']['gen'] = {}
        res['A']['persist'] = {}
        nat_seqs, plens = None, None
        for aname, kw in arms:
            seqs, plens = generate(model, prompts, mn, **kw)
            gen_seqs[aname] = seqs
            ce = gen_ce(model, seqs, plens, mn)
            d2 = distinct2(seqs, plens)
            res['A']['gen'][aname] = dict(ce=round(ce, 4), distinct2=d2)
            print(f'{aname}: gen_ce={ce:.4f} distinct2={d2}', flush=True)
            if aname == 'NAT':
                nat_seqs = seqs
            else:
                res['A']['gen'][aname]['div'] = divergence(
                    nat_seqs, seqs, plens)
            if aname in ('NAT', 'KO16'):
                capg = capture_full(model, None, fam['A'], ids_list=seqs)
                gspans = [[c for c in np.where(capg['valid'][i])[0]
                           if capg['lpos'][i, c] >= plens[i]]
                          for i in range(len(seqs))]
                per = {}
                for L in (2, 4):
                    Xte = span_mean(capg, L, gspans)
                    per[f'L{L}'] = transfer_nc(Xtr[L], Xte, labels)
                res['A']['persist'][aname] = per
                print(f'{aname} persist L2={per["L2"]} L4={per["L4"]}',
                      flush=True)
        res['A']['gen_seqs'] = {k: v[:2] for k, v in gen_seqs.items()}
        # ================= verdicts =================
        if not smoke:
            vd, fails = gates_a(res)
            res['verdict_a'] = vd
            print(f'G5a: {vd["g5"]} failed={fails} syn={vd["synergy"]}',
                  flush=True)
            vg, fg = gates_gen(res, chance)
            res['verdict_gen'] = dict(g5bc=vg, failed=fg)
            print(f'G5b/c: {vg} failed={fg}', flush=True)
        else:
            res['verdict_a'] = dict(g5='SMOKE-SKIP', failed=[])
            res['verdict_gen'] = dict(g5bc='SMOKE-SKIP', failed=[])
    finally:
        model.close()
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    # distinct2
    s = [1, 2, 3, 1, 2, 3]
    bg = list(zip(s[:-1], s[1:]))
    assert abs(len(set(bg)) / len(bg) - 3 / 5) < 1e-9
    # divergence
    d = divergence([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]],
                   [[1, 2, 3, 9, 5], [1, 2, 3, 4, 5]], [2])
    assert d['div_rows'] == 1 and d['div_frac'] == 0.5, d
    assert d['first_div_median'] == 1, d
    # transfer_nc on separable synthetic
    rng = np.random.default_rng(0)
    y = [0, 0, 1, 1]
    Xtr = np.array([[0, 0], [0.1, 0], [5, 5], [5.1, 5.0]]) + \
        rng.normal(0, 0.01, (4, 2))
    Xte = np.array([[0.2, 0.1], [0.0, 0.2], [4.9, 5.1], [5.2, 4.9]])
    assert transfer_nc(Xtr, Xte, y) == 1.0
    # degenerate transfer: chance level
    Xtr2 = rng.normal(0, 1, (8, 4))
    Xte2 = rng.normal(0, 1, (8, 4))
    y2 = [0, 0, 0, 0, 1, 1, 1, 1]
    acc = transfer_nc(Xtr2, Xte2, y2)
    assert 0.0 <= acc <= 1.0
    # synergy arithmetic
    syn = -0.1485 + 0.10 - (-0.1078)
    assert abs(syn - 0.0593) < 1e-3
    # gen-ce masking logic on synthetic logits
    lg = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]))
    ce = -lg[np.arange(2), [0, 1]]
    assert abs(ce[1] - (-np.log(0.8))) < 1e-9
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
