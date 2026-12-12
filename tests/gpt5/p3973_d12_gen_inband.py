# -*- coding: utf-8 -*-
"""P3973 (D12): in-band gemma generation side — greedy/CRN divergence and
the two-account (turn vs quality) decoupling test.
3972 established the in-band pos1@L11 family (top1=9054, KO16 = -0.6799
beneficial). This phase ports the 3960/3962/3963 generation protocol:
three arms (NAT/KO16/KO16RAND) x {greedy, CRN T=0.7 shared-Gumbel},
divergence vs NAT + clean-model gen_ce restricted to generated positions.
Prereg: research/glm5/docs/P3973_D12_GEN_INBAND_PREREG_v1.md
Discipline: engine sha == 3970 frozen; pos1@L11 anchor re-check (assert).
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
from p3970_d9_fourth_model import g_fwd_layer                     # noqa: E402

OUT = Path('tests/gpt5/result/p3973_d12_gen_inband')
ENGINE_SHA = 'c6d9a194960088559eb0371fb426351b9825bb97d720791ea116a5e1e5597dd2'
ANCHOR_TOP1 = 9054.0
SEED = 39731
MAX_NEW = 24
TEMP = 0.7
SITE = 11
G_TURN = 0.3
G_GAP = 0.15
G_CE = 0.05
G_ANCHOR = 0.05
T0 = 0.0


def prep_tok_batch(model, seqs):
    """Left-padded batch from token-id lists (row0 already has BOS)."""
    t = model.t
    width = ((max(len(x) for x in seqs) + 7) // 8) * 8
    n = len(seqs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(seqs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, width


def fwd_full(model, ids, pos, mask, ko_layer=None, ko_idx=None):
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    with model.t.no_grad():
        for b in range(len(model.layers)):
            xb, _, _ = g_fwd_layer(model, b, xb, ang, mask,
                                   ko_layer=ko_layer, ko_idx=ko_idx)
    return xb


def generate(model, prompts, max_new, rng, temp=None, ko_layer=None,
             ko_idx=None):
    """Greedy (temp=None) or CRN shared-Gumbel (temp=0.7) generation."""
    t = model.t
    bos = model.tok.bos_token_id
    seqs = [[bos] + model.tok.encode(p, add_special_tokens=False)
            for p in prompts]
    plens = [len(x) for x in seqs]
    with t.no_grad():
        for step in range(max_new):
            ids, vb, pos, mask, width = prep_tok_batch(model, seqs)
            xb = fwd_full(model, ids, pos, mask, ko_layer, ko_idx)
            lg = model.logits(xb[:, -1:, :])[:, -1].float()
            if temp is None:
                nxt = lg.argmax(-1)
            else:
                noise = rng.gumbel(size=(len(seqs), lg.shape[-1]))
                nxt = ((lg / temp)
                       + t.as_tensor(noise, device=lg.device)).argmax(-1)
            for i in range(len(seqs)):
                seqs[i].append(int(nxt[i]))
            if step % 8 == 7:
                print(f'  gen step {step + 1}/{max_new} '
                      f'({time.time() - T0:.0f}s)', flush=True)
    return seqs, plens


def gen_ce(model, seqs, max_new, batch=None):
    """Clean-model CE restricted to the last max_new (generated) cols."""
    t = model.t
    B = batch or p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    with t.no_grad():
        for st in range(0, len(seqs), B):
            chunk = seqs[st:st + B]
            ids, vb, pos, mask, width = prep_tok_batch(model, chunk)
            xb = fwd_full(model, ids, pos, mask)
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            gen_cols = t.zeros_like(sh)
            gen_cols[:, -(max_new):] = True
            keep = sh & gen_cols
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(
                len(chunk), width - 1)
            ce = ce * keep.float()
            tok_n = keep.sum(-1)
            tot_tok += int(tok_n.sum())
            tot_ce += float(ce.sum())
    return round(tot_ce / max(tot_tok, 1), 4)


def divergence(seqs_nat, seqs_arm, plens):
    rows, firsts = 0, []
    for a, b, pl in zip(seqs_nat, seqs_arm, plens):
        ga, gb = a[pl:], b[pl:]
        d = next((k for k in range(min(len(ga), len(gb)))
                  if ga[k] != gb[k]), None)
        if d is not None:
            rows += 1
            firsts.append(d)
    return dict(div_rows=rows, div_frac=round(rows / len(seqs_nat), 4),
                first_div_median=(float(np.median(firsts))
                                  if firsts else None))


def distinct2(seqs, plens):
    vals = []
    for s, pl in zip(seqs, plens):
        g = s[pl:]
        bg = list(zip(g[:-1], g[1:]))
        vals.append(len(set(bg)) / max(len(bg), 1))
    return round(float(np.mean(vals)), 4)


def scan_pos1_top1(model, seqs):
    """Mean HH@pos1 per layer (0..SITE), return (L11 vec, stats)."""
    t = model.t
    bos = model.tok.bos_token_id
    enc = [[bos] + model.tok.encode(s, add_special_tokens=False)
           for s in seqs]
    ids, vb, pos, mask, width = prep_tok_batch(model, enc)
    is_p1 = (pos == 1) & vb
    pc = is_p1.nonzero(as_tuple=True)
    acc = {}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(SITE + 1):
            xb, hh, _ = g_fwd_layer(model, b, xb, ang, mask)
            acc[b] = hh[pc[0], pc[1]].detach().cpu().float().numpy() \
                .mean(0)
    return acc


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, max_new=MAX_NEW, temp=TEMP,
                           site=SITE, smoke=smoke,
                           anchor_top1=ANCHOR_TOP1))
    sha = hashlib.sha256(
        Path('tests/glm5/kv_bf_gemma3.py').read_bytes()).hexdigest()
    assert sha == ENGINE_SHA, f'engine sha drift: {sha}'
    from kv_bf_gemma3 import Engine as G3Engine
    gm = G3Engine()
    try:
        assert gm.tok.bos_token_id == 2 and len(gm.layers) == 34
        print(f'engine probe ok (sha match) ({time.time() - T0:.0f}s)',
              flush=True)
        # ---- anchor re-check ----
        acc = scan_pos1_top1(gm, neutral)
        v = acc[SITE]
        order = np.argsort(v)[::-1]
        top1 = float(v[order[0]])
        rest = np.delete(v, order[0])
        rest_med = float(np.median(rest))
        dev = abs(top1 - ANCHOR_TOP1) / ANCHOR_TOP1
        res['anchor'] = dict(top1=round(top1, 1),
                             rest_med=round(rest_med, 3),
                             dev=round(dev, 4))
        assert dev < G_ANCHOR, f'pos1 anchor drift: {dev}'
        top16 = [int(x) for x in order[:16]]
        res['frozen']['top16'] = top16
        print(f'anchor L{SITE} top1={top1:.1f} dev={dev:.4f} '
              f'({time.time() - T0:.0f}s)', flush=True)
        rng2 = np.random.default_rng(SEED + 2)
        rand16 = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        res['frozen']['rand16'] = rand16
        # ---- greedy three arms ----
        arms = [('NAT', None, None), ('KO16', SITE, top16),
                ('KO16RAND', SITE, rand16)]
        res['greedy'] = {}
        cache = {}
        for aname, kl, ki in arms:
            seqs, plens = generate(gm, neutral, MAX_NEW, rng,
                                   ko_layer=kl, ko_idx=ki)
            ce = gen_ce(gm, seqs, MAX_NEW)
            res['greedy'][aname] = dict(seqs=seqs, plens=plens, ce=ce,
                                        div2=distinct2(seqs, plens))
            cache[aname] = (seqs, plens)
            print(f'greedy {aname}: ce={ce:.4f} d2={res["greedy"][aname]["div2"]} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['greedy']['div_KO16'] = divergence(
            cache['NAT'][0], cache['KO16'][0], cache['NAT'][1])
        res['greedy']['div_KO16RAND'] = divergence(
            cache['NAT'][0], cache['KO16RAND'][0], cache['NAT'][1])
        print('greedy div:', json.dumps({k: res['greedy'][k]
                                         for k in ('div_KO16',
                                                   'div_KO16RAND')}),
              flush=True)
        # ---- CRN T=0.7 three arms (shared noise flow, fresh stream) ----
        rng3 = np.random.default_rng(SEED + 3)
        res['crn'] = {}
        cache2 = {}
        for aname, kl, ki in arms:
            seqs, plens = generate(gm, neutral, MAX_NEW, rng3, temp=TEMP,
                                   ko_layer=kl, ko_idx=ki)
            ce = gen_ce(gm, seqs, MAX_NEW)
            res['crn'][aname] = dict(seqs=seqs, plens=plens, ce=ce,
                                     div2=distinct2(seqs, plens))
            cache2[aname] = (seqs, plens)
            print(f'crn {aname}: ce={ce:.4f} d2={res["crn"][aname]["div2"]} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['crn']['div_KO16'] = divergence(
            cache2['NAT'][0], cache2['KO16'][0], cache2['NAT'][1])
        res['crn']['div_KO16RAND'] = divergence(
            cache2['NAT'][0], cache2['KO16RAND'][0], cache2['NAT'][1])
        print('crn div:', json.dumps({k: res['crn'][k]
                                      for k in ('div_KO16',
                                                'div_KO16RAND')}),
              flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        g, c = res['greedy'], res['crn']
        # quality accounts
        nat_ce = g['NAT']['ce']
        res['ce_d'] = dict(
            greedy_KO16=round(g['KO16']['ce'] - nat_ce, 4),
            greedy_KO16RAND=round(g['KO16RAND']['ce'] - nat_ce, 4),
            crn_KO16=round(c['KO16']['ce'] - c['NAT']['ce'], 4),
            crn_KO16RAND=round(c['KO16RAND']['ce'] - c['NAT']['ce'], 4))
        # G-T1 greedy
        d16, dr = g['div_KO16']['div_frac'], g['div_KO16RAND']['div_frac']
        res['g_t1'] = dict(div16=d16, div_rand=dr, gap=round(d16 - dr, 4))
        if not (d16 >= G_TURN and d16 - dr >= G_GAP):
            fails.append('G-T1')
        # G-T2 CRN
        d16c, drc = c['div_KO16']['div_frac'], c['div_KO16RAND']['div_frac']
        res['g_t2'] = dict(div16=d16c, div_rand=drc,
                           gap=round(d16c - drc, 4))
        if not (d16c >= G_TURN and d16c - drc >= G_GAP):
            fails.append('G-T2')
        # G-Q1 quality account decoupling (greedy primary)
        res['g_q1'] = dict(ce_d=res['ce_d']['greedy_KO16'],
                           threshold=G_CE)
        if not res['ce_d']['greedy_KO16'] <= G_CE:
            fails.append('G-Q1')
        # G-Q2 RAND specificity on quality account
        res['g_q2'] = dict(ce_d=res['ce_d']['greedy_KO16RAND'],
                           threshold=G_CE)
        if not res['ce_d']['greedy_KO16RAND'] <= G_CE:
            fails.append('G-Q2')
        # decoupling statement
        res['decoupled'] = bool(d16 >= G_TURN
                                and res['ce_d']['greedy_KO16'] <= G_CE)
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
    # divergence logic (diff must live in the generated segment)
    a = [[5, 6, 7, 9, 9], [5, 6, 7, 8, 9]]
    b = [[5, 6, 7, 8, 9], [5, 6, 7, 8, 9]]
    pl = [3, 3]
    r = divergence(a, b, pl)
    assert r['div_rows'] == 1 and r['div_frac'] == 0.5
    assert r['first_div_median'] == 0.0
    # gen_ce column keep logic (synthetic)
    width = 8
    mn = 3
    vb = torch.ones(2, width, dtype=torch.bool)
    sh = vb[:, 1:] & vb[:, :-1]
    gen_cols = torch.zeros_like(sh)
    gen_cols[:, -mn:] = True
    keep = sh & gen_cols
    assert int(keep.sum()) == 2 * mn
    # prep_tok_batch shape invariants
    seqs = [[2, 10, 11], [2, 12]]
    w = ((max(len(x) for x in seqs) + 7) // 8) * 8
    assert w == 8
    # gate logic
    assert (0.5 >= 0.3 and 0.5 - 0.2 >= 0.15) and not (0.25 >= 0.3)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
