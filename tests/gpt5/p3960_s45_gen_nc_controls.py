# -*- coding: utf-8 -*-
"""P3960 (S4.5): generation-position NC controls.
R1 entity-restatement separation (restated vs non-restated rows + no-entity
   max-cosine control).
R2 per-step NC decay curve over generation horizon.
R3 CRN temperature sampling (shared Gumbel noise flow): KO16 vs KO16RAND
   specificity at T=0.7.
Reuses p3959.generate/_forward_hh/capture_full/transfer_nc/span_of/span_mean/
gen_ce/divergence; p3953.make_prefix; p3954.energy_order; p3952.load_family.
Prereg: research/glm5/docs/P3960_S45_GEN_NC_CONTROLS_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
from p3952_s0_perpos import load_family                          # noqa: E402
from p3954_s3_bias_register import energy_order                  # noqa: E402
from p3953_s1_stagea import make_prefix, capture_full, span_mean, \
    span_of                                                      # noqa: E402
from p3959_s4_stagec import (generate, gen_ce, transfer_nc,       # noqa: E402
                             _forward_hh)

OUT = Path('tests/gpt5/result/p3960_s45_gen_nc_controls')
SEED = 39601
MAX_NEW = 24
NP = 32
T = 0.7
G6A_ACC, G6A_COS = 0.15, 0.02
G6B_DROP, G6B_RHO = 0.05, -0.4
G6C_DIFF, G6C_MIN = 0.30, 0.5
NE_BRIDGES = ['.', ', ', ' and', ' so', ' but']                  # no-ent variants

# KO16RAND pool frozen at prereg time: 16 neurons drawn from rank>=64 pool
# with seed SEED over family A energy order (filled at runtime identically).


def generate_sample(model, prompts, max_new, rng, temp=T, ko_idx=None,
                    rand_ids=None, inject_idx=None, inject_val=None):
    """CRN temperature sampling: shared Gumbel noise flow (same rng order)."""
    t = model.t
    enc = [model.tok.encode(p, add_special_tokens=False)
           for p in prompts]
    seqs = [list(x) for x in enc]
    prompt_lens = [len(x) for x in enc]
    n = len(seqs)
    with t.no_grad():
        for _ in range(max_new):
            ids, vb, pos, mask, width = _batch_local(model, seqs)
            xb = _forward_hh(model, ids, vb, pos, mask, ko_idx,
                             None, None)
            lg = model.logits(xb[:, -1:, :])[:, -1].float()
            noise = rng.gumbel(size=(n, lg.shape[-1]))
            nxt = ((lg / temp) + t.as_tensor(noise, device=lg.device)
                   ).argmax(-1)
            for i in range(n):
                seqs[i].append(int(nxt[i]))
    return seqs, prompt_lens


def _batch_local(model, seqs):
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


def restated_mask(seqs, plens, ent_ids):
    """True if generated segment contains any entity's full token seq."""
    out = []
    for s, pl in zip(seqs, plens):
        g = s[pl:]
        hit = False
        for e in ent_ids:
            e = list(e)
            for k in range(len(g) - len(e) + 1):
                if g[k:k + len(e)] == e:
                    hit = True
                    break
            if hit:
                break
        out.append(hit)
    return out


def step_nc(capg, plens, Xtr, y, L, mn=MAX_NEW):
    """Per-generation-step NC: column of gen step j in row i."""
    pp = np.asarray(capg['pp'][L], dtype=np.float64)
    n = len(plens)
    accs = []
    for j in range(mn):
        rows = []
        for i in range(n):
            col = np.where(capg['valid'][i])[0][-1] - (mn - 1 - j)
            rows.append(pp[i, col])
        accs.append(transfer_nc(Xtr, rows, y))
    return accs


def transfer_nc2(Xtr, ytr, Xte, yte):
    """Fixed transfer NC: explicit train labels (aligned to Xtr rows) and
    test labels (aligned to Xte rows). Centroids always built from Xtr/ytr."""
    A = np.asarray(Xtr, dtype=np.float64)
    B = np.asarray(Xte, dtype=np.float64)
    ytr = np.asarray(ytr)
    yte = np.asarray(yte)
    mu = A.mean(0, keepdims=True)
    A = A - mu
    B = B - mu
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    cents = {}
    for c in sorted(set(ytr)):
        rows = [i for i in range(len(ytr)) if ytr[i] == c]
        v = A[rows].mean(0)
        cents[c] = v / (np.linalg.norm(v) + 1e-12)
    cc = sorted(cents)
    M = np.stack([cents[c] for c in cc])
    pred = [cc[int(k)] for k in (B @ M.T).argmax(1)]
    return round(float(np.mean([p == q for p, q in zip(pred, yte)])), 4)


def max_cos(Xtr, Xte, y):
    """Mean max-cosine to nearest centroid (no-label distribution metric)."""
    A = np.asarray(Xtr, dtype=np.float64)
    B = np.asarray(Xte, dtype=np.float64)
    yy = np.asarray(y)
    mu = A.mean(0, keepdims=True)
    A = A - mu
    B = B - mu
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    cents = {}
    for c in sorted(set(yy)):
        rows = [i for i in range(len(yy)) if yy[i] == c]
        v = A[rows].mean(0)
        cents[c] = v / (np.linalg.norm(v) + 1e-12)
    M = np.stack([cents[c] for c in sorted(cents)])
    return round(float(np.mean((B @ M.T).max(1))), 4)


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return round(float((ra * rb).mean()), 4)


def gate_g6(res, chance):
    a = res['A']
    fails = []
    # G6a (primary = NAT arm)
    sp = a['rest_split']['NAT']
    nr = sp['L2']['nonrestated']
    rt = sp['L2']['restated']
    ok_a = (nr['n'] >= 4 and nr['nc'] is not None
            and nr['nc'] > chance + G6A_ACC
            and (rt['n'] == 0 or rt['nc'] is None
                 or rt['nc'] >= nr['nc'])
            and a['noent']['max_cos'] < a['ent']['max_cos'] - G6A_COS)
    if not ok_a:
        fails.append('G6a')
    # G6b
    c2 = a['step_nc']['NAT']['L2']
    drop = float(np.mean(c2[:8]) - np.mean(c2[16:]))
    rho = spearman(list(range(24)), c2)
    ok_b = drop > G6B_DROP or rho < G6B_RHO
    if not ok_b:
        fails.append('G6b')
    # G6c
    dk = a['crn']['KO16-T0.7']['div_frac']
    dr = a['crn']['KO16RAND-T0.7']['div_frac']
    ok_c = (dk - dr > G6C_DIFF) and dk > G6C_MIN
    if not ok_c:
        fails.append('G6c')
    vd = dict(g6=('G6-PASS' if not fails else 'G6-FAILED'
                  if len(fails) < 3 else 'G6-REVERSED'),
              failed=fails, g6b_drop=round(drop, 4), g6b_rho=rho,
              g6c_ko16=dk, g6c_rand=dr)
    return vd, fails


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, _r = load_family()
    n_id = int(fam['A'][0])
    assert n_id == 8833
    mn = 6 if smoke else MAX_NEW
    from kv_bf_glm9 import Engine
    model = Engine()
    res = {}
    try:
        mat = p6x.true_material(p6cA, model, smoke)
        ents = mat['iso']
        labels = list(mat['ilabels'])
        chance = round(1.0 / len(set(labels)), 4)
        res['A'] = dict(chance=chance)
        ent_ids = [model.tok.encode(e, add_special_tokens=False)
                   for e in ents]
        lens = [len(x) for x in ent_ids]
        pref = make_prefix(model.tok, NP)
        prompts = [pref + e for e in ents]
        cap = capture_full(model, prompts, fam['A'])
        spans = span_of('NP', NP, lens, cap['valid'], cap['lpos'])
        Xtr = {L: span_mean(cap, L, spans) for L in (2, 4)}
        eo = energy_order(model, mat['iso'], n_id)
        top16 = [int(x) for x in eo[:16]]
        pool = [int(x) for x in eo[64:]]
        rng0 = np.random.default_rng(SEED)
        rand16 = [int(x) for x in rng0.choice(pool, 16, replace=False)]
        res['A']['rand16'] = rand16[:4] + ['...']
        arms = [('NAT', dict()), ('KO16', dict(ko_idx=top16))]

        # ---- R1/R2: greedy NAT + KO16, capture, restatement split ----
        gen_seqs = {}
        for aname, kw in arms:
            seqs, plens = generate(model, prompts, mn, **kw)
            gen_seqs[aname] = (seqs, plens)
            capg = capture_full(model, None, fam['A'], ids_list=seqs)
            gspans = [[c for c in np.where(capg['valid'][i])[0]
                       if capg['lpos'][i, c] >= plens[i]]
                      for i in range(len(seqs))]
            Xte = {L: span_mean(capg, L, gspans) for L in (2, 4)}
            m_rest = restated_mask(seqs, plens, ent_ids)
            split = {}
            for L in (2, 4):
                i_r = [i for i in range(len(seqs)) if m_rest[i]]
                i_n = [i for i in range(len(seqs)) if not m_rest[i]]
                split[f'L{L}'] = dict(
                    restated=dict(n=len(i_r),
                                  nc=(transfer_nc2(
                                      Xtr[L], labels, [Xte[L][k]
                                                       for k in i_r],
                                      [labels[k] for k in i_r])
                                      if i_r else None)),
                    nonrestated=dict(n=len(i_n),
                                     nc=(transfer_nc2(
                                         Xtr[L], labels, [Xte[L][k]
                                                          for k in i_n],
                                         [labels[k] for k in i_n])
                                         if i_n else None)))
            res['A'].setdefault('rest_split', {})[aname] = split
            res['A'].setdefault('ent', {})['max_cos'] = max_cos(
                Xtr[2], Xte[2], labels)
            res['A'].setdefault('step_nc', {})[aname] = {
                f'L{L}': step_nc(capg, plens, Xtr[L], labels, L, mn)
                for L in (2, 4)}
            print(f'{aname}: rest={sum(m_rest)}/{len(m_rest)} '
                  f'ent_mc={res["A"]["ent"]["max_cos"]}', flush=True)
        if not smoke:
            # ---- no-entity control ----
            ne_prompts = [pref + b for b in NE_BRIDGES[:4]]
            nseqs, npl = generate(model, ne_prompts, mn)
            capn = capture_full(model, None, fam['A'], ids_list=nseqs)
            nspans = [[c for c in np.where(capn['valid'][i])[0]
                       if capn['lpos'][i, c] >= npl[i]]
                      for i in range(len(nseqs))]
            Xne = span_mean(capn, 2, nspans)
            res['A']['noent'] = dict(max_cos=max_cos(Xtr[2], Xne, labels))
            print('noent max_cos:', res['A']['noent']['max_cos'],
                  flush=True)
        # ---- R3: CRN temperature ----
        crn = {}
        base_noise = None
        for aname in (('NAT-T0.7', 'KO16-T0.7', 'KO16RAND-T0.7')
                      if not smoke else ('NAT-T0.7',)):
            kw = {}
            if aname.startswith('KO16RAND'):
                kw = dict(ko_idx=rand16)
            elif aname.startswith('KO16'):
                kw = dict(ko_idx=top16)
            rng = np.random.default_rng(SEED)
            seqs, plens = generate_sample(model, prompts, mn, rng,
                                          ko_idx=kw.get('ko_idx'))
            crn[aname] = dict(seqs=seqs, plens=plens)
            ce = gen_ce(model, seqs, plens, mn)
            crn[aname]['ce'] = round(ce, 4)
            print(f'{aname}: ce={ce:.4f}', flush=True)
        if not smoke:
            nat = crn['NAT-T0.7']
            for aname in ('KO16-T0.7', 'KO16RAND-T0.7'):
                sq, pl = crn[aname]['seqs'], crn[aname]['plens']
                rows, firsts = 0, []
                for a, b, p_ in zip(nat['seqs'], sq, nat['plens']):
                    ga, gb = a[p_:], b[p_:]
                    d = next((k for k in range(min(len(ga), len(gb)))
                              if ga[k] != gb[k]), None)
                    if d is not None:
                        rows += 1
                        firsts.append(d)
                crn[aname]['div_frac'] = round(rows / len(nat['seqs']), 4)
                crn[aname]['first_div_median'] = (float(np.median(firsts))
                                                  if firsts else None)
            crn['NAT-T0.7'].pop('seqs')
            for k in ('KO16-T0.7', 'KO16RAND-T0.7'):
                crn[k].pop('seqs')
            for k in crn:
                crn[k].pop('plens', None)
            res['A']['crn'] = crn
        else:
            res['A']['crn'] = {k: dict(ce=v['ce'])
                               for k, v in crn.items()}
        # ---- verdict ----
        if not smoke:
            vd, fails = gate_g6(res, chance)
            res['verdict'] = vd
            print(f'G6: {vd["g6"]} failed={fails}', flush=True)
        else:
            res['verdict'] = dict(g6='SMOKE-SKIP', failed=[])
    finally:
        model.close()
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    # restated_mask
    ent = [5, 6, 7]
    assert restated_mask([[1, 2, 5, 6, 7, 9]], [2], [ent]) == [True]
    assert restated_mask([[1, 2, 5, 3, 7, 9]], [2], [ent]) == [False]
    assert restated_mask([[1, 2, 9, 9, 9, 9]], [2], [ent]) == [False]
    # spearman perfect monotone
    assert spearman(list(range(10)), [2 * x + 1 for x in range(10)]) == 1.0
    assert spearman(list(range(10)), [-x for x in range(10)]) == -1.0
    # max_cos separable
    rng = np.random.default_rng(0)
    y = [0, 0, 1, 1]
    Xtr = np.array([[0, 0], [0.1, 0], [5, 5], [5.1, 5.0]]) + \
        rng.normal(0, 0.01, (4, 2))
    mc_in = max_cos(Xtr, np.array([[0.2, 0.1], [5.2, 4.9]]), y)
    mc_out = max_cos(Xtr, np.array([[2.5, 2.5]]), y)
    assert mc_in > mc_out, (mc_in, mc_out)
    # transfer_nc2: subset labels must not shift centroids
    y2 = [0, 0, 1, 1]
    Xtr2 = np.array([[0, 0], [0.1, 0], [5, 5], [5.1, 5.0]]) + \
        rng.normal(0, 0.01, (4, 2))
    sub = [0, 2]                       # rows 0 (c0) and 2 (c1)
    assert transfer_nc2(Xtr2, y2, Xtr2[sub], [y2[k] for k in sub]) == 1.0
    # G6a gate logic on synthetic
    nr, rt = dict(n=8, L2=0.30), dict(n=8, L2=0.35)
    ok = (nr['n'] >= 4 and nr['L2'] > 0.0625 + G6A_ACC
          and (rt['n'] == 0 or rt['L2'] >= nr['L2']))
    assert ok
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
