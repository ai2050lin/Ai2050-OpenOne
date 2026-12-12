# -*- coding: utf-8 -*-
"""P3953 (S1): Stage-A four arms. Move the entity off position 0 with
neutral prefixes (NP16/32/64) + length-matched random-token control,
then test gate G2: does L2/L4 class geometry survive once the position-0
mega-activation is decoupled from the entity?
  G2a  NP32 NC acc >= NP32-RAND acc + 0.15 (L2 and L4)
  G2b  NP32 eta2_cls - eta_len >= 0.05 in at least one layer
  G2c  #8833 quiet at entity positions (<5%V), pos0 still [0.9V, 1.1V]
  G2d  dose stability: |acc_NP16/64 - acc_NP32| < 0.1
Prereg: research/glm5/docs/P3953_S1_STAGEA_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
import p6ag_neuron8833 as p6ag                                   # noqa: E402
from p3952_s0_perpos import load_family, arm_stats               # noqa: E402

OUT = Path('tests/gpt5/result/p3953_s1_stagea')
L_CAP = (2, 4)
V_A, V_B = 556.7, 552.6
TOL_LO, TOL_HI = 0.9, 1.1
QUIET = 0.05
SEED = 39453
NP_SENT = '今天天气很好，人们正常工作和生活，街道上十分热闹。'
NP_LENS = (16, 32, 64)
VOCABS = (('A', p6cA, V_A), ('B', p6hB, V_B))
G_ACC = 0.15
G_ETA = 0.05
G_DOSE = 0.10


def r_between_scalar(s, labels):
    """3950 audit 口径：一维标量的类间平方和占比。"""
    X = np.asarray(s, dtype=np.float64)
    X = X - X.mean()
    tot = float((X ** 2).sum())
    if tot <= 0:
        return 0.0
    bet = 0.0
    for j in sorted(set(labels)):
        sel = np.asarray(labels) == j
        k = int(sel.sum())
        if k == 0:
            continue
        bet += k * (X[sel].mean() - X.mean()) ** 2
    return bet / tot


def make_prefix(tok, n_tokens):
    ids = tok.encode(NP_SENT, add_special_tokens=False)
    out = []
    while len(out) < n_tokens:
        out.extend(ids)
    out = out[:n_tokens]
    text = tok.decode(out)
    back = tok.encode(text, add_special_tokens=False)
    assert back == out, 'prefix roundtrip mismatch'
    return text


def sample_rand_ids(tok, lens, rng):
    """Random non-special token ids, length matched row-by-row."""
    vocab = tok.get_vocab()
    bad = {tok.pad_token_id, tok.bos_token_id, tok.eos_token_id}
    pool = [v for k, v in vocab.items() if v not in bad and k
            and not str(k).startswith('<|')]
    out = []
    for L in lens:
        out.append([int(x) for x in rng.choice(pool, L, replace=False)])
    return out


def capture_full(model, prompts, neurons, ids_list=None):
    """Per-column HH top16 + L2/L4 post-attention residual (pp) full field.
    prompts OR ids_list. Returns dict with hh (n,w,K) f32, pp {L:(n,w,d) f16},
    valid, lpos, width."""
    t = model.t
    n = len(prompts) if ids_list is None else len(ids_list)
    enc = [model.tok.encode(p, add_special_tokens=False)
           for p in prompts] if ids_list is None else [list(x)
                                                       for x in ids_list]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    K = len(neurons)
    hh = np.zeros((n, width, K), dtype=np.float32)
    pp = {L: np.zeros((n, width, model.decoder.config.hidden_size),
                      dtype=np.float16) for L in L_CAP}
    valid = np.zeros((n, width), dtype=bool)
    lpos = np.zeros((n, width), dtype=np.int32)
    with t.no_grad():
        for st in range(0, n, p6x.BATCH):
            chunk = list(range(st, min(st + p6x.BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(max(L_CAP) + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    od = layer.self_attn.o_proj(z)
                    ppn = xb + od
                    if b in L_CAP:
                        pp[b][chunk] = ppn.detach().half().cpu().numpy()
                    h = layer.post_attention_layernorm(ppn)
                    hhm = model.mlp_hidden(layer, h)
                    if b == 4:
                        hh[chunk] = hhm[:, :, neurons].detach(
                            ).float().cpu().numpy()
                    xb = ppn + layer.mlp.down_proj(hhm)
            vb_np = vb.cpu().numpy()
            valid[chunk] = vb_np
            lpos[chunk] = pos.cpu().numpy()
    return dict(hh=hh, pp=pp, valid=valid, lpos=lpos, width=width)


def span_mean(pp_arm, L, span_cols):
    """span-mean of pp[L] over given column indices per row -> (n, d) f32."""
    rows = []
    P = pp_arm['pp'][L]
    for i, cols in enumerate(span_cols):
        rows.append(P[i, cols].astype(np.float32).mean(0))
    return np.stack(rows)


def span_of(prompt_kind, prefix_len, lens, valid, lpos):
    """Column indices per row for the analysis span.
    ISO0: all real cols (incl pos0); NP: entity cols (logical pos>=prefix_len);
    RAND: all real cols."""
    cols_all = []
    for i in range(valid.shape[0]):
        real = np.where(valid[i])[0]
        if prompt_kind == 'NP':
            sel = [c for c in real if lpos[i, c] >= prefix_len]
        else:
            sel = list(real)
        cols_all.append(sel)
    return cols_all


def analyze_rep(X, labels, lens):
    e_cls = p6ag.eta2(X.astype(np.float64), labels)
    r_len = r_between_scalar(1.0 / np.asarray(lens, dtype=np.float64),
                             labels)
    acc = p6ag.nc_acc(X.astype(np.float64), labels)
    return dict(eta2_cls=round(float(e_cls), 4), eta_len=round(float(r_len),
                 4), nc_acc=(None if np.isnan(acc) else round(float(acc), 4)))


def gates(res, v):
    """G2 verdict for one vocab from per-arm analysis dicts."""
    st = res[v]
    V = st['V']
    fails = []
    # G2a
    ok_a = True
    for L in ('L2', 'L4'):
        a32 = st['arms']['NP32']['rep'][L]['nc_acc']
        ar = st['arms']['NP32-RAND']['rep'][L]['nc_acc']
        if a32 is None or ar is None or not (a32 >= ar + G_ACC):
            ok_a = False
    if not ok_a:
        fails.append('G2a')
    # G2b (at least one layer)
    ok_b = any(st['arms']['NP32']['rep'][L]['eta2_cls'] - st['arms']['NP32']['rep'][L][
        'eta_len'] >= G_ETA for L in ('L2', 'L4'))
    if not ok_b:
        fails.append('G2b')
    # G2c: HH stats per NP arm
    ok_c = True
    for aname in ('NP16', 'NP32', 'NP64'):
        m = st['arms'][aname]['hh']
        if not (m['ge1_median_abs'] < QUIET * V
                and TOL_LO * V <= m['pos0_median'] <= TOL_HI * V):
            ok_c = False
    if not ok_c:
        fails.append('G2c')
    # G2d
    ok_d = True
    for L in ('L2', 'L4'):
        a32 = st['arms']['NP32']['rep'][L]['nc_acc']
        for nm in ('NP16', 'NP64'):
            a = st['arms'][nm]['rep'][L]['nc_acc']
            if a32 is None or a is None or abs(a - a32) >= G_DOSE:
                ok_d = False
    if not ok_d:
        fails.append('G2d')
    if not fails:
        return 'G2-PASS', fails
    if len(fails) < 4:
        return 'G2-PARTIAL', fails
    return 'G2-FAIL', fails


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, _ = load_family()
    rng = np.random.default_rng(SEED)
    model = Engine()
    res = {v: dict(V=V, family16=fam[v], arms={}) for v, _, V in VOCABS}
    try:
        for tag, mod, V in VOCABS:
            if smoke and tag == 'B':
                continue
            mat = p6x.true_material(mod, model, smoke)
            ents = mat['iso']
            labels = list(mat['ilabels'])
            lens = [len(model.tok.encode(e, add_special_tokens=False))
                    for e in ents]
            n = len(ents)
            arms_spec = [('ISO0', ents, None, 0)]
            for N in NP_LENS:
                if smoke and N != 32:
                    continue
                pref = make_prefix(model.tok, N)
                arms_spec.append((f'NP{N}', [pref + e for e in ents],
                                  None, N))
            if not smoke:
                rand_ids = sample_rand_ids(model.tok, lens, rng)
                arms_spec.append(('NP32-RAND', None, rand_ids, 0))
            for aname, prompts, ids_list, pfx in arms_spec:
                cap = capture_full(model, prompts, fam[tag],
                                   ids_list=ids_list)
                hhst = arm_stats(cap['hh'], cap['valid'], cap['lpos'], V)
                if prompts is not None:
                    spans = span_of('NP' if pfx else 'ISO', pfx,
                                    lens, cap['valid'], cap['lpos'])
                else:
                    spans = span_of('RAND', 0, lens, cap['valid'],
                                    cap['lpos'])
                rep = {}
                for L in ('L2', 'L4'):
                    X = span_mean(cap, int(L[1:]), spans)
                    rep[L] = analyze_rep(X, labels, lens)
                ent_v = []
                for i, cols in enumerate(spans):
                    ent_v.extend(cap['hh'][i, cols, 0].tolist())
                hhst['entity_median_abs'] = round(float(np.median(
                    np.abs(ent_v))), 4)
                res[tag]['arms'][aname] = dict(rep=rep, hh=hhst,
                                               n_rows=int(n))
                print(f'{tag} {aname}: L2 acc={rep["L2"]["nc_acc"]} '
                      f'eta={rep["L2"]["eta2_cls"]} | L4 acc='
                      f'{rep["L4"]["nc_acc"]} eta={rep["L4"]["eta2_cls"]} '
                      f'| hh pos0={hhst["pos0_median"]} ent='
                      f'{hhst["entity_median_abs"]}', flush=True)
                if aname != 'NP32-RAND':
                    res[tag]['lens'] = lens
    finally:
        model.close()
    if not smoke:
        for v in ('A', 'B'):
            g, fails = gates(res, v)
            res[v]['verdict'] = dict(g2=g, failed=fails)
            print(f'{v} G2: {g} failed={fails}', flush=True)
    else:
        for v in ('A', 'B'):
            res[v]['verdict'] = dict(g2='SMOKE-SKIP', failed=[])
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    assert abs(V_A - 556.7) < 1e-9 and NP_LENS == (16, 32, 64)
    # r_between_scalar: perfect class separation on a scalar
    s = [0.0] * 5 + [10.0] * 5
    y = [0] * 5 + [1] * 5
    assert r_between_scalar(s, y) > 0.99
    assert r_between_scalar([1, 2, 2, 1], [0, 1, 0, 1]) < 0.01
    # eta_len sanity: 1/len carries no class info when lens identical
    lens = [2] * 8 + [3] * 8
    labels = [0] * 8 + [1] * 8
    assert r_between_scalar(1.0 / np.array(lens), labels) > 0.99
    # prefix builder requires a tokenizer; check length arithmetic only
    # gates on synthetic numbers
    mk = lambda acc2, acc4, e2, el: {
        'rep': {'L2': dict(nc_acc=acc2, eta2_cls=e2, eta_len=el),
                'L4': dict(nc_acc=acc4, eta2_cls=e2, eta_len=el)}}
    hh_ok = dict(pos0_median=560.0, ge1_median_abs=0.001)
    base = dict(V=556.7, arms={
        'NP32': mk(0.6, 0.7, 0.60, 0.53),
        'NP32-RAND': mk(0.1, 0.1, 0.02, 0.53),
        'NP16': mk(0.62, 0.72, 0.60, 0.53),
        'NP64': mk(0.58, 0.68, 0.60, 0.53)})
    for nm in ('NP16', 'NP32', 'NP64'):
        base['arms'][nm]['hh'] = hh_ok
    g, f = gates({'A': base}, 'A')
    assert g == 'G2-PASS' and f == [], (g, f)
    # a fails: NP32 acc too close to rand
    r2 = json.loads(json.dumps(base))
    r2['arms']['NP32']['rep']['L2']['nc_acc'] = 0.20
    g, f = gates({'A': r2}, 'A')
    assert 'G2a' in f and g == 'G2-PARTIAL', (g, f)
    # b fails: eta2_cls <= eta_len + 0.05 both layers
    r3 = json.loads(json.dumps(base))
    r3['arms']['NP32']['rep']['L2']['eta2_cls'] = 0.55
    r3['arms']['NP32']['rep']['L4']['eta2_cls'] = 0.55
    g, f = gates({'A': r3}, 'A')
    assert 'G2b' in f, (g, f)
    # c fails: pos0 out of band in one NP arm
    r4 = json.loads(json.dumps(base))
    r4['arms']['NP64']['hh'] = dict(pos0_median=0.5 * 556.7,
                                    ge1_median_abs=0.001)
    g, f = gates({'A': r4}, 'A')
    assert 'G2c' in f, (g, f)
    # d fails: dose drift
    r5 = json.loads(json.dumps(base))
    r5['arms']['NP16']['rep']['L4']['nc_acc'] = 0.40
    g, f = gates({'A': r5}, 'A')
    assert 'G2d' in f, (g, f)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
