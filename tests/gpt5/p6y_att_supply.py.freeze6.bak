# -*- coding: utf-8 -*-
"""P6y (3934): attention supply-source anatomy of the tug-of-war recovery.
Phase A: query-span attention mass decomposition over position groups
(self span / class token / query template / fewshot entities / fewshot
template) at blocks 4/8/12, per head (manual GQA probs, p6k machinery
generalized). Phase B: NOFEWS causal arm — supp profile (r_iso0 - r_arm)
FULL vs NOFEWS over blocks 0-17 (AM), field attribution gates.
Prereg P6Y_ATT_SUPPLY_PREREG_v2.md (v1 had empty G1 design error).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine, HEAD_DIM                         # noqa: E402
import p6c_isa_expanded as p6c                                  # noqa: E402
import p6h_seed_replication as p6h                              # noqa: E402
import p6x_mlp_carrier as p6x                                   # noqa: E402

OUT = Path('tests/gpt5/result/p6y_att_supply')
ATN_BLOCKS = (4, 8, 12)
PROFILE_BLOCKS = tuple(range(0, 18))
SELF_GATE = 0.5
INERT_GATE = 0.02
CONTRIB_GATE = 0.03
READ_HEADS = {13, 4, 8, 26, 5}
BATCH = 12
VOCABS = (('A', p6c), ('B', p6h))


def nofews_prompt(r):
    return f"{r['entity']}是一种{r['cat']}吗？答："


def entity_span_prefix(model, prefix, entity):
    """Token span of `entity` right after `prefix` (P6k prefix-encode)."""
    tok = model.tok
    p1 = tok.encode(prefix, add_special_tokens=False)
    p2 = tok.encode(prefix + entity, add_special_tokens=False)
    assert p2[:len(p1)] == p1, entity
    return list(range(len(p1), len(p2))), len(p1)


def few_ent_positions(model, fewshot, names):
    """Token indices of every fewshot-entity occurrence inside `fewshot`
    (P6k prefix-encode口径, avoids offset-mapping/BPE merge issues)."""
    out = {}
    for name in names:
        idxs = []
        start = 0
        while True:
            i = fewshot.find(name, start)
            if i < 0:
                break
            L = len(model.tok.encode(fewshot[:i],
                                     add_special_tokens=False))
            Le = len(model.tok.encode(fewshot[:i] + name,
                                      add_special_tokens=False))
            assert Le > L, (name, i)
            idxs += list(range(L, Le))
            start = i + 1
        assert idxs, name
        out[name] = sorted(set(idxs))
    return out


def forward_attn(model, prompts, span_rows, blocks):
    """Per-head attention mass vectors at query-span query positions.
    Returns {b: (n, heads, width)} averaged over span rows per prompt."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    P = {b: [] for b in blocks}
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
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
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(max(blocks) + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    if b in blocks:
                        k_exp = k.repeat_interleave(model.groups, dim=1)
                        sc = (q * HEAD_DIM ** -0.5) @ \
                            k_exp.transpose(-1, -2)
                        sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                        pr = t.softmax(sc.float(), dim=-1)
                        rows = [[width - widths[chunk[i]] + j
                                 for j in span_rows[chunk[i]]]
                                for i in range(nn)]
                        m = []
                        for i in range(nn):
                            m.append(pr[i, :, rows[i], :].mean(1))
                        P[b].append(t.stack(m).detach().cpu().numpy())
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    return {b: np.concatenate(P[b], 0) for b in blocks}


def gate_check(caps, keys):
    for kk in keys:
        arr = caps[kk]
        assert np.std(arr) > 0 and np.linalg.norm(arr) > 5, kk


def phase_a(model, mat, mod):
    """Position-group mass decomposition on FULL."""
    rows = mat['rows']
    tok = model.tok
    fs = mod.FEWSHOT
    names = sorted(set(re.findall(r'(\w+?)是一种', fs)))
    assert 2 <= len(names) <= 4, names
    few_ent_pos = few_ent_positions(model, fs, names)
    n_few = len(tok.encode(fs, add_special_tokens=False))
    enc = [tok.encode(r['prompt'], add_special_tokens=False) for r in rows]
    groups = []
    for i, r in enumerate(rows):
        L = len(enc[i])
        self_rows, n_f = entity_span_prefix(model, fs, r['entity'])
        assert n_f == n_few
        # class token positions: query tail '{cat}吗？答：'
        tail = f"是一种{r['cat']}吗？答："
        pre = fs + r['entity'] + '是一种'
        _, npre = entity_span_prefix(model, pre, r['cat'])
        cls_pos = list(range(npre, npre + len(tok.encode(
            r['cat'], add_special_tokens=False))))
        assert tok.decode([enc[i][j] for j in cls_pos]) == r['cat'], \
            (i, r['cat'], 'cls span decode mismatch')
        assert tok.decode([enc[i][j] for j in self_rows]) == r['entity'], \
            (i, r['entity'], 'self span decode mismatch')
        few_ent = []
        for e in few_ent_pos:
            few_ent += few_ent_pos[e]
        g = dict(self=self_rows, cls=cls_pos,
                 qtpl=[j for j in range(n_few, L)
                       if j not in self_rows and j not in cls_pos],
                 fewent=[j for j in few_ent],
                 fewtpl=[j for j in range(n_few) if j not in few_ent])
        groups.append(g)
    span_rows = [mat['spans'][i] for i in range(len(rows))]
    P = forward_attn(model, [r['prompt'] for r in rows], span_rows,
                     ATN_BLOCKS)
    out = {}
    heads_self = {}
    n_heads = None
    for b in ATN_BLOCKS:
        arr = P[b]                      # (n, heads, width)
        n_heads = arr.shape[1]
        rowsum = arr.sum(-1)
        assert np.all(np.abs(rowsum - 1.0) < 1e-3), b
        shares = {g: [] for g in ('self', 'cls', 'qtpl', 'fewent', 'fewtpl')}
        for i in range(len(rows)):
            tot = arr[i].sum(0)         # (width,) head-summed
            for gname in shares:
                idx = groups[i].get(gname, [])
                shares[gname].append(
                    float(tot[idx].sum()) / n_heads if idx else 0.0)
        out[str(b)] = {g: round(float(np.mean(v)), 4)
                       for g, v in shares.items()}
        # per-head self mass share
        hs = []
        for hh in range(arr.shape[1]):
            s = []
            for i in range(len(rows)):
                idx = groups[i]['self']
                s.append(float(arr[i, hh, idx].sum()) / max(
                    float(arr[i, hh].sum()), 1e-9))
            hs.append((hh, float(np.mean(s))))
        hs.sort(key=lambda x: -x[1])
        heads_self[str(b)] = [h for h, _ in hs[:5]]
    return dict(shares=out, top5_self_heads=heads_self,
                few_len=n_few)


def verdict_v1(pa):
    nb = 0
    nf = 0
    for b, sh in pa['shares'].items():
        if sh['self'] >= SELF_GATE:
            nb += 1
        if sh['fewent'] + sh['fewtpl'] >= SELF_GATE:
            nf += 1
    if nb >= 2:
        return 'SELF-DOMINANT'
    if nf >= 2:
        return 'FEWSHOT-DOMINANT'
    return 'MIXED'


def phase_b(model, mat, iso_caps, r_iso):
    rows = mat['rows']
    nf_rows = [dict(r, prompt=nofews_prompt(r)) for r in rows]
    spans_nf = []
    for r in nf_rows:
        sp, _ = entity_span_prefix(model, '', r['entity'])
        assert len(model.tok.encode(r['entity'],
                                    add_special_tokens=False)) == len(sp)
        spans_nf.append(sp)
    caps_nf, _ = p6x.forward_cap(model, [r['prompt'] for r in nf_rows],
                                 spans_nf, mat['labels'], PROFILE_BLOCKS,
                                 need_full=False)
    gate_check(caps_nf, [(4, 'AM'), (12, 'AM')])
    r_nf = {b: p6x.r_of(caps_nf[(b, 'AM')], mat['labels'])
            for b in PROFILE_BLOCKS}
    supp_nf = {b: r_iso[b] - r_nf[b] for b in PROFILE_BLOCKS}
    return supp_nf, {str(b): round(r_nf[b], 4) for b in PROFILE_BLOCKS}


def verdict_v2(supp_nf, supp_full):
    d = {b: supp_nf[b] - supp_full[b] for b in ATN_BLOCKS}
    ds = {str(b): round(v, 4) for b, v in d.items()}
    hit_s = any(d[b] <= -CONTRIB_GATE for b in (4, 8))
    hit_r = any(d[b] >= CONTRIB_GATE for b in (4, 8))
    if all(abs(d[b]) < INERT_GATE for b in ATN_BLOCKS):
        v = 'FEWSHOT-INERT'
    elif hit_s:
        v = 'FEWSHOT-SUPP-SOURCE'
    elif hit_r:
        v = 'FEWSHOT-RESTORE-SOURCE'
    else:
        v = 'PARTIAL'
    return v, ds


def main(smoke=False):
    model = Engine()
    res = {}
    try:
        for tag, mod in VOCABS if not smoke else VOCABS[:1]:
            mat = p6x.true_material(mod, model, smoke)
            esp0 = [list(range(len(model.tok.encode(
                p, add_special_tokens=False)))) for p in mat['iso']]
            caps_iso, _ = p6x.forward_cap(model, mat['iso'], esp0,
                                          mat['ilabels'], PROFILE_BLOCKS,
                                          need_full=False)
            gate_check(caps_iso, [(4, 'AM'), (12, 'AM')])
            r_iso = {b: p6x.r_of(caps_iso[(b, 'AM')], mat['ilabels'])
                     for b in PROFILE_BLOCKS}
            pa = phase_a(model, mat, mod)
            caps_full, _ = p6x.forward_cap(
                model, mat['prompts'], mat['spans'], mat['labels'],
                PROFILE_BLOCKS, need_full=False)
            gate_check(caps_full, [(4, 'AM'), (12, 'AM')])
            supp_full = {b: r_iso[b] - p6x.r_of(
                caps_full[(b, 'AM')], mat['labels'])
                for b in PROFILE_BLOCKS}
            supp_nf, r_nf = phase_b(model, mat, caps_iso, r_iso)
            v2, ds = verdict_v2(supp_nf, supp_full)
            res[tag] = dict(
                phase_a=pa, verdict_v1=verdict_v1(pa),
                supp_full={str(b): round(v, 4)
                           for b, v in supp_full.items()},
                supp_nofews={str(b): round(v, 4)
                             for b, v in supp_nf.items()},
                dsupp=ds, verdict_v2=v2,
                r_nofews=r_nf,
                read_head_overlap=[h for h in (13, 4, 8, 26, 5)
                                   if any(h in v for v in
                                          pa['top5_self_heads'].values())])
            print(f'{tag} V1={res[tag]["verdict_v1"]} V2={v2}', flush=True)
    finally:
        model.close()
    body = dict(phase=3934, smoke=smoke, prereg=
                'research/glm5/docs/P6Y_ATT_SUPPLY_PREREG_v2.md',
                cells=res, verdict={k: dict(v1=v['verdict_v1'],
                                            v2=v['verdict_v2'])
                                    for k, v in res.items()})
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    print(f'VERDICTS: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert ATN_BLOCKS == (4, 8, 12) and PROFILE_BLOCKS[0] == 0
    assert SELF_GATE == 0.5 and INERT_GATE == 0.02
    assert CONTRIB_GATE == 0.03 and READ_HEADS == {13, 4, 8, 26, 5}
    rows, ents, l1n, gmap = p6c.build_rows(False)
    true_rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    assert len(true_rows) == 64
    assert all(isinstance(r['l1'], int) and 0 <= r['l1'] < len(l1n)
               for r in true_rows)
    assert '香蕉' in p6c.FEWSHOT and '沙发' in p6c.FEWSHOT
    # verdict rules
    pa = {'shares': {str(b): {'self': 0.6, 'cls': 0.1, 'qtpl': 0.1,
                              'fewent': 0.1, 'fewtpl': 0.1}
                     for b in ATN_BLOCKS}}
    assert verdict_v1(pa) == 'SELF-DOMINANT'
    pa2 = {'shares': {str(b): {'self': 0.2, 'cls': 0.1, 'qtpl': 0.1,
                               'fewent': 0.3, 'fewtpl': 0.3}
                      for b in ATN_BLOCKS}}
    assert verdict_v1(pa2) == 'FEWSHOT-DOMINANT'
    pa3 = {'shares': {str(b): {'self': 0.3, 'cls': 0.15, 'qtpl': 0.2,
                               'fewent': 0.2, 'fewtpl': 0.15}
                      for b in ATN_BLOCKS}}
    assert verdict_v1(pa3) == 'MIXED'
    supp_full = {4: 0.12, 8: 0.05, 12: 0.04}
    s1, _ = verdict_v2({4: 0.13, 8: 0.06, 12: 0.04}, supp_full)
    assert s1 == 'FEWSHOT-INERT'
    s2, _ = verdict_v2({4: 0.08, 8: 0.05, 12: 0.04}, supp_full)
    assert s2 == 'FEWSHOT-SUPP-SOURCE'
    s3, _ = verdict_v2({4: 0.16, 8: 0.05, 12: 0.04}, supp_full)
    assert s3 == 'FEWSHOT-RESTORE-SOURCE'
    s4, _ = verdict_v2({4: 0.135, 8: 0.06, 12: 0.065}, supp_full)
    assert s4 == 'PARTIAL'
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
