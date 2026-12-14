# -*- coding: utf-8 -*-
"""P4130 P4124 全阶梯跨模型补测 (glm4-9b).

P4125 只测了 glm 单点 lastpos_L25; 本 phase 补齐全阶梯
(lastpos/allpos L20-L30/band/FULL_L39/FULL_val/placebo) + 四门,
检验 SUFFICIENCY_FULL 阶梯的跨模型形态.
管线: P4128 固定宽度 fp32 供体态 + 离线读出 G-D3 口径 (batch 组成
bf16 敏感性教训, PREREG 预注册).
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.dirname(__file__), ROOT + '/tests/gpt5']

import p4122_clozesteer as P122
import perm_utils as PU

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result',
                   'p4130_glm_ladder')
os.makedirs(RES, exist_ok=True)

SUF_LEN = 6
LAYERS = 40
FIX_W = 24
BAND = (26, 34)
N_PERM = 4000
N_BOOT = 4000
SEED = 4130


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _build_batch_w(seqs, pad_id, device, fix_w):
    import torch as t
    n = len(seqs)
    width = max(fix_w, ((max(len(s) for s in seqs) + 7) // 8) * 8)
    ids = t.full((n, width), pad_id, dtype=t.long, device=device)
    vb = t.zeros((n, width), dtype=t.bool, device=device)
    for i, s in enumerate(seqs):
        ids[i, -len(s):] = t.tensor(s, device=device)
        vb[i, -len(s):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device=device).tril()
    return ids, vb, pos, mask, width


def _fwd_capture(model, sents_chunk):
    import torch as t
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    assert max(len(s) for s in ids_list) <= FIX_W - SUF_LEN
    ids, vb, pos, mask, width = _build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    scols = [width - SUF_LEN + j for j in range(SUF_LEN)]
    ar = t.arange(nn, device='cuda')
    states = []
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                ao = layer.self_attn.o_proj(z)
                pp = xb + ao
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                mo = layer.mlp.down_proj(hh)
                xb = pp + mo
            states.append(xb[ar][:, scols].float().cpu())
        fin = xb[:, lp].float()
        logits = model.logits(fin.to(model.decoder.norm.weight.dtype))
    st = t.stack(states).permute(1, 0, 2, 3).numpy()
    return logits.float().cpu().numpy(), st


def _fwd_swap(model, sents_chunk, donor_states, swap_layers,
              pos_mode='all'):
    import torch as t
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = _build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    ds = t.from_numpy(np.ascontiguousarray(donor_states)).cuda()
    ar = t.arange(nn, device='cuda')
    lp_t = t.full((nn,), lp, device='cuda')
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                ao = layer.self_attn.o_proj(z)
                pp = xb + ao
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                mo = layer.mlp.down_proj(hh)
                xb = pp + mo
            if b + 1 in swap_layers:
                src = ds[:, b].to(xb.dtype)
                if pos_mode == 'all':
                    xb[:, width - SUF_LEN:] = src
                else:
                    xb[ar, lp_t] = src[:, -1]
        fin = xb[:, lp].float()
        logits = model.logits(fin.to(model.decoder.norm.weight.dtype))
    return logits.float().cpu().numpy()


def _offline_readout(model, fin_states):
    import torch as t
    with t.no_grad():
        f = t.from_numpy(np.ascontiguousarray(fin_states[:, -1])).cuda()
        return model.logits(
            f.to(model.decoder.norm.weight.dtype)).float().cpu().numpy()


def twins():
    """P122 材料 80 句: neg 行(odd) 收 pos 行(even); placebo 相邻 pos."""
    return ({2 * i + 1: 2 * i for i in range(40)},
            {2 * i + 1: 2 * ((i + 1) % 40) + 1 for i in range(40)})


def run_selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
        trust_remote_code=True)
    texts, fam = P122.build_texts()
    suf = tok.encode(P122.SUFFIX, add_special_tokens=False)
    assert len(suf) == SUF_LEN, len(suf)
    for w in P122.POS_WORDS + P122.NEG_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'{w!r} broken'
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        assert ids[-SUF_LEN:] == suf
        assert len(ids) <= FIX_W - SUF_LEN
    dmap, dpp = twins()
    assert all(dmap[2 * i + 1] == 2 * i for i in range(40))
    assert all(dpp[2 * i + 1] != 2 * i + 1 for i in range(40))
    log('selftest PASS (glm vocab roundtrip, suffix, length, maps)')
    return True


def run_smoke():
    from kv_bf_glm9 import Engine
    texts, fam = P122.build_texts()
    model = Engine()
    lg_base, _ = _fwd_capture(model, texts[0:4])
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.NEG_WORDS])
    base_P = P122.softmax(lg_base)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    log(f'smoke base gaps: {base_gap.round(4).tolist()}')
    assert base_gap[0] > base_gap[1], 'pos ctx must raise pos gap'
    dmap, _ = twins()
    _, ds = _fwd_capture(model, [texts[0]])
    lg_val = _fwd_swap(model, [texts[1]], ds, set(range(1, LAYERS + 1)),
                       'all')
    lg_off = _offline_readout(model, ds[:, -1])
    dev = float(np.abs(lg_val[0] - lg_off[0]).max())
    log(f'FULL_val vs offline-readout(donor): max|dlogit| = {dev:.6f}')
    lg_39 = _fwd_swap(model, [texts[1]], ds, set(range(1, LAYERS)), 'all')
    d39 = P122.gap_of(P122.softmax(lg_39), pos_ids,
                      neg_ids)[0] - base_gap[1]
    log(f'FULL_L39 dGap = {d39:+.4f}')
    assert dev < 1e-6, 'machinery must be bit-exact vs offline readout'
    assert d39 > 0, 'intervention must move gap'
    log('smoke PASS')
    return True


def run_main():
    from kv_bf_glm9 import Engine
    texts, fam = P122.build_texts()
    n = len(texts)
    model = Engine()
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.NEG_WORDS])
    log('baseline begin (固定宽度 _fwd_capture 口径)')
    base_chunks = []
    t0 = time.time()
    for s in range(0, n, 16):
        lg, _ = _fwd_capture(model, texts[s:s + 16])
        base_chunks.append(lg)
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_logits = np.vstack(base_chunks)
    base_P = P122.softmax(base_logits)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    neg_rows = np.where(fam == 1)[0]
    nat_gap = float(base_gap[fam == 0].mean() - base_gap[fam == 1].mean())
    log(f'natural gap = {nat_gap:.4f} (pos {base_gap[fam == 0].mean():.4f}'
        f' / neg {base_gap[fam == 1].mean():.4f})')

    dmap, dpp = twins()
    band = list(range(BAND[0], BAND[1] + 1))
    conds = [
        ('allpos_L20', 'np', set([20]), 'all'),
        ('allpos_L25', 'np', set([25]), 'all'),
        ('allpos_L30', 'np', set([30]), 'all'),
        ('lastpos_L25', 'np', set([25]), 'last'),
        ('allpos_band', 'np', set(band), 'all'),
        ('lastpos_allL', 'np', set(range(1, LAYERS + 1)), 'last'),
        ('FULL_L39', 'np', set(range(1, LAYERS)), 'all'),
        ('FULL_val', 'np', set(range(1, LAYERS + 1)), 'all'),
        ('FULL_pp', 'pp', set(range(1, LAYERS)), 'all'),
    ]
    dmaps = {'np': dmap, 'pp': dpp}
    rows_of = {'np': neg_rows, 'pp': neg_rows}
    dcache = {}

    def donors_batch(dmap, rows):
        need = sorted({int(dmap[r]) for r in rows
                       if int(dmap[r]) not in dcache})
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, st = _fwd_capture(model, [texts[d] for d in ch])
            for k, d in enumerate(ch):
                dcache[d] = st[k]
        return np.stack([dcache[int(dmap[r])] for r in rows])

    gap_res, kl_res = {}, {}
    t1 = time.time()
    for k, (name, kind, layers, pos_mode) in enumerate(conds):
        rows = rows_of[kind]
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        for s in range(0, len(rows), 16):
            rr = rows[s:s + 16]
            dst = donors_batch(dmaps[kind], rr)
            lg = _fwd_swap(model, [texts[r] for r in rr], dst,
                           layers, pos_mode)
            q = P122.softmax(lg)
            for k2, r in enumerate(rr):
                g_v[r] = P122.gap_of(q[k2:k2 + 1], pos_ids, neg_ids)[0]
                pc = np.clip(base_P[r], 1e-12, None)
                kl_v[r] = float((pc * np.log(
                    pc / np.clip(q[k2], 1e-12, None))).sum())
        gap_res[name] = g_v
        kl_res[name] = kl_v
        log(f'cond {k + 1}/{len(conds)} {name}: '
            f'dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'KL med={np.median(kl_v[rows]):.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    # G-D3 机制验证: FULL_val vs donor 态离线读出 (位级同源)
    gap_off = np.zeros(n)
    for s in range(0, len(neg_rows), 16):
        rr = neg_rows[s:s + 16]
        dst = donors_batch(dmap, rr)
        lg_off = _offline_readout(model, dst[:, -1])
        gap_off[rr] = P122.gap_of(P122.softmax(lg_off), pos_ids, neg_ids)
    diffs = [abs(gap_res['FULL_val'][r] - gap_off[r]) for r in neg_rows]
    med_dev = float(np.median(diffs))
    g_d3 = bool(med_dev < 1e-6)
    log(f'G-D3 machinery: med|FULL_val-offline(donor)|={med_dev:.6f} '
        f'pass={g_d3}')

    def rec(name):
        d = (gap_res[name] - base_gap)[neg_rows]
        return float(d.mean() / nat_gap), d

    ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_L30',
              'allpos_band', 'lastpos_allL', 'FULL_L39']
    recs, deltas = {}, {}
    for nm in ladder:
        recs[nm], deltas[nm] = rec(nm)
        log(f'rec[{nm}] = {recs[nm]:+.4f}')

    d7 = deltas['FULL_L39']
    p_d1 = PU.signflip_perm_p(d7, n_perm=N_PERM, seed=SEED, tail='upper')
    g_d1 = bool(recs['FULL_L39'] >= 0.50 and p_d1 < 0.01)
    log(f'G-D1: rec(FULL_L39)={recs["FULL_L39"]:.4f} p={p_d1:.4f} '
        f'pass={g_d1}')

    g_d2 = bool(recs['allpos_L20'] - 0.02 <= recs['allpos_L25'] and
                recs['allpos_L25'] - 0.02 <= recs['allpos_band'] and
                recs['allpos_band'] <= recs['FULL_L39'] + 0.05)
    log(f'G-D2 ladder nondecreasing: pass={g_d2}')

    d9 = (gap_res['FULL_pp'] - base_gap)[neg_rows]
    p_d4 = PU.signflip_perm_p(d9, n_perm=N_PERM, seed=SEED + 1,
                              two_sided=True)
    g_d4 = bool(p_d4 >= 0.05 and
                abs(d9.mean()) < 0.5 * abs(d7.mean()))
    log(f'G-D4 placebo FULL_pp: dGap={d9.mean():+.4f} p={p_d4:.4f} '
        f'pass={g_d4}')

    lo, hi, _ = PU.bootstrap_ci(d7, n_boot=N_BOOT, seed=SEED + 2)
    log(f'rec(FULL_L39) 95% CI = [{lo / nat_gap:.4f}, {hi / nat_gap:.4f}]')

    verdict = ('SUFFICIENCY_FULL_CLOSED' if (g_d1 and g_d3) and g_d2 else
               'LADDER_PARTIAL' if g_d1 and g_d3 else
               'STATE_NOT_CARRY_POLARITY' if g_d3 else 'MACHINERY_FAIL')
    log(f'VERDICT: {verdict}')

    rep = {
        'phase': 4130, 'model': 'glm4-9b',
        'nat_gap': nat_gap,
        'recs': recs,
        'gates': {'G-D1': g_d1, 'G-D2': g_d2, 'G-D3': g_d3, 'G-D4': g_d4},
        'p_full': float(p_d1), 'p_placebo': float(p_d4),
        'rec_full_ci': [float(lo / nat_gap), float(hi / nat_gap)],
        'med_dev_full_val': med_dev,
        'verdict': verdict,
        'per_sentence': {
            'base_gap': base_gap.tolist(),
            **{nm: gap_res[nm].tolist() for nm in gap_res},
        },
        'fam': fam.tolist(),
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('report saved')


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[stage]()
