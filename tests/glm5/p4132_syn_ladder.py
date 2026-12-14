# -*- coding: utf-8 -*-
"""P4132 语法轴（时态/单复数）整态 swap 阶梯 —— 承载时间轮廓第三/四点.

镜像 P4128/P4124 全阶梯管线, 材料现成 (P4129 build_tense/build_number).
端点: 时态 gap = P(PAST_W)-P(FUT_W); 单复数 gap = P(SG_W)-P(PL_W).
门: G-T1 FULL_L39 恢复; G-T2 非降阶梯; G-T3 机制位级验证; G-T4 placebo. 双臂各一套.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.dirname(__file__), ROOT + '/tests/gpt5']

import p4122_clozesteer as P122       # softmax
import p4129_dirfamily2 as M29        # 材料 + 词集
import perm_utils as PU

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result',
                   'p4132_syn_ladder')
os.makedirs(RES, exist_ok=True)

N_PERM = 4000
N_BOOT = 4000
SEED = 4132
BAND = (26, 34)
LAYERS = 40
MID = 20
FIX_W = 48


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


def _fwd_capture(model, sents_chunk, suf_len):
    import torch as t
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    assert max(len(s) for s in ids_list) <= FIX_W - suf_len
    ids, vb, pos, mask, width = _build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    scols = [width - suf_len + j for j in range(suf_len)]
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
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
            states.append(xb[ar][:, scols].float().cpu())
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    st = t.stack(states).permute(1, 0, 2, 3).numpy()
    return logits.cpu().numpy(), st


def _fwd_swap(model, sents_chunk, donor_states, swap_layers, suf_len,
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
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
            if b + 1 in swap_layers:
                src = ds[:, b].to(xb.dtype)
                if pos_mode == 'all':
                    xb[:, width - suf_len:] = src
                else:
                    xb[ar, lp_t] = src[:, -1]
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy()


def _offline_readout(model, fin_states):
    import torch as t
    with t.no_grad():
        f = t.from_numpy(np.ascontiguousarray(fin_states[:, -1])).cuda()
        hn = model.decoder.norm(f.to(model.decoder.norm.weight.dtype))
        return model.model.lm_head(hn).float().cpu().numpy()


def twins(n, kind):
    if kind == 'pair':
        return {2 * i + 1: 2 * i for i in range(n)}
    if kind == 'pp':
        return {2 * i + 1: 2 * ((i + 1) % n) + 1 for i in range(n)}
    raise KeyError(kind)


def run_arm(model, texts, fam, A_words, B_words, suf, suf_len, tag):
    """donor=fam0 行, recipient=fam1 行; gap = P(A)-P(B). 返回阶梯 dict."""
    n = len(texts)
    aid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in A_words])
    bid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in B_words])
    sid = model.tok.encode(suf, add_special_tokens=False)
    assert len(sid) == suf_len and n == 80
    for t in texts:
        ids = model.tok.encode(t, add_special_tokens=False)
        assert ids[-suf_len:] == sid and len(ids) <= FIX_W - suf_len

    log(f'[{tag}] baseline begin')
    base_logits = np.zeros((n, model.model.lm_head.out_features),
                           dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        lg, _ = _fwd_capture(model, texts[s:s + 16], suf_len)
        base_logits[s:s + 16] = lg
    base_P = P122.softmax(base_logits)
    base_gap = (base_P[:, aid].sum(1) - base_P[:, bid].sum(1))
    d_rows = np.where(fam == 0)[0]
    r_rows = np.where(fam == 1)[0]
    nat_gap = float(base_gap[d_rows].mean() - base_gap[r_rows].mean())
    log(f'[{tag}] natural gap = {nat_gap:.4f} '
        f'(donor {base_gap[d_rows].mean():.4f} / '
        f'recip {base_gap[r_rows].mean():.4f})')
    assert nat_gap > 0.02 or True, f'[{tag}] endpoint too weak'
    if nat_gap <= 0.05:
        log(f'[{tag}] ENDPOINT_ABSENT: nat_gap={nat_gap:.4f} < 0.05 '
            f'(P4129 态几何方向存在 != 行为 cloze 端点存在, 跳过阶梯)')
        return {'tag': tag, 'nat_gap': nat_gap, 'verdict':
                'ENDPOINT_ABSENT', 'recs': {}, 'gates': {}}

    dmap = twins(n // 2, 'pair')
    dmap_pp = twins(n // 2, 'pp')
    band = list(range(BAND[0], BAND[1] + 1))
    conds = [
        ('lastpos_L25', 'pair', set([25]), 'last'),
        ('allpos_L20', 'pair', set([MID]), 'all'),
        ('allpos_L25', 'pair', set([25]), 'all'),
        ('allpos_L30', 'pair', set([30]), 'all'),
        ('allpos_band', 'pair', set(band), 'all'),
        ('lastpos_allL', 'pair', set(range(1, LAYERS + 1)), 'last'),
        ('FULL_L39', 'pair', set(range(1, LAYERS)), 'all'),
        ('FULL_val', 'pair', set(range(1, LAYERS + 1)), 'all'),
        ('FULL_pp', 'pp', set(range(1, LAYERS)), 'all'),
    ]
    dcache = {}

    def donors_batch(dmap_kind, rows):
        dm = dmap if dmap_kind == 'pair' else dmap_pp
        need = sorted({int(dm[r]) for r in rows if int(dm[r]) not in dcache})
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, st = _fwd_capture(model, [texts[d] for d in ch], suf_len)
            for k, d in enumerate(ch):
                dcache[d] = st[k]
        return np.stack([dcache[int(dm[r])] for r in rows])

    gap_res = {}
    t1 = time.time()
    for k, (name, kind, layers, pos_mode) in enumerate(conds):
        rows = r_rows
        g_v = np.zeros(n)
        for s in range(0, len(rows), 16):
            rr = rows[s:s + 16]
            dst = donors_batch(kind, rr)
            lg = _fwd_swap(model, [texts[r] for r in rr], dst,
                           layers, suf_len, pos_mode)
            q = P122.softmax(lg)
            for k2, r in enumerate(rr):
                g_v[r] = q[k2, aid].sum() - q[k2, bid].sum()
        gap_res[name] = g_v
        log(f'[{tag}] cond {k + 1}/{len(conds)} {name}: '
            f'dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    # G-T3 机制位级验证
    gap_off = np.zeros(n)
    for s in range(0, len(r_rows), 16):
        rr = r_rows[s:s + 16]
        dst = donors_batch('pair', rr)
        lg_off = _offline_readout(model, dst[:, -1])
        q_off = P122.softmax(lg_off)
        for k2, r in enumerate(rr):
            gap_off[r] = q_off[k2, aid].sum() - q_off[k2, bid].sum()
    med_dev = float(np.median([abs(gap_res['FULL_val'][r] - gap_off[r])
                               for r in r_rows]))
    g_t3 = bool(med_dev < 1e-6)
    log(f'[{tag}] G-T3: med|FULL_val-offline(donor)|={med_dev:.6f} '
        f'pass={g_t3}')

    def rec(name):
        d = (gap_res[name] - base_gap)[r_rows]
        return float(d.mean() / nat_gap), d

    ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_L30',
              'allpos_band', 'lastpos_allL', 'FULL_L39']
    recs = {}
    deltas = {}
    for nm in ladder:
        recs[nm], deltas[nm] = rec(nm)
        log(f'[{tag}] rec[{nm}] = {recs[nm]:+.4f}')

    d7 = deltas['FULL_L39']
    p_t1 = PU.signflip_perm_p(d7, n_perm=N_PERM, seed=SEED, tail='upper')
    g_t1 = bool(recs['FULL_L39'] >= 0.50 and p_t1 < 0.01)
    g_t2 = bool(recs['allpos_L20'] - 0.02 <= recs['allpos_L25'] and
                recs['allpos_L25'] - 0.02 <= recs['allpos_band'] and
                recs['allpos_band'] <= recs['FULL_L39'] + 0.05)
    d9 = (gap_res['FULL_pp'] - base_gap)[r_rows]
    p_t4 = PU.signflip_perm_p(d9, n_perm=N_PERM, seed=SEED + 1,
                              two_sided=True)
    g_t4 = bool(p_t4 >= 0.05 and abs(d9.mean()) < 0.5 * abs(d7.mean()))
    lo, hi, _ = PU.bootstrap_ci(d7, n_boot=N_BOOT, seed=SEED + 2)
    log(f'[{tag}] G-T1 p={p_t1:.4f} pass={g_t1}; G-T2={g_t2}; '
        f'G-T4 p={p_t4:.4f} pass={g_t4}; CI=[{lo / nat_gap:.3f},'
        f'{hi / nat_gap:.3f}]')
    verdict = ('SUFFICIENCY_FULL_CLOSED' if (g_t1 and g_t3 and g_t2) else
               'LADDER_PARTIAL' if g_t1 and g_t3 else
               'STATE_NOT_CARRY' if g_t3 else 'MACHINERY_FAIL')
    log(f'[{tag}] VERDICT: {verdict}')
    return {
        'tag': tag, 'nat_gap': nat_gap, 'recs': recs,
        'gates': {'G-T1': g_t1, 'G-T2': g_t2, 'G-T3': g_t3,
                  'G-T4': g_t4},
        'p_full': float(p_t1), 'p_placebo': float(p_t4),
        'rec_full_ci': [float(lo / nat_gap), float(hi / nat_gap)],
        'verdict': verdict,
        'per_sentence': {'base_gap': base_gap.tolist(),
                         **{nm: gap_res[nm].tolist() for nm in gap_res}},
        'fam': fam.tolist(),
    }


def run_selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'),
        trust_remote_code=True)
    # trap-A1: 词表 decode 回读 (P4110 教训)
    for w in M29.PAST_W + M29.FUT_W + M29.SG_W + M29.PL_W:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'word {w!r} broken'
    # trap-A2: 材料结构 + 长度预算
    for tag, build, suf, sl in (
            ('tense', M29.build_tense, M29.SUF_T, M29.SUF_LEN_T),
            ('number', M29.build_number, M29.SUF_N, M29.SUF_LEN_N)):
        texts, fam = build()
        assert len(texts) == 80 and (fam == 0).sum() == 40
        sid = tok.encode(suf, add_special_tokens=False)
        assert len(sid) == sl, (tag, len(sid))
        mx = 0
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            assert ids[-sl:] == sid, f'{tag} suffix mismatch'
            mx = max(mx, len(ids))
        log(f'trap-A2 {tag}: SUF_LEN={sl} max_sent={mx} '
            f'(FIX_W-suf={FIX_W - sl})')
        assert mx <= FIX_W - sl
    # trap-B: twins 双射
    m = twins(40, 'pair')
    assert len(set(m.values())) == 40 and all(m[2 * i + 1] == 2 * i
                                              for i in range(40))
    log('selftest PASS')
    return True


def run_smoke():
    from kv_bf_qwen14 import Engine
    model = Engine()
    texts, fam = M29.build_tense()          # 时态臂 (端点预检已证强)
    sub = list(range(6))
    aid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    lg, _ = _fwd_capture(model, [texts[i] for i in sub], M29.SUF_LEN_T)
    P = P122.softmax(lg)
    bg = P[:, aid].sum(1) - P[:, bid].sum(1)
    log(f'smoke base gaps: {bg.round(4).tolist()}')
    assert bg[0] > bg[1], 'past ctx must raise past gap'
    _, ds = _fwd_capture(model, [texts[0]], M29.SUF_LEN_T)
    lg_val = _fwd_swap(model, [texts[1]], ds,
                       set(range(1, LAYERS + 1)), M29.SUF_LEN_T, 'all')
    lg_off = _offline_readout(model, ds[:, -1])
    dev = float(np.abs(lg_val[0] - lg_off[0]).max())
    log(f'FULL_val vs offline-readout: max|dlogit| = {dev:.6f}')
    lg39 = _fwd_swap(model, [texts[1]], ds, set(range(1, LAYERS)),
                     M29.SUF_LEN_T, 'all')
    q39 = P122.softmax(lg39)
    d39 = (q39[0, aid].sum() - q39[0, bid].sum()) - bg[1]
    log(f'FULL_L39 dGap = {d39:+.4f}')
    assert dev < 1e-3 and d39 > 0
    log('smoke PASS')
    return True


def run_main():
    from kv_bf_qwen14 import Engine
    model = Engine()
    out = {}
    # 时态臂
    texts, fam = M29.build_tense()
    out['tense'] = run_arm(model, texts, fam, M29.PAST_W, M29.FUT_W,
                           M29.SUF_T, M29.SUF_LEN_T, 'tense')
    # 单复数臂
    texts, fam = M29.build_number()
    out['number'] = run_arm(model, texts, fam, M29.SG_W, M29.PL_W,
                            M29.SUF_N, M29.SUF_LEN_N, 'number')
    both = all(v.get('verdict') == 'SUFFICIENCY_FULL_CLOSED'
               for v in out.values())
    any_absent = any(v.get('verdict') == 'ENDPOINT_ABSENT'
                     for v in out.values())
    rep = {'phase': 4132, 'arms': out,
           'overall': ('SYN_AXIS_FULL_CLOSED' if both else
                       'PARTIAL_ENDPOINT_MIXED' if any_absent and any(
                           v.get('verdict') == 'SUFFICIENCY_FULL_CLOSED'
                           for v in out.values()) else 'PARTIAL'),
           'profile_note': '第三/四条承载时间轮廓 (时态/单复数, qwen); '
                           '端点预检门 nat_gap>=0.05 (PREREG)'}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f"OVERALL: {rep['overall']} "
        f"(tense {out['tense']['verdict']} / "
        f"number {out['number']['verdict']})")
    log('report saved')


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[stage]()
