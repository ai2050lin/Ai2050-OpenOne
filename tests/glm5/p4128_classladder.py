# -*- coding: utf-8 -*-
"""P4128 非极性端点（实体类 cloze）整态阶梯复测.

镜像 P4124 全阶梯（lastpos/allpos/band/FULL_L39/FULL_val/placebo），
行为端点从语义极性换成实体类（动物 vs 水果 cloze gap）。
检验 STATE_CARRIES 行为内容的端点无关性。
门: G-C1 FULL_L39 恢复; G-C2 非降阶梯(勘误式); G-C3 机制验证; G-C4 placebo.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.dirname(__file__), ROOT + '/tests/gpt5']

import p4122_clozesteer as P122       # softmax / gap_of / forward_batch
import p4124_sufffull as P124         # _fwd_capture / _fwd_swap (批处理)
import perm_utils as PU

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result',
                   'p4128_classladder')
os.makedirs(RES, exist_ok=True)

SUF = ', and everyone could see it was a'
ANIMALS = [' dog', ' cat', ' horse', ' lion', ' tiger', ' rabbit',
           ' wolf', ' bear', ' deer', ' sheep', ' fox', ' goat']
FRUITS = [' apple', ' peach', ' grape', ' lemon', ' mango', ' berry',
          ' olive', ' plum', ' pear', ' cherry', ' banana', ' orange']

# 40 个独立场景地点短语 (每对一个, 不重复)
PLACES = [
    'in the old barn at the farm', 'in the sunny kitchen garden',
    'at the riverside market', 'in the village square',
    'by the wooden fence', 'near the orchard gate',
    'in the courtyard at noon', 'along the forest trail',
    "in the neighbor's yard", 'at the summer fair',
    'in the greenhouse corner', 'by the mill pond',
    'in the school garden', 'at the roadside stall',
    'in the mountain village', 'by the lakeside path',
    'in the community garden', 'at the harvest festival',
    'in the cottage garden', 'on the hillside farm',
    'in the botanical park', 'by the country inn',
    'in the temple garden', 'at the farmers market',
    'in the brewery yard', 'by the stone bridge',
    'in the monastery garden', 'at the cheese shop',
    'in the vineyard row', 'by the bakery door',
    'in the herbal garden', 'at the county fair',
    'in the nursery plot', 'by the orchard wall',
    'in the vegetable plot', 'at the dairy farm',
    'in the rose garden', 'by the fishing dock',
    'in the orchard shade', 'at the village well',
]
VERBS = ['the child spotted a small animal',
         'the visitor found a ripe fruit']

N_PERM = 4000
N_BOOT = 4000
SEED = 4128
BAND = (26, 34)
LAYERS = 40
SUF_LEN = 8
MID = 20


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_texts():
    """句序 = 场景×2 交错; fam: 0=animal_ctx(donor), 1=fruit_ctx(recipient)."""
    texts, fam = [], []
    for p in PLACES:
        texts.append(f'{p}, {VERBS[0]}' + SUF)   # animal 上下文
        fam.append(0)
        texts.append(f'{p}, {VERBS[1]}' + SUF)   # fruit 上下文
        fam.append(1)
    return texts, np.array(fam)


def twins(kind):
    """recipient(1) -> donor(0) 同场景映射 (或反向)."""
    n = len(PLACES)
    if kind == 'af':                 # fruit 行收 animal 供体
        return {2 * i + 1: 2 * i for i in range(n)}
    if kind == 'fa':                 # animal 行收 fruit 供体
        return {2 * i: 2 * i + 1 for i in range(n)}
    if kind == 'pp':                 # placebo: fruit 行收相邻 fruit 供体
        return {2 * i + 1: 2 * ((i + 1) % n) + 1 for i in range(n)}
    raise KeyError(kind)


def gap_of(P, ani_ids, fru_ids):
    return (P[:, ani_ids].sum(1) - P[:, fru_ids].sum(1))


def _build_batch_w(seqs, pad_id, device, fix_w):
    """固定宽度左 pad (消除 batch 宽度差 bf16 数值噪声). pos=逻辑位置."""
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


FIX_W = 40   # 所有前向统一宽度 (句长 <= 36, 预检断言)


def _fwd_capture(model, sents_chunk):
    """批前向 (固定宽度, 后缀恒在末 8 列), 采集全部层后缀 8 列态."""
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
            states.append(xb[ar][:, scols].float().cpu())   # fp32 态 (P4124 fp16 教训: 量化误差破坏 G-C3 精确门)
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    st = t.stack(states).permute(1, 0, 2, 3).numpy()
    return logits.cpu().numpy(), st


def _fwd_swap(model, sents_chunk, donor_states, swap_layers,
              pos_mode='all'):
    """批前向 (固定宽度), swap_layers (1-based) 层后整态替换末 8 列."""
    import torch as t
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = _build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    assert width - SUF_LEN >= 0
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
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy()


def run_selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'),
        trust_remote_code=True)
    texts, fam = build_texts()
    assert len(texts) == 80 and len(PLACES) == 40
    # trap-A1: 词表 decode 回读断言 (P4110 教训)
    for w in ANIMALS + FRUITS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'word {w!r} broken'
    # trap-A2: 后缀 token 化全句一致
    suf = tok.encode(SUF, add_special_tokens=False)
    assert len(suf) == SUF_LEN, len(suf)
    for t in texts:
        assert tok.encode(t, add_special_tokens=False)[-SUF_LEN:] == suf
        assert len(tok.encode(t, add_special_tokens=False)) <= FIX_W - SUF_LEN
    # trap-B: gap_of 合成概率断言
    P = np.zeros((3, 200)); P[:] = 1.0 / 200
    aid = np.array([5, 6]); fid = np.array([7, 8])
    P[:, aid] = 0.1; P[:, fid] = 0.02
    g = gap_of(P, aid, fid)
    assert np.allclose(g, np.full(3, 0.16)), g
    # trap-C: 配对映射双射性
    m = twins('af')
    assert len(set(m.values())) == 40 and all(m[2 * i + 1] == 2 * i
                                              for i in range(40))
    mpp = twins('pp')
    assert all(mpp[2 * i + 1] != 2 * i + 1 for i in range(40))
    log('selftest PASS (A1 vocab-decode, A2 suffix, B gap, C maps)')
    return True


def _offline_readout(model, fin_states):
    """donor L40 末位态 -> logits (逐位置 norm+lm_head, batch 无关).
    fin_states (n, W) 或 (n,8,W) 取末列."""
    import torch as t
    with t.no_grad():
        f = t.from_numpy(np.ascontiguousarray(fin_states[:, -1])).cuda()
        hn = model.decoder.norm(f.to(model.decoder.norm.weight.dtype))
        return model.model.lm_head(hn).float().cpu().numpy()


def run_smoke():
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    sub = [0, 1, 2, 3]                       # 2 对: animal, fruit ×2
    model = Engine()
    lg_base, _ = _fwd_capture(model, [texts[i] for i in sub])   # 同固定宽度
    aid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in ANIMALS])
    fid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in FRUITS])
    base_P = P122.softmax(lg_base)
    base_gap = gap_of(base_P, aid, fid)
    log(f'smoke base gaps: {base_gap.round(4).tolist()}')
    assert base_gap[0] > base_gap[1], 'animal ctx must raise animal gap'
    m = twins('af')
    _, ds = _fwd_capture(model, [texts[0]])
    lg_val = _fwd_swap(model, [texts[1]], ds,
                       set(range(1, LAYERS + 1)), 'all')
    # G-C3 正确口径: FULL_val fin = donor L40 末位态 (逐位置 norm+lm_head,
    # 与 batch 组成无关) -> 与 donor 态离线读出位级同源
    lg_off = _offline_readout(model, ds[:, -1])
    dev = float(np.abs(lg_val[0] - lg_off[0]).max())
    log(f'FULL_val vs offline-readout(donor): max|dlogit| = {dev:.6f}')
    lg_39 = _fwd_swap(model, [texts[1]], ds,
                      set(range(1, LAYERS)), 'all')
    d39 = gap_of(P122.softmax(lg_39), aid, fid)[0] - base_gap[1]
    log(f'FULL_L39 dGap = {d39:+.4f}')
    assert dev < 1e-3, 'machinery must reproduce donor'
    assert d39 > 0, 'intervention must move gap'
    log('smoke PASS')
    return True


def run_main():
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    n = len(texts)
    model = Engine()
    ani_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in ANIMALS])
    fru_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in FRUITS])

    log('baseline begin (固定宽度 _fwd_capture 口径, logits 同源)')
    base_logits = np.zeros((n, model.model.lm_head.out_features),
                           dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        lg, _ = _fwd_capture(model, texts[s:s + 16])
        base_logits[s:s + 16] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = gap_of(base_P, ani_ids, fru_ids)
    ani_rows = np.where(fam == 0)[0]
    fru_rows = np.where(fam == 1)[0]
    nat_gap = float(base_gap[ani_rows].mean() - base_gap[fru_rows].mean())
    log(f'natural gap = {nat_gap:.4f} (ani {base_gap[ani_rows].mean():.4f} '
        f'/ fru {base_gap[fru_rows].mean():.4f})')

    dmap_af = twins('af')
    dmap_pp = twins('pp')
    band = list(range(BAND[0], BAND[1] + 1))
    conds = [
        ('allpos_L20', 'af', set([MID]), 'all'),
        ('allpos_L25', 'af', set([25]), 'all'),
        ('allpos_L30', 'af', set([30]), 'all'),
        ('lastpos_L25', 'af', set([25]), 'last'),
        ('allpos_band', 'af', set(band), 'all'),
        ('lastpos_allL', 'af', set(range(1, LAYERS + 1)), 'last'),
        ('FULL_L39', 'af', set(range(1, LAYERS)), 'all'),
        ('FULL_val', 'af', set(range(1, LAYERS + 1)), 'all'),
        ('FULL_pp', 'pp', set(range(1, LAYERS)), 'all'),
    ]
    rows_of = {'af': fru_rows, 'pp': fru_rows}
    dmaps = {'af': dmap_af, 'pp': dmap_pp}

    dcache = {}

    def donors_batch(dmap, rows):
        need = sorted({int(dmap[r]) for r in rows
                       if int(dmap[r]) not in dcache})
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, st = P124._fwd_capture(model, [texts[d] for d in ch])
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
            lg = P124._fwd_swap(model, [texts[r] for r in rr], dst,
                                layers, pos_mode)
            q = P122.softmax(lg)
            for k2, r in enumerate(rr):
                g_v[r] = gap_of(q[k2:k2 + 1], ani_ids, fru_ids)[0]
                pc = np.clip(base_P[r], 1e-12, None)
                kl_v[r] = float((pc * np.log(
                    pc / np.clip(q[k2], 1e-12, None))).sum())
        gap_res[name] = g_v
        kl_res[name] = kl_v
        log(f'cond {k + 1}/{len(conds)} {name}: '
            f'dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'KL med={np.median(kl_v[rows]):.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    # G-C3 机制验证: FULL_val fin = donor L40 态 -> 与 donor 态离线读出
    # 位级同源 (逐位置 norm+lm_head, batch 组成无关).
    # 另登记 baseline(batch 组成) bf16 噪声界.
    gap_off = np.zeros(n)
    for s in range(0, len(fru_rows), 16):
        rr = fru_rows[s:s + 16]
        dst = donors_batch(dmap_af, rr)
        lg_off = _offline_readout(model, dst[:, -1])
        q_off = P122.softmax(lg_off)
        for k2, r in enumerate(rr):
            gap_off[r] = gap_of(q_off[k2:k2 + 1], ani_ids, fru_ids)[0]
    diffs = [abs(gap_res['FULL_val'][r] - gap_off[r]) for r in fru_rows]
    med_dev = float(np.median(diffs))
    g_c3 = bool(med_dev < 1e-6)
    noise_dev = [abs(base_gap[r] - gap_off[r]) for r in fru_rows]
    med_noise = float(np.median(noise_dev))
    log(f'G-C3 machinery: med|FULL_val-offline(donor)|={med_dev:.6f} '
        f'pass={g_c3}; batch-noise med|base-offline|={med_noise:.4f} '
        f'(登记为引擎精度界, 非机制误差)')

    # 恢复率阶梯 (fruit 行, donor=animal)
    def rec(name):
        d = (gap_res[name] - base_gap)[fru_rows]
        return float(d.mean() / nat_gap), d

    ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_L30',
              'allpos_band', 'lastpos_allL', 'FULL_L39']
    recs, deltas = {}, {}
    for nm in ladder:
        recs[nm], deltas[nm] = rec(nm)
        log(f'rec[{nm}] = {recs[nm]:+.4f}')

    # G-C1: FULL_L39 恢复门
    d7 = deltas['FULL_L39']
    p_c1 = PU.signflip_perm_p(d7, n_perm=N_PERM, seed=SEED, tail='upper')
    g_c1 = bool(recs['FULL_L39'] >= 0.50 and p_c1 < 0.01)
    log(f'G-C1: rec(FULL_L39)={recs["FULL_L39"]:.4f} p={p_c1:.4f} '
        f'pass={g_c1}')

    # G-C2: 非降阶梯 (P4124 勘误式, 天花板容差)
    g_c2 = bool(recs['allpos_L20'] - 0.02 <= recs['allpos_L25'] and
                recs['allpos_L25'] - 0.02 <= recs['allpos_band'] and
                recs['allpos_band'] <= recs['FULL_L39'] + 0.05)
    log(f'G-C2 ladder nondecreasing: pass={g_c2}')

    # G-C4: placebo (fruit 行收相邻 fruit 供体)
    d9 = (gap_res['FULL_pp'] - base_gap)[fru_rows]
    p_c4 = PU.signflip_perm_p(d9, n_perm=N_PERM, seed=SEED + 1,
                              two_sided=True)
    g_c4 = bool(p_c4 >= 0.05 and
                abs(d9.mean()) < 0.5 * abs(d7.mean()))
    log(f'G-C4 placebo FULL_pp: dGap={d9.mean():+.4f} p={p_c4:.4f} '
        f'treat={abs(d7.mean()):.4f} pass={g_c4}')

    lo, hi, _ = PU.bootstrap_ci(d7, n_boot=N_BOOT, seed=SEED + 2)
    log(f'rec(FULL_L39) 95% CI = [{lo / nat_gap:.4f}, {hi / nat_gap:.4f}]')

    verdict = ('SUFFICIENCY_FULL_CLOSED' if (g_c1 and g_c3) and g_c2 else
               'LADDER_PARTIAL' if g_c1 and g_c3 else
               'STATE_NOT_CARRY_CLASS' if g_c3 else 'MACHINERY_FAIL')
    log(f'VERDICT: {verdict}')

    rep = {
        'phase': 4128,
        'nat_gap': nat_gap,
        'base_gap_ani_mean': float(base_gap[ani_rows].mean()),
        'base_gap_fru_mean': float(base_gap[fru_rows].mean()),
        'recs': recs,
        'gates': {'G-C1': g_c1, 'G-C2': g_c2, 'G-C3': g_c3, 'G-C4': g_c4},
        'p_full': float(p_c1), 'p_placebo': float(p_c4),
        'rec_full_ci': [float(lo / nat_gap), float(hi / nat_gap)],
        'med_dev_full_val': med_dev,
        'verdict': verdict,
        'per_sentence': {
            'base_gap': base_gap.tolist(),
            **{nm: (gap_res[nm]).tolist() for nm in gap_res},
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
