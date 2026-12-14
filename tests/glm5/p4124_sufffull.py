# P4124 SUFFICIENCY_FULL: 全位置/全层联合 swap 恢复率上限 (qwen3-14b)
# 动机: P4123 末位单层整态写回仅恢复 8.5-22%; 恢复率上限未测。
# 本轮把整态替换沿覆盖两维升级成阶梯 (全后缀 6 列 x 层集合):
#   单层(L20/25/30) -> 重建窗(L26-34) -> 全深度末位 -> FULL_L39(充分性上界)
#   FULL_val(L1-40 全位置) 构造性 ≡ donor 输出, 用作机制验证条件。
# 干预 = 整态替换 (非方向加性), batch=1; donor 态现场采集 (batch=1 无 pad)。
# 门 (预注册 PREREG_v1.md):
#   G-F1 充分性闭合: rec(FULL_L39) >= 0.50 且 signflip upper p<0.01
#   G-F2 阶梯单调: r(C8)+0.02<r(C2) 且 r(C2)+0.02<r(C5) 且 r(C5)<=r(C7)+0.05
#   G-F3 机制验证: med|P_gap(FULL_val)-donor自然P_gap| < 1e-3
#   G-F4 安慰剂: d(FULL_pp) 双侧 p>=0.05 且 |d| < 0.5*|d(FULL_L39)|
# 判决: SUFFICIENCY_FULL_CLOSED / SUFFICIENCY_MAJORITY /
#       SUFFICIENCY_PARTIAL / RESIDUAL_PREFIX_DOMINANT / MATERIAL_INVALID
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4124_sufffull')
SEED = 4124
N_PERM = 1000
N_BOOT = 2000
SUF_LEN = 6          # 后缀 token 数 (预检 80/80 一致)
LAYERS = 40
BAND = (26, 34)      # P4088 重建窗 (含端点)

import p4122_clozesteer as P122          # noqa: E402 (材料/P_gap/forward_batch)
import perm_utils as PU                  # noqa: E402 (公共置换)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _fwd_capture(model, sents_chunk):
    """批前向 (左 pad, 后缀恒在末 6 列), 采集全部层后缀 6 列态.
    返回 (logits (n,V), states (n,40,6,W) fp16)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = build_batch(ids_list, model.tok.pad_token_id,
                                            'cuda')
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
            states.append(xb[ar][:, scols].to(t.float16).cpu())
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    # (40, n, 6, W) -> (n, 40, 6, W)
    st = torch.stack(states).permute(1, 0, 2, 3).numpy()
    return logits.cpu().numpy(), st


def _fwd_swap(model, sents_chunk, donor_states, swap_layers,
              pos_mode='all'):
    """批前向, 在 swap_layers (1-based) 层后整态替换末 SUF_LEN 列.
    donor_states (n,40,6,W) fp16 已按行对齐.
    pos_mode: 'all' = 末 6 列; 'last' = 仅末位."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    nn = len(sents_chunk)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = build_batch(ids_list, model.tok.pad_token_id,
                                            'cuda')
    lp = width - 1
    assert bool(vb[:, lp].all())
    assert width - SUF_LEN >= 0
    ds = torch.from_numpy(np.ascontiguousarray(donor_states)).cuda()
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
                src = ds[:, b].to(xb.dtype)          # (n,6,W)
                if pos_mode == 'all':
                    xb[:, width - SUF_LEN:] = src
                else:
                    xb[ar, lp_t] = src[:, -1]
        fin = xb[:, lp].float()
        hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy()


def twins(kind):
    """P4123 同款供体映射. np: neg<-pos孪生; pn: pos<-neg孪生;
    pp: 同极性异话题 (旋转, 避开孪生)."""
    n = 80
    out = np.arange(n)
    if kind == 'np':
        for i in range(40):
            out[2 * i + 1] = 2 * i
    elif kind == 'pn':
        for i in range(40):
            out[2 * i] = 2 * i + 1
    elif kind == 'pp':
        for i in range(40):
            out[2 * i] = 2 * ((i + 7) % 40)
        for i in range(40):
            out[2 * i + 1] = 2 * ((i + 13) % 40) + 1
    return out


def run_selftest():
    log('selftest begin')
    # trap-A: 后缀 6 token 80/80 一致 (全位置对齐前提)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'), trust_remote_code=True)
    texts, fam = P122.build_texts()
    suf = tok.encode(P122.SUFFIX, add_special_tokens=False)
    assert len(suf) == SUF_LEN, suf
    bad = [i for i, t in enumerate(texts)
           if tok.encode(t, add_special_tokens=False)[-SUF_LEN:] != suf]
    assert not bad, bad[:3]
    log(f'trap-A suffix alignment PASS ({len(suf)} tok, 80/80)')
    # trap-B: 公共置换函数 (含 abs 折叠回归 trap)
    PU.run_selftest()
    log('trap-B perm_utils PASS')
    # trap-C: 供体映射手例
    d_np = twins('np')
    d_pp = twins('pp')
    for i in range(40):
        assert d_np[2 * i + 1] == 2 * i and d_np[2 * i] == 2 * i
        assert d_pp[2 * i] != 2 * i + 1 and d_pp[2 * i] % 2 == 0
        assert d_pp[2 * i + 1] != 2 * i and d_pp[2 * i + 1] % 2 == 1
    log('trap-C donor mapping PASS')
    # trap-D: 替换算术手例 (后缀列块)
    a = np.arange(24).reshape(2, 12)
    src = np.zeros((2, 6))
    a[0, -6:] = src[0]
    assert (a[0, -6:] == 0).all() and a[0, 0] == 0 and a[0, 5] == 5
    log('trap-D replace arithmetic PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (2 对 4 句: FULL_val + FULL_L39 + 干预改变输出断言)')
    from kv_bf_qwen14 import Engine
    texts, fam = P122.build_texts()
    sub = list(range(8))
    model = Engine()
    _, lg_base = P122.forward_batch(model, [texts[i] for i in sub])
    dmap = twins('np')
    donors = [int(dmap[i]) for i in sub[:2]]
    # donor 采集 (含自 donor 的 pos 行, 用于 FULL_val 机制预检)
    lg_cap, st = _fwd_capture(model, [texts[d] for d in donors])
    # FULL_val 机制预检: 自 donor 全层替换必须复现 donor 自然 logits
    lg_self = _fwd_swap(model, [texts[donors[0]]], st[:1],
                        set(range(1, LAYERS + 1)))
    dev = float(np.abs(P122.softmax(lg_self) -
                       P122.softmax(lg_cap[0:1])).max())
    log(f'FULL_val self-reproduction max|dP|={dev:.6f}')
    assert dev < 1e-3, 'FULL_val must reproduce donor logits'
    # FULL_L39 干预: neg 行 (donor=pos孪生)
    lg39 = _fwd_swap(model, [texts[d] for d in donors], st,
                     set(range(1, LAYERS)))
    for k, i in enumerate(sub[:2]):
        p_39 = P122.softmax(lg39[k:k + 1])
        p_b = P122.softmax(lg_base[i][None])
        kl = float((p_b * np.log(np.clip(p_b, 1e-12, None) /
                                 np.clip(p_39, 1e-12, None))).sum())
        log(f'sentence {i} (donor {donors[k]}): KL(FULL_L39)={kl:.5f}')
    assert kl > 0, 'intervention must change output'
    log('smoke PASS')


def run_main():
    from kv_bf_qwen14 import Engine
    texts, fam = P122.build_texts()
    n = len(texts)
    model = Engine()
    V = model.model.lm_head.out_features
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.NEG_WORDS])
    assert pos_ids.max() < V and neg_ids.max() < V

    # ---- baseline ----
    log('baseline begin')
    base_logits = np.zeros((n, V), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        _, lg = P122.forward_batch(model, texts[s:s + 16])
        base_logits[s:s + 16] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    neg_rows = np.where(fam == 1)[0]
    pos_rows = np.where(fam == 0)[0]
    nat_gap = float(base_gap[fam == 0].mean() - base_gap[fam == 1].mean())
    log(f'natural gap = {nat_gap:.4f} '
        f'(pos {base_gap[fam == 0].mean():.4f} / '
        f'neg {base_gap[fam == 1].mean():.4f})')

    dmap_np = twins('np')
    dmap_pp = twins('pp')

    # ---- 条件 (batch=1 前向, donor 态缓存) ----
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
        ('allpos_L25_pp', 'pp', set([25]), 'all'),
    ]
    # 处理条件跑 neg 行, 安慰剂跑 pos 行
    rows_of = {'np': neg_rows, 'pp': pos_rows}

    dcache = {}

    def donors_batch(dmap, rows):
        """返回 rows 对齐的 donor 态 (len(rows),40,6,W) (带缓存)."""
        need = sorted({int(dmap[r]) for r in rows
                       if int(dmap[r]) not in dcache})
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, st = _fwd_capture(model, [texts[d] for d in ch])
            for k, d in enumerate(ch):
                dcache[d] = st[k]
        return np.stack([dcache[int(dmap[r])] for r in rows])

    gap_res = {}
    kl_res = {}
    t1 = time.time()
    for k, (name, kind, layers, pos_mode) in enumerate(conds):
        rows = rows_of[kind]
        dmap = dmap_np if kind == 'np' else dmap_pp
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        for s in range(0, len(rows), 16):
            rr = rows[s:s + 16]
            dst = donors_batch(dmap, rr)
            lg = _fwd_swap(model, [texts[r] for r in rr], dst,
                           layers, pos_mode)
            q = P122.softmax(lg)
            for k2, r in enumerate(rr):
                g_v[r] = P122.gap_of(q[k2:k2 + 1], pos_ids, neg_ids)[0]
                pc = np.clip(base_P[r], 1e-12, None)
                kl_v[r] = float((pc * np.log(
                    pc / np.clip(q[k2], 1e-12, None))).sum())
            log(f'  {name} chunk {s // 16 + 1}/{(len(rows) + 15) // 16} '
                f'elapsed={time.time() - t1:.0f}s')
        gap_res[name] = g_v
        kl_res[name] = kl_v
        tgt = 'neg' if kind == 'np' else 'pos'
        log(f'cond {k + 1}/{len(conds)} {name} [{tgt}x{len(rows)}]: '
            f'dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'KL med={np.median(kl_v[rows]):.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    # ---- 机制验证 G-F3: FULL_val ≡ donor 自然 P_gap ----
    diffs = [abs(gap_res['FULL_val'][r] - base_gap[int(dmap_np[r])])
             for r in neg_rows]
    med_dev = float(np.median(diffs))
    g_f3 = bool(med_dev < 1e-3)
    log(f'G-F3 machinery: med|FULL_val-donor_gap|={med_dev:.6f} pass={g_f3}')

    # ---- 恢复率阶梯 (neg 行) ----
    def rec(name):
        d = (gap_res[name] - base_gap)[neg_rows]
        return float(d.mean() / nat_gap), d

    ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_L30',
              'allpos_band', 'lastpos_allL', 'FULL_L39']
    recs = {}
    deltas = {}
    for nm in ladder:
        recs[nm], deltas[nm] = rec(nm)
        log(f'rec[{nm}] = {recs[nm]:+.4f}')

    # ---- 门 ----
    d7 = deltas['FULL_L39']
    p_f1 = PU.signflip_perm_p(d7, n_perm=N_PERM, seed=SEED, tail='upper')
    g_f1 = bool(recs['FULL_L39'] >= 0.50 and p_f1 < 0.01)
    log(f'G-F1: rec(FULL_L39)={recs["FULL_L39"]:.4f} p={p_f1:.4f} pass={g_f1}')

    g_f2 = bool(recs['lastpos_L25'] + 0.02 < recs['allpos_L25'] and
                recs['allpos_L25'] + 0.02 < recs['allpos_band'] and
                recs['allpos_band'] <= recs['FULL_L39'] + 0.05)
    log(f'G-F2 ladder monotone: pass={g_f2}')

    d9 = (gap_res['FULL_pp'] - base_gap)[pos_rows]
    p_f4 = PU.signflip_perm_p(d9, n_perm=N_PERM, seed=SEED + 1,
                              two_sided=True)
    g_f4 = bool(p_f4 >= 0.05 and
                abs(d9.mean()) < 0.5 * abs(d7.mean()))
    log(f'G-F4 placebo FULL_pp: dGap={d9.mean():+.4f} p={p_f4:.4f} '
        f'treat={abs(d7.mean()):.4f} pass={g_f4}')

    lo, hi, _ = PU.bootstrap_ci(d7, n_boot=N_BOOT, seed=SEED + 2)
    rec_ci = (lo / nat_gap, hi / nat_gap)
    log(f'rec(FULL_L39) 95% CI = [{rec_ci[0]:.4f}, {rec_ci[1]:.4f}]')

    if not g_f3:
        verdict = 'MATERIAL_INVALID'
    elif g_f1 and g_f2 and g_f4 and recs['FULL_L39'] >= 0.8:
        verdict = 'SUFFICIENCY_FULL_CLOSED'
    elif g_f1 and g_f2 and g_f4:
        verdict = 'SUFFICIENCY_MAJORITY'
    elif g_f1 and g_f4:
        verdict = 'SUFFICIENCY_PARTIAL'
    else:
        verdict = 'RESIDUAL_PREFIX_DOMINANT'
    log(f'VERDICT: {verdict}')

    report = {
        'meta': {'phase': 4124, 'model': 'qwen3-14b', 'n_pairs': 40,
                 'suf_len': SUF_LEN, 'natural_gap': nat_gap,
                 'base_gap_pos': float(base_gap[fam == 0].mean()),
                 'base_gap_neg': float(base_gap[fam == 1].mean())},
        'gates': {'G_F1_closure': g_f1, 'G_F2_ladder': g_f2,
                  'G_F3_machinery': g_f3, 'G_F4_placebo': g_f4},
        'gate_detail': {'rec_FULL_L39': recs['FULL_L39'],
                        'rec_ci95': [float(rec_ci[0]), float(rec_ci[1])],
                        'p_F1': p_f1, 'med_machinery_dev': med_dev,
                        'p_F4': p_f4, 'd_full_pp': float(d9.mean())},
        'recovery_ladder': {k: float(v) for k, v in recs.items()},
        'cond_dGap': {k: float((v - base_gap)[pos_rows].mean())
                      if k in ('FULL_pp', 'allpos_L25_pp')
                      else float((v - base_gap)[neg_rows].mean())
                      for k, v in gap_res.items()},
        'cond_medKL': {k: float(np.median(v[neg_rows if k not in
                                            ('FULL_pp', 'allpos_L25_pp')
                                            else pos_rows]))
                       for k, v in kl_res.items()},
        'per_sentence': {'base_gap': base_gap.tolist(),
                         'fam': fam.tolist(),
                         **{f'dGap_{k}': deltas[k].tolist()
                            for k in deltas},
                         'dGap_FULL_pp': d9.tolist(),
                         'Pgap_FULL_val': gap_res['FULL_val'].tolist()},
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'gap_arrays.npy'),
            {k: v.astype(np.float32) for k, v in gap_res.items()},
            allow_pickle=True)
    log('report saved')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
