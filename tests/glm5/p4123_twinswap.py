# P4123 极性孪生状态写回充分性检验 (qwen3-14b)
# 动机: P4122 检验加性方向注入; 本 phase 用最强形式——neg_ctx 句 L20
# 末位整个 mid 态 <- pos_ctx 孪生句的态 (同对同后缀仅上下文极性不同)。
# 若行为端点 P_gap 翻转 = 极性行为内容完整承载于该位置状态。
# 干预: swap_np / swap_pn / swap_pp(安慰剂) / L25 版, 共 6 条件。
# 门: G-P1 充分性 (swap_np ΔP_gap>0 符号翻转 p<0.01) / G-P2 极性特异
# (安慰剂不显著且 |Δ|<0.5x处理) / G-P3 深度 (L25 同翻转)。
# 判决: STATE_CARRIES_POLARITY / STATE_PARTIAL / STATE_INSUFFICIENT。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4123_twinswap')
SEED = 4123
N_PERM = 1000
SWAP_LAYERS = [20, 25]

import p4122_clozesteer as P122  # noqa: E402 (材料/P_gap/forward_batch)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_swap(model, sents_chunk, twin_idx_chunk, s_mid_all, swap_layer):
    """P122.forward_batch 变体: 到达 swap_layer 后把末位态整体替换为
    s_mid_all[twin_idx] (预采的孪生态)。返回 logits (n,V)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    nn = len(sents_chunk)
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    lp = width - 1
    assert bool(vb[:, lp].all()), 'last col must be real token'
    twin_t = t.as_tensor(s_mid_all[np.asarray(twin_idx_chunk)],
                         device='cuda')
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        lp_t = t.full((nn,), lp, device='cuda')
        ar = t.arange(nn, device='cuda')
        for b in range(40):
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
            if b + 1 == swap_layer:
                # 整体替换末位态 (含全部坐标, 非方向加性)
                xb[ar, lp_t] = twin_t.to(xb.dtype)
        fin = xb[ar, lp_t].float()
        hn = model.decoder.norm(
            fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy()


def run_selftest():
    log('selftest begin')
    # trap-A: 孪生索引构造 (pair i: pos=2i, neg=2i+1)
    texts, fam = P122.build_texts()
    assert len(texts) == 80
    for i in range(40):
        assert fam[2 * i] == 0 and fam[2 * i + 1] == 1
    log('trap-A twin indexing PASS')
    # trap-B: 替换算术手例
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    src = np.array([[9.0, 9.0], [9.0, 9.0]])
    idx = np.array([0, 1])
    a[idx] = src[idx]
    assert np.allclose(a, [[9, 9], [9, 9]])
    log('trap-B replace arithmetic PASS')
    # trap-C: P122 机器复用自检
    assert P122.MID == 20 and len(P122.POS_WORDS) == 5
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 句: 4 pos + 4 neg, L20 孪生 swap)')
    from kv_bf_qwen14 import Engine
    texts, fam = P122.build_texts()
    # 4 对: 句 0..7
    sub = texts[:8]
    model = Engine()
    s_mid = np.zeros((len(sub), model.width), dtype=np.float32)
    for s in range(0, len(sub), 8):
        sm, _ = P122.forward_batch(model, sub[s:s + 8])
        s_mid[s:s + len(sm)] = sm.cpu() if hasattr(sm, 'cpu') else sm
    # 孪生: pos(0,2,4,6)<->neg(1,3,5,7)
    twin = np.array([1, 0, 3, 2, 5, 4, 7, 6])
    lg1 = forward_swap(model, sub, twin, s_mid, 20)
    assert np.isfinite(lg1).all()
    log(f'swap logits finite, shape={lg1.shape} PASS')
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

    # ---- baseline (采态 + P_gap) ----
    log('baseline begin')
    s_mid_all = np.zeros((n, model.width), dtype=np.float32)
    base_logits = np.zeros((n, V), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        sm, lg = P122.forward_batch(model, texts[s:s + 16])
        s_mid_all[s:s + len(sm)] = sm
        base_logits[s:s + len(sm)] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    base_lgap = P122.lgap_of(base_logits, pos_ids, neg_ids)
    log(f'base_gap pos_ctx={base_gap[fam == 0].mean():.4f} '
        f'neg_ctx={base_gap[fam == 1].mean():.4f}')

    # ---- 干预条件 ----
    def twins(kind):
        """返回每句的供体句索引.
        kind: np = neg<-pos孪生; pn = pos<-neg孪生; pp = pos<-非孪生pos."""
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

    conds = [('swap_np_L20', 20, twins('np')),
             ('swap_pn_L20', 20, twins('pn')),
             ('swap_pp_L20', 20, twins('pp')),
             ('swap_np_L25', 25, twins('np')),
             ('swap_pn_L25', 25, twins('pn'))]
    log(f'conditions: {len(conds)}')

    gap_res = {}
    kl_res = {}
    t1 = time.time()
    for k, (name, Ls, donor) in enumerate(conds):
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        for s in range(0, n, 16):
            ch = texts[s:s + 16]
            lg = forward_swap(model, ch, donor[s:s + 16], s_mid_all, Ls)
            q = P122.softmax(lg)
            g_v[s:s + len(ch)] = P122.gap_of(q, pos_ids, neg_ids)
            pc = np.clip(base_P[s:s + len(ch)], 1e-12, None)
            qc = np.clip(q, 1e-12, None)
            kl_v[s:s + len(ch)] = (pc * np.log(pc / qc)).sum(axis=1)
        gap_res[name] = g_v
        kl_res[name] = kl_v
        log(f'cond {k + 1}/{len(conds)} {name}: '
            f'dGap={(g_v - base_gap).mean():+.4f} '
            f'KL med={np.median(kl_v):.4f} elapsed={time.time() - t1:.0f}s')

    # ---- 门 ----
    neg_rows = np.where(fam == 1)[0]
    pos_rows = np.where(fam == 0)[0]

    def perm_p(deltas, two_sided=False):
        """符号翻转置换 (P4122 勘误: 不可用 |perm| 折叠).
        单侧上尾: p = P(mean(sign*delta) >= mean(delta));
        双侧: p = P(|mean(sign*delta)| >= |mean(delta)|)."""
        rng = np.random.default_rng(SEED)
        signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(deltas)))
        null = signs @ deltas / len(deltas)
        if two_sided:
            return float((np.abs(null) >= abs(deltas.mean())).mean())
        return float((null >= deltas.mean()).mean())

    d_np = (gap_res['swap_np_L20'] - base_gap)[neg_rows]
    p1 = perm_p(d_np)
    g_p1 = bool(d_np.mean() > 0 and p1 < 0.01)
    log(f'G-P1: dGap={d_np.mean():+.4f} p={p1:.4f} pass={g_p1}')

    d_pp = (gap_res['swap_pp_L20'] - base_gap)[pos_rows]
    p_pp = perm_p(d_pp, two_sided=True)
    treat = abs(d_np.mean())
    g_p2 = bool((p_pp >= 0.05) and (abs(d_pp.mean()) < 0.5 * treat))
    log(f'G-P2: placebo dGap={d_pp.mean():+.4f} p={p_pp:.4f} '
        f'treat={treat:.4f} pass={g_p2}')

    d_np25 = (gap_res['swap_np_L25'] - base_gap)[neg_rows]
    p3 = perm_p(d_np25)
    g_p3 = bool(d_np25.mean() > 0 and p3 < 0.05)
    log(f'G-P3: L25 dGap={d_np25.mean():+.4f} p={p3:.4f} pass={g_p3}')

    verdict = ('STATE_CARRIES_POLARITY' if g_p1 and g_p2 and g_p3 else
               'STATE_PARTIAL' if g_p1 and g_p2 else 'STATE_INSUFFICIENT')
    report = {
        'meta': {'phase': 4123, 'model': 'qwen3-14b', 'n_pairs': 40,
                 'base_gap_pos': float(base_gap[fam == 0].mean()),
                 'base_gap_neg': float(base_gap[fam == 1].mean())},
        'gates': {'G_P1_sufficient': g_p1, 'G_P2_polarity_specific': g_p2,
                  'G_P3_depth': g_p3},
        'gate_detail': {'p1': p1, 'p_pp': p_pp, 'p3': p3,
                        'd_np': float(d_np.mean()),
                        'd_pp': float(d_pp.mean()),
                        'd_np25': float(d_np25.mean())},
        'cond_dGap': {k: float((v - base_gap).mean())
                      for k, v in gap_res.items()},
        'cond_dGap_posrows': {k: float((v - base_gap)[pos_rows].mean())
                              for k, v in gap_res.items()},
        'cond_dGap_negrows': {k: float((v - base_gap)[neg_rows].mean())
                              for k, v in gap_res.items()},
        'cond_medKL': {k: float(np.median(v)) for k, v in kl_res.items()},
        'per_sentence': {'base_gap': base_gap.tolist(),
                         'dGap_swap_np_L20':
                             (gap_res['swap_np_L20'] - base_gap).tolist(),
                         'dGap_swap_np_L25':
                             (gap_res['swap_np_L25'] - base_gap).tolist(),
                         'dGap_swap_pp_L20':
                             (gap_res['swap_pp_L20'] - base_gap).tolist(),
                         'fam': fam.tolist()},
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'gap_arrays.npy'),
            {k: v.astype(np.float32) for k, v in gap_res.items()},
            allow_pickle=True)
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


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
