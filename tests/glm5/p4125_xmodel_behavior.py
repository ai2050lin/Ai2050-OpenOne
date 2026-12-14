# P4125 跨模型行为层扩展: glm4-9b (cloze steering + 整态写回)
# 动机: P4122 BEHAVIOR_CONTROLLABLE 与 P4123 STATE_CARRIES_POLARITY 均为
# qwen3-14b 单模型。行为层结论的跨模型性未测。GLM4-9b 与 qwen3-14b 同为
# 40 层, 层位可直接对齐; 三明治 Engine API 相同 (kv_bf_glm9)。
# 材料: P4122 同款 40 对极性 cloze (英文, GLM 词表 10/10 单 token 回读,
# 后缀 6 token 80/80 一致 — 已预检, 含 decode 回读断言防跨词表污染)。
# 方向: d̂_not (P4115 states_glm4-9b.npy L20, 外部零泄漏) + d̂_sem (材料前
# 20 对 split-half, 门在留出 20 对)。
# 门 (预注册):
#   G-X1 材料有效: 配对 P_gap(pos-neg) 符号翻转 upper p<0.01
#   G-X2 剂量转向: d̂_not @L20, Δ(+2)>Δ(+1)>0, Δ(-2)<0, 且 |Δ(+2)| >
#        max 5 随机方向 @+2
#   G-X3 留出+深度: d̂_sem @L25 留出 20 对 ΔP_gap>0 upper p<0.05
#   G-X4 整态写回: swap_np @L25 ΔP_gap>0 upper p<0.01, 恢复率对比 qwen 22%
#   G-X5 安慰剂: swap_pp @L20 (pos 行) 双侧不显著
# 判决: XMODEL_REPLICATED (X1&X2&X4) / XMODEL_PARTIAL / XMODEL_DIVERGENT
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4125_xmodel_behavior')
SEED = 4125
N_PERM = 1000
N_RAND = 5
ALPHAS = [-2.0, -1.0, 1.0, 2.0]   # sigma 单位
MID = 20
L_SWAP = [20, 25]
LAYERS = 40
N_EST = 20

import p4122_clozesteer as P122          # noqa: E402 (材料/P_gap)
import perm_utils as PU                  # noqa: E402 (公共置换)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_batch(model, sents_chunk, inject=None):
    """P122.forward_batch 同口径, 引擎无关 (三明治 API).
    返回 (s_mid (n,W) fp32 @MID 末位, logits (n,V) fp32)."""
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
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        lp_t = t.full((nn,), lp, device='cuda')
        ar = t.arange(nn, device='cuda')
        s_mid = None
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
            if b + 1 == MID:
                s_mid = xb[ar, lp_t].float().cpu().numpy()
            if inject is not None and b + 1 == inject[0]:
                vec, mag = inject[1], inject[2]
                upd = (mag * vec.unsqueeze(0)).to(xb.dtype)
                xb[ar, lp_t] = xb[ar, lp_t] + upd
        fin = xb[ar, lp_t].float()
        logits = model.logits(fin.to(model.decoder.norm.weight.dtype))
    return s_mid, logits.float().cpu().numpy()


def run_selftest():
    log('selftest begin')
    # trap-A: GLM 词表 decode 回读 (P4110 教训: 禁跨词表)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
        trust_remote_code=True)
    for w in P122.POS_WORDS + P122.NEG_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, (w, ids, tok.decode(ids))
    suf = tok.encode(P122.SUFFIX, add_special_tokens=False)
    texts, fam = P122.build_texts()
    assert len(suf) == 6
    for i, t_ in enumerate(texts):
        assert tok.encode(t_, add_special_tokens=False)[-6:] == suf, i
    log('trap-A glm vocab roundtrip + suffix PASS')
    # trap-B: d̂_not 缓存加载 + 方向符号 (glm 缓存, L20, 112 句)
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4115_d4_xlayer', 'states_glm4-9b.npy'),
                 mmap_mode='r')
    assert st.shape == (41, 112, 4096), st.shape
    X = st[MID].astype(np.float64)
    d = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d /= np.linalg.norm(d)
    pr = X @ d
    assert pr[:56].mean() > pr[56:].mean(), 'direction sign'
    log(f'trap-B d_not(glm) sign PASS (t={abs(pr[:56].mean() - pr[56:].mean()) / pr.std():.1f})')
    # trap-C: 公共置换
    PU.run_selftest()
    log('trap-C perm_utils PASS')
    # trap-D: 材料无否定词面
    bad = [t for t in texts if ' not ' in t or "n't" in t]
    assert not bad
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (4 句: baseline + 注入 d̂_not x2 必须改变输出)')
    import kv_bf_glm9 as EG
    texts, fam = P122.build_texts()
    model = EG.Engine()
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4115_d4_xlayer', 'states_glm4-9b.npy'),
                 mmap_mode='r')
    X = st[MID].astype(np.float64)
    d = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d /= np.linalg.norm(d)
    import torch
    d_t = torch.from_numpy(d.astype(np.float32)).cuda()
    sub = texts[:2] + texts[-2:]
    _, lg0 = forward_batch(model, sub)
    sg = X @ d
    sigma = float(np.std(sg))
    _, lg1 = forward_batch(model, sub, inject=(MID, d_t, 2.0 * sigma))
    kl = []
    for i in range(len(sub)):
        p0 = P122.softmax(lg0[i:i + 1])
        p1 = P122.softmax(lg1[i:i + 1])
        kl.append(float((p0 * np.log(np.clip(p0, 1e-12, None) /
                                     np.clip(p1, 1e-12, None))).sum()))
    log(f'smoke KL(inject 2sigma): med={np.median(kl):.5f}')
    assert np.median(kl) > 0, 'intervention must change output'
    log('smoke PASS')


def run_main():
    import kv_bf_glm9 as EG
    texts, fam = P122.build_texts()
    n = len(texts)
    model = EG.Engine()
    V = model.model.lm_head.out_features
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.NEG_WORDS])
    assert pos_ids.max() < V and neg_ids.max() < V
    neg_rows = np.where(fam == 1)[0]
    pos_rows = np.where(fam == 0)[0]

    # ---- baseline (态 @MID + logits) ----
    log('baseline begin')
    s_mid = np.zeros((n, model.width), dtype=np.float32)
    base_logits = np.zeros((n, V), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        sm, lg = forward_batch(model, texts[s:s + 16])
        s_mid[s:s + len(sm)] = sm
        base_logits[s:s + len(sm)] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    nat_gap = float(base_gap[fam == 0].mean() - base_gap[fam == 1].mean())
    log(f'natural gap = {nat_gap:.4f} '
        f'(pos {base_gap[fam == 0].mean():.4f} / '
        f'neg {base_gap[fam == 1].mean():.4f})')

    # ---- 方向 ----
    import torch
    st_c = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                'p4115_d4_xlayer', 'states_glm4-9b.npy'),
                   mmap_mode='r')
    X = st_c[MID].astype(np.float64)
    d_not = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d_not /= np.linalg.norm(d_not)
    sig_not = float(np.std(X @ d_not))
    # d̂_sem: 材料前 20 对 (est), 留出 20 对
    Xs = s_mid.astype(np.float64)
    est = np.arange(2 * N_EST)
    d_sem = Xs[est][fam[est] == 0].mean(axis=0) - \
        Xs[est][fam[est] == 1].mean(axis=0)
    d_sem /= np.linalg.norm(d_sem)
    sig_sem = float(np.std(Xs[est] @ d_sem))
    held = np.arange(2 * N_EST, n)
    log(f'directions ready: sig_not={sig_not:.3f} sig_sem={sig_sem:.3f} '
        f'held-out rows={len(held)}')

    def run_inject(name, L, dvec, mag):
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        vec = torch.from_numpy(dvec.astype(np.float32)).cuda()
        for s in range(0, n, 16):
            ch = texts[s:s + 16]
            _, lg = forward_batch(model, ch, inject=(L, vec, mag))
            q = P122.softmax(lg)
            g_v[s:s + len(ch)] = P122.gap_of(q, pos_ids, neg_ids)
            for r in range(len(ch)):
                pc = np.clip(base_P[s + r], 1e-12, None)
                kl_v[s + r] = float((pc * np.log(
                    pc / np.clip(q[r], 1e-12, None))).sum())
        log(f'cond {name}: dGap={(g_v - base_gap).mean():+.4f} '
            f'KL med={np.median(kl_v):.4f}')
        return g_v, kl_v

    # ---- G-X2 剂量 (d̂_not @L20, 全 80 句) ----
    inj_res = {}
    for a_ in ALPHAS:
        inj_res[f'dnot_L20_{a_:+.0f}'], _ = run_inject(
            f'dnot_L20_{a_:+.0f}', MID, d_not, a_ * sig_not)
    rng = np.random.default_rng(SEED)
    rand_res = {}
    for k in range(N_RAND):
        v = rng.standard_normal(model.width)
        v /= np.linalg.norm(v)
        rand_res[f'rand{k}_L20'], _ = run_inject(
            f'rand{k}_L20', MID, v, 2.0 * sig_not)
    # d̂_not @L25 深度
    inj_res['dnot_L25_+2'], _ = run_inject('dnot_L25_+2', 25, d_not,
                                           2.0 * sig_not)
    # ---- G-X3 d̂_sem @L25 (留出) ----
    inj_res['dsem_L25_+2'], _ = run_inject('dsem_L25_+2', 25, d_sem,
                                           2.0 * sig_sem)
    inj_res['dsem_L25_-2'], _ = run_inject('dsem_L25_-2', 25, d_sem,
                                           -2.0 * sig_sem)

    # ---- 整态写回 (P4123 复刻) ----
    def twins(kind):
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

    def swap_logits(model, sents_chunk, twin_idx_chunk, s_mid_all, L):
        import torch
        from p3962_d2_qwen14_cross import build_batch
        t = torch
        nn = len(sents_chunk)
        pad = model.tok.pad_token_id
        ids_list = [model.tok.encode(s, add_special_tokens=False)
                    for s in sents_chunk]
        ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
        lp = width - 1
        assert bool(vb[:, lp].all())
        twin_t = t.as_tensor(s_mid_all[np.asarray(twin_idx_chunk)],
                             device='cuda')
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            lp_t = t.full((nn,), lp, device='cuda')
            ar = t.arange(nn, device='cuda')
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
                if b + 1 == L:
                    xb[ar, lp_t] = twin_t.to(xb.dtype)
            fin = xb[ar, lp_t].float()
            logits = model.logits(fin.to(model.decoder.norm.weight.dtype))
        return logits.float().cpu().numpy()

    dmap_np = twins('np')
    dmap_pp = twins('pp')
    swap_res = {}
    t2 = time.time()
    for nm, kind, L in [('swap_np_L20', 'np', 20), ('swap_np_L25', 'np', 25),
                        ('swap_pp_L20', 'pp', 20)]:
        rows = neg_rows if kind == 'np' else pos_rows
        dmap = dmap_np if kind == 'np' else dmap_pp
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        for s in range(0, n, 16):
            ch = texts[s:s + 16]
            lg = swap_logits(model, ch, dmap[s:s + 16], s_mid, L)
            q = P122.softmax(lg)
            g_v[s:s + len(ch)] = P122.gap_of(q, pos_ids, neg_ids)
            for r in range(len(ch)):
                pc = np.clip(base_P[s + r], 1e-12, None)
                kl_v[s + r] = float((pc * np.log(
                    pc / np.clip(q[r], 1e-12, None))).sum())
        swap_res[nm] = g_v
        log(f'cond {nm} [{kind}]: dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'KL med={np.median(kl_v[rows]):.4f} '
            f'elapsed={time.time() - t2:.0f}s')

    # ---- 门 ----
    pair_gap = base_gap[pos_rows] - base_gap[neg_rows]
    p_x1 = PU.signflip_perm_p(pair_gap, n_perm=N_PERM, seed=SEED,
                              tail='upper')
    g_x1 = bool(p_x1 < 0.01)
    log(f'G-X1 material: pair dGap={pair_gap.mean():.4f} p={p_x1:.4f} '
        f'pass={g_x1}')

    dg = lambda nm: (inj_res[nm] - base_gap).mean()
    d_p2, d_p1 = dg('dnot_L20_+2'), dg('dnot_L20_+1')
    d_m2 = dg('dnot_L20_-2')
    rmax = max(abs((rand_res[f'rand{k}_L20'] - base_gap).mean())
               for k in range(N_RAND))
    p_dose = PU.signflip_perm_p((inj_res['dnot_L20_+2'] - base_gap),
                                n_perm=N_PERM, seed=SEED + 1, tail='upper')
    g_x2 = bool(d_p2 > d_p1 > 0 and d_m2 < 0 and abs(d_p2) > rmax)
    log(f'G-X2 dose: +2={d_p2:+.4f} +1={d_p1:+.4f} -2={d_m2:+.4f} '
        f'rand_max={rmax:.4f} p={p_dose:.4f} pass={g_x2}')

    d_sem2 = (inj_res['dsem_L25_+2'] - base_gap)[held]
    p_x3 = PU.signflip_perm_p(d_sem2, n_perm=N_PERM, seed=SEED + 2,
                              tail='upper')
    g_x3 = bool(d_sem2.mean() > 0 and p_x3 < 0.05)
    log(f'G-X3 dsem held-out: dGap={d_sem2.mean():+.4f} p={p_x3:.4f} '
        f'pass={g_x3}')

    d_sw25 = (swap_res['swap_np_L25'] - base_gap)[neg_rows]
    p_x4 = PU.signflip_perm_p(d_sw25, n_perm=N_PERM, seed=SEED + 3,
                              tail='upper')
    rec25 = float(d_sw25.mean() / nat_gap)
    g_x4 = bool(d_sw25.mean() > 0 and p_x4 < 0.01)
    log(f'G-X4 swap_np_L25: dGap={d_sw25.mean():+.4f} p={p_x4:.4f} '
        f'rec={rec25:.4f} (qwen 0.2219) pass={g_x4}')

    d_pp = (swap_res['swap_pp_L20'] - base_gap)[pos_rows]
    p_x5 = PU.signflip_perm_p(d_pp, n_perm=N_PERM, seed=SEED + 4,
                              two_sided=True)
    treat = abs((swap_res['swap_np_L20'] - base_gap)[neg_rows].mean())
    g_x5 = bool(p_x5 >= 0.05 and abs(d_pp.mean()) < 0.5 * max(treat, 1e-9))
    log(f'G-X5 placebo: dGap={d_pp.mean():+.4f} p={p_x5:.4f} pass={g_x5}')

    verdict = ('XMODEL_REPLICATED' if g_x1 and g_x2 and g_x4 else
               'XMODEL_PARTIAL' if g_x1 and (g_x2 or g_x4) else
               'XMODEL_DIVERGENT')
    log(f'VERDICT: {verdict}')

    report = {
        'meta': {'phase': 4125, 'model': 'glm4-9b', 'n_pairs': 40,
                 'natural_gap': nat_gap,
                 'base_gap_pos': float(base_gap[fam == 0].mean()),
                 'base_gap_neg': float(base_gap[fam == 1].mean())},
        'gates': {'G_X1_material': g_x1, 'G_X2_dose': g_x2,
                  'G_X3_sem_heldout': g_x3, 'G_X4_twin_swap': g_x4,
                  'G_X5_placebo': g_x5},
        'gate_detail': {'p_x1': p_x1, 'd_p2': float(d_p2),
                        'd_p1': float(d_p1), 'd_m2': float(d_m2),
                        'rand_max': float(rmax), 'p_dose': p_dose,
                        'd_sem_held': float(d_sem2.mean()), 'p_x3': p_x3,
                        'd_swap25': float(d_sw25.mean()), 'p_x4': p_x4,
                        'rec_L25': rec25, 'qwen_rec_L25': 0.2219,
                        'p_x5': p_x5, 'd_pp': float(d_pp.mean())},
        'cond_dGap': {**{k: float((v - base_gap).mean())
                         for k, v in inj_res.items()},
                      **{k: float((v - base_gap).mean())
                         for k, v in rand_res.items()},
                      **{k: float((v - base_gap).mean())
                         for k, v in swap_res.items()}},
        'per_sentence': {'base_gap': base_gap.tolist(),
                         'fam': fam.tolist(),
                         'dGap_dnot_L20_+2':
                             (inj_res['dnot_L20_+2'] - base_gap).tolist(),
                         'dGap_swap_np_L25':
                             (swap_res['swap_np_L25'] - base_gap).tolist(),
                         'dGap_swap_np_L20':
                             (swap_res['swap_np_L20'] - base_gap).tolist(),
                         'dGap_swap_pp_L20':
                             (swap_res['swap_pp_L20'] - base_gap).tolist()},
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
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
