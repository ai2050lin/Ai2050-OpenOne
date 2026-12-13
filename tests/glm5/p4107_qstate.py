# P4107 T7 qwen 态通道逐层扫描: 相对化门 (句-实体配对置换)
# 背景: P4099 态通道在 GLM 校准绝对门 (z>=2) 下不可读, 但 trap-B 显示
# qwen 词表 raw probe 量级仅 2.38 (GLM 15+) —— 跨词表绝对门不可比。
# 本 phase 改用跨模型可比的相对化度量: 每句状态对本句实体词 vs 其他
# 实体词的 norm-lens 读出差 (own < other), 句-实体标签置换 null。
# G-Q4 深带 L26-38 >=3 层 perm p<0.01 且 med Δ>0 -> READABLE_RELATIVE
# G-Q6 随机方向负控: 同管线 16 随机方向, p<0.01 层数 <=1
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84           # noqa: E402  (材料)
import p4070_entitycirc as P70       # noqa: E402  (entity_vocab)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4107_qstate')
N_LAYERS = 40
BATCH = 24
N_PERM = 200
N_RANDDIR = 16
DEEP_L = list(range(26, 39))         # 深带 (GLM 三段式重建带)
GATE_P = 0.01
GATE_NLAYER = 3
SEED = 4107


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_qwen_head():
    import torch
    from kv_bf_qwen14 import Engine
    model = Engine()
    W = model.model.lm_head.weight.detach().float().cpu().numpy()
    norm_w = model.decoder.norm.weight.detach().float().cpu().numpy()
    eps = 1e-6
    model.close()
    return W, norm_w, eps


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def pct_matrix(U_rows, rankm, V, ent_lists):
    """P[i,e] = 句 i 对实体 e 词集的平均 pct (rank/V).
    U_rows 不需要, rankm[i] 即句 i 的全词表 rank (int32, (216,V))."""
    n = rankm.shape[0]
    P = np.zeros((n, len(ent_lists)))
    for e, ids in enumerate(ent_lists):
        P[:, e] = rankm[:, ids].mean(axis=1) / V
    return P


def paired_perm_test(P, ent_of_sent, n_perm=N_PERM, seed=SEED):
    """own vs other 相对读出差 + 句-实体标签置换 null.
    rankm 为升序 rank: 投影大 -> rank 大 -> pct 大。
    可读 = own 词投影显著高于其他实体词 (P4079 z>0 同语义)。
    Δ_i = P[i,own_i] - med_{e!=own_i} P[i,e]  (>0: own 读出更强).
    返回 dict(med_delta, perm_z, p_two, null_med)."""
    rng = np.random.default_rng(seed)
    n, n_e = P.shape
    ent_of_sent = np.asarray(ent_of_sent)
    other_mask = np.ones((n, n_e), dtype=bool)
    other_mask[np.arange(n), ent_of_sent] = False
    P_other = np.where(other_mask, P, np.nan)
    other_med = np.nanmedian(P_other, axis=1)          # (n,)
    own = P[np.arange(n), ent_of_sent]
    d_obs = own - other_med
    med_obs = float(np.median(d_obs))
    meds = np.zeros(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(ent_of_sent)
        omask = np.ones((n, n_e), dtype=bool)
        omask[np.arange(n), perm] = False
        omed = np.nanmedian(np.where(omask, P, np.nan), axis=1)
        meds[b] = np.median(P[np.arange(n), perm] - omed)
    mu, sd = meds.mean(), meds.std() + 1e-12
    pz = (med_obs - mu) / sd
    p_two = float(np.mean(np.abs(meds - mu) >= abs(med_obs - mu)))
    return {'med_delta': med_obs, 'perm_z': float(pz), 'p': p_two,
            'null_med': float(mu)}


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 合成区分度 —— 每实体词方向+噪声的"态"应 own<other 显著;
    # 打乱句-实体配对后不显著 (区分度断言, P4099 教训)
    V, H, n_e, n_per = 512, 64, 4, 4
    W32 = rng.standard_normal((V, H)).astype(np.float32)
    ent_lists = [sorted(rng.choice(V, 3, replace=False).tolist())
                 for _ in range(n_e)]
    ent_dirs = [W32[ids].mean(axis=0) / np.linalg.norm(W32[ids].mean(axis=0))
                for ids in ent_lists]
    n = n_e * n_per
    D = np.stack([ent_dirs[i // n_per] +
                  rng.standard_normal(H) * 0.3 for i in range(n)])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    U = (D @ W32.T).astype(np.float32)
    ordm = np.argsort(U, axis=1)
    rankm = np.empty(U.shape, dtype=np.int32)
    np.put_along_axis(rankm, ordm, np.arange(V, dtype=np.int32)[None, :],
                      axis=1)
    P = pct_matrix(None, rankm, V, ent_lists)
    ent_of = np.repeat(np.arange(n_e), n_per)
    r = paired_perm_test(P, ent_of, n_perm=100, seed=1)
    assert r['med_delta'] > 0 and r['p'] <= 0.05, f"trap-A real {r}"
    # 负控: 随机方向 (无实体特异) 应不显著
    Dr = rng.standard_normal((n, H))
    Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
    Ur = (Dr @ W32.T).astype(np.float32)
    ordm2 = np.argsort(Ur, axis=1)
    rankm2 = np.empty(Ur.shape, dtype=np.int32)
    np.put_along_axis(rankm2, ordm2, np.arange(V, dtype=np.int32)[None, :],
                      axis=1)
    P2 = pct_matrix(None, rankm2, V, ent_lists)
    r2 = paired_perm_test(P2, ent_of, n_perm=100, seed=2)
    assert r2['p'] > 0.05, f"trap-A null {r2}"
    log(f"trap-A real p={r['p']} medΔ={r['med_delta']:.3f} | "
        f"null p={r2['p']} PASS")
    # trap-B: rank 查表恒等 (lg < lg[t] 计数 vs rankm)
    i0, t0_ = 3, ent_lists[0][1]
    assert int((U[i0] < U[i0][t0_]).sum()) == int(rankm[i0][t0_]), 'trap-B'
    # trap-C: 材料完整
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216
    ents = sorted({k.split('|')[1] for k in keys})
    assert len(ents) == 36
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences, 4 layers, full pipeline)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys[:8]]
    ents = sorted({k.split('|')[1] for k in keys[:8]})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, ents)
    W32, norm_w, eps = load_qwen_head()
    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    r1 = width - 2
    V = W32.shape[0]
    H = W32.shape[1]
    states = np.zeros((4, 8, H), dtype=np.float32)
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    with t.no_grad():
        for b in range(4):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(8, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                out = pp + layer.mlp.down_proj(hh)
            states[b] = out[range(8), r1].float().cpu().numpy()
            xb = out
    model.close()
    assert np.isfinite(states).all()
    # 全管线: norm-lens -> rank -> P -> perm
    hn = rmsnorm(states[3], norm_w, eps)
    hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
    U = (hn.astype(np.float32) @ W32.T).astype(np.float32)
    ordm = np.argsort(U, axis=1)
    rankm = np.empty(U.shape, dtype=np.int32)
    np.put_along_axis(rankm, ordm, np.arange(V, dtype=np.int32)[None, :],
                      axis=1)
    elists = [wids[e] for e in ents]
    P = pct_matrix(None, rankm, V, elists)
    ent_of = [ents.index(k.split('|')[1]) for k in keys[:8]]
    r = paired_perm_test(P, ent_of, n_perm=50, seed=3)
    assert np.isfinite(r['perm_z'])
    log(f"smoke perm z={r['perm_z']:.2f} p={r['p']:.3f} PASS")


def run_main():
    log('main begin (qwen3-14b, 216 sentences, 40 layers, perm gates)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys]
    ents = sorted({k.split('|')[1] for k in keys})
    ent_of_sent = [ents.index(k.split('|')[1]) for k in keys]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, ents)
    elists = [wids[e] for e in ents]
    W32, norm_w, eps = load_qwen_head()
    V, H = W32.shape
    rng = np.random.default_rng(SEED)
    rand_dirs = rng.standard_normal((N_RANDDIR, H))
    rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)

    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    n = len(sents)
    d = model.decoder.embed_tokens.weight.shape[1]
    states = np.zeros((N_LAYERS, n, d), dtype=np.float32)
    pad = model.tok.pad_token_id
    done, t0 = 0, time.time()
    for st_ in range(0, n, BATCH):
        chunk = sents[st_:st_ + BATCH]
        ids_list = [model.tok.encode(s, add_special_tokens=False)
                    for s in chunk]
        ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
        r1 = width - 2
        nn = len(chunk)
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        with t.no_grad():
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                states[b, st_:st_ + nn] = \
                    out[range(nn), r1].float().cpu().numpy()
                xb = out
        done += nn
        el = time.time() - t0
        log(f'packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
            f'done={done}/{n} elapsed={el:.0f}s '
            f'eta={el * (n - done) / done:.0f}s')
    model.close()
    log('forward done, per-layer perm tests begin')
    assert np.isfinite(states).all()
    deep_hits = []
    curve = {}
    rand_layer_hits = 0
    for L in range(N_LAYERS):
        hn = rmsnorm(states[L], norm_w, eps)
        hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
        U = (hn.astype(np.float32) @ W32.T).astype(np.float32)
        ordm = np.argsort(U, axis=1)
        rankm = np.empty(U.shape, dtype=np.int32)
        np.put_along_axis(rankm, ordm,
                          np.arange(V, dtype=np.int32)[None, :], axis=1)
        del ordm, U
        P = pct_matrix(None, rankm, V, elists)
        del rankm
        r = paired_perm_test(P, ent_of_sent, seed=SEED + L)
        curve[L] = r
        hit = (r['p'] < GATE_P and r['med_delta'] > 0)
        if L in DEEP_L and hit:
            deep_hits.append(L)
        # 随机方向负控 (仅抽查 8 层: 0,10,20,26,30,34,37,39)
        if L in (0, 10, 20, 26, 30, 34, 37, 39):
            # 随机方向不携带句实体信息: 用句级随机方向 (每句独立随机)
            hr = rand_dirs[rng.integers(0, N_RANDDIR, n)]
            Ur = (hr.astype(np.float32) @ W32.T).astype(np.float32)
            om = np.argsort(Ur, axis=1)
            rm = np.empty(Ur.shape, dtype=np.int32)
            np.put_along_axis(rm, om,
                              np.arange(V, dtype=np.int32)[None, :], axis=1)
            del om, Ur
            Pr = pct_matrix(None, rm, V, elists)
            del rm
            rr = paired_perm_test(Pr, ent_of_sent, seed=SEED + 1000 + L)
            if rr['p'] < GATE_P:
                rand_layer_hits += 1
            log(f'L{L}: perm z={r["perm_z"]:.2f} p={r["p"]:.4f} '
                f'medΔ={r["med_delta"]:.5f} | rand p={rr["p"]:.4f}')
        else:
            log(f'L{L}: perm z={r["perm_z"]:.2f} p={r["p"]:.4f} '
                f'medΔ={r["med_delta"]:.5f}')
    g_q4 = len(deep_hits) >= GATE_NLAYER
    g_q6 = rand_layer_hits <= 1
    deep_ps = [curve[L]['p'] for L in DEEP_L]
    n_deep_sig = int(sum(p < GATE_P and curve[L]['med_delta'] > 0
                         for L, p in zip(DEEP_L, deep_ps)))
    log(f'G-Q4 deep hits={len(deep_hits)} (gate >= {GATE_NLAYER}) '
        f'pass={g_q4}')
    log(f'G-Q6 rand false layers={rand_layer_hits} (gate <=1) pass={g_q6}')
    verdict = ('READABLE_RELATIVE' if (g_q4 and g_q6)
               else 'ABSENT_RELATIVE' if g_q6
               else 'PIPELINE_CONTAMINATED')
    log(f'VERDICT: {verdict}')
    report = {'meta': {'phase': 4107, 'model': 'qwen3-14b', 'n': n,
                       'n_perm': N_PERM, 'gate_p': GATE_P,
                       'gate_nlayer': GATE_NLAYER,
                       'recipe': 'rmsnorm->rowL2->lm_head'},
              'curve': {str(L): curve[L] for L in range(N_LAYERS)},
              'summary': {'deep_hits': deep_hits,
                          'n_deep_sig': n_deep_sig,
                          'rand_layer_hits': rand_layer_hits},
              'gates': {'G_Q4_deep_relative': bool(g_q4),
                        'G_Q6_rand_negative': bool(g_q6)},
              'verdict': verdict}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main',
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
