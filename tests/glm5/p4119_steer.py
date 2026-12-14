# P4119 mid 极性方向 steering 因果检验 (D4 因果收口)
# 背景: P4118 证明 mid 层 gap 方向在 94-97% 层保持分离 (几何稳定), 但
# 稳定方向可能是可读影子而非计算通路 (CLXXXV 悖论)。本 phase 在线注入:
# 沿 mid 锚方向 d (mean(aff)-mean(neg) @ 残差流 hs[20], 原始坐标) 在
# L_in ∈ {15,20,25} 的最后 token 位加 alpha*dhat, alpha 以 mid 层投影
# pooled sd (sigma) 为单位 ∈ {-2,-1,+1,+2}; 5 个随机方向 alpha=+2 对照。
# 指标: 末层 (hs[40]) 投影 s on dhat (剂量响应) + KL(baseline||steered)。
# 门 (预注册):
#   G-S1 剂量单调: mean(s) 对 alpha 的 Spearman >= 0.9 且逐 alpha 方向
#        正确, 对 3/3 注入层位成立
#   G-S2 几何特异: |Δmean(s)| @ +2sigma > max 5 随机方向 (逐注入层位)
#   G-S3 输出特异: med KL @ +2sigma > max 5 随机方向, 且 med KL 随 |alpha|
#        单调 (alpha=1 < alpha=2, 对 2/3 注入层位)
# 判决: CAUSAL_DIRECTION (三门) / GEOMETRIC_ONLY (S1+S2) / FAIL
# 注入口径与 P4115/P4118 一致: last token = width-1 (真实 token 列)。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4119_steer')
SEED = 4119
N_RAND = 5
ALPHAS = [-2.0, -1.0, 1.0, 2.0]
L_INS = [15, 20, 25]
MID = 20          # hs 索引 (= block 19 后残差), 与 P4118 anchors 一致
N_LAST = 40       # hs 索引末层 (block 39 后), qwen3-14b nl=40

# P4115 同一冻结材料 (56 对, aff 前 / neg 后)
import p4115_d4_xlayer as P115  # noqa: E402


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_batch(model, sents_chunk, inject=None):
    """P4115 capture 口径 + 可选注入. inject = (L_in, vec_t, alpha):
    block L_in-1 完成后在最后 token 位 xb += alpha*vec_t.
    返回 (s_mid (n,), s_last (n,), logits (n,V) fp32)."""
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
            hs_idx = b + 1
            if hs_idx == MID:
                s_mid = xb[ar, lp_t].float().cpu().numpy()
            if inject is not None and hs_idx == inject[0]:
                vec, alpha = inject[1], inject[2]
                upd = (alpha * vec.unsqueeze(0)).to(xb.dtype)
                xb[ar, lp_t] = xb[ar, lp_t] + upd
        s_last = xb[ar, lp_t].float().cpu().numpy()
        fin = xb[ar, lp_t].float()
        hn = model.decoder.norm(
            fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return s_mid, s_last, logits.cpu().numpy()


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 注入算术手例
    xb = np.array([[1.0, 2.0], [3.0, 4.0]])
    v = np.array([10.0, 0.0])
    xb2 = xb + 2.0 * v[None, :]
    assert np.allclose(xb2, [[21, 2], [23, 4]])
    log('trap-A inject arithmetic PASS')
    # trap-B: 投影 sd 手例
    pr = np.array([1.0, 1.0, 3.0, 3.0])
    sd = pr.std()
    assert abs(sd - 1.0) < 1e-9
    log('trap-B sd PASS')
    # trap-C: 材料
    texts, y = P115.build_materials()
    assert len(texts) == 112 and (y == 0).sum() == 56
    log('trap-C materials PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 句, L20 注入 alpha=+2sigma 近似: 用单位向量)')
    import torch
    from kv_bf_qwen14 import Engine
    texts, y = P115.build_materials()
    sub = texts[:4] + texts[-4:]
    model = Engine()
    rng = np.random.default_rng(SEED)
    v = torch.tensor(rng.standard_normal(model.width).astype(
        np.float32) / np.sqrt(model.width)).cuda()
    _, _, lg0 = forward_batch(model, sub)
    _, _, lg1 = forward_batch(model, sub, inject=(20, v, 5.0))

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p0, p1 = softmax(lg0), softmax(lg1)
    kls = [float((p0[i] * np.log(np.clip(p0[i], 1e-12, None) /
                                np.clip(p1[i], 1e-12, None))).sum())
           for i in range(len(sub))]
    log(f'smoke KL(rand vec x5 @L20): med={np.median(kls):.4f} '
        f'max={max(kls):.4f}')
    assert np.median(kls) > 0, 'intervention must change output'
    log('smoke PASS')


def run_main():
    import torch
    from kv_bf_qwen14 import Engine
    texts, y = P115.build_materials()
    model = Engine()
    n = len(texts)

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    # ---- baseline: 采 mid 层状态 + logits ----
    log('baseline begin')
    s_mid_all = np.zeros((n, model.width), dtype=np.float32)
    base_logits = np.zeros((n, 151936), dtype=np.float32)
    t0 = time.time()
    for st in range(0, n, 16):
        ch = texts[st:st + 16]
        sm, sl, lg = forward_batch(model, ch)
        s_mid_all[st:st + len(ch)] = sm
        base_logits[st:st + len(ch)] = lg
        log(f'baseline {st // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    d = s_mid_all[y == 0].mean(axis=0) - s_mid_all[y == 1].mean(axis=0)
    d = d / np.linalg.norm(d)
    pr = s_mid_all @ d
    a, b_ = pr[y == 0], pr[y == 1]
    va = ((a - a.mean()) ** 2).sum() / (len(a) - 1)
    vb_ = ((b_ - b_.mean()) ** 2).sum() / (len(b_) - 1)
    sigma = float(np.sqrt(((len(a) - 1) * va + (len(b_) - 1) * vb_) /
                          (len(a) + len(b_) - 2)))
    log(f'd_norm=1 sigma={sigma:.4f} t_mid={abs(a.mean() - b_.mean()) / sigma:.1f}')
    d_hat_t = torch.from_numpy(d.astype(np.float32)).cuda()
    base_p = softmax(base_logits)

    rng = np.random.default_rng(SEED)
    rand_vs = []
    for _ in range(N_RAND):
        v = rng.standard_normal(model.width)
        v = v / np.linalg.norm(v)
        rand_vs.append(torch.from_numpy(v.astype(np.float32)).cuda())

    conds = [(f'L{Li}_a{a_:+.0f}'.replace('.0', ''), Li, d_hat_t, a_)
             for Li in L_INS for a_ in ALPHAS]
    conds += [(f'L{Li}_rand{r}', Li, rand_vs[r], 2.0)
              for Li in L_INS for r in range(N_RAND)]
    log(f'conditions: {len(conds)}')

    sl_res = {}
    kl_res = {}
    t1 = time.time()
    done = 0
    for name, Li, vec, alpha in conds:
        sl_v = np.zeros(n)
        kl_v = np.zeros(n)
        for st in range(0, n, 16):
            ch = texts[st:st + 16]
            _, sl, lg = forward_batch(model, ch, inject=(Li, vec, alpha))
            prl = sl @ d
            sl_v[st:st + len(ch)] = prl
            q = softmax(lg)
            for r in range(len(ch)):
                pc = np.clip(base_p[st + r], 1e-12, None)
                qc = np.clip(q[r], 1e-12, None)
                kl_v[st + r] = float((pc * np.log(pc / qc)).sum())
        sl_res[name] = sl_v
        kl_res[name] = kl_v
        done += 1
        log(f'cond {done}/{len(conds)} {name}: '
            f'raw_mean_s={sl_v.mean():.3f} KL med={np.median(kl_v):.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    # baseline 末层投影 (需要一遍无注入前向的 sl — 从 d 定义不能直接推,
    # 重采一遍 baseline sl)
    base_sl = np.zeros(n)
    for st in range(0, n, 16):
        ch = texts[st:st + 16]
        _, sl, _ = forward_batch(model, ch)
        base_sl[st:st + len(ch)] = sl @ d
    log(f'baseline last proj: aff={base_sl[y == 0].mean():.3f} '
        f'neg={base_sl[y == 1].mean():.3f}')

    # ---- 门 ----
    from scipy.stats import spearmanr
    g1_layers = 0
    for Li in L_INS:
        xs, ys = [], []
        for a_ in ALPHAS:
            nm = f'L{Li}_a{a_:+.0f}'.replace('.0', '')
            xs.append(a_)
            ys.append(sl_res[nm].mean())
        rho = float(spearmanr(xs, ys).statistic)
        ok = rho >= 0.9 and ys[0] < ys[2] < ys[3] and ys[1] < ys[3]
        g1_layers += int(ok)
        log(f'G-S1 L{Li}: rho={rho:.3f} means={[round(v, 2) for v in ys]} '
            f'pass={ok}')
    g_s1 = g1_layers == len(L_INS)

    g2_ok = 0
    for Li in L_INS:
        nm = f'L{Li}_a+2'
        shift = abs(sl_res[nm].mean() - base_sl.mean())
        rmax = max(abs(sl_res[f'L{Li}_rand{r}'].mean() - base_sl.mean())
                   for r in range(N_RAND))
        g2_ok += int(shift > rmax)
        log(f'G-S2 L{Li}: shift={shift:.3f} rand_max={rmax:.3f} '
            f'pass={shift > rmax}')
    g_s2 = g2_ok == len(L_INS)

    g3_ok = 0
    for Li in L_INS:
        nm2 = f'L{Li}_a+2'
        nm1 = f'L{Li}_a+1'
        kl2 = float(np.median(kl_res[nm2]))
        kl1 = float(np.median(kl_res[nm1]))
        rmax = max(float(np.median(kl_res[f'L{Li}_rand{r}']))
                   for r in range(N_RAND))
        ok = kl2 > rmax and kl2 > kl1
        g3_ok += int(ok)
        log(f'G-S3 L{Li}: KL(+1)={kl1:.4f} KL(+2)={kl2:.4f} '
            f'rand_max={rmax:.4f} pass={ok}')
    g_s3 = g3_ok >= 2

    verdict = ('CAUSAL_DIRECTION' if g_s1 and g_s2 and g_s3 else
               'GEOMETRIC_ONLY' if g_s1 and g_s2 else 'FAIL')
    report = {
        'meta': {'phase': 4119, 'model': 'qwen3-14b', 'mid': MID,
                 'sigma': sigma, 'n_cond': len(conds),
                 't_mid_anchor': float(abs(a.mean() - b_.mean()) / sigma)},
        'gates': {'G_S1_monotone': g_s1, 'G_S2_geom_specific': g_s2,
                  'G_S3_output_specific': g_s3},
        'gate_detail': {'g1_layers': g1_layers, 'g2_layers': g2_ok,
                        'g3_layers': g3_ok},
        'baseline_last_proj': {'aff': float(base_sl[y == 0].mean()),
                               'neg': float(base_sl[y == 1].mean())},
        'cond_mean_shift': {k: float(v.mean() - pr.mean())
                            for k, v in sl_res.items()},
        'cond_medKL': {k: float(np.median(v)) for k, v in kl_res.items()},
        'verdict': verdict}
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
