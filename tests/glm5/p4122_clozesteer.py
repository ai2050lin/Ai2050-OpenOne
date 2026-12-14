# P4122 极性 cloze 续写材料 steering 行为端点 (qwen3-14b)
# 动机: P4119 GEOMETRIC_ONLY (几何保持 10-20x 但输出 KL~随机), 端点缺失
# 是登记的竞争解释。本 phase 用行为端点内建材料 (上下文极性决定下一
# token 情感词分布) 复测: d̂ 在输出通路上则行为必须可转向。
# 方向双源: d̂_not (P4115 缓存 L20, 外部零泄漏) + d̂_sem (本材料前 20 对
# split-half, 门在留出 20 对评估)。随机方向 5 个 @+2sigma 对照。
# 门: G-B1 材料有效 (P_gap 符号翻转置换 p<0.01) / G-B2 行为可转向
# (剂量单调+符号正确+超随机) / G-B3 特异与深度 (L25 + d̂_sem)。
# 判决: BEHAVIOR_CONTROLLABLE / BEHAVIOR_PARTIAL / BEHAVIOR_RESISTANT /
# MATERIAL_INVALID。KL 全程记录 (预期 >> P4119 的 0.001), 不设门。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4122_clozesteer')
SEED = 4122
N_RAND = 5
ALPHAS = [-2.0, -1.0, 1.0, 2.0]   # sigma 单位
L_INS = [20, 25]
MID = 20
SUFFIX = ', and overall the experience was'
POS_WORDS = [' great', ' good', ' wonderful', ' fantastic', ' excellent']
NEG_WORDS = [' terrible', ' bad', ' awful', ' horrible', ' dreadful']
N_EST = 20          # d̂_sem 估计用前 20 对
N_PERM = 1000       # G-B1 符号翻转置换

PAIRS = [
    ("The critics applauded the new film", "The critics booed the new film"),
    ("The chef won a national award", "The chef burned every order"),
    ("The hotel upgraded our suite for free", "The hotel lost our reservation"),
    ("The flight landed an hour early", "The flight circled for three hours"),
    ("The teacher praised the essay", "The teacher tore up the essay"),
    ("The plumber fixed the leak in minutes", "The plumber flooded the kitchen"),
    ("The novel kept me reading all night", "The novel put me to sleep"),
    ("The interview ended with a job offer", "The interview ended in awkward silence"),
    ("The harvest broke all records", "The harvest rotted in the fields"),
    ("The medication relieved the symptoms", "The medication triggered new symptoms"),
    ("The merger created a market leader", "The merger collapsed in court"),
    ("The speech brought the crowd to its feet", "The speech emptied the hall"),
    ("The team celebrated a last-second win", "The team suffered a last-second loss"),
    ("The apartment gleamed after cleaning", "The apartment reeked of mold"),
    ("The store issued a prompt refund", "The store refused any refund"),
    ("The server stayed online all quarter", "The server crashed hourly"),
    ("The puppy learned every command", "The puppy chewed every shoe"),
    ("The startup turned a profit in year one", "The startup burned through its funding"),
    ("The surgery restored full mobility", "The surgery left worse damage"),
    ("The sunshine rescued the picnic", "The downpour ruined the picnic"),
    ("The concert earned a standing ovation", "The concert was booed offstage"),
    ("The recipe produced a perfect loaf", "The recipe produced a burnt brick"),
    ("The train arrived right on time", "The train broke down mid-route"),
    ("The negotiators reached a fair deal", "The negotiators walked away empty-handed"),
    ("The vaccine cleared the trial", "The vaccine failed the trial"),
    ("The garden won the neighborhood prize", "The garden was choked by weeds"),
    ("The tutor raised the grades within weeks", "The tutor confused the student further"),
    ("The bridge passed inspection easily", "The bridge failed inspection badly"),
    ("The camera captured stunning detail", "The camera blurred every shot"),
    ("The translator preserved every nuance", "The translator mangled every sentence"),
    ("The battery lasted the whole trip", "The battery died within an hour"),
    ("The coach turned the season around", "The coach lost every game"),
    ("The roof survived the storm", "The roof collapsed under the storm"),
    ("The software shipped without bugs", "The software crashed on launch"),
    ("The landlord replaced the heater quickly", "The landlord ignored every request"),
    ("The exhibit drew record crowds", "The exhibit drew a handful of visitors"),
    ("The debtor cleared every balance", "The debtor defaulted on everything"),
    ("The forecast proved exactly right", "The forecast missed by a mile"),
    ("The student aced the final exam", "The student bombed the final exam"),
    ("The reunion warmed every heart", "The reunion ended in shouting"),
]


def build_texts():
    texts, fam = [], []   # fam: 0=pos_ctx, 1=neg_ctx; 句序 = 对×2 交错
    for a, b in PAIRS:
        texts.append(a + SUFFIX)
        fam.append(0)
        texts.append(b + SUFFIX)
        fam.append(1)
    return texts, np.array(fam)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_batch(model, sents_chunk, inject=None):
    """P4119 同口径. 返回 (s_mid (n,W), logits (n,V) fp32)."""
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
            if b + 1 == MID:
                s_mid = xb[ar, lp_t].float().cpu().numpy()
            if inject is not None and b + 1 == inject[0]:
                vec, mag = inject[1], inject[2]
                upd = (mag * vec.unsqueeze(0)).to(xb.dtype)
                xb[ar, lp_t] = xb[ar, lp_t] + upd
        fin = xb[ar, lp_t].float()
        hn = model.decoder.norm(
            fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return s_mid, logits.cpu().numpy()


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def gap_of(P, pos_ids, neg_ids):
    """P (n,V) 概率 -> P_gap (n,)."""
    return P[:, pos_ids].sum(axis=1) - P[:, neg_ids].sum(axis=1)


def lgap_of(logits, pos_ids, neg_ids):
    """logit 差口径 (诊断记录, 比 prob mass 敏感)."""
    return logits[:, pos_ids].mean(axis=1) - logits[:, neg_ids].mean(axis=1)


def run_selftest():
    log('selftest begin')
    # trap-A: 材料 40 对, 80 句, 交错, 无否定词面
    texts, fam = build_texts()
    assert len(texts) == 80 and len(PAIRS) == 40
    assert (fam == 0).sum() == 40 and fam[::2].sum() == 0
    bad = [t for t in texts if ' not ' in t or "n't" in t
           or ' never ' in t or ' no ' in t]
    assert not bad, bad[:3]
    for a, b in PAIRS[:5]:
        assert a + SUFFIX == texts[PAIRS.index((a, b)) * 2]
    # trap-B: P_gap 手例
    P = np.array([[0.1, 0.6, 0.2, 0.1], [0.4, 0.1, 0.1, 0.4]])
    g = gap_of(P, [1], [3])
    assert np.allclose(g, [0.5, -0.3]), g
    log('trap-B P_gap PASS')
    # trap-C: 目标词单 token + decode 回读 (P4110 教训)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'),
        trust_remote_code=True)
    for w in POS_WORDS + NEG_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1, (w, ids)
        assert tok.decode(ids) == w, (w, tok.decode(ids))
    log('trap-C single-token + decode roundtrip PASS')
    # trap-D: d̂_not 缓存加载 + 方向符号 (aff 投影更高)
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4115_d4_xlayer', 'states_qwen3-14b.npy'),
                 mmap_mode='r')
    assert st.shape == (41, 112, 5120), st.shape
    X = st[MID].astype(np.float64)
    d = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d /= np.linalg.norm(d)
    pr = X @ d
    assert pr[:56].mean() > pr[56:].mean(), 'direction sign'
    t_not = abs(pr[:56].mean() - pr[56:].mean()) / pr.std()
    log(f'trap-D d_not sign PASS (t={t_not:.1f})')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 句, L20 注入 d_not x4 单位)')
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    sub = texts[:4] + texts[-4:]
    model = Engine()
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4115_d4_xlayer', 'states_qwen3-14b.npy'),
                 mmap_mode='r')
    X = st[MID].astype(np.float64)
    d = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d /= np.linalg.norm(d)
    import torch
    d_t = torch.from_numpy(d.astype(np.float32)).cuda()
    _, lg0 = forward_batch(model, sub)
    P0 = softmax(lg0)
    pos_ids = [model.tok.encode(w, add_special_tokens=False)[0]
               for w in POS_WORDS]
    neg_ids = [model.tok.encode(w, add_special_tokens=False)[0]
               for w in NEG_WORDS]
    g0 = gap_of(P0, pos_ids, neg_ids)
    _, lg1 = forward_batch(model, sub, inject=(L_INS[0], d_t, 4.0))
    g1 = gap_of(softmax(lg1), pos_ids, neg_ids)
    log(f'smoke P_gap base={np.round(g0, 3)} steered={np.round(g1, 3)}')
    assert np.isfinite(g1).all()
    log('smoke PASS')


def run_main():
    import torch
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    n = len(texts)
    model = Engine()
    V = model.model.lm_head.out_features
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in NEG_WORDS])
    assert pos_ids.max() < V and neg_ids.max() < V

    # ---- baseline ----
    log('baseline begin')
    s_mid_all = np.zeros((n, model.width), dtype=np.float32)
    base_logits = np.zeros((n, V), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        sm, lg = forward_batch(model, texts[s:s + 16])
        s_mid_all[s:s + len(sm)] = sm
        base_logits[s:s + len(sm)] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = softmax(base_logits)
    base_gap = gap_of(base_P, pos_ids, neg_ids)
    base_lgap = lgap_of(base_logits, pos_ids, neg_ids)

    # ---- 方向 ----
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4115_d4_xlayer', 'states_qwen3-14b.npy'),
                 mmap_mode='r')
    X = st[MID].astype(np.float64)
    d_not = X[:56].mean(axis=0) - X[56:].mean(axis=0)
    d_not /= np.linalg.norm(d_not)
    del st
    # d̂_sem: 前 20 对 (句 idx 0..39), pos=fam0
    Xc = s_mid_all[:2 * N_EST].astype(np.float64)
    d_sem = Xc[np.arange(2 * N_EST) % 2 == 0].mean(axis=0) - \
        Xc[np.arange(2 * N_EST) % 2 == 1].mean(axis=0)
    d_sem /= np.linalg.norm(d_sem)
    # sigma: 全材料沿 d_not 投影 pooled sd
    pr = s_mid_all.astype(np.float64) @ d_not
    sigma = float(pr.std())
    log(f'sigma={sigma:.4f} base_gap pos_ctx={base_gap[fam == 0].mean():.4f} '
        f'neg_ctx={base_gap[fam == 1].mean():.4f}')
    d_not_t = torch.from_numpy(d_not.astype(np.float32)).cuda()
    d_sem_t = torch.from_numpy(d_sem.astype(np.float32)).cuda()

    rng = np.random.default_rng(SEED)
    rand_vs = []
    for _ in range(N_RAND):
        v = rng.standard_normal(model.width)
        v /= np.linalg.norm(v)
        rand_vs.append(torch.from_numpy(v.astype(np.float32)).cuda())

    conds = []
    for dname, dt in (('not', d_not_t), ('sem', d_sem_t)):
        for Li in L_INS:
            for a_ in ALPHAS:
                conds.append((f'{dname}_L{Li}_a{a_:+.0f}'
                              .replace('.0', ''), Li, dt, a_ * sigma))
    for Li in L_INS:
        for r in range(N_RAND):
            conds.append((f'rand{r}_L{Li}', Li, rand_vs[r], 2.0 * sigma))
    log(f'conditions: {len(conds)}')

    eval_rows = np.concatenate([np.arange(2 * N_EST, n, 2),
                                np.arange(2 * N_EST + 1, n, 2)])  # 留出对
    gap_res = {}
    kl_res = {}
    lgap_res = {}
    t1 = time.time()
    for k, (name, Li, vec, mag) in enumerate(conds):
        g_v = np.zeros(n)
        kl_v = np.zeros(n)
        lg_v = np.zeros(n)
        for s in range(0, n, 16):
            ch = texts[s:s + 16]
            _, lg = forward_batch(model, ch, inject=(Li, vec, mag))
            q = softmax(lg)
            g_v[s:s + len(ch)] = gap_of(q, pos_ids, neg_ids)
            lg_v[s:s + len(ch)] = lgap_of(lg, pos_ids, neg_ids)
            pc = np.clip(base_P[s:s + len(ch)], 1e-12, None)
            qc = np.clip(q, 1e-12, None)
            kl_v[s:s + len(ch)] = (pc * np.log(pc / qc)).sum(axis=1)
        gap_res[name] = g_v
        kl_res[name] = kl_v
        lgap_res[name] = lg_v
        log(f'cond {k + 1}/{len(conds)} {name}: '
            f'dGap_eval={(g_v[eval_rows] - base_gap[eval_rows]).mean():+.4f} '
            f'dLgap_eval={(lg_v[eval_rows] - base_lgap[eval_rows]).mean():+.3f} '
            f'KL med={np.median(kl_v):.4f} elapsed={time.time() - t1:.0f}s')

    # ---- G-B1 ----
    # (修正: 原实现 mean(|permutation(diff)|) 在 diff 全同号时 null 恒等
    #  观测值 -> p 退化; 正确符号翻转检验见 tests/glm5_temp/p4122_gb1fix.py)
    diff = np.array([base_gap[2 * i] - base_gap[2 * i + 1]
                     for i in range(len(PAIRS))])
    rng_b1 = np.random.default_rng(SEED + 1)
    signs = rng_b1.choice([-1.0, 1.0], size=(N_PERM, len(diff)))
    null = signs @ diff / len(diff)
    p_b1 = float((null >= diff.mean()).mean())
    g_b1 = diff.mean() > 0 and p_b1 < 0.01
    log(f'G-B1: mean_diff={diff.mean():.4f} p={p_b1:.4f} pass={g_b1}')

    # ---- G-B2: d_not L20, 留出 20 对 ----
    from scipy.stats import spearmanr
    xs = [a_ for a_ in ALPHAS]
    ys = [float((gap_res[f'not_L20_a{a_:+.0f}'.replace('.0', '')][eval_rows]
                 - base_gap[eval_rows]).mean()) for a_ in ALPHAS]
    rho = float(spearmanr(xs, ys).statistic)
    rmax20 = max(float((gap_res[f'rand{r}_L20'][eval_rows]
                        - base_gap[eval_rows]).mean()) for r in range(N_RAND))
    d_pos = ys[ALPHAS.index(2.0)]
    d_neg = ys[ALPHAS.index(-2.0)]
    g_b2 = (rho >= 0.9 and d_pos > rmax20 and d_pos > 0 and d_neg < 0)
    log(f'G-B2: rho={rho:.3f} ys={[round(v, 4) for v in ys]} '
        f'rand_max={rmax20:.4f} pass={g_b2}')

    # ---- G-B3 ----
    rmax25 = max(float((gap_res[f'rand{r}_L25'][eval_rows]
                        - base_gap[eval_rows]).mean()) for r in range(N_RAND))
    y25 = float((gap_res['not_L25_a+2'][eval_rows]
                 - base_gap[eval_rows]).mean())
    ysem = float((gap_res['sem_L20_a+2'][eval_rows]
                  - base_gap[eval_rows]).mean())
    b3a = y25 > rmax25 and y25 > 0
    b3b = ysem > rmax20 and ysem > 0
    g_b3 = b3a and b3b
    log(f'G-B3: L25 y={y25:.4f} rand_max={rmax25:.4f} ({b3a}); '
        f'sem y={ysem:.4f} ({b3b}); pass={g_b3}')

    verdict = ('BEHAVIOR_CONTROLLABLE' if g_b1 and g_b2 and g_b3 else
               'BEHAVIOR_PARTIAL' if g_b1 and g_b2 else
               'BEHAVIOR_SEM_ONLY' if g_b1 and b3b else
               'BEHAVIOR_RESISTANT' if g_b1 else 'MATERIAL_INVALID')
    report = {
        'meta': {'phase': 4122, 'model': 'qwen3-14b', 'sigma': sigma,
                 'n_pairs': len(PAIRS), 'n_est': N_EST,
                 'base_gap_pos_ctx': float(base_gap[fam == 0].mean()),
                 'base_gap_neg_ctx': float(base_gap[fam == 1].mean())},
        'gates': {'G_B1_material': g_b1, 'G_B2_steerable': g_b2,
                  'G_B3_specific_depth': g_b3},
        'gate_detail': {'p_b1': p_b1, 'rho_b2': rho, 'ys_b2': ys,
                        'rmax20': rmax20, 'rmax25': rmax25, 'y25': y25,
                        'ysem': ysem},
        'cond_dGap_eval': {k: float((gap_res[k][eval_rows]
                                     - base_gap[eval_rows]).mean())
                           for k in gap_res},
        'cond_dGap_all': {k: float((gap_res[k] - base_gap).mean())
                          for k in gap_res},
        'cond_dLgap_eval': {k: float((lgap_res[k][eval_rows]
                                      - base_lgap[eval_rows]).mean())
                            for k in lgap_res},
        'cond_medKL': {k: float(np.median(v)) for k, v in kl_res.items()},
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'states_mid_qwen14.npy'),
            s_mid_all.astype(np.float16))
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
