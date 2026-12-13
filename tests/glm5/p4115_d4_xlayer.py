# P4115 = D4: 跨层维度追踪 — 极性维度在层间是否一致 (VISUAL_MEMO
# Phase CLXXXVII 2026-04-18 设计但未执行的欠账, 旧模型路径已失效)
# 升级点 (相对原设计):
#   1. 材料 24+8 对 -> 56 对 (112 句), 控制数据量不足风险
#   2. 全层追踪 (原设计只采样 ~6 层)
#   3. 标签置换 null (原 D4 无 null, Jaccard/cos 无显著性)
#   4. 三模型: qwen3-4b (原实验锚定) + qwen3-14b + glm4-9b (用户指定
#      本地模型, Engine 懒加载串行)
# 口径: 每句最后 token 位置的残差态 (原 'last' pooling), 逐层
# StandardScaler + LogisticRegression(C=1); 重要维度 = |w| top-K
# (K=50 原口径, K=10% d 稳健口径); 层间一致性 = top-K Jaccard +
# probe cos; null = 标签置换 30 次同管线。
# 门 (逐模型):
#   G-D4a: 相邻层 Jaccard(top50) 均值 > null 95 分位
#   G-D4b: 相邻层 |cos(w)| 均值 > null 95 分位
# 判决: STABLE_CARRIER(双过) / MIXED(单过) / REORGANIZED(双败)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4115_d4_xlayer')
SEED = 4115
TOPK = 50
K_FRAC = 0.10
N_PERM = 30
N_FOLD = 5

POLARITY_PAIRS = [
    ("The cat is here", "The cat is not here"),
    ("The dog is happy", "The dog is not happy"),
    ("The house is big", "The house is not big"),
    ("The phone is working", "The phone is not working"),
    ("The bridge is safe", "The bridge is not safe"),
    ("The star is visible", "The star is not visible"),
    ("The door was closed", "The door was not closed"),
    ("The child was playing", "The child was not playing"),
    ("I like the car", "I do not like the car"),
    ("She knows the answer", "She does not know the answer"),
    ("The river flows north", "The river does not flow north"),
    ("I understand the plan", "I do not understand the plan"),
    ("She likes the movie", "She does not like the movie"),
    ("The key works well", "The key does not work well"),
    ("The food tastes good", "The food does not taste good"),
    ("He can swim", "He cannot swim"),
    ("The bird will come", "The bird will not come"),
    ("The cloud disappeared", "The cloud did not disappear"),
    ("The flower has bloomed", "The flower has not bloomed"),
    ("The light shines bright", "The light does not shine bright"),
    ("The wind blows cold", "The wind does not blow cold"),
    ("The rain falls down", "The rain does not fall down"),
    ("The sun rises early", "The sun does not rise early"),
    ("The table holds weight", "The table does not hold weight"),
    ("The water is clean", "The water is not clean"),
    ("The machine works", "The machine does not work"),
    ("He can see", "He cannot see"),
    ("The plan was approved", "The plan was not approved"),
    ("She will come", "She will not come"),
    ("The road is open", "The road is not open"),
    ("The system is stable", "The system is not stable"),
    ("I trust the result", "I do not trust the result"),
    # --- P4115 新增 24 对 (同风格扩容) ---
    ("The garden looks lovely", "The garden does not look lovely"),
    ("The engine runs smoothly", "The engine does not run smoothly"),
    ("The answer is correct", "The answer is not correct"),
    ("The train arrives on time", "The train does not arrive on time"),
    ("The recipe tastes delicious", "The recipe does not taste delicious"),
    ("The teacher is patient", "The teacher is not patient"),
    ("The mountain is tall", "The mountain is not tall"),
    ("The laptop is fast", "The laptop is not fast"),
    ("The story makes sense", "The story does not make sense"),
    ("The glass is full", "The glass is not full"),
    ("The baby sleeps quietly", "The baby does not sleep quietly"),
    ("The meeting went well", "The meeting did not go well"),
    ("The team finished the project", "The team did not finish the project"),
    ("The window is clean", "The window is not clean"),
    ("The dog obeys commands", "The dog does not obey commands"),
    ("The market is crowded", "The market is not crowded"),
    ("She remembers the name", "She does not remember the name"),
    ("The printer has paper", "The printer does not have paper"),
    ("The soup smells great", "The soup does not smell great"),
    ("The floor feels warm", "The floor does not feel warm"),
    ("The plane lands safely", "The plane does not land safely"),
    ("The clock shows noon", "The clock does not show noon"),
    ("He follows the rules", "He does not follow the rules"),
    ("The city is quiet", "The city is not quiet"),
]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def cos_w(w1, w2):
    return float(np.dot(w1, w2) /
                 (np.linalg.norm(w1) * np.linalg.norm(w2) + 1e-10))


def build_materials():
    aff = [a for a, _ in POLARITY_PAIRS]
    neg = [n for _, n in POLARITY_PAIRS]
    y = np.array([0] * len(aff) + [1] * len(neg))
    return aff + neg, y


def probe_layer(X, y, seed, perm_labels=None):
    """返回 (cv_acc, w, top50, top10pct). perm_labels 覆盖 y 用于 null."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    yy = y if perm_labels is None else perm_labels
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
    try:
        acc = float(cross_val_score(clf, Xs, yy, cv=StratifiedKFold(
            N_FOLD, shuffle=True, random_state=seed),
            scoring='accuracy').mean())
    except Exception:
        acc = float('nan')
    clf.fit(Xs, yy)
    w = clf.coef_[0]
    imp = np.abs(w)
    d = len(w)
    top50 = set(np.argsort(-imp)[:TOPK].tolist())
    topk10 = set(np.argsort(-imp)[:max(1, int(d * K_FRAC))].tolist())
    return acc, w, top50, topk10


def analyze_states(name, hs, y):
    """hs: (n_layers+1, n, d) fp32. 全层 probe + 相邻层一致性 + null."""
    from scipy.stats import spearmanr  # noqa: F401 (口径占位)
    nl1, n, d = hs.shape
    log(f'[{name}] states {hs.shape}, probe all layers')
    res = {'layers': [], 'acc': [], 'top50': [], 'top10': [],
           'w_norm': [], 'w': []}
    t0 = time.time()
    for L in range(nl1):
        acc, w, t50, t10 = probe_layer(hs[L], y, SEED)
        res['layers'].append(L)
        res['acc'].append(acc)
        res['top50'].append(t50)
        res['top10'].append(t10)
        res['w'].append(w)
        res['w_norm'].append(float(np.linalg.norm(w)))
        if L % 8 == 0 or L == nl1 - 1:
            log(f'[{name}] L{L}: acc={acc:.3f} '
                f'elapsed={time.time() - t0:.0f}s')
    # 相邻层一致性 (真实)
    adj_j50 = [jaccard(res['top50'][i], res['top50'][i + 1])
               for i in range(nl1 - 1)]
    adj_j10 = [jaccard(res['top10'][i], res['top10'][i + 1])
               for i in range(nl1 - 1)]
    adj_cos = [cos_w(res['w'][i], res['w'][i + 1])
               for i in range(nl1 - 1)]
    # ---- null: 标签置换, 同管线 ----
    rng = np.random.default_rng(SEED)
    null_j50, null_cos = [], []
    for it in range(N_PERM):
        yperm = rng.permutation(y)
        tops, ws = [], []
        for L in range(nl1):
            _, w, t50, _ = probe_layer(hs[L], y, SEED,
                                       perm_labels=yperm)
            tops.append(t50)
            ws.append(w)
        null_j50.extend(jaccard(tops[i], tops[i + 1])
                        for i in range(nl1 - 1))
        null_cos.extend(abs(cos_w(ws[i], ws[i + 1]))
                        for i in range(nl1 - 1))
        log(f'[{name}] null perm {it + 1}/{N_PERM} '
            f'elapsed={time.time() - t0:.0f}s')
    q95_j = float(np.quantile(null_j50, 0.95))
    q95_c = float(np.quantile(null_cos, 0.95))
    m_j = float(np.mean(adj_j50))
    m_c = float(np.mean(np.abs(adj_cos)))
    g_a = m_j > q95_j
    g_b = m_c > q95_c
    verdict = ('STABLE_CARRIER' if g_a and g_b else
               'MIXED' if g_a or g_b else 'REORGANIZED')
    log(f'[{name}] G-D4a adjJ50 mean={m_j:.3f} null95={q95_j:.3f} '
        f'pass={g_a}')
    log(f'[{name}] G-D4b adj|cos| mean={m_c:.3f} null95={q95_c:.3f} '
        f'pass={g_b}')
    log(f'[{name}] VERDICT: {verdict}')
    return {
        'meta': {'model': name, 'n_layers': nl1 - 1, 'n_sent': n,
                 'd': d, 'n_pairs': n // 2, 'n_perm': N_PERM},
        'acc_by_layer': res['acc'],
        'adj_j50': adj_j50, 'adj_j10': adj_j10,
        'adj_cos': adj_cos,
        'null': {'j50_q95': q95_j, 'j50_mean': float(np.mean(null_j50)),
                 'abs_cos_q95': q95_c,
                 'abs_cos_mean': float(np.mean(null_cos))},
        'gates': {'G_D4a_stable_dims': g_a, 'G_D4b_stable_dir': g_b},
        'verdict': verdict}


def capture_hf(model_dir, texts):
    """qwen3-4b: HF 直接前向, output_hidden_states, 最后 token 位."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16).eval().cuda()
    nl = model.config.num_hidden_layers
    d = model.config.hidden_size
    hs_all = np.zeros((nl + 1, len(texts), d), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(texts):
            ids = tok.encode(s, add_special_tokens=False)
            inp = torch.tensor([ids], device='cuda')
            out = model(inp, output_hidden_states=True)
            for L in range(nl + 1):
                hs_all[L, i] = out.hidden_states[L][0, -1].float().cpu()
            if i % 24 == 0:
                log(f'[qwen3-4b] sent {i + 1}/{len(texts)} '
                    f'elapsed={time.time() - t0:.0f}s')
    del model
    torch.cuda.empty_cache()
    return hs_all


def capture_engine(engine_mod, texts):
    """qwen14/glm9: Engine 懒加载三明治前向, 最后 token 位逐层残差态."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    model = engine_mod.Engine()
    nl = engine_mod.N_LAYERS if hasattr(engine_mod, 'N_LAYERS') \
        else len(model.layers)
    d = model.width
    n = len(texts)
    hs_all = np.zeros((nl + 1, n, d), dtype=np.float32)
    pad = model.tok.pad_token_id
    t0 = time.time()
    with torch.no_grad():
        for st in range(0, n, 16):
            ch = texts[st:st + 16]
            nn = len(ch)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in ch]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            lp = width - 1
            assert bool(vb[:, lp].all()), 'last col must be real token'
            hs_all[0, st:st + nn] = model.decoder.embed_tokens(
                ids)[torch.arange(nn), torch.full((nn,), lp,
                                                  device='cuda')].float().cpu().numpy()
            xb_t = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb_t, pos)
            ar = torch.arange(nn, device='cuda')
            lp_t = torch.full((nn,), lp, device='cuda')
            for b in range(nl):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb_t, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    ao = layer.self_attn.o_proj(z)
                    pp = xb_t + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    xb_t = pp + mo
                hs_all[b + 1, st:st + nn] = xb_t[
                    ar, lp_t].float().cpu().numpy()
            log(f'[{engine_mod.__name__}] packet {st // 16 + 1}/'
                f'{(n + 15) // 16} elapsed={time.time() - t0:.0f}s')
    del model
    torch.cuda.empty_cache()
    return hs_all


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: jaccard/cos 手例
    assert abs(jaccard({1, 2, 3}, {2, 3, 4}) - 0.5) < 1e-9
    assert abs(cos_w(np.array([1., 0.]), np.array([1., 0.])) - 1) < 1e-9
    assert abs(cos_w(np.array([1., 0.]), np.array([0., 1.]))) < 1e-9
    log('trap-A jaccard/cos PASS')
    # trap-B: 标签置换杀探针 (合成可分数据)
    Xp = np.concatenate([rng.standard_normal((20, 40)) + 2,
                         rng.standard_normal((20, 40)) - 2])
    yp = np.array([0] * 20 + [1] * 20)
    acc, _, t50, _ = probe_layer(Xp, yp, SEED)
    assert acc > 0.8, acc
    acc0, _, _, _ = probe_layer(Xp, yp, SEED,
                                perm_labels=rng.permutation(yp))
    log(f'trap-B real acc={acc:.2f} perm acc={acc0:.2f}')
    assert acc0 < 0.7, acc0
    # trap-C: 材料
    texts, y = build_materials()
    assert len(texts) == 112 and len(y) == 112
    assert set(y) == {0, 1} and (y == 0).sum() == 56
    assert len(set(texts)) == 112, 'no duplicate sentences'
    log(f'trap-C materials 56 pairs / 112 sents PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (qwen3-4b, 8 句)')
    texts, y = build_materials()
    sub = texts[:4] + texts[-4:]
    hs = capture_hf(os.path.join(ROOT, 'models', 'hf', 'qwen3-4b'), sub)
    assert np.isfinite(hs).all() and hs.shape[0] > 30
    acc, _, _, _ = probe_layer(hs[-1], np.array([0, 0, 0, 0, 1, 1, 1, 1]),
                               SEED)
    log(f'smoke last-layer acc(8句)={acc:.2f} (参考性, 不设门)')
    log('smoke PASS')


def run_main():
    texts, y = build_materials()
    reports = {}
    # ---- 模型 1: qwen3-4b (原实验锚定) ----
    log('== model 1/3: qwen3-4b (HF bf16) ==')
    hs = capture_hf(os.path.join(ROOT, 'models', 'hf', 'qwen3-4b'), texts)
    reports['qwen3-4b'] = analyze_states('qwen3-4b', hs, y)
    np.save(os.path.join(RES, 'states_qwen3-4b.npy'), hs.astype(np.float16))
    del hs
    # ---- 模型 2: qwen3-14b (Engine) ----
    log('== model 2/3: qwen3-14b (Engine 懒加载) ==')
    import kv_bf_qwen14 as EQ
    hs = capture_engine(EQ, texts)
    reports['qwen3-14b'] = analyze_states('qwen3-14b', hs, y)
    np.save(os.path.join(RES, 'states_qwen3-14b.npy'), hs.astype(np.float16))
    del hs
    # ---- 模型 3: glm4-9b (Engine, 与 14b 串行) ----
    log('== model 3/3: glm4-9b (Engine 懒加载) ==')
    import kv_bf_glm9 as EG
    hs = capture_engine(EG, texts)
    reports['glm4-9b'] = analyze_states('glm4-9b', hs, y)
    np.save(os.path.join(RES, 'states_glm4-9b.npy'), hs.astype(np.float16))
    del hs
    # ---- 汇总 ----
    summary = {k: {'verdict': v['verdict'],
                   'gates': v['gates'],
                   'null': v['null'],
                   'adj_j50_mean': float(np.mean(v['adj_j50'])),
                   'adj_cos_absmean': float(np.mean(
                       np.abs(v['adj_cos'])))}
               for k, v in reports.items()}
    json.dump({'summary': summary, 'full': reports},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('summary: ' + json.dumps({k: v['verdict']
                                  for k, v in summary.items()}))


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
