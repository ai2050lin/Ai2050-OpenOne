# P4108 gemma 判别信息真实载体定位
# 背景: P4093 末段 gap 显著但类间不共享 (cos 0.064), P4104 去投影双子群
# 均改善 (干扰方向), P4097 注入有效剂量单调 —— 线性 gap 方向非载体。
# 本 phase 检验: 类判别信息是否存在于 (a) 分布式线性组合 (多方向子空间,
# 均值差方向无效但线性可分) 或 (b) 纯非线性路径。
# 方法: 逐层 5-fold ridge 判别 (手写, cho 分解加速置换), 标签置换 null;
# 能量谱 top-k 集中度 (分布式 vs 单维); 探针方向与 gap 方向 cos。
# G-L1 深带 L26-38 >=3 层 CV acc - null acc >= 0.15 且 perm p<0.01
#      -> LINEAR_SEPARABLE
# G-L2 real top-64 维能量占比 < null 50 分位 -> DISTRIBUTIVE
# G-L3 top-1 探针方向与各类 gap cos (记录, 无门)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4093_gaxis as P93           # noqa: E402  (gemma 216 句材料)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4108_gcarr')
N_LAYERS = 34
BATCH = 24
N_FOLD = 5
LAM = 1.0                            # ridge λ (预注册)
N_PERM = 50
GATE_ACC = 0.15
GATE_P = 0.01
GATE_NLAYER = 3
DEEP_L = list(range(24, 34))
SEED = 4108


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def ridge_cv_acc(X, y, folds, lam=LAM):
    """5-fold ridge 判别准确率 (手写). X (n,d) fp64, y in {-1,+1}.
    返回 (acc, w_full) —— w_full 用全数据拟合 (能量谱/方向用)."""
    n, d = X.shape
    correct = 0
    for f, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        Xtr = X[tr] - X[tr].mean(axis=0, keepdims=True)
        ytr = y[tr]
        A = Xtr.T @ Xtr + lam * np.eye(d)
        w = np.linalg.solve(A, Xtr.T @ ytr)
        Xte = X[te] - X[tr].mean(axis=0, keepdims=True)
        pred = np.sign(Xte @ w)
        correct += int((pred == y[te]).sum())
    w_full = np.linalg.solve(
        (X - X.mean(axis=0, keepdims=True)).T @ (X - X.mean(axis=0,
                                                        keepdims=True))
        + lam * np.eye(d),
        (X - X.mean(axis=0, keepdims=True)).T @ y)
    return correct / n, w_full


def ridge_cv_perm_batch(X, y, folds, ys_perm, lam=LAM):
    """对同一 X 的多个置换标签批量算 CV acc (X^T X 每 fold 一次)."""
    n, d = X.shape
    out = np.zeros(len(ys_perm))
    # 预分解每 fold
    facs = []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        Xtr = X[tr] - X[tr].mean(axis=0, keepdims=True)
        A = Xtr.T @ Xtr + lam * np.eye(d)
        L = np.linalg.cholesky(A)
        facs.append((tr, Xtr, L, X[te], y[te], te))
    for bi, yp in enumerate(ys_perm):
        correct = 0
        for tr, Xtr, L, Xte, yte, te_ in facs:
            # 前代+回代解 A w = Xtr^T yp
            rhs = Xtr.T @ yp[tr]
            z = np.linalg.solve(L, rhs)          # 前代 (L lower)
            w = np.linalg.solve(L.T, z)          # 回代
            pred = np.sign((Xte - Xtr.mean(axis=0, keepdims=True)) @ w)
            correct += int((pred == yp[te_]).sum())
        out[bi] = correct / n
    return out


def energy_topk(w, k):
    """|w| top-k 维能量占比 (预中心化无关)."""
    aw = np.abs(w)
    aw = np.sort(aw)[::-1]
    return float((aw[:k] ** 2).sum() / (aw ** 2).sum() + 1e-30)


def cond_from_keys(keys):
    """ISA/BASE 标签: key 首段以 ISA 结尾 (P93 cls_rows 同口径;
    P93.load_materials 的 '|ISA|' 判断恒 False, 禁用)."""
    return np.array([1 if k.split('|')[0].endswith('ISA') else 0
                     for k in keys], dtype=bool)


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 合成两类均值差 -> CV acc 高; 标签置换 -> chance
    n, d = 102, 30
    X = rng.standard_normal((n, d))
    y = np.array([-1] * (n // 2) + [1] * (n - n // 2))
    X[:n // 2] += rng.standard_normal(d) * 0.8
    folds = [np.arange(f, n, N_FOLD) for f in range(N_FOLD)]
    acc, w = ridge_cv_acc(X, y, folds)
    assert acc >= 0.8, f'trap-A real acc={acc}'
    perms = [rng.permutation(y) for _ in range(20)]
    accs = ridge_cv_perm_batch(X, y, folds, perms)
    assert abs(accs.mean() - 0.5) < 0.15, f'trap-A null {accs.mean()}'
    log(f'trap-A real acc={acc:.2f} null acc={accs.mean():.2f} PASS')
    # trap-B: 纯噪声 -> acc≈chance
    Xn = rng.standard_normal((n, d))
    acc_n, _ = ridge_cv_acc(Xn, y, folds)
    assert 0.35 <= acc_n <= 0.65, f'trap-B noise acc={acc_n}'
    log(f'trap-B noise acc={acc_n:.2f} PASS')
    # trap-C: 能量谱机器 (w=[3,1,1,...] top-2 应主导)
    w2 = np.zeros(10)
    w2[0] = 3.0
    w2[1] = w2[2] = 1.0
    w2[3:] = 0.01
    e2 = energy_topk(w2, 2)
    e3 = energy_topk(w2, 3)
    assert 0.85 < e2 < 0.95 and e3 > 0.99, f'trap-C e2={e2} e3={e3}'
    # trap-D: 材料完整 + cond 非退化 (P4097 教训: delta 非零)
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        P93.load_materials()
    cond = cond_from_keys(keys)
    assert len(keys) == 216 and set(np.unique(cond)) == {0, 1}
    assert 30 <= cond.sum() <= 186
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences, 4 layers, pipeline)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        P93.load_materials()
    sub = list(range(8))
    import torch
    from kv_bf_gemma3 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(sents[i], add_special_tokens=False)
                for i in sub]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    r1 = width - 2
    d = model.decoder.embed_tokens.weight.shape[1]
    states = np.zeros((4, 8, d), dtype=np.float32)
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    with t.no_grad():
        for b in range(4):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(8, width, -1)
                pp = xb + layer.post_attention_layernorm(
                    layer.self_attn.o_proj(z))
                h = layer.pre_feedforward_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                out = pp + layer.post_feedforward_layernorm(
                    layer.mlp.down_proj(hh))
            states[b] = out[range(8), r1].float().cpu().numpy()
            xb = out
    model.close()
    assert np.isfinite(states).all()
    y = np.where(cond_from_keys(keys)[sub], 1.0, -1.0)
    folds = [np.arange(f, 8, N_FOLD) for f in range(N_FOLD)]
    acc, w = ridge_cv_acc(states[3].astype(np.float64), y, folds)
    assert np.isfinite(w).all()
    log(f'smoke acc={acc:.2f} PASS')


def run_main():
    log('main begin (gemma-3-4b, 216 sentences, all-layer ridge CV)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        P93.load_materials()
    n = len(sents)
    import torch
    from kv_bf_gemma3 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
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
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    h = layer.pre_feedforward_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
                states[b, st_:st_ + nn] = \
                    out[range(nn), r1].float().cpu().numpy()
                xb = out
        done += nn
        el = time.time() - t0
        log(f'packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
            f'done={done}/{n} elapsed={el:.0f}s '
            f'eta={el * (n - done) / done:.0f}s')
    model.close()
    log('forward done, ridge CV begin')
    assert np.isfinite(states).all()
    cond = cond_from_keys(keys)
    y = np.where(cond, 1.0, -1.0)
    folds = [np.arange(f, n, N_FOLD) for f in range(N_FOLD)]
    rng = np.random.default_rng(SEED)
    y_perms = [rng.permutation(y) for _ in range(N_PERM)]
    curve = {}
    deep_hits = []
    for L in range(N_LAYERS):
        X = states[L].astype(np.float64)
        acc_real, w = ridge_cv_acc(X, y, folds)
        accs_null = ridge_cv_perm_batch(X, y, folds, y_perms)
        mu, sd = accs_null.mean(), accs_null.std() + 1e-12
        pz = (acc_real - mu) / sd
        p = float((accs_null >= acc_real).mean())
        e64_real = energy_topk(w, 64)
        e64_null = [energy_topk(wk, 64) for wk in [
            np.linalg.solve(
                (X - X.mean(axis=0, keepdims=True)).T @ (X - X.mean(
                    axis=0, keepdims=True)) + LAM * np.eye(d),
                (X - X.mean(axis=0, keepdims=True)).T @ yp)
            for yp in y_perms[:5]]]
        e64_null50 = float(np.median(e64_null))
        # gap 方向 cos (L 深带时算)
        cos_max = None
        if L in DEEP_L:
            hn = X.mean(axis=0)
            cos_list = []
            for c in classes:
                isa, base = cls_rows[c]
                g = X[isa].mean(axis=0) - X[base].mean(axis=0)
                gn = g / (np.linalg.norm(g) + 1e-12)
                wn = w / (np.linalg.norm(w) + 1e-12)
                cos_list.append(abs(float(gn @ wn)))
            cos_max = max(cos_list)
        curve[L] = {'acc': round(acc_real, 4), 'null_acc': round(mu, 4),
                    'perm_z': round(float(pz), 2), 'p': p,
                    'e64_real': round(e64_real, 4),
                    'e64_null50': round(e64_null50, 4),
                    'gap_cos_max': None if cos_max is None
                    else round(cos_max, 3)}
        hit = (acc_real - mu >= GATE_ACC and p < GATE_P)
        if L in DEEP_L and hit:
            deep_hits.append(L)
        log(f'L{L}: acc={acc_real:.3f} null={mu:.3f} z={pz:.1f} '
            f'p={p:.3f} e64={e64_real:.3f}/{e64_null50:.3f}'
            + (f' gcos={cos_max:.2f}' if cos_max is not None else ''))
    g_l1 = len(deep_hits) >= GATE_NLAYER
    # G-L2: 深带可分层 e64_real < e64_null50 (分布式)
    distrib_layers = [L for L in DEEP_L
                      if curve[L]['acc'] - curve[L]['null_acc']
                      >= GATE_ACC
                      and curve[L]['e64_real'] < curve[L]['e64_null50']]
    g_l2 = len(distrib_layers) >= GATE_NLAYER if g_l1 else False
    log(f'G-L1 deep hits={len(deep_hits)} pass={g_l1}')
    log(f'G-L2 distributive layers={len(distrib_layers)} pass={g_l2}')
    if not g_l1:
        verdict = 'NONLINEAR_ONLY'
    elif g_l2:
        verdict = 'DISTRIBUTIVE_LINEAR'
    else:
        verdict = 'LOWDIM_LINEAR'
    log(f'VERDICT: {verdict}')
    report = {'meta': {'phase': 4108, 'model': 'gemma-3-4b', 'n': n,
                       'lam': LAM, 'n_perm': N_PERM, 'n_fold': N_FOLD},
              'curve': {str(L): curve[L] for L in range(N_LAYERS)},
              'summary': {'deep_hits': deep_hits,
                          'distrib_layers': distrib_layers},
              'gates': {'G_L1_linear_separable': bool(g_l1),
                        'G_L2_distributive': bool(g_l2)},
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
