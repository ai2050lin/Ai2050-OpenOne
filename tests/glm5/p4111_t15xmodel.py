# P4111 T15 跨模型普查: GLM/qwen14 类判别 ridge CV 同口径 (纯 CPU 缓存)
# 背景: T15 (v1.4) 存在性向量 [GLM=UNKNOWN, qwen=UNKNOWN, gemma=PRESENT]。
# 可证伪条件原文: GLM/qwen 同口径 ridge CV 普查显示判别信息集中于低维
# (e64 显著高于 null) -> 分布式承载为 gemma 特有; 否则分布式=跨模型共性。
# 方法: 与 P4108 同一统计口径 (ridge λ=1.0, 5-fold, 标签置换 null,
# e64 能量集中度, gap cos), 但求解改对偶形式 (n=216 << d=5120):
#   w = Xc^T (Xc Xc^T + λI)^{-1} y  ≡  (Xc^T Xc + λI)^{-1} Xc^T y (恒等)
# 每 fold 只分解 216×216 核矩阵, 千倍提速。selftest 含 dual≡primal 断言。
# 状态用冻结缓存:
#   qwen14 = p4023/states_qwen14.npy (40,216,5120)
#   glm9   = p4020/states_all_layers.npy (40,216,4096)
# G-T15a 深带 (L26-38) >=3 层 acc-null>=0.15 且 p<0.01 -> LINEAR_SEPARABLE
# G-T15b 可分层层的 e64_real < e64_null50 -> DISTRIBUTIVE
# 记录: 探针 w 与各类 gap cos (无门); 三模型对比表 (gemma 用 P4108 原值)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

import p4084_qwrite as P84            # noqa: E402  (材料)
import p4108_gcarr as P8108           # noqa: E402  (ridge 机器, 修复版)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4111_t15xmodel')
ST_QWEN = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4023_xmodel_frame',
                       'states_qwen14.npy')
ST_GLM = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4020_cone_src',
                      'states_all_layers.npy')
N_FOLD = 5
N_PERM = 50
GATE_ACC = 0.15
GATE_P = 0.01
GATE_NLAYER = 3
DEEP_L = list(range(26, 39))
SEED = 4111
MODELS = [('qwen14', ST_QWEN, 5120), ('glm9', ST_GLM, 4096)]
# P4108 gemma 冻结值 (报告引用, 用于对比表)
GEMMA_REF = {'deep_acc_range': [0.86, 0.97], 'cos_range': [0.34, 0.41],
             'e64_vs_null': 'real≈null50'}


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def ridge_dual_cv(X, ys, folds, lam=P8108.LAM):
    """对偶形式 5-fold ridge CV, 批量标签.
    X (n,d), ys: list of 标签向量. 返回 list[float] acc (与 ys 对齐).
    数学上与 P8108.ridge_cv_acc 恒等 (对偶恒等式)."""
    n = X.shape[0]
    out = np.zeros(len(ys))
    facs = []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        Xtr = X[tr] - X[tr].mean(axis=0, keepdims=True)
        K = Xtr @ Xtr.T + lam * np.eye(len(tr))
        Xte = X[te] - X[tr].mean(axis=0, keepdims=True)
        Kte = Xte @ Xtr.T                      # (nt, ntr)
        facs.append((tr, K, Kte, te))
    for bi, yp in enumerate(ys):
        correct = 0
        for tr, K, Kte, te in facs:
            alpha = np.linalg.solve(K, yp[tr])
            pred = np.sign(Kte @ alpha)
            correct += int((pred == yp[te]).sum())
        out[bi] = correct / n
    return out


def ridge_dual_w(X, y, lam=P8108.LAM):
    """全数据对偶 ridge 权重 w (d,) — 与 primal 全数据拟合恒等."""
    Xc = X - X.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T + lam * np.eye(X.shape[0])
    alpha = np.linalg.solve(K, y)
    return Xc.T @ alpha


def cls_rows_of(idx, e2c, c2g, ce, classes):
    """每类 ISA/BASE 行号 (P84.load_axis 同口径)."""
    rows = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
        rows[c] = (np.array(isa), np.array(base))
    return rows


def run_model(name, st_path, d_model, m, keys, idx, e2c, c2g, classes, ce):
    cond = P8108.cond_from_keys(keys)
    y = np.where(cond, 1.0, -1.0)
    n = len(keys)
    assert n == 216 and abs(y).sum() == n
    st = np.load(st_path, mmap_mode='r')
    nl, ns, d = st.shape
    assert ns == n and d == d_model, (st.shape, d_model)
    log(f'[{name}] states {st.shape}')
    folds = [np.arange(f, n, N_FOLD) for f in range(N_FOLD)]
    rng = np.random.default_rng(SEED)
    y_perms = [rng.permutation(y) for _ in range(N_PERM)]
    cls_rows = cls_rows_of(idx, e2c, c2g, ce, classes)
    curve, deep_hits, distrib = {}, [], []
    t0 = time.time()
    for L in range(nl):
        X = np.asarray(st[L], dtype=np.float64)
        accs = ridge_dual_cv(X, [y] + y_perms, folds)
        acc_real = float(accs[0])
        accs_null = accs[1:]
        mu, sd = accs_null.mean(), accs_null.std() + 1e-12
        pz = (acc_real - mu) / sd
        p = float((accs_null >= acc_real).mean())
        w = ridge_dual_w(X, y)
        e64_real = P8108.energy_topk(w, 64)
        e64_null = []
        if L in DEEP_L:
            for yp in y_perms[:5]:
                wk = ridge_dual_w(X, yp)
                e64_null.append(P8108.energy_topk(wk, 64))
        e64_null50 = float(np.median(e64_null)) if e64_null else None
        cos_max = None
        if L in DEEP_L:
            cos_list = []
            wn = w / (np.linalg.norm(w) + 1e-12)
            for c in classes:
                ia, ba = cls_rows[c]
                g = X[ia].mean(axis=0) - X[ba].mean(axis=0)
                gn = g / (np.linalg.norm(g) + 1e-12)
                cos_list.append(abs(float(gn @ wn)))
            cos_max = max(cos_list)
        curve[L] = {'acc': round(acc_real, 4), 'null_acc': round(mu, 4),
                    'perm_z': round(float(pz), 2), 'p': round(p, 4),
                    'e64_real': round(e64_real, 4),
                    'e64_null50': None if e64_null50 is None
                    else round(e64_null50, 4),
                    'gap_cos_max': None if cos_max is None
                    else round(cos_max, 3)}
        hit = (acc_real - mu >= GATE_ACC and p < GATE_P)
        if L in DEEP_L and hit:
            deep_hits.append(L)
            if e64_null50 is not None and e64_real < e64_null50:
                distrib.append(L)
        log(f'[{name}] L{L}: acc={acc_real:.3f} null={mu:.3f} '
            f'z={pz:.1f} p={p:.3f} e64={e64_real:.3f}'
            + (f'/{e64_null50:.3f}' if e64_null50 is not None else '')
            + (f' gcos={cos_max:.2f}' if cos_max is not None else '')
            + f' [{time.time() - t0:.0f}s]')
    g_a = len(deep_hits) >= GATE_NLAYER
    g_b = len(distrib) >= max(1, len(deep_hits) // 2) if deep_hits else False
    verdict = ('LINEAR_SEPARABLE_DISTRIBUTIVE' if (g_a and g_b)
               else 'LINEAR_SEPARABLE_CONCENTRATED' if g_a
               else 'BELOW_GATE')
    coses = [curve[L]['gap_cos_max'] for L in DEEP_L
             if curve[L]['gap_cos_max'] is not None]
    log(f'[{name}] G-T15a deep hits={len(deep_hits)} pass={g_a} | '
        f'G-T15b distrib={len(distrib)}/{len(deep_hits)} pass={g_b} | '
        f'deep cos range={min(coses):.2f}-{max(coses):.2f} | '
        f'VERDICT: {verdict}')
    return {'model': name,
            'curve': {str(L): curve[L] for L in range(nl)},
            'deep_hits': deep_hits, 'distrib_layers': distrib,
            'deep_cos_range': [round(min(coses), 3), round(max(coses), 3)],
            'gates': {'G_T15a_separable': bool(g_a),
                      'G_T15b_distributive': bool(g_b)},
            'verdict': verdict}


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 复用 P4108 机器合成恢复 (acc 高/置换 chance) — P8108
    # selftest 已验, 此处验证 import 完整性 + 能量谱机器
    w2 = np.zeros(10)
    w2[0] = 3.0
    w2[1] = w2[2] = 1.0
    w2[3:] = 0.01
    e2 = P8108.energy_topk(w2, 2)
    assert 0.85 < e2 < 0.95, f'trap-A e2={e2}'
    log(f'trap-A energy_topk e2={e2:.3f} PASS')
    # trap-B: 材料完整 + cond 非退化 (P4097 教训: delta 方向断言)
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    cond = P8108.cond_from_keys(keys)
    assert cond.sum() == 108, cond.sum()
    cls_rows = cls_rows_of(idx, e2c, c2g, ce, classes)
    stg = np.load(ST_GLM, mmap_mode='r')
    L = 30
    X = np.asarray(stg[L], dtype=np.float64)
    d_gap = 0.0
    for c in classes:
        ia, ba = cls_rows[c]
        g = X[ia].mean(axis=0) - X[ba].mean(axis=0)
        assert np.linalg.norm(g) > 1e-8, f'trap-B zero gap {c}'
        d_gap += np.linalg.norm(g)
    log(f'trap-B cond 108/108, gap norm sum L30={d_gap:.1f} PASS')
    # trap-C: 缓存身份 + 有限性 (三来源)
    for f, shp in ((ST_QWEN, (40, 216, 5120)), (ST_GLM, (40, 216, 4096))):
        a = np.load(f, mmap_mode='r')
        assert a.shape == shp, (f, a.shape)
        assert np.isfinite(np.asarray(a[0])).all()
    # trap-D: fold 不均匀回归 (216/5) + dual≡primal 恒等断言
    folds = [np.arange(f, 216, N_FOLD) for f in range(N_FOLD)]
    assert sum(len(t) for t in folds) == 216
    Xs = rng.standard_normal((216, 64))
    ys = np.where(rng.random(216) > 0.5, 1.0, -1.0)
    acc, _ = P8108.ridge_cv_acc(Xs, ys, folds)
    assert 0.3 <= acc <= 0.7, f'trap-D noise acc={acc}'
    acc_d = ridge_dual_cv(Xs, [ys], folds)[0]
    assert abs(acc_d - acc) < 1e-9, f'trap-D dual {acc_d} vs primal {acc}'
    wd = ridge_dual_w(Xs, ys)
    wp = np.linalg.solve(
        (Xs - Xs.mean(axis=0, keepdims=True)).T @ (
            Xs - Xs.mean(axis=0, keepdims=True)) + P8108.LAM * np.eye(64),
        (Xs - Xs.mean(axis=0, keepdims=True)).T @ ys)
    assert np.allclose(wd, wp, atol=1e-8), \
        f'trap-D w dual vs primal {np.abs(wd - wp).max()}'
    log(f'trap-D fold-uneven noise acc={acc:.2f} '
        f'dual={acc_d:.2f} |wd-wp|={np.abs(wd - wp).max():.2e} PASS')
    log('selftest ALL PASS')


def run_main():
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    rep = {'meta': {'phase': 4111, 'n': len(keys), 'lam': P8108.LAM,
                    'n_perm': N_PERM, 'gate_acc': GATE_ACC,
                    'gate_p': GATE_P, 'gate_nlayer': GATE_NLAYER,
                    'deep_L': DEEP_L,
                    'states': {'qwen14': 'p4023/states_qwen14.npy',
                               'glm9': 'p4020/states_all_layers.npy'},
                    'machine': 'p4108_gcarr (fold-te 修复版)',
                    'gemma_ref_p4108': GEMMA_REF}}
    for name, path, d in MODELS:
        log(f'===== {name} begin =====')
        rep[name] = run_model(name, path, d, m, keys, idx, e2c, c2g,
                              classes, ce)
    rep['summary'] = {k: {'verdict': rep[k]['verdict'],
                          'deep_hits': rep[k]['deep_hits'],
                          'deep_cos_range': rep[k]['deep_cos_range']}
                      for k, _, _ in MODELS}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('report written')
    for k, _, _ in MODELS:
        log(f'SUMMARY {k}: {rep[k]["verdict"]} '
            f'hits={len(rep[k]["deep_hits"])} '
            f'cos={rep[k]["deep_cos_range"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main',
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
