# P4118 = D4 正面检验: 固定子空间投影口径 (P4115 REORGANIZED 的补充裁决)
# 背景: P4115 双门失败 (LR 逐层重拟合被协方差几何主导, null |cos| 0.93-0.96;
# gap 方向口径也全败)。MEMO 硬伤节记录的正面检验路径:
#   固定方向 = 锚层 gap 方向, 不再逐层重拟合, 在全部层上追踪分离度 t。
#   若存在稳定子空间, 某锚层方向应在多数层保持分离; 若逐层改写, 转移应消亡。
# 口径 (预注册双口径):
#   raw: 锚层原始 gap 方向 d = mean(aff) - mean(neg), 直接投影各层原始态
#   std: 各层先逐维 z-score (自身均值/方差), 再投影锚层 z 口径 gap 方向
# 锚层: L0 (embedding, 句面词法参考) / mid (nl//2) / deep (nl-2)
# 指标: t_L = (mean_proj_aff - mean_proj_neg) / pooled_sd @ 层 L
# null: 标签置换 100 次, 同管线 (含锚方向重估) → 每层 null95
# 门:
#   G-D4p (raw): 最优锚的非锚层中 >=50% 层 t_L > null95_L
#   G-D4s (std): 同上 std 口径
# 判决: STABLE_SUBSPACE_FIXED (任一门过) / REORGANIZED_CONFIRMED (双败)
# 数据: P4115 冻结缓存 states_{qwen3-14b,glm4-9b,qwen3-4b}.npy
#       (41/41/37 层含 embedding, 112 句, 前 56 aff 后 56 neg), 纯 CPU
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4118_d4fixed')
SEED = 4118
N_PERM = 100
THRESH_FRAC = 0.50
MODELS = [('qwen3-14b', 'states_qwen3-14b.npy'),
          ('glm4-9b', 'states_glm4-9b.npy'),
          ('qwen3-4b', 'states_qwen3-4b.npy')]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def gap_dir(X, y):
    """原始坐标 gap 方向 (aff - neg 组均值差)."""
    return X[y == 0].astype(np.float64).mean(axis=0) - \
        X[y == 1].astype(np.float64).mean(axis=0)


def t_curve(hs, y, d, std=False):
    """固定方向 d 在各层的分离度 t (不需要层内重拟合).
    std=True: 各层逐维 z-score 后再投影 (方向在 z 口径下解释)."""
    nl1 = hs.shape[0]
    t = np.zeros(nl1)
    for L in range(nl1):
        X = hs[L].astype(np.float64)
        if std:
            mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
            X = (X - mu) / sd
        pr = X @ d
        a, b = pr[y == 0], pr[y == 1]
        va = ((a - a.mean()) ** 2).sum() / (len(a) - 1)
        vb = ((b - b.mean()) ** 2).sum() / (len(b) - 1)
        n1, n2 = len(a), len(b)
        sp2 = np.sqrt(((n1 - 1) * va + (n2 - 1) * vb) / (n1 + n2 - 2)) \
            if n1 + n2 > 2 else 1.0
        t[L] = abs(a.mean() - b.mean()) / (sp2 + 1e-12)
    return t


def analyze(name, hs, y):
    nl1, n, d = hs.shape
    mid = nl1 // 2
    anchors = {'L0': 0, 'mid': mid, 'deep': nl1 - 2}
    log(f'[{name}] {hs.shape}, anchors={anchors}')
    out = {'anchors': {}}
    best = {'raw': 0.0, 'std': 0.0}
    rng = np.random.default_rng(SEED)
    for mode in ('raw', 'std'):
        for aname, aL in anchors.items():
            d0 = gap_dir(hs[aL].astype(np.float64), y)
            t_real = t_curve(hs, y, d0, std=(mode == 'std'))
            # null: 标签置换, 锚方向同管线重估
            null_t = np.zeros((N_PERM, nl1))
            for it in range(N_PERM):
                yp = rng.permutation(y)
                dn = gap_dir(hs[aL].astype(np.float64), yp)
                null_t[it] = t_curve(hs, yp, dn, std=(mode == 'std'))
            q95 = np.quantile(null_t, 0.95, axis=0)
            others = [L for L in range(nl1) if L != aL]
            frac = float(np.mean([t_real[L] > q95[L] for L in others]))
            out['anchors'][f'{mode}_{aname}'] = {
                'anchor_layer': int(aL),
                't_real': t_real.tolist(),
                'null95': q95.tolist(),
                'transfer_frac': frac}
            best[mode] = max(best[mode], frac)
            log(f'[{name}] {mode}/{aname}: transfer={frac:.2f} '
                f'(t@anchor={t_real[aL]:.1f}, t@final={t_real[-1]:.1f})')
    g_p = best['raw'] >= THRESH_FRAC
    g_s = best['std'] >= THRESH_FRAC
    verdict = ('STABLE_SUBSPACE_FIXED' if g_p or g_s
               else 'REORGANIZED_CONFIRMED')
    log(f'[{name}] G-D4p raw best={best["raw"]:.2f} pass={g_p}; '
        f'G-D4s std best={best["std"]:.2f} pass={g_s} -> {verdict}')
    return {'meta': {'model': name, 'n_layers': nl1 - 1, 'n_sent': n,
                     'n_perm': N_PERM, 'thresh_frac': THRESH_FRAC},
            'anchors': out['anchors'],
            'best': best,
            'gates': {'G_D4p_raw': g_p, 'G_D4s_std': g_s},
            'verdict': verdict}


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: t_curve 手例 — 完美分离两簇
    Xa = rng.standard_normal((20, 8)) + 5.0
    Xb = rng.standard_normal((20, 8)) - 5.0
    hs = np.stack([np.concatenate([Xa, Xb])])
    y = np.array([0] * 20 + [1] * 20)
    d0 = gap_dir(hs[0], y)
    t = t_curve(hs, y, d0)
    assert t[0] > 5, t[0]
    # 同分布簇 t 应小
    hs0 = np.stack([rng.standard_normal((40, 8))])
    t0 = t_curve(hs0, y, gap_dir(hs0[0], y))
    assert t0[0] < 1.0, t0[0]
    log(f'trap-A t separable={t[0]:.1f} null-ish={t0[0]:.2f} PASS')
    # trap-B: 标签置换 null 应显著低于真实 (强信号数据)
    yp = rng.permutation(y)
    dn = gap_dir(hs[0], yp)
    tn = t_curve(hs, yp, dn)
    assert tn[0] < t[0] * 0.3, (tn[0], t[0])
    log(f'trap-B perm t={tn[0]:.2f} << real {t[0]:.1f} PASS')
    # trap-C: P4115 缓存与标签对齐
    for _, f in MODELS:
        a = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                 'p4115_d4_xlayer', f), mmap_mode='r')
        assert a.shape[1] == 112, a.shape
    log('trap-C caches 112 sents PASS')
    log('selftest ALL PASS')


def run_main():
    y = np.array([0] * 56 + [1] * 56)
    reports = {}
    for name, f in MODELS:
        hs = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                  'p4115_d4_xlayer', f)).astype(np.float32)
        reports[name] = analyze(name, hs, y)
        del hs
    summary = {k: {'verdict': v['verdict'], 'best': v['best'],
                   'gates': v['gates']} for k, v in reports.items()}
    json.dump({'summary': summary, 'full': reports},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('summary: ' + json.dumps({k: v['verdict']
                                  for k, v in summary.items()}))


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
