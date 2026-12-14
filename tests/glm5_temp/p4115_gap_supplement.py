# P4115 补充分析 (post-hoc, 不改预注册判决): 极性 gap 方向口径的跨层一致性
# 动机: LR 探针在 d≫n 时被协方差几何主导 (null |cos| 0.93+), 重要性维度
# 无分辨率。改用 ISA/BASE gap 机器同款: 每层 d_gap = mean(neg)−mean(aff)
# (归一化), top-K 维度一致性 + cos, null = 随机 56/56 重分 200 次。
# 状态源: p4115 result 已冻结的 states_*.npy (fp16)。
import sys, os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4115_d4_xlayer')
TOPK = 50
N_PERM = 200

texts_y = None
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]
import p4115_d4_xlayer as P15
texts, y = P15.build_materials()


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def analyze(name, hs):
    nl1, n, d = hs.shape
    idx_neg = np.where(y == 1)[0]
    idx_aff = np.where(y == 0)[0]
    dirs = []
    for L in range(nl1):
        g = hs[L][idx_neg].astype(np.float64).mean(axis=0) - \
            hs[L][idx_aff].astype(np.float64).mean(axis=0)
        g = g / (np.linalg.norm(g) + 1e-12)
        dirs.append(g)
    adj_j = [jaccard(set(np.argsort(-np.abs(dirs[i]))[:TOPK]),
                     set(np.argsort(-np.abs(dirs[i + 1]))[:TOPK]))
             for i in range(nl1 - 1)]
    adj_c = [float(np.dot(dirs[i], dirs[i + 1])) for i in range(nl1 - 1)]
    # null: 随机重分
    rng = np.random.default_rng(4115)
    nj, nc = [], []
    for _ in range(N_PERM):
        perm = rng.permutation(n)
        neg_p = perm[:len(idx_neg)]
        aff_p = perm[len(idx_neg):]
        ds = []
        for L in range(nl1):
            g = hs[L][neg_p].astype(np.float64).mean(axis=0) - \
                hs[L][aff_p].astype(np.float64).mean(axis=0)
            ds.append(g / (np.linalg.norm(g) + 1e-12))
        nj.extend(jaccard(set(np.argsort(-np.abs(ds[i]))[:TOPK]),
                          set(np.argsort(-np.abs(ds[i + 1]))[:TOPK]))
                  for i in range(nl1 - 1))
        nc.extend(abs(float(np.dot(ds[i], ds[i + 1])))
                  for i in range(nl1 - 1))
    out = {'adj_j50_mean': float(np.mean(adj_j)),
           'adj_j50': adj_j,
           'adj_cos_mean': float(np.mean(adj_c)),
           'adj_cos': adj_c,
           'null_j95': float(np.quantile(nj, 0.95)),
           'null_j_mean': float(np.mean(nj)),
           'null_abscos_q95': float(np.quantile(nc, 0.95)),
           'null_abscos_mean': float(np.mean(nc)),
           'gate_j': bool(np.mean(adj_j) > np.quantile(nj, 0.95)),
           'gate_c': bool(np.mean(adj_c) > np.quantile(nc, 0.95))}
    print(f"{name}: adjJ50={out['adj_j50_mean']:.3f} "
          f"(null95={out['null_j95']:.3f}) "
          f"adjcos={out['adj_cos_mean']:.3f} "
          f"(null95={out['null_abscos_q95']:.3f}) "
          f"gates={out['gate_j']}/{out['gate_c']}")
    return out


res = {}
for f, name in [('states_qwen3-4b.npy', 'qwen3-4b'),
                ('states_qwen3-14b.npy', 'qwen3-14b'),
                ('states_glm4-9b.npy', 'glm4-9b')]:
    hs = np.load(os.path.join(RES, f), mmap_mode='r').astype(np.float32)
    res[name] = analyze(name, hs)
    del hs
json.dump(res, open(os.path.join(RES, 'supplement_gap.json'), 'w',
                    encoding='utf-8'), indent=1)
print('saved supplement_gap.json')
