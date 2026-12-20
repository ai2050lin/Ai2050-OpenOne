# -*- coding: utf-8 -*-
"""
树形结构检验 v1（CPU 只读，不占 GPU）
检验用户假设："大脑是多叉树结构，情绪在中心区域所以清晰，
知识通过指针方向实现，树根分叉精确到具体信息"
四个判决性检验：
  T1 超度量性/树形度量检验 —— 树根→叶分叉假设的数学判决
  T2 类别"中心度"检验 —— 情绪在中心所以清晰假设
  T3 检索图拓扑检验 —— 指针分叉(树) vs 频谱重叠(网)
  T4 抽象度×线性可分性 —— 为什么情绪最"清晰"
"""
import os, json, io
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ATLAS = os.path.join(ROOT, "tests", "glm5", "result", "noun_embedding_atlas_v1")
AXES = os.path.join(ROOT, "tests", "glm5", "result", "axis_dictionary_v1")

sim = np.load(os.path.join(ATLAS, "sim_matrix.npy")).astype(np.float64)
summary = json.load(io.open(os.path.join(ATLAS, "atlas_summary.json"), encoding="utf-8"))
axis_names = json.load(io.open(os.path.join(AXES, "axis_names.json"), encoding="utf-8"))
A = np.load(os.path.join(AXES, "axis_matrix.npy")).astype(np.float64)  # (d, n_axes)

# 与 atlas v1 相同的词表与类别（只 exec 词表定义段，不重跑计算）
sys_path_guard = os.path.join(HERE, "noun_embedding_atlas.py")
spec = io.open(sys_path_guard, encoding="utf-8").read()
ns = {"__file__": sys_path_guard}
exec(compile(spec.split("def tid")[0], "atlas_defs", "exec"), ns)
NOUNS = list(ns["words"])
CAT_OF = {w: lab for w, lab in zip(ns["words"], ns["labels"])}

n = sim.shape[0]
assert n == len(NOUNS), f"n mismatch {n} vs {len(NOUNS)}"

rng = np.random.default_rng(2050)
results = {}

# ---------- T1 树形度量检验 ----------
D = 1.0 - sim  # 角距离
np.fill_diagonal(D, 0.0)
D = (D + D.T) / 2
np.clip(D, 0, None, out=D)
Dc = (D + D.min() * 0)  # keep
cond = squareform(D, checks=False)

# T1a 共表型相关：层级树能否解释距离结构
best_cc = -1; best_m = None
for m in ("single", "complete", "average", "ward"):
    Z = linkage(cond, method=m)
    if m == "ward":
        # ward 需要欧氏；用余弦嵌入坐标
        pass
    cc = cophenet(Z, cond)[0]
    if cc > best_cc:
        best_cc, best_m = cc, m

# T1b 超度量性：三元组中两条较大距离应近似相等（树根等深）
# 全体三元组多为远距离背景；树信号只在含近邻的三元组里，故两个容差两个变体
def um_frac(Dm, tol, restrict_knn=None, nn_rank=None):
    cnt = 0; ok = 0
    for _ in range(n_tri):
        i, j, k = rng.choice(n, size=3, replace=False)
        if restrict_knn is not None:
            if not (nn_rank[i, j] < restrict_knn or nn_rank[i, k] < restrict_knn
                    or nn_rank[j, k] < restrict_knn):
                continue
        d = sorted([Dm[i, j], Dm[i, k], Dm[j, k]])
        if d[2] > 1e-9:
            cnt += 1
            if (d[2] - d[1]) / d[2] < tol:
                ok += 1
    return ok / max(cnt, 1), cnt

nn_rank = np.argsort(np.argsort(-sim, axis=1), axis=1)  # 每行的相似度排名

n_tri = 200000
frac_um, cnt_um = um_frac(D, 0.02)
perm = rng.permutation(n)
Dp = D[np.ix_(perm, perm)]
frac_um_rand, _ = um_frac(Dp, 0.02)
frac_um_nb, cnt_nb = um_frac(D, 0.02, restrict_knn=10, nn_rank=nn_rank)
frac_um_nb_rand, _ = um_frac(Dp, 0.02, restrict_knn=10, nn_rank=nn_rank)

# T1c 四点条件（加性树度量）：对四元组 {i,j,k,l}
# 树度量要求三个 "两两和" 中两个相等的结构。真实数据：
# s_ij+kl, s_ik+jl, s_il+jk -> 检验两个最小和的相对差
n_quad = 40000
frac_4pt = 0.0; q_tries = 0
nnq = 0; nnq_ok = 0
for _ in range(n_quad):
    q = rng.choice(n, size=4, replace=False)
    i, j, k, l = q
    s1 = D[i, j] + D[k, l]; s2 = D[i, k] + D[j, l]; s3 = D[i, l] + D[j, k]
    s = sorted([s1, s2, s3])
    if s[2] > 1e-9:
        q_tries += 1
        near = (nn_rank[i, j] < 10 or nn_rank[k, l] < 10 or nn_rank[i, k] < 10
                or nn_rank[j, l] < 10 or nn_rank[i, l] < 10 or nn_rank[j, k] < 10)
        if (s[2] - s[1]) / s[2] < 0.02:
            frac_4pt += 1
            if near:
                nnq_ok += 1
        if near:
            nnq += 1
frac_4pt /= max(q_tries, 1)
frac_4pt_near = nnq_ok / max(nnq, 1)

results["T1"] = {
    "best_cophenetic_r": round(best_cc, 4), "best_method": best_m,
    "ultrametric_frac_2pct": round(frac_um, 4), "ultrametric_rand_2pct": round(frac_um_rand, 4),
    "ultrametric_nbrtriple_2pct": round(frac_um_nb, 4), "ultrametric_nbrtriple_rand": round(frac_um_nb_rand, 4),
    "fourpoint_frac_2pct": round(frac_4pt, 4), "fourpoint_near_2pct": round(frac_4pt_near, 4),
}

# ---------- T2 类别中心度检验 ----------
cats = sorted(set(CAT_OF.values()))
cent_global = None
# 需要嵌入本身——从 sim 矩阵无法直接取质心，改用"平均相似度"作中心度代理
mean_sim_to_all = (sim.sum(axis=1) - 1.0) / (n - 1)
cat_central = {}
for c in cats:
    idx = [t for t, w in enumerate(NOUNS) if CAT_OF[w] == c]
    if len(idx) < 3:
        continue
    cat_central[c] = float(np.mean(mean_sim_to_all[idx]))
rank = sorted(cat_central.items(), key=lambda kv: -kv[1])
results["T2"] = {"category_centrality": [(k, round(v, 4)) for k, v in rank]}

# ---------- T3 检索图拓扑（树 vs 网）----------
# kNN 图三角形计数：树=0 三角形，网=大量
K = 5
adj = np.zeros((n, n), dtype=bool)
for i in range(n):
    nb = np.argsort(-sim[i])[1:K + 1]
    adj[i, nb] = True
adj_u = adj | adj.T
tri = 0
for i in range(n):
    for j in range(i + 1, n):
        if adj_u[i, j]:
            tri += int(np.sum(adj_u[i] & adj_u[j]))
tri //= 3
# 同类/跨类三角形占比
tri_same = 0
for i in range(n):
    for j in range(i + 1, n):
        if adj_u[i, j]:
            common = np.where(adj_u[i] & adj_u[j])[0]
            for c in common:
                if c > j and CAT_OF[NOUNS[i]] == CAT_OF[NOUNS[j]] == CAT_OF[NOUNS[c]]:
                    tri_same += 1
# 度分布（ hub 检验：树有叶+分支，网度均匀）
deg = adj_u.sum(axis=1)
results["T3"] = {
    "knn_triangles": int(tri),
    "triangles_same_category": int(tri_same),
    "tree_triangle_expectation": 0,
    "degree_mean": round(float(deg.mean()), 2),
    "degree_std": round(float(deg.std()), 2),
    "degree_max": int(deg.max()),
}

# ---------- T4 抽象度 × 线性可分性 ----------
# 每个类别的"清晰度"= 组内平均相似度；"抽象度"用手工分层
ABSTRACT_SET = {"emotion", "feeling", "science", "sport", "music", "vehicle",
                "tool", "furniture", "profession"}
CONCRETE_SET = {"fruit", "vegetable", "animal", "bird", "fish", "tree", "flower",
                "landscape", "building", "body", "material", "weather"}
cat_clarity = {}
for c in cats:
    idx = [t for t, w in enumerate(NOUNS) if CAT_OF[w] == c]
    if len(idx) < 4:
        continue
    S = sim[np.ix_(idx, idx)]
    iua = np.triu_indices(len(idx), k=1)
    within = S[iua].mean()
    out = sim[np.ix_(idx, [t for t in range(n) if t not in idx])].mean()
    cat_clarity[c] = {"within": round(float(within), 4), "contrast": round(float(within - out), 4)}
abs_w = [v["within"] for c, v in cat_clarity.items() if c in ABSTRACT_SET]
con_w = [v["within"] for c, v in cat_clarity.items() if c in CONCRETE_SET]
results["T4"] = {
    "clarity_by_category": cat_clarity,
    "abstract_within_mean": round(float(np.mean(abs_w)), 4) if abs_w else None,
    "concrete_within_mean": round(float(np.mean(con_w)), 4) if con_w else None,
}

# ---------- 输出 ----------
out_dir = os.path.join(ROOT, "tests", "glm5", "result", "tree_structure_test_v1")
os.makedirs(out_dir, exist_ok=True)
io.open(os.path.join(out_dir, "tree_test_summary.json"), "w", encoding="utf-8").write(
    json.dumps(results, ensure_ascii=False, indent=2))

print("=== T1 树形度量检验 ===")
print(f"  最佳共表型相关 r = {best_cc:.4f} ({best_m} linkage)  [完美树=1.0]")
print(f"  超度量率(2%,全三元组) = {frac_um:.3f} vs 随机 {frac_um_rand:.3f}")
print(f"  超度量率(2%,含近邻)   = {frac_um_nb:.3f} vs 随机 {frac_um_nb_rand:.3f}   n={cnt_nb}")
print(f"  四点条件(2%) = {frac_4pt:.3f}，含近邻四元组 = {frac_4pt_near:.3f}  [加性树≈1.0]")
print("=== T2 类别中心度（平均相似度，高=中心）===")
for k, v in rank[:6]:
    print(f"  {k:12s} {v:.4f}")
print("  ...")
for k, v in rank[-3:]:
    print(f"  {k:12s} {v:.4f}")
print("=== T3 检索图拓扑 ===")
print(f"  kNN 三角形 = {tri}（树=0）；同类占 {tri_same}")
print(f"  度分布 mean {deg.mean():.2f} std {deg.std():.2f} max {deg.max()}")
print("=== T4 清晰度（组内相似度）===")
sc = sorted(cat_clarity.items(), key=lambda kv: -kv[1]["within"])
for k, v in sc[:6]:
    print(f"  {k:12s} within {v['within']:.3f} contrast {v['contrast']:+.3f}")
print(f"  抽象类均值 {results['T4']['abstract_within_mean']} vs 具体类均值 {results['T4']['concrete_within_mean']}")
