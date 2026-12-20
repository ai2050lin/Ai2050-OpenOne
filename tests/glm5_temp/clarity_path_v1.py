# -*- coding: utf-8 -*-
"""
清晰度全谱 + 检索路径模拟 v1（CPU 只读）
① 每个类别的清晰度谱（within-out contrast）与邻居渗透度
② 检索路径模拟：贪心行走测"几步进入自己类别区、路上串几个别类"
③ 新预言地图端检验：类别清晰度 与 邻居渗透度（串门率） 是否负相关
"""
import os, json, io
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ATLAS = os.path.join(ROOT, "tests", "glm5", "result", "noun_embedding_atlas_v1")
TREE = os.path.join(ROOT, "tests", "glm5", "result", "tree_structure_test_v1")

sim = np.load(os.path.join(ATLAS, "sim_matrix.npy")).astype(np.float64)
tree_summary = json.load(io.open(os.path.join(TREE, "tree_test_summary.json"), encoding="utf-8"))

# 词表（与 atlas 相同构建方式）
spec = io.open(os.path.join(HERE, "noun_embedding_atlas.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "noun_embedding_atlas.py")}
exec(compile(spec.split("def tid")[0], "atlas_defs", "exec"), ns)
NOUNS = list(ns["words"])
CAT_OF = dict(zip(ns["words"], ns["labels"]))
n = sim.shape[0]

rng = np.random.default_rng(2050)

# ---------- ① 清晰度谱 ----------
CATS = sorted(set(CAT_OF.values()))
spectrum = {}
for c in CATS:
    idx = [t for t, w in enumerate(NOUNS) if CAT_OF[w] == c]
    if len(idx) < 4:
        continue
    iua = np.triu_indices(len(idx), k=1)
    within = float(sim[np.ix_(idx, idx)][iua].mean())
    out_idx = [t for t in range(n) if t not in idx]
    out = float(sim[np.ix_(idx, out_idx)].mean())
    # 邻居渗透度：top-5 近邻中跨类比例
    leak = 0.0
    for t in idx:
        nb = np.argsort(-sim[t])[1:6]
        leak += sum(1 for u in nb if CAT_OF[NOUNS[u]] != c) / 5.0
    leak /= len(idx)
    spectrum[c] = {"n": len(idx), "within": round(within, 4), "out": round(out, 4),
                   "contrast": round(within - out, 4), "neighbor_leak": round(leak, 4)}

# ---------- ② 检索路径模拟（贪心行走）----------
stats = {}
path_records = {}
for t, w in enumerate(NOUNS):
    cur = t
    hops = 0
    seen_cats = [CAT_OF[w]]
    visited = {t}
    # 贪心：每步走向除已访问外最相似的词，最多 8 步
    for step in range(1, 9):
        row = sim[cur].copy()
        for v in visited:
            row[v] = -2
        nxt = int(np.argmax(row))
        visited.add(nxt)
        seen_cats.append(CAT_OF[NOUNS[nxt]])
        if CAT_OF[NOUNS[nxt]] == CAT_OF[w] and hops == 0:
            hops = step
        cur = nxt
    # 首个近邻类别多样性（干扰广度）
    nb5 = np.argsort(-sim[t])[1:6]
    nb_cats = set(CAT_OF[NOUNS[u]] for u in nb5)
    stats[w] = {"hops_to_own": hops if hops > 0 else None,
                "nb_cat_breadth": len(nb_cats),
                "path_cat_diversity": len(set(seen_cats))}
    path_records[w] = seen_cats

# 汇总到类别
cat_path = {}
for c in CATS:
    ws = [w for w in NOUNS if CAT_OF[w] == c]
    if len(ws) < 4:
        continue
    hops = [stats[w]["hops_to_own"] for w in ws if stats[w]["hops_to_own"] is not None]
    cat_path[c] = {
        "mean_hops_to_own": round(float(np.mean(hops)), 2) if hops else None,
        "immediate_rate": round(sum(1 for w in ws if stats[w]["hops_to_own"] == 1) / len(ws), 3),
        "mean_nb_breadth": round(float(np.mean([stats[w]["nb_cat_breadth"] for w in ws])), 2),
    }

# ---------- ③ 新预言地图端检验：清晰度 vs 串门率 ----------
pairs = [(spectrum[c]["contrast"], spectrum[c]["neighbor_leak"], c)
         for c in spectrum if c in cat_path]
contrasts = [p[0] for p in pairs]
leaks = [p[1] for p in pairs]
rho_leak = spearmanr(contrasts, leaks)
hops = [cat_path[p[2]]["mean_hops_to_own"] for p in pairs]
rho_hops = spearmanr(contrasts, hops)

results = {
    "spectrum": spectrum,
    "path_by_category": cat_path,
    "prediction_test": {
        "n_categories": len(pairs),
        "contrast_vs_neighbor_leak_spearman": round(float(rho_leak.statistic), 4),
        "contrast_vs_neighbor_leak_p": round(float(rho_leak.pvalue), 5),
        "contrast_vs_hops_spearman": round(float(rho_hops.statistic), 4),
        "contrast_vs_hops_p": round(float(rho_hops.pvalue), 5),
    },
}

out_dir = os.path.join(ROOT, "tests", "glm5", "result", "clarity_path_v1")
os.makedirs(out_dir, exist_ok=True)
io.open(os.path.join(out_dir, "clarity_path_summary.json"), "w", encoding="utf-8").write(
    json.dumps(results, ensure_ascii=False, indent=2))

print("=== ① 清晰度谱（contrast 高=清晰，leak 高=易串门）===")
rank = sorted(spectrum.items(), key=lambda kv: -kv[1]["contrast"])
for c, v in rank:
    print(f"  {c:12s} contrast {v['contrast']:+.3f}  leak {v['neighbor_leak']:.2f}")
print("=== ② 检索路径（mean_hops=几步进自己区；breadth=首5邻类别广度）===")
for c, v in sorted(cat_path.items(), key=lambda kv: -(kv[1]["mean_nb_breadth"] or 0)):
    print(f"  {c:12s} hops {v['mean_hops_to_own']}  immediate {v['immediate_rate']}  breadth {v['mean_nb_breadth']}")
print("=== ③ 预言检验（地图端半程）===")
pt = results["prediction_test"]
print(f"  n_categories = {pt['n_categories']}")
print(f"  contrast vs neighbor_leak: rho={pt['contrast_vs_neighbor_leak_spearman']} p={pt['contrast_vs_neighbor_leak_p']}")
print(f"  contrast vs hops:          rho={pt['contrast_vs_hops_spearman']} p={pt['contrast_vs_hops_p']}")
