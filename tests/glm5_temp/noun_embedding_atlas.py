# -*- coding: utf-8 -*-
"""P-TEMP: 名词词嵌入相对编码图谱 v1（只读，无 GPU）。
分析维度：
 A 层级聚类 vs 人工类别（相对编码是否成簇）
 B 类别质心轴几何（轴间正交性=相对编码的坐标基）
 C 频谱：有效维度（参与率 PR）+ 主成分的类别承载
 D 名词×类别轴投影矩阵（图谱主体）
 E 最近邻类别纯度（k=5，相对位置编码质量）
 F 中英对齐（跨语言键是否映射到同一相对位置）
结果落盘 tests/glm5/result/noun_embedding_atlas_v1/"""
import os, json, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "glm5", "result", "noun_embedding_atlas_v1"))
os.makedirs(OUT, exist_ok=True)
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "models", "hf", "Qwen3-14B"))

from transformers import AutoTokenizer
from safetensors import safe_open

tok = AutoTokenizer.from_pretrained(MODEL)

LEX = {
 "animal":  ["dog","cat","horse","lion","tiger","bear","wolf","fox","deer","rabbit","sheep","goat","mouse","cow","pig"],
 "bird":    ["eagle","owl","sparrow","crow","pigeon","duck","goose","swan","chicken","penguin","parrot","hawk"],
 "fish":    ["shark","trout","salmon","tuna","cod","eel","carp","sardine","goldfish","bass"],
 "vehicle": ["car","truck","bus","train","boat","ship","plane","bicycle","motorcycle","taxi","van","tractor"],
 "fruit":   ["apple","banana","grape","lemon","cherry","peach","pear","mango","plum","melon","fig","apricot","berry","olive"],
 "vegetable":["carrot","potato","onion","tomato","cabbage","cucumber","spinach","lettuce","garlic","pea","bean","radish"],
 "plant":   ["oak","pine","maple","birch","willow","cedar","elm","palm","bamboo","rose","tulip","orchid","fern","ivy"],
 "tool":    ["hammer","wrench","saw","drill","chisel","axe","pliers","knife","scissors","needle","shovel","ruler"],
 "weapon":  ["sword","rifle","pistol","cannon","arrow","spear","shield","dagger","bomb","bayonet","machete"],
 "furniture":["chair","table","sofa","bed","desk","shelf","cabinet","bench","stool","wardrobe","couch","cradle"],
 "clothing":["shirt","pants","dress","skirt","jacket","coat","sock","shoe","hat","glove","scarf","boot","vest","sweater"],
 "instrument":["piano","violin","guitar","drum","flute","trumpet","cello","harp","organ","saxophone","banjo","accordion"],
 "sport":   ["soccer","tennis","golf","boxing","rugby","hockey","cricket","wrestling","archery","skating","volleyball","judo"],
 "building":["castle","church","temple","palace","tower","bridge","tunnel","stadium","hospital","library","barn","lighthouse"],
 "landscape":["mountain","river","lake","forest","desert","valley","island","beach","canyon","glacier","volcano","meadow"],
 "bodypart":["hand","foot","arm","leg","head","eye","ear","nose","mouth","finger","shoulder","knee","neck","elbow"],
 "occupation":["doctor","teacher","lawyer","engineer","farmer","nurse","pilot","chef","soldier","clerk","plumber","tailor"],
 "emotion": ["anger","fear","joy","sorrow","pride","shame","envy","hope","despair","grief","anxiety","jealousy"],
 "material":["gold","silver","iron","copper","steel","wood","glass","stone","marble","clay","bronze","granite"],
 "weather": ["rain","snow","storm","fog","thunder","lightning","wind","hail","drizzle","breeze","frost","drought"],
}
PAIRS_CN = [("苹果","apple"),("香蕉","banana"),("柠檬","lemon"),("樱桃","cherry"),("葡萄","grape"),
            ("狗","dog"),("猫","cat"),("马","horse"),("狮","lion"),("虎","tiger"),
            ("汽车","car"),("火车","train"),("飞机","plane"),("医院","hospital"),
            ("山","mountain"),("河","river"),("湖","lake"),("金","gold"),("铁","iron"),("雨","rain")]

words, labels = [], []
for cat, ws in LEX.items():
    for w in ws:
        words.append(w); labels.append(cat)
CATS = sorted(LEX.keys())

def tid(w):
    ids = tok.encode(" " + w, add_special_tokens=False)
    return ids[0], len(ids)

id_map = {}
multi = 0
for w in words:
    t, n = tid(w)
    id_map[w] = t
    if n > 1: multi += 1
cn_map = {}
cn_multi = 0
for cn, en in PAIRS_CN:
    t, n = tok.encode(cn, add_special_tokens=False)[0], len(tok.encode(cn, add_special_tokens=False))
    cn_map[cn] = t
    if n > 1: cn_multi += 1

# 载入嵌入
emb = None
for sh in sorted(f for f in os.listdir(MODEL) if f.endswith(".safetensors")):
    with safe_open(os.path.join(MODEL, sh), framework="pt") as f:
        hit = [k for k in f.keys() if "embed_tokens" in k]
        if hit:
            emb = f.get_tensor(hit[0]).float().numpy(); break
assert emb is not None

rng = np.random.default_rng(4486)
mean_vec = emb[rng.choice(emb.shape[0], size=20000, replace=False)].astype(np.float64).mean(axis=0)

all_ids = [id_map[w] for w in words] + [cn_map[cn] for cn, _ in PAIRS_CN]
E_all = np.stack([emb[i].astype(np.float64) for i in all_ids]) - mean_vec
N = len(words)
E = E_all[:N]; ECN = E_all[N:]
E = E / np.linalg.norm(E, axis=1, keepdims=True)
ECN = ECN / np.linalg.norm(ECN, axis=1, keepdims=True)

G = E @ E.T
res = {"n_nouns": N, "n_categories": len(CATS), "multi_token_en": multi, "multi_token_cn": cn_multi}

# A 层级聚类
try:
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    D = 1 - G
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    best = None
    for k in range(5, 31):
        cl = fcluster(Z, k, criterion="maxclust")
        # purity
        lab_arr = np.array(labels)
        pur = 0
        for c in np.unique(cl):
            m = cl == c
            vals, cnt = np.unique(lab_arr[m], return_counts=True)
            pur += cnt.max()
        pur /= N
        if best is None or pur > best[1]:
            best = (k, pur)
    res["cluster_best_k"] = int(best[0]); res["cluster_purity_at_best"] = float(best[1])
    cl = fcluster(Z, len(CATS), criterion="maxclust")
    pur20 = 0
    lab_arr = np.array(labels)
    for c in np.unique(cl):
        m = cl == c
        vals, cnt = np.unique(lab_arr[m], return_counts=True)
        pur20 += cnt.max()
    res["cluster_purity_at_20"] = float(pur20 / N)
    res["majority_baseline"] = float(max(np.unique(lab_arr, return_counts=True)[1]) / N)
except Exception as e:
    res["cluster_error"] = str(e)

# B 类别质心轴几何
cent = {}
for cat in CATS:
    m = [i for i, l in enumerate(labels) if l == cat]
    v = E[m].mean(axis=0)
    cent[cat] = v / np.linalg.norm(v)
CAX = np.stack([cent[c] for c in CATS])
CM = CAX @ CAX.T
off = CM[~np.eye(len(CATS), dtype=bool)]
res["axis_cross_cos_mean"] = float(off.mean())
res["axis_cross_cos_max"] = float(off.max())
res["axis_cross_cos_absmax"] = float(np.abs(off).max())
pairs = sorted(((CATS[i], CATS[j], float(CM[i, j])) for i in range(len(CATS)) for j in range(i+1, len(CATS))),
               key=lambda t: -abs(t[2]))
res["axis_top_pairs"] = pairs[:8]
res["axis_min_pairs"] = pairs[-4:]

# 类别内聚力 vs 类间
coh = []
for cat in CATS:
    m = [i for i, l in enumerate(labels) if l == cat]
    sub = G[np.ix_(m, m)]
    iu = np.triu_indices(len(m), 1)
    coh.append(float(sub[iu].mean()))
res["within_cos_per_cat"] = {c: v for c, v in zip(CATS, coh)}
res["within_cos_mean"] = float(np.mean(coh))
iu_all = np.triu_indices(N, 1)
res["overall_cos_mean"] = float(G[iu_all].mean())

# C 频谱：有效维度
U, S, Vt = np.linalg.svd(E, full_matrices=False)
lam = S ** 2
PR = float(lam.sum() ** 2 / (lam ** 2).sum())
res["participation_ratio"] = PR
res["var_explained_top5"] = [float(v) for v in (lam[:5] / lam.sum())]
res["var_explained_top20"] = float(lam[:20].sum() / lam.sum())

# 主成分类别承载：每 PC 上各类别均值投影的方差占比
P = E @ Vt[:24].T  # n × 24
pc_load = []
for k in range(12):
    col = P[:, k]
    tot = float(col.var())
    between = 0.0
    for cat in CATS:
        m = [i for i, l in enumerate(labels) if l == cat]
        between += len(m) * (col[m].mean() - col.mean()) ** 2
    between /= N
    top_i = np.argsort(-np.abs(col))[:6]
    pc_load.append({"pc": k + 1, "var": float(lam[k] / lam.sum()),
                    "cat_share": float(between / max(tot, 1e-12)),
                    "top_words": [words[i] for i in top_i]})
res["pc_loading"] = pc_load

# D 名词×类别轴投影（图谱主体矩阵，存文件）
PROJ = E @ CAX.T  # n × 20
np.save(os.path.join(OUT, "noun_x_category_axes.npy"), PROJ)
np.save(os.path.join(OUT, "sim_matrix.npy"), G)

# E 最近邻纯度
k = 5
purity = []
for i in range(N):
    order = np.argsort(-G[i])
    nn = [j for j in order if j != i][:k]
    same = sum(1 for j in nn if labels[j] == labels[i])
    purity.append(same / k)
res["nn5_purity_mean"] = float(np.mean(purity))
res["nn5_purity_by_cat"] = {c: float(np.mean([p for p, l in zip(purity, labels) if l == c])) for c in CATS}
# 语义近邻样例（每类第一词的 5 近邻）
res["nn_examples"] = {}
for cat in CATS[:10]:
    i = labels.index(cat)
    order = np.argsort(-G[i]); nn = [words[j] for j in order if j != i][:5]
    res["nn_examples"][words[i]] = nn

# F 中英对齐
align, base = [], []
en_pool = E
for (cn, en), v in zip(PAIRS_CN, ECN):
    sims = en_pool @ v
    j = words.index(en)
    align.append(float(sims[j]))
    # 基线：同 en 类别之外随机 200 词的均值
    other = [i for i, l in enumerate(labels) if l != labels[j]]
    base.append(float(np.mean(sims[other])))
res["cn_en_align_mean"] = float(np.mean(align))
res["cn_en_baseline_mean"] = float(np.mean(base))
res["cn_en_advantage"] = float(np.mean(align) - np.mean(base))
res["cn_en_per_pair_adv"] = {f"{cn}-{en}": float(a - b) for (cn, en), a, b in zip(PAIRS_CN, align, base)}

out_json = os.path.join(OUT, "atlas_summary.json")
io.open(out_json, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in res.items() if k not in ("nn_examples", "pc_loading")}, ensure_ascii=False, indent=2))
print("\nPC loading:")
for p in res["pc_loading"]:
    print(f"  PC{p['pc']:2d} var={p['var']:.3f} cat_share={p['cat_share']:.3f} top: {', '.join(p['top_words'])}")
print("\nNN examples:")
for w, nn in res["nn_examples"].items():
    print(f"  {w:10s} -> {', '.join(nn)}")
print("\nsaved:", out_json)
