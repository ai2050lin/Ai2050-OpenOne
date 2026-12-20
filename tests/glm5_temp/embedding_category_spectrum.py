# -*- coding: utf-8 -*-
"""P-TEMP: 词嵌入类别共域 + 物体-颜色关联谱检验（只读，不改权重）。
检验用户假设：嵌入是否像频谱编码——类别词有共性，物体词与典型颜色词有关联。"""
import os, json, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "models", "hf", "Qwen3-14B"))

from transformers import AutoTokenizer
from safetensors import safe_open

tok = AutoTokenizer.from_pretrained(MODEL)

def ids_of(words):
    out = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        out.append((w, ids[0], len(ids) == 1))
    return out

FRUITS = ["apple","banana","grape","lemon","cherry","peach","pear","mango",
          "kiwi","strawberry","pineapple","watermelon","plum","apricot","orange"]
COLORS = ["red","orange_c","yellow","green","blue","purple","pink","brown","black","white","gray"]
COLOR_WORDS = ["red","yellow","green","blue","purple","pink","brown","black","white","gray"]
VEHICLES = ["car","truck","bus","train","boat","ship","plane","bicycle","motorcycle","taxi","van"]
ANIMALS  = ["dog","cat","horse","lion","tiger","bear","wolf","fox","deer","rabbit","sheep"]
RANDOM = ["knee","lamp","sugar","cloud","nail","soup","brick","sock","fork","dust","beam"]

# orange 有歧义（水果/颜色），双列登记
fruit_rows = ids_of(FRUITS)
color_rows = ids_of(COLOR_WORDS)
cat_rows = {"fruit": fruit_rows, "color": color_rows,
            "vehicle": ids_of(VEHICLES), "animal": ids_of(ANIMALS), "random": ids_of(RANDOM)}

need = {}
for name, rows in cat_rows.items():
    for w, tid, single in rows:
        if tid in need and need[tid] != w:
            pass
        need[tid] = w

# 载入嵌入矩阵（shard1 含 embed_tokens；若不在则扫全部 shard）
emb = None
shards = sorted(f for f in os.listdir(MODEL) if f.endswith(".safetensors"))
for sh in shards:
    with safe_open(os.path.join(MODEL, sh), framework="pt") as f:
        keys = list(f.keys())
        hit = [k for k in keys if "embed_tokens" in k]
        if hit:
            emb = f.get_tensor(hit[0]).float().numpy()
            break
assert emb is not None, "embed_tokens not found"

id_list = sorted(need.keys())
E_raw = np.stack([emb[i].astype(np.float64) for i in id_list])
# 去各向异性：减全体高频词均值（用本批+大样本近似），再做归一化
rng = np.random.default_rng(4485)
rand_ids = rng.choice(emb.shape[0], size=20000, replace=False)
mean_vec = emb[rand_ids].astype(np.float64).mean(axis=0)
E = E_raw - mean_vec
E = E / np.linalg.norm(E, axis=1, keepdims=True)

idx = {i: k for k, i in enumerate(id_list)}
def cos(w1, w2):
    return float(E[idx[w1_id[w1]]] @ E[idx[w1_id[w2]]]) if False else None

# 建立 word->行索引
row_of = {}
for name, rows in cat_rows.items():
    for w, tid, single in rows:
        row_of[(name, w)] = idx[tid]

def C(a, b):
    return float(E[row_of[a]] @ E[row_of[b]])

res = {}
# 1) 组内共域
for name in ["fruit", "color", "vehicle", "animal", "random"]:
    rows = cat_rows[name]
    vals = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            vals.append(C((name, rows[i][0]), (name, rows[j][0])))
    res[f"{name}_within_cos"] = float(np.mean(vals))

# 2) 组间
def cross(nameA, nameB):
    vals = [C((nameA, a[0]), (nameB, b[0])) for a in cat_rows[nameA] for b in cat_rows[nameB]]
    return float(np.mean(vals))
res["fruit_color_cross"] = cross("fruit", "color")
res["fruit_vehicle_cross"] = cross("fruit", "vehicle")
res["animal_vehicle_cross"] = cross("animal", "vehicle")
res["color_random_cross"] = cross("color", "random")

# 3) 物体-典型颜色关联谱：苹果-红 vs 苹果-其他色
TYPICAL = {"apple":"red","banana":"yellow","grape":"purple","lemon":"yellow","cherry":"red",
           "peach":"pink","pear":"green","mango":"yellow","kiwi":"green","strawberry":"red",
           "pineapple":"yellow","watermelon":"green","plum":"purple"}
fruit_spec, base_spec, hits = [], [], 0
per_fruit = {}
for (name, w) in [( "fruit", fr[0]) for fr in fruit_rows]:
    if w not in TYPICAL:
        continue
    tc = TYPICAL[w]
    sims = {c: C(("fruit", w), ("color", c)) for c in COLOR_WORDS}
    ranked = sorted(sims.items(), key=lambda kv: -kv[1])
    rank = [c for c, _ in ranked].index(tc) + 1
    per_fruit[w] = {"typical": tc, "rank": rank,
                    "cos_typical": sims[tc], "cos_mean_other": float(np.mean([v for k, v in sims.items() if k != tc]))}
    fruit_spec.append(sims[tc]); base_spec.append(per_fruit[w]["cos_mean_other"])
    if rank == 1: hits += 1

res["typical_cos_mean"] = float(np.mean(fruit_spec))
res["other_cos_mean"] = float(np.mean(base_spec))
res["typical_advantage"] = res["typical_cos_mean"] - res["other_cos_mean"]
res["rank1_hits"] = hits
res["rank1_total"] = len(fruit_spec)

# 4) 颜色轴结构（相邻色环 vs 非相邻）：沿用上轮，快速复核
WHEEL = ["red","orange_c","yellow","green","blue","purple"]
# orange_c 占位不需要；用 COLOR_WORDS 顺序近似
seq = ["red","yellow","green","blue","purple","pink","brown","black","white","gray"]
adj, non = [], []
for i in range(len(seq)):
    for j in range(len(seq)):
        if i == j: continue
        d = min(abs(i - j), len(seq) - abs(i - j))
        (adj if d == 1 else non).append(C(("color", seq[i]), ("color", seq[j])))
res["wheel_adjacent_cos"] = float(np.mean(adj))
res["wheel_nonadjacent_cos"] = float(np.mean(non))

res["single_token_fruits"] = sum(1 for _, _, s in fruit_rows if s)
res["note_orange"] = "orange 水果/颜色双义，作为水果测试；颜色组不含 orange，含 gray"

out = os.path.join(HERE, "embedding_category_spectrum.json")
io.open(out, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=2))
print(json.dumps(res, ensure_ascii=False, indent=2))
print("PER-FRUIT:")
for w, d in per_fruit.items():
    print(f"  {w:12s} typical={d['typical']:4s} rank={d['rank']}/10  cos={d['cos_typical']:.3f} vs other={d['cos_mean_other']:.3f}")
print("saved:", out)
