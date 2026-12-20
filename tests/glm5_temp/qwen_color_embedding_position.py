# -*- coding: utf-8 -*-
"""只读分析：Qwen3-14B 词嵌入表中颜色词的位置与空间邻近关系。
不改任何权重，纯 CPU mmap 读取 embed_tokens。"""
import os, json, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = os.path.join(ROOT, "models", "hf", "Qwen3-14B")
OUT = os.path.join(HERE, "qwen_color_embedding_position.json")

from transformers import AutoTokenizer
from safetensors import safe_open

tok = AutoTokenizer.from_pretrained(MODEL)
V = len(tok)

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink",
          "brown", "black", "white", "gray"]
CONTROL = ["apple", "banana", "car", "dog", "chair", "river", "cloud",
           "book", "music", "happy", "stone"]

def single_token(word):
    """返回该词作为独立 token 的 id（带前导空格，词表内常见形态）。"""
    ids = tok.encode(" " + word, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None

rows = {}
for w in COLORS + CONTROL:
    rows[w] = {"bare": single_token(w),
               "cap": single_token(w.capitalize())}

# 1) token ID 位置分布
color_ids = sorted(r["bare"] for w, r in rows.items()
                   if w in COLORS and r["bare"] is not None)
ctrl_ids = sorted(r["bare"] for w, r in rows.items()
                  if w in CONTROL and r["bare"] is not None)
color_gaps = np.diff(color_ids)
ctrl_gaps = np.diff(ctrl_ids)

# 2) 嵌入向量邻近度（mmap 逐行读取，省内存）
E = {}
with safe_open(os.path.join(MODEL, "model-00001-of-00008.safetensors"),
               framework="np") as f:
    names = list(f.keys())
emb_name = [n for n in names if "embed_tokens" in n][0]
# embed 在哪个 shard 需要逐个试
def load_rows(id_list):
    out = {}
    shard_i = 1
    while shard_i <= 8:
        p = os.path.join(MODEL, f"model-{shard_i:05d}-of-00008.safetensors")
        with safe_open(p, framework="pt") as f:
            if emb_name in list(f.keys()):
                import torch
                for i in id_list:
                    out[i] = f.get_tensor(emb_name)[i].float().numpy().astype(np.float64)
                return out
        shard_i += 1
    raise RuntimeError("embed_tokens not found")

need_ids = [r[k] for r in rows.values() for k in ("bare",) if r[k] is not None]
vectors = load_rows(sorted(set(need_ids)))

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

color_vecs = {w: vectors[rows[w]["bare"]] for w in COLORS
              if rows[w]["bare"] is not None}
ctrl_vecs = {w: vectors[rows[w]["bare"]] for w in CONTROL
             if rows[w]["bare"] is not None}

cw = list(color_vecs)
within = [cos(color_vecs[a], color_vecs[b])
          for i, a in enumerate(cw) for b in cw[i+1:]]
cc = list(ctrl_vecs)
within_ctrl = [cos(ctrl_vecs[a], ctrl_vecs[b])
               for i, a in enumerate(cc) for b in cc[i+1:]]
cross = [cos(color_vecs[a], ctrl_vecs[b])
         for a in cw for b in cc]

rng = np.random.default_rng(20261)
vocab_sample = rng.choice(V, 500, replace=False)
vs = load_rows(sorted(set(vocab_sample.tolist())))
rand = []
vi = list(vs)
for i, a in enumerate(vi):
    for b in vi[i+1:]:
        rand.append(cos(vs[a], vs[b]))

# 3) 最近邻检查：每个颜色词的 10 近邻中有几个颜色词（500 词样本内）
nn_colors = {}
sample_words = {int(i): tok.decode([int(i)]).strip() for i in vocab_sample}
for w in cw:
    sims = [(cos(color_vecs[w], vs[i]), sample_words[int(i)]) for i in vi]
    sims.sort(reverse=True)
    top10 = [s for _, s in sims[1:11]]
    hit = sum(1 for t in top10 if t.lower() in [c.lower() for c in COLORS])
    nn_colors[w] = {"top10": top10, "color_hits": hit}

result = {
    "vocab_size": V,
    "color_token_ids": {w: rows[w]["bare"] for w in COLORS},
    "color_id_span": {"min": int(color_ids[0]), "max": int(color_ids[-1]),
                      "n": len(color_ids),
                      "mean_gap": float(color_gaps.mean()),
                      "ctrl_mean_gap": float(ctrl_gaps.mean())},
    "cosine": {
        "within_colors_mean": float(np.mean(within)),
        "within_colors_range": [float(min(within)), float(max(within))],
        "within_control_mean": float(np.mean(within_ctrl)),
        "cross_color_control_mean": float(np.mean(cross)),
        "random_vocab_pairs_mean": float(np.mean(rand)),
    },
    "nearest_neighbors": nn_colors,
}
with io.open(OUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

print("vocab_size =", V)
print("color token ids:", {w: rows[w]["bare"] for w in COLORS})
print("color id mean gap:", round(float(color_gaps.mean()), 1),
      "| control:", round(float(ctrl_gaps.mean()), 1))
print("cos within colors:", round(float(np.mean(within)), 4))
print("cos within control:", round(float(np.mean(within_ctrl)), 4))
print("cos cross:", round(float(np.mean(cross)), 4))
print("cos random:", round(float(np.mean(rand)), 4))
for w, d in nn_colors.items():
    print(f"  {w}: NN top10 color_hits={d['color_hits']}/10  {d['top10'][:5]}")
