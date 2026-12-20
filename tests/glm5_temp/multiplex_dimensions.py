# -*- coding: utf-8 -*-
"""
多路信息维度检验 v1（CPU 只读）
用户假设：hidden state 同时承载 语法规则/知识内容/语言类型 等多维度信息，
各维度"可独立、可互扰"。嵌入端直接检验：语法功能词与实义名词
是否在键空间形成可分离的两套几何（=两个维度的证据）。
"""
import os, io, json
import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = os.path.normpath(os.path.join(ROOT, "models", "hf", "Qwen3-14B"))

tok = AutoTokenizer.from_pretrained(MODEL)

FUNCTION_WORDS = ["the","of","and","is","was","are","to","in","that","it","for","on",
                  "with","as","by","at","from","a","an","be","has","have","had","this",
                  "these","not","or","but","if","when","which","who","its","their"]
CONTENT_NOUNS = []  # 复用 atlas 词表
spec = io.open(os.path.join(HERE, "noun_embedding_atlas.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "noun_embedding_atlas.py")}
exec(compile(spec.split("def tid")[0], "atlas_defs", "exec"), ns)
CONTENT_NOUNS = list(ns["words"])

def first_token(w, lang="en"):
    ids = tok.encode((" " if lang == "en" else "") + w, add_special_tokens=False)
    return ids[0], len(ids)

fn_ids, fn_multi = [], 0
for w in FUNCTION_WORDS:
    t, ntok = first_token(w)
    if ntok == 1:
        fn_ids.append(t)
    else:
        fn_multi += 1
cn_ids = []
for w in CONTENT_NOUNS:
    t, ntok = first_token(w)
    cn_ids.append(t)

# 载入嵌入（同 atlas 方法：减随机 2 万均值去公共锥）
emb = None
for sh in sorted(f for f in os.listdir(MODEL) if f.endswith(".safetensors")):
    with safe_open(os.path.join(MODEL, sh), framework="pt") as f:
        hit = [k for k in f.keys() if "embed_tokens" in k]
        if hit:
            emb = f.get_tensor(hit[0]).float().numpy(); break
rng = np.random.default_rng(4486)
mean_vec = emb[rng.choice(emb.shape[0], size=20000, replace=False)].astype(np.float64).mean(axis=0)

all_ids = fn_ids + cn_ids
E = np.stack([emb[i].astype(np.float64) - mean_vec for i in all_ids])
E = E / np.linalg.norm(E, axis=1, keepdims=True)
nf = len(fn_ids)
F, C = E[:nf], E[nf:]

def mm(A, B):
    return float((A @ B.T).mean())

within_fn = mm(F, F) - 1.0/nf*0  # 对角含 1，粗略
iu_f = np.triu_indices(nf, k=1)
within_fn = float((F @ F.T)[iu_f].mean())
iu_c = np.triu_indices(len(C), k=1)
within_cn = float((C @ C.T)[iu_c].mean())
cross_fc = float((F @ C.T).mean())

# 功能词的近邻纯度：top-5 近邻中功能词比例
S_all = E @ E.T
fn_purity = []
for i in range(nf):
    nb = np.argsort(-S_all[i])[1:6]
    fn_purity.append(sum(1 for j in nb if j < nf) / 5.0)
fn_purity = float(np.mean(fn_purity))

# 语言类型维度：atlas 的 20 对中英词
PAIRS_CN = ns.get("PAIRS_CN", [])
cn_tok = []
for cnw, enw in PAIRS_CN:
    t1 = tok.encode(cnw, add_special_tokens=False)[0]
    t2 = tok.encode(" " + enw, add_special_tokens=False)[0]
    cn_tok.append((t1, t2, cnw))
if cn_tok:
    Ecn = np.stack([emb[t1].astype(np.float64) - mean_vec for t1, _, _ in cn_tok])
    Een = np.stack([emb[t2].astype(np.float64) - mean_vec for _, t2, _ in cn_tok])
    Ecn /= np.linalg.norm(Ecn, axis=1, keepdims=True)
    Een /= np.linalg.norm(Een, axis=1, keepdims=True)
    align = float((Ecn * Een).sum(axis=1).mean())
    base = float((Ecn @ Een.T).mean())
else:
    align = base = None

# 频率代理：功能词应靠原点（未去均值前的范数小）
raw_fn = np.stack([emb[i].astype(np.float64) for i in fn_ids])
raw_cn = np.stack([emb[i].astype(np.float64) for i in cn_ids])
norm_fn = float(np.linalg.norm(raw_fn, axis=1).mean())
norm_cn = float(np.linalg.norm(raw_cn, axis=1).mean())

results = {
    "n_function_words": nf, "n_function_multi_token": fn_multi, "n_content": len(cn_ids),
    "within_function_cos": round(within_fn, 4),
    "within_content_cos": round(within_cn, 4),
    "cross_function_content_cos": round(cross_fc, 4),
    "function_nn_purity_top5": round(fn_purity, 4),
    "raw_norm_function": round(norm_fn, 2), "raw_norm_content": round(norm_cn, 2),
    "cn_en_align_mean": round(align, 4) if align else None,
    "cn_en_baseline_mean": round(base, 4) if base else None,
}
out = os.path.join(ROOT, "tests", "glm5", "result", "multiplex_dimensions_v1")
os.makedirs(out, exist_ok=True)
io.open(os.path.join(out, "multiplex_summary.json"), "w", encoding="utf-8").write(
    json.dumps(results, ensure_ascii=False, indent=2))
for k, v in results.items():
    print(k, "=", v)
