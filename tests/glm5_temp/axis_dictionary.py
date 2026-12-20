# -*- coding: utf-8 -*-
"""P-TEMP: 键空间轴基词典 v1（只读，CPU，无 GPU）。
第①步：解频谱词典——从 Qwen3-14B 静态词嵌入提取可解释轴基 + 系数矩阵。
轴族：颜色(10) / 尺寸 / 效价 / 具体度 / 生命性 / 自然人造 + 20 类别轴。
验证：轴间正交性、尺寸排序 spearman、效价排序、颜色轴投影。
落盘 tests/glm5/result/axis_dictionary_v1/"""
import os, json, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "glm5", "result", "axis_dictionary_v1"))
os.makedirs(OUT, exist_ok=True)
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "models", "hf", "Qwen3-14B"))

from transformers import AutoTokenizer
from safetensors import safe_open

tok = AutoTokenizer.from_pretrained(MODEL)

COLORS = ["red","blue","green","yellow","purple","pink","brown","black","white","gray"]
SIZE_PAIRS = [("big","small"),("large","tiny"),("huge","minute"),("giant","dwarf"),
              ("enormous","microscopic"),("tall","short"),("heavy","featherweight"),("thick","thin")]
VALENCE_PAIRS = [("good","bad"),("love","hate"),("happy","sad"),("joy","sorrow"),
                 ("hope","despair"),("success","failure"),("brave","timid"),("kind","cruel")]
CONCRETE = ["table","hammer","apple","stone","spoon","pencil","ladder","pillow","bucket","candle","brick","rope"]
ABSTRACT = ["hope","justice","freedom","idea","theory","luck","peace","truth","honor","logic","rumor","patience"]
ANIMATE  = ["dog","cat","horse","lion","tiger","bear","wolf","fox","eagle","shark","salmon","sparrow"]
ARTIFACT = ["car","truck","hammer","saw","chair","table","sofa","piano","ship","tractor","drill","bridge"]
NATURE   = ["mountain","river","lake","forest","desert","rain","snow","oak","rose","willow","glacier","storm"]
TARGET_OBJS = ["watermelon","apple","banana","lemon","grape","cherry","orange","peach","pear","strawberry",
               "carrot","tomato","sky","grass","coal","snow","blood","milk","coffee","soil","rust","bronze"]
RAND_WORDS = ["knee","lamp","sugar","cloud","nail","soup","brick","sock","fork","dust"]
SIZE_ORDER = ["ant","mouse","cat","dog","sheep","horse","elephant","whale"]
VALENCE_ORDER = ["love","joy","hope","kind","calm","fear","grief","hate","despair","cruel"]
EXTRA = SIZE_ORDER + VALENCE_ORDER

def tinfo(w):
    ids = tok.encode(" " + w, add_special_tokens=False)
    return ids[0], len(ids)

need_words = set(COLORS)
for a, b in SIZE_PAIRS + VALENCE_PAIRS:
    need_words.update([a, b])
need_words.update(CONCRETE + ABSTRACT + ANIMATE + ARTIFACT + NATURE + TARGET_OBJS + EXTRA + RAND_WORDS)
# 类别轴复用 atlas 词表
import re
atlas_path = os.path.normpath(os.path.join(HERE, "..", "glm5", "result", "noun_embedding_atlas_v1", "atlas_summary.json"))
atlas = json.load(io.open(atlas_path, encoding="utf-8"))
# 重建 atlas 词表（与原脚本一致的 LEX）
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
CATS = sorted(LEX.keys())
for ws in LEX.values():
    need_words.update(ws)

multi = {}
for w in sorted(need_words):
    _, n = tinfo(w)
    if n > 1:
        multi[w] = n

id_of = {w: tinfo(w)[0] for w in need_words}

emb = None
for sh in sorted(f for f in os.listdir(MODEL) if f.endswith(".safetensors")):
    with safe_open(os.path.join(MODEL, sh), framework="pt") as f:
        hit = [k for k in f.keys() if "embed_tokens" in k]
        if hit:
            emb = f.get_tensor(hit[0]).float().numpy(); break

rng = np.random.default_rng(4487)
mean_vec = emb[rng.choice(emb.shape[0], size=20000, replace=False)].astype(np.float64).mean(axis=0)

def vec(w):
    v = emb[id_of[w]].astype(np.float64) - mean_vec
    return v / np.linalg.norm(v)

def centroid(ws):
    vs = np.stack([vec(w) for w in ws])
    v = vs.mean(axis=0)
    return v / np.linalg.norm(v)

def unit(v):
    return v / np.linalg.norm(v)

axes = {}
# 1 颜色轴：各色 - 颜色均值
cmean = centroid(COLORS)
for c in COLORS:
    axes[f"color_{c}"] = unit(vec(c) - cmean)
# 2 尺寸轴
axes["size"] = unit(np.mean([vec(a) - vec(b) for a, b in SIZE_PAIRS], axis=0))
# 3 效价轴
axes["valence"] = unit(np.mean([vec(a) - vec(b) for a, b in VALENCE_PAIRS], axis=0))
# 4 具体度 / 5 生命性 / 6 自然人造
axes["concreteness"] = unit(centroid(CONCRETE) - centroid(ABSTRACT))
axes["animacy"] = unit(centroid(ANIMATE) - centroid(ARTIFACT))
axes["naturalness"] = unit(centroid(NATURE) - centroid(ARTIFACT))
# 类别轴
for cat in CATS:
    axes[f"cat_{cat}"] = centroid(LEX[cat])

names = sorted(axes.keys())
A = np.stack([axes[n] for n in names])
A = A / np.linalg.norm(A, axis=1, keepdims=True)
AM = A @ A.T
off = AM[~np.eye(len(names), dtype=bool)]

res = {"n_axes": len(names), "n_multi_token_axis_words": len(multi), "multi_token_words": multi}
res["axis_cross_cos_mean"] = float(off.mean())
res["axis_cross_cos_absmax"] = float(np.abs(off).max())
top_overlap = sorted(((names[i], names[j], float(AM[i, j])) for i in range(len(names)) for j in range(i+1, len(names))),
                     key=lambda t: -abs(t[2]))
res["axis_top_overlaps"] = top_overlap[:10]

# 颜色轴族内
cname_idx = [names.index(f"color_{c}") for c in COLORS]
sub = AM[np.ix_(cname_idx, cname_idx)]
iu = np.triu_indices(len(COLORS), 1)
res["color_axis_within_cos_mean"] = float(sub[iu].mean())
res["color_axis_within_cos_absmax"] = float(np.abs(sub[iu]).max())

# 验证 1：尺寸轴排序 spearman
def spearman(x, y):
    n = len(x)
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(1 - 6 * ((rx - ry) ** 2).sum() / (n * (n * n - 1)))
size_proj = [float(axes["size"] @ vec(w)) for w in SIZE_ORDER]
res["size_spearman"] = spearman(size_proj, list(range(len(SIZE_ORDER))))
res["size_projection"] = {w: p for w, p in zip(SIZE_ORDER, size_proj)}

# 验证 2：效价轴
val_proj = [float(axes["valence"] @ vec(w)) for w in VALENCE_ORDER]
res["valence_spearman"] = spearman(val_proj, list(range(len(VALENCE_ORDER))))
res["valence_projection"] = {w: p for w, p in zip(VALENCE_ORDER, val_proj)}

# 验证 3：目标物体 × 颜色轴系数（第②步手术坐标）
tgt_rows, tgt_names = [], []
for w in TARGET_OBJS:
    tgt_rows.append([float(axes[f"color_{c}"] @ vec(w)) for c in COLORS])
    tgt_names.append(w)
PROJ_C = np.array(tgt_rows)
np.save(os.path.join(OUT, "target_color_axis_coeffs.npy"), PROJ_C)
np.save(os.path.join(OUT, "axis_matrix.npy"), A)
with io.open(os.path.join(OUT, "axis_names.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False, indent=1)

# 每个目标物体的 top-2 颜色轴
res["target_color_top2"] = {}
for i, w in enumerate(tgt_names):
    order = np.argsort(-np.abs(PROJ_C[i]))
    res["target_color_top2"][w] = [(COLORS[j], float(PROJ_C[i, j])) for j in order[:2]]

# 对照：随机词的颜色轴系数幅度
rand_words = RAND_WORDS
rand_amp = np.mean([np.max(np.abs([axes[f"color_{c}"] @ vec(w) for c in COLORS])) for w in rand_words])
res["random_color_axis_max_amp"] = float(rand_amp)
res["target_color_axis_max_amp_mean"] = float(np.abs(PROJ_C).max(axis=1).mean())

out_json = os.path.join(OUT, "axis_dictionary_summary.json")
io.open(out_json, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in res.items() if k not in ("multi_token_words", "axis_top_overlaps", "target_color_top2")}, ensure_ascii=False, indent=2))
print("multi-token:", multi)
print("top overlaps:")
for t in res["axis_top_overlaps"]:
    print(f"  {t[0]:14s} x {t[1]:14s} cos={t[2]:+.3f}")
print("size order:", [(w, round(p, 3)) for w, p in zip(SIZE_ORDER, size_proj)])
print("valence order:", [(w, round(p, 3)) for w, p in zip(VALENCE_ORDER, val_proj)])
print("target top2 color axes:")
for w, t2 in res["target_color_top2"].items():
    print(f"  {w:12s} {t2}")
print("saved:", out_json)
