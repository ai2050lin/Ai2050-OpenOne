# -*- coding: utf-8 -*-
"""可读子空间探测 v1（CPU-only，零 GPU、零干预、只读）。

基于 P4543 显式化的条件化解码器 L（map.npz left），反推它实际读取的
嵌入子空间，并做三组检验：
  A. 差分向量能量分解：换物差分 / 同色对照 / 属间差分 / 随机方向
     各自落入可读子空间的能量比例。
  B. 嵌入端 C/D 分解：属级原型差（C 类比）vs 物种残差（D 类比）
     的可读能量与几何（组内余弦、残差谱参与率）。
  C. 单元预选盲验：W_gate@L 范数排名前 256 的单元与 P4543 已存
     oracle 逐行 top-256 的重合率，对比冻结名单与随机名单。

数据来源（只读）：
  tests/gpt5/result/p4543/formula/local/map.npz      L, bias, keys
  tests/gpt5/result/p4534/pairs/local/panel.npz      U/gen/names/gold/pair/scope...
  tests/gpt5/result/p4543/discover/local/fit.npz     score/amplitude/down
  tests/gpt5/result/p4543/replay/local/units.npz     oracle/picked
  tests/gpt5/result/p4543/rank/local/fixed.npz       random
  models/hf/Qwen3-14B 分片1                          embed/v_proj/gate_proj/layernorm
输出：
  tests/glm5/result/readable_subspace_probe_v1/
独立重建配对，非 P4543 冻结口径；结果为探测级，不升级为盲测结论。
"""
import json, os, sys, time
import numpy as np

np.random.seed(20261220)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'readable_subspace_probe_v1')
os.makedirs(OUT, exist_ok=True)
MODEL = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
SHARD1 = os.path.join(MODEL, 'model-00001-of-00008.safetensors')
t0 = time.time()
def log(*a):
    print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)

# ---------- 1. 载入 L 与模型权重 ----------
d = np.load(os.path.join(ROOT, 'tests/gpt5/result/p4543/formula/local/map.npz'))
L = d['left'].astype(np.float64)            # (5120, 1024)
bias = d['bias'].astype(np.float64)
keys = d['keys']
H, K = L.shape
log('L', L.shape, 'keys', len(keys), 'bias|L|max', float(np.abs(bias).max()))

import torch
from safetensors import safe_open
with safe_open(SHARD1, framework='pt') as sf:
    emb_t = sf.get_tensor('model.embed_tokens.weight')            # bf16 (V,5120)
    Wv_t = sf.get_tensor('model.layers.0.self_attn.v_proj.weight')  # (1024,5120)
    gam_t = sf.get_tensor('model.layers.0.input_layernorm.weight')  # (5120,)
    Wg_t = sf.get_tensor('model.layers.0.mlp.gate_proj.weight')     # (17408,5120)
emb = emb_t
Wv = Wv_t.float().numpy().astype(np.float64)
gam = gam_t.float().numpy().astype(np.float64)
Wg = Wg_t                                        # 保持 torch bf16，稍后分块
log('weights loaded; V-rows', Wv.shape, 'gate', tuple(Wg.shape))

R = Wv * gam[None, :]                            # (1024,5120) 原生 V 块 × diag(γ)

# ---------- 2. 可读子空间 = colspace(Rᵀ · colspace(Lᵀ)) ----------
# rowspace(M=L@R) = colspace(Mᵀ) = Rᵀ·colspace(Lᵀ)
Lt = L.T                                         # (1024,5120)
UL, sL, _ = np.linalg.svd(Lt, full_matrices=False)
tol = sL.max() * 1e-10
r_L = int((sL > tol).sum())
UL = UL[:, :r_L]
log('rank(Lᵀ空间) =', r_L, ' 首末奇异值', float(sL[0]), float(sL[r_L-1]))
Y = R.T @ UL                                     # (5120, r)
Q, _ = np.linalg.qr(Y)                           # (5120, k) 正交基
# 数值秩收敛：对 Q 再做一次 SVD 剔除近零方向
sQ = np.linalg.svd(Q, compute_uv=False)
k = int((sQ > 1e-6).sum())
Q = Q[:, :k]
log('可读子空间维数 k =', k, '/5120  随机基线能量比 =', k / H)

def ratio(dvec):
    n = np.linalg.norm(dvec)
    if n < 1e-12: return np.nan
    return float(np.sum((Q.T @ dvec) ** 2) / n ** 2)

# 保守性自检：正交补方向经 M=L@R 后应≈0
rng = np.random.default_rng(7)
chk = []
for _ in range(8):
    x = rng.standard_normal(H)
    xr = Q @ (Q.T @ x); xn = x - xr
    Mr = L @ (R @ xr); Mn = L @ (R @ xn)
    chk.append(float(np.linalg.norm(Mn) / max(np.linalg.norm(Mr), 1e-12)))
log('保守性自检 ||M·x_null||/||M·x_read|| max =', max(chk))

# ---------- 3. 词元化与嵌入行 ----------
from tokenizers import Tokenizer
tokz = Tokenizer.from_file(os.path.join(MODEL, 'tokenizer.json'))
panel = np.load(os.path.join(ROOT, 'tests/gpt5/result/p4534/pairs/local/panel.npz'))
names = panel['names']; gen_all = panel['gen']; gold = panel['gold']
pair = panel['pair']; clean = panel['clean']
genus = np.array([g.split('|')[-1] if '|' in g else g for g in gen_all])
S = len(names)
name_ids = [[tokz.encode(str(names[s, n])).ids for n in range(2)] for s in range(S)]
uniq = sorted({t for s in range(S) for n in range(2) for t in name_ids[s][n]})
uniq_a = np.array(uniq, dtype=np.int64)
E = emb[torch.as_tensor(uniq_a)].float().numpy().astype(np.float64)
lut = {t: i for i, t in enumerate(uniq)}
def vec(t): return E[lut[t]]
log('tokenized', S, 'species; unique name tokens', len(uniq))

# ---------- 4. 检验 A：差分能量分解 ----------
def pair_diffs(sel, max_n=4000):
    """sel: (subject_a, subject_b) 数组。要求两名等长同尾，取逐差异位置差分。"""
    out, used = [], 0
    for ia, ib in sel:
        ta, tb = name_ids[ia][0], name_ids[ib][0]   # 用学名（token 更长、信息更足）
        if len(ta) != len(tb) or ta[-1] != tb[-1]:
            continue
        used += 1
        for p in range(len(ta)):
            if ta[p] != tb[p]:
                out.append(vec(tb[p]) - vec(ta[p]))
                if len(out) >= max_n: return np.array(out), used
    return np.array(out), used

def set_stats(tag, diffs, used):
    if len(diffs) == 0:
        log(tag, 'EMPTY'); return None
    r = np.array([ratio(v) for v in diffs])
    m, sd = float(r.mean()), float(r.std(ddof=1))
    lo, hi = m - 1.96 * sd / len(r) ** .5, m + 1.96 * sd / len(r) ** .5
    log(f'{tag}: n={len(r)} (pairs={used}) ratio={m:.4f} [{lo:.4f},{hi:.4f}]')
    return dict(tag=tag, n=int(len(r)), pairs=int(used), mean=m, lo=lo, hi=hi,
                std=sd, ratios=r.tolist())

# A2 同属异色等长同尾
gA = np.array([genus[a] for a in pair[:, 0]])
het = clean & (gold[pair[:, 0]] != gold[pair[:, 1]])
sel_het = pair[het & (gA == np.array([genus[b] for b in pair[:, 1]]))]
rng.shuffle(sel_het)
resA2 = set_stats('A2_sameGenus_hetero', *pair_diffs(sel_het))
# A3 同属同色等长同尾（对照）
sel_same = pair[(~het) & clean & (gA == np.array([genus[b] for b in pair[:, 1]]))]
rng.shuffle(sel_same)
resA3 = set_stats('A3_sameGenus_sameColor', *pair_diffs(sel_same))
# A4 异属等长同尾（属间信号）
sel_cross = pair[clean & (gA != np.array([genus[b] for b in pair[:, 1]]))]
rng.shuffle(sel_cross)
resA4 = set_stats('A4_crossGenus', *pair_diffs(sel_cross))
# A5 随机方向对照
X = rng.standard_normal((2000, H))
r5 = np.array([ratio(x) for x in X])
resA5 = dict(tag='A5_randomDir', n=2000, mean=float(r5.mean()),
             lo=float(r5.mean()-1.96*r5.std()/44.7), hi=float(r5.mean()+1.96*r5.std()/44.7))
log(f"A5_randomDir: ratio={resA5['mean']:.4f} (理论 {k/H:.4f})")

# ---------- 5. 检验 B：嵌入端 C/D 分解 ----------
sp = np.array([np.mean([vec(t) for t in name_ids[s][0]] + [vec(t) for t in name_ids[s][1]], axis=0)
               for s in range(S)])                       # 物种表示 = 两名全部词片均值
from collections import defaultdict
byg = defaultdict(list)
for s in range(S): byg[genus[s]].append(s)
multi = {g: v for g, v in byg.items() if len(v) >= 3}
log('genera with >=3 species:', len(multi))
proto = {g: np.mean([sp[s] for s in v], axis=0) for g, v in multi.items()}
resid = {g: [sp[s] - proto[g] for s in v] for g, v in multi.items()}
# C 类比：属原型差
gl = list(multi.keys()); cvec = []
for _ in range(600):
    a, b = rng.choice(len(gl), 2, replace=False)
    cvec.append(proto[gl[a]] - proto[gl[b]])
rC = np.array([ratio(v) for v in cvec])
# D 类比：物种残差
dvec = [v for g in gl for v in resid[g]]
rng.shuffle(dvec); dvec = dvec[:1500]
rD = np.array([ratio(v) for v in dvec])
log(f'B_C_protoDiff: ratio={rC.mean():.4f}±{1.96*rC.std()/len(rC):.4f}  n={len(rC)}')
log(f'B_D_residual:  ratio={rD.mean():.4f}±{1.96*rD.std()/len(rD):.4f}  n={len(rD)}')
# 组内残差余弦 vs 随机
cos_in, cos_rd = [], []
for g, v in resid.items():
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            a, b = v[i], v[j]
            c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            cos_in.append(c)
gi = rng.integers(0, len(gl), (2000, 2))
for a, b in gi:
    if a == b: continue
    va, vb = resid[gl[a]][0], resid[gl[b]][0]
    cos_rd.append(float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)))
# 残差谱参与率
Mres = np.array([v for g in gl for v in resid[g]])
sv = np.linalg.svd(Mres, compute_uv=False)
pr = float((sv ** 2).sum() ** 2 / (sv ** 4).sum())
log(f'B_withinGenusResidCos: mean={np.mean(cos_in):.4f} n={len(cos_in)} | cross={np.mean(cos_rd):.4f}')
log(f'B_residualSpectrum participation-ratio = {pr:.1f} / {Mres.shape[0]}')

# ---------- 6. 检验 C：单元预选盲验 ----------
fit = np.load(os.path.join(ROOT, 'tests/gpt5/result/p4543/discover/local/fit.npz'))
score = fit['score']                                  # (17408,)
GL = (Wg.float().numpy().astype(np.float64) @ L)      # (17408,1024) 门控行×L
sGL = np.linalg.norm(GL, axis=1)
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])
sp1 = spearman(sGL, score); sp2 = spearman(sGL, fit['amplitude'])
log(f'C_spearman(|W_gate·L|, devScore) = {sp1:.4f} ; vs amplitude = {sp2:.4f}')

cand = set(np.argsort(-sGL)[:256])
rep = np.load(os.path.join(ROOT, 'tests/gpt5/result/p4543/replay/local/units.npz'))
oracle, picked = rep['oracle'], rep['picked']
ov_c = float(np.mean([np.isin(o, list(cand)).mean() for o in oracle]))
ov_p = float(np.mean([np.isin(o, p).mean() for o, p in zip(oracle[:4000], picked[:4000])]))
fx = np.load(os.path.join(ROOT, 'tests/gpt5/result/p4543/rank/local/fixed.npz'))
rnd = fx['random']
ov_r = float(np.mean([np.isin(o, rnd).mean() for o in oracle]))
dev_top = set(np.argsort(-score)[:256])
ov_d = float(np.mean([np.isin(o, list(dev_top)).mean() for o in oracle]))
log(f'C_oracleOverlap: readableCoupling={ov_c:.4f}  frozenRoster={ov_p:.4f}  random={ov_r:.4f}  devScoreTop256={ov_d:.4f}')

# ---------- 7. 汇总 ----------
summary = dict(
    k_readable=int(k), H=H, random_baseline=k / H,
    conservatism=max(chk),
    A=dict(A2=resA2, A3=resA3, A4=resA4, A5=resA5),
    B=dict(C_protoDiff=dict(mean=float(rC.mean()), lo=float(rC.mean()-1.96*rC.std()/len(rC)**.5),
                            hi=float(rC.mean()+1.96*rC.std()/len(rC)**.5), n=int(len(rC))),
           D_residual=dict(mean=float(rD.mean()), lo=float(rD.mean()-1.96*rD.std()/len(rD)**.5),
                           hi=float(rD.mean()+1.96*rD.std()/len(rD)**.5), n=int(len(rD))),
           withinGenusResidCos=dict(mean=float(np.mean(cos_in)), n=len(cos_in)),
           crossGenusResidCos=dict(mean=float(np.mean(cos_rd))),
           residualParticipationRatio=pr),
    C=dict(spearman_readable_vs_score=sp1, spearman_readable_vs_amplitude=sp2,
           overlap_readableTop256=ov_c, overlap_frozenRoster=ov_p,
           overlap_random=ov_r, overlap_devScoreTop256=ov_d),
    note='独立重建配对（panel.npz names + tokenizer），非 P4543 冻结口径；探测级结果',
)
np.save(os.path.join(OUT, 'readable_Q.npy'), Q.astype(np.float32))
np.savez_compressed(os.path.join(OUT, 'diff_ratios.npz'),
                    A2=resA2['ratios'] if resA2 else np.array([]),
                    A3=resA3['ratios'] if resA3 else np.array([]),
                    A4=resA4['ratios'] if resA4 else np.array([]),
                    C=rC.tolist() and np.array(rC), D=np.array(rD))
for kx in ('A2', 'A3', 'A4'):
    if summary['A'][kx]: summary['A'][kx].pop('ratios')
with open(os.path.join(OUT, 'probe_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
log('saved ->', OUT)
