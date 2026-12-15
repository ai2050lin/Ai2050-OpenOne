# -*- coding: utf-8 -*-
"""TEMP calibration for R4b PREREG gates (NOT official). Extends r4b_probe:
op variants (own vs LOEO), propagation start-layer sweep, pooled-arm maps,
paired-competitor channel, dose linearity, permutation tests.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
P24 = os.path.join(RES, 'p4024_eqsuf')
P40 = os.path.join(RES, 'p4040_usep')
M20 = json.loads(open(os.path.join(RES, 'p4020_cone_src', 'materials.json'),
                      encoding='utf-8').read())
es = sorted({p['e'] for p in M20['pairs']})
e2c = {p['e']: p['c'] for p in M20['pairs']}
e2g = {p['e']: p['g'] for p in M20['pairs']}
c2g = {p['c']: p['g'] for p in M20['pairs']}
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
PAIR_CLASS = {'上衣': '弦乐器', '裤子': '管乐器', '裙子': '键盘乐器',
              '帽子': '打击乐器', '厨房电器': '弦乐器', '清洁电器': '管乐器',
              '影音电器': '键盘乐器', '制冷电器': '打击乐器', '弦乐器': '上衣',
              '管乐器': '裤子', '键盘乐器': '裙子', '打击乐器': '帽子'}
ARMS = ['FILL', 'NEUT', 'ASRT', 'COMM']
N_L = 40
INJECT_L = 34

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(
    os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
    local_files_only=True, trust_remote_code=True)
cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
gold_j = [PARENTS.index(e2g[e]) for e in es]
pair_j = [PARENTS.index(c2g[PAIR_CLASS[e2c[e]]]) for e in es]
n = len(es)

st = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                      encoding='utf-8').read())
idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}


def layer_states(arm_sfx):
    """(n, L, W) per-entity states for '{arm}{ISA|BASE}|{e}'."""
    I = np.stack([st[:, idx[f'{arm_sfx}ISA|{e}']] for e in es]).astype(np.float64)
    B = np.stack([st[:, idx[f'{arm_sfx}BASE|{e}']] for e in es]).astype(np.float64)
    return I, B


Q0I, Q0B = layer_states('Q0')
op_own = Q0I[:, 39, :] - Q0B[:, 39, :]           # (n,W) L39 own diff
# P4040 actual injection vector: LOEO mates' mean diff (live P4040 used this)
op_loeo = np.empty_like(op_own)
for i, e in enumerate(es):
    mates = [x for x in es if e2c[x] == e2c[e] and x != e]
    ms = [es.index(x) for x in mates]
    op_loeo[i] = (Q0I[ms[0], 39, :] - Q0B[ms[0], 39, :]
                  + Q0I[ms[1], 39, :] - Q0B[ms[1], 39, :]) / 2

# per-arm entity diff stacks D[arm] (n, L, W)
Diffs = {}
for arm in ARMS + ['Q0']:
    I, B = layer_states(arm)
    Diffs[arm] = I - B

# ---- truth --------------------------------------------------------------
Lb = np.load(os.path.join(P40, 'logits_base.npy'), mmap_mode='r')


def dlogit(armdose, tok_j):
    L = np.load(os.path.join(P40, f'logits_{armdose}.npy'), mmap_mode='r')
    rows = np.array([i * 7 + gold_j[i] for i in range(n)])
    return np.array([float(L[r, cand[tok_j[i]]] - Lb[r, cand[tok_j[i]]])
                     for i, r in enumerate(rows)])


truth_g = {d: dlogit(f'same_{d}', gold_j) for d in ('0.5', '1.0', '2.0')}
truth_pair = dlogit('same_1.0', pair_j)

# ---- readout ------------------------------------------------------------
from safetensors.torch import safe_open
with safe_open(os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf',
                            'model-00004-of-00004.safetensors'),
               framework='pt') as f:
    Wg = f.get_tensor('lm_head.weight')[cand].float().numpy().astype(np.float64)
    gamma = f.get_tensor('model.norm.weight').float().numpy().astype(np.float64)
hbase = np.load(os.path.join(P40, 'states_full.npy')).astype(np.float64)
EPS = 1.5625e-7


def readout(vec):
    """vec (n,W) at L39 -> (n,7) first-order dlogit."""
    rms = np.sqrt((hbase ** 2).mean(-1, keepdims=True) + EPS)
    hv = (hbase * vec).sum(-1, keepdims=True) / (hbase.shape[1] * rms ** 3)
    dh = (vec / rms - hbase * hv) * gamma[None, :]
    return np.einsum('nd,kd->nk', dh, Wg)


K_SUB, RIDGE_REL = 16, 1e-2


def loo_map(X, Y):
    ux, sx, vtx = np.linalg.svd(X, full_matrices=False)
    B = vtx[:K_SUB].T
    Z, Yb = X @ B, Y @ B
    alpha = RIDGE_REL * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(K_SUB), Z.T @ Yb)
    return B @ Wl @ B.T


def maps_for(arms, l):
    X = np.concatenate([Diffs[a][:, l, :] for a in arms], axis=0)
    Y = np.concatenate([Diffs[a][:, l + 1, :] for a in arms], axis=0)
    return loo_map(X, Y)


def propagate(op, start, arms, stop=N_L - 1):
    v = op.copy()
    for l in range(start, stop):
        v = v @ maps_for(arms, l)
    return v


def perm_p(x, y, nperm=20000, seed=4181):
    rng = np.random.RandomState(seed)
    obs = spearmanr(x, y).statistic
    cnt = 0
    for _ in range(nperm):
        if spearmanr(rng.permutation(x), y).statistic >= obs if obs >= 0 \
                else spearmanr(rng.permutation(x), y).statistic <= obs:
            cnt += 1
    return obs, (cnt + 1) / (nperm + 1)


def report(label, pred_g, pred_pair):
    for d in ('1.0',):
        r = pearsonr(pred_g, truth_g[d])
        rho = spearmanr(pred_g, truth_g[d])
        pr = pearsonr(pred_pair, truth_pair)
        prho = spearmanr(pred_pair, truth_pair)
        print(f'{label} [{d}]: gold pearson={r.statistic:.3f}(p={r.pvalue:.4f}) '
              f'rho={rho.statistic:.3f} pair pearson={pr.statistic:.3f}'
              f'(p={pr.pvalue:.4f}) pair rho={prho.statistic:.3f} '
              f'pred_med={np.median(pred_g):.3f}')


print(f'truth gold med 0.5/1.0/2.0 = '
      f'{np.median(truth_g["0.5"]):.3f}/{np.median(truth_g["1.0"]):.3f}/'
      f'{np.median(truth_g["2.0"]):.3f}  pair med={np.median(truth_pair):.3f}')
r = pearsonr(truth_g['1.0'], 2 * truth_g['0.5'])
print(f'dose linearity: pearson(t1, 2*t0.5)={r.statistic:.3f} '
      f'med ratio={np.median(truth_g["1.0"] / np.where(np.abs(truth_g["0.5"]) > 1e-6, truth_g["0.5"], np.nan)):.3f}')

for name, op in (('own', op_own), ('loeo', op_loeo)):
    p = readout(op)
    report(f'V1_raw_{name}', p[np.arange(n), gold_j], p[np.arange(n), pair_j])

for name, op in (('own', op_own), ('loeo', op_loeo)):
    for start in (34, 32, 30, 20):
        pv = propagate(op, start, ['FILL'])
        p = readout(pv)
        report(f'V2_fill_s{start}_{name}', p[np.arange(n), gold_j],
               p[np.arange(n), pair_j])

for name, op in (('own', op_own), ('loeo', op_loeo)):
    pv = propagate(op, 34, ARMS)
    p = readout(pv)
    report(f'V3_pool4_s34_{name}', p[np.arange(n), gold_j], p[np.arange(n), pair_j])
    pv = propagate(op, 34, ['Q0'])
    p = readout(pv)
    report(f'V4_q0map_s34_{name}', p[np.arange(n), gold_j], p[np.arange(n), pair_j])

# permutation p for the two headline arms
for name, op in (('own', op_own), ('loeo', op_loeo)):
    p = readout(op)
    rho, pp = perm_p(p[np.arange(n), gold_j], truth_g['1.0'])
    print(f'permtest V1_raw_{name}: rho={rho:.3f} perm_p={pp:.4f}')

# norm-matched random control, 50 draws
rng = np.random.RandomState(4181)
rhos = []
for _ in range(50):
    c = rng.standard_normal(op_own.shape)
    c = c / np.linalg.norm(c, axis=1, keepdims=True) * np.linalg.norm(
        op_own, axis=1, keepdims=True)
    p = readout(c)
    rhos.append(spearmanr(p[np.arange(n), gold_j], truth_g['1.0']).statistic)
print(f'random_ctrl rho: mean={np.mean(rhos):.3f} p95={np.percentile(rhos, 95):.3f} '
      f'abs_max={np.max(np.abs(rhos)):.3f}')
print('DONE')
