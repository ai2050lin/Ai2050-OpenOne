# -*- coding: utf-8 -*-
"""TEMP probe for R4b feasibility (NOT an official phase).
Goal: verify whether write-side geometry (Q0 class operator at L39 from
P4024) can forward-predict P4040 dose-1.0 per-entity behavioral delta-logit
via a readout-consistent map.  This calibrates gate values only.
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
e2g = {p['e']: p['g'] for p in M20['pairs']}
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(
    os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
    local_files_only=True, trust_remote_code=True)
cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
gold_j = [PARENTS.index(e2g[e]) for e in es]
n = len(es)

# ---- write-side operator from P4024 Q0 at L39 -------------------------
st = np.load(os.path.join(P24, 'states_all_layers.npy'), mmap_mode='r')
m24 = json.loads(open(os.path.join(P24, 'materials.json'),
                      encoding='utf-8').read())
idx = {k: i for i, k in enumerate(sorted(m24['sentences'].keys()))}
Q0I = np.stack([st[39, idx[f'Q0ISA|{e}']] for e in es]).astype(np.float64)
Q0B = np.stack([st[39, idx[f'Q0BASE|{e}']] for e in es]).astype(np.float64)
op = Q0I - Q0B                              # (n,4096) write-side geometry

# ---- per-layer linear map: propagate op L20->L39 (P4179 recipe) --------
K_SUB = 16
RIDGE_REL = 1e-2
def loo_map(X, Y, k, rel):
    ux, sx, vtx = np.linalg.svd(X, full_matrices=False)
    B = vtx[:k].T                      # (4096,16)
    Z, Yb = X @ B, Y @ B
    alpha = rel * float((Z ** 2).sum() / max(Z.shape))
    Wl = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ Yb)  # (16,16)
    M = B @ Wl @ B.T                   # (4096,4096) full-space lift
    return M

# FILL arm entity diffs per layer (the arm P4179 used)
F_I = np.stack([st[:, idx[f'FILLISA|{e}']] for e in es])  # (n,40,4096)
F_B = np.stack([st[:, idx[f'FILLBASE|{e}']] for e in es])
D = (F_I - F_B).astype(np.float64)          # (n,40,4096)

# ---- behavioral truth from P4040 frozen logits ------------------------
Lb = np.load(os.path.join(P40, 'logits_base.npy'), mmap_mode='r')
La = np.load(os.path.join(P40, 'logits_same_1.0.npy'), mmap_mode='r')
truth = np.array([float(La[i * 7 + gold_j[i], cand[gold_j[i]]]
                        - Lb[i * 7 + gold_j[i], cand[gold_j[i]]])
                  for i in range(n)])
print(f'n={n} truth median={np.median(truth):.4f} mean={np.mean(truth):.4f} '
      f'neg_frac={np.mean(truth < 0):.3f}')

def readout_scores(vec, label):
    """vec: (n,4096) at L39. Project through final RMSNorm->lm_head."""
    from safetensors.torch import safe_open
    with safe_open(os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf',
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')[cand].float().numpy().astype(np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(np.float64)
    # base state h at L39 for the cloze context = P4040 full state
    hbase = np.load(os.path.join(P40, 'states_full.npy')).astype(np.float64)
    eps = 1.5625e-7
    # first-order delta-logit: d/dh [ RMSNorm(h) . Wg ] applied to vec
    rms = np.sqrt((hbase ** 2).mean(-1, keepdims=True) + eps)
    hv = (hbase * vec).sum(-1, keepdims=True) / (hbase.shape[1] * rms ** 2)
    dh = (vec / rms - hbase * hv) * gamma[None, :]
    pred = np.einsum('nd,kd->nk', dh, Wg)
    pg = pred[np.arange(n), gold_j]
    r = pearsonr(pg, truth)
    rho = spearmanr(pg, truth)
    print(f'{label}: pred_med={np.median(pg):.4f} pred_mean={np.mean(pg):.4f} '
          f'pearson={r.statistic:.3f}(p={r.pvalue:.4f}) '
          f'spearman={rho.statistic:.3f}(p={rho.pvalue:.4f}) '
          f'sign_agree={np.mean(np.sign(pg) == np.sign(truth)):.3f}')
    return pg

# V1: raw op at L39
p1 = readout_scores(op, 'V1_op_L39')
# V2: op propagated L34->L39 via FILL linear map composition
prop = op.copy()
for l in range(34, 39):
    M = loo_map(D[:, l, :], D[:, l + 1, :], K_SUB, RIDGE_REL)
    prop = prop @ M
p2 = readout_scores(prop, 'V2_op_propagated')
# V3: scaled op magnitude as predictor (norm)
opnorm = np.linalg.norm(op, axis=1)
r = spearmanr(opnorm, truth)
print(f'V3_opnorm: spearman={r.statistic:.3f}(p={r.pvalue:.4f})')
# V4: random direction control (norm-matched)
rng = np.random.RandomState(4179)
ctrl = rng.standard_normal((n, 4096))
ctrl = ctrl / np.linalg.norm(ctrl, axis=1, keepdims=True) * np.linalg.norm(op, axis=1, keepdims=True)
p4 = readout_scores(ctrl, 'V4_random_ctrl')
# V5: shuffled op (permutation of entity -> op mapping)
perm = rng.permutation(n)
p5 = readout_scores(op[perm], 'V5_shuffled_op')
print('DONE')
