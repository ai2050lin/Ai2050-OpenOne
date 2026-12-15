#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4220 suppl — regeneration trajectory: paired sep(arm-rand) max6 for
L34..L39 from the frozen qwen_intervention.npz. Zero GPU, registry only
(no gates). Localizes where the flip arm's L34-erased separation
regenerates by L39."""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4220_other_intervention')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS_Q = 1e-06
LAYERS = list(range(34, 40))
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')


def load_two(md):
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        g = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    return W, g


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def max6_of(proj, gold_j):
    n = proj.shape[0]
    gi = np.arange(n)
    om = np.ones((n, 7), bool)
    om[gi, gold_j] = False
    return proj[om].reshape(n, 6).max(1), proj[gi, gold_j]


def paired_sep(a, b):
    d = a - b
    if np.abs(d).max() == 0:
        return float(np.median(d)), 1.0
    return float(np.median(d)), float(stats.wilcoxon(d).pvalue)


z = np.load(os.path.join(OUT, 'qwen_intervention.npz'), allow_pickle=True)
vz = np.load(os.path.join(OUT, 'injection_vectors.npz'))
gold_j = np.repeat(vz['gold_j'].astype(int), 7)   # per cloze row (7/entity)
Wq, gq = load_two(MODEL_DIR)
from transformers import AutoTokenizer  # noqa: E402
tq = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                   trust_remote_code=True)
cq = np.array([tq.encode(g, add_special_tokens=False)[0] for g in PARENTS])
W_eff = gq[None, :] * Wq[cq]
grows = z['gold_rows'].astype(int)
n = len(z['es'])

arms = ['same_2.0', 'mod_rand_2.0', 'mod_zero_2.0', 'mod_flip_2.0',
        'same_1.0', 'mod_flip_1.0', 'mod_rand_1.0']
res = {}
hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}
for arm in arms:
    res[arm] = {}
    for l in LAYERS:
        ha = z[f'h{l}_{arm}'].astype(np.float64)
        dr = rmsn(ha, EPS_Q) - rmsn(hb[l], EPS_Q)
        m6a, ga = max6_of(dr @ W_eff.T, gold_j)
        drb = rmsn(z[f'h{l}_rand_2.0'].astype(np.float64), EPS_Q) - \
            rmsn(hb[l], EPS_Q)
        m6b, _ = max6_of(drb @ W_eff.T, gold_j)
        m, p = paired_sep(m6a, m6b)
        res[arm][f'L{l}'] = {'sep_med': round(m, 4),
                             'p': float(f'{p:.2e}'),
                             'max6_med_arm': round(float(np.median(m6a)), 4),
                             'gold_med_arm': round(float(np.median(ga)), 4)}
    line = ' '.join(f"L{l}={res[arm][f'L{l}']['sep_med']:+.2f}"
                    for l in LAYERS)
    print(f'{arm}: {line}', flush=True)

with open(os.path.join(OUT, 'report_suppl_regeneration.json'), 'w',
          encoding='utf-8') as f:
    json.dump({'phase': 4220, 'suppl': 'regeneration_trajectory',
               'note': 'registry only, no gates; paired sep vs rand_2.0',
               'n_ent': n, 'trajectory': res}, f, indent=1,
              ensure_ascii=False, default=float)
print('saved report_suppl_regeneration.json')
