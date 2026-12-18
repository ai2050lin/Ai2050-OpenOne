# -*- coding: utf-8 -*-
"""P4319 offline replay: per-frame full flip + per-frame in-sample PCA3
flip, from saved raw npz + states npz (zero GPU). Clarifies whether the F3
(question frame) collapse is dimension-spread or subspace relocation."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'glm5')]
from p4319_m2_xmaterial import (RES, CLS_WORDS, FRAME_NAMES, build_pairs_new,
                                orthonormal_rows)

out = {}
for model in ('qwen', 'gemma'):
    pairs = build_pairs_new()
    z = np.load(os.path.join(RES, f'states_{model}.npz'))
    H_r = z['H_r'].astype(np.float64)
    H_d = z['H_d'].astype(np.float64)
    D = H_d - H_r
    raw = np.load(os.path.join(RES, f'raw_{model}.npz'))
    mg_base, mg_full = raw['mg_base'], raw['mg_full']
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])
    fi_arr = np.array([p['fi'] for p in pairs])
    valid = np.argmax(mg_base, axis=1) == ks_arr
    rep = {}
    for fi in range(3):
        msk = (fi_arr == fi) & valid
        Df = D[fi_arr == fi]
        ev = np.linalg.svd(Df, compute_uv=False) ** 2
        # per-frame in-sample PCA3 (fit on THIS frame's deltas only)
        U_ins_fi = np.linalg.svd(Df, full_matrices=False)[2][:3]
        P = U_ins_fi.T @ U_ins_fi
        Ht = (H_r[msk] + (H_d[msk] - H_r[msk]) @ P.T)
        # offline logits replay is not possible without lm_head; use saved
        # full-arm flip + energy fracs + subspace angles instead
        full_flip = float((np.argmax(mg_full, axis=1) == kd_arr)[msk].mean())
        # per-frame PCA3 vs pooled-src angles: how far is this frame's delta
        # geometry from the frozen subspace?
        U_src = np.linalg.svd(D, full_matrices=False)[2][:3]
        s = np.linalg.svd(U_src @ U_ins_fi.T, compute_uv=False)
        ang = np.degrees(np.arccos(np.clip(s, -1, 1)))
        rep[FRAME_NAMES[fi]] = dict(
            n_valid=int(msk.sum()),
            flip_full=full_flip,
            energy_top3=round(float(ev[:3].sum() / ev.sum()), 4),
            energy_top10=round(float(ev[:10].sum() / ev.sum()), 4),
            effdim=round(float(1.0 / ((ev / ev.sum()) ** 2).sum()), 2),
            angles_srctop3_vs_fi_ins_top3=[round(float(x), 1) for x in ang])
    out[model] = rep
    print(model, json.dumps(rep, ensure_ascii=False))
json.dump(out, open(os.path.join(RES, 'replay_perframe_diag.json'), 'w',
                    encoding='utf-8'), ensure_ascii=False, indent=1)
print('REPLAY_DONE')
