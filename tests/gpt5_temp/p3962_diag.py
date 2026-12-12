# -*- coding: utf-8 -*-
"""P3962 diagnostic: reconcile scan p0_mean (677) vs profile pos0 mean (4064)
for unit 6972 at L6 on NP32 rows. No file writes besides stdout txt."""
import sys

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch, forward_pass, make_prefix  # noqa
import p6x_mlp_carrier as p6x                                             # noqa
import p6c_isa_expanded as p6cA                                           # noqa

model = None
try:
    from kv_bf_qwen14 import Engine
    model = Engine()
    mat = p6x.true_material(p6cA, model, False)
    ents = mat['iso']
    pref = make_prefix(model.tok, 32)
    seqs = [model.tok.encode(pref + e, add_special_tokens=False)
            for e in ents[:8]]
    ids, vb, pos, mask, width = build_batch(seqs, model.tok.pad_token_id,
                                            'cuda')
    with model.t.no_grad():
        xb, cap = forward_pass(model, ids, vb, pos, mask, len(model.layers),
                               cap_layer=6, cap_idx=[6972])
    cap = cap.squeeze(-1)
    for i in range(len(seqs)):
        cols = [c for c in range(width) if vb[i, c]]
        p0col = [c for c in cols if pos[i, c].item() == 0]
        vals = [float(cap[i, c]) for c in p0col]
        rest = float(np.mean([cap[i, c] for c in cols if c not in p0col]))
        print(f'row{i} len={len(seqs[i])} p0cols={p0col} hh_p0={vals} '
              f'rest_mean={rest:.4f}', flush=True)
    mean_p0 = float(np.mean([float(cap[i, p0cols[i][0]])
                             for i in range(len(seqs))]))
    print(f'mean over rows hh_p0={mean_p0:.2f}', flush=True)
finally:
    if model is not None:
        model.close()
