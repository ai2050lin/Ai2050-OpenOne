# -*- coding: utf-8 -*-
"""P3960 diag: locate the span-mean NC discrepancy between p3959 (0.2188)
and p3960 rest-split (~0.0625 weighted). Temp script."""
import sys

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
from p3952_s0_perpos import load_family                          # noqa: E402
from p3953_s1_stagea import make_prefix, capture_full, span_mean, \
    span_of                                                      # noqa: E402
from p3959_s4_stagec import generate, transfer_nc                # noqa: E402

from kv_bf_glm9 import Engine                                    # noqa: E402

fam, _r = load_family()
n_id = int(fam['A'][0])
model = Engine()
try:
    mat = p6x.true_material(p6cA, model, False)
    ents = mat['iso']
    labels = list(mat['ilabels'])
    print('n rows:', len(ents), 'chance:', round(1/len(set(labels)), 4))
    ent_ids = [model.tok.encode(e, add_special_tokens=False) for e in ents]
    lens = [len(x) for x in ent_ids]
    pref = make_prefix(model.tok, 32)
    prompts = [pref + e for e in ents]
    cap = capture_full(model, prompts, fam['A'])
    spans = span_of('NP', 32, lens, cap['valid'], cap['lpos'])
    Xtr = {L: span_mean(cap, L, spans) for L in (2, 4)}
    seqs, plens = generate(model, prompts, 24)
    capg = capture_full(model, None, fam['A'], ids_list=seqs)
    gspans = [[c for c in np.where(capg['valid'][i])[0]
               if capg['lpos'][i, c] >= plens[i]]
              for i in range(len(seqs))]
    print('gen seg cols per row (min/max):',
          min(len(g) for g in gspans), max(len(g) for g in gspans))
    for L in (2, 4):
        Xte = span_mean(capg, L, gspans)
        acc = transfer_nc(Xtr[L], Xte, labels)
        # centroid self-acc (sanity: training set separability)
        acc_tr = transfer_nc(Xtr[L], Xtr[L], labels)
        print(f'L{L}: gen-span NC={acc}  train-span self-NC={acc_tr}')
    # prompt-span Xte (no generation): entity span through same pipeline
    for L in (2, 4):
        acc_tr2 = transfer_nc(Xtr[L], span_mean(cap, L, spans), labels)
        print(f'L{L}: prompt-span NC (same rows as Xtr)={acc_tr2}')
    # ---- restatement split reproduced with p3960 code ----
    from p3960_s45_gen_nc_controls import restated_mask
    m_rest = restated_mask(seqs, plens, ent_ids)
    print('rest:', sum(m_rest), '/', len(m_rest))
    from p3960_s45_gen_nc_controls import max_cos
    Xte2 = {L: span_mean(capg, L, gspans) for L in (2, 4)}
    for L in (2, 4):
        i_r = [i for i in range(len(seqs)) if m_rest[i]]
        i_n = [i for i in range(len(seqs)) if not m_rest[i]]
        nc_r = transfer_nc(Xtr[L], [Xte2[L][k] for k in i_r],
                           [labels[k] for k in i_r]) if i_r else None
        nc_n = transfer_nc(Xtr[L], [Xte2[L][k] for k in i_n],
                           [labels[k] for k in i_n]) if i_n else None
        w = (sum(m_rest) * nc_r + (len(m_rest) - sum(m_rest)) * nc_n) \
            / len(m_rest) if i_r else nc_n
        print(f'L{L}: split rest={nc_r} norest={nc_n} weighted={w:.4f} '
              f'(full={transfer_nc(Xtr[L], Xte2[L], labels)})')
    print('ent mc:', max_cos(Xtr[2], Xte2[2], labels))
finally:
    model.close()
