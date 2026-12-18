# -*- coding: utf-8 -*-
"""P4269 supplementary: alpha-grid densification to settle segment
sensitivity of the gain ratio (post-hoc, marked in MEMO).
Arms: inj025, inj15 (intact), dmg_inj15 (damage bg)."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4077_gemmascale as P77          # noqa: E402
from p4269_gainscan import forward_gain, margins_of, RES, log, SEED  # noqa


def run():
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    t0 = time.time()
    pm, ent_seq, e2g, cids = build_cloze_safe(model)
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    Q = P66.s1p_basis(Vsh, Vpr, 4)
    v31 = Vsh[0]

    L0 = forward_gain(model, t, pm, None, 31)
    m0, ents = margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    log(f'supp anchor a0={a0:.10f}')
    par = np.array([e2g[e] for e in ents])
    elec_m = par == '家电'
    arms = {
        'inj025': dict(Q=None, dose=0.0, v_res=v31, alpha=0.25),
        'inj15': dict(Q=None, dose=0.0, v_res=v31, alpha=1.5),
        'dmg_inj15': dict(Q=Q, dose=1.0, v_res=v31, alpha=1.5),
    }
    out = {'a0': a0, 'arms': {}}
    for an, spec in arms.items():
        La = forward_gain(model, t, pm, spec['Q'], 31,
                          dose=spec['dose'], v_res=spec['v_res'],
                          alpha=spec['alpha'])
        ma, _ = margins_of(La, pm, cids, e2g)
        dm = ma - m0
        out['arms'][an] = {
            'dm_mean': float(dm.mean()),
            'elec_mean': float(dm[elec_m].mean()),
            'rest_mean': float(dm[~elec_m].mean())}
        log(f'{an}: elec={out["arms"][an]["elec_mean"]:+.3f} '
            f'rest={out["arms"][an]["rest_mean"]:+.3f}')
        del La
    model.close()
    out['elapsed'] = time.time() - t0
    with open(os.path.join(RES, 'report_supp.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f'supp done {out["elapsed"]:.0f}s')


def build_cloze_safe(model):
    import p4266_reset as P66
    return P66.build_cloze(model)


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    run()
