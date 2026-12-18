# -*- coding: utf-8 -*-
"""P4315 - principal angles between CONF3 (k-slot axes) and PCA3 (delta top-3)
subspaces + LOO-PCA generalization, zero GPU (states replayed from P4314 npz).

PREREG v1 inline (frozen 2026-12-16 14:20, this header):
- Gate G-OVER: mean min principal angle < 20 deg -> CONF3 ~ PCA3 overlap.
- LOO-PCA: per class-pair (3x2=6 groups), PCA axes fit on OTHER 5 groups'
  deltas, applied to held-out group swap. Gate G-LOO: held-out PCA3 flip
  >= 0.5 -> low-dim subspace generalizes across class pairs.
Verdict: OVERLAP_<deg>_<LOOPASS|LOOFAIL>.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4315_PREREG_v1.md'),
                                 'rb').read()).hexdigest()

LAYERS_BY_MODEL = {'qwen': 40, 'gemma': 34}
VEC_BY_MODEL = {
    'qwen': os.path.join(HERE, 'result', 'p4305_qelem_factorial',
                         'vectors.npz'),
    'gemma': os.path.join(HERE, 'result', 'p4306_gelem_factorial',
                          'vectors.npz'),
}
RACE_RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
RES = os.path.join(HERE, 'result', 'p4315_principal_angles')
os.makedirs(RES, exist_ok=True)
CLS_WORDS = ['水果', '动物', '家电']
CLS_TOKEN1 = {
    'qwen': {'水果': 104618, '动物': 101239, '家电': 105530},
    'gemma': {'水果': 123784, '动物': 75324, '家电': 237350},
}
QUANT = ['一个', '两只', '三把', '一副']
COPULA = ['是', '属于', '叫做', '作为']

_log_lines = []
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    _log_lines.append(line)


def orthonormal_rows(V):
    U = []
    for v in V:
        w = np.asarray(v, np.float64).copy()
        for u in U:
            w = w - (w @ u) * u
        n = np.linalg.norm(w)
        if n > 1e-8:
            U.append(w / n)
    return np.stack(U) if U else np.zeros((0, V.shape[1]))


def principal_angles(U1, U2):
    """Min-angle spectrum (deg) between two row-orthonormal sets."""
    s = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def build_pairs():
    out = []
    for ks in CLS_WORDS:
        for kd in CLS_WORDS:
            if kd == ks:
                continue
            for q in QUANT:
                for cp in COPULA:
                    for d, c, e in ENTITIES:
                        out.append(dict(ks=ks, kd=kd, ent=e,
                                        rece=f'{q}{e}{cp}{ks}',
                                        don=f'{q}{e}{cp}{kd}'))
    return out


ENTITIES = None


def main(model):
    global ENTITIES
    import p4245_hierarchy_compress as P45
    ENTITIES = [(d, c, e) for d, dd in P45.HIER.items()
                for c, lst in dd['classes'].items() for e in [lst[0]]]
    pairs = build_pairs()
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    z = np.load(os.path.join(RACE_RES, f'states_{model}.npz'))
    H_r, H_d = z['H_r'].astype(np.float64), z['H_d'].astype(np.float64)
    assert H_r.shape[0] == len(pairs)
    V = np.load(VEC_BY_MODEL[model])['mains_k']
    U_conf = orthonormal_rows(V[last, 1:4])
    D = H_d - H_r
    U_pca = np.linalg.svd(D, full_matrices=False)[2][:3]

    # A) overlap (min principal angles)
    pa = principal_angles(U_conf, U_pca)
    mean_pa = float(pa.mean())
    # also vs full-delta PCA energy concentration
    ev = np.linalg.svd(D, compute_uv=False) ** 2
    ev_frac = (ev[:3] / ev.sum()).tolist()

    # B) LOO-PCA: fit on other 5 class-pair groups, swap held-out
    groups = sorted({(p['ks'], p['kd']) for p in pairs})
    gidx = {g: [i for i, p in enumerate(pairs)
                if (p['ks'], p['kd']) == g] for g in groups}
    tok_ids = [CLS_TOKEN1[model][w] for w in CLS_WORDS]
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    mg_base = np.load(os.path.join(RACE_RES,
                                   f'race_raw_{model}.npz'))['mg_base']
    valid_all = np.argmax(mg_base, axis=1) == np.array(
        [ks_idx[p['ks']] for p in pairs])
    loo_flips = {}
    import importlib
    mod = importlib.import_module('kv_bf_qwen14' if model == 'qwen'
                                  else 'kv_bf_gemma3')
    m = mod.Engine()
    hd_dt = m.model.lm_head.weight.dtype
    import torch as t
    for g in groups:
        hold = np.array(gidx[g])
        rest = np.array([i for i in range(len(pairs)) if i not in gidx[g]])
        U_loo = np.linalg.svd(D[rest], full_matrices=False)[2][:3]
        P = U_loo.T @ U_loo
        Ht = (H_r[hold] + (H_d[hold] - H_r[hold]) @ P.T).astype(np.float32)
        with t.no_grad():
            lg = m.logits(t.tensor(Ht, dtype=hd_dt).cuda()).float()
        am = lg[:, tok_ids].cpu().numpy().argmax(1)
        kd_arr = np.array([ks_idx[pairs[i]['kd']] for i in hold])
        v = valid_all[hold]
        loo_flips[f'{g[0]}->{g[1]}'] = float((am == kd_arr)[v].mean())
    m.close()

    loo_mean = float(np.mean(list(loo_flips.values())))
    over = mean_pa < 20.0
    loo_ok = loo_mean >= 0.5
    verdict = f'OVERLAP_{int(round(mean_pa))}deg_' + ('LOOPASS' if loo_ok
                                                      else 'LOOFAIL')
    out = dict(model=model, principal_angles_deg=[round(x, 2) for x in pa],
               mean_min_angle_deg=mean_pa, overlap_gate=bool(over),
               pca_energy_top3_frac=[round(x, 4) for x in ev_frac],
               loo_flips=loo_flips, loo_mean=loo_mean,
               loo_gate=bool(loo_ok), verdict=verdict,
               prereg_sha=PREREG_SHA)
    log(f'{model}: angles={out["principal_angles_deg"]} '
        f'energy3={out["pca_energy_top3_frac"]} loo={loo_flips} -> {verdict}')
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, f'console_{model}.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(_log_lines))
    return verdict


if __name__ == '__main__':
    for mdl in ('qwen', 'gemma'):
        main(mdl)
