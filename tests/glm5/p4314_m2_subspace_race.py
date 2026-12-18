# -*- coding: utf-8 -*-
"""P4314 - M2 prelude: same-dim subspace sufficiency race (qwen/gemma).

PREREG v1 (frozen 2026-12-16 13:55, tests/glm5/p4314_PREREG_v1.md).

Arms (all 3-dim swaps on LAST-layer last-position states):
  CONF3  = k-slot main-effect axes (frozen mains_k, GS-orthonormalized)
  PCA3   = top-3 PCA axes of the delta matrix (in-sample, strongest
           variance-size arm)
  RAND3  = random 3 orthonormal axes (seed 4314)
  FULL   = whole-state swap (upper bound, P4143 replication)
States are saved to npz right after capture (replayable, zero-GPU arms).
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

PREREG_SHA = 'PENDING'
LAYERS_BY_MODEL = {'qwen': 40, 'gemma': 34}
ENGINE_BY_MODEL = {'qwen': 'kv_bf_qwen14', 'gemma': 'kv_bf_gemma3'}
VEC_BY_MODEL = {
    'qwen': os.path.join(HERE, 'result', 'p4305_qelem_factorial',
                         'vectors.npz'),
    'gemma': os.path.join(HERE, 'result', 'p4306_gelem_factorial',
                          'vectors.npz'),
}
CLS_WORDS = ['水果', '动物', '家电']
CLS_TOKEN1 = {
    'qwen': {'水果': 104618, '动物': 101239, '家电': 105530},
    'gemma': {'水果': 123784, '动物': 75324, '家电': 237350},
}
SEED = 4314
G_CONF = 0.70
G_GAP = 0.30
CHUNK = 48

RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
os.makedirs(RES, exist_ok=True)

QUANT = ['一个', '两只', '三把', '一副']
COPULA = ['是', '属于', '叫做', '作为']

_log_lines = []
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    _log_lines.append(line)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def build_entities():
    import p4245_hierarchy_compress as P45
    ents = []
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            ents.append((d, c, lst[0]))
    assert len(ents) == 13
    return ents


def build_pairs(ents):
    out = []
    for ks in CLS_WORDS:
        for kd in CLS_WORDS:
            if kd == ks:
                continue
            for q in QUANT:
                for cp in COPULA:
                    for d, c, e in ents:
                        out.append(dict(
                            rece=f'{q}{e}{cp}{ks}',
                            don=f'{q}{e}{cp}{kd}',
                            ks=ks, kd=kd,
                            matched=(d == {'水果': '食物', '动物': '动物',
                                           '家电': '人工物'}[ks]),
                        ))
    return out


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


def capture_last(model, sents, nl):
    import torch as t
    import p4245_hierarchy_compress as P45
    out = []
    for st in range(0, len(sents), CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        nn, width = ids.shape
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(nl):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if nl == 34:                      # gemma sandwich
                        pp = xb + layer.post_attention_layernorm(
                            layer.self_attn.o_proj(z))
                        h = layer.pre_feedforward_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.post_feedforward_layernorm(
                            layer.mlp.down_proj(hh))
                    else:                             # qwen pre-norm
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
        out.append(xb[:, -1, :].float().cpu().numpy())
        if (st // CHUNK) % 8 == 0:
            log(f'  capture {st}/{len(sents)}')
    H = np.concatenate(out, 0)
    assert np.isfinite(H).all()
    return H


def cls_logits_batch(model, H, tok_ids):
    import torch as t
    outs = []
    hd = model.model.lm_head.weight.dtype
    for st in range(0, H.shape[0], CHUNK):
        with t.no_grad():
            lg = model.logits(t.tensor(H[st:st + CHUNK],
                                       dtype=hd).cuda()).float()
        outs.append(lg[:, tok_ids].cpu().numpy())
    return np.concatenate(outs, 0)


def main(model):
    np.random.seed(SEED)
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    log(f'--- {model}: nl={nl} last={last}')
    states_fp = os.path.join(RES, f'states_{model}.npz')
    if os.path.exists(states_fp):
        z = np.load(states_fp)
        H_r, H_d = z['H_r'], z['H_d']
        log(f'states reused from {states_fp} (n={H_r.shape[0]})')
    else:
        mod = importlib.import_module(ENGINE_BY_MODEL[model])
        m = mod.Engine()
        pairs = build_pairs(build_entities())
        log(f'pairs={len(pairs)}')
        H_r = capture_last(m, [p['rece'] for p in pairs], nl)
        H_d = capture_last(m, [p['don'] for p in pairs], nl)
        m.close()
        np.savez_compressed(states_fp, H_r=H_r, H_d=H_d)
        log('states saved (pre-arm)')

    V = np.load(VEC_BY_MODEL[model])['mains_k']
    U_conf = orthonormal_rows(V[last, 1:4])
    D = H_d.astype(np.float64) - H_r.astype(np.float64)
    # PCA3 on delta matrix (f64, SVD on centered? PREREG: raw delta SVD)
    Uc, sv, Vt = np.linalg.svd(D, full_matrices=False)
    U_pca = Vt[:3]                                     # right-singular rows
    rng = np.random.default_rng(SEED)
    A = rng.standard_normal((3, H_r.shape[1]))
    U_rand = orthonormal_rows(A)

    def patch(Hr, Hd, U):
        P = U.T @ U
        return Hr + (Hd - Hr) @ P.T

    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [CLS_TOKEN1[model][w] for w in CLS_WORDS]
    arms = {'conf3': (H_r, H_d, U_conf),
            'pca3': (H_r, H_d, U_pca),
            'rand3': (H_r, H_d, U_rand)}
    mg = {}
    mg['base'] = cls_logits_batch(m, H_r, tok_ids)
    mg['full'] = cls_logits_batch(m, H_d, tok_ids)
    for an, (hr, hd, U) in arms.items():
        Ht = patch(hr, hd, U)
        mg[an] = cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
        log(f'arm {an} logits done')
    m.close()

    np.savez_compressed(os.path.join(RES, f'race_raw_{model}.npz'),
                        **{f'mg_{k}': v.astype(np.float32)
                           for k, v in mg.items()},
                        prereg_sha=PREREG_SHA)
    log('raw saved (pre-gate)')

    pairs = build_pairs(build_entities())
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])
    valid = np.argmax(mg['base'], axis=1) == ks_arr
    out = dict(model=model, n_pairs=len(pairs),
               base_own_rate=float(valid.mean()))
    fr = {}
    for an in ('conf3', 'pca3', 'rand3', 'full'):
        f = (np.argmax(mg[an], axis=1) == kd_arr)[valid]
        fr[an] = float(f.mean())
        out[f'flip_{an}'] = fr[an]
        out[f'n_valid_{an}'] = int(f.size)
    gap = fr['conf3'] - max(fr['pca3'], fr['rand3'])
    out['gap_vs_best_baseline'] = gap
    g_min = fr['conf3'] >= G_CONF and gap >= G_GAP
    if g_min:
        mlab = 'MINPASS'
    elif max(fr['pca3'], fr['rand3']) >= fr['conf3'] - 0.10:
        mlab = 'MINFAIL'
    else:
        mlab = 'INCONCLUSIVE'
    out['model_label'] = mlab
    out['gate'] = dict(g_conf=bool(fr['conf3'] >= G_CONF),
                       g_gap=bool(gap >= G_GAP))
    log(f'flip conf3={fr["conf3"]} pca3={fr["pca3"]} rand3={fr["rand3"]} '
        f'full={fr["full"]} gap={gap:.3f} -> {mlab}')

    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, f'console_{model}.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(_log_lines))
    return mlab


if __name__ == '__main__':
    import hashlib as _h
    PREREG_SHA = _h.sha256(open(os.path.join(HERE, 'p4314_PREREG_v1.md'),
                                'rb').read()).hexdigest()
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['qwen', 'gemma'], required=True)
    a = ap.parse_args()
    main(a.model)
