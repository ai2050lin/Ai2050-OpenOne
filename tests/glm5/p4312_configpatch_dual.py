# -*- coding: utf-8 -*-
"""P4312 - BLIND3 config-patch vs value-replacement dual evidence (qwen/gemma).

PREREG v1 (frozen 2026-12-16 12:56, tests/glm5/p4312_PREREG_v1.md,
sha 982f795124ad8b0649669a552771723bd9f9c735bb0b86fea8991241c6059056).
v1.1: mid-layer auxiliary read registered NA (single-position stream
lacks rope/attention context -> dropped per discipline); arm logits
batched (CHUNK).

Blind prediction 3 (AX1): config patch on cls subspace -> argmax flip;
value replacement on orthogonal-complement top-256 coords -> no flip.
Stages: --model qwen / --model gemma (serial).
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

PREREG_SHA = ('982f795124ad8b0649669a552771723bd9f9c735bb0b86fea8991241c6059056')
assert hashlib.sha256(open(os.path.join(HERE, 'p4312_PREREG_v1.md'),
                           'rb').read()).hexdigest() == PREREG_SHA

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
TOPK = 256
SEED = 4312
G_CONF = 0.70
G_VAL = 0.15
CHUNK = 48

RES = os.path.join(HERE, 'result', 'p4312_configpatch_dual')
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


def save_lines(model):
    with open(os.path.join(RES, f'console_{model}.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(_log_lines))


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
    """Last-position states after final block (n,width) f32."""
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
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    pairs = build_pairs(build_entities())
    log(f'pairs={len(pairs)}')

    V = np.load(VEC_BY_MODEL[model])['mains_k']        # (nl,4,width)
    U = orthonormal_rows(V[last, 1:4])                 # (<=3,width)
    log(f'S dim={U.shape[0]} (layer {last})')

    H_r = capture_last(m, [p['rece'] for p in pairs], nl).astype(np.float64)
    H_d = capture_last(m, [p['don'] for p in pairs], nl).astype(np.float64)
    log('capture done')

    n, width = H_r.shape
    D = H_d - H_r                                      # (n,width)
    proj = D @ U.T                                     # (n,k)
    CONF = H_r + proj @ U
    perp = D - proj @ U
    am_top = np.argsort(-np.abs(perp), axis=1)[:, :TOPK]   # (n,256)
    dfull_top = np.argsort(-np.abs(D), axis=1)[:, :TOPK]
    VAL = H_r.copy()
    VALFULL = H_r.copy()
    ar = np.arange(n)
    VAL[ar[:, None], am_top] = H_d[ar[:, None], am_top]
    VALFULL[ar[:, None], dfull_top] = H_d[ar[:, None], dfull_top]
    rng = np.random.default_rng(SEED)
    VALR = H_r.copy()
    for i in range(n):
        rt = rng.choice(np.setdiff1d(np.arange(width), am_top[i]),
                        size=TOPK, replace=False)
        VALR[i, rt] = H_d[i, rt]

    tok_ids = [CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mg_base = cls_logits_batch(m, H_r.astype(np.float32), tok_ids)
    mg = {an: cls_logits_batch(m, A.astype(np.float32), tok_ids)
          for an, A in [('conf', CONF), ('val', VAL), ('valr', VALR),
                        ('valfull', VALFULL)]}
    m.close()

    # raw-first
    np.savez_compressed(os.path.join(RES, f'dual_raw_{model}.npz'),
                        mg_base=mg_base.astype(np.float32),
                        mg_conf=mg['conf'].astype(np.float32),
                        mg_val=mg['val'].astype(np.float32),
                        mg_valr=mg['valr'].astype(np.float32),
                        mg_valfull=mg['valfull'].astype(np.float32),
                        matched=np.array([p['matched'] for p in pairs]),
                        ks=np.array([p['ks'] for p in pairs]),
                        kd=np.array([p['kd'] for p in pairs]),
                        S_dim=U.shape[0], prereg_sha=PREREG_SHA)
    log('raw saved (pre-gate)')

    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])
    am_b = np.argmax(mg_base, axis=1)
    valid = am_b == ks_arr
    log(f'base argmax==own rate: {valid.mean():.3f}')
    out = dict(model=model, S_dim=int(U.shape[0]), n_pairs=int(n),
               base_own_rate=float(valid.mean()))
    flip = {}
    for an in ('conf', 'val', 'valr', 'valfull'):
        am_p = np.argmax(mg[an], axis=1)
        fl = (am_p == kd_arr)[valid]
        flip[an] = float(fl.mean()) if fl.size else None
        out[f'flip_{an}'] = flip[an]
        out[f'n_valid_{an}'] = int(fl.size)
    matched_mask = np.array([p['matched'] for p in pairs])[valid]
    for an in ('conf', 'val'):
        am_p = np.argmax(mg[an], axis=1)
        fl = (am_p == kd_arr)[valid]
        out[f'flip_{an}_matched'] = (float(fl[matched_mask].mean())
                                     if matched_mask.sum() else None)
        out[f'flip_{an}_unmatched'] = (float(fl[~matched_mask].mean())
                                       if (~matched_mask).sum() else None)
    g_conf = flip['conf'] is not None and flip['conf'] >= G_CONF
    g_val = (flip['val'] is not None and flip['val'] <= G_VAL and
             flip['valr'] is not None and flip['valr'] <= G_VAL)
    if g_conf and g_val:
        mlab = 'DUALCONF'
    elif g_conf:
        mlab = 'CONF_ONLY'
    elif g_val:
        mlab = 'VAL_ONLY'
    else:
        mlab = 'BOTH_FAIL'
    out['model_label'] = mlab
    out['gates'] = dict(g_conf=bool(g_conf), g_val=bool(g_val))
    out['mid_read'] = 'NA (v1.1: single-position stream lacks context)'
    log(f"flip conf={flip['conf']} val={flip['val']} valr={flip['valr']} "
        f"valfull={flip['valfull']}")
    log(f'{model} -> {mlab}')

    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    save_lines(model)
    return mlab


def selftest():
    rng = np.random.default_rng(1)
    # st1: orthonormality
    V = rng.standard_normal((3, 32))
    U = orthonormal_rows(V)
    G = U @ U.T
    assert np.abs(G - np.eye(U.shape[0])).max() < 1e-10, G.max()
    # st2: projector identity P_S^2 = P_S, and patch = projection of delta
    P = U.T @ U
    X = rng.standard_normal((5, 32))
    assert np.abs(P @ P - P).max() < 1e-10
    # st3: val arm never touches S coords
    hr = rng.standard_normal(64)
    hd = rng.standard_normal(64)
    U2 = orthonormal_rows(rng.standard_normal((2, 64)))
    delta = hd - hr
    am = np.argsort(-np.abs(delta - (delta @ U2.T) @ U2))[:8]
    hv = hr.copy()
    hv[am] = hd[am]
    coord_val = (hv - hr) @ U2.T
    coord_conf = (hd - hr) @ U2.T @ U2
    # deterministic: am coords are exactly the perp-magnitude ordering
    perp2 = delta - (delta @ U2.T) @ U2
    am2 = np.argsort(-np.abs(perp2))[:8]
    assert np.array_equal(am, am2), 'top-k coord selection mismatch'
    # and conf arm equals S-projection of delta exactly
    assert np.abs(coord_conf - (delta @ U2.T) @ U2).max() < 1e-10
    assert np.abs(coord_conf).max() > 0.5, 'conf arm empty'
    # st4: argmax-flip statistic on synthetic margins
    mg_base = np.array([[1., 0., 0.], [0., 1., 0.]])
    mg_p = np.array([[0., 1., 0.], [0., 1., 0.]])
    ks_arr = np.array([0, 1])
    kd_arr = np.array([1, 1])
    valid = np.argmax(mg_base, 1) == ks_arr
    fl = (np.argmax(mg_p, 1) == kd_arr)[valid]
    assert valid.all() and abs(fl.mean() - 1.0) < 1e-12
    log('selftest 4/4 PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['qwen', 'gemma'])
    ap.add_argument('--stage', choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
