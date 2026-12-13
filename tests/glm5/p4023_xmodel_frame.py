# -*- coding: utf-8 -*-
"""P4023: cross-model frame conditioning validation.

P4020 materials (216 sentences, frozen 8e1a1e92736cef8b) forwarded for
the FIRST time on qwen3-14B and gemma-3-4b-it (true blind for both;
GLM side closed in P4020). Same analysis口径 as P4020: cone (T1
within-class cross-entity), noise floor (same-entity cross-template),
G-C1 direction, G-C2 SS split -- all descriptive vs P4020 verdict.

Prereg: research/glm5/docs/P4023_XMODEL_FRAME_PREREG_v1.md
Serial GPU: qwen3-14B then gemma-3-4b-it.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

MAT_DIR = Path('tests/glm5/result/p4020_cone_src')
MAT_SHA = '8e1a1e92736cef8b'
OUT = Path('tests/glm5/result/p4023_xmodel_frame')
TEMPLATES = ['T1', 'T2', 'T3']
N_PERM = 2000
RNG_SEED = 40232

MODELS = {
    'qwen14': {
        'module': 'kv_bf_qwen14', 'n_layers': 40, 'main_layer': 34,
        'model_name': 'Qwen3-14B',
    },
    'gemma4': {
        'module': 'kv_bf_gemma3', 'n_layers': 34, 'main_layer': 29,
        'model_name': 'gemma-3-4b-it', 'sandwich': True,
    },
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def gemma_parity(model, sent, n_layers):
    t = model.t
    ids1 = model.tok.encode(sent, add_special_tokens=False)
    ids, vb, pos, mask, width = build_batch([ids1], model.tok.pad_token_id,
                                            'cuda')
    worst = 0.0
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids)
        ang = model.rope(xb, pos)
        for b in range(n_layers):
            with model.block(b) as layer:
                off = layer(hidden_states=xb,
                            position_embeddings=ang[
                                layer.self_attn.layer_type],
                            attention_mask=mask)
                if isinstance(off, tuple):
                    off = off[0]
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(1, width, -1)
                pp = xb + layer.post_attention_layernorm(
                    layer.self_attn.o_proj(z))
                h = layer.pre_feedforward_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                man = pp + layer.post_feedforward_layernorm(
                    layer.mlp.down_proj(hh))
                rel = float((man.float() - off.float()).norm()
                            / off.float().norm().clamp_min(1e-6))
                worst = max(worst, rel)
                xb = man
        return worst


def capture(model, seqs_ids, n_layers, sandwich):
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all = []
    with t.no_grad():
        for st in range(0, N, 32):
            chunk = seqs_ids[st:st + 32]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(n_layers):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if sandwich:
                        pp = xb + layer.post_attention_layernorm(
                            layer.self_attn.o_proj(z))
                        h = layer.pre_feedforward_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        out = pp + layer.post_feedforward_layernorm(
                            layer.mlp.down_proj(hh))
                    else:
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        out = pp + layer.mlp.down_proj(hh)
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // 32 + 1}/{(N + 31) // 32}', flush=True)
    return np.concatenate(st_all, axis=1)


def analyze(mat, states, L, n_layers):
    S = {k: states[L, i] for k, i in mat['index'].items()}
    pairs = mat['pairs']
    es = sorted({p['e'] for p in pairs})
    e2c = {p['e']: p['c'] for p in pairs}
    classes = sorted({p['c'] for p in pairs})
    D = {f'{p["tpl"]}|{p["e"]}':
         S[f'{p["tpl"]}ISA|{p["e"]}|{p["g"]}']
         - S[f'{p["tpl"]}BASE|{p["e"]}|{p["c"]}'] for p in pairs}
    cone = []
    for c in classes:
        ce = [e for e in es if e2c[e] == c]
        for i in range(len(ce)):
            for j in range(i + 1, len(ce)):
                cone.append(angle_deg(D[f'T1|{ce[i]}'], D[f'T1|{ce[j]}']))
    noise = []
    for e in es:
        for tk in ('T2', 'T3'):
            noise.append(angle_deg(D[f'T1|{e}'], D[f'{tk}|{e}']))
    pooled = np.array(cone + noise)
    is_cone = np.array([True] * len(cone) + [False] * len(noise))
    obs = float(np.median(pooled[is_cone]) - np.median(pooled[~is_cone]))
    rng = np.random.default_rng(RNG_SEED)
    cnt = 0
    for _ in range(N_PERM):
        idx = rng.permutation(len(pooled))
        if np.median(pooled[idx[is_cone]]) \
                - np.median(pooled[idx[~is_cone]]) >= obs:
            cnt += 1
    p_c1 = (cnt + 1) / (N_PERM + 1)
    # G-C2 style SS split per class
    be_gt = []
    for c in classes:
        ce = [e for e in es if e2c[e] == c]
        rows, ia, ib = [], [], []
        for tk in TEMPLATES:
            for e in ce:
                rows.append(D[f'{tk}|{e}'])
                ia.append(tk)
                ib.append(e)
        X = np.array(rows)
        m = X.mean(0)
        ss_tpl = 0.0
        ra = []
        for a in sorted(set(ia)):
            r = X[[i for i, x in enumerate(ia) if x == a]]
            ss_tpl += float(((r - r.mean(0)) ** 2).sum())
            ra.append(r - r.mean(0))
        R = np.vstack(ra)
        ss_e, ss_eps = 0.0, 0.0
        rb = []
        for b in sorted(set(ib)):
            r = R[[i for i, x in enumerate(ib) if x == b]]
            if len(r) > 1:
                ss_e += float(((r - r.mean(0)) ** 2).sum())
                rb.append(r - r.mean(0))
            else:
                rb.append(r)
        RB = np.vstack(rb)
        ss_eps = float(((RB - RB.mean(0)) ** 2).sum()) if len(RB) > 1 \
            else float((RB ** 2).sum())
        be_gt.append(ss_e > ss_eps)
    return {
        'cone_med_deg': float(np.median(cone)),
        'noise_med_deg': float(np.median(noise)),
        'noise_over_cone': float(np.median(noise))
        / max(float(np.median(cone)), 1e-9),
        'g_C1_direction': 'noise_gt_cone' if
        np.median(noise) > np.median(cone) else 'cone_gt_noise',
        'g_C1_p': p_c1,
        'g_C2_n_pos': int(sum(be_gt)), 'g_C2_of': len(be_gt),
    }


def run_model(key):
    cfg = MODELS[key]
    mod = __import__(cfg['module'], fromlist=['Engine'])
    model = mod.Engine()
    if cfg.get('sandwich'):
        mat = json.loads((MAT_DIR / 'materials.json').read_text(
            encoding='utf-8'))
        s0 = mat['sentences'][sorted(mat['sentences'].keys())[0]]
        rel = gemma_parity(model, s0, cfg['n_layers'])
        print(f'[{key}] parity worst rel={rel:.4e}', flush=True)
        assert rel < 2e-2, 'parity failed'
        del rel
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    keys = sorted(S.keys())
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'[{key}] forward {len(seqs)} sentences', flush=True)
    states = capture(model, seqs, cfg['n_layers'],
                     cfg.get('sandwich', False))
    assert states.shape == (cfg['n_layers'], len(keys), model.width)
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = analyze(mat, states, cfg['main_layer'], cfg['n_layers'])
    res['meta'] = {'model': cfg['model_name'],
                   'main_layer': cfg['main_layer'],
                   'materials_sha': MAT_SHA, 'n_sentences': len(keys),
                   'blind': True}
    np.save(OUT / f'states_{key}.npy', states)
    del model
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return res


def selftest():
    assert sha256(MAT_DIR / 'materials.json')[:16] == MAT_SHA
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.) \
        < 0.1
    assert abs(mu_cos(np.eye(2), np.eye(2)) - 1.0) < 1e-9
    m = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    assert len(m['sentences']) == 216
    print('selftest ok', flush=True)


def main(mode):
    t0 = time.time()
    selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    if mode == 'main':
        for key in MODELS:
            print(f'=== {key} ===', flush=True)
            results[key] = run_model(key)
            print(json.dumps(results[key], indent=1, default=float),
                  flush=True)
        # prereg gates
        q, g = results['qwen14'], results['gemma4']
        x1 = bool(q['noise_med_deg'] > q['cone_med_deg']
                  and g['noise_med_deg'] > g['cone_med_deg'])
        r_q = q['noise_over_cone']
        r_g = g['noise_over_cone']
        glm_c, glm_n = 26.48, 76.61        # P4020 frozen values
        r_gl = glm_n / glm_c
        x2_order = [r_g, r_q, r_gl]
        x2 = bool(r_g > r_q > r_gl)
        gates = {'g_X1': {'pass': x1,
                          'detail': {'qwen_dir': q['g_C1_direction'],
                                     'gemma_dir': g['g_C1_direction']}},
                 'g_X2': {'pass': x2, 'ratio_order_gemma_qwen_glm':
                          x2_order,
                          'ratios': {'gemma': r_g, 'qwen': r_q,
                                     'glm': r_gl}}}
        (OUT / 'report_main.json').write_text(
            json.dumps({'models': results, 'gates': gates},
                       ensure_ascii=False, indent=1, default=float),
            encoding='utf-8')
        print(json.dumps(gates, indent=1, default=float), flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['selftest', 'main'])
    a = ap.parse_args()
    main(a.mode)
