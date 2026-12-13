# -*- coding: utf-8 -*-
"""P4021: gemma deep-decay layer anatomy (3.5x decay rate found in P4018).

Re-capture P4018 materials (276 sents) on gemma-3-4b-it with all-layer
states saved; per-layer C1u mu_cos profile, decay onset, layer-type
(full vs sliding attention) association, cone/domain-gap per layer.
GLM/Qwen comparison reads their frozen reports only.

Prereg: research/glm5/docs/P4021_GEMMA_ANATOMY_PREREG_v1.md
Materials: tests/glm5/result/p4012_t3_expand/materials.json (fb988ea0d53f830f)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4021_gemma_anatomy')
MAT_DIR = Path('tests/glm5/result/p4012_t3_expand')
MAT_SHA = 'fb988ea0d53f830f'
N_LAYERS = 34
MAIN_LAYER = 29
BATCH = 32
N_PERM = 2000
RNG_SEED = 40212
CONSIST_TOL = 1e-3
REF_REPORTS = {
    'GLM(4012)': 'tests/glm5/result/p4012_t3_expand/report_main.json',
    'Qwen14B(4017)': 'tests/glm5/result/p4017_qwen_t3/report_main.json',
}
GEMMA_REPORT = 'tests/glm5/result/p4018_gemma_t3/report_main.json'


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


def capture_states(model, seqs_ids):
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all = []
    with t.no_grad():
        for st in range(0, N, BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()) and bool(
                vb[:, width - 3].all()), 'tail cols not all content'
            r1, r2 = width - 2, width - 3
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    h = layer.pre_feedforward_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // BATCH + 1}/{(N + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(st_all, axis=1)


def engine_parity(model, sent):
    """Per-block sandwich parity (P4018 inheritance)."""
    t = model.t
    ids1 = model.tok.encode(sent, add_special_tokens=False)
    ids, vb, pos, mask, width = build_batch([ids1], model.tok.pad_token_id,
                                            'cuda')
    worst = 0.0
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids)
        ang = model.rope(xb, pos)
        for b in range(N_LAYERS):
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


def layer_metrics(mat, states):
    """Per-layer: C1u profile, cone, domain gap (gemma, all layers)."""
    Sl = {k: states[:, i] for k, i in mat['index'].items()}
    fit_d = mat['fit']
    lock_d = mat['lock']
    prof, cone_l, dom_l = {}, {}, {}
    for l in range(N_LAYERS):
        d_isa = {f'{d["e"]}|{d["c"]}':
                 Sl[f'D|{d["e"]}|{d["g"]}'][l]
                 - Sl[f'E|{d["e"]}|{d["c"]}'][l] for d in fit_d}
        dl_isa = {f'{d["e"]}|{d["c"]}':
                  Sl[f'DL|{d["e"]}|{d["g"]}'][l]
                  - Sl[f'E|{d["e"]}|{d["c"]}'][l] for d in lock_d}
        dh = {}
        for c in {d['c'] for d in fit_d}:
            rows = [d_isa[f'{d["e"]}|{d["c"]}'] for d in fit_d
                    if d['c'] == c]
            dh[c] = np.mean(rows, axis=0)
        tl, pl = [], []
        for d in lock_d:
            key = f'{d["e"]}|{d["c"]}'
            tl.append(dl_isa[key])
            pl.append(dh[d['c']])
        prof[l] = mu_cos(np.array(pl), np.array(tl))
        # cone per layer (fit entities within class)
        cone = []
        for c in {d['c'] for d in fit_d}:
            rows = [d_isa[f'{d["e"]}|{d["c"]}'] for d in fit_d
                    if d['c'] == c]
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    cone.append(angle_deg(rows[i], rows[j]))
        cone_l[l] = float(np.median(cone))
        # domain gap per layer (within vs across class operator angles)
        cs = sorted(dh.keys())
        c2g = {d['c']: d['g'] for d in fit_d}
        w_ang, a_ang = [], []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a = angle_deg(dh[cs[i]], dh[cs[j]])
                (w_ang if c2g[cs[i]] == c2g[cs[j]] else a_ang).append(a)
        dom_l[l] = float(np.median(a_ang) - np.median(w_ang))
    return prof, cone_l, dom_l


def selftest():
    assert abs(mu_cos(np.eye(2), np.eye(2)) - 1.0) < 1e-9
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.) \
        < 0.1
    h = sha256(MAT_DIR / 'materials.json')[:16]
    assert h == MAT_SHA, f'materials hash drift: {h}'
    r18 = json.loads(Path(GEMMA_REPORT).read_text(encoding='utf-8'))
    assert 'layer_profile_C1u' in r18 and r18['meta']['model'] \
        == 'gemma-3-4b-it'
    for name, f in REF_REPORTS.items():
        r = json.loads(Path(f).read_text(encoding='utf-8'))
        assert 'layer_profile_C1u' in r, name
    print('selftest ok', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_gemma3 import Engine
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    fe = {d['e'] for d in mat['fit']}
    if smoke:
        keys = sorted(k for k in S.keys()
                      if k.split('|')[0] in ('L', 'AC')
                      or k.split('|')[1] in fe)[:60]
    else:
        keys = sorted(S.keys())        # main: full 276 (P4018 identical)
    model = Engine()
    rel = engine_parity(model, S[sorted(S.keys())[0]])
    print(f'engine parity worst rel={rel:.4e}', flush=True)
    assert rel < 2e-2, 'parity failed'
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    mat['index'] = {k: i for i, k in enumerate(keys)}
    if smoke:
        print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)
        return
    # consistency check vs P4018 report at L29
    r18 = json.loads(Path(GEMMA_REPORT).read_text(encoding='utf-8'))
    # recompute lock-isa C1u at L29 (P4018 pipeline口径)
    prof, cone_l, dom_l = layer_metrics(mat, states)
    diff = abs(prof[MAIN_LAYER] - r18['layer_profile_C1u'][str(MAIN_LAYER)])
    print(f'consistency L29 profile diff={diff:.2e} (tol {CONSIST_TOL})',
          flush=True)
    assert diff < CONSIST_TOL, 'profile drift vs P4018'
    np.save(OUT / 'states_all_layers.npy', states)
    res = {'profile_C1u': prof, 'cone_per_layer': cone_l,
           'domgap_per_layer': dom_l,
           'layer_types': [str(x) for x in model.layer_types],
           'consistency_diff': float(diff),
           'engine_parity_rel': rel,
           'meta': {'n_sentences': len(keys), 'model': 'gemma-3-4b-it',
                    'materials_sha': MAT_SHA,
                    'prereg': 'P4021_GEMMA_ANATOMY_PREREG_v1.md',
                    'main_layer': MAIN_LAYER,
                    't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                             time.localtime(t0))}}
    # G-D1: decay onset d_75
    def d75(prof, n):
        for l in range(n):
            v = prof[l] if l in prof else prof[str(l)]
            if v < 0.75:
                return l / (n - 1)
        return 1.0
    d_g = d75(prof, N_LAYERS)
    refs = {}
    for name, f in REF_REPORTS.items():
        rp = json.loads(Path(f).read_text(encoding='utf-8'))
        n = len(rp['layer_profile_C1u'])
        refs[name] = {'d75': d75(rp['layer_profile_C1u'], n),
                      'profile': rp['layer_profile_C1u']}
    res['d75'] = {'gemma': d_g, **{k: v['d75'] for k, v in refs.items()}}
    res['g_D1'] = {
        'd75_gemma': d_g,
        'd75_min_ref': min(v['d75'] for v in refs.values()),
        'pass': bool(d_g < min(v['d75'] for v in refs.values()))}
    # G-D2: layer-type association on decay increments
    lt = ['full' if 'full' in x else 'sliding'
          for x in model.layer_types]
    delta = [prof[l - 1] - prof[l] for l in range(1, N_LAYERS)]
    lt_d = lt[1:]
    full_d = [d for d, t in zip(delta, lt_d) if t == 'full']
    slide_d = [d for d, t in zip(delta, lt_d) if t == 'sliding']
    obs = float(np.mean(slide_d) - np.mean(full_d))
    pooled = np.array(delta)
    n_f = len(full_d)
    rng = np.random.default_rng(RNG_SEED)
    cnt = 0
    for _ in range(N_PERM):
        idx = rng.permutation(len(pooled))
        if np.mean(pooled[idx[n_f:]]) - np.mean(pooled[idx[:n_f]]) >= obs:
            cnt += 1
    p_d2 = (cnt + 1) / (N_PERM + 1)
    res['g_D2'] = {
        'mean_delta_sliding': float(np.mean(slide_d)),
        'mean_delta_full': float(np.mean(full_d)),
        'obs_gap': obs, 'p_perm': p_d2,
        'pass': bool(obs > 0 and p_d2 < 0.05),
        'note': 'positive gap = sliding layers decay more'}
    res['ref_profiles'] = {k: v['profile'] for k, v in refs.items()}
    (OUT / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(json.dumps({k: res.get(k) for k in
                      ('d75', 'g_D1', 'g_D2')}, indent=1,
                     default=float))
    print('profile gemma:', {l: round(v, 3)
                             for l, v in sorted(prof.items(),
                                                key=lambda kv: int(kv[0]))})
    print('cone per layer (med):', {l: round(v, 1)
                                    for l, v in sorted(cone_l.items(),
                                                       key=lambda kv: int(kv[0]))})
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
