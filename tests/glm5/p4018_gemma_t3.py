# -*- coding: utf-8 -*-
"""P4018: cross-model T3 BLIND exam #3 -- gemma-3-4b-it repeats the
P4012 expanded-domain exam with identical materials, gates, and protocol.
True lockbox: materials never forwarded on gemma-3-4b-it before main.

Prereg: research/glm5/docs/P4018_GEMMA_T3_PREREG_v1.md
Materials: tests/glm5/result/p4012_t3_expand/materials.json
           sha256 fb988ea0d53f830f (frozen)

Derived from p4017_qwen_t3.py. gemma-3 differences (prereg section 2):
- sandwich norm forward (post_attention_layernorm on attn output,
  post_feedforward_layernorm on mlp output before residual add)
- N_LAYERS 34, MAIN_LAYER 29 (0.853 ratio, mirrors L34/40)
- gemma tokenizer scope: multi-token g/c/e allowed (tail structure
  checked instead); GD5 uses first g token (descriptive only)
- engine parity tripwire: manual sandwich flow vs Gemma3TextModel
  official forward, rel err < 2e-2 (bf16)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4018_gemma_t3')
MAT_DIR = Path('tests/glm5/result/p4012_t3_expand')
MAT_SHA = 'fb988ea0d53f830f'
N_LAYERS = 34
MAIN_LAYER = 29                     # L29 primary readout (prereg, 0.853 ratio)
GATE_MU = 0.40                      # G-T3a primary
GATE_DRHO = 0.10                    # G-T3a baseline gap
GATE_ADD = 0.03                     # G-T3b additive replication
GATE_OS_GAP = 5.0                   # G-T3c operator-space gap (deg)
CONE_BAND = (20.0, 45.0)            # G-T3d cone band
RIDGE_LAMBDAS = (0.1, 1.0, 10.0)
LAM_MAX = 1e5
PCA_B3 = 32
BATCH = 32
N_PERM = 2000
RNG_SEED = 40122
PARITY_REL = 2e-2                   # engine parity tripwire


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- utils
def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def ridge_fit(X, Y, lam):
    xm = X.mean(0, keepdims=True)
    Xc = X - xm
    d = X.shape[1]
    G = Xc.T @ Xc + lam * np.eye(d)
    W = np.linalg.solve(G, Xc.T @ (Y - Y.mean(0, keepdims=True)))
    return xm, W, Y.mean(0, keepdims=True)


def ridge_apply(xm, W, ym, X):
    return (X - xm) @ W + ym


def loo_lambda(X, Y):
    grid = list(RIDGE_LAMBDAS)
    best, best_l = np.inf, grid[0]
    while True:
        for lam in grid:
            errs = []
            for i in range(len(X)):
                m = np.ones(len(X), bool)
                m[i] = False
                xm, W, ym = ridge_fit(X[m], Y[m], lam)
                errs.append(float(((ridge_apply(xm, W, ym, X[i:i + 1])
                                    - Y[i:i + 1]) ** 2).sum()))
            e = float(np.mean(errs))
            if e < best:
                best, best_l = e, lam
        # extend ONLY when the optimum sits on the top endpoint
        if max(grid) < LAM_MAX and best_l >= max(grid) - 1e-12:
            grid = [max(grid) * 10]
            continue
        break
    return best_l


def pca_basis(V, k):
    m = V.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(V - m, full_matrices=False)
    return m, Vt[:k]


def pca_proj(v, m, comps):
    return (v - m) @ comps.T @ comps + m


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------- parity gate
def engine_parity(model, sent):
    """Per-block manual sandwich flow vs official Gemma3DecoderLayer.forward
    (prereg tripwire). All 34 blocks checked; bf16 tolerance 2e-2 rel."""
    t = model.t
    ids1 = model.tok.encode(sent, add_special_tokens=False)
    ids, vb, pos, mask, width = build_batch([ids1], model.tok.pad_token_id,
                                            'cuda')
    r1 = width - 2
    worst = 0.0
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids)
        ang = model.rope(xb, pos)
        for b in range(N_LAYERS):
            with model.block(b) as layer:
                # official block forward (same prepared mask)
                off = layer(hidden_states=xb,
                            position_embeddings=ang[
                                layer.self_attn.layer_type],
                            attention_mask=mask)
                if isinstance(off, tuple):
                    off = off[0]
                # manual sandwich flow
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
                print(f'block {b:2d} rel {rel:.3e}', flush=True)
                xb = man
        logits = model.logits(xb)[0, r1]
        assert bool(t.isfinite(logits).all()), 'parity logits not finite'
        return worst, int(vb[0, r1].item()), int(vb.sum(0)[0].item())


# --------------------------------------------------------------- capture
def capture_states(model, seqs_ids):
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all, lr1_all, lr2_all = [], [], []
    with t.no_grad():
        for st in range(0, N, BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()) and bool(
                vb[:, width - 3].all()), 'tail cols not all content'
            r1, r2 = width - 2, width - 3        # right-aligned constants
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
                if b == N_LAYERS - 1:
                    lr1_all.append(model.logits(
                        out[range(nn), r1]).float().cpu().numpy())
                    lr2_all.append(model.logits(
                        out[range(nn), r2]).float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // BATCH + 1}/{(N + BATCH - 1) // BATCH}',
                  flush=True)
    return (np.concatenate(st_all, axis=1),
            np.concatenate(lr1_all), np.concatenate(lr2_all))


# ------------------------------------------------------------ pipeline
def run_pipeline(mat, states, lr2, tok, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    Sl = {k: states[:, i] for k, i in mat['index'].items()}
    e2c = mat['e2c']

    fit_d = [d for d in mat['fit']]
    d_isa_fit = np.array([S[f'D|{d["e"]}|{d["g"]}']
                          - S[f'E|{d["e"]}|{d["c"]}'] for d in fit_d])
    fit_attr = [a for a in mat['attr_pairs'] if a['fit']]
    d_attr_fit = np.array([S[f'A|{a["e"]}|{a["p"]}']
                           - S[f'E|{a["e"]}|{a["c"]}'] for a in fit_attr])
    all_fit = np.vstack([d_isa_fit, d_attr_fit])
    X_fit = np.vstack([S[f'E|{d["e"]}|{d["c"]}'] for d in fit_d]
                      + [S[f'E|{a["e"]}|{a["c"]}'] for a in fit_attr])

    lam = loo_lambda(X_fit, all_fit)
    print('stage: base loo done', lam, flush=True)
    xm, W, ym = ridge_fit(X_fit, all_fit, lam)
    dbar = all_fit.mean(0)
    m32, c32 = pca_basis(all_fit, PCA_B3)
    print('stage: bases done', flush=True)

    dhat_isa_2, dhat_isa_1 = {}, {}
    for c in {d['c'] for d in fit_d}:
        rows = [d_isa_fit[j] for j, d in enumerate(fit_d)
                if d['c'] == c]
        dhat_isa_2[c] = np.mean(rows, axis=0)
        dhat_isa_1[c] = rows[0]
    dhat_attr_2, dhat_attr_1 = {}, {}
    for cw in {(a['c'], a['p']) for a in fit_attr}:
        rows = [d_attr_fit[j] for j, a in enumerate(fit_attr)
                if (a['c'], a['p']) == cw]
        dhat_attr_2[cw] = np.mean(rows, axis=0)
        dhat_attr_1[cw] = rows[0]

    classes_sorted = sorted({a['c'] for a in fit_attr})
    words_sorted = sorted({a['p'] for a in fit_attr})
    ci = {c: i for i, c in enumerate(classes_sorted)}
    wi = {w: len(classes_sorted) + i
          for i, w in enumerate(words_sorted)}

    def design(cs, ws):
        X = np.zeros((len(cs), len(classes_sorted)
                      + len(words_sorted)))
        for i, (c, w) in enumerate(zip(cs, ws)):
            X[i, ci[c]] = 1.0
            X[i, wi[w]] = 1.0
        return X

    Xa = design([a['c'] for a in fit_attr], [a['p'] for a in fit_attr])
    lam_a = loo_lambda(Xa, d_attr_fit)
    print('stage: attr loo done', lam_a, flush=True)
    xma, Wa, yma = ridge_fit(Xa, d_attr_fit, lam_a)

    def m1_attr(c, w):
        x = np.zeros((1, len(classes_sorted) + len(words_sorted)))
        x[0, ci[c]] = 1.0
        x[0, wi[w]] = 1.0
        return ridge_apply(xma, Wa, yma, x)[0]

    lock_isa = ([{'e': d['e'], 'c': d['c'], 'g': d['g']}
                 for d in mat['fit']] if smoke else mat['lock'])
    lock_attr = (fit_attr if smoke
                 else [a for a in mat['attr_pairs']
                       if not a['fit']])
    dk = 'D|' if smoke else 'DL|'
    ak = 'A|' if smoke else 'AL|'
    res = {'lambda': lam, 'lambda_attr': lam_a, 'mu_cos': {},
           'mu_cos_by_domain': {}}
    true_l, dom_l = [], []
    pred = {'C1u': [], 'C1_single': [], 'B0': [], 'B2': [], 'B3': []}
    for d in lock_isa:
        base = S[f'E|{d["e"]}|{d["c"]}']
        true_l.append(S[f'{dk}{d["e"]}|{d["g"]}'] - base)
        pred['C1u'].append(dhat_isa_2[d['c']])
        pred['C1_single'].append(dhat_isa_1[d['c']])
        pred['B0'].append(dbar)
        pred['B2'].append(ridge_apply(xm, W, ym, base[None, :])[0])
        pred['B3'].append(pca_proj(pred['B2'][-1], m32, c32))
        dom_l.append('isa')
    for a in lock_attr:
        base = S[f'E|{a["e"]}|{a["c"]}']
        true_l.append(S[f'{ak}{a["e"]}|{a["p"]}'] - base)
        pred['C1u'].append(m1_attr(a['c'], a['p']))
        pred['C1_single'].append(dhat_attr_1[(a['c'], a['p'])])
        pred['B0'].append(dbar)
        pred['B2'].append(ridge_apply(xm, W, ym, base[None, :])[0])
        pred['B3'].append(pca_proj(pred['B2'][-1], m32, c32))
        dom_l.append('attr')
    T = np.array(true_l)
    doms = np.array(dom_l)
    for k in pred:
        P = np.array(pred[k])
        res['mu_cos'][k] = mu_cos(P, T)
        for dom in ('isa', 'attr'):
            msk = doms == dom
            res['mu_cos_by_domain'].setdefault(dom, {})[k] = \
                mu_cos(P[msk], T[msk])

    if not smoke:
        best_base = max(res['mu_cos'][b] for b in ('B0', 'B2', 'B3'))
        c1u = res['mu_cos']['C1u']
        gap = c1u - best_base
        res['g_T3a'] = {
            'mu_c1u': c1u, 'best_baseline': best_base, 'gap': gap,
            'pass': bool(c1u >= GATE_MU and gap >= GATE_DRHO)}
        res['g_T3b'] = {
            'mu_m1_attr': res['mu_cos_by_domain']['attr']['C1u'],
            'mu_single_attr':
                res['mu_cos_by_domain']['attr']['C1_single'],
            'gap': res['mu_cos_by_domain']['attr']['C1u']
            - res['mu_cos_by_domain']['attr']['C1_single'],
            'pass': bool(res['mu_cos_by_domain']['attr']['C1u']
                         - res['mu_cos_by_domain']['attr']['C1_single']
                         >= GATE_ADD)}

        cs = sorted(dhat_isa_2.keys())
        c2g = {d['c']: d['g'] for d in mat['fit']}
        w_ang, a_ang = [], []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                ang = angle_deg(dhat_isa_2[cs[i]], dhat_isa_2[cs[j]])
                (w_ang if c2g[cs[i]] == c2g[cs[j]] else a_ang).append(
                    ang)
        obs_gap = float(np.median(a_ang) - np.median(w_ang))
        pooled = np.array(w_ang + a_ang)
        n_w = len(w_ang)
        rng = np.random.default_rng(RNG_SEED)
        cnt = 0
        for _ in range(N_PERM):
            idx = rng.permutation(len(pooled))
            if np.median(pooled[idx[n_w:]]) \
                    - np.median(pooled[idx[:n_w]]) >= obs_gap:
                cnt += 1
        p_perm = (cnt + 1) / (N_PERM + 1)
        res['g_T3c'] = {
            'within_med_deg': float(np.median(w_ang)),
            'across_med_deg': float(np.median(a_ang)),
            'gap_deg': obs_gap, 'p_perm': p_perm,
            'pass': bool(obs_gap >= GATE_OS_GAP and p_perm < 0.05)}

        cone = []
        by_c = {}
        for j, d in enumerate(fit_d):
            by_c.setdefault(d['c'], []).append(d_isa_fit[j])
        for c, rows in by_c.items():
            for i in range(len(rows)):
                for jj in range(i + 1, len(rows)):
                    cone.append(angle_deg(rows[i], rows[jj]))
        cone_med = float(np.median(cone))
        res['g_T3d'] = {
            'cone_med_deg': cone_med, 'n_pairs': len(cone),
            'band': list(CONE_BAND),
            'pass': bool(CONE_BAND[0] <= cone_med <= CONE_BAND[1])}

        verdict = ('T3_PASS' if all(res[g]['pass']
                                    for g in ('g_T3a', 'g_T3b',
                                              'g_T3c', 'g_T3d'))
                   else 'T3_PARTIAL' if res['g_T3a']['pass']
                   else 'T3_FAIL')
        res['verdict'] = verdict

    if not smoke:
        pn_ang, pn_norm = [], []
        for p_ in mat['pseudo_isa']:
            c_true = e2c[p_['e']]
            pd = S[f'PSEUDO_ISA|{p_["e"]}|{p_["g_star"]}'] \
                - S[f'E|{p_["e"]}|{c_true}']
            dhat = dhat_isa_2[c_true]
            pn_norm.append(float(np.linalg.norm(pd)))
            pn_ang.append(angle_deg(pd, dhat))
        tn = [float(np.linalg.norm(t)) for t in T[:len(lock_isa)]]
        res['pseudo'] = {
            'norm_ratio_med': float(np.median(pn_norm)
                                    / max(np.median(tn), 1e-12)),
            'angle_med_deg': float(np.median(pn_ang))}

    pref_gap = []
    for d in lock_isa:
        g_tok = tok.encode(d['g'], add_special_tokens=False)[0]  # gemma scope: first token
        c_tok = tok.encode(d['c'], add_special_tokens=False)[0]
        row = lr2[mat['index'][f'E|{d["e"]}|{d["c"]}']]
        pref_gap.append(float(row[g_tok] - row[c_tok]))
    res['gd5_logit'] = {
        'median_pref_gap_isa': float(np.median(pref_gap)),
        'frac_L2_preferred': float(np.mean(np.array(pref_gap) > 0)),
        'note': 'gemma scope: first g/c token only (multi-token words)'}

    prof = {}
    for l in range(N_LAYERS):
        dh = {}
        for c in {d['c'] for d in fit_d}:
            rows = [Sl[f'D|{d["e"]}|{d["g"]}'][l]
                    - Sl[f'E|{d["e"]}|{d["c"]}'][l]
                    for d in fit_d if d['c'] == c]
            dh[c] = np.mean(rows, axis=0)
        tl, pl = [], []
        for d in lock_isa:
            tl.append(Sl[f'{dk}{d["e"]}|{d["g"]}'][l]
                      - Sl[f'E|{d["e"]}|{d["c"]}'][l])
            pl.append(dh[d['c']])
        prof[l] = mu_cos(np.array(pl), np.array(tl))
    res['layer_profile_C1u'] = prof
    return res


# -------------------------------------------------------------- modes
def selftest():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert abs(mu_cos(a, a) - 1.0) < 1e-9
    assert abs(mu_cos(a, np.array([[0.0, 1.0], [2.0, 0.0]]))) < 1e-9
    X = np.random.default_rng(0).normal(size=(20, 6))
    Wt = np.random.default_rng(1).normal(size=(6, 4))
    Y = X @ Wt
    xm, W, ym = ridge_fit(X, Y, 1e-8)
    assert np.abs(ridge_apply(xm, W, ym, X) - Y).max() < 1e-6
    rng = np.random.default_rng(2)
    V = rng.normal(size=(50, 10)) * np.array(
        [10.0 ** (9 - i) for i in range(10)])
    m, comps = pca_basis(V, 2)
    R = pca_proj(V, m, comps)
    assert (np.linalg.norm(R - V) / np.linalg.norm(V - V.mean(0))) < 0.1
    lam = loo_lambda(np.random.default_rng(3).normal(size=(16, 8)),
                     np.random.default_rng(4).normal(size=(16, 8)))
    assert 0.1 <= lam <= LAM_MAX
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.0) \
        < 0.1
    assert abs(angle_deg(np.array([1., 0]), np.array([1., 0]))) < 0.01
    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
    h = sha256(MAT_DIR / 'materials.json')[:16]
    assert h == MAT_SHA, f'materials hash drift: {h}'
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    fe = {d['e'] for d in mat['fit']}
    le = {d['e'] for d in mat['lock']}
    assert not (fe & le) and len(fe) == 24 and len(le) == 24
    from collections import Counter
    cf = Counter(d['c'] for d in mat['fit'])
    cl = Counter(d['c'] for d in mat['lock'])
    assert all(v == 2 for v in cf.values()) and \
        all(v == 2 for v in cl.values())
    assert all(len(v) == 4 for v in mat['groups'].values()) and \
        len(mat['groups']) == 3
    # gemma tokenizer scope (prereg v1): tail structure, no BOS protocol
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/gemma-3-4b-it',
                                        local_files_only=True)
    g_nt = {g: len(tok.encode(g, add_special_tokens=False))
            for g in {d['g'] for d in mat['fit'] + mat['lock']}}
    assert max(g_nt.values()) <= 2, g_nt          # gemma scope
    bad = 0
    for k, st_ in mat['sentences'].items():
        if k.startswith(('E|', 'DL|', 'D|', 'A|', 'AL|')):
            ids = tok.encode(st_, add_special_tokens=False)
            if tok.decode([ids[-2]]) not in st_[:-1]:
                bad += 1
    assert bad == 0, f'tail-token structure violations: {bad}'
    print('selftest ok (gemma tokenizer scope passed)', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_gemma3 import Engine
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {}
    for g, cs in mat['groups'].items():
        for c, es in cs.items():
            for e in es:
                e2c[e] = c
    mat['e2c'] = e2c
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        fe = {d['e'] for d in mat['fit']}
        keep = []
        for k in keys:
            parts = k.split('|')
            if parts[0] in ('L', 'AC'):
                keep.append(k)
            elif parts[1] in fe:
                keep.append(k)
        keys = sorted(set(keep))
        assert len(keys) < 200
    model = Engine()
    # prereg tripwire: per-block manual sandwich flow vs official forward
    rel, vb_r1, vb_len = engine_parity(model, S[keys[0]])
    print(f'engine parity worst rel={rel:.4e} (gate {PARITY_REL})',
          flush=True)
    assert rel < PARITY_REL, 'sandwich flow parity failed'
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states, lr1, lr2 = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), \
        states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = run_pipeline(mat, states, lr2, model.tok, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys),
                   'materials_sha': MAT_SHA,
                   'engine_sha': 'gemma3-streaming',
                   'model': 'gemma-3-4b-it',
                   'engine_parity_rel': rel,
                   'prereg': 'P4018_GEMMA_T3_PREREG_v1.md',
                   'main_layer': MAIN_LAYER,
                   'bos': False,
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    show = ['verdict', 'g_T3a', 'g_T3b', 'g_T3c', 'g_T3d', 'pseudo',
            'gd5_logit', 'lambda', 'lambda_attr', 'mu_cos',
            'mu_cos_by_domain']
    print(json.dumps({k: res.get(k) for k in show},
                     ensure_ascii=False, indent=1, default=float))
    if not smoke:
        lp = res['layer_profile_C1u']
        print('layer profile C1u mu_cos:',
              {l: round(v, 3) for l, v in sorted(lp.items())})
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
