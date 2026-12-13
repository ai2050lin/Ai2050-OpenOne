# -*- coding: utf-8 -*-
"""P4019: G-T3b word-effect mechanism dissection (GLM reference model).

Question: why does the M1 additive word-correction fail to beat C1_single
on all three models (G-T3b 0.030/0.019/-0.050)?
- H-amp: word effect exists but norm is small
- H-orth: words are nested in classes (rank deficiency); the (c,w) joint
  operator carries information beyond class + within-class word contrast
- H-shrink: ridge lambda squashes the word term

Materials: p4012_t3_expand (GLM-opened; exploratory dissection, no
blind claim). Capture E 24 + A 96 = 120 sentences, all layers, L34 main.

Prereg: research/glm5/docs/P4019_WEFF_PREREG_v1.md
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4019_weff')
MAT_DIR = Path('tests/glm5/result/p4012_t3_expand')
MAT_SHA = 'fb988ea0d53f830f'
N_LAYERS = 40
MAIN_LAYER = 34
BATCH = 32
N_PERM = 2000
RNG_SEED = 40122
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
GATE_W1_MU = 0.30
GATE_W3 = 0.03
AMP_SPLIT = 0.3
ANG_SPLIT = 60.0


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


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------- capture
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
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // BATCH + 1}/{(N + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(st_all, axis=1)


# ------------------------------------------------------------- pipeline
def run_pipeline(mat, states, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    Sl = {k: states[:, i] for k, i in mat['index'].items()}
    e2c = mat['e2c']
    ap = mat['attr_pairs']
    if smoke:
        ap = [a for a in ap if a['fit']]   # smoke: fit entities only
    classes = sorted({a['c'] for a in ap})
    # nesting assertion (prereg): every word belongs to exactly one class
    w2c = {}
    for a in ap:
        w2c.setdefault(a['p'], set()).add(a['c'])
    assert all(len(v) == 1 for v in w2c.values()), 'word not nested'

    # deltas d[e,w] on all 96 pairs (fit entities use A|, lock use AL|)
    d_all = {f'{a["e"]}|{a["p"]}':
             S[f'{"A|" if a["fit"] else "AL|"}{a["e"]}|{a["p"]}']
             - S[f'E|{a["e"]}|{a["c"]}'] for a in ap}
    fit_ap = [a for a in ap if a['fit']]
    lock_ap = [a for a in ap if not a['fit']]
    if smoke:
        lock_ap = fit_ap        # smoke: fit self-eval (identity-leak口径)

    # word contrast per entity: we(e,c) = d[e,w1] - d[e,w2]
    c2w = {}
    for a in ap:
        c2w.setdefault(a['c'], set()).add(a['p'])
    c2w = {c: sorted(ws) for c, ws in c2w.items()}
    assert all(len(ws) == 2 for ws in c2w.values()), 'need exactly 2 words/class'
    es = sorted({a['e'] for a in ap})
    we = {}
    for e in es:
        c = e2c[e]
        w1, w2 = c2w[c]
        we[e] = d_all[f'{e}|{w1}'] - d_all[f'{e}|{w2}']
    # class effect reference: mean of same-class fit-entity deltas (both words)
    A_c = {}
    for c in classes:
        rows = [d_all[f'{a["e"]}|{a["p"]}'] for a in fit_ap if a['c'] == c]
        A_c[c] = np.mean(rows, axis=0)

    res = {}

    # ---- G-W2 metrics: amplitude + direction --------------------------
    amp = [float(np.linalg.norm(we[e])
                 / np.mean([np.linalg.norm(d_all[f'{e}|{w}'])
                            for w in c2w[e2c[e]]])) for e in es]
    ang = [angle_deg(we[e], A_c[e2c[e]]) for e in es]
    res['we_amp'] = {'median': float(np.median(amp)),
                     'values': amp}
    res['we_angle_vs_Ac_deg'] = {'median': float(np.median(ang)),
                                 'values': ang}

    # ---- G-W1: LOEO word-contrast operator ----------------------------
    fit_es = sorted({a['e'] for a in fit_ap})
    tl, pl = [], []
    for c in classes:
        fe = [e for e in fit_es if e2c[e] == c]
        assert len(fe) == 2, f'class {c}: need 2 fit entities'
        for held in fe:
            src = [e for e in fe if e != held]
            pl.append(np.mean([we[e] for e in src], axis=0))
            tl.append(we[held])
    w1_mu = mu_cos(np.array(pl), np.array(tl))
    # row permutation: shuffle class labels of targets across classes
    rng = np.random.default_rng(RNG_SEED)
    T_perm_base = np.array(tl)
    P = np.array(pl)
    cnt = 0
    for _ in range(N_PERM):
        idx = rng.permutation(len(tl))
        # permute only within the same size block: full shuffle is the null
        if mu_cos(P, T_perm_base[idx]) >= w1_mu:
            cnt += 1
    p_perm = (cnt + 1) / (N_PERM + 1)
    res['g_W1'] = {
        'mu_loeo_word_contrast': w1_mu, 'p_perm': p_perm,
        'pass': bool(w1_mu >= GATE_W1_MU and p_perm < 0.05)}

    # ---- M1 lambda curve + C1 comparisons -----------------------------
    cls_sorted = classes
    words_sorted = sorted({a['p'] for a in fit_ap})
    ci = {c: i for i, c in enumerate(cls_sorted)}
    wi = {w: len(cls_sorted) + i for i, w in enumerate(words_sorted)}

    def design(pairs):
        X = np.zeros((len(pairs), len(cls_sorted) + len(words_sorted)))
        for i, a in enumerate(pairs):
            X[i, ci[a['c']]] = 1.0
            X[i, wi[a['p']]] = 1.0
        return X

    Xa = design(fit_ap)
    Ya = np.array([d_all[f'{a["e"]}|{a["p"]}'] for a in fit_ap])
    T = np.array([d_all[f'{a["e"]}|{a["p"]}'] for a in lock_ap])
    bases = [S[f'E|{a["e"]}|{a["c"]}'] for a in lock_ap]
    Tn = T - np.array(bases)

    # C1_single: first fit entity delta per (c,w) (P4012 rows[0] order)
    c1_single = []
    for a in lock_ap:
        rows = [d_all[f'{b["e"]}|{b["p"]}'] for b in fit_ap
                if (b['c'], b['p']) == (a['c'], a['p'])]
        c1_single.append(rows[0])
    c1_single = np.array(c1_single)
    # C1_pairmean: mean over the (c,w) fit entities
    c1_pm = []
    for a in lock_ap:
        rows = [d_all[f'{b["e"]}|{b["p"]}'] for b in fit_ap
                if (b['c'], b['p']) == (a['c'], a['p'])]
        c1_pm.append(np.mean(rows, axis=0))
    c1_pm = np.array(c1_pm)

    lam_curve = {}
    for lam in LAMBDAS:
        xm, W, ym = ridge_fit(Xa, Ya, lam)
        Pm = []
        for a in lock_ap:
            x = np.zeros((1, len(cls_sorted) + len(words_sorted)))
            x[0, ci[a['c']]] = 1.0
            x[0, wi[a['p']]] = 1.0
            Pm.append(ridge_apply(xm, W, ym, x)[0])
        lam_curve[str(lam)] = mu_cos(np.array(Pm), Tn)
    m1_best = max(lam_curve.values())
    res['m1_lambda_curve'] = lam_curve
    res['g_W3'] = {
        'mu_c1_single': mu_cos(c1_single, Tn),
        'mu_c1_pairmean': mu_cos(c1_pm, Tn),
        'mu_m1_best': m1_best,
        'best_lambda': max(lam_curve, key=lam_curve.get),
        'gap_at_1e3': lam_curve['0.001'] - mu_cos(c1_single, Tn),
        'c1_pm_minus_single': mu_cos(c1_pm, Tn)
        - mu_cos(c1_single, Tn),
        'shrink_supported': bool(lam_curve['0.001']
                                 - mu_cos(c1_single, Tn) > GATE_W3),
        'nested_supported': bool(lam_curve['0.001']
                                 - mu_cos(c1_single, Tn) <= GATE_W3
                                 and abs(mu_cos(c1_pm, Tn)
                                         - mu_cos(c1_single, Tn)) < 0.02)}

    # ---- mechanism verdict (descriptive) ------------------------------
    a_med = res['we_amp']['median']
    ang_med = res['we_angle_vs_Ac_deg']['median']
    if a_med < AMP_SPLIT:
        mech = 'H_AMP (word effect norm is small)'
    elif ang_med >= ANG_SPLIT:
        mech = 'H_ORTH (word effect orthogonal to class effect)'
    else:
        mech = 'H_COPLANE (word effect sizable and co-planar with class)'
    res['mechanism_verdict'] = mech

    # ---- unembedding readout of word contrast (descriptive) -----------
    try:
        lt = model_t.model.lm_head.weight.detach().cpu().float().numpy()
        wu = {w: lt[model_t.tok.encode(w, add_special_tokens=False)[0]]
              for w in words_sorted if
              len(model_t.tok.encode(w, add_special_tokens=False)) == 1}
        cos_ue = []
        skipped_c = 0
        for c in classes:
            w1, w2 = c2w[c]
            if w1 not in wu or w2 not in wu:
                skipped_c += 1
                continue
            wc_op = np.mean([we[e] for e in fit_es if e2c[e] == c], axis=0)
            cos_ue.append(float(np.dot(wu[w1] - wu[w2], wc_op)
                                / (np.linalg.norm(wu[w1] - wu[w2])
                                   * np.linalg.norm(wc_op) + 1e-12)))
        res['ue_readout'] = {
            'cos_wordcontrast_vs_unemb_med': float(np.median(cos_ue))
            if cos_ue else None,
            'n_classes_used': len(cos_ue), 'n_skipped': skipped_c,
            'note': 'descriptive; single-token words only'}
    except Exception as ex:                                   # noqa: BLE001
        res['ue_readout'] = {'skipped': str(ex)}

    # ---- layer profile (descriptive): LOEO word contrast per layer ----
    prof = {}
    for l in range(N_LAYERS):
        Sl_k = {k: states[l, i] for k, i in mat['index'].items()}
        dd = {f'{a["e"]}|{a["p"]}':
              Sl_k[f'{"A|" if a["fit"] else "AL|"}{a["e"]}|{a["p"]}']
              - Sl_k[f'E|{a["e"]}|{a["c"]}'] for a in ap}
        tl, pl = [], []
        for c in classes:
            fe = [e for e in fit_es if e2c[e] == c]
            for held in fe:
                src = [e for e in fe if e != held]
                w1, w2 = c2w[c]
                pl.append(np.mean([dd[f'{e}|{w1}'] - dd[f'{e}|{w2}']
                                   for e in src], axis=0))
                tl.append(dd[f'{held}|{w1}'] - dd[f'{held}|{w2}'])
        prof[l] = mu_cos(np.array(pl), np.array(tl))
    res['layer_profile_we'] = prof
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
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.0) \
        < 0.1
    assert 0 < 1.0 / (N_PERM + 1) <= 1.0        # permutation p bounded
    h = sha256(MAT_DIR / 'materials.json')[:16]
    assert h == MAT_SHA, f'materials hash drift: {h}'
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    ap = mat['attr_pairs']
    w2c = {}
    for x in ap:
        w2c.setdefault(x['p'], set()).add(x['c'])
    assert all(len(v) == 1 for v in w2c.values())
    from collections import Counter
    assert all(v == 4 for v in Counter(
        (x['c'], x['p']) for x in ap).values())
    print('selftest ok', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    global model_t
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {}
    for g, cs in mat['groups'].items():
        for c, es in cs.items():
            for e in es:
                e2c[e] = c
    mat['e2c'] = e2c
    S = mat['sentences']
    keys = sorted({f'{"A|" if a["fit"] else "AL|"}{a["e"]}|{a["p"]}'
                   for a in mat['attr_pairs']}
                  | {f'E|{a["e"]}|{a["c"]}' for a in mat['attr_pairs']})
    if smoke:
        fe = {a['e'] for a in mat['attr_pairs'] if a['fit']}
        keys = sorted(k for k in keys if k.split('|')[1] in fe)
        assert len(keys) < 120
    model = Engine()
    model_t = model
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = run_pipeline(mat, states, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys),
                   'materials_sha': MAT_SHA, 'model': 'GLM4-9B',
                   'main_layer': MAIN_LAYER,
                   'prereg': 'P4019_WEFF_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'states_all_layers.npy', states)
    show = ['g_W1', 'we_amp', 'we_angle_vs_Ac_deg', 'g_W3',
            'mechanism_verdict', 'm1_lambda_curve', 'ue_readout']
    print(json.dumps({k: res.get(k) for k in show},
                     ensure_ascii=False, indent=1, default=float))
    if not smoke:
        lp = res['layer_profile_we']
        print('layer profile we LOEO mu_cos:',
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
