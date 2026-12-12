# -*- coding: utf-8 -*-
"""P4007 / T2: first unseen-composition prediction exam.

C1 class-level relation operators vs baselines on lockbox entities.
Domains: is-a lift (e isa c -> e isa g) + attribute attachment
(e isa c -> e has p). Readout R1 = last content token (causal: class/
attr word fully present). Primary metric mu_cos (prereg v1.1).

Prereg: research/glm5/docs/P4007_T2_COMPOSITE_EXAM_PREREG_v1.md (v1.1)
Materials: tests/glm5/result/p4007_t2_composite_exam/materials.json
           sha256 ea80f6a8f8dd3698 (frozen, never used for tuning)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4007_t2_composite_exam')
MAT_SHA = 'ea80f6a8f8dd3698'
N_LAYERS = 40
MAIN_LAYER = 34                     # L34 primary readout (prereg)
GATE_MU = 0.40                      # G-D1 primary gate
GATE_DRHO = 0.10                    # G-D1 baseline gap gate
PSEUDO_NORM_RATIO = 2.0             # G-D3 gate a
PSEUDO_ANGLE = 60.0                 # G-D3 gate b (degrees)
K_LOW = 8                           # C1-k PCA rank
PCA_B3 = 32                         # B3 denoise rank
RIDGE_LAMBDAS = (0.1, 1.0, 10.0)
BATCH = 32


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- utils
def mu_cos(pred, true):
    """Mean pairwise cosine across pairs (prereg v1.1 primary metric)."""
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def ridge_fit(X, Y, lam):
    """Closed-form ridge on centered X."""
    xm = X.mean(0, keepdims=True)
    Xc = X - xm
    d = X.shape[1]
    G = Xc.T @ Xc + lam * np.eye(d)
    W = np.linalg.solve(G, Xc.T @ (Y - Y.mean(0, keepdims=True)))
    return xm, W, Y.mean(0, keepdims=True)


def ridge_apply(xm, W, ym, X):
    return (X - xm) @ W + ym


def loo_lambda(X, Y):
    """LOO MSE across preregistered lambda grid (fit-set only)."""
    best, best_l = np.inf, RIDGE_LAMBDAS[0]
    for lam in RIDGE_LAMBDAS:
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
    return best_l


def pca_proj(v, m, comps):
    """Project vector(s) onto top-k PCA subspace (with mean)."""
    return (v - m) @ comps.T @ comps + m


def pca_basis(V, k):
    m = V.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(V - m, full_matrices=False)
    return m, Vt[:k]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------- capture
def capture_states(model, seqs_ids):
    """Forward; capture out-state at LAST content token (R1) for all
    layers + final logits at R1 and R2(=R1-1). Returns
    states (L, N, d) f32, logits_r1 (N,V), logits_r2 (N,V)."""
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all, lr1_all, lr2_all = [], [], []
    with t.no_grad():
        for st in range(0, N, BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            # right-aligned layout: content occupies cols [width-cnt, ..,
            # width-1]; last col is always the period. Prereg R1 =
            # class/attr word slot = width-2; D5 readout (pre-class) =
            # width-3. NEVER index by vb.sum(-1)-1 (that is the PAD
            # region under right alignment -- smoke v2-v6 trap).
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()) and bool(
                vb[:, width - 3].all()), 'tail cols not all content'
            r1, r2 = width - 2, width - 3        # constant under right
            # alignment (prereg R1 = class-word slot; D5 = pre-class)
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

    # ---- fit-set deltas (fit entities + fit attr pairs only) --------
    d_isa_fit = np.array([S[f'D|{d["e"]}|{d["g"]}']
                          - S[f'E|{d["e"]}|{d["c"]}']
                          for d in mat['fit']])
    fit_attr = [a for a in mat['attr_pairs'] if a['fit']]
    d_attr_fit = np.array([S[f'A|{a["e"]}|{a["p"]}']
                           - S[f'E|{a["e"]}|{a["c"]}']
                           for a in fit_attr])
    all_fit = np.vstack([d_isa_fit, d_attr_fit])
    X_fit = np.vstack([S[f'E|{d["e"]}|{d["c"]}'] for d in mat['fit']]
                      + [S[f'E|{a["e"]}|{a["c"]}'] for a in fit_attr])

    # ---- frozen components ------------------------------------------
    lam = loo_lambda(X_fit, all_fit)
    xm, W, ym = ridge_fit(X_fit, all_fit, lam)
    dbar = all_fit.mean(0)
    m8, c8 = pca_basis(all_fit, K_LOW)
    m32, c32 = pca_basis(all_fit, PCA_B3)
    # class-level operator estimates (1 fit entity per class)
    dhat_isa = {d['c']: d_isa_fit[j] for j, d in enumerate(mat['fit'])}
    dhat_attr = {(a['c'], a['p']): d_attr_fit[j]
                 for j, a in enumerate(fit_attr)}

    # ---- lockbox scoring (G-D1) -------------------------------------
    # smoke: score fit entities against their own class operators
    # (trivial cos=1, pipeline sanity only — gates never evaluated)
    lock_isa = ([{'e': d['e'], 'c': d['c'], 'g': d['g']}
                 for d in mat['fit']] if smoke else mat['lock'])
    lock_attr = (fit_attr if smoke
                 else [a for a in mat['attr_pairs']
                       if not a['fit']])
    # scoring key prefixes differ in smoke (fit sentences only)
    dk = 'D|' if smoke else 'DL|'
    ak = 'A|' if smoke else 'AL|'
    res = {'lambda': lam, 'mu_cos': {}, 'flat_pearson': {},
           'mu_cos_by_domain': {}, 'layer_profile_C1': {}}
    true_l, pred_l = [], {'C1': [], 'C1k': [], 'B0': [], 'B2': [],
                          'B3': []}
    dom_l = []
    for d in lock_isa:
        base = S[f'E|{d["e"]}|{d["c"]}']
        true_l.append(S[f'{dk}{d["e"]}|{d["g"]}'] - base)
        pred_l['C1'].append(dhat_isa[d['c']])
        pred_l['C1k'].append(pca_proj(dhat_isa[d['c']], m8, c8))
        pred_l['B0'].append(dbar)
        pred_l['B2'].append(ridge_apply(xm, W, ym, base[None, :])[0])
        pred_l['B3'].append(pca_proj(pred_l['B2'][-1], m32, c32))
        dom_l.append('isa')
    for a in lock_attr:
        base = S[f'E|{a["e"]}|{a["c"]}']
        true_l.append(S[f'{ak}{a["e"]}|{a["p"]}'] - base)
        pred_l['C1'].append(dhat_attr[(a['c'], a['p'])])
        pred_l['C1k'].append(pca_proj(dhat_attr[(a['c'], a['p'])],
                                      m8, c8))
        pred_l['B0'].append(dbar)
        pred_l['B2'].append(ridge_apply(xm, W, ym, base[None, :])[0])
        pred_l['B3'].append(pca_proj(pred_l['B2'][-1], m32, c32))
        dom_l.append('attr')
    T = np.array(true_l)
    doms = np.array(dom_l)
    for k in pred_l:
        P = np.array(pred_l[k])
        res['mu_cos'][k] = mu_cos(P, T)
        res['flat_pearson'][k] = float(np.corrcoef(
            P.ravel(), T.ravel())[0, 1])
        for dom in ('isa', 'attr'):
            msk = doms == dom
            res['mu_cos_by_domain'].setdefault(dom, {})[k] = \
                mu_cos(P[msk], T[msk])
    # verdict per frozen gates
    best_base = max(res['mu_cos'][b] for b in ('B0', 'B2', 'B3'))
    c1 = res['mu_cos']['C1']
    if c1 >= GATE_MU and c1 - best_base >= GATE_DRHO:
        res['verdict'] = 'COMPOSITE_PASS'
    elif c1 >= GATE_MU:
        res['verdict'] = 'BASELINE_TIE'
    else:
        res['verdict'] = 'COMPOSITE_FAIL'
    res['gates'] = {'gate_mu': GATE_MU, 'gate_drho': GATE_DRHO,
                    'best_baseline': best_base, 'gap': c1 - best_base}

    # ---- class-specificity diagnostic (LCO, fit entities, no gate) --
    lco = []
    for j, d in enumerate(mat['fit']):
        others = [i for i, dd in enumerate(mat['fit'])
                  if dd['c'] != d['c']]
        lco.append(mu_cos(all_fit[others].mean(0, keepdims=True),
                          d_isa_fit[j][None, :]))
    res['lco_mu_cos_isa'] = float(np.mean(lco))

    # ---- G-D3 pseudo discrimination (main only) ---------------------
    if not smoke:
        pn, ang = [], []
        for p_ in mat['pseudo_isa']:
            c_true = e2c[p_['e']]
            pd = S[f'PSEUDO_ISA|{p_["e"]}|{p_["g_star"]}'] \
                - S[f'E|{p_["e"]}|{c_true}']
            dhat = dhat_isa[c_true]
            pn.append(float(np.linalg.norm(pd)))
            cosv = float(pd @ dhat / (np.linalg.norm(pd)
                                      * np.linalg.norm(dhat) + 1e-12))
            ang.append(float(np.degrees(np.arccos(
                np.clip(cosv, -1, 1)))))
        tn = [float(np.linalg.norm(t)) for t in T]
        ratio = float(np.median(pn) / max(np.median(tn), 1e-12))
        amed = float(np.median(ang))
        res['pseudo'] = {
            'norm_ratio_med': ratio, 'angle_med_deg': amed,
            'pass_norm': bool(ratio >= PSEUDO_NORM_RATIO),
            'pass_angle': bool(amed > PSEUDO_ANGLE)}
        res['pseudo']['pass'] = (res['pseudo']['pass_norm']
                                 or res['pseudo']['pass_angle'])

    # ---- G-D5 logits (descriptive, v3 fix) --------------------------
    # v2 bug: lr2 at verb slot has IDENTICAL prefixes across D/E
    # sentences of the same subject -> state identical -> delta==0 by
    # construction. v3 semantics: same-slot preference gap between the
    # two candidate continuations, logit(L2 word) - logit(L1 word),
    # read at the verb slot (prefix = subject + verb only -> measures
    # the model's knowledge-based expectation for that subject).
    pref_gap = []
    for d in lock_isa:
        g2 = tok.encode(d['g'], add_special_tokens=False)[0]
        g1 = tok.encode(d['c'], add_special_tokens=False)[0]
        row = lr2[mat['index'][f'E|{d["e"]}|{d["c"]}']]
        pref_gap.append(float(row[g2] - row[g1]))
    pn_vec = []
    P1 = np.array(pred_l['C1'])
    for i in range(len(T)):
        c1v = float(P1[i] @ T[i] / (np.linalg.norm(P1[i])
                                    * np.linalg.norm(T[i]) + 1e-12))
        pn_vec.append(c1v)
    n_isa = len(lock_isa)
    res['gd5_logit'] = {
        'note': 'v3: pref gap logit(L2)-logit(L1) at verb slot, '
                'E-level row (same prefix as D row by construction)',
        'median_pref_gap_isa': float(np.median(pref_gap)),
        'frac_L2_preferred': float(np.mean(np.array(pref_gap) > 0)),
        'spearman_vs_state_cos_isa':
            spearman(np.array(pref_gap[:n_isa]),
                     np.array(pn_vec[:n_isa]))}

    # ---- layer profile (per-layer UNPROJECTED C1, descriptive) ------
    # v3 fix: v2 profile used the PCA-8 projected operator (C1k),
    # which collapses class-specific directions; report raw C1.
    prof = {}
    for l in range(N_LAYERS):
        df_l = np.array([Sl[f'D|{d["e"]}|{d["g"]}'][l]
                         - Sl[f'E|{d["e"]}|{d["c"]}'][l]
                         for d in mat['fit']])
        dh = {d['c']: df_l[j] for j, d in enumerate(mat['fit'])}
        tl, pl = [], []
        for d in lock_isa:
            tl.append(Sl[f'{dk}{d["e"]}|{d["g"]}'][l]
                      - Sl[f'E|{d["e"]}|{d["c"]}'][l])
            pl.append(dh[d['c']])
        prof[l] = mu_cos(np.array(pl), np.array(tl))
    res['layer_profile_C1'] = prof
    return res


# -------------------------------------------------------------- modes
def selftest():
    # 1) mu_cos identity/orthogonal
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert abs(mu_cos(a, a) - 1.0) < 1e-9
    assert abs(mu_cos(a, np.array([[0.0, 1.0], [2.0, 0.0]]))) < 1e-9
    # 2) ridge exact on linear data
    X = np.random.default_rng(0).normal(size=(20, 6))
    Wt = np.random.default_rng(1).normal(size=(6, 4))
    Y = X @ Wt
    xm, W, ym = ridge_fit(X, Y, 1e-8)
    assert np.abs(ridge_apply(xm, W, ym, X) - Y).max() < 1e-6
    # 3) PCA top-k subspace reconstruction
    rng = np.random.default_rng(2)
    V = rng.normal(size=(50, 10)) * np.array(
        [10.0 ** (9 - i) for i in range(10)])
    m, comps = pca_basis(V, 2)
    R = pca_proj(V, m, comps)
    resid = np.linalg.norm(R - V) / np.linalg.norm(V - V.mean(0))
    assert resid < 0.1, resid
    # 4) LOO lambda deterministic + in grid
    lam = loo_lambda(np.random.default_rng(3).normal(size=(16, 8)),
                     np.random.default_rng(4).normal(size=(16, 8)))
    assert lam in RIDGE_LAMBDAS
    # 5) angle
    assert abs(np.degrees(np.arccos(0.5)) - 60.0) < 1e-6
    # 6) materials hash frozen
    h = sha256(OUT / 'materials.json')[:16]
    assert h == MAT_SHA, f'materials hash drift: {h}'
    # 7) fit/lock disjoint in frozen file
    mat = json.loads((OUT / 'materials.json').read_text(
        encoding='utf-8'))
    fe = {d['e'] for d in mat['fit']}
    le = {d['e'] for d in mat['lock']}
    assert not (fe & le) and len(fe) == 16 and len(le) == 48
    # 8) spearman sanity
    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
    print('selftest ok', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.loads((OUT / 'materials.json').read_text(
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
                keep.append(k)               # class-level, no entity
            elif parts[1] in fe:
                keep.append(k)               # fit-entity sentences only
        keys = sorted(set(keep))
        assert len(keys) < 200
    model = Engine()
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
                   'engine_sha': '85668be7527cf70d',
                   'prereg': 'P4007_T2_COMPOSITE_EXAM_PREREG_v1.md '
                             '(v1.1)',
                   'main_layer': MAIN_LAYER,
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(json.dumps({k: res.get(k) for k in
                      ('verdict', 'gates', 'mu_cos',
                       'mu_cos_by_domain', 'pseudo', 'lambda',
                       'lco_mu_cos_isa', 'gd5_logit')},
                     ensure_ascii=False, indent=1, default=float))
    if not smoke:
        lp = res['layer_profile_C1']
        print('layer profile C1 mu_cos:',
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
