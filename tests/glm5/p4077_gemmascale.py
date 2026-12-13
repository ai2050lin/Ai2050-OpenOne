"""P4077 gemma scale arm: adjudicate the conditional-norm sign law (n=3).

P4072 left a falsifiable prediction: the sign of the conditional norm gap
(med ISA norm - med BASE norm) determines whether isotropic scaling at the
readout position helps (GLM: gap<0 -> scale +0.28) or harms (qwen:
gap>0 -> scale -0.93). Third model gemma-3-4b-it closes n=3:
  stage A (zero GPU): conditional norm gap profile from the frozen
    p4023 states archive -> preregistered mapping rule -> prediction.
  stage B (GPU): perp dose curve + scale@c (c = unrounded mean rho,
    P4076 lesson) + scale_ps + axis/rand controls at L31; secondary
    perp curves at L29/L33.

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch       # noqa: E402
from p4065_driftsem import load_inputs, compute_axes  # noqa: E402  frozen pipeline

SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC64 = ROOT / 'tests/glm5/result/p4064_switch'
RES = ROOT / 'tests/glm5/result/p4077_gemmascale'
SEED = 4077
N_LAYERS = 34
INJ_L = 31
SECONDARY_L = (29, 33)
ALPHAS = (0.2, 0.4, 0.6, 0.8)
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
BATCH = 72
N_PERM = 2000
PERM_SEED = 4077


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def gap_profile(st, lab_cond, n_perm=N_PERM, seed=PERM_SEED):
    """Per-layer gap = med(||h_ISA||) - med(||h_BASE||) with cond-label
    permutation z. st: (nL, N, H) float32 mmap; lab_cond: (N,) 0=ISA."""
    nL, N = st.shape[0], st.shape[1]
    norms = np.empty((nL, N), dtype=np.float64)
    for L in range(nL):
        norms[L] = np.linalg.norm(
            np.asarray(st[L], dtype=np.float64), axis=1)
    isa = lab_cond == 0
    rng = np.random.default_rng(seed)
    gaps, zs = np.zeros(nL), np.zeros(nL)
    for L in range(nL):
        a, b = norms[L][isa], norms[L][~isa]
        gaps[L] = np.median(a) - np.median(b)
        pooled = np.concatenate([a, b])
        na = len(a)
        gs = np.empty(n_perm)
        for k in range(n_perm):
            pm = rng.permutation(N)
            gs[k] = np.median(pooled[pm[:na]]) - np.median(pooled[pm[na:]])
        sd = gs.std()
        zs[L] = (gaps[L] - gs.mean()) / sd if sd > 1e-12 else 0.0
    return norms, gaps, zs


def cloze_rows():
    """252 prompts (36 entities x 7 parents) with per-row readout index.
    Returns dict with es, prompts, ro_idx (per row), cand_ids per parent,
    entity order aligned with margin computation."""
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    return m20, e2g, es


def sign_test_two_sided(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0
    npos = int((x > 0).sum())
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p)


# ---------------- GPU helpers ----------------

def load_engine():
    from kv_bf_gemma3 import Engine
    return Engine()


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


def forward_to(model, ids, pos, mask, width, stop):
    """Manual sandwich block loop up to layer `stop` (exclusive)."""
    nn = ids.shape[0]
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(stop):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.post_attention_layernorm(
                layer.self_attn.o_proj(z))
            h = layer.pre_feedforward_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.post_feedforward_layernorm(
                layer.mlp.down_proj(hh))
    return xb, ang


def run_tail(model, xb, ang, ids, mask, width, start, ro_idx):
    nn = ids.shape[0]
    for b in range(start, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.post_attention_layernorm(
                layer.self_attn.o_proj(z))
            h = layer.pre_feedforward_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.post_feedforward_layernorm(
                layer.mlp.down_proj(hh))
    lg = model.logits(xb[range(nn), ro_idx]).float()
    return lg.detach().cpu().numpy()


def run_arm(model, prompts_meta, mode, dirv, dose, inj_l, u_exact=False):
    """mode: none | axis | perp | rand | scale | scale_ps.
    Returns (logits_all, rho_all) with rho recorded at the injection
    position for perp arms (||h2||/||h|| per row)."""
    t = model.t
    out_lg, out_rho = [], []
    inject = (mode != 'none' and dose is not None and dose > 0)
    with t.no_grad():
        for st in range(0, len(prompts_meta), BATCH):
            chunk = prompts_meta[st:st + BATCH]
            ids_list = [pm['ids'] for pm in chunk]
            ro = np.array([pm['ro'] for pm in chunk])
            ids, vb, pos, mask, width = build_batch(
                ids_list, model.tok.pad_token_id, 'cuda')
            # left-padded batch: logical index ro -> column width-len+ro
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            assert (cols >= 0).all() and (cols < width - 1).all(), \
                'readout column out of range'
            assert bool(vb[np.arange(len(chunk)), cols].all()), \
                'readout col not content'
            nn = ids.shape[0]
            ro_t = t.from_numpy(cols).to(ids.device)
            idx_t = t.arange(nn, device=ids.device)
            xb, ang = forward_to(model, ids, pos, mask, width, inj_l)
            if inject:
                h = xb[idx_t, ro_t].float()
                n0 = h.norm(dim=1)
                if mode in ('axis', 'perp', 'rand'):
                    ut = t.from_numpy(np.ascontiguousarray(
                        np.asarray(dirv, dtype=np.float32))).to(h.device)
                    uc = h @ ut
                    if mode == 'axis':
                        h2 = h - dose * uc[:, None] * ut[None, :]
                    elif mode == 'rand':
                        h2 = h - dose * uc[:, None] * ut[None, :]
                    else:
                        h2 = h - dose * (h - uc[:, None] * ut[None, :])
                    rho = (h2.norm(dim=1) / n0).cpu().numpy()
                elif mode == 'scale':
                    h2 = dose * h
                    rho = np.full(nn, dose)
                elif mode == 'scale_ps':
                    cvec = t.from_numpy(np.ascontiguousarray(
                        np.asarray(dirv, dtype=np.float32))
                    )[st:st + nn].to(h.device)
                    h2 = cvec[:, None] * h
                    rho = cvec.cpu().numpy()
                else:
                    raise ValueError(mode)
                assert bool(t.isfinite(h2).all()), 'injected h not finite'
                xb[idx_t, ro_t] = h2.to(xb.dtype)
            else:
                rho = np.ones(len(chunk))
            lg = run_tail(model, xb, ang, ids, mask, width, inj_l, ro_t)
            assert np.isfinite(lg).all(), 'logits not finite'
            out_lg.append(lg)
            out_rho.append(rho)
            log(f'packet {len(out_lg)} n={ids.shape[0]} L{inj_l} '
                f'{mode} a={dose}')
    return np.concatenate(out_lg), np.concatenate(out_rho)


def cloze_margins(L, es_rows, cand_by_parent):
    """Same 口径 as P4036 frozen: per entity, 7 candidate first-token
    log-softmax scores from its 7 prompt rows (shared prefix), margin =
    lp(true) - LSE(other 6). es_rows: list of dicts with 'g_true',
    'rows' (7 global row indices in prompt order), 'cand_ids' (7)."""
    mx = L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
    lp_all = L - lse[:, None]                     # log-softmax rows
    margins = []
    for r in es_rows:
        lp7 = np.array([lp_all[row, cid]
                        for row, cid in zip(r['rows'], r['cand_ids'])])
        ci = PARENTS.index(r['g_true'])
        others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
        margins.append(float(lp7[ci] - (np.log(np.exp(others
                        - others.max()).sum()) + others.max())))
    return np.array(margins)


def build_prompts(model, entities=None):
    m20, e2g, es = cloze_rows()
    if entities is not None:
        es = [e for e in es if e in entities]
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in PARENTS]
    assert len(set(cand_ids)) == 7, 'parent first tokens not distinct'
    prompts_meta, es_rows = [], []
    for e in es:
        rows = []
        prefix_ref = None
        for j, g in enumerate(PARENTS):
            full = tok.encode(f'{e}是一种{g}', add_special_tokens=False)
            gtok = tok.encode(g, add_special_tokens=False)
            assert full[-len(gtok):] == gtok, f'boundary split {e}|{g}'
            prefix = full[:-len(gtok)]
            if prefix_ref is None:
                prefix_ref = prefix
            else:
                assert prefix == prefix_ref, \
                    f'prefix tokenization differs across parents for {e}'
            ro = len(full) - len(gtok) - 1
            assert ro >= 1, f'readout position {ro} too early'
            rows.append(len(prompts_meta))
            prompts_meta.append({'ids': full, 'ro': ro, 'e': e, 'g': g})
        es_rows.append({'e': e, 'g_true': e2g[e], 'rows': rows,
                        'cand_ids': cand_ids})
    return prompts_meta, es_rows


# ---------------- stages ----------------

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap3: P4064 frozen anchor via P4065 pipeline (states+labels+axis)
    D = load_inputs()
    axes, _ = compute_axes(D)
    ref = json.loads((SRC64 / 'report_main.json').read_text(
        encoding='utf-8'))['adjacent_cos']
    for L in range(28, 33):
        got = abs(float(axes[L] @ axes[L + 1]) /
                  (np.linalg.norm(axes[L]) * np.linalg.norm(axes[L + 1])
                   + 1e-12))
        assert abs(got - ref[str(L)]) <= 0.02, \
            f'trap3 L{L}: {got} vs {ref[str(L)]}'
    log('trap3 P4064 anchor PASS (L28-32 adjacent cos, P4065 pipeline)')
    # trap1: synthetic gap recovery + null
    N, H, nL = 216, 128, 12
    base = rng.standard_normal((nL, N, H)) * 0.1
    lab = np.array([0 if i % 2 == 0 else 1 for i in range(N)])
    syn = base.copy()
    star = 8
    syn[star][lab == 0] *= 0.8           # ISA norm shrunk at planted layer
    _, gaps, zs = gap_profile(syn, lab, n_perm=300, seed=SEED)
    assert int(np.argmax(np.abs(zs))) == star, \
        f'trap1 planted layer {star} not recovered (argmax {np.argmax(np.abs(zs))})'
    assert zs[star] < 0, f'trap1 sign wrong ({zs[star]:.2f})'
    log(f'trap1 synthetic gap recovered at L{star} z={zs[star]:.1f} PASS')
    _, gaps0, zs0 = gap_profile(base, lab, n_perm=300, seed=SEED)
    assert np.abs(zs0).max() < 3, f'trap1 null inflated zmax={np.abs(zs0).max():.2f}'
    log(f'trap1 null max|z|={np.abs(zs0).max():.2f} PASS')
    # trap2: permutation determinism
    _, _, zsA = gap_profile(syn, lab, n_perm=300, seed=SEED)
    _, _, zsB = gap_profile(syn, lab, n_perm=300, seed=SEED)
    assert np.array_equal(zsA, zsB), 'trap2 permutation not deterministic'
    log('trap2 permutation determinism PASS')
    # trap4: perp@1.0 geometry (numpy)
    h = rng.standard_normal(64)
    u = rng.standard_normal(64)
    u /= np.linalg.norm(u)
    uc = h @ u
    h2 = h - 1.0 * (h - uc * u)
    assert np.allclose(h2, uc * u, atol=1e-10), 'trap4 perp identity fail'
    assert abs(h2 @ (h - uc * u)) < 1e-8, 'trap4 orthogonality fail'
    log('trap4 perp@1.0 geometry PASS')
    # trap5: scale ratio exactness
    c = 0.63287
    h2 = c * h
    assert abs(np.linalg.norm(h2) / np.linalg.norm(h) - c) < 1e-4, \
        'trap5 scale ratio fail'
    log('trap5 scale ratio PASS')
    # trap6: margin identity on a 2-entity x 7-candidate synthetic table
    rng6 = np.random.default_rng(SEED + 6)
    cids = list(range(7))
    L6 = rng6.standard_normal((14, 50))
    rows6 = []
    for k in range(2):
        rows6.append({'e': f'e{k}', 'g_true': PARENTS[k * 2],
                      'rows': list(range(k * 7, k * 7 + 7)),
                      'cand_ids': cids})
    mm = cloze_margins(L6, rows6, None)
    for k, r in enumerate(rows6):
        ci = PARENTS.index(r['g_true'])
        row = r['rows'][ci]
        lse_k = np.log(np.exp(L6[row]).sum())
        others = [r['rows'][j] for j in range(7) if j != ci]
        lp_o = np.array([L6[o, r['cand_ids'][j2]]
                         for j2, o in zip(
                             [j for j in range(7) if j != ci], others)])
        lp_o = lp_o - np.array([np.log(np.exp(L6[o]).sum())
                                for o in others])
        expect = (L6[row, r['cand_ids'][ci]] - lse_k
                  - np.log(np.exp(lp_o - lp_o.max()).sum()) - lp_o.max())
        assert abs(mm[k] - expect) < 1e-9, 'trap6 margin identity fail'
    log('trap6 margin identity PASS')
    log('selftest ALL PASS (zero-GPU part)')


def run_smoke(model=None):
    log('smoke begin (3 entities structural)')
    _, _, es = cloze_rows()
    model = model or load_engine()
    pm3, es_rows3 = build_prompts(model, entities=set(es[:3]))
    assert len(pm3) == 21
    L0, _ = run_arm(model, pm3, 'none', None, 0.0, INJ_L)
    assert L0.ndim == 2 and L0.shape[0] == 21, f'smoke logits shape {L0.shape}'
    mb = cloze_margins(L0, es_rows3, None)
    assert np.isfinite(mb).all() and mb.std() > 0
    u = _smoke_axis()
    _, rho = run_arm(model, pm3, 'perp', u, 0.4, INJ_L)
    assert rho.shape == (21,) and (rho > 0).all() and (rho < 1.5).all()
    c = float(np.mean(rho))
    Ls, _ = run_arm(model, pm3, 'scale', None, c, INJ_L)
    assert Ls.shape == L0.shape and np.isfinite(Ls).all()
    Lp, _ = run_arm(model, pm3, 'scale_ps', rho.astype(np.float32), 1.0,
                    INJ_L)
    assert Lp.shape == L0.shape and np.isfinite(Lp).all()
    log(f'smoke PASS (c={c:.4f}, A0 margin mean={np.mean(mb):.4f})')


def _smoke_axis():
    """Axis for smoke only (real axis computed in main from frozen states)."""
    D = load_inputs()
    axes, _ = compute_axes(D)
    u = np.asarray(axes[INJ_L], dtype=np.float64)
    return u / np.linalg.norm(u)


def run_main():
    t0 = time.time()
    log('main begin: stage A (zero GPU gap profile)')
    # ---- stage A: gap profile -> frozen mapping rule -> prediction ----
    D = load_inputs()
    st, lab_cond = D['st'], D['lab_cond']
    norms, gaps, zs = gap_profile(st, lab_cond)
    z31 = float(zs[INJ_L])
    band = {L: float(zs[L]) for L in range(28, 34)}
    if z31 <= -2:
        pred_lo, pred_hi, pred_txt = 0.10, None, 'BENEFICIAL (GLM-type)'
    elif z31 >= 2:
        pred_lo, pred_hi, pred_txt = None, -0.10, 'HARMFUL (qwen-type)'
    else:
        pred_lo, pred_hi, pred_txt = None, None, 'NEAR_ZERO'
    log(f'gap z31={z31:.2f} band28-33={ {k: round(v,2) for k,v in band.items()} }')
    log(f'PREDICTION (frozen mapping rule): scale dm {pred_txt}')
    (RES / 'prediction.json').write_text(json.dumps(
        {'z31': z31, 'band': band, 'prediction': pred_txt,
         'pred_lo': pred_lo, 'pred_hi': pred_hi}, indent=1),
        encoding='utf-8')

    # ---- stage B: GPU arms ----
    log('main stage B: engine load + parity')
    model = load_engine()
    par = gemma_parity(model, '苹果是一种水果，橙子也是一种水果。', N_LAYERS)
    log(f'parity worst rel={par:.4e}')
    g_par = par < 2e-2
    assert g_par, f'G-PAR parity failed rel={par:.4e}'

    prompts_meta, es_rows = build_prompts(model)
    u_full, _ = compute_axes(D)
    u = np.asarray(u_full[INJ_L], dtype=np.float64)
    u = u / np.linalg.norm(u)
    rng = np.random.default_rng(SEED)
    v = rng.standard_normal(u.shape[0])
    v /= np.linalg.norm(v)

    log('A0 run 1')
    L0a, _ = run_arm(model, prompts_meta, 'none', None, 0.0, INJ_L)
    log('A0 run 2 (determinism)')
    L0b, _ = run_arm(model, prompts_meta, 'none', None, 0.0, INJ_L)
    det = float(np.abs(L0a - L0b).max())
    g_det = det == 0.0
    log(f'G-DET max|A0a-A0b|={det:.3e} pass={g_det}')
    mb = cloze_margins(L0a, es_rows, None)
    log(f'A0 margin mean={np.mean(mb):.4f}')

    arms = {}
    rho_at_04 = None
    for a in ALPHAS:
        L, rho = run_arm(model, prompts_meta, 'perp', u, a, INJ_L)
        ma = cloze_margins(L, es_rows, None)
        dm = ma - mb
        arms[f'perp@{a}@L{INJ_L}'] = {'dm': dm.tolist(),
                                      'mean': float(np.mean(dm)),
                                      'rho_mean': float(np.mean(rho))}
        log(f'perp@{a}@L{INJ_L}: mean dm={np.mean(dm):+.4f} '
            f'rho_mean={np.mean(rho):.4f}')
        if a == 0.4:
            rho_at_04 = rho
    c = float(np.mean(rho_at_04))          # unrounded, P4076 lesson
    log(f'scale dose c = mean(rho@0.4) = {c!r}')

    L, _ = run_arm(model, prompts_meta, 'scale', None, c, INJ_L)
    dm = cloze_margins(L, es_rows, None) - mb
    arms[f'scale@c@L{INJ_L}'] = {'dm': dm.tolist(),
                                 'mean': float(np.mean(dm))}
    sc_mean = float(np.mean(dm))
    log(f'scale@c@L{INJ_L}: mean dm={sc_mean:+.4f}')

    L, _ = run_arm(model, prompts_meta, 'scale_ps',
                   rho_at_04.astype(np.float32), 1.0, INJ_L)
    dm = cloze_margins(L, es_rows, None) - mb
    arms[f'scale_ps@L{INJ_L}'] = {'dm': dm.tolist(),
                                  'mean': float(np.mean(dm))}
    ps_mean = float(np.mean(dm))
    log(f'scale_ps@L{INJ_L}: mean dm={ps_mean:+.4f}')

    L, _ = run_arm(model, prompts_meta, 'axis', u, 0.4, INJ_L)
    dm = cloze_margins(L, es_rows, None) - mb
    arms[f'axis@0.4@L{INJ_L}'] = {'dm': dm.tolist(),
                                  'mean': float(np.mean(dm))}
    log(f'axis@0.4@L{INJ_L}: mean dm={np.mean(dm):+.4f}')

    L, _ = run_arm(model, prompts_meta, 'rand', v, 0.4, INJ_L)
    dm = cloze_margins(L, es_rows, None) - mb
    arms[f'rand@0.4@L{INJ_L}'] = {'dm': dm.tolist(),
                                  'mean': float(np.mean(dm))}
    rd_mean = float(np.mean(dm))
    g_hyg = abs(rd_mean) < 0.15
    log(f'rand@0.4@L{INJ_L}: mean dm={rd_mean:+.4f} G-HYG pass={g_hyg}')

    # secondary perp curves at L29/L33
    sec = {}
    for Ls in SECONDARY_L:
        uL = np.asarray(u_full[Ls], dtype=np.float64)
        uL = uL / np.linalg.norm(uL)
        for a in ALPHAS:
            Lg, rho = run_arm(model, prompts_meta, 'perp', uL, a, Ls)
            ma = cloze_margins(Lg, es_rows, None)
            dm = ma - mb
            sec[f'perp@{a}@L{Ls}'] = {'mean': float(np.mean(dm)),
                                      'rho_mean': float(np.mean(rho))}
            log(f'[sec] perp@{a}@L{Ls}: mean dm={np.mean(dm):+.4f} '
                f'rho={np.mean(rho):.4f}')

    # ---- gates ----
    perp04 = arms[f'perp@0.4@L{INJ_L}']['mean']
    if pred_lo is not None:
        g_pred = sc_mean >= pred_lo
    elif pred_hi is not None:
        g_pred = sc_mean <= pred_hi
    else:
        g_pred = abs(sc_mean) < 0.10
    if perp04 >= 0.10:
        g_norm = sc_mean >= 0.5 * perp04
        norm_txt = 'NORM_ACCOUNT_GENERALIZES' if g_norm \
            else 'NORM_ACCOUNT_PARTIAL'
    else:
        g_norm, norm_txt = None, 'NORM_ACCOUNT_NA'
    g_ps = abs(ps_mean - sc_mean) <= 0.05 or ps_mean >= sc_mean
    verdict_pred = ('PREDICTED_SIGN_CONFIRMED' if g_pred else
                    'PREDICTED_SIGN_VIOLATED')
    if pred_lo is None and pred_hi is None:
        verdict_pred = ('PREDICT_NEAR_ZERO_CONFIRMED' if g_pred else
                        'PREDICT_NEAR_ZERO_VIOLATED')

    report = {
        'meta': {'phase': 4077, 'model': 'gemma-3-4b-it', 'inj_layer': INJ_L,
                 'n_prompts': len(prompts_meta), 'c': c,
                 'parity_rel': par, 'gates': {
                     'G_DET': g_det, 'G_PAR': g_par, 'G_HYG': g_hyg,
                     'G_PRED': g_pred, 'G_NORM': g_norm, 'G_PS': g_ps}},
        'gap': {'z31': z31, 'band28_33': band, 'prediction': pred_txt},
        'A0_margin_mean': float(np.mean(mb)),
        'arms': arms, 'secondary': sec,
        'verdict': {'prediction': verdict_pred, 'norm': norm_txt,
                    'axis_enable': ('PRESENT' if
                                    arms[f'axis@0.4@L{INJ_L}']['mean'] < -0.10
                                    else 'ABSENT')},
    }
    (RES / 'report_main.json').write_text(
        json.dumps(report, indent=1), encoding='utf-8')
    log(f'verdict={verdict_pred}|{norm_txt} '
        f'axis={report["verdict"]["axis_enable"]} '
        f'elapsed={time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
