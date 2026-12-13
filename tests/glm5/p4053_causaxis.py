"""P4053 causal identity of the skeleton axis: deep-layer ablation of
axis vs perp vs rand components, cloze margins (glm4-9b, light GPU).

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC36 = ROOT / 'tests/glm5/result/p4036_behavsteer'
RES = ROOT / 'tests/glm5/result/p4053_causaxis'

N_LAYERS = 40
ABL_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
ALPHAS = (0.5, 1.0)
SEED = 4053


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cloze_margins(L, es, e2g, cand_ids):
    """Same 口径 as 4036 frozen implementation."""
    n = len(es)
    rows = L.shape[0]
    assert rows == n * 7, (rows, n)
    mx = L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
    lp_all = L[np.arange(rows), np.tile(cand_ids, n)] - lse
    margins = []
    for i in range(n):
        lp7 = lp_all[i * 7:(i + 1) * 7]
        ci = PARENTS.index(e2g[es[i]])
        others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
        margins.append(float(lp7[ci] - (np.log(np.exp(others
                        - others.max()).sum()) + others.max())))
    return margins


def forward_blocks(model, ids, pos, mask, width, stop):
    nn = ids.shape[0]
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(stop):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def run_blocks_tail(model, xb, ids, pos, mask, width):
    nn = ids.shape[0]
    ang = model.rope(xb, pos)
    for b in range(ABL_L, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def _batches(model, prompts):
    pad = model.tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk = prompts[st:st + BATCH]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                    'cuda')
            yield st, ids, vb, pos, mask, width


def run_logits_ablate(model, prompts, mode, u, dose, col_off=1):
    """mode: none | axis | perp | rand (u used as direction)."""
    out = []
    r_off = width_off = None
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, ABL_L)
        if mode != 'none' and dose > 0:
            ut = torch.from_numpy(np.ascontiguousarray(
                np.asarray(u, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            uc = h @ ut
            if mode == 'axis':
                h2 = h - dose * uc[:, None] * ut[None, :]
            elif mode == 'perp':
                h2 = h - dose * (h - uc[:, None] * ut[None, :])
            elif mode == 'rand':
                h2 = h - dose * uc[:, None] * ut[None, :]
            else:
                raise ValueError(mode)
            if mode == 'perp' and dose == 1.0:
                pass
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
        log(f'packet {len(out)} ({ids.shape[0]}) {mode} a={dose}')
    return np.concatenate(out, axis=0)


def load_axis():
    """u at L34, 4024 类级 op 矩阵 SVD（4047 口径）。"""
    m24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys24 = sorted(m24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    i24 = {k: i for i, k in enumerate(keys24)}
    e2c = {p['e']: p['c'] for p in m24['pairs']}
    classes = sorted(set(e2c.values()))
    h = np.asarray(st24[ABL_L], dtype=np.float64)
    mu = h.mean(axis=0)
    hr = h - mu
    rows = []
    for c in classes:
        es = [e for e in sorted(e2c) if e2c[e] == c]
        isa = [i24[f'Q0ISA|{e}'] for e in es]
        base = [i24[f'Q0BASE|{e}'] for e in es]
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    _, _, Vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    u = Vt[0].astype(np.float64)
    assert abs(np.linalg.norm(u) - 1) < 1e-6
    rng = np.random.default_rng(SEED)
    v = rng.standard_normal(u.shape[0])
    v /= np.linalg.norm(v)
    return u, v


def run_main():
    t0 = time.time()
    log('main begin (glm4-9b)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in PARENTS]
    assert len(set(cand_ids)) == 7
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    u, v = load_axis()

    L0 = run_logits_ablate(model, cloze_prompts, 'none', u, 0.0)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f}')

    res = {'meta': {'phase': 4053, 'abl_layer': ABL_L,
                    'n_prompts': len(cloze_prompts),
                    'u_align_with_4052': None},
           'margins_A0_mean': float(np.mean(mb))}
    arms = {}
    for mode, dirv in [('axis', u), ('perp', u), ('rand', v)]:
        for a in ALPHAS:
            L = run_logits_ablate(model, cloze_prompts, mode, dirv, a)
            ma = cloze_margins(L, es, e2g, cand_ids)
            dm = [ma[i] - mb[i] for i in range(len(es))]
            arms[f'{mode}@{a}'] = dm
            log(f'{mode}@{a}: mean dm={np.mean(dm):.4f} '
                f'med={np.median(dm):.4f}')

    def sign_test_pos(x):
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

    # G-X1: axis@1.0 vs rand@1.0 paired
    d_ax = np.asarray(arms['axis@1.0'])
    d_rd = np.asarray(arms['rand@1.0'])
    dmg_ax, dmg_rd = -np.mean(d_ax), -np.mean(d_rd)
    p_x1 = sign_test_pos(d_rd - d_ax)   # rand damage < axis damage?
    g_x1 = bool(p_x1 < 0.05 and dmg_ax > 2 * max(dmg_rd, 1e-6)
                and dmg_ax > 0.05)
    g_x1n = bool(p_x1 > 0.1 and abs(np.mean(d_ax)) <= 0.05)
    # G-X2: perp vs axis
    d_pp = np.asarray(arms['perp@1.0'])
    dmg_pp = -np.mean(d_pp)
    g_x2 = bool(dmg_pp > dmg_ax + 0.05)
    # G-X3 dose monotonicity (damage increases with dose)
    g_x3 = all(
        abs(np.mean(arms[f'{m}@1.0'])) >= abs(np.mean(arms[f'{m}@0.5']))
        for m in ('axis', 'perp', 'rand'))
    if g_x1:
        verdict = 'AXIS_REQUIRED'
    elif g_x1n and g_x2:
        verdict = 'AXIS_NONSPECIAL_PERP_REQUIRED'
    elif g_x1n:
        verdict = 'AXIS_NONSPECIAL'
    elif g_x3:
        verdict = 'MIXED'
    else:
        verdict = 'PIPELINE_FAIL'
    res['arms_mean_dm'] = {k: float(np.mean(v)) for k, v in
                           arms.items()}
    res['arms_med_dm'] = {k: float(np.median(v)) for k, v in
                          arms.items()}
    res['gates'] = {'G-X1': g_x1, 'p_x1': p_x1, 'G-X1n': g_x1n,
                    'G-X2': g_x2, 'G-X3': g_x3}
    res['verdict'] = verdict
    res['elapsed_s'] = round(time.time() - t0, 1)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    np.save(RES / 'margins_A0.npy', np.asarray(mb))
    np.save(RES / 'dm_arms.npy',
            np.asarray([arms[f'{m}@{a}'] for m in
                        ('axis', 'perp', 'rand')
                        for a in ALPHAS]))
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(1)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    h = rng.standard_normal(H)

    # trap1: idempotence & orthogonality after alpha=1 ablation
    def ablate(h, mode, alpha, d):
        uc = float(h @ d)
        if mode == 'axis':
            return h - alpha * uc * d
        if mode == 'perp':
            return h - alpha * (h - uc * d)
        raise ValueError

    h1 = ablate(h, 'axis', 1.0, u)
    assert abs(float(h1 @ u)) < 1e-8, 'trap1 orthogonality'
    h2 = ablate(h1, 'axis', 1.0, u)
    assert np.linalg.norm(h2 - h1) < 1e-8, 'trap1 idempotence'
    log('trap1 idempotence PASS')

    # trap2: reconstruction
    uc = float(h @ u)
    rec = uc * u + (h - uc * u)
    assert np.linalg.norm(rec - h) / np.linalg.norm(h) < 1e-8
    log('trap2 reconstruction PASS')

    # trap3: cloze_margins vs manual (7 rows, entity x with pos 3)
    L = np.array([1.0, 3.0, 2.0, 0.5, 0.2, 4.0, 1.5])
    fake = L[None, :].repeat(7, axis=0)
    es_f = ['x']
    e2g_f = {'x': '水果'}   # pos 3
    m = cloze_margins(fake, es_f, e2g_f, list(range(7)))
    others = np.concatenate([L[:3], L[4:]])
    manual = 0.5 - (np.log(np.exp(others - others.max()).sum())
                    + others.max())
    assert abs(m[0] - manual) < 1e-10, (m[0], manual)
    log('trap3 cloze_margins manual PASS')

    # trap4: rand reproducibility
    r1 = np.random.default_rng(SEED).standard_normal(H)
    r2 = np.random.default_rng(SEED).standard_normal(H)
    c = abs(float(r1 @ r2) / (np.linalg.norm(r1) * np.linalg.norm(r2)))
    assert c > 1 - 1e-12, 'trap4 rand reproducibility'
    log('trap4 rand reproducibility PASS')

    # trap5: perp ablation with alpha=1 keeps axis component
    h3 = ablate(h, 'perp', 1.0, u)
    assert abs(float(h3 @ u) - uc) < 1e-8 and \
        np.linalg.norm(h3 - uc * u) < 1e-8, 'trap5 perp keeps axis'
    log('trap5 perp keeps axis PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)[:8]
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in PARENTS]
    prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    u, v = load_axis()
    L0 = run_logits_ablate(model, prompts, 'none', u, 0.0)
    L1 = run_logits_ablate(model, prompts, 'axis', u, 1.0)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    ma = cloze_margins(L1, es, e2g, cand_ids)
    log(f'smoke A0={np.mean(mb):.3f} axis1.0={np.mean(ma):.3f}')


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
