"""P4060 interference subspace identity: top-k vertical direction
ablation at perp@0.4 dose, cloze margins (glm4-9b, light GPU).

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
RES = ROOT / 'tests/glm5/result/p4060_interf'

N_LAYERS = 40
ABL_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSE = 0.4
KS = (1, 2, 4, 8, 16)
SEED = 4060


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


def run_logits_ablate(model, prompts, mode, V, dose, col_off=1):
    """mode: none | span | full_perp | rand.

    span: V is (H, k) orthonormal; h -= dose * (h@V)@V^T.
    full_perp: V (H,1) = u; h -= dose * (h - (h@u)u)  (4057 口径).
    rand: V (H,1); h -= dose * (h@V)@V^T (axis-like removal of rand).
    """
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, ABL_L)
        if mode != 'none' and dose > 0:
            Vt = torch.from_numpy(np.ascontiguousarray(
                np.asarray(V, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            if mode == 'full_perp':
                uc = h @ Vt[:, 0]
                h2 = h - dose * (h - uc[:, None] * Vt[:, 0][None, :])
            else:
                h2 = h - dose * (h @ Vt) @ Vt.T
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
        log(f'packet {len(out)} ({ids.shape[0]}) {mode}')
    return np.concatenate(out, axis=0)


def load_axis():
    """u at L34, 4024 类级 op 矩阵 SVD（4053 口径）。"""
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
    return u


def load_perp_dirs(u, kmax=16):
    """4052 口径实体级 op 垂直成分 SVD -> V (H, kmax) orthonormal,
    columns ordered by singular value desc."""
    m24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys24 = sorted(m24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    i24 = {k: i for i, k in enumerate(keys24)}
    e2c = {p['e']: p['c'] for p in m24['pairs']}
    ents = sorted(e2c)
    h = np.asarray(st24[ABL_L], dtype=np.float64)
    mu = h.mean(axis=0)
    hr = h - mu
    rows = []
    for e in ents:
        isa = i24[f'Q0ISA|{e}']
        base = i24[f'Q0BASE|{e}']
        rows.append(hr[isa] - hr[base])
    M = np.stack(rows)
    # remove axis component
    M = M - np.outer(M @ u, u)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt[:kmax].T.astype(np.float64)   # (H, kmax)
    # numerical re-orthonormalization (columns)
    Q, _ = np.linalg.qr(V)
    # align signs with V
    signs = np.sign(np.sum(Q * V, axis=0))
    signs[signs == 0] = 1.0
    V = Q * signs[None, :]
    return V, s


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
    u = load_axis()
    V, sing = load_perp_dirs(u, kmax=16)
    log(f'perp dirs loaded, s[:6]={np.round(sing[:6], 1).tolist()} '
        f'elapsed={time.time() - t0:.0f}s')
    # trap4 runtime recheck: V columns ⊥ u
    errs = np.abs(V.T @ u)
    assert float(errs.max()) < 0.05, f'trap4 runtime {errs.max()}'

    L0 = run_logits_ablate(model, cloze_prompts, 'none', u, 0.0)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f}')

    res = {'meta': {'phase': 4060, 'abl_layer': ABL_L,
                    'dose': DOSE, 'ks': list(KS),
                    'n_prompts': len(cloze_prompts),
                    'sing_top8': [round(float(x), 1) for x in
                                  sing[:8]]},
           'margins_A0_mean': float(np.mean(mb))}
    arms = {}
    # full perp (4057 复算对照)
    L = run_logits_ablate(model, cloze_prompts, 'full_perp',
                          u[:, None], DOSE)
    ma = cloze_margins(L, es, e2g, cand_ids)
    arms['perp@0.4'] = [ma[i] - mb[i] for i in range(len(es))]
    log(f'perp@0.4: mean dm={np.mean(arms["perp@0.4"]):.4f}')
    # top-k spans
    for k in KS:
        Lk = run_logits_ablate(model, cloze_prompts, 'span',
                               V[:, :k], DOSE)
        mk = cloze_margins(Lk, es, e2g, cand_ids)
        arms[f'top{k}@0.4'] = [mk[i] - mb[i] for i in range(len(es))]
        log(f'top{k}@0.4: mean dm={np.mean(arms[f"top{k}@0.4"]):.4f}')
    # rand control
    rng = np.random.default_rng(SEED)
    vr = rng.standard_normal(u.shape[0])
    vr -= u * (vr @ u)
    vr /= np.linalg.norm(vr)
    Lr = run_logits_ablate(model, cloze_prompts, 'rand',
                           vr[:, None], DOSE)
    mr = cloze_margins(Lr, es, e2g, cand_ids)
    arms['rand@0.4'] = [mr[i] - mb[i] for i in range(len(es))]
    log(f'rand@0.4: mean dm={np.mean(arms["rand@0.4"]):.4f}')

    def sm(x):
        x = np.asarray(x, dtype=float)
        return float(np.mean(x))

    def sign_test_pos(x):
        x = np.asarray(x, dtype=float)
        x = x[x != 0]
        n = len(x)
        if n == 0:
            return 1.0
        npos = int((x > 0).sum())
        from math import comb
        kk = max(npos, n - npos)
        p = sum(comb(n, i) for i in range(kk, n + 1)) / (2 ** n) * 2
        return min(1.0, p)

    dm_perp = sm(arms['perp@0.4'])
    g_i1 = bool(sm(arms['top4@0.4']) >= 0.5 * dm_perp)
    d1 = abs(sm(arms['top1@0.4']) - dm_perp)
    d4 = abs(sm(arms['top4@0.4']) - dm_perp)
    d16 = abs(sm(arms['top16@0.4']) - dm_perp)
    g_i2 = bool(d16 <= d4 <= d1)
    g_i3 = bool(abs(sm(arms['rand@0.4'])) <= 0.15)
    if g_i1 and g_i2 and g_i3:
        verdict = 'INTERFERENCE_LOW_RANK'
    elif not g_i1 and sm(arms['top4@0.4']) < 0.3 * dm_perp:
        verdict = 'INTERFERENCE_BROAD'
    else:
        verdict = 'MIXED'
    res['arms_mean_dm'] = {kk: round(sm(v), 4) for kk, v in arms.items()}
    res['arms_med_dm'] = {kk: round(float(np.median(v)), 4)
                          for kk, v in arms.items()}
    res['perp_p_sign'] = round(sign_test_pos(arms['perp@0.4']), 5)
    res['top4_p_sign'] = round(sign_test_pos(arms['top4@0.4']), 5)
    res['gates'] = {'G-I1_lowrank': g_i1, 'G-I2_monotone': g_i2,
                    'G-I3_randnull': g_i3}
    res['verdict'] = verdict
    res['arms_dm'] = {kk: [round(float(x), 4) for x in v]
                      for kk, v in arms.items()}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={time.time() - t0:.0f}s')


def run_smoke():
    t0 = time.time()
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
    u = load_axis()
    V, _ = load_perp_dirs(u, kmax=4)
    L0 = run_logits_ablate(model, prompts, 'none', u, 0.0)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 smoke margin mean={np.mean(mb):.4f}')
    Lk = run_logits_ablate(model, prompts, 'span', V[:, :2], DOSE)
    mk = cloze_margins(Lk, es, e2g, cand_ids)
    dm2 = np.mean([mk[i] - mb[i] for i in range(len(es))])
    log(f'top2@0.4 smoke mean dm={dm2:.4f}')
    log(f'smoke done elapsed={time.time() - t0:.0f}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    # orthonormal perp basis
    B = rng.standard_normal((H, H))
    u_comp = B.T @ u            # per-column u projection (H,)
    B = B - u_comp[None, :] * u[:, None]
    Q, _ = np.linalg.qr(B)
    V = Q[:, 1:9]          # skip the u-aligned column

    # trap1: span removal algebra
    h = rng.standard_normal(H)
    h2 = h - DOSE * (h @ V) @ V.T
    recon = h2 + DOSE * (h @ V) @ V.T
    assert np.abs(recon - h).max() < 1e-10, 'trap1 recon'
    comp = (h @ V) @ V.T
    assert np.abs((h2 + DOSE * comp) - h).max() < 1e-10
    log('trap1 span removal algebra PASS')

    # trap2: removing V components does not change axis component
    assert abs(h2 @ u - h @ u) < 1e-8, 'trap2 axis preserved'
    log('trap2 axis component preserved PASS')

    # trap3: cloze_margins vs manual (7 rows, entity with pos 3)
    es_f = ['夹克']
    e2g_f = {'夹克': '服装'}
    fake = rng.standard_normal((7, 200))
    ci = PARENTS.index('服装')
    fake[ci] += 3.0
    m = cloze_margins(fake, es_f, e2g_f, list(range(7)))
    mx = fake.max(axis=1, keepdims=True)
    lse = np.log(np.exp(fake - mx).sum(axis=1)) + mx[:, 0]
    lp_all = fake[np.arange(7), np.arange(7)] - lse   # (7,)
    others = np.concatenate([lp_all[:ci], lp_all[ci + 1:]])
    lse_o = np.log(np.exp(others - others.max()).sum()) + others.max()
    assert abs(m[0] - (lp_all[ci] - lse_o)) < 1e-9, 'trap3 margins'
    log('trap3 cloze_margins manual PASS')

    # trap4: load_perp_dirs columns orthogonal to u (real data)
    u_r = load_axis()
    V_r, s_r = load_perp_dirs(u_r, kmax=16)
    errs = np.abs(V_r.T @ u_r)
    assert float(errs.max()) < 0.05, f'trap4 orth {errs.max()}'
    # columns orthonormal
    G = V_r.T @ V_r
    assert np.abs(G - np.eye(16)).max() < 1e-6, 'trap4 orthonormal'
    log(f'trap4 perp dirs orth PASS (max|Vu|={errs.max():.4f}, '
        f's[:4]={np.round(s_r[:4], 1).tolist()})')
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
