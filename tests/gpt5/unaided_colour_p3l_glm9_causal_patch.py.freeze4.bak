# -*- coding: utf-8 -*-
"""P3l (3854): mid-layer skeleton causal patch on GLM-9B.

Prereg: research/glm5/docs/COLOUR_P3L_GLM9_CAUSAL_PATCH_PREREG_v1.md
- Pass A: 66 colour-ask prompts, full forward -> L20 last-position state + logits.
- Colour subspace V_color: SVD of arm-centred 11-colour centroids at L20 (10-dim).
- Pass B: 198 counterfactual source prompts (colour word swapped k->k') -> L20 state.
- Pass C: re-run blocks 0..20 on the original prompts, patch the last-position
  state h <- h + alpha * V V^T (h_src - h_orig), continue blocks 21..39 -> logits.
- Controls: random 10-dim Haar subspace / mismatched item source / magnitude-
  matched Gaussian in the colour subspace.
- Readout: colour-token logits; M1 = median delta-flip vs random-subspace control.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tests' / 'glm5')]
from kv_bf_glm9 import Engine  # noqa: E402

COLORS = ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
          'orange', 'brown', 'pink', 'gray']
SIZES = ['small', 'medium', 'large']
TEXTURES = ['metal', 'wood']
NOUNS = ['kont', 'dax', 'morp', 'velk', 'plim', 'quor', 'stel', 'vane', 'kriv', 'zolm']
PATCH_BLOCK = 20                            # patch at block-20 output
ALPHAS = (0.5, 1.0, 2.0)
K_PRIMES = (1, 4, 7)                        # offsets mod 11
GAIN_GATE = 0.5
ADJ_GATE = 3.0
BATCH = 12
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3l_glm9_causal_patch'
SEED = 38540


def gen_rows():
    """66 colour-ask rows + 198 counterfactual source rows (P3i v2 wording)."""
    items = []
    for ci, col in enumerate(COLORS):
        for sz in SIZES:
            for tx in TEXTURES:
                noun = NOUNS[(ci * 6 + SIZES.index(sz) * 2 + TEXTURES.index(tx)) % len(NOUNS)]
                items.append(dict(ci=ci, color=col, size=sz, texture=tx, noun=noun,
                                  item_id=f'{col}-{sz}-{tx}-{noun}'))
    assert len(items) == 66
    orig, src = [], []
    for it in items:
        ground = (f"The {it['noun']} is a {it['color']} {it['size']} "
                  f"{it['texture']} object.")
        orig.append(dict(item_id=it['item_id'], ci=it['ci'],
                         prompt=ground + ' Question: What color is the '
                         f"{it['noun']}? Answer:"))
        for kp in K_PRIMES:
            cj = (it['ci'] + kp) % 11
            assert cj != it['ci']
            g2 = (f"The {it['noun']} is a {COLORS[cj]} {it['size']} "
                  f"{it['texture']} object.")
            src.append(dict(item_id=it['item_id'], ci=it['ci'], cj=cj,
                            prompt=g2 + ' Question: What color is the '
                            f"{it['noun']}? Answer:"))
    return items, orig, src


# ---------- pure machinery (selftestable) ----------

def colour_space(H_orig, ci, classes=None):
    """V_color (d, k): right singular vectors of arm-centred colour centroids
    over the covered classes (k = min(10, n_classes-1))."""
    X = np.asarray(H_orig, dtype=np.float64)
    classes = sorted(set(classes)) if classes is not None else list(range(11))
    C = np.stack([X[np.asarray(ci) == j].mean(axis=0) for j in classes])
    assert np.isfinite(C).all()
    C -= C.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    k = min(10, len(classes) - 1)
    return Vt[:k].T.copy()          # (d, k)


def patch_state(h_orig, h_src, V, alpha):
    """h + alpha * V V^T (h_src - h_orig); V columns orthonormal."""
    delta = h_src - h_orig
    return h_orig + alpha * (V @ (V.T @ delta))


def delta_flip(logits_p, logits_b, ci, cj):
    """[score(cj) - score(ci)]_patch - [score(cj) - score(ci)]_baseline.
    logits_* are 11-vectors over the colour tokens (frozen token order)."""
    return float((logits_p[cj] - logits_p[ci]) - (logits_b[cj] - logits_b[ci]))


def flip_rate(logits, ci, cj):
    """1 if patched argmax over the 11 colour tokens == cj else 0."""
    return int(int(np.argmax(logits)) == cj)


def dose_monotone(meds):
    """True if meds non-decreasing and med[-1]/med[0] >= 1.5."""
    m = np.asarray(meds, dtype=float)
    if m[0] <= 0:
        return False
    return bool(np.all(np.diff(m) >= -1e-12) and m[-1] / m[0] >= 1.5)


def verdict_from(med_patch, med_rand, sd_rand, meds_dose, fr_patch, fr_ctrls):
    adj = (med_patch - med_rand) / max(sd_rand, 1e-12)
    gain = med_patch - med_rand
    g1 = dose_monotone(meds_dose)
    g2 = adj >= ADJ_GATE and gain >= GAIN_GATE
    g3 = fr_patch > max(fr_ctrls)
    if g1 and g2 and g3:
        return 'CAUSAL-CARRY', adj, gain
    if g2 and not g3:
        return 'LOGIT-CARRY-ONLY', adj, gain
    return 'INSULATED', adj, gain


def selftest():
    rng = np.random.default_rng(SEED)
    # 1) patch machinery: projector idempotent, formula exact
    d = 64
    Q = np.linalg.qr(rng.normal(size=(d, 10)))[0]
    h0 = rng.normal(size=d)
    h1 = rng.normal(size=d)
    hp = patch_state(h0, h1, Q, 1.0)
    assert np.abs(hp - (h0 + Q @ (Q.T @ (h1 - h0)))).max() < 1e-12
    # idempotent: re-patching toward h1 adds nothing (residual is orthogonal)
    assert np.abs(patch_state(hp, h1, Q, 1.0) - hp).max() < 1e-12
    # 2) delta_flip machinery on synthetic 11-vector logits
    lg_b = np.zeros(11)
    lg_b[3] = 0.5
    lg_p = lg_b.copy()
    lg_p[3] += 2.0     # cj
    lg_p[1] -= 1.0     # ci
    df = delta_flip(lg_p, lg_b, 1, 3)
    assert abs(df - 3.0) < 1e-9, df
    assert flip_rate(lg_p, 1, 3) == 1
    assert flip_rate(lg_b, 1, 3) == 1  # baseline argmax already cj: no flip info
    # 3) dose monotonicity
    assert dose_monotone([0.2, 0.5, 1.2]) and not dose_monotone([0.2, 0.1, 1.2])
    assert not dose_monotone([0.2, 0.21, 0.29])   # monotone but ratio < 1.5
    # 4) controls: Haar subspace orthonormal; mismatch keeps k' slots
    Vr = np.linalg.qr(rng.normal(size=(d, 10)))[0]
    assert np.abs(Vr.T @ Vr - np.eye(10)).max() < 1e-10
    perm = rng.permutation(198)
    assert len(set(perm)) == 198
    # 5) k' rotation: all distinct from ci and covers offsets
    items, orig, src = gen_rows()
    assert len(src) == 198 and all(s['cj'] != s['ci'] for s in src)
    offs = {((s['cj'] - s['ci']) % 11) for s in src}
    assert offs == set(K_PRIMES)
    print('SELFTEST 5/5 PASSED', flush=True)


# ---------- GPU passes ----------

def encode_batch(model, prompts):
    ids_list = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in ids_list]
    width = ((max(widths) + 7) // 8) * 8
    n = len(prompts)
    t = model.t
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(ids_list):
        m = len(x)
        ids[i, -m:] = t.tensor(x, device='cuda')
        vb[i, -m:] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def forward_blocks(model, xb, ang, mask, b0, b1):
    """Run blocks b0..b1-1 in-place on xb; returns xb."""
    for b in range(b0, b1):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask).reshape_as(xb)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            hh = model.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(hh)
    return xb


def prepare(model, prompts):
    ids, vb, pos, mask = encode_batch(model, prompts)
    x0 = model.decoder.embed_tokens(ids)
    ang = model.rope(x0.cuda(), pos)
    return x0.cuda(), ang, mask


def run_full(model, prompts):
    """Full forward; returns (L20 last states fp32 cpu, colour-token logits fp32)."""
    t = model.t
    H20, LG = [], []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, PATCH_BLOCK + 1)
            H20.append(xb[:, -1].float().cpu().numpy())
            xb = forward_blocks(model, xb, ang, mask, PATCH_BLOCK + 1, 40)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'full packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(H20, 0), np.concatenate(LG, 0)


# ---------- main ----------

def main(smoke=False, n_src_limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    items, orig, src = gen_rows()
    if smoke:
        keep = {orig[i]['item_id'] for i in (0, 23, 45)}
        orig = [r for r in orig if r['item_id'] in keep]
        src = [r for r in src if r['item_id'] in keep]
    if n_src_limit:
        src = src[:n_src_limit]
    model = Engine()
    try:
        # tokenizer gates: colour words are single tokens; prompts roundtrip
        tok_ids = [model.tok.encode(' ' + w, add_special_tokens=False) for w in COLORS]
        assert all(len(x) == 1 for x in tok_ids), tok_ids
        tok_ids_np = np.array([x[0] for x in tok_ids])
        for r in orig[::max(1, len(orig) // 4)]:
            back = model.tok.decode(model.tok.encode(r['prompt'], add_special_tokens=False),
                                    skip_special_tokens=True)
            assert back == r['prompt']
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]

        print('== Pass A: originals (full forward) ==', flush=True)
        H_orig, LG_base = run_full(model, p_orig)
        print('== Pass B: counterfactual sources (blocks 0..20) ==', flush=True)
        H_src = forward_states_only(model, p_src)
        print('== colour subspace at L20 ==', flush=True)
        ci = [r['ci'] for r in orig]
        V = colour_space(H_orig, ci, classes=ci)
        k_sub = V.shape[1]
        print('subspace dim', k_sub, flush=True)
        print('== Pass C: patches + controls ==', flush=True)
        # pair (i, k') -> orig row index
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        # prompts for pass C are the ORIGINAL prompts of each pair's item
        pC = [p_orig[pd['i']] for pd in pairs]
        rng = np.random.default_rng(SEED + 1)
        V_rand = np.linalg.qr(rng.normal(size=(V.shape[0], k_sub)))[0]
        perm = rng.permutation(len(src))
        # precompute patch vectors per control type
        D_color, D_rand, D_mism, D_gauss = [], [], [], []
        for pd in pairs:
            h0 = H_orig[pd['i']]
            h1 = H_src[pd['si']]
            delta_real = V @ (V.T @ (h1 - h0))
            delta_rand = V_rand @ (V_rand.T @ (h1 - h0))
            h1m = H_src[perm[pd['si']]]
            delta_mism = V @ (V.T @ (h1m - h0))
            g = rng.normal(size=(V.shape[1], 1))
            g = V @ (g / np.linalg.norm(g))          # unit direction in subspace
            delta_gauss = g * np.linalg.norm(delta_real)
            D_color.append(delta_real)
            D_rand.append(delta_rand)
            D_mism.append(delta_mism)
            D_gauss.append(delta_gauss.flatten())

        res = {}
        for name, deltas, alphas in (('color', D_color, ALPHAS),
                                     ('rand', D_rand, (1.0,)),
                                     ('mism', D_mism, (1.0,)),
                                     ('gauss', D_gauss, (1.0,))):
            for alpha in alphas:
                LG = run_patch(model, pC, H_orig, deltas, alpha, pairs)
                res[f'{name}@{alpha}'] = LG[:, tok_ids_np]
                print(f'-- control {name}@{alpha} done', flush=True)

        # ---- scoring (CPU): all arrays are colour-token 11-vectors ----
        LG_base_c = LG_base[:, tok_ids_np]
        base_acc = float(np.mean([int(np.argmax(LG_base_c[pd['i']]) == pd['ci'])
                                  for pd in pairs]))
        med = {}
        for key, LG in res.items():
            dfs, fls = [], []
            for row, pd in enumerate(pairs):
                dfs.append(delta_flip(LG[row], LG_base_c[pd['i']],
                                      pd['ci'], pd['cj']))
                fls.append(flip_rate(LG[row], pd['ci'], pd['cj']))
            med[key] = dict(median=float(np.median(dfs)), sd=float(np.std(dfs, ddof=1)),
                            flip=float(np.mean(fls)), dfs=dfs)
            print(key, 'med', round(med[key]['median'], 4),
                  'flip', round(med[key]['flip'], 4), flush=True)
        dose = [med[f'color@{a}']['median'] for a in ALPHAS]
        fr_ctrls = [med['rand@1.0']['flip'], med['mism@1.0']['flip'],
                    med['gauss@1.0']['flip']]
        verdict, adj, gain = verdict_from(
            med['color@1.0']['median'], med['rand@1.0']['median'],
            med['rand@1.0']['sd'], dose, med['color@1.0']['flip'], fr_ctrls)
        msgs = {
            'CAUSAL-CARRY': 'CAUSAL-CARRY（E2）：L20 色子空间 patch 改变行为——中层骨架坐标行为承载。',
            'LOGIT-CARRY-ONLY': 'LOGIT-CARRY-ONLY（E2）：承载止于统计读出，argmax 行为不变——「几何≠计算」第十次。',
            'INSULATED': 'INSULATED（E2）：中层色子空间坐标行为绝缘——存储但不传递。',
        }
        report = {'verdict': verdict, 'e_class': 'E2', 'phase': 3854,
                  'prereg': 'COLOUR_P3L_GLM9_CAUSAL_PATCH_PREREG_v1.md',
                  'base_acc': round(base_acc, 4), 'med': {k: {kk: vv for kk, vv in v.items() if kk != 'dfs'}
                                                          for k, v in med.items()},
                  'dose_medians': dose, 'adj': round(adj, 2), 'gain': round(gain, 4),
                  'msg': msgs[verdict]}
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                         encoding='utf-8')
        np.save(OUT / 'delta_flip.npy',
                np.array([med[k]['dfs'] for k in med], dtype=object), allow_pickle=True)
        print('VERDICT:', verdict, flush=True)
        print(msgs[verdict], flush=True)
        print('base_acc', round(base_acc, 4), 'dose', [round(x, 3) for x in dose],
              flush=True)
    finally:
        del model
        import torch
        torch.cuda.empty_cache()


def forward_states_only(model, prompts):
    """Blocks 0..20 only; returns L20 last-position states (cpu fp32)."""
    H = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, PATCH_BLOCK + 1)
            H.append(xb[:, -1].float().cpu().numpy())
            print(f'src packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(H, 0)


def run_patch(model, prompts, H_orig, deltas, alpha, pairs):
    """Blocks 0..20 on original prompts, patch last-position state, blocks 21..39.
    Returns full-vocab final logits (rows aligned with `pairs`)."""
    LG = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk_idx = list(range(st, min(st + BATCH, len(prompts))))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk_idx])
            xb = forward_blocks(model, xb, ang, mask, 0, PATCH_BLOCK + 1)
            for row, gi in enumerate(chunk_idx):
                pd = pairs[gi]
                h0 = model.t.tensor(H_orig[pd['i']], dtype=xb.dtype, device='cuda')
                dv = model.t.tensor(np.asarray(deltas[gi], dtype=np.float32),
                                    dtype=xb.dtype, device='cuda')
                xb[row, -1] = h0 + alpha * dv
            xb = forward_blocks(model, xb, ang, mask, PATCH_BLOCK + 1, 40)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'patch packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(LG, 0)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
