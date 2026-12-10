# -*- coding: utf-8 -*-
"""P5a (Phase 3859): GLM-9B MLP neuron response census on P3i material.

Phase 3857 direction ruling (P5): neuron-level storage-retrieval anatomy.
P3i (3851) stored only block-boundary residuals; MLP neuron activations
(SwiGLU intermediate, 13696/block) were not archived. This round re-runs the
264-prompt P3i material through the identical bf16 streaming pipeline, captures
per-block neuron activations exactly (mid-residual -> post_attention_layernorm
-> gate_up -> silu*up), and runs the frozen census:
  M1  neuron x attribute x ask x layer eta^2 heatmap (top-64 mean profile,
      within-ask-strata permutation null)
  M2  cross-ask roster conservation (paired centroid cosine, P3j machinery)
  M3  top-K neuron W_down readout span vs colour config subspace (parameter-level
      counterpart test, random-neuron-set null)
Identity gate: recomputed H must match the archived P3i npz layerwise
(max|delta| < 1e-3) or the run aborts before analysis.
Verdicts: NEURON-BACKBONE-LOCKED / NEURON-BACKBONE-CONSERVED / NEURON-DIFFUSE /
MIXED. Prereg: COLOUR_P5A_GLM9_NEURON_CENSUS_PREREG_v1.1.md

Conventions: P in eta2_full is (k x n) group-indicator; onehot(labels) returns
(n x k) and callers transpose. Block index b: NN_L{b} = neuron activations of
block b; H_L{b+1} = output of block b (H_L0 = embedding output, P3i key scheme).
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from unaided_colour_p3g_glm9_frameid import COLORS  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5a_glm9_neuron_census'
P3I_NPZ = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect/activations.npz'
P3I_META = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect/meta.jsonl'
N_BLOCKS = 40
BATCH = 12
SEED = 2026120908
ASKS = ('color', 'size', 'texture', 'combined')
FACTORS = ('color', 'size', 'texture', 'noun')
BLOCK_SET = (8, 16, 20, 24, 28, 32, 36, 39)   # frozen analysis blocks
STORAGE_BAND = range(8, 25)                   # inclusive 8..24
TOP64 = 64
TOPK3 = 256
TOP128 = 128
R_COLOR = 10
N_PERM = 200
N_PERM_SMOKE = 30
GATE = 3.0
IDENT_GATE = 1e-3


# ---------- material identity ----------

def material_rows():
    rows = gen_material_v2()
    meta = [json.loads(l) for l in P3I_META.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(rows) == len(meta) == 264, (len(rows), len(meta))
    for r, m in zip(rows, meta):
        assert r['prompt'] == m['prompt'] and r['item_id'] == m['item_id']
        assert (r['ask'], r['color'], r['size'], r['texture'], r['noun']) == \
               (m['ask'], m['color'], m['size'], m['texture'], m['noun'])
    return rows, meta


def onehot(labels):
    labs = sorted(set(labels))
    lut = {v: i for i, v in enumerate(labs)}
    P = np.zeros((len(labels), len(labs)), dtype=np.float32)
    for i, v in enumerate(labels):
        P[i, lut[v]] = 1.0
    return P


# ---------- GPU capture ----------

def capture(rows, smoke=False):
    """Re-run the P3i pipeline; capture neuron activations NN_L{b} (last position)
    and block outputs H (identity check vs archived npz)."""
    import torch
    from kv_bf_glm9 import Engine
    t = torch
    cap_blocks = set(range(N_BLOCKS)) if not smoke else set(BLOCK_SET)
    model = Engine()
    Hs = [[] for _ in range(N_BLOCKS + 1)]
    NN = {b: [] for b in sorted(cap_blocks)}
    try:
        for r in rows:
            r['input_ids'] = model.tok.encode(r['prompt'], add_special_tokens=False)
        widths = [len(r['input_ids']) for r in rows]
        width = ((max(widths) + 7) // 8) * 8
        n_rows = len(rows)
        with t.no_grad():
            for st in range(0, n_rows, BATCH):
                chunk = rows[st:st + BATCH]
                n = len(chunk)
                padded = chunk + [chunk[-1]] * (BATCH - n)
                ids = t.full((BATCH, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
                vb = t.zeros((BATCH, width), dtype=t.bool, device='cuda')
                for i, q in enumerate(padded):
                    m = len(q['input_ids'])
                    ids[i, -m:] = t.tensor(q['input_ids'], device='cuda')
                    vb[i, -m:] = True
                pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
                mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
                x0 = model.decoder.embed_tokens(ids)
                ang = model.rope(x0.cuda(), pos)
                xb = x0.cuda()
                Hs[0].append(xb[:n, -1].float().cpu().numpy())
                for b in range(N_BLOCKS):
                    with model.block(b) as layer:
                        q_, k_, v_ = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q_, k_, v_, mask).reshape_as(xb)
                        p = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(p)
                        hh = model.mlp_hidden(layer, h)
                        xb = p + layer.mlp.down_proj(hh)
                        if b in cap_blocks:
                            NN[b].append(hh[:n, -1].float().cpu().numpy())
                    Hs[b + 1].append(xb[:n, -1].float().cpu().numpy())
                print(f'packet {st // BATCH + 1}/{(n_rows + BATCH - 1) // BATCH} done '
                      f'({n_rows} rows)', flush=True)
        H = {f'H_L{k}': np.concatenate(h, 0).astype(np.float32) for k, h in enumerate(Hs)}
        NN = {f'NN_L{b}': np.concatenate(v, 0).astype(np.float32) for b, v in NN.items()}
        return H, NN
    finally:
        model.close()
        gc.collect()


def identity_gate(H, row_idx=None):
    """Compare recomputed H with archived P3i npz. row_idx=None -> full 264."""
    z = np.load(P3I_NPZ)
    worst, worst_key = 0.0, None
    for k in H:
        ref = z[k] if row_idx is None else z[k][row_idx]
        d = float(np.abs(H[k] - ref).max())
        if d > worst:
            worst, worst_key = d, k
    z.close()
    return worst, worst_key


# ---------- eta^2 machinery (CPU) ----------

def eta2_full(A, P_list, sst, ttot, n):
    """A (n x N) fp32; P_list: list of (k x n) group-indicator matrices.
    Returns list of eta2 vectors (N,), clipped to [0, 1]."""
    out = []
    for P in P_list:
        T = P @ A                                  # k x N group sums
        ssb = (T * T / P.sum(1)[:, None]).sum(0) - ttot * ttot / n
        e = np.where(sst > 1e-12, ssb / np.maximum(sst, 1e-30), 0.0)
        out.append(np.clip(e, 0.0, 1.0).astype(np.float32))
    return out


def within_strata_perm_labels(rows, factor, rng):
    """Permute factor labels within ask strata (4 x 66), preserving class counts."""
    lab = np.array([r[factor] for r in rows])
    perm = lab.copy()
    for ask in ASKS:
        idx = np.array([i for i, r in enumerate(rows) if r['ask'] == ask])
        perm[idx] = rng.permutation(lab[idx])
    return perm


def top64_mean(e):
    k = min(TOP64, e.shape[0])
    part = np.partition(e, e.shape[0] - k)[e.shape[0] - k:]
    return float(part.mean())


def block_sst(A, n):
    ttot = A.sum(0)
    sst = (A * A).sum(0) - ttot * ttot / n
    return ttot, sst


def census(H_NN, rows, n_perm):
    """M1: per block, per factor eta^2 + top-64 mean + permutation null for the
    layer statistic (within-ask-strata label permutation)."""
    rng = np.random.default_rng(SEED)
    n = len(rows)
    res = {f: {} for f in FACTORS}
    blocks = sorted(int(k[4:]) for k in H_NN)
    for bi, b in enumerate(blocks):
        A = H_NN[f'NN_L{b}']
        ttot, sst = block_sst(A, n)
        real = eta2_full(A, [onehot([r[f] for r in rows]).T.copy() for f in FACTORS],
                         sst, ttot, n)
        for fi, f in enumerate(FACTORS):
            res[f][b] = dict(real_top=round(top64_mean(real[fi]), 6),
                             real_max=round(float(real[fi].max()), 6),
                             dead_frac=round(float((sst <= 1e-12).mean()), 6))
            if f == 'noun':
                res[f][b]['eta2_mean'] = round(float(real[fi].mean()), 6)
        if bi % 8 == 0:
            print(f'census real block {b} ({bi + 1}/{len(blocks)})', flush=True)
    # permutation nulls (cached per-block A/sst/ttot)
    cache = {}
    for b in blocks:
        A = H_NN[f'NN_L{b}']
        ttot, sst = block_sst(A, n)
        cache[b] = (A, sst, ttot)
    for f in FACTORS:
        nulls = {b: [] for b in blocks}
        for pi in range(n_perm):
            lab = within_strata_perm_labels(rows, f, rng)
            Pp = onehot(list(lab)).T.copy()
            for b in blocks:
                A, sst, ttot = cache[b]
                e = eta2_full(A, [Pp], sst, ttot, n)[0]
                nulls[b].append(top64_mean(e))
            if (pi + 1) % 50 == 0:
                print(f'null {f} {pi + 1}/{n_perm}', flush=True)
        for b in blocks:
            arr = np.array(nulls[b])
            r = res[f][b]
            r['null_mean'] = round(float(arr.mean()), 6)
            r['null_sd'] = round(float(arr.std() + 1e-12), 6)
            r['adj'] = round((r['real_top'] - arr.mean()) / (arr.std() + 1e-12), 2)
    del cache
    gc.collect()
    return res


def gate_m1(res):
    pass_layers = [b for b in sorted(res['color']) if b in STORAGE_BAND and
                   res['color'][b].get('adj', -9) >= GATE]
    return len(pass_layers) > 0, pass_layers


# ---------- M2: cross-ask conservation ----------

def arm_idx(rows, ask):
    return np.array([i for i, r in enumerate(rows) if r['ask'] == ask])


def arm_eta2(X, labels):
    P = onehot(list(labels))
    T = P.T @ X
    ttot = X.sum(0)
    sst = (X * X).sum(0) - ttot * ttot / X.shape[0]
    ssb = (T * T / P.sum(0)[:, None]).sum(0) - ttot * ttot / X.shape[0]
    e = np.where(sst > 1e-12, ssb / np.maximum(sst, 1e-30), 0.0)
    return np.clip(e, 0.0, 1.0)


def centred_centroids(X, labels):
    C = np.zeros((len(set(labels)), X.shape[1]), dtype=np.float64)
    labs = sorted(set(labels))
    for j, c in enumerate(labs):
        m = labels == c
        C[j] = X[m].mean(0)
    return C - C.mean(0, keepdims=True)


def paired_cos(Xa, Xb, la, lb):
    Ca = centred_centroids(Xa, la)
    Cb = centred_centroids(Xb, lb)
    va, vb = Ca.ravel(), Cb.ravel()
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))


def m2_roster(H_NN, rows, n_perm):
    """M2a: roster (top-128 colour eta^2) from combined arm ONLY; paired centroid
    cosine across arms. M2b: per-neuron eta^2 rank correlation across arms."""
    rng = np.random.default_rng(SEED + 1)
    ia, ib = arm_idx(rows, 'color'), arm_idx(rows, 'combined')
    labA = np.array([rows[i]['color'] for i in ia])
    labB = np.array([rows[i]['color'] for i in ib])
    out = {}
    for b in BLOCK_SET:
        A = H_NN[f'NN_L{b}']
        eB = arm_eta2(A[ib].astype(np.float64), labB)
        roster = np.argsort(eB)[::-1][:TOP128]
        Xa = A[ia][:, roster].astype(np.float64)
        Xb = A[ib][:, roster].astype(np.float64)
        Xa = Xa - Xa.mean(0, keepdims=True)
        Xb = Xb - Xb.mean(0, keepdims=True)
        real = paired_cos(Xa, Xb, labA, labB)
        null = []
        for _ in range(n_perm):
            null.append(paired_cos(Xa, Xb, rng.permutation(labA), rng.permutation(labB)))
        null = np.array(null)
        eA = arm_eta2(A[ia].astype(np.float32), labA)
        ra = np.argsort(np.argsort(eA)).astype(np.float64)
        rb = np.argsort(np.argsort(eB)).astype(np.float64)
        sp = float(np.corrcoef(ra, rb)[0, 1])
        spn = np.array([float(np.corrcoef(ra, rng.permutation(rb))[0, 1])
                        for _ in range(n_perm)])
        out[b] = dict(m2a=dict(real=round(real, 6), null_mean=round(float(null.mean()), 6),
                               null_sd=round(float(null.std() + 1e-12), 6),
                               adj=round((real - null.mean()) / (null.std() + 1e-12), 2)),
                      m2b=dict(real=round(sp, 6), null_mean=round(float(spn.mean()), 6),
                               null_sd=round(float(spn.std() + 1e-12), 6),
                               adj=round((sp - spn.mean()) / (spn.std() + 1e-12), 2)))
        print(f'M2 block {b}: m2a rho={real:.4f} adj={out[b]["m2a"]["adj"]} | '
              f'm2b rho={sp:.4f} adj={out[b]["m2b"]["adj"]}', flush=True)
    return out


def gate_m2(m2):
    a = [v['m2a']['adj'] for v in m2.values()]
    b = [v['m2b']['adj'] for v in m2.values()]
    return max(a) >= GATE, max(b) >= GATE


# ---------- M3: neuron set -> colour subspace counterpart ----------

def colour_config_Q(rows, b):
    """Colour config subspace Q (4096 x R_COLOR) from archived P3i npz at H_L{b+1}:
    arm-centred colour centroids of both main arms stacked, top-r right sing. vecs."""
    z = np.load(P3I_NPZ)
    X = z[f'H_L{b + 1}']
    z.close()
    ia, ib = arm_idx(rows, 'color'), arm_idx(rows, 'combined')
    conf = []
    for idx in (ia, ib):
        Xc = X[idx].astype(np.float64)
        Xc = Xc - Xc.mean(0, keepdims=True)
        lab = np.array([rows[i]['color'] for i in idx])
        C = centred_centroids(Xc, lab)
        conf.append(C)
    Cc = np.vstack(conf)                            # 22 x 4096
    _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
    return Vt[:R_COLOR].T.astype(np.float32)        # 4096 x 10 orthonormal cols


def m3_counterpart(H_NN, rows, n_perm):
    """Per block: top-K pooled eta^2 colour neurons -> W_down[:, K] column space V;
    f = ||Q^T V||^2_F / R. Null: random K-neuron sets, same W. GPU."""
    import torch
    from kv_bf_glm9 import Engine
    t = torch
    rng = np.random.default_rng(SEED + 2)
    n = len(rows)
    oh_c = onehot([r['color'] for r in rows]).T.copy()   # 11 x 264
    sel = {}
    for b in BLOCK_SET:
        A = H_NN[f'NN_L{b}']
        ttot, sst = block_sst(A, n)
        T = oh_c @ A
        ssb = (T * T / oh_c.sum(1)[:, None]).sum(0) - ttot * ttot / n
        e = np.clip(np.where(sst > 1e-12, ssb / np.maximum(sst, 1e-30), 0.0), 0, 1)
        sel[b] = np.argsort(-e)[:TOPK3].copy()   # contiguous for torch conversion
    model = Engine()
    out = {}
    try:
        for b in BLOCK_SET:
            Q = t.tensor(colour_config_Q(rows, b), device='cuda')
            with model.block(b) as layer:
                W = layer.mlp.down_proj.weight.detach().float()   # 4096 x 13696
                idx = t.tensor(sel[b], device='cuda')
                V = t.linalg.svd(W[:, idx], full_matrices=False).U
                fr = float((Q.T @ V).norm() ** 2 / R_COLOR)
                fn = []
                for _ in range(n_perm):
                    j = rng.choice(13696, TOPK3, replace=False)
                    Vn = t.linalg.svd(W[:, t.tensor(j, device='cuda')],
                                      full_matrices=False).U
                    fn.append(float((Q.T @ Vn).norm() ** 2 / R_COLOR))
                fn = np.array(fn)
                out[b] = dict(real=round(fr, 6), null_mean=round(float(fn.mean()), 6),
                              null_sd=round(float(fn.std() + 1e-12), 6),
                              adj=round((fr - fn.mean()) / (fn.std() + 1e-12), 2))
                print(f'M3 block {b}: f={fr:.4f} null={fn.mean():.4f} '
                      f'adj={out[b]["adj"]}', flush=True)
        return out
    finally:
        model.close()
        gc.collect()


def gate_m3(m3):
    return sum(1 for v in m3.values() if v['adj'] >= GATE)


# ---------- verdict ----------

def verdict_from(m1p, m2a_p, m3p2):
    if m1p and m2a_p and m3p2:
        return 'NEURON-BACKBONE-LOCKED'
    if m1p and m2a_p:
        return 'NEURON-BACKBONE-CONSERVED'
    if not m1p:
        return 'NEURON-DIFFUSE'
    return 'MIXED'


def report(vname, m1p, pass_layers, m2a_p, m2b_p, m3_blocks, ident, m1, m2, m3, smoke):
    if vname == 'NEURON-BACKBONE-LOCKED':
        msg = ('NEURON-BACKBONE-LOCKED（E1）：MLP 神经元骨干存在（存储带 eta² 过门）、'
               '跨 ask 守恒，且 top-K 神经元 W_down 读出子空间与色构型子空间对齐——'
               '神经元集构成色子空间的参数级对应物，局部化编码成分实存。')
    elif vname == 'NEURON-BACKBONE-CONSERVED':
        msg = ('NEURON-BACKBONE-CONSERVED（E1）：神经元骨干存在且跨 ask 守恒，但读出子空间'
               '与色构型子空间对齐不显著——骨干只是色子空间的局部投影，分布式成分主导'
               '（对接「编码双重分布式」预言）。')
    elif vname == 'NEURON-DIFFUSE':
        msg = ('NEURON-DIFFUSE（E1）：全部普查块无一过 eta² 门——属性编码在神经元级'
               '高度分布式，神经元级承载通道假设削弱，检索通道转向注意力面（P5c）。')
    else:
        msg = ('MIXED（D16）：门结果部分成立，如实并列各判定量。')
    return dict(verdict=vname, e_class='E1', msg=msg, smoke=smoke,
                phase=3859, prereg='COLOUR_P5A_GLM9_NEURON_CENSUS_PREREG_v1.1.md',
                identity=dict(max_abs_diff=ident[0], worst_key=ident[1], gate=IDENT_GATE),
                gates=dict(m1_pass=bool(m1p), m1_pass_layers=pass_layers,
                           m2a_pass=bool(m2a_p), m2b_pass=bool(m2b_p),
                           m3_blocks_pass=int(m3_blocks)),
                m1=m1, m2=m2, m3=m3)


# ---------- selftest ----------

def identity_check_pair(a, b):
    return float(np.abs(a - b).max())


def selftest():
    rng = np.random.default_rng(SEED)
    # 1) eta^2 identity (hand example)
    A = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]], dtype=np.float32)
    P = onehot([0, 0, 1, 1]).T.copy()
    ttot, sst = block_sst(A, 4)
    e = eta2_full(A, [P], sst, ttot, 4)[0]
    assert np.allclose(e, [0.8, 0.8], atol=1e-6), e
    print('SELFTEST-1 eta2 identity ok', flush=True)
    # 2) planted scenario: real >> null; flat control within null
    n_rows, n_neuro = 66, 40
    lab = np.repeat(np.arange(11), 6)
    A = rng.normal(0, 1, (n_rows, n_neuro)).astype(np.float32)
    A[:, :5] += lab[:, None] * np.array([3., -2., 1., .5, -1.5])
    ttot, sst = block_sst(A, n_rows)
    e_real = eta2_full(A, [onehot(list(lab)).T.copy()], sst, ttot, n_rows)[0]
    assert e_real[:5].min() > 0.5, e_real[:8]
    A0 = rng.normal(0, 1, (n_rows, n_neuro)).astype(np.float32)
    tt0, st0 = block_sst(A0, n_rows)
    e0 = eta2_full(A0, [onehot(list(lab)).T.copy()], st0, tt0, n_rows)[0]
    r2 = np.random.default_rng(SEED + 9)
    null0 = []
    for _ in range(30):
        lp = r2.permutation(lab)
        e2 = eta2_full(A0, [onehot(list(lp)).T.copy()], st0, tt0, n_rows)[0]
        null0.append(top64_mean(e2))
    null0 = np.array(null0)
    adj0 = (top64_mean(e0) - null0.mean()) / (null0.std() + 1e-12)
    assert abs(adj0) < 3, adj0
    adj1 = (top64_mean(e_real) - null0.mean()) / (null0.std() + 1e-12)
    assert adj1 > 5, adj1
    print(f'SELFTEST-2 planted/flat ok (adj planted={adj1:.1f}, flat={adj0:.2f})', flush=True)
    # 3) W_down readout projection identity (small random weights, CPU)
    d, K, r = 32, 8, 3
    W = rng.normal(0, 1, (d, K))
    U = np.linalg.svd(W, full_matrices=False)[0]
    Qr = np.linalg.qr(rng.normal(0, 1, (d, r)))[0].astype(np.float32)
    f_matrix = float(np.trace(U.T @ Qr @ Qr.T @ U))
    f_sum = float(sum(np.linalg.norm(U @ (U.T @ Qr[:, j])) ** 2 for j in range(r)))
    f_mean = float(np.mean([np.linalg.norm(U @ (U.T @ Qr[:, j])) ** 2 for j in range(r)]))
    assert abs(f_matrix - f_sum) < 1e-8, (f_matrix, f_sum)
    assert abs(f_matrix / r - f_mean) < 1e-8
    assert abs(f_matrix - float(np.linalg.norm(Qr.T @ U) ** 2)) < 1e-8
    print(f'SELFTEST-3 readout projection identity ok (f={f_matrix:.4f})', flush=True)
    # 4) material identity vs P3i meta
    rows, _ = material_rows()
    assert len(rows) == 264
    print('SELFTEST-4 material identity vs P3i meta ok (264 rows)', flush=True)
    # 5) identity gate path
    a = np.zeros((2, 2), np.float32); b = a.copy(); b[0, 0] = 0.5
    assert identity_check_pair(a, b) == 0.5
    assert identity_check_pair(a, a) == 0.0
    print('SELFTEST-5 identity gate path ok', flush=True)
    # 6) verdict branches
    for m1, m2a, m3, want in [(True, True, True, 'NEURON-BACKBONE-LOCKED'),
                              (True, True, False, 'NEURON-BACKBONE-CONSERVED'),
                              (False, False, False, 'NEURON-DIFFUSE'),
                              (True, False, True, 'MIXED')]:
        assert verdict_from(m1, m2a, m3) == want
    assert isinstance(report('MIXED', True, [], False, False, 0, (0.0, 'H_L1'),
                             {}, {}, {}, True), dict)
    print('SELFTEST-6 verdict branches ok', flush=True)
    print('P5A-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def smoke_rows_idx(rows):
    keep = {r['item_id'] for i, r in enumerate(rows) if (i // 4) % 3 == 0}
    return [i for i, r in enumerate(rows) if r['item_id'] in keep]


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, _ = material_rows()
    idx = None
    if smoke:
        idx = smoke_rows_idx(rows)
        rows = [rows[i] for i in idx]
        print(f'SMOKE: {len(rows)} rows, capture blocks {sorted(BLOCK_SET)}', flush=True)
    H, H_NN = capture(rows, smoke=smoke)
    ident = identity_gate(H, row_idx=idx)
    print(f'IDENTITY: max|dH|={ident[0]:.3e} at {ident[1]} (gate {IDENT_GATE})', flush=True)
    assert ident[0] < IDENT_GATE, f'identity gate FAILED: {ident}'
    n_perm = N_PERM_SMOKE if smoke else N_PERM
    print('--- M1 census ---', flush=True)
    m1 = census(H_NN, rows, n_perm)
    m1p, pass_layers = gate_m1(m1)
    print('--- M2 roster conservation ---', flush=True)
    m2 = m2_roster(H_NN, rows, n_perm)
    m2a_p, m2b_p = gate_m2(m2)
    print('--- M3 counterpart ---', flush=True)
    m3 = m3_counterpart(H_NN, rows, n_perm)
    m3_blocks = gate_m3(m3)
    vname = verdict_from(m1p, m2a_p, m3_blocks >= 2)
    body = report(vname, m1p, pass_layers, m2a_p, m2b_p, m3_blocks, ident, m1, m2, m3, smoke)
    tag = 'smoke_' if smoke else ''
    (OUT / f'{tag}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    if not smoke:
        np.savez_compressed(OUT / 'nn_capture.npz', **H_NN)
    print(f'VERDICT: {vname}', flush=True)
    print(f'M1 color adj profile: '
          f'{[(b, m1["color"][b].get("adj")) for b in sorted(m1["color"])]}', flush=True)
    print(f'GATES: m1={m1p} layers={pass_layers} m2a={m2a_p} m2b={m2b_p} '
          f'm3_blocks={m3_blocks}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
