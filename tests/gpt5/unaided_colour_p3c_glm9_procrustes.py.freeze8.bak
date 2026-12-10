# -*- coding: utf-8 -*-
"""P3c (Phase 3840): GLM-9B arm-locked geometry Procrustes rotation test.

Tests whether P3b's cross-arm transfer collapse (0.125) is explained by a
rotation between the two arms' taught-colour centroid coordinate systems.
Forward reuses P3b pipeline; this round archives raw activations to npz.
Prereg: COLOUR_P3C_GLM9_PROCRUSTES_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5'), str(REPO)]

from c022_bounded_bf16_reader import bounded_engine  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from shared.dist_protocol.mechanism_trace import GpuLease  # noqa: E402

COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
ARCHIVE = REPO / 'tests/gpt5/result/unaided_colour_c21_glm9_zhconflict_v1'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes'
ARMS = ('base', 'conflict-ask-en')
EPS = 1.5625e-07
WIDTH = 192
BATCH = 12
SMOKE_N = 12
MID_LAYER = 20
N_BLOCKS = 40
N_PERM = 200
N_PERM_SMOKE = 10
SEED = 2026120902
ORTHO_TOL = 1e-8


def load_material():
    qs = [json.loads(l) for l in open(ARCHIVE / 'questions.jsonl', encoding='utf-8')]
    cr = {x['case_id']: x for x in (json.loads(l) for l in open(ARCHIVE / 'case_results.jsonl', encoding='utf-8'))}
    proto = json.load(open(ARCHIVE / 'protocol.json', encoding='utf-8'))
    choices = proto['analysis']['selection']['choices']
    assert len(choices) == 22, len(choices)
    rows = []
    for q in qs:
        if q['group'] not in ARMS:
            continue
        c = cr[q['case_id']]
        assert c['group'] == q['group']
        rows.append(dict(q, arm=q['group'], taught=c['taught'], anchor_winner=c['winner']))
    assert len(rows) == 256, len(rows)
    return rows, choices


def forward_two_layers(model, rows):
    """Same as P3b: right-padded causal forward; emission-site hidden at MID_LAYER
    and last block (pre-final-norm). Returns (H_mid, H_last, order) fp32 cpu."""
    t = model.t
    Hm, Hl, order = [], [], []
    for st in range(0, len(rows), BATCH):
        chunk = rows[st:st + BATCH]
        n = len(chunk)
        padded = chunk + [chunk[-1]] * (BATCH - n)
        ids = t.full((BATCH, WIDTH), model.tok.pad_token_id, dtype=t.long, device='cuda')
        vb = t.zeros((BATCH, WIDTH), dtype=t.bool, device='cuda')
        for i, q in enumerate(padded):
            m = len(q['input_ids'])
            ids[i, -m:] = t.tensor(q['input_ids'], device='cuda')
            vb[i, -m:] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        mask = vb[:, None, None, :] & t.ones(WIDTH, WIDTH, dtype=t.bool, device='cuda').tril()
        x0 = model.decoder.embed_tokens(ids)
        ang = model.rope(x0.cuda(), pos)
        xb = x0.cuda()
        for b in range(N_BLOCKS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                xb = p + layer.mlp.down_proj(hh)
            if b == MID_LAYER:
                Hm.append(xb[:n, -1].float().cpu().numpy())
        Hl.append(xb[:n, -1].float().cpu().numpy())
        order += [c['case_id'] for c in chunk]
        print(f'packet {st // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} done', flush=True)
    return np.concatenate(Hm, 0), np.concatenate(Hl, 0), order


def rmsnorm_gpu(model, h, gamma_w):
    t = model.t
    xh = h * t.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return model.model.lm_head(xh * gamma_w).float()


def gamma_semantics_probe(model):
    t = model.t
    g = t.as_tensor(t.zeros(8, 4096, device='cuda').normal_().float() * 2 + 4, device='cuda').to(t.bfloat16)
    out_mod = model.decoder.norm(g).float()
    w = model.decoder.norm.weight
    out_w = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * w).float()
    out_1pw = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)).float()
    mis_w = float((out_mod - out_w).abs().max())
    mis_1pw = float((out_mod - out_1pw).abs().max())
    assert mis_w < 0.1 and mis_w < mis_1pw / 10, (mis_w, mis_1pw)
    return ('w', mis_w) if mis_w <= mis_1pw else ('1+w', mis_1pw)


def winner_cols(lg, choices):
    S = np.stack([np.logaddexp.reduce(lg[:, ids], axis=-1) for ids in choices], axis=-1)
    return S.argmax(-1), S


# ---------- Procrustes machinery (CPU fp64) ----------

def centroids(X, y, classes):
    """X (n,d), y labels; returns (k,d) row-form centroid matrix in `classes` order.
    Means computed in float64 regardless of input dtype (projection-consistency gate)."""
    d = X.shape[1]
    C = np.zeros((len(classes), d), dtype=np.float64)
    for j, c in enumerate(classes):
        m = y == c
        assert m.sum() > 0, c
        C[j] = X[m].astype(np.float64).mean(axis=0)
    return C


def procrustes_R(A, B, allow_reflect=False):
    """Orthogonal R (d,d) minimising ||A R - B||_F (fp64); A, B (k,d) row-form."""
    M = A.T @ B                      # (d,d)
    U, _, Vt = np.linalg.svd(M)
    if not allow_reflect:
        D = np.ones(len(U))
        if np.linalg.det(U @ Vt) < 0:
            D[-1] = -1.0
        return U @ np.diag(D) @ Vt
    return U @ Vt


def ortho_err(R):
    return float(np.abs(R @ R.T - np.eye(R.shape[0])).max())


def nn_centroid_acc(X, y, C, classes):
    """Nearest-centroid classification acc; X (n,d), C (k,d) already aligned."""
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=-1)  # (n,k)
    pred = [classes[j] for j in d2.argmin(axis=1)]
    return float(np.mean([p == t for p, t in zip(pred, y)])), pred


def loo_aligned_acc(Xa, ya, Cb, classes, row_perm=None):
    """LOO aligned NN acc: for each sample i, align the leave-i-out train
    centroid configuration to Cb, then NN of x_i against Cb. Removes the
    self-inclusion bias (x_i is a member of its own class centroid).
    row_perm: optional fixed row-permutation applied to the train configuration
    before alignment (correspondence-breaking control)."""
    k = len(classes)
    rng_rp = np.random.default_rng(seed_rowperm if row_perm == 'random' else 0)
    ok = 0
    for i in range(len(ya)):
        m = np.ones(len(ya), dtype=bool); m[i] = False
        Ci = centroids(Xa[m], ya[m], classes)
        Rp = (rng_rp.permutation(k) if row_perm == 'random' else row_perm) if row_perm is not None else None
        if Rp is not None:
            Ci = Ci[Rp]
        R = procrustes_R(Ci, Cb)
        d2 = ((Xa[i][None, :] @ R - Cb) ** 2).sum(axis=-1)
        ok += int(classes[int(d2.argmin())] == ya[i])
    return ok / len(ya)


seed_rowperm = 777


def perm_null(Xa, ya, Xb, yb, classes, n_perm, seed):
    """Zero distributions for both endpoints.
    (a) rms_null: permute TEST labels -> test centroid configuration reshaped;
        RMS of aligned centroid configurations. Shared shape <=> real RMS small.
    (b) shuf_null: fixed correspondence-breaking control — LOO alignment with
        randomly row-shuffled train configuration; acc vs true train labels.
        Genuine rotation-based transfer beats this; correspondence artefact does not."""
    rng = np.random.default_rng(seed)
    Ca = centroids(Xa, ya, classes)
    k = len(classes)
    rms = []
    for _ in range(n_perm):
        yp = rng.permutation(yb)
        Cb = centroids(Xb, yp, classes)
        R = procrustes_R(Ca, Cb)
        rms.append(float(np.linalg.norm(Ca @ R - Cb) / np.sqrt(k)))
    shuf = []
    for _ in range(n_perm):
        shuf.append(loo_aligned_acc(Xa, ya, centroids(Xb, yb, classes), classes, row_perm='random'))
    return dict(rms=dict(p95=round(float(np.percentile(rms, 95)), 4),
                         mean=round(float(np.mean(rms)), 4), n_perm=n_perm),
                shuf=dict(p95=round(float(np.percentile(shuf, 95)), 4),
                          mean=round(float(np.mean(shuf)), 4), n_perm=n_perm))


def run_align_test(Xa, ya, Xb, yb, classes, n_perm, seed):
    """Full cross-arm pipeline for one direction and one layer (LOO primary).
    All computations run inside the joint centroid subspace (dim <= 2k): the
    4096-dim complement is context noise common to both arms' samples, and the
    4096-dim Procrustes problem is underdetermined there (11 anchors, 4096^2
    free params) — projecting removes both the cost and the ambiguity."""
    Ca = centroids(Xa, ya, classes)
    Cb = centroids(Xb, yb, classes)
    # joint centroid subspace basis: rows of [Ca;Cb] live in R^d; svd's Vt rows
    # give an orthonormal basis of that row space (dim <= 2k)
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca, Cb], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    assert r <= 2 * len(classes), r
    P = Vt[:r]                                         # (r, d) orthonormal rows
    assert ortho_err(P) < 1e-6, 'basis not orthonormal'
    Xa_p = Xa @ P.T                                    # (n, r)
    Xb_p = Xb @ P.T
    Ca_p, Cb_p = Ca @ P.T, Cb @ P.T
    assert np.abs(Ca_p - centroids(Xa_p, ya, classes)).max() < 1e-6, 'projection must preserve centroids'
    dd = [float(np.linalg.norm(Ca_p[i] - Ca_p[j])) for i in range(len(classes)) for j in range(i)]
    R_full = procrustes_R(Ca_p, Cb_p)
    tech = dict(min_centroid_gap=round(min(dd), 6), ortho_err=round(ortho_err(R_full), 12), subspace_dim=r)
    # full-centroid acc (profile only: carries self-inclusion bias)
    full_a, _ = nn_centroid_acc(Xa_p @ R_full, ya, Cb_p, classes)
    pre_a, _ = nn_centroid_acc(Xa_p, ya, Cb_p, classes)       # unaligned a->b
    loo_a = loo_aligned_acc(Xa_p, ya, Cb_p, classes)          # PRIMARY a->b
    pre_b, _ = nn_centroid_acc(Xb_p, yb, Ca_p, classes)
    Rr = procrustes_R(Cb_p, Ca_p)
    full_b, _ = nn_centroid_acc(Xb_p @ Rr, yb, Ca_p, classes)
    loo_b = loo_aligned_acc(Xb_p, yb, Ca_p, classes)          # PRIMARY b->a
    # sanity: random-orthogonal corruption then realignment to OWN original
    # configuration must restore the *same* NN results as the unrotated data
    # (rigidity check; the gate is rotation-invariance, not absolute acc —
    # absolute NN acc has its own classification ceiling on noisy samples)
    rng = np.random.default_rng(seed + 9)
    Q = np.linalg.qr(rng.normal(size=(r, r)))[0]
    Xaq = Xa_p @ Q
    Cq = centroids(Xaq, ya, classes)
    Rq = procrustes_R(Cq, Ca_p)
    san, _ = nn_centroid_acc(Xaq @ Rq, ya, Ca_p, classes)
    san_base, _ = nn_centroid_acc(Xa_p, ya, Ca_p, classes)
    # split-half same-arm baseline (stratified odd/even within each class)
    seen = {}
    idx1, idx2 = [], []
    for i, lab in enumerate(ya):
        c = seen.get(lab, 0)
        seen[lab] = c + 1
        (idx1 if c % 2 == 0 else idx2).append(i)
    idx1, idx2 = np.array(idx1), np.array(idx2)
    C1 = centroids(Xa_p[idx1], ya[idx1], classes)
    C2 = centroids(Xa_p[idx2], ya[idx2], classes)
    Rs = procrustes_R(C1, C2)
    sh, _ = nn_centroid_acc(Xa_p[idx2] @ Rs, ya[idx2], C2, classes)
    sv = np.linalg.svd(Ca_p.T @ Cb_p, compute_uv=False)
    rms_real = float(np.linalg.norm(Ca_p @ R_full - Cb_p) / np.sqrt(len(classes)))
    nl = perm_null(Xa_p, ya, Xb_p, yb, classes, n_perm, seed)
    return dict(pre=dict(a2b=round(pre_a, 4), b2a=round(pre_b, 4)),
                full=dict(a2b=round(full_a, 4), b2a=round(full_b, 4)),
                loo=dict(a2b=round(loo_a, 4), b2a=round(loo_b, 4)),
                null=nl,
                rms_real=round(rms_real, 4),
                sanity_randrot=round(san, 4), sanity_base=round(san_base, 4),
                split_half=round(sh, 4),
                sigma=sv.round(4).tolist(), tech=tech)


def verdict_from(rms_real, rms_null, loo, shuf_null):
    """Two endpoints: (A) configuration shape — rms_real below permutation p95;
    (B) sample-level readout — LOO aligned acc above row-shuffled-control p95."""
    shape_ok = rms_real < rms_null['p95']
    readout_ok = loo['a2b'] > shuf_null['p95'] or loo['b2a'] > shuf_null['p95']
    if not shape_ok and not readout_ok:
        return 'NOT-ROTATION'
    if shape_ok and readout_ok and (loo['a2b'] >= 0.60 or loo['b2a'] >= 0.60):
        return 'ROTATION-ACCOUNTS'
    if shape_ok and readout_ok:
        return 'ROTATION-PARTIAL'
    return 'MIXED'


def report(vname):
    if vname == 'NOT-ROTATION':
        return ('NOT-ROTATION（E1）：质心构型对齐残差不超置换 p95、LOO 对齐读出不超行打乱对照——两臂几何'
                '无共享形状、不可同构对齐，迁移崩=内容重编码；arm-locked 强形式：被动印记随上下文格式重写。')
    if vname == 'ROTATION-ACCOUNTS':
        return ('ROTATION-ACCOUNTS（E1）：构型对齐残差显著低于置换、LOO 读出超行打乱对照且 ≥0.60——'
                '迁移崩由坐标系旋转主导解释，P3b arm-locked 的几何解释成立。')
    if vname == 'ROTATION-PARTIAL':
        return ('ROTATION-PARTIAL（E1）：构型相似与读出恢复均显著但 LOO acc<0.60——旋转解释部分迁移崩，'
                '余为内容重编码，两机制并存。')
    return 'MIXED（D16）：构型与读出证据不一致，剖面如实并列。'


def selftest():
    rows, choices = load_material()
    assert len(rows) == 256
    arms = {a: sum(1 for r in rows if r['arm'] == a) for a in ARMS}
    assert arms == {'base': 128, 'conflict-ask-en': 128}, arms
    print('SELFTEST-1 material 256 ok:', arms)
    rng = np.random.default_rng(11)
    d, k = 64, 11
    cents = rng.normal(0, 1, (k, d)) * 4
    # 1) shared structure + known rotation -> aligned NN recovers 1.0
    Xa = np.concatenate([cents[c] + rng.normal(0, .05, (10, d)) for c in range(k)])
    ya = np.repeat(np.arange(k), 10)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    Xb = np.concatenate([(cents[c] + rng.normal(0, .05, (10, d))) @ Q.T for c in range(k)])
    yb = np.repeat(np.arange(k), 10)
    res = run_align_test(Xa, ya, Xb, yb, list(range(k)), n_perm=10, seed=5)
    assert res['loo']['a2b'] >= 0.9, res['loo']
    assert res['rms_real'] < res['null']['rms']['p95'], (res['rms_real'], res['null'])
    assert res['sanity_randrot'] > 0.95, res['sanity_randrot']
    assert res['tech']['ortho_err'] < ORTHO_TOL, res['tech']
    print(f"SELFTEST-2 rotation recovery ok (loo={res['loo']['a2b']}, rms={res['rms_real']}, "
          f"rms_null_p95={res['null']['rms']['p95']}, sanity={res['sanity_randrot']})")
    # 2) independent structure (no rotation relation) -> no shape match, low readout
    Xc = rng.normal(0, 1, (110, d))
    Cb2 = rng.normal(0, 1, (k, d)) * 4
    Xd = np.concatenate([Cb2[c] + rng.normal(0, .05, (10, d)) for c in range(k)])  # unrelated centroids
    res2 = run_align_test(Xc, ya, Xd, yb, list(range(k)), n_perm=10, seed=6)
    assert res2['loo']['a2b'] <= 0.3, res2['loo']
    print(f"SELFTEST-3 unrelated structure ok (loo={res2['loo']['a2b']}, rms={res2['rms_real']})")
    # 3) nulls sane on pure noise (no shared structure either side)
    Xtr = rng.normal(0, 1, (66, d))
    ytr = np.repeat(np.arange(k), 6)
    Xte = rng.normal(0, 1, (66, d))
    yte = np.repeat(np.arange(k), 6)
    nl = perm_null(Xtr, ytr, Xte, yte, list(range(k)), n_perm=10, seed=7)
    r3 = run_align_test(Xtr, ytr, Xte, yte, list(range(k)), n_perm=10, seed=8)
    assert nl['shuf']['mean'] < 0.3, nl
    assert not (r3['rms_real'] < nl['rms']['p95'] and r3['loo']['a2b'] > nl['shuf']['p95']), \
        'noise must not pass both endpoints'
    print(f"SELFTEST-4 nulls ok (shuf_mean={nl['shuf']['mean']}, loo={r3['loo']['a2b']}, rms={r3['rms_real']})")
    # 4) verdict branches
    for args in [(.9, {'p95': 2.0}, {'a2b': .1, 'b2a': .1}, {'p95': .5}),          # NOT-ROTATION
                 (.1, {'p95': .5}, {'a2b': .7, 'b2a': .1}, {'p95': .3}),           # ROTATION-ACCOUNTS
                 (.1, {'p95': .5}, {'a2b': .3, 'b2a': .1}, {'p95': .1}),           # ROTATION-PARTIAL
                 (.9, {'p95': .5}, {'a2b': .7, 'b2a': .1}, {'p95': .3})]:          # MIXED (shape fails)
        assert isinstance(report(verdict_from(*args)), str)
    print('SELFTEST-5 verdict branches ok')
    print('P3C-SELFTEST-OK')


def run(model, rows, choices, smoke=False):
    t = model.t
    tech = {}
    sem, mis_sem = gamma_semantics_probe(model)
    tech['gamma_semantics'] = sem
    tech['gamma_semantics_mis'] = mis_sem
    gamma0_eff = model.decoder.norm.weight if sem == 'w' else 1 + model.decoder.norm.weight
    nperm = N_PERM_SMOKE if smoke else N_PERM
    sub_by_arm, H_by_arm, Hm_by_arm = {}, {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        if smoke:
            sub = sub[:SMOKE_N]
        sub_by_arm[arm] = sub
        Hm, H, order = forward_two_layers(model, sub)
        assert order == [r['case_id'] for r in sub]
        H_by_arm[arm] = H
        Hm_by_arm[arm] = Hm
    h0 = t.as_tensor(H_by_arm['base'][:4], device='cuda').to(t.bfloat16)
    tech['rmsnorm_identity_mis'] = float((model.logits(h0).float() - rmsnorm_gpu(model, h0, gamma0_eff)).abs().max())
    assert tech['rmsnorm_identity_mis'] < 0.15, tech['rmsnorm_identity_mis']
    anch_bad = 0
    bc_by_arm, wc_by_arm = {}, {}
    for arm in ARMS:
        sub = sub_by_arm[arm]
        lg = rmsnorm_gpu(model, t.as_tensor(H_by_arm[arm], device='cuda').to(t.bfloat16),
                         gamma0_eff).cpu().numpy()
        wc, _ = winner_cols(lg, choices)
        wc_by_arm[arm] = wc
        bc_by_arm[arm] = np.array([1.0 if (w < 11 and COLORS[w] == r['taught']) or
                                          (w >= 11 and COLORS[w - 11] == r['taught']) else 0.0
                                   for r, w in zip(sub, wc)])
        for r, w in zip(sub, wc):
            if r['anchor_winner'] != ('en:' + COLORS[w] if w < 11 else 'zh:' + COLORS[w - 11]):
                anch_bad += 1
    tech['anchor_mismatch'] = anch_bad
    if not smoke:
        assert anch_bad == 0, anch_bad
    classes = COLORS if not smoke else sorted({r['taught'] for a in ARMS for r in sub_by_arm[a]})
    res = {}
    for layer_name, store in (('L39', H_by_arm), ('L20', Hm_by_arm)):
        Xa, ya = store['base'], np.array([r['taught'] for r in sub_by_arm['base']])
        Xb, yb = store['conflict-ask-en'], np.array([r['taught'] for r in sub_by_arm['conflict-ask-en']])
        res[layer_name] = run_align_test(Xa, ya, Xb, yb, classes, nperm, SEED + (0 if layer_name == 'L39' else 1))
        assert res[layer_name]['tech']['ortho_err'] < ORTHO_TOL, res[layer_name]['tech']
        assert abs(res[layer_name]['sanity_randrot'] - res[layer_name]['sanity_base']) <= 0.02, \
            (layer_name, res[layer_name]['sanity_randrot'], res[layer_name]['sanity_base'])
    # archive raw activations (采一次多次分析)
    OUT.mkdir(parents=True, exist_ok=True)
    if not smoke:
        np.savez_compressed(OUT / 'activations.npz',
                            H_base_L39=H_by_arm['base'], H_conflict_L39=H_by_arm['conflict-ask-en'],
                            H_base_L20=Hm_by_arm['base'], H_conflict_L20=Hm_by_arm['conflict-ask-en'],
                            ta_base=np.array([r['taught'] for r in sub_by_arm['base']]),
                            ta_conflict=np.array([r['taught'] for r in sub_by_arm['conflict-ask-en']]),
                            bc_base=bc_by_arm['base'], bc_conflict=bc_by_arm['conflict-ask-en'],
                            wc_base=wc_by_arm['base'], wc_conflict=wc_by_arm['conflict-ask-en'],
                            case_base=np.array([r['case_id'] for r in sub_by_arm['base']]),
                            case_conflict=np.array([r['case_id'] for r in sub_by_arm['conflict-ask-en']]))
    # P3b consistency: report side-by-side (P3b used logistic transfer, P3c uses
    # NN centroids — different readout families, recorded as profile, no gate)
    if not smoke:
        p3b = json.load(open(REPO / 'tests/gpt5/result/unaided_colour_p3b_glm9_geoprobe/report.json', encoding='utf-8'))
        tech['p3b_transfer_logistic'] = {k: v['acc'] for k, v in p3b['detail']['transfers'].items()}
        tech['p3c_pre_nn'] = dict(res['L39']['pre'])
    return res, tech, smoke


def main(smoke=False):
    import torch as t
    rows, choices = load_material()
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(), t.inference_mode():
        model = bounded_engine(Engine)()
        try:
            res, tech, smoke = run(model, rows, choices, smoke=smoke)
        finally:
            model.close()
    # archive raw activations (need to redo here to keep npz writing inside lease scope)
    vname = verdict_from(res['L39']['rms_real'], res['L39']['null']['rms'], res['L39']['loo'], res['L39']['null']['shuf'])
    vmsg = report(vname)
    eclass = {'NOT-ROTATION': 'E1', 'ROTATION-ACCOUNTS': 'E1',
              'ROTATION-PARTIAL': 'E1', 'MIXED': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke,
               tech=tech, detail=res,
               prereg='COLOUR_P3C_GLM9_PROCRUSTES_PREREG_v1.md',
               p3b=dict(verdict='MIXED (D16)', arm_locked='within-arm 1.0/0.99, transfer 0.125/0.17'),
               next_step='若 NOT-ROTATION → 被动印记随格式重写；若 ROTATION-* → 坐标系旋转为主')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3C-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3c done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
