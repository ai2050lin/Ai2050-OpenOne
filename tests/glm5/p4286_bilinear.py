"""P4286 BILINEAR_OPERATOR_LEVEL — L4 + subspace calibration.

Reuses frozen P4285 neurons.npz (act_l39, w_neuron, order_l39) plus one
L39 block weight load (gate_up_proj / down_proj) for key-side and
subspace-tilt analysis. Mostly offline.

Stages: selftest | smoke | main
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4286_bilinear')
RES85 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4285_neuron_decomp')
os.makedirs(RES, exist_ok=True)

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

LAYERS = 39                    # L39 block index (0-based)
SEED = 4286
N_PERM_NULL = 2000
TOP64 = 64
RANK_K = (8, 16, 64, 256, 1024)
RANK_GATE = 0.60
KEY_GATE_N = 10
UNIFORM_REF = 1.5 / np.sqrt(13)
ANCHOR_TOL = 1e-6


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def save_lines():
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as fh:
        fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}\n')


# ------------------------------------------------------------------ axes
def class_axes():
    import p4246_hier_strip as M46
    import p4252_class_atlas_map as M52
    bundle = M46.load_bundle(M46.RES, 'glm', LAYERS)
    nodes, amap = M52.node_sets(bundle)
    D, _ = M52.angle_matrix(nodes, amap)
    cls_axis, _dom, _ec, _ed, _anc = M46.strip_axes(bundle)
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR pass dev={dev:.3e}')
    return cls_axis, sorted(cls_axis)


# ------------------------------------------------------------------ core
def orth_basis(mus):
    """Orthonormal basis Q (d, 13) of span(mus rows)."""
    _U, _S, Vt = np.linalg.svd(mus, full_matrices=False)
    return Vt[:mus.shape[0]].T


def subspace_stats(U, Q, mus_norm):
    """For row-directions U (n, d): s_i = ||Q^T u_i||, axis concentration
    c_i = max_c |u_i . mu_c| / s_i. Returns (s, c) arrays (n,)."""
    proj = U @ Q                       # (n, 13)
    s = np.linalg.norm(proj, axis=1)
    dots = np.abs(U @ mus_norm.T)      # (n, 13)
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.where(s > 1e-12, dots.max(1) / np.maximum(s, 1e-12), 0.0)
    return s, c


def rank_recon(w, ks=RANK_K):
    """Top-k share of sum|w|."""
    aw = np.abs(w)
    order = np.argsort(-aw)
    tot = aw.sum() + 1e-12
    return {k: float(aw[order[:k]].sum() / tot) for k in ks}


def svd_pr(D):
    """Participation ratio of singular spectrum."""
    s = np.linalg.svd(D, compute_uv=False)
    return float((s.sum() ** 2) / (s ** 2).sum()), s


def load_l39_dirs(engine, order_top):
    """Load L39 block once; return down columns (top neurons), gate rows,
    up rows, unit-normalized (numpy, cpu f32)."""
    t = engine.t
    with engine.block(LAYERS) as layer:
        Wd = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        Wgu = layer.mlp.gate_up_proj.weight.detach().float().cpu().numpy()
    inter = engine.inter
    Ud = Wd[:, order_top].T                    # (n_top, 4096)
    Ud = Ud / np.maximum(np.linalg.norm(Ud, axis=1, keepdims=True), 1e-12)
    Wg = Wgu[:inter]                           # (inter, 4096)
    Wu = Wgu[inter:]
    Wg = Wg / np.maximum(np.linalg.norm(Wg, axis=1, keepdims=True), 1e-12)
    Wu = Wu / np.maximum(np.linalg.norm(Wu, axis=1, keepdims=True), 1e-12)
    return Ud, Wg, Wu


def smoke():
    cls_axis, cls_names = class_axes()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    width, inter = m.width, m.inter
    order_top = np.arange(16)
    Ud, Wg, Wu = load_l39_dirs(m, order_top)
    del m
    import torch as _t
    _t.cuda.empty_cache()
    assert Ud.shape == (16, width)
    assert Wg.shape[0] == inter and Wu.shape[0] == inter
    assert np.isfinite(Ud).all() and np.isfinite(Wg).all()
    assert np.allclose(np.linalg.norm(Ud, axis=1), 1.0, atol=1e-5)
    log(f'smoke shapes OK Wg{Wg.shape} Ud{Ud.shape}')
    log('smoke PASS')


def main():
    t0 = time.time()
    import p4285_neuron_decomp as M85
    cls_axis, cls_names = class_axes()
    mus = np.stack([cls_axis[c] for c in cls_names]).astype(np.float64)
    mus_norm = mus / np.linalg.norm(mus, axis=1, keepdims=True)
    Q = orth_basis(mus_norm)                   # (4096, 13)

    d85 = np.load(os.path.join(RES85, 'neurons.npz'))
    w_neuron = d85['w_neuron']
    order_l39 = d85['order_l39']
    band = w_neuron.shape[0]
    w39 = w_neuron[band - 1]
    order = np.argsort(-np.abs(w39))
    top64 = order[:TOP64].astype(np.int64)
    top_big = order[:2048].astype(np.int64)    # for key-side rank check
    # order_l39 stored top-1024; need full order? recompute from w39 (same)
    assert np.array_equal(order[:1024], order_l39), 'order mismatch vs P4285'

    # A3 low-rank + SVD (offline)
    recon = rank_recon(w39)
    w_vec = w39
    g_rank = 'LOWRANK' if recon[TOP64] >= RANK_GATE else 'FULLRANK'

    # v1.1: full-act resample on GPU (P4285 act_l39 bug = last chunk only)
    M85.cls_axis_vecs = cls_axis
    pairs, _partners = M85.build_pairs()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    pairs, _nex = M85.token_filter(m, pairs)
    sents, mu_per_sent = [], []
    for p in pairs:
        sents += [p[4], p[5]]
        mu_per_sent += [cls_names.index(p[1])] * 2
    mu_gpu = m.t.stack([m.t.tensor(
        np.ascontiguousarray(cls_axis[cls_names[i]]), dtype=m.t.float32)
        for i in mu_per_sent]).cuda()
    cap = M85.capture_neurons(m, sents, mu_gpu, 'act_full',
                              band_lo=LAYERS, band_hi=LAYERS + 1,
                              keep_l39_act=True)
    act_l39 = cap['act_l39'].astype(np.float64)
    assert act_l39.shape[0] == len(sents), \
        f'act resample incomplete {act_l39.shape}'
    dev_cons = float(cap['cons_dev'].max())
    log(f'act resample {act_l39.shape} cons_dev={dev_cons:.2e}')

    D = act_l39[0::2] - act_l39[1::2]          # (n_pairs, inter)
    PR, spec = svd_pr(D)
    nk = D.shape[0]
    _U, S, Vt = np.linalg.svd(D, full_matrices=False)
    recon_D = {k: float(S[:k].sum() / (S.sum() + 1e-12))
               for k in (1, 4, 16, 64, min(nk, 128))}
    align_sv = np.abs(Vt[:16] @ (w_vec / (np.linalg.norm(w_vec) + 1e-12)))
    log(f'A3 recon={recon} PR={PR:.1f}/{nk}')

    # A4-recheck: ACT gating on full 184 pairs (replaces P4285 A4 record)
    g_act, act_rep = M85.act_gating(act_l39, order[:256], n_perm=2000,
                                    seed=4285, fdr=M85.ACT_FDR_MAX)
    log(f'A4-recheck ACT {g_act} sig={act_rep["n_sig_fdr"]}/'
        f'{act_rep["n_tested"]}')

    # A1/A2 need GPU block load
    order_key = np.union1d(top_big, top64)
    Ud, Wg, Wu = load_l39_dirs(m, order_key)
    del m
    import torch as _t
    _t.cuda.empty_cache()

    # nulls: random unit vectors (d=4096)
    rng = np.random.default_rng(SEED)
    R = rng.normal(size=(N_PERM_NULL, mus_norm.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    s_null, c_null = subspace_stats(R, Q, mus_norm)
    s_q999 = float(np.quantile(s_null, 0.999))
    log(f'A1 null s q999={s_q999:.4f} mean={s_null.mean():.4f} '
        f'(sqrt(13/4096)={np.sqrt(13 / 4096):.4f})')

    # value/down side: top-64 write neurons
    idx_of = {ni: i for i, ni in enumerate(order_key)}
    rows64 = Ud[[idx_of[int(x)] for x in top64]]
    s64, c64 = subspace_stats(rows64, Q, mus_norm)
    g_sub = ('SUBSPACE_TILTED' if float(np.median(s64)) > s_q999
             else 'SUBSPACE_TRIVIAL')
    g_axis = ('AXIS_SPECIFIC' if float(np.median(c64)) > UNIFORM_REF
              else 'AXIS_UNIFORM')
    log(f'A1 top64 s median={np.median(s64):.4f} (null q999 {s_q999:.4f}) '
        f'-> {g_sub}; c median={np.median(c64):.3f} '
        f'(ref {UNIFORM_REF:.3f}) -> {g_axis}')

    # A2 key side: gate & up rows, calibrated z
    # calibrated null: random vectors' |cos| normalized by own subspace share
    dots_null = np.abs(R @ mus_norm.T)          # (2000, 13)
    cal_null = (dots_null / np.maximum(s_null[:, None], 1e-12)).ravel()
    cal_q999 = float(np.quantile(cal_null, 0.999))
    key_rep = {}
    key_hits = 0
    for name, W in (('gate', Wg), ('up', Wu)):
        dots = np.abs(W @ mus_norm.T)           # (inter, 13)
        s_all, _ = subspace_stats(W, Q, mus_norm)
        cal = dots / np.maximum(s_all[:, None], 1e-12)
        nz = (cal.max(1) > cal_q999).sum()
        key_hits += int(nz)
        # top rows among the top-2048 write neurons' gate/up counterparts
        sel = cal[order_key].max(1)
        key_rep[name] = dict(n_cal_hit=int(nz), cal_q999=cal_q999,
                             sel_max=float(sel.max()),
                             sel_median=float(np.median(sel)),
                             raw_max=float(dots.max()))
        log(f'A2 key {name}: cal_hit={nz}/{W.shape[0]} '
            f'(q999={cal_q999:.2f}) sel(top2048) max={sel.max():.2f}')
    g_key = 'KEY_HIT' if key_hits >= KEY_GATE_N else 'KEY_MISS'

    verdict = f'BILINEAR_{g_sub}_{g_axis}_{g_key}_{g_rank}'
    rep = dict(verdict=verdict, recon=recon, PR=PR, recon_D=recon_D,
               align_sv_top16=[float(x) for x in align_sv],
               s_null_q999=s_q999, s64=[float(x) for x in s64],
               c64=[float(x) for x in c64],
               s64_median=float(np.median(s64)),
               c64_median=float(np.median(c64)),
               uniform_ref=float(UNIFORM_REF),
               key=key_rep, key_hits_total=key_hits,
               act_recheck=dict(g_act=g_act, **act_rep),
               g_sub=g_sub, g_axis=g_axis, g_key=g_key, g_rank=g_rank,
               meta=dict(phase='p4286', version='v1.1', seed=SEED,
                         n_pairs=int(act_l39.shape[0] // 2),
                         cons_dev_resample=dev_cons,
                         elapsed=time.time() - t0))
    np.savez_compressed(os.path.join(RES, 'bilinear.npz'),
                        spec=spec, s64=s64, c64=c64, s_null=s_null,
                        act_l39_full=act_l39.astype(np.float32))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'VERDICT {verdict} elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(1)
    d, k = 64, 4

    # st1 orth basis identity
    mus = rng.normal(size=(k, d))
    Q = orth_basis(mus)
    assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-10)
    proj = mus @ Q
    assert np.allclose(proj @ Q.T, mus, atol=1e-9), 'projection identity'
    log('st1 orth basis OK')

    # st2 subspace stats identity: s = ||proj||, c = max|dot|/s
    U = rng.normal(size=(10, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    mn = mus / np.linalg.norm(mus, axis=1, keepdims=True)
    s, c = subspace_stats(U, Q, mn)
    s_ref = np.linalg.norm(U @ Q, axis=1)
    assert np.allclose(s, s_ref, atol=1e-10)
    assert np.all(c <= np.sqrt(k) + 1e-9), 'c cannot exceed sqrt(k)'
    log('st2 subspace stats OK')

    # st3 rank recon
    w = np.zeros(128); w[:16] = 1.0
    r = rank_recon(w, ks=(8, 16))
    assert abs(r[16] - 1.0) < 1e-9 and abs(r[8] - 0.5) < 1e-9
    w2 = np.ones(128)
    r2 = rank_recon(w2, ks=(64,))
    assert abs(r2[64] - 0.5) < 1e-9
    log('st3 rank recon OK')

    # st4 SVD/PR identity: known spectrum
    D = np.diag([3.0, 1.0, 1.0, 1.0])
    PR, spec = svd_pr(D)
    assert abs(PR - (6.0 ** 2) / 12.0) < 1e-9 and len(spec) == 4
    log('st4 PR OK')

    # st5 gates both branches
    s_h = np.full(10, 0.3); s_l = np.full(10, 0.02)
    g1 = 'SUBSPACE_TILTED' if np.median(s_h) > 0.1 else 'SUBSPACE_TRIVIAL'
    g2 = 'SUBSPACE_TILTED' if np.median(s_l) > 0.1 else 'SUBSPACE_TRIVIAL'
    assert g1 == 'SUBSPACE_TILTED' and g2 == 'SUBSPACE_TRIVIAL'
    c_h = np.full(10, 0.9); c_l = np.full(10, 0.2)
    a1 = 'AXIS_SPECIFIC' if np.median(c_h) > UNIFORM_REF else 'AXIS_UNIFORM'
    a2 = 'AXIS_SPECIFIC' if np.median(c_l) > UNIFORM_REF else 'AXIS_UNIFORM'
    assert a1 == 'AXIS_SPECIFIC' and a2 == 'AXIS_UNIFORM'
    g3 = 'LOWRANK' if 0.7 >= RANK_GATE else 'FULLRANK'
    g4 = 'LOWRANK' if 0.3 >= RANK_GATE else 'FULLRANK'
    assert g3 == 'LOWRANK' and g4 == 'FULLRANK'
    g5 = 'KEY_HIT' if 12 >= KEY_GATE_N else 'KEY_MISS'
    g6 = 'KEY_HIT' if 3 >= KEY_GATE_N else 'KEY_MISS'
    assert g5 == 'KEY_HIT' and g6 == 'KEY_MISS'
    log('st5 gate branches OK')

    # st6 calibrated null monotonicity: more tilted null -> lower cal cos
    rng2 = np.random.default_rng(2)
    base = np.abs(rng2.normal(size=(1000, k)))
    s_base = np.full(1000, 1.0)
    cal1 = (base / np.maximum(s_base[:, None], 1e-12)).ravel()
    cal2 = (base / np.maximum(s_base[:, None] * 0.5, 1e-12)).ravel()
    assert np.quantile(cal2, 0.999) > np.quantile(cal1, 0.999)
    log('st6 calibration monotonic OK')

    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
