"""P4173: top1 direction identity stability under recipient bootstrap
(glm4-9b, NUM).

CONTEXT: P4169/P4171 established the NUM non-axis carrier as a late-band
graded low-rank direction bundle, with top1 carrying ~70% of the behavior
at ~25-35% of the energy.  Cross-session bit-reproducibility of the field
is already established (P4169 nonmu anchor bit-identical to P4165; LAPACK
SVD deterministic), so the open question is whether top1 is a *stable
physical direction* under resampling rather than a sample artifact.

DESIGN:
  - rebuild the NUM nonmu field exactly as P4169 (anchor check vs 0.1219
    behavior is NOT re-run for full field; full nonmu arm re-injected as
    anchor vs P4169 0.1747)
  - bootstrap B=10 recipient resamples (n_r=37, with replacement, fixed
    seeds); for each: SVD top1 of the resampled field
  - metrics: pairwise |cos| between bootstrap top1 directions (sign
    ambiguity resolved by abs); top4 subspace principal angles (mean)
  - behavior arms: full nonmu (anchor), bootstrap-replicate top1 inject
    (2 seeds) vs P4169 top1 = 0.1219
GATES (frozen before main):
  G-B0: nonmu anchor vs P4169 0.1747 |delta| < 0.05
  G-B1 (identity): mean pairwise |cos(top1_b, top1_b')| >= 0.9
                   => STABLE_IDENTITY else FRAGILE
  G-B2 (behavior stability): mean |top1_boot_behavior - 0.1219| < 0.05
  G-B3 (anchor sanity): full-field top1 vs bootstrap-mean top1 mean |cos|
        reported (no gate)
PREREG_v1 frozen before main.  GPU serial.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130     # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402

M130.SUF_LEN = 1
SEED = 4173
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4173_top1_identity')
CHUNK = 40
FAM = 'NUM'
N_BOOT = 10
P4169_RES = os.path.join(HERE, 'result', 'p4169_num_dissect',
                         'report_main.json')
TOL = 0.05
G_B1 = 0.9

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def probe_ids(fam, tok):
    out = {}
    for side in ('A', 'B'):
        ids = []
        for w in fam[side]:
            e = tok.encode(w, add_special_tokens=False)
            if len(e) == 1:
                ids.append(e[0])
        assert len(ids) >= 1, f'{side} no probes'
        out[side] = ids
    return out


def run_selftest():
    rng = np.random.RandomState(SEED)
    # CPU: bootstrap top1 cosine + sign handling
    base = rng.standard_normal((50, 16)).astype(np.float32)
    v0 = np.linalg.svd(base, full_matrices=False)[2][0]
    cos_list = []
    for b in range(4):
        idx = rng.randint(0, 50, 50)
        vb = np.linalg.svd(base[idx], full_matrices=False)[2][0]
        cos_list.append(abs(float(v0 @ vb)))
    assert all(-1.001 <= c <= 1.001 for c in cos_list)
    # subspace principal angle sanity: orthonormal columns
    G = rng.standard_normal((16, 4))
    Q, _ = np.linalg.qr(G)
    assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-5)
    log('selftest CPU PASS (bootstrap cos + QR orthonormal)')
    # GPU smoke
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    fam = fams[FAM]
    _, st = M130._fwd_capture(model, fam['seen'][:4])
    delta = (st[0:1, :, 0, :] - st[1:2, :, 0, :]).astype(np.float32)
    dst = st[1:2].copy()
    dst[:, :, 0, :] += delta
    lg = M130._fwd_swap(model, fam['lock'][1:3], np.repeat(dst, 2, 0),
                        set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg).all()
    log('selftest GPU PASS (NUM capture/inject finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams[FAM]
    pid = probe_ids(fam, tok)
    aid, bid = pid['A'], pid['B']
    n_s = len(fam['seen']) // 2
    n_r = len(fam['lock']) // 2
    report = {'phase': 4173, 'model': 'glm', 'seed': SEED, 'family': FAM,
              'materials_sha': mat['pool_sha256'], 'n_recip': n_r,
              'n_boot': N_BOOT}

    _, st_seen = M130._fwd_capture(model, fam['seen'])
    base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
    g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
    g_rec_base = float(g[1::2].mean())
    nat = float(g[0::2].mean() - g[1::2].mean())
    report['precheck'] = {'nat_logit': nat, 'pass': bool(nat >= 0.3)}
    log(f'precheck {FAM}: nat={nat:.4f}')
    assert nat >= 0.3, 'precheck abort'

    don_last = st_seen[0::2, :, 0, :]
    rec3 = st_lock[1::2, :, 0, :].astype(np.float32)
    rec_st = st_lock[1::2].astype(np.float32)
    rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]

    Dp = np.stack([don_last[i % n_s] - rec3[i]
                   for i in range(n_r)]).astype(np.float32)
    mu = (don_last - st_seen[1::2, :, 0, :]).mean(0).astype(np.float32)
    nmu = np.linalg.norm(mu, axis=1) + 1e-12
    muhat = (mu / nmu[:, None]).astype(np.float32)
    par = ((Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None])
    nonmu = (Dp - par).astype(np.float32)
    X = nonmu.reshape(-1, nonmu.shape[-1])

    # full-field top1/top4 reference
    _, _, Vt_full = np.linalg.svd(X, full_matrices=False)
    t1_full = Vt_full[0].astype(np.float32)
    Q4_full = Vt_full[:4].T.astype(np.float32)

    # bootstrap top1 directions
    t1_boot = []
    Q4_boot = []
    for b in range(N_BOOT):
        rng_b = np.random.RandomState(SEED + 100 + b)
        idx = rng_b.randint(0, X.shape[0], X.shape[0])
        _, _, Vt_b = np.linalg.svd(X[idx], full_matrices=False)
        t1_boot.append(Vt_b[0].astype(np.float32))
        Q4_boot.append(Vt_b[:4].T.astype(np.float32))
        log(f'boot{b}: top1 done')

    def cos_mean(mat_list):
        cs = []
        for i in range(len(mat_list)):
            for j in range(i + 1, len(mat_list)):
                cs.append(abs(float(mat_list[i] @ mat_list[j])))
        return float(np.mean(cs)), float(np.min(cs))

    m1, min1 = cos_mean(t1_boot)
    # full-field top1 vs bootstrap mean |cos|
    cos_full = float(np.mean([abs(float(t @ t1_full)) for t in t1_boot]))
    # top4 subspace principal angles (mean over pairs, mean of cos of
    # singular values of Qa^T Qb)
    pa = []
    for i in range(len(Q4_boot)):
        for j in range(i + 1, len(Q4_boot)):
            s = np.linalg.svd(Q4_boot[i].T @ Q4_boot[j],
                              compute_uv=False)
            pa.append(float(np.mean(s)))
    sub_angle = float(np.mean(pa))

    # energy share of top1 per bootstrap (stability of graded structure)
    e1_list = []
    e_tot = float((X ** 2).sum())
    for b in range(N_BOOT):
        rng_b = np.random.RandomState(SEED + 100 + b)
        idx = rng_b.randint(0, X.shape[0], X.shape[0])
        S_b = np.linalg.svd(X[idx], compute_uv=False)
        e1_list.append(float(S_b[0] ** 2 / (S_b ** 2).sum()))

    def swap(rt, dst):
        outs = []
        for i in range(0, len(rt), CHUNK):
            outs.append(M130._fwd_swap(model, rt[i:i + CHUNK],
                                       dst[i:i + CHUNK],
                                       set(range(1, LAYERS)), 'last'))
        return np.concatenate(outs, 0)

    def restore(lg_after):
        g2 = lg_after[:, aid].mean(1) - lg_after[:, bid].mean(1)
        return [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]

    def inject(comp):
        dst = rec_st.copy()
        dst[:, :, 0, :] += comp.astype(np.float32)
        return swap(rec_texts, dst)

    arms = {}
    arms['nonmu'] = float(np.mean(restore(inject(nonmu))))
    log(f'nonmu anchor: {arms["nonmu"]:+.4f}')
    # bootstrap top1 behavior: project field on bootstrap top1 direction
    # (per (row,layer) vector projection onto the single direction)
    top1_beh = []
    for b in (0, 1):
        t = t1_boot[b]
        proj = ((X @ t)[:, None] * t[None, :]).reshape(nonmu.shape)
        v = float(np.mean(restore(inject(proj))))
        top1_beh.append(v)
        log(f'top1_boot{b} behavior: {v:+.4f}')
    arms['top1_boot'] = [round(v, 4) for v in top1_beh]

    report['identity'] = {
        'boot_top1_pairwise_cos_mean': round(m1, 4),
        'boot_top1_pairwise_cos_min': round(min1, 4),
        'full_top1_vs_boot_mean_cos': round(cos_full, 4),
        'boot_top4_subspace_cos_mean': round(sub_angle, 4),
        'boot_top1_energy_share_mean': round(float(np.mean(e1_list)), 4),
        'boot_top1_energy_share_min': round(float(np.min(e1_list)), 4)}
    report['arms'] = {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in arms.items()}

    ref = json.load(open(P4169_RES, encoding='utf-8'))
    ref_nonmu = float(ref['arms']['nonmu'])
    ref_top1 = float(ref['arms']['top1'])
    d0 = abs(arms['nonmu'] - ref_nonmu)
    g_b0 = bool(d0 < TOL)
    g_b1 = bool(m1 >= G_B1)
    d_beh = float(np.mean([abs(v - ref_top1) for v in top1_beh]))
    g_b2 = bool(d_beh < TOL)
    report['gates'] = {
        'G_B0_anchor': {'delta': round(d0, 4), 'ref': ref_nonmu,
                        'pass': g_b0},
        'G_B1_identity': {'cos_mean': round(m1, 4), 'cos_min': round(min1, 4),
                          'verdict': 'STABLE_IDENTITY' if g_b1
                          else 'FRAGILE'},
        'G_B2_behavior': {'delta_vs_ref_top1': round(d_beh, 4),
                          'ref_top1': ref_top1, 'pass': g_b2},
        'context': {'full_top1_vs_boot_cos': round(cos_full, 4),
                    'top4_subspace_cos_mean': round(sub_angle, 4)}}
    tag = 'STABLE' if g_b1 else 'FRAGILE'
    report['verdict'] = (f'TOP1_IDENTITY_B0_{int(g_b0)}of1_{tag}'
                         f'_BEH_{int(g_b2)}of1')
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {report["verdict"]} ({report["elapsed_s"]}s)')
    return True


if __name__ == '__main__':
    ap = __import__('argparse').ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
