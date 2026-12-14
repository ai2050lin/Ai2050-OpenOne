"""P4169: NUM non-axis carrier dissection (glm4-9b).

QUESTION (P4165 leftover #3): in glm, NUM is the only family whose
per-recipient pairwise delta orthogonal to the family axis (nonmu) still
writes behavior (+0.1747 = 18.5% of full, at 88.5% of the non-axis energy).
What is the structured carrier inside that non-axis field?

Arms (NUM only, P4165 protocol verbatim for the field reconstruction):
  nonmu        - full non-axis field (strict anchor vs P4165 0.1747)
  topk         - nonmu projected onto top-k PCA directions of the field
                 (k = 1, 2, 4, 8, 16, 32), flattened over (recipient, layer)
  rest32       - nonmu minus top-32 projection (complement)
  late / early - nonmu restricted to layers >= 20 / < 20
  rand4        - projection onto a random 4-dim subspace, energy-matched
                 check (2 seeds averaged)
Gates:
  G-N0: nonmu anchor vs P4165 |delta| < 0.05
  G-N1: top4/full >= 0.8 => LOW_RANK else DISTRIBUTED
  G-N2: late/full >= 0.8 => LATE_LOCALIZED else LAYER_DIFFUSE
  G-N3: rand4/full <= 0.3 (PCA specificity)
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
SEED = 4169
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4169_num_dissect')
CHUNK = 40
FAM = 'NUM'
LATE_FROM = 20
KS = [1, 2, 4, 8, 16, 32]
P4165_RES = os.path.join(HERE, 'result', 'p4165_beyond_delta',
                         'report_main.json')
TOL = 0.05
G_N1 = 0.8
G_N2 = 0.8
G_N3 = 0.3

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
    # CPU: PCA projection identity + energy bookkeeping
    d = rng.standard_normal((6, 3, 12)).astype(np.float32)
    X = d.reshape(-1, 12)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    assert S[0] >= S[-1]
    k = 2
    Pk = Vt[:k].T                       # (W, k) orthonormal columns
    proj = (X @ Pk) @ Pk.T
    rest = X - proj
    # energy of projection <= energy of X
    e_proj = float((proj ** 2).sum())
    e_rest = float((rest ** 2).sum())
    assert e_proj + e_rest <= (X ** 2).sum() + 1e-3
    # random subspace: orthonormal columns
    G = rng.standard_normal((12, 4))
    Q, _ = np.linalg.qr(G)
    assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-5)
    log('selftest CPU PASS (SVD projection identity, random orthonormal)')
    # GPU smoke: NUM capture / nonmu field build / inject finite
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams[FAM]
    _, st = M130._fwd_capture(model, fam['seen'][:4])
    assert st.shape[1] == LAYERS and st.shape[2] == 1
    delta = (st[0:1, :, 0, :] - st[1:2, :, 0, :]).astype(np.float32)
    dst = st[1:2].copy()
    dst[:, :, 0, :] += delta
    lg = M130._fwd_swap(model, fam['lock'][1:3], np.repeat(dst, 2, 0),
                        set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg).all(), 'inject not finite'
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
    report = {'phase': 4169, 'model': 'glm', 'seed': SEED, 'family': FAM,
              'materials_sha': mat['pool_sha256'], 'n_recip': n_r,
              'n_seen': n_s}

    _, st_seen = M130._fwd_capture(model, fam['seen'])
    base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
    g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
    g_rec_base = float(g[1::2].mean())
    nat = float(g[0::2].mean() - g[1::2].mean())
    report['precheck'] = {'nat_logit': nat, 'pass': bool(nat >= 0.3)}
    log(f'precheck {FAM}: nat={nat:.4f}')
    assert nat >= 0.3, 'precheck abort'

    don_last = st_seen[0::2, :, 0, :]
    seen_rec_last = st_seen[1::2, :, 0, :]
    mu = (don_last - seen_rec_last).mean(0).astype(np.float32)
    nmu = np.linalg.norm(mu, axis=1) + 1e-12
    muhat = (mu / nmu[:, None]).astype(np.float32)

    rec_st = st_lock[1::2].astype(np.float32)
    rec3 = st_lock[1::2, :, 0, :].astype(np.float32)
    rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]

    Dp = np.stack([don_last[i % n_s] - rec3[i]
                   for i in range(n_r)]).astype(np.float32)   # (n_r,L,W)
    par = ((Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None])
    nonmu = (Dp - par).astype(np.float32)                     # (n_r,L,W)
    e_nonmu = float((nonmu ** 2).sum())

    # PCA of the non-axis field over flattened (recipient, layer) vectors
    X = nonmu.reshape(-1, nonmu.shape[-1])
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    report['pca'] = {'singular_top10': [round(float(x), 2)
                                        for x in S[:10]],
                     'energy_cum': [float(((S[:k] ** 2).sum() + 1e-12)
                                          / (e_nonmu + 1e-12))
                                    for k in KS]}
    log(f'PCA energy_cum k={KS}: '
        f'{[round(x, 3) for x in report["pca"]["energy_cum"]]}')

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

    def mean_of(lg_after):
        return float(np.mean(restore(lg_after)))

    arms = {}
    arms['nonmu'] = mean_of(inject(nonmu))
    log(f'nonmu anchor: {arms["nonmu"]:+.4f}')

    # top-k subspace projections
    report['arms'] = {}
    report['arms']['nonmu'] = arms['nonmu']
    proj_cache = {}
    for k in KS:
        Pk = Vt[:k].T.astype(np.float32)                  # (W, k)
        proj = ((X @ Pk) @ Pk.T).reshape(nonmu.shape)
        proj_cache[k] = proj
        arms[f'top{k}'] = mean_of(inject(proj.astype(np.float32)))
        log(f'top{k}: {arms[f"top{k}"]:+.4f}')
    arms['rest32'] = mean_of(inject((X - (X @ Vt[:32].T.astype(np.float32))
                                     @ Vt[:32]).reshape(nonmu.shape)
                                    .astype(np.float32)))
    log(f'rest32: {arms["rest32"]:+.4f}')

    # layer-band restriction (zero outside band)
    late = np.zeros_like(nonmu)
    late[:, LATE_FROM:] = nonmu[:, LATE_FROM:]
    early = np.zeros_like(nonmu)
    early[:, :LATE_FROM] = nonmu[:, :LATE_FROM]
    arms['late'] = mean_of(inject(late))
    arms['early'] = mean_of(inject(early))
    log(f'late(L>={LATE_FROM}): {arms["late"]:+.4f}  '
        f'early: {arms["early"]:+.4f}')

    # random 4-dim subspace control (2 seeds)
    r_vals = []
    for s in (SEED, SEED + 1):
        rng = np.random.RandomState(s)
        G = rng.standard_normal((nonmu.shape[-1], 4))
        Q, _ = np.linalg.qr(G)
        Q = Q.astype(np.float32)
        proj = ((X @ Q) @ Q.T).reshape(nonmu.shape)
        r_vals.append(mean_of(inject(proj)))
        log(f'rand4 seed{s}: {r_vals[-1]:+.4f}')
    arms['rand4'] = float(np.mean(r_vals))

    report['arms'] = {k: round(float(v), 4) for k, v in arms.items()}
    report['per_sentence'] = {'nonmu': restore(inject(nonmu))}

    # gates
    ref = json.load(open(P4165_RES, encoding='utf-8'))
    ref_nonmu = float(ref['families'][FAM]['arms']['nonmu@1'])
    d0 = abs(arms['nonmu'] - ref_nonmu)
    g_n0 = bool(d0 < TOL)
    full_m = float(ref['families'][FAM]['arms']['full'])
    ratio_top4 = arms['top4'] / arms['nonmu'] if abs(arms['nonmu']) > 1e-9 else None
    ratio_late = arms['late'] / arms['nonmu'] if abs(arms['nonmu']) > 1e-9 else None
    ratio_rand = arms['rand4'] / arms['nonmu'] if abs(arms['nonmu']) > 1e-9 else None
    g_n1 = bool(ratio_top4 is not None and ratio_top4 >= G_N1)
    g_n2 = bool(ratio_late is not None and ratio_late >= G_N2)
    g_n3 = bool(ratio_rand is not None and abs(ratio_rand) <= G_N3)
    report['gates'] = {
        'G_N0_anchor': {'delta': round(d0, 4), 'ref': ref_nonmu,
                        'pass': g_n0},
        'G_N1_top4_over_nonmu': {'ratio': (round(ratio_top4, 4)
                                           if ratio_top4 is not None else None),
                                 'verdict': 'LOW_RANK' if g_n1
                                 else 'DISTRIBUTED'},
        'G_N2_late_over_nonmu': {'ratio': (round(ratio_late, 4)
                                           if ratio_late is not None else None),
                                 'verdict': 'LATE_LOCALIZED' if g_n2
                                 else 'LAYER_DIFFUSE'},
        'G_N3_rand4_specificity': {'ratio': (round(ratio_rand, 4)
                                             if ratio_rand is not None
                                             else None),
                                   'pass': g_n3},
        'context_full': full_m}
    tag1 = 'LOW_RANK' if g_n1 else 'DISTRIBUTED'
    tag2 = 'LATE' if g_n2 else 'DIFFUSE'
    spec = 'SPEC' if g_n3 else 'RAND_FAIL'
    report['verdict'] = f'NUM_DISSECT_N0_{int(g_n0)}of1_{tag1}_{tag2}_{spec}'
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
