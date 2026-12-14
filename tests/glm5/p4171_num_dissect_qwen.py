"""P4171: NUM non-axis carrier dissection, qwen3-14b (cross-model control
for P4169).

QUESTION: P4169 (glm) found the NUM non-axis behavioral contribution is
perfectly late-localized (late/nonmu = 100.0%) with graded low-rank
structure (top1 = 70% behavior at 24% energy, rest32 ~= 0).  Does the qwen
NUM non-axis field (P4168: +0.2642 = 24.6% of full) share this form?
Arms identical to P4169; qwen protocol (capture_family + gaps_of +
M132._fwd_swap with fam['suf_len']).
Gates:
  G-Y0: nonmu anchor vs P4168 NUM nonmu@1 (0.2642) |delta| < 0.05
  G-Y1: top4/nonmu >= 0.8 => LOW_RANK else DISTRIBUTED (same frozen rule)
  G-Y2: late/nonmu >= 0.8 => LATE_LOCALIZED else LAYER_DIFFUSE
  G-Y3: |rand4/nonmu| <= 0.3 => SPEC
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

import p4132_syn_ladder as M132     # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402

SEED = 4171
LAYERS = M132.LAYERS
RES = os.path.join(HERE, 'result', 'p4171_num_dissect_qwen')
CHUNK = 20
FAM = 'NUM'
LATE_FROM = 20
KS = [1, 2, 4, 8, 16, 32]
P4168_RES = os.path.join(HERE, 'result', 'p4168_xmodel_beyond_delta',
                         'report_main.json')
TOL = 0.05
G_Y1 = 0.8
G_Y2 = 0.8
G_Y3 = 0.3

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def run_selftest():
    rng = np.random.RandomState(SEED)
    d = rng.standard_normal((6, 3, 12)).astype(np.float32)
    X = d.reshape(-1, 12)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Pk = Vt[:2].T
    proj = (X @ Pk) @ Pk.T
    assert (proj ** 2).sum() <= (X ** 2).sum() + 1e-3
    G = rng.standard_normal((12, 4))
    Q, _ = np.linalg.qr(G)
    assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-5)
    log('selftest CPU PASS (SVD projection + random orthonormal)')
    # GPU smoke: qwen NUM capture / nonmu inject finite
    from kv_bf_qwen14 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    fam = fams[FAM]
    sl = fam['suf_len']
    _, st = M142.capture_family(model, fam, fam['seen'][:4], 'NUM/sm')
    assert st.ndim == 4 and st.shape[2] == sl
    delta = (st[0:1, :, -1, :] - st[1:2, :, -1, :]).astype(np.float32)
    dst = np.repeat(st[1:2].astype(np.float32), 2, 0)
    dst[:, :, -1, :] += delta
    lg = M132._fwd_swap(model, fam['lock'][1:3], dst,
                        set(range(1, LAYERS)), sl, 'last')
    assert np.isfinite(lg).all(), 'inject not finite'
    log(f'selftest GPU PASS (qwen NUM sl={sl} inject finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    fam = fams[FAM]
    sl = fam['suf_len']
    n_s = len(fam['seen']) // 2
    n_r = len(fam['lock']) // 2
    report = {'phase': 4171, 'model': 'qwen', 'seed': SEED, 'family': FAM,
              'materials_sha': mat['pool_sha256'], 'n_recip': n_r,
              'n_seen': n_s, 'suf_len': int(sl)}

    _, st_seen = M142.capture_family(model, fam, fam['seen'], FAM + '/seen')
    base_lg, st_lock = M142.capture_family(model, fam, fam['lock'],
                                           FAM + '/lock')
    g = M142.gaps_of(fam, base_lg)
    g_rec_base = float(g[1::2].mean())
    nat = float(g[0::2].mean() - g[1::2].mean())
    report['precheck'] = {'nat_logit': nat, 'pass': bool(nat >= 0.3)}
    log(f'precheck {FAM}: nat={nat:.4f}')
    assert nat >= 0.3, 'precheck abort'

    don_last = st_seen[0::2, :, -1, :]
    seen_rec_last = st_seen[1::2, :, -1, :]
    mu = (don_last - seen_rec_last).mean(0).astype(np.float32)
    nmu = np.linalg.norm(mu, axis=1) + 1e-12
    muhat = (mu / nmu[:, None]).astype(np.float32)

    rec_st = st_lock[1::2].astype(np.float32)
    rec3 = st_lock[1::2, :, -1, :].astype(np.float32)
    rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]

    Dp = np.stack([don_last[i % n_s] - rec3[i]
                   for i in range(n_r)]).astype(np.float32)
    par = ((Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None])
    nonmu = (Dp - par).astype(np.float32)
    e_nonmu = float((nonmu ** 2).sum())

    X = nonmu.reshape(-1, nonmu.shape[-1])
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    report['pca'] = {'singular_top10': [round(float(x), 2) for x in S[:10]],
                     'energy_cum': [float(((S[:k] ** 2).sum() + 1e-12)
                                          / (e_nonmu + 1e-12)) for k in KS]}
    log(f'PCA energy_cum k={KS}: '
        f'{[round(x, 3) for x in report["pca"]["energy_cum"]]}')

    def swap(rt, dst):
        outs = []
        for i in range(0, len(rt), CHUNK):
            outs.append(M132._fwd_swap(model, rt[i:i + CHUNK],
                                       dst[i:i + CHUNK],
                                       set(range(1, LAYERS)), sl, 'last'))
        return np.concatenate(outs, 0)

    def restore(lg_after):
        g2 = M142.gaps_of(fam, lg_after)
        return [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]

    def inject(comp):
        dst = rec_st.copy()
        dst[:, :, -1, :] += comp.astype(np.float32)
        return swap(rec_texts, dst)

    def mean_of(lg_after):
        return float(np.mean(restore(lg_after)))

    arms = {}
    arms['nonmu'] = mean_of(inject(nonmu))
    log(f'nonmu anchor: {arms["nonmu"]:+.4f}')
    for k in KS:
        Pk = Vt[:k].T.astype(np.float32)
        proj = ((X @ Pk) @ Pk.T).reshape(nonmu.shape)
        arms[f'top{k}'] = mean_of(inject(proj))
        log(f'top{k}: {arms[f"top{k}"]:+.4f}')
    P32 = Vt[:32].T.astype(np.float32)
    rest = (X - (X @ P32) @ P32.T).reshape(nonmu.shape)
    arms['rest32'] = mean_of(inject(rest))
    log(f'rest32: {arms["rest32"]:+.4f}')

    late = np.zeros_like(nonmu)
    late[:, LATE_FROM:] = nonmu[:, LATE_FROM:]
    early = np.zeros_like(nonmu)
    early[:, :LATE_FROM] = nonmu[:, :LATE_FROM]
    arms['late'] = mean_of(inject(late))
    arms['early'] = mean_of(inject(early))
    log(f'late(L>={LATE_FROM}): {arms["late"]:+.4f}  early: {arms["early"]:+.4f}')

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

    ref = json.load(open(P4168_RES, encoding='utf-8'))
    ref_nonmu = float(ref['families'][FAM]['arms']['nonmu@1'])
    d0 = abs(arms['nonmu'] - ref_nonmu)
    g_y0 = bool(d0 < TOL)
    ratio_top4 = (arms['top4'] / arms['nonmu']
                  if abs(arms['nonmu']) > 1e-9 else None)
    ratio_late = (arms['late'] / arms['nonmu']
                  if abs(arms['nonmu']) > 1e-9 else None)
    ratio_rand = (arms['rand4'] / arms['nonmu']
                  if abs(arms['nonmu']) > 1e-9 else None)
    g_y1 = bool(ratio_top4 is not None and ratio_top4 >= G_Y1)
    g_y2 = bool(ratio_late is not None and ratio_late >= G_Y2)
    g_y3 = bool(ratio_rand is not None and abs(ratio_rand) <= G_Y3)
    report['gates'] = {
        'G_Y0_anchor': {'delta': round(d0, 4), 'ref': ref_nonmu,
                        'pass': g_y0},
        'G_Y1_top4_over_nonmu': {'ratio': (round(ratio_top4, 4)
                                           if ratio_top4 is not None
                                           else None),
                                 'verdict': 'LOW_RANK' if g_y1
                                 else 'DISTRIBUTED'},
        'G_Y2_late_over_nonmu': {'ratio': (round(ratio_late, 4)
                                           if ratio_late is not None
                                           else None),
                                 'verdict': 'LATE_LOCALIZED' if g_y2
                                 else 'LAYER_DIFFUSE'},
        'G_Y3_rand4_specificity': {'ratio': (round(ratio_rand, 4)
                                             if ratio_rand is not None
                                             else None),
                                   'pass': g_y3},
        'context_full': float(ref['families'][FAM]['arms']['full'])}
    tag1 = 'LOW_RANK' if g_y1 else 'DISTRIBUTED'
    tag2 = 'LATE' if g_y2 else 'DIFFUSE'
    spec = 'SPEC' if g_y3 else 'RAND_FAIL'
    report['verdict'] = f'NUM_DISSECT_QWEN_Y0_{int(g_y0)}of1_{tag1}_{tag2}_{spec}'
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
