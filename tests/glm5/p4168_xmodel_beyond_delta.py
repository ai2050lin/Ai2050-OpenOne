"""P4168: cross-model replication of P4165 beyond-delta decomposition
(qwen3-14b).

QUESTION (P4167 next #1): P4165 showed that in glm4-9b the trajectory-level
full-state swap write is axis-mediated in 3/4 families (nonmu inert or
negative) and NUM is the only family with a structured non-axis behavioral
contribution (18.5% of full at 88.5% of the non-axis energy).  Does this
family-specific asymmetry replicate in qwen3-14b?

Arms per family (M142 v2 frames, P4149 qwen protocol verbatim):
  full        - donor full-state trajectory swap (soft anchor >= 0.8)
  mu@1        - raw family centroid delta (strict anchor vs P4149 delta@1.0)
  pair_axis@1 - per-recipient pairwise delta projected on the family axis
  nonmu@1     - pairwise delta orthogonal to the family axis
Gates:
  G-X0: nat vs P4149 frozen |delta| < 0.05 (material/engine stability)
  G-X1: mu@1 vs P4149 delta@1.0 |delta| < 0.05 (strict anchor)
  G-X1b: full >= 0.8 (soft sanity)
  G-X2 (main): nonmu/full >= 0.10 => structured non-axis write path
PREREG_v1 frozen before main.  GPU serial (P4168 only, then P4169).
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

import p4132_syn_ladder as M132     # noqa: E402  (qwen-aware _fwd_swap)
import p4142_lockbox2_exam as M142  # noqa: E402

SEED = 4168
LAYERS = M132.LAYERS
RES = os.path.join(HERE, 'result', 'p4168_xmodel_beyond_delta')
CHUNK = 20
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_FLOOR = 0.05
# P4149 frozen qwen references (delta@1.0 curve + nat), loaded at runtime
P4149_RES = os.path.join(HERE, 'result', 'p4149_dose_response',
                         'report_main.json')
TOL = 0.05
FULL_MIN = 0.8
G_X2_FRAC = 0.10

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def run_selftest():
    # CPU: per-layer axis/nonmu decomposition identity
    rng = np.random.RandomState(SEED)
    d = rng.standard_normal((3, 5, 16)).astype(np.float32)
    mu = rng.standard_normal((5, 16)).astype(np.float32)
    n = np.linalg.norm(mu, axis=1) + 1e-12
    muhat = mu / n[:, None]
    par = (d * muhat[None]).sum(-1, keepdims=True) * muhat[None]
    nonmu = d - par
    assert np.allclose(par + nonmu, d, atol=1e-5), 'not a decomposition'
    assert (np.linalg.norm(nonmu, axis=-1)
            <= np.linalg.norm(d, axis=-1) + 1e-6).all(), 'nonmu norm grows'
    # CPU: build_dst equivalence with P4149
    rs = rng.standard_normal((2, 4, 2, 8)).astype(np.float32)
    comp = rng.standard_normal((2, 4, 8)).astype(np.float32)
    dst = rs.copy()
    dst[:, :, -1, :] = rs[:, :, -1, :] + comp
    assert np.allclose(dst[:, :, -1, :] - rs[:, :, -1, :], comp)
    log('selftest CPU PASS (decomposition identity + dst build)')
    # GPU smoke: qwen capture / pair delta / inject / full swap finite (POL)
    from kv_bf_qwen14 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    fam = fams['POL']
    sl = fam['suf_len']
    base_lg, st = M142.capture_family(model, fam, fam['seen'][:4], 'POL/sm')
    assert st.ndim == 4 and st.shape[2] == sl
    delta = (st[0:1, :, -1, :] - st[1:2, :, -1, :]).astype(np.float32)
    dst = np.repeat(st[1:2].astype(np.float32), 2, 0)
    dst[:, :, -1, :] += delta
    lg = M132._fwd_swap(model, fam['lock'][1:3], dst,
                        set(range(1, LAYERS)), sl, 'last')
    assert np.isfinite(lg).all(), 'inject not finite'
    lgf = M132._fwd_swap(model, fam['lock'][1:3],
                         np.repeat(st[0:1].astype(np.float32), 2, 0),
                         set(range(1, LAYERS)), sl, 'last')
    assert np.isfinite(lgf).all(), 'full swap not finite'
    log(f'selftest GPU PASS (qwen capture sl={sl}, inject/full finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    p4149 = json.load(open(P4149_RES, encoding='utf-8'))
    ref = {f: {'nat': p4149['families'][f]['nat'],
               'mu1': float(p4149['families'][f]['rec_delta_curve']
                            [p4149['alphas'].index(1.0)])}
           for f in ORDER}
    report = {'phase': 4168, 'model': 'qwen', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'p4149_ref': ref, 'precheck': {}, 'families': {}, 'gates': {}}

    for f in ORDER:
        fam = fams[f]
        sl = fam['suf_len']
        n_s = len(fam['seen']) // 2
        n_r = len(fam['lock']) // 2
        # family x row self-check before any batched capture
        assert len(fam['seen']) == 2 * n_s and len(fam['lock']) == 2 * n_r
        _, st_seen = M142.capture_family(model, fam, fam['seen'], f + '/seen')
        base_lg, st_lock = M142.capture_family(model, fam, fam['lock'],
                                               f + '/lock')
        g = M142.gaps_of(fam, base_lg)
        g_rec_base = float(g[1::2].mean())
        nat = float(g[0::2].mean() - g[1::2].mean())
        ok = bool(abs(nat - ref[f]['nat']) < TOL and nat >= NAT_FLOOR)
        report['precheck'][f] = {'nat_logit': nat,
                                 'ref_nat': ref[f]['nat'],
                                 'pass': ok}
        log(f'{f} precheck nat={nat:.4f} ref={ref[f]["nat"]:.4f} pass={ok}')
        if not ok:
            report['families'][f] = {'aborted': True, 'reason': 'G-X0'}
            continue

        don_last = st_seen[0::2, :, -1, :]               # (n_d, L, W)
        seen_rec_last = st_seen[1::2, :, -1, :]
        mu = (don_last - seen_rec_last).mean(0).astype(np.float32)
        nmu = np.linalg.norm(mu, axis=1) + 1e-12
        muhat = (mu / nmu[:, None]).astype(np.float32)   # (L, W) per layer

        rec_st = st_lock[1::2].astype(np.float32)        # (n_r, L, sl, W)
        rec3 = st_lock[1::2, :, -1, :].astype(np.float32)
        rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]
        don_full = np.stack([st_seen[2 * (i % n_s)]
                             for i in range(n_r)]).astype(np.float32)

        # per-recipient pairwise delta field (actual injected delta)
        Dp = np.stack([don_last[i % n_s] - rec3[i]
                       for i in range(n_r)]).astype(np.float32)  # (n_r,L,W)
        par = ((Dp * muhat[None]).sum(-1, keepdims=True)
               * muhat[None]).astype(np.float32)
        nonmu = (Dp - par).astype(np.float32)
        denom = float((np.linalg.norm(Dp, axis=2) ** 2).sum() + 1e-12)
        report['families'][f] = {
            'nat': nat, 'suf_len': int(sl), 'n_recip': n_r,
            'delta_energy': {
                'axis_share': float((np.linalg.norm(par, axis=2) ** 2).sum()
                                    / denom),
                'nonmu_share': float((np.linalg.norm(nonmu, axis=2) ** 2).sum()
                                     / denom)}}

        def swap(rt, dst):
            outs = []
            for i in range(0, len(rt), CHUNK):
                outs.append(M132._fwd_swap(model, rt[i:i + CHUNK],
                                           dst[i:i + CHUNK],
                                           set(range(1, LAYERS)), sl,
                                           'last'))
            return np.concatenate(outs, 0)

        def restore(lg_after):
            g2 = M142.gaps_of(fam, lg_after)
            return [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]

        def inject(comp_last):
            dst = rec_st.copy()
            dst[:, :, -1, :] += comp_last
            return swap(rec_texts, dst)

        arms = {}
        arms['full'] = restore(swap(rec_texts, don_full))
        log(f'{f} full: {np.mean(arms["full"]):+.4f}')
        arms['mu@1'] = restore(inject(np.repeat(mu[None], n_r, axis=0)))
        log(f'{f} mu@1: {np.mean(arms["mu@1"]):+.4f}')
        arms['pair_axis@1'] = restore(inject(par))
        log(f'{f} pair_axis@1: {np.mean(arms["pair_axis@1"]):+.4f}')
        arms['nonmu@1'] = restore(inject(nonmu))
        log(f'{f} nonmu@1: {np.mean(arms["nonmu@1"]):+.4f}')

        fr = report['families'][f]
        fr['arms'] = {k: float(np.mean(v)) for k, v in arms.items()}
        fr['per_sentence'] = {k: v for k, v in arms.items()}

        d_mu = abs(fr['arms']['mu@1'] - ref[f]['mu1'])
        g_x1 = bool(d_mu < TOL)
        g_x1b = bool(fr['arms']['full'] >= FULL_MIN)
        report['gates'].setdefault('G_X1_mu_anchor', {})[f] = {
            'delta': round(d_mu, 4), 'pass': g_x1}
        report['gates'].setdefault('G_X1b_full_soft', {})[f] = {
            'full': round(fr['arms']['full'], 4), 'pass': g_x1b}
        full_m = fr['arms']['full']
        nonmu_m = fr['arms']['nonmu@1']
        frac = nonmu_m / full_m if abs(full_m) > 1e-9 else None
        fr['beyond_delta_gap'] = round(full_m - fr['arms']['mu@1'], 4)
        fr['nonmu_over_full'] = (round(frac, 4) if frac is not None
                                 else None)
        structured = bool(frac is not None and frac >= G_X2_FRAC)
        report['gates'].setdefault('G_X2_nonmu_structured', {})[f] = {
            'nonmu_over_full': fr['nonmu_over_full'], 'pass': structured}
        log(f'{f} gates: X1={"PASS" if g_x1 else "FAIL"} '
            f'X1b={"PASS" if g_x1b else "FAIL"} '
            f'beyond_gap={fr["beyond_delta_gap"]:+.4f} '
            f'nonmu/full={frac if frac is None else round(frac, 3)} '
            f'X2={"STRUCTURED" if structured else "INERT"}')

    g0 = report['gates'].get('G_X1_mu_anchor', {})
    x2 = report['gates'].get('G_X2_nonmu_structured', {})
    n_anchor = sum(1 for v in g0.values() if v['pass'])
    n_struct = sum(1 for v in x2.values() if v['pass'])
    n_fam = len(x2)
    report['verdict'] = (f'XMODEL_BEYOND_DELTA_X1_{n_anchor}of{len(g0)}'
                         f'_NONMU_{n_struct}of{n_fam}_STRUCTURED'
                         if n_struct else
                         f'XMODEL_BEYOND_DELTA_X1_{n_anchor}of{len(g0)}'
                         f'_NONMU_{n_struct}of{n_fam}_AXIS_MEDIATED')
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
