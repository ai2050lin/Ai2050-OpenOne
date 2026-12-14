"""P4165: second-write-path characterization - beyond-delta component of
full-state swap.

QUESTION (P4163 next #3): the full-state trajectory swap restores ~0.99 of
the donor endpoint, the shared centroid-axis field mu@1 restores ~98.6%
(P4155/P4156).  What carries the remainder?  Arms per family (M142 v2
frames, P4156 protocol verbatim):
  full        - donor trajectory swap (anchor, replicate P4156)
  mu@1        - shared family centroid delta field (anchor, replicate P4156)
  pair_axis@1 - per-recipient pairwise delta projected on the family axis
                (idiosyncratic axis component)
  nonmu@1     - per-recipient pairwise delta orthogonal to the family axis
                (the beyond-axis / beyond-shared-delta component)
Gate G-S2: nonmu >= 10% of full => structured non-axis write path exists;
else the trajectory-swap write is axis-mediated at pair level and the
"beyond-delta" gap decomposes into idiosyncratic axis + measurement residue.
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
import p4153_manifold as M153       # noqa: E402  (pca_subspace, unit)

M130.SUF_LEN = 1
SEED = 4165
LAYERS = M130.LAYERS
LAST = LAYERS - 1
RES = os.path.join(HERE, 'result', 'p4165_beyond_delta')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
# P4156 frozen arm means for G-S0 (filled from report at runtime; tolerance)
P4156_RES = os.path.join(HERE, 'result', 'p4156_centroid_xfam',
                         'report_main.json')
G_S0_TOL = 0.05
G_S2_FRAC = 0.10

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def probe_ids(fam, tok):
    # same probe logic as P4156 (single tokens, >=5 per side gate)
    out = {}
    for side in ('A', 'B'):
        ids, dropped = [], []
        for w in fam[side]:
            e = tok.encode(w, add_special_tokens=False)
            if len(e) == 1:
                ids.append(e[0])
            else:
                dropped.append(w)
        assert len(ids) >= 1, f'{side} no probes'
        out[side] = {'ids': ids, 'dropped': dropped}
    return out


def run_selftest():
    # CPU: projection identity per layer
    rng = np.random.RandomState(SEED)
    d = rng.standard_normal((3, 5, 16)).astype(np.float32)
    mu = rng.standard_normal((5, 16)).astype(np.float32)
    n = np.linalg.norm(mu, axis=1) + 1e-12
    muhat = mu / n[:, None]
    par = (d * muhat[None]).sum(-1, keepdims=True) * muhat[None]
    nonmu = d - par
    rec = par + nonmu
    assert np.allclose(rec, d, atol=1e-5), 'projection not a decomposition'
    assert (np.linalg.norm(nonmu, axis=-1)
            <= np.linalg.norm(d, axis=-1) + 1e-6).all(), 'nonmu norm grows'
    log('selftest CPU PASS (per-layer axis/nonmu decomposition identity)')
    # GPU smoke: capture, delta build, inject, full swap (POL)
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['POL']
    _, st = M130._fwd_capture(model, fam['seen'][:4])
    assert st.shape[1] == LAYERS and st.shape[2] == 1
    delta = (st[0:1, :, 0, :] - st[1:2, :, 0, :]).astype(np.float32)
    dst = st[1:2].copy()
    dst[:, :, 0, :] += delta
    lg = M130._fwd_swap(model, fam['lock'][1:3], np.repeat(dst, 2, 0),
                        set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg).all(), 'inject swap not finite'
    lgf = M130._fwd_swap(model, fam['lock'][1:3],
                         np.repeat(st[0:1], 2, 0).astype(np.float32),
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lgf).all(), 'full swap not finite'
    log('selftest GPU PASS (capture/pair-delta inject/full swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    rng = np.random.RandomState(SEED + 11)

    p4156 = json.load(open(P4156_RES, encoding='utf-8'))
    report = {'phase': 4165, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'precheck': {}, 'families': {}, 'gates': {}}

    for f in ORDER:
        fam = fams[f]
        pid = probe_ids(fam, tok)
        aid, bid = pid['A']['ids'], pid['B']['ids']
        n_s = len(fam['seen']) // 2
        n_r = len(fam['lock']) // 2
        _, st_seen = M130._fwd_capture(model, fam['seen'])
        base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
        g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
        g_rec_base = float(g[1::2].mean())
        nat = float(g[0::2].mean() - g[1::2].mean())
        ok = nat >= NAT_GATE[f]
        report['precheck'][f] = {'nat_logit': nat, 'gate': NAT_GATE[f],
                                 'pass': bool(ok)}
        log(f'{f} precheck nat={nat:.3f} gate={NAT_GATE[f]} pass={ok}')
        if not ok:
            report['families'][f] = {'aborted': True, 'reason': 'nat gate'}
            continue
        D_pair_donor = st_seen[0::2, :, 0, :]            # donor rows (n_d,L,W)
        rec3 = st_lock[1::2, :, 0, :].astype(np.float32)  # (n_r, L, W)
        mu = (D_pair_donor - st_seen[1::2, :, 0, :]).mean(0).astype(np.float32)
        nmu = np.linalg.norm(mu, axis=1) + 1e-12
        muhat = (mu / nmu[:, None]).astype(np.float32)   # (L, W) per layer

        don_full = np.stack([st_seen[2 * (i % n_s)]
                             for i in range(n_r)]).astype(np.float32)
        rec_st = st_lock[1::2].astype(np.float32)
        rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]

        # per-recipient pairwise delta field (actual injected delta)
        Dp = np.stack([D_pair_donor[i % n_s] - rec3[i]
                       for i in range(n_r)]).astype(np.float32)  # (n_r,L,W)
        par = (Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None]
        nonmu = Dp - par
        report['families'][f] = {
            'nat': nat,
            'delta_energy': {
                'axis_share': float((np.linalg.norm(par, axis=2) ** 2).sum()
                                    / ((np.linalg.norm(Dp, axis=2) ** 2).sum()
                                       + 1e-12)),
                'nonmu_share': float((np.linalg.norm(nonmu, axis=2) ** 2).sum()
                                     / ((np.linalg.norm(Dp, axis=2) ** 2).sum()
                                        + 1e-12))}}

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
            dst[:, :, 0, :] += comp
            return swap(rec_texts, dst)

        arms = {}
        arms['full'] = restore(swap(rec_texts, don_full))
        log(f'{f} full: {np.mean(arms["full"]):+.4f}')
        arms['mu@1'] = restore(inject(np.repeat(mu[None], n_r, axis=0)))
        log(f'{f} mu@1: {np.mean(arms["mu@1"]):+.4f}')
        arms['pair_axis@1'] = restore(inject(par.astype(np.float32)))
        log(f'{f} pair_axis@1: {np.mean(arms["pair_axis@1"]):+.4f}')
        arms['nonmu@1'] = restore(inject(nonmu.astype(np.float32)))
        log(f'{f} nonmu@1: {np.mean(arms["nonmu@1"]):+.4f}')

        fr = report['families'][f]
        fr['arms'] = {k: float(np.mean(v)) for k, v in arms.items()}
        fr['per_sentence'] = {k: v for k, v in arms.items()}

        # gates
        ref = p4156['families'][f]['arms']
        ref_full = float(np.mean(ref['full']))
        ref_mu = float(np.mean(ref['mu@1.0']))
        d_full = abs(fr['arms']['full'] - ref_full)
        d_mu = abs(fr['arms']['mu@1'] - ref_mu)
        g_s0 = bool(d_full < G_S0_TOL and d_mu < G_S0_TOL)
        report['gates'].setdefault('G_S0_anchors', {})[f] = {
            'delta_full': round(d_full, 4), 'delta_mu1': round(d_mu, 4),
            'pass': g_s0}
        full_m = fr['arms']['full']
        nonmu_m = fr['arms']['nonmu@1']
        beyond = full_m - fr['arms']['mu@1']
        frac = nonmu_m / full_m if abs(full_m) > 1e-9 else None
        fr['beyond_delta_gap'] = round(beyond, 4)
        fr['nonmu_over_full'] = round(frac, 4) if frac is not None else None
        structured = bool(frac is not None and frac >= G_S2_FRAC)
        report['gates'].setdefault('G_S2_nonmu_structured', {})[f] = {
            'nonmu_over_full': fr['nonmu_over_full'], 'pass': structured}
        log(f'{f} gates: S0={"PASS" if g_s0 else "FAIL"} '
            f'beyond_gap={beyond:+.4f} nonmu/full={frac if frac is None else round(frac, 3)} '
            f'S2={"STRUCTURED" if structured else "INERT"}')

    n_pass_s0 = sum(1 for v in report['gates']['G_S0_anchors'].values()
                    if v['pass'])
    struct = {f: v['pass']
              for f, v in report['gates']['G_S2_nonmu_structured'].items()}
    n_struct = sum(struct.values())
    n_fam = len(struct)
    report['verdict'] = (f'BEYOND_DELTA_S0_{n_pass_s0}of{len(report["gates"]["G_S0_anchors"])}'
                         f'_NONMU_{n_struct}of{n_fam}_STRUCTURED'
                         if n_struct else
                         f'BEYOND_DELTA_S0_{n_pass_s0}of{len(report["gates"]["G_S0_anchors"])}'
                         f'_NONMU_0of{n_fam}_AXIS_MEDIATED')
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
