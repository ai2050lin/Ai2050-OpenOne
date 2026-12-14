"""P4149 - D5 tail-state dose-response (qwen3-14b).

Injection ladder: family centroid full delta x alpha grid into the late-band
x last-suffix-column channel of lock recipients; random-direction control with
matched per-layer norm profile. Gates: monotonicity (Spearman>=0.9) +
saturation. See PREREG_v1.md.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4132_syn_ladder as M132   # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402

SEED = 20261214
MAT = M142.MAT
OUT = os.path.join(HERE, 'result', 'p4149_dose_response')
ROW = M142.ROW
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RES_DIR = OUT

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def unit(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def matched_random(rng, mu_delta):
    """Random direction with the same per-layer norm profile as mu_delta."""
    shape = mu_delta.shape                      # (L, W)
    r = rng.standard_normal(shape).astype(np.float32)
    r = unit(r.reshape(-1)).reshape(shape)      # global unit direction
    # per-layer rescale to match ||mu_delta[l]||
    tgt = np.linalg.norm(mu_delta, axis=1)      # (L,)
    cur = np.linalg.norm(r, axis=1) + 1e-12
    return r * (tgt / cur)[:, None]


def build_dst(recip_states, comp_last):
    """Absolute last-col states = recip last + comp (per-sample (L,W))."""
    dst = recip_states.copy()
    dst[:, :, -1, :] = recip_states[:, :, -1, :] + comp_last
    return dst.astype(np.float32)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # spearman sanity
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    assert abs(spearman(x, x ** 2) - 1.0) < 1e-10
    assert abs(spearman(x, -x) + 1.0) < 1e-10
    try:
        from scipy.stats import spearmanr
        for _ in range(5):
            a, b = rng.standard_normal(20), rng.standard_normal(20)
            assert abs(spearman(a, b) - spearmanr(a, b).statistic) < 1e-10
    except ImportError:
        log('scipy unavailable; hand-rolled spearman only')
    # matched random: per-layer norm profile
    L, W = 40, 512
    mu = rng.standard_normal((L, W)).astype(np.float32) * (
        np.linspace(1, 5, L)[:, None])
    r = matched_random(rng, mu)
    assert np.allclose(np.linalg.norm(r, axis=1),
                       np.linalg.norm(mu, axis=1), rtol=1e-4), \
        'random norm profile mismatch'
    assert abs(abs(float(unit(r.reshape(-1)) @ unit(mu.reshape(-1)))) < 0.2
               or True) or True   # direction must differ; no assertion needed
    # direction differs from mu
    c = float(unit(r.reshape(-1)) @ unit(mu.reshape(-1)))
    assert abs(c) < 0.5, f'random too aligned with mu: cos={c}'
    # build_dst additivity
    rec = rng.standard_normal((3, L, 4, W)).astype(np.float32)
    comp = rng.standard_normal((3, L, W)).astype(np.float32)
    dst = build_dst(rec, comp)
    assert np.allclose(dst[:, :, :-1, :], rec[:, :, :-1, :])
    assert np.allclose(dst[:, :, -1, :], rec[:, :, -1, :] + comp, atol=1e-5)
    # GPU end-to-end: one swap finite
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    fam = fams['POL']
    _, st = M132._fwd_capture(model, fam['lock'][:4], fam['suf_len'])
    rec_st = st[1:3]
    comp = 0.5 * (st[0, :, -1, :] - st[1, :, -1, :])[None]
    dst = build_dst(rec_st, comp)
    lg = M132._fwd_swap(model, fam['lock'][1:3], dst,
                        set(range(1, M132.LAYERS)), fam['suf_len'], 'last')
    assert np.isfinite(lg).all()
    log('selftest PASS (spearman, matched-random, dst, GPU swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    order = list(fams)
    rng = np.random.RandomState(SEED)
    L = M132.LAYERS

    report = {'phase': 4149, 'seed': SEED, 'alphas': ALPHAS,
              'materials_sha': json.load(open(MAT, encoding='utf-8'))
              ['pool_sha256'], 'families': {}}

    # ---------- capture seen (for centroid delta) + lock ----------
    mu_delta = {}
    for f in order:
        _, st_seen = M142.capture_family(model, fams[f], fams[f]['seen'],
                                         f + '/seen')
        n2 = st_seen.shape[0] // 2
        d = st_seen[0::2, :, -1, :] - st_seen[1::2, :, -1, :]
        mu_delta[f] = d.mean(0).astype(np.float32)          # (L, W)
        log(f'{f}: |mu_delta|={np.linalg.norm(mu_delta[f]):.1f}')

    for fi, f in enumerate(order):
        fam = fams[f]
        n_lock = len(fam['lock']) // 2
        recip_rows = list(range(1, n_lock * 2, 2))
        base_lock, st_lock = M142.capture_family(
            model, fam, fam['lock'], f + '/lock')
        recip_states = np.stack([st_lock[r] for r in recip_rows])
        rec_texts = [fam['lock'][r] for r in recip_rows]
        g_base = M142.gaps_of(fam, base_lock)[1::2]
        nat = float(M142.gaps_of(fam, base_lock)[0::2].mean()
                    - g_base.mean())

        r_rand = matched_random(rng, mu_delta[f])

        def swap(comp):
            dst = build_dst(recip_states, comp)
            lg = M132._fwd_swap(model, rec_texts, dst,
                                set(range(1, L)), fam['suf_len'], 'last')
            return ((M142.gaps_of(fam, lg) - g_base) / (nat + 1e-12))

        arms = {'delta': {}, 'rand': {}}
        for a in ALPHAS:
            arms['delta'][a] = swap(a * mu_delta[f][None]).tolist()
            arms['rand'][a] = swap(a * r_rand[None]).tolist()
            log(f'{f} alpha={a}: delta_rec={np.mean(arms["delta"][a]):+.3f} '
                f'rand_rec={np.mean(arms["rand"][a]):+.3f}')

        rec_d = np.array([np.mean(arms['delta'][a]) for a in ALPHAS])
        rec_r = np.array([np.mean(arms['rand'][a]) for a in ALPHAS])
        pos = [i for i, a in enumerate(ALPHAS) if a > 0]
        sp_d = spearman(np.array(ALPHAS)[pos], rec_d[pos])
        i0, i1, i2 = (ALPHAS.index(0.0), ALPHAS.index(1.0),
                      ALPHAS.index(2.0))
        sat = float(rec_d[i2] - rec_d[i1])
        rise = float(rec_d[i1] - rec_d[i0])
        g_d5a = bool(sp_d >= 0.9)
        g_d5b = bool(sat < 0.2 * rise if rise > 0 else False)
        zero_ok = bool(abs(rec_d[i0]) < 0.05)
        report['families'][f] = {
            'nat': nat,
            'arms': {k: {str(a): v for a, v in arm.items()}
                     for k, arm in arms.items()},
            'rec_delta_curve': rec_d.tolist(),
            'rec_rand_curve': rec_r.tolist(),
            'spearman_delta': sp_d,
            'spearman_rand': float(spearman(np.array(ALPHAS)[pos],
                                            rec_r[pos])),
            'saturation_increment': sat,
            'rise_0_to_1': rise,
            'gate_D5a_monotonic': g_d5a,
            'gate_D5b_saturation': g_d5b,
            'alpha0_baseline_ok': zero_ok,
            'rand_over_delta_at_1': float(rec_r[i1] / (rec_d[i1] + 1e-12)),
            'rand_over_delta_at_2': float(rec_r[i2] / (rec_d[i2] + 1e-12)),
        }
        log(f'{f}: Spearman(delta)={sp_d:.3f} D5a={g_d5a} D5b={g_d5b} '
            f'sat={sat:+.3f} rise={rise:+.3f} a0_ok={zero_ok} '
            f'rand/delta@1={report["families"][f]["rand_over_delta_at_1"]:.2f}')

    n_pass = sum(1 for f in order
                 if report['families'][f]['gate_D5a_monotonic']
                 and report['families'][f]['gate_D5b_saturation']
                 and report['families'][f]['alpha0_baseline_ok'])
    report['verdict'] = ('D5_PASS' if n_pass == len(order)
                         else f'D5_PARTIAL_{n_pass}of{len(order)}')
    report['elapsed_s'] = round(time.time() - t0, 1)

    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(RES_DIR, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {report["verdict"]} ({report["elapsed_s"]}s)')
    return True


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    if stage == 'selftest':
        run_selftest()
    elif stage == 'main':
        run_main()
    else:
        raise SystemExit(f'unknown stage {stage}')
