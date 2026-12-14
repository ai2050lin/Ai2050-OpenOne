"""P4153 - manifold-position hypothesis direct test (glm4-9b).

Stage A: tail-state manifold geometry (PCA spectrum, participation dim,
kNN density) on family state pools. Stage B: tangent vs normal minimal
intervention -- equal-norm, per-layer norm-profile-matched displacements
sampled inside (tangent) or orthogonal to (normal) the family difference
PCA subspace; full-space random and real-donor controls. See PREREG_v1.md.
Discipline: prereg frozen 2026-12-14 01:15; logit-domain displacement
readout (after-base)/nat; roots anchored to __file__.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130     # noqa: E402
import p4141_head_stage_c as M141   # noqa: E402
import p4129_dirfamily2 as M29      # noqa: E402
import p4137_head_atlas_b as M137   # noqa: E402

M130.SUF_LEN = 1
SEED = 20261216
LAYERS = M130.LAYERS
LAST = LAYERS - 1
RES = os.path.join(HERE, 'result', 'p4153_manifold')
PRECHECK_NAT = 0.3
PRECHECK_SIGN = 0.8
VAR_KEEP = 0.90
N_SEED = 8
ALPHAS = [0.25, 0.5, 1.0, 2.0]
N_BOOT = 2000
CHUNK = 40
KNN_K = 8

PLACES = ['the shed', 'the yard', 'the barn', 'the field']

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


def build_num_family():
    """NUM family: was/were backup template x 20 nouns x 4 places."""
    nouns = [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]]
    plmap = {'mouse': 'mice', 'wolf': 'wolves', 'goose': 'geese'}
    frames = {}
    for pi, p in enumerate(PLACES):
        texts, ys = [], []
        for n in nouns:
            npl = plmap.get(n, n + 's')
            texts.append(
                f'The keeper said that the {n} was resting in {p}.')
            ys.append(1)
            texts.append(
                f'The keeper said that the {npl} were resting in {p}.')
            ys.append(-1)
        frames[f'P{pi}'] = {'texts': texts, 'y': ys}
    return frames


def gaps_of(lg, aid, bid):
    return lg[:, aid].mean(1) - lg[:, bid].mean(1)


def pca_subspace(D, var_keep):
    """Return (U_t (W,k), U_n (W,W-k)) orthonormal, cols = subspace basis."""
    Dh = D - D.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(Dh, full_matrices=True)
    lam = s ** 2
    cum = np.cumsum(lam) / (lam.sum() + 1e-12)
    k = int(np.searchsorted(cum, var_keep) + 1)
    k = min(k, Dh.shape[0])
    return vt[:k].T.copy(), vt[k:].T.copy(), float(lam[0] / lam.sum()), k


def sample_dirs(rng, U_t, U_n, n):
    """n unit directions (n, W): first floor(n/2) tangent, rest normal."""
    W = U_t.shape[0]
    n_t = n // 2
    out = np.empty((n, W), dtype=np.float32)
    if n_t > 0:
        a = rng.standard_normal((n_t, U_t.shape[1])).astype(np.float32)
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        out[:n_t] = a @ U_t.T
    if n - n_t > 0:
        b = rng.standard_normal((n - n_t, U_n.shape[1])).astype(np.float32)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        out[n_t:] = b @ U_n.T
    return out


def build_dst(rec_st, comp):
    """rec_st (n, L, 1, W); comp (n, L, W) -> last-col additive."""
    dst = rec_st.copy()
    dst[:, :, 0, :] += comp
    return dst.astype(np.float32)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # 1. PCA subspace structure
    D = rng.standard_normal((120, 64)).astype(np.float32) * \
        np.linspace(1, 8, 64)[None, :]
    U_t, U_n, pc1, k = pca_subspace(D, 0.90)
    assert U_t.shape[1] == k and U_t.shape[0] == 64
    assert np.allclose(U_t.T @ U_t, np.eye(k), atol=1e-8)
    assert np.allclose(U_n.T @ U_n, np.eye(64 - k), atol=1e-8)
    assert np.allclose(U_t.T @ U_n, 0, atol=1e-8)
    assert pc1 < 0.5, 'synthetic check only; spectrum order ok'
    # tangent sample lives in span(U_t)
    d = sample_dirs(rng, U_t, U_n, 10)
    proj = d[:5] @ U_t @ U_t.T
    assert np.allclose(proj, d[:5], atol=1e-5), 'tangent not in span'
    proj_n = d[5:] @ U_n @ U_n.T
    assert np.allclose(proj_n, d[5:], atol=1e-5), 'normal not in span'
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
    # 2. per-layer norm profile match
    L, W = 8, 16
    prof = rng.uniform(0.5, 2.0, L).astype(np.float32)
    u = unit(rng.standard_normal(W)).astype(np.float32)
    comp = 1.0 * prof[:, None] * u[None, :]
    assert np.allclose(np.linalg.norm(comp, axis=1), prof, rtol=1e-5)
    # 3. restore displacement convention (synthetic)
    gg_after = rng.standard_normal(20)
    base = 0.3
    nat = 1.7
    rec = (gg_after - base) / nat
    assert np.allclose(rec, (gg_after - 0.3) / 1.7)
    # 4. GPU: swap with additive delta finite & different from zero-delta
    from kv_bf_glm9 import Engine
    model = Engine()
    fams = M141.build_frames()
    fr = fams['T_ref']
    aid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    texts = fr['texts'][:6]
    lg0, st = M130._fwd_capture(model, texts)
    rec_st = st[1:4].copy()
    rng2 = np.random.RandomState(1)
    # build a real orthonormal subspace at full hidden width
    Q, _ = np.linalg.qr(rng2.standard_normal((st.shape[-1], 16)))
    U_t16, U_n16 = Q[:, :8], Q[:, 8:]
    dirs = sample_dirs(rng2, U_t16, U_n16, 6)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-4)
    u0 = dirs[0]
    comp0 = (0.5 * np.linalg.norm(
        st[0, :, 0, :] - st[1, :, 0, :], axis=1))[:, None] * u0[None, :]
    dst = build_dst(rec_st, np.repeat(comp0[None], 3, axis=0))
    lg1 = M130._fwd_swap(model, texts[1:4], dst, set(range(1, LAYERS)),
                         'last')
    assert np.isfinite(lg1).all()
    g0 = gaps_of(lg0[1:4], aid, bid)
    g1 = gaps_of(lg1, aid, bid)
    assert not np.allclose(g0, g1), 'delta injection had zero effect'
    log('selftest PASS (pca subspaces, dirs, norm profile, restore, '
        'GPU swap finite + effective)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4153, 'seed': SEED, 'alphas': ALPHAS,
              'var_keep': VAR_KEEP, 'n_seed': N_SEED,
              'prereg': 'PREREG_v1.md 2026-12-14 01:15',
              'precheck': {}, 'geometry': {}, 'families': {}, 'gates': {}}

    # vocab roundtrip (raw leading-space forms, P4141 discipline)
    check_words = M29.PAST_W + M29.FUT_W + M137.ANIMALS[:10] + \
        M137.FOODS[:10]
    for w in check_words:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'vocab fail {w!r}'
    log(f'vocab roundtrip: {len(check_words)}/{len(check_words)} PASS')

    # ---------------- family specs ----------------
    specs = {}
    tf = M141.build_frames()
    specs['TENSE'] = {
        'measure': tf['T_ref'],
        'tangent_frames': [tf[f'T{i}'] for i in range(1, 6)],
        'A': M29.PAST_W, 'B': M29.FUT_W, 'token_ab': True}
    nf = build_num_family()
    specs['NUM'] = {
        'measure': nf['P0'],
        'tangent_frames': [nf[f'P{i}'] for i in range(1, 4)],
        'A': [' was'], 'B': [' were'], 'token_ab': True}

    def encode_ab(words):
        return (np.array([tok.encode(w, add_special_tokens=False)[0]
                          for w in words]))

    for f, sp in specs.items():
        sp['aid'] = encode_ab(sp['A'])
        sp['bid'] = encode_ab(sp['B'])

    # ---------------- precheck (measure frames) ----------------
    for f, sp in specs.items():
        texts = sp['measure']['texts']
        lg, _ = M130._fwd_capture(model, texts)
        g = gaps_of(lg, sp['aid'], sp['bid'])
        y = np.array(sp['measure']['y'])
        nat = float(g[y == 1].mean() - g[y == -1].mean())
        sc = float(np.mean(np.sign(g) == y))
        ok = nat >= PRECHECK_NAT   # PREREG note 1: sign gate demoted to log
        report['precheck'][f] = {'nat_logit': nat, 'sign_consistency': sc,
                                 'pass': bool(ok)}
        log(f'precheck {f}: nat={nat:+.3f} sign={sc:.2f} pass={ok}')
        if not ok:
            report['verdict'] = 'PRECHECK_ABORT'
            os.makedirs(RES, exist_ok=True)
            with open(os.path.join(RES, 'report_main.json'), 'w',
                      encoding='utf-8') as fh:
                json.dump(report, fh, indent=1, default=bool)
            return False
        sp['nat'] = nat

    # ---------------- Stage A: capture + geometry ----------------
    for f, sp in specs.items():
        texts = sp['measure']['texts']
        n2 = len(texts) // 2
        don_rows = list(range(0, len(texts), 2))
        rec_rows = list(range(1, len(texts), 2))
        lg_base, st_m = M130._fwd_capture(model, texts)
        g = gaps_of(lg_base, sp['aid'], sp['bid'])
        g_rec = g[rec_rows]
        g_rec_base = float(g[rec_rows].mean())
        sp.update({'texts_m': texts, 'don_rows': don_rows,
                   'rec_rows': rec_rows, 'st_m': st_m,
                   'g_rec': g_rec, 'g_rec_base': g_rec_base,
                   'n2': n2})
        # tangent difference set (exclude measure frame)
        ttexts, tlg, tst = [], None, []
        for tfr in sp['tangent_frames']:
            ttexts.extend(tfr['texts'])
        log(f'{f}: capture tangent frames ({len(ttexts)} sents)')
        _, st_t = M130._fwd_capture(model, ttexts)
        st_t_pairs = []
        off = 0
        for tfr in sp['tangent_frames']:
            m = len(tfr['texts']) // 2
            sd = st_t[off:off + 2 * m:2]
            sr = st_t[off + 1:off + 2 * m:2]
            st_t_pairs.append(sd - sr)
            off += 2 * m
        D = np.concatenate(st_t_pairs, 0)            # (n_d, L, 1, W)
        sp['D_full'] = D.astype(np.float32)
        D_last = D[:, LAST, 0, :]                    # (n_d, W)
        U_t, U_n, pc1_share, k = pca_subspace(D_last, VAR_KEEP)
        sp['U_t'], sp['U_n'] = U_t, U_n
        prof = np.linalg.norm(D[:, :, 0, :], axis=2).mean(0)   # (L,)
        sp['prof'] = prof
        log(f'{f}: tangent PCA k={k}/{D_last.shape[1]} '
            f'PC1_share={pc1_share:.3f} |prof|[L-1]={prof[LAST]:.2f}')

        # geometry of the family state pool (measure frame states)
        pool = st_m[:, LAST, 0, :]                   # (2*n2, W)
        pool_c = pool - pool.mean(0, keepdims=True)
        u_, s_, vt_ = np.linalg.svd(pool_c, full_matrices=False)
        lam_ = s_ ** 2
        pi90 = float(lam_.cumsum().searchsorted(0.9 * lam_.sum()) + 1)
        evr10 = (lam_[:10] / lam_.sum()).tolist()
        # kNN density for recipients
        dmat = np.linalg.norm(pool[:, None, :] - pool[None, :, :], axis=2)
        np.fill_diagonal(dmat, np.inf)
        kk = min(KNN_K, pool.shape[0] - 1)
        knn = np.sort(dmat, axis=1)[:, :kk].mean(1)
        knn_rec = knn[rec_rows]
        amp = np.abs(g_rec - np.median(g[don_rows]))
        rho = spearman(knn_rec, amp)
        report['geometry'][f] = {
            'pool_n': int(pool.shape[0]),
            'participation_dim_90': pi90,
            'eig_ratio_top10': [float(x) for x in evr10],
            'knn_mean_recip': float(knn_rec.mean()),
            'spearman_knn_vs_gap_amp': float(rho),
            'tangent_k': int(k), 'tangent_PC1_share': pc1_share,
            'tangent_d_n': int(D.shape[0])}
        log(f'{f}: pool dim90={pi90} PC1={evr10[0]:.3f} '
            f'rho(knn,amp)={rho:+.3f}')

    # ---------------- Stage B: interventions ----------------
    all_layers = set(range(1, LAYERS))

    def swap_batch(sp, texts, dst, chunk=CHUNK):
        outs = []
        for i in range(0, len(texts), chunk):
            outs.append(M130._fwd_swap(
                model, texts[i:i + chunk], dst[i:i + chunk],
                all_layers, 'last'))
            done = min(i + chunk, len(texts))
            log(f'  swap {done}/{len(texts)}')
        return np.concatenate(outs, 0)

    for f, sp in specs.items():
        texts = sp['texts_m']
        rec_rows = sp['rec_rows']
        rec_st = sp['st_m'][rec_rows]                # (n2, L, 1, W)
        n2 = sp['n2']
        aid, bid, nat = sp['aid'], sp['bid'], sp['nat']
        g_rec_base = sp['g_rec_base']
        rec_texts = [texts[r] for r in rec_rows]
        don_st = sp['st_m'][sp['don_rows']]          # (n2, L, 1, W)

        def restore_val(lg):
            gg = gaps_of(lg, aid, bid)
            return float((gg.mean() - g_rec_base) / nat)

        per_sentence = {}

        # donor arm (per-pair real difference)
        dst_don = build_dst(rec_st, (don_st[:, :, 0, :] -
                                     rec_st[:, :, 0, :]))
        lg = swap_batch(sp, rec_texts, dst_don)
        per_sentence['donor'] = ((gaps_of(lg, aid, bid) - g_rec_base)
                                 / nat).tolist()
        full_val = restore_val(lg)
        log(f'{f}: donor(full)={full_val:+.3f}')

        # direction arms: per recipient x N_SEED dirs, alpha grid
        arms = {'tan': {}, 'norm': {}, 'rand': {}}
        dirs_tan = sample_dirs(rng, sp['U_t'], sp['U_n'],
                               2 * N_SEED)[:N_SEED]      # (n_seed, W)
        dirs_norm = sample_dirs(rng, sp['U_t'], sp['U_n'],
                                2 * N_SEED)[N_SEED:]
        dirs_rand = unit(rng.standard_normal(
            (N_SEED, sp['st_m'].shape[-1])).astype(np.float32))
        prof = sp['prof']                                # (L,)
        for arm, dirs in (('tan', dirs_tan), ('norm', dirs_norm),
                          ('rand', dirs_rand)):
            for a in ALPHAS:
                comps = []
                for s_i in range(N_SEED):
                    c = a * prof[None, :, None] * \
                        dirs[s_i][None, None, :]     # (1, L, W)
                    comps.append(np.repeat(c, n2, axis=0))
                comp_all = np.concatenate(comps, 0)      # (n_seed*n2, L, W)
                dst = build_dst(np.repeat(rec_st, N_SEED, axis=0),
                                comp_all)
                t_texts = rec_texts * N_SEED
                lg = swap_batch(sp, t_texts, dst)
                gg = gaps_of(lg, aid, bid).reshape(N_SEED, n2)
                rec_mat = (gg - g_rec_base) / nat
                arms[arm][a] = rec_mat                   # (n_seed, n2)
                log(f'{f} {arm} a={a}: mean={rec_mat.mean():+.3f}')
        report['families'][f] = {
            'nat_logit': nat, 'g_rec_base': g_rec_base,
            'full_displacement': full_val,
            'per_sentence_donor': per_sentence['donor'],
            'arms': {arm: {str(a): v.tolist() for a, v in armv.items()}
                     for arm, armv in arms.items()}}

        # ---------------- gates ----------------
        i1 = ALPHAS.index(1.0)
        tan1, norm1 = arms['tan'][i1], arms['norm'][i1]
        rand1 = arms['rand'][i1]
        diffs = (tan1 - norm1).reshape(-1)               # paired by cell
        boots = [float(rng.choice(diffs, len(diffs)).mean())
                 for _ in range(N_BOOT)]
        ci_lo = float(np.percentile(boots, 2.5))
        gate_m1 = bool(ci_lo > 0.1 * max(full_val, 1e-9))
        gate_m2 = bool(tan1.mean() >= 0.5 * full_val)
        gate_m3 = bool(abs(rand1.mean()) <= 0.1 * max(full_val, 1e-9))
        rho_g = report['geometry'][f]['spearman_knn_vs_gap_amp']
        gate_m4 = bool(abs(rho_g) >= 0.3)
        report['gates'][f] = {
            'M1_ci_lo': ci_lo, 'M1_tan_minus_norm': float(diffs.mean()),
            'M1_pass': gate_m1,
            'M2_tan_over_full': float(tan1.mean() /
                                      max(full_val, 1e-9)),
            'M2_pass': gate_m2,
            'M3_rand_over_full': float(rand1.mean() /
                                       max(full_val, 1e-9)),
            'M3_pass': gate_m3,
            'M4_rho': float(rho_g), 'M4_pass': gate_m4}
        log(f'{f}: GATES M1={gate_m1}(ci_lo={ci_lo:+.3f}) '
            f'M2={gate_m2} M3={gate_m3} M4={gate_m4}')

    # verdict
    ok_frames = [f for f in specs
                 if report['gates'][f]['M1_pass']]
    m2_frames = [f for f in specs if report['gates'][f]['M2_pass']]
    if len(ok_frames) == len(specs) and len(m2_frames) == len(specs):
        verdict = 'MANIFOLD_POSITION_SUPPORTED'
    elif len(ok_frames) == len(specs):
        verdict = 'MANIFOLD_POSITION_PARTIAL'
    else:
        tan_means = {f: report['families'][f]['arms']['tan']['1.0']
                     for f in specs}
        all_zero = all(abs(np.array(v).mean()) <
                       0.1 * report['families'][f]['full_displacement']
                       for f, v in tan_means.items())
        verdict = ('MANIFOLD_STRONG_POSITION' if all_zero
                   else 'MANIFOLD_REJECTED')
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {verdict} ({report["elapsed_s"]}s)')
    return True


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    if stage == 'selftest':
        ok = run_selftest()
    elif stage == 'main':
        ok = run_main()
    else:
        raise SystemExit(f'unknown stage {stage}')
    sys.exit(0 if ok else 1)
