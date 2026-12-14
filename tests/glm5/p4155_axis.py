"""P4155 - axis-specificity direct verdict (glm4-9b + qwen3-14b).

Deterministic single-axis injections: PC1 (tail-slice tangent-space leading
axis) and mu_delta (family difference centroid, P4149 parity), equal-norm
dose grids; cumulative axis-mixture curve u_m (first m axes, equal weight);
random-tangent replication and full-swap reference. See PREREG_v1.md.
GPU serial: --stage main --model glm, then --model qwen, then --stage judge.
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
import p4132_syn_ladder as M132     # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402
import p4141_head_stage_c as M141   # noqa: E402
import p4129_dirfamily2 as M29      # noqa: E402
import p4153_manifold as M153       # noqa: E402  (pca_subspace, unit, spearman)

M130.SUF_LEN = 1
SEED = 20261218
LAYERS = M130.LAYERS
LAST = LAYERS - 1
LASTCOL_GLM = 0            # glm SUF_LEN=1 -> last col index 0
RES = os.path.join(HERE, 'result', 'p4155_axis')
ALPHAS = [0.25, 0.5, 1.0, 2.0]
CUM_M = [2, 4, 8, 16, 999]  # 999 -> k (resolved at runtime)
N_SEED_RAND = 4
CHUNK = 40

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines(tag):
    with open(os.path.join(RES, f'{tag}_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def cum_direction(U_t, m):
    """Equal-weight mixture of first m axes, unit norm."""
    m = min(m, U_t.shape[1])
    u = U_t[:, :m].sum(1)
    return M153.unit(u).astype(np.float32)


def unit(v):
    return M153.unit(v)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # u_m: unit norm + lives in tangent span
    Q, _ = np.linalg.qr(rng.standard_normal((64, 12)))
    for m in (1, 2, 5, 12):
        u = cum_direction(Q, m)
        assert abs(np.linalg.norm(u) - 1.0) < 1e-5, f'u_{m} not unit'
        proj = Q @ Q.T @ u
        assert np.allclose(proj, u, atol=1e-5), f'u_{m} not in span'
    # spearman sanity
    assert abs(M153.spearman(np.arange(5.0), np.arange(5.0) ** 2) - 1.0) < 1e-9
    # GPU glm: one PC1-style swap finite
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    fr = M141.build_frames()['T_ref']
    aid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    lg, st = M130._fwd_capture(model, fr['texts'][:6])
    rec_st = st[1:4].copy()
    u = unit(rng.standard_normal(st.shape[-1])).astype(np.float32)
    prof = np.linalg.norm(st[0, :, 0, :] - st[1, :, 0, :], axis=1)
    comp = (1.0 * prof)[:, None] * u[None, :]
    dst = rec_st.copy()
    dst[:, :, 0, :] += comp[0][None]
    lg2 = M130._fwd_swap(model, fr['texts'][1:4], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all()
    log('selftest glm PASS (u_m, spearman, GPU swap finite)')
    M130.SUF_LEN = 1
    # GPU qwen: additive last-col swap finite
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    pool = json.load(open(M142.MAT, encoding='utf-8'))['pool']
    fam = M142.build_family_materials(pool, qm.tok)['TENSE']
    sl = fam['suf_len']
    _, stq = M132._fwd_capture(qm, fam['lock'][:4], sl)
    dstq = stq[1:4].copy()
    uq = unit(rng.standard_normal(stq.shape[-1])).astype(np.float32)
    profq = np.linalg.norm(stq[0, :, -1, :] - stq[1, :, -1, :], axis=1)
    compq = (1.0 * profq)[:, None] * uq[None, :]
    dstq[:, :, -1, :] += compq[0][None]
    lgq = M132._fwd_swap(qm, fam['lock'][1:4], dstq,
                         set(range(1, M132.LAYERS)), sl, 'last')
    assert np.isfinite(lgq).all()
    log(f'selftest qwen PASS (suf_len={sl}, additive last-col finite)')
    return True


def run_arms(rec_st, don_st, U_t, prof, mu_delta, model, rec_texts,
             swap_fn, restore, tag, W_lastcol):
    """Run all arms; return dict arm -> list of per-sentence restore."""
    rng = np.random.RandomState(SEED + 7)
    n2 = rec_st.shape[0]
    arms = {}

    def inject(comp):
        dst = rec_st.copy()
        dst[:, :, W_lastcol, :] += comp
        return swap_fn(rec_texts, dst)

    k = U_t.shape[1]
    # PC1 dose grid
    for a in ALPHAS:
        comp = np.repeat(
            (a * prof[None, :, None] * U_t[:, 0][None, None, :]), n2,
            axis=0)
        arms[f'PC1@{a}'] = restore(inject(comp))
        log(f'{tag} PC1@{a}: {arms[f"PC1@{a}"]:+.3f}')
    # mu_delta dose grid (per-layer direction, P4149 parity)
    for a in ALPHAS:
        comp = np.repeat(a * mu_delta[None], n2, axis=0)
        arms[f'mu@{a}'] = restore(inject(comp))
        log(f'{tag} mu@{a}: {arms[f"mu@{a}"]:+.3f}')
    # cumulative mixture curve at alpha=1
    m_list = []
    for m in CUM_M:
        mm = min(m, k)
        if mm in m_list or mm < 2:
            continue
        m_list.append(mm)
        u = cum_direction(U_t, mm)
        comp = np.repeat(
            (1.0 * prof[None, :, None] * u[None, None, :]), n2, axis=0)
        arms[f'cum@{mm}'] = restore(inject(comp))
        log(f'{tag} cum@{mm}: {arms[f"cum@{mm}"]:+.3f}')
    # random tangent replication (4 seeds)
    rand_vals = []
    for s in range(N_SEED_RAND):
        a = rng.standard_normal(k).astype(np.float32)
        a /= np.linalg.norm(a)
        u = (a @ U_t.T).astype(np.float32)
        comp = np.repeat(
            (1.0 * prof[None, :, None] * u[None, None, :]), n2, axis=0)
        rand_vals.append(restore(inject(comp)))
    arms['rand_tan@1'] = float(np.mean(rand_vals))
    arms['rand_tan@1_per_seed'] = rand_vals
    log(f'{tag} rand_tan@1: {arms["rand_tan@1"]:+.3f}')
    # full donor swap
    arms['full'] = restore(swap_fn(rec_texts, don_st.copy()))
    log(f'{tag} full: {arms["full"]:+.3f}')
    return arms, m_list, k


def glm_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    report = {'phase': 4155, 'model': 'glm', 'seed': SEED,
              'alphas': ALPHAS, 'precheck': {}}

    aid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    tf = M141.build_frames()
    texts = tf['T_ref']['texts']
    n2 = len(texts) // 2
    don_rows = list(range(0, len(texts), 2))
    rec_rows = list(range(1, len(texts), 2))
    lg_base, st = M130._fwd_capture(model, texts)
    g = lg_base[:, aid].mean(1) - lg_base[:, bid].mean(1)
    y = np.array(tf['T_ref']['y'])
    nat = float(g[y == 1].mean() - g[y == -1].mean())
    g_rec_base = float(g[rec_rows].mean())
    report['precheck'] = {'nat_logit': nat,
                          'pass': bool(nat >= 0.3)}
    log(f'precheck glm TENSE: nat={nat:+.3f}')
    if nat < 0.3:
        report['verdict'] = 'PRECHECK_ABORT'
        os.makedirs(RES, exist_ok=True)
        json.dump(report, open(os.path.join(RES, 'report_axis_glm.json'),
                               'w', encoding='utf-8'), indent=1, default=bool)
        save_lines('glm')
        return False

    # tangent difference set T1..T5
    ttexts = []
    for i in range(1, 6):
        ttexts.extend(tf[f'T{i}']['texts'])
    _, st_t = M130._fwd_capture(model, ttexts)
    pairs = []
    off = 0
    for i in range(1, 6):
        m = len(tf[f'T{i}']['texts']) // 2
        pairs.append(st_t[off:off + 2 * m:2] - st_t[off + 1:off + 2 * m:2])
        off += 2 * m
    D = np.concatenate(pairs, 0)                    # (n_d, L, 1, W)
    D_last = D[:, LAST, 0, :]
    U_t, U_n, pc1_share, k = M153.pca_subspace(D_last, 0.90)
    prof = np.linalg.norm(D[:, :, 0, :], axis=2).mean(0)
    mu_delta = D[:, :, 0, :].mean(0)                # (L, W)
    log(f'glm tangent PCA k={k} PC1_share={pc1_share:.3f}')

    # offline: mu_delta energy in PC basis
    c = mu_delta[LAST] @ U_t                        # (k,)
    e = c ** 2
    energy = {'pc1_share_of_mu': float(e[0] / (np.linalg.norm(mu_delta[LAST]) ** 2 + 1e-12)),
              'cum_energy_top': [float(x) for x in
                                 np.cumsum(e) / (np.linalg.norm(mu_delta[LAST]) ** 2 + 1e-12)],
              'k': int(k)}
    report['offline_mu_energy'] = energy
    log(f'glm mu_delta PC1 share={energy["pc1_share_of_mu"]:.3f}')

    rec_st = st[rec_rows]
    don_st = st[don_rows]
    rec_texts = [texts[r] for r in rec_rows]

    def swap_fn(rt, dst):
        outs = []
        for i in range(0, len(rt), CHUNK):
            outs.append(M130._fwd_swap(model, rt[i:i + CHUNK],
                                       dst[i:i + CHUNK],
                                       set(range(1, LAYERS)), 'last'))
        return np.concatenate(outs, 0)

    def restore(lg_after):
        g2 = lg_after[:, aid].mean(1) - lg_after[:, bid].mean(1)
        return float((g2.mean() - g_rec_base) / nat)

    arms, m_list, kk = run_arms(rec_st, don_st, U_t, prof, mu_delta,
                                model, rec_texts, swap_fn, restore,
                                'glm', 0)
    report['arms'] = arms
    report['k'] = int(kk)
    report['cum_m_list'] = m_list
    report['pc1_share'] = pc1_share
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    json.dump(report, open(os.path.join(RES, 'report_axis_glm.json'),
                           'w', encoding='utf-8'), indent=1, default=bool)
    save_lines('glm')
    log(f'glm main done ({report["elapsed_s"]}s)')
    return True


def qwen_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    model = Engine()
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    fam = M142.build_family_materials(mat['pool'], model.tok)['TENSE']
    sl = fam['suf_len']
    report = {'phase': 4155, 'model': 'qwen', 'seed': SEED,
              'alphas': ALPHAS, 'materials_sha': mat['pool_sha256'],
              'precheck': {}}
    # seen difference set
    _, st_seen = M142.capture_family(model, fam, fam['seen'], 'TENSE/seen')
    n_s = st_seen.shape[0] // 2
    D = st_seen[0::2] - st_seen[1::2]               # (n_d, L, sl, W)
    D_last = D[:, LAST, -1, :]
    U_t, U_n, pc1_share, k = M153.pca_subspace(D_last, 0.90)
    prof = np.linalg.norm(D[:, :, -1, :], axis=2).mean(0)
    mu_delta = D[:, :, -1, :].mean(0)
    log(f'qwen tangent PCA k={k} PC1_share={pc1_share:.3f} '
        f'(n_d={n_s})')
    c = mu_delta[LAST] @ U_t
    e = c ** 2
    nn2 = float(np.linalg.norm(mu_delta[LAST]) ** 2 + 1e-12)
    report['offline_mu_energy'] = {
        'pc1_share_of_mu': float(e[0] / nn2),
        'cum_energy_top': [float(x) for x in np.cumsum(e) / nn2],
        'k': int(k)}
    log(f'qwen mu_delta PC1 share={report["offline_mu_energy"]["pc1_share_of_mu"]:.3f}')

    # lock recipients
    texts = fam['lock']
    n2 = len(texts) // 2
    don_rows = list(range(0, len(texts), 2))
    rec_rows = list(range(1, len(texts), 2))
    base_lg, st = M142.capture_family(model, fam, texts, 'TENSE/lock')
    gaps = M142.gaps_of(fam, base_lg)
    nat = float(gaps[don_rows].mean() - gaps[rec_rows].mean())
    g_rec_base = float(gaps[rec_rows].mean())
    report['precheck'] = {'nat_logit': nat, 'n_recip': n2,
                          'pass': bool(nat >= 0.3)}
    log(f'precheck qwen TENSE: nat={nat:+.3f} n_recip={n2}')
    if nat < 0.3:
        report['verdict'] = 'PRECHECK_ABORT'
        os.makedirs(RES, exist_ok=True)
        json.dump(report, open(os.path.join(RES, 'report_axis_qwen.json'),
                               'w', encoding='utf-8'), indent=1,
                  default=bool)
        save_lines('qwen')
        return False

    rec_st = st[rec_rows]
    don_st = st[don_rows]
    rec_texts = [texts[r] for r in rec_rows]

    def swap_fn(rt, dst):
        outs = []
        for i in range(0, len(rt), CHUNK):
            outs.append(M132._fwd_swap(model, rt[i:i + CHUNK],
                                       dst[i:i + CHUNK],
                                       set(range(1, M132.LAYERS)), sl,
                                       'last'))
        return np.concatenate(outs, 0)

    def restore(lg_after):
        g2 = M142.gaps_of(fam, lg_after)
        return float((g2.mean() - g_rec_base) / nat)

    arms, m_list, kk = run_arms(rec_st, don_st, U_t, prof, mu_delta,
                                model, rec_texts, swap_fn, restore,
                                'qwen', sl - 1)
    report['arms'] = arms
    report['k'] = int(kk)
    report['cum_m_list'] = m_list
    report['pc1_share'] = pc1_share
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    json.dump(report, open(os.path.join(RES, 'report_axis_qwen.json'),
                           'w', encoding='utf-8'), indent=1, default=bool)
    save_lines('qwen')
    log(f'qwen main done ({report["elapsed_s"]}s)')
    return True


def judge():
    rg = json.load(open(os.path.join(RES, 'report_axis_glm.json'),
                        encoding='utf-8'))
    rq = json.load(open(os.path.join(RES, 'report_axis_qwen.json'),
                        encoding='utf-8'))
    out = {'phase': 4155, 'models': {}, 'gates': {}}
    for tag, r in (('glm', rg), ('qwen', rq)):
        if r.get('verdict') == 'PRECHECK_ABORT':
            out['models'][tag] = {'aborted': True}
            continue
        a = r['arms']
        full = a['full']
        k = r['k']
        pc1_curve = [a[f'PC1@{x}'] for x in ALPHAS]
        cum_curve = [(m, a[f'cum@{m}']) for m in r['cum_m_list']]
        rho_pc1 = M153.spearman(np.array(ALPHAS), np.array(pc1_curve))
        rho_cum = M153.spearman(np.array([m for m, _ in cum_curve]),
                                np.array([v for _, v in cum_curve]))
        out['models'][tag] = {
            'full': full, 'k': k,
            'PC1@1': a['PC1@1.0'], 'mu@1': a['mu@1.0'],
            'rand_tan@1': a['rand_tan@1'],
            'pc1_dose_curve': pc1_curve, 'rho_pc1_dose': float(rho_pc1),
            'cum_curve': cum_curve, 'rho_cum': float(rho_cum),
            'pc1_over_full': a['PC1@1.0'] / max(full, 1e-9),
            'mu_over_full': a['mu@1.0'] / max(full, 1e-9),
            'rand_over_full': a['rand_tan@1'] / max(full, 1e-9),
            'selfconsistency': (a['rand_tan@1'] /
                                (a['PC1@1.0'] / k + 1e-12))}
        out['gates'][tag] = {
            'A0_mu_ge_0.5full': bool(a['mu@1.0'] >= 0.5 * full),
            'A0_rand_le_0.15full': bool(a['rand_tan@1'] <= 0.15 * full),
            'A1_PC1_ge_0.5full': bool(a['PC1@1.0'] >= 0.5 * full),
            'A2_dose_monotonic': bool(rho_pc1 >= 0.9),
            'A3_dilution': bool(rho_cum <= -0.8),
            'A3_flat': bool(abs(rho_cum) < 0.5)}
    v = {}
    for tag in ('glm', 'qwen'):
        if tag in out['gates']:
            v[tag] = out['gates'][tag]
    if len(v) == 2:
        a1_all = all(g['A1_PC1_ge_0.5full'] for g in v.values())
        dil = any(g['A3_dilution'] for g in v.values())
        flat = any(g['A3_flat'] for g in v.values())
        mu_all = all(g['A0_mu_ge_0.5full'] for g in v.values())
        if a1_all and dil:
            verdict = 'AXIS_DOMINANT_PC1'
        elif a1_all and flat:
            verdict = 'AXIS_SET_DISTRIBUTED'
        elif (not a1_all) and mu_all:
            verdict = 'AXIS_CENTROID_NOT_PC1'
        else:
            verdict = 'AXIS_CONTRADICTION'
    else:
        verdict = 'PARTIAL_ABORT'
    out['verdict'] = verdict
    json.dump(out, open(os.path.join(RES, 'report_verdict.json'), 'w',
                        encoding='utf-8'), indent=1, default=bool)
    print(json.dumps(out, indent=1, default=bool))
    return True


if __name__ == '__main__':
    argv = sys.argv
    stage = argv[argv.index('--stage') + 1] if '--stage' in argv \
        else 'selftest'
    if stage == 'selftest':
        ok = run_selftest()
    elif stage == 'main':
        model = argv[argv.index('--model') + 1]
        ok = glm_main() if model == 'glm' else qwen_main()
    elif stage == 'judge':
        ok = judge()
    else:
        raise SystemExit(f'unknown stage {stage}')
    sys.exit(0 if ok else 1)
