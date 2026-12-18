# -*- coding: utf-8 -*-
"""P4279 跨臂残差主轴普查:传播固有轴普遍性(零 GPU).

19 臂残差态(P4275 冻结)全算 top-PC,两两 cos 矩阵+库方向对齐+高斯 null;
dose0.25 三 rem 臂+六 inj 臂=留出盲预测(H1/H2).
PREREG: tests/glm5/result/p4279_pcaxis/PREREG_v1.md (sha 5ef6ec17...)
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4279_pcaxis')
P4275D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
P4277D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4277_residual')
P4266D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')

FAMS = ['家电', '乐器', '服装']
DIRS3 = ['Vpr3', 'Vsh4', 'Vpr1']
DOSES = [0.25, 0.5, 1.0]
SEED = 4279
LOGF = os.path.join(RES, 'run_log.txt')

def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def armkey(kind, dk, dose):
    return '%s_%s_d%s' % (kind, dk, ('%s' % dose).replace('.', 'p'))

def load_everything():
    import p4271_signature as P71
    import p4266_reset as P66
    import p4077_gemmascale as P77
    import p4275_collateral as P75
    _, e2g, es = P77.cloze_rows()
    W7, norm_w, eps, cids = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(es, e2g)
    Z = dict(np.load(os.path.join(P4275D, 'states_final.npz')).items())
    hf0 = Z['hfA0'].astype(np.float64)
    fam = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    h31 = np.load(os.path.join(P4266D, 'captures_A0.npz'))[
        'h31'].astype(np.float64)
    dirs = P75.load_dirs(hf0.shape[1])
    return P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, fam, \
        h31, dirs

def top_pc(X):
    """Top principal axis of row-centered X, unit norm."""
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[0] / np.linalg.norm(Vt[0])

def make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, m0, fam):
    def prof(delta, base):
        m1 = P71.margins_from_h(base[rows] + delta[rows], W7, norm_w,
                                eps, gcol)
        m0b = P71.margins_from_h(base[rows], W7, norm_w, eps, gcol)
        dm = m1 - m0b
        return {g: float(dm[fam[g]].mean()) for g in FAMS}
    return prof

# ---------------- selftest ----------------
def run_selftest():
    log('selftest start')
    P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, fam, h31, \
        dirs = load_everything()

    # trap-A: cos sign symmetry + |cos(pc,-pc)|=1
    rng = np.random.default_rng(1)
    v = rng.standard_normal(64)
    v /= np.linalg.norm(v)
    assert abs(abs(float(v @ (-v))) - 1.0) < 1e-12, 'trap-A cos symmetry'

    # trap-B: PC0 of rem_Vpr1_d1p0 reproduces frozen P4277 pc0.npy
    pc0_ref = np.load(os.path.join(P4277D, 'pc0.npy')).astype(np.float64)
    sig_u = dirs['Vpr1']
    c = h31 @ sig_u
    sig = -c[:, None] * sig_u[None, :]
    dt = Z['rem_Vpr1_d1p0'].astype(np.float64)
    d_res = (dt - hf0) - sig
    pc = top_pc(d_res)
    cb = abs(float(pc @ pc0_ref))
    assert cb > 1 - 1e-9, f'trap-B PC0 mismatch cos={cb}'

    # trap-C: Gaussian null scale ~ 1/sqrt(d), well below 0.05
    g1 = np.random.default_rng(2).standard_normal((252, 2560))
    g2 = np.random.default_rng(3).standard_normal((252, 2560))
    nc = abs(float(top_pc(g1) @ top_pc(g2)))
    assert nc < 0.05, f'trap-C null alignment too high {nc}'

    # trap-D: seed determinism
    a = np.random.default_rng(SEED).standard_normal(10)
    b = np.random.default_rng(SEED).standard_normal(10)
    assert (a == b).all(), 'trap-D seed'

    # trap-E: readout machinery reproduces frozen P4277 dev_prime(PC0)
    # (P4277 definition: m(dt - proj) - m(hf0 + sig), background-relative)
    prof = make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, None, fam)
    proj = (dt @ pc0_ref)[:, None] * pc0_ref[None, :]
    bg = hf0 + sig
    devp = prof((dt - proj) - bg, bg)
    r77 = json.load(open(os.path.join(P4277D, 'report_main.json'),
                         encoding='utf-8'))
    ref = r77['dev_prime']['PC0']  # clothing-only scalar (P4277 spectrum)
    assert abs(devp['服装'] - ref) < 1e-6, \
        f'trap-E dev_prime mismatch {devp["服装"]} vs {ref}'

    # trap-F: gate behavior on synthetic arms — shared axis detected,
    # orthogonal axes rejected
    axis = rng.standard_normal(2560)
    axis /= np.linalg.norm(axis)
    Xa = np.outer(rng.standard_normal(252), axis) * 5.0
    Xb = np.outer(rng.standard_normal(252), axis) * 3.0
    Xo = np.outer(rng.standard_normal(252),
                  rng.standard_normal(2560) /
                  np.linalg.norm(rng.standard_normal(2560)))
    pa, pb, po = top_pc(Xa), top_pc(Xb), top_pc(Xo)
    assert abs(abs(float(pa @ pb)) - 1.0) < 1e-9, 'trap-F shared axis'
    assert abs(float(pa @ po)) < 0.05, 'trap-F orthogonal axis'

    # trap-G (PREREG v1.1): residual-component removal identity
    bg = hf0 + sig
    dt2 = dt - ((d_res @ pc0_ref)[:, None] * pc0_ref[None, :])
    lhs = dt2 - bg
    rhs = d_res - ((d_res @ pc0_ref)[:, None] * pc0_ref[None, :])
    assert np.abs(lhs - rhs).max() < 1e-9, 'trap-G removal identity'
    log('selftest ALL PASS')

# ---------------- main ----------------
def run_main():
    t0 = time.time()
    P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, fam, h31, \
        dirs = load_everything()
    prof = make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, None, fam)
    pc0_ref = np.load(os.path.join(P4277D, 'pc0.npy')).astype(np.float64)

    def d_res_of(kind, dk, dose):
        u = dirs[dk]
        c = h31 @ u
        sig = (-1.0 if kind == 'rem' else 1.0) * dose * \
            (c[:, None] * u[None, :])
        dt = Z[armkey(kind, dk, dose)].astype(np.float64)
        d_tot = dt - hf0
        return d_tot - sig, dt, sig

    # analysis arms: rem x 3 dirs x doses {0.5, 1.0}
    AN = [(dk, a) for dk in DIRS3 for a in (0.5, 1.0)]
    pcs, info = {}, {}
    for dk, a in AN:
        dr, dt, sig = d_res_of('rem', dk, a)
        pc = top_pc(dr)
        # orientation convention: align to frozen pc0 reference
        if float(pc @ pc0_ref) < 0:
            pc = -pc
        pcs[f'{dk}@{a}'] = pc
        info[f'{dk}@{a}'] = {
            'res_norm_ratio': float(np.linalg.norm(dr) /
                                    max(np.linalg.norm(sig), 1e-12)),
            'pc_energy_frac': None}
        log(f'PC computed rem {dk}@{a} res_norm_ratio='
            f'{info[f"{dk}@{a}"]["res_norm_ratio"]:.3f}')
    names = list(pcs.keys())

    # ---- G_ID: frozen reproduction anchors
    g_id_ok = True
    idet = {}
    cb = abs(float(pcs['Vpr1@1.0'] @ pc0_ref))
    idet['cos_pc_vpr1d1_vs_frozen'] = cb
    if cb < 1 - 1e-9:
        g_id_ok = False
    # frozen priors from P4277: cross-dir -0.914, cross-dose 0.958
    # (signed, orientation-normalized here -> compare abs)
    cd = float(pcs['Vpr1@1.0'] @ pcs['Vpr3@1.0'])
    cdd = float(pcs['Vpr1@1.0'] @ pcs['Vpr1@0.5'])
    idet['cos_crossdir_d1'] = cd
    idet['cos_crossdose_vpr1'] = cdd
    if abs(abs(cd) - 0.914) > 5e-3:
        g_id_ok = False
        log(f'G_ID crossdir {cd:+.4f} vs frozen -0.914 MISMATCH')
    if abs(cdd) < 0.9:
        g_id_ok = False
    log(f'G_ID ok={g_id_ok} cos_frozen={cb:.10f} '
        f'crossdir={cd:+.4f} crossdose={cdd:+.4f}')

    # ---- G_REP: all 15 pairwise |cos| >= 0.80 and >= 20x null
    cm = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cm[i, j] = cm[j, i] = float(
                pcs[names[i]] @ pcs[names[j]])
    rng = np.random.default_rng(SEED)
    nulls = [top_pc(rng.standard_normal((252, 2560)))
             for _ in range(6)]
    ncm = []
    for i in range(6):
        for j in range(i + 1, 6):
            ncm.append(abs(float(nulls[i] @ nulls[j])))
    null_mean = float(np.mean(ncm))
    off = [abs(cm[i, j]) for i in range(len(names))
           for j in range(i + 1, len(names))]
    g_rep_ok = bool(min(off) >= 0.80 and
                    min(off) >= 20 * max(null_mean, 1e-6))
    log(f'G_REP ok={g_rep_ok} min|cos|={min(off):.4f} '
        f'null_mean={null_mean:.5f} 20x={20 * null_mean:.4f}')

    # ---- G_BANK: axis identity vs bank dirs
    bank_names = sorted(dirs.keys())
    bank = np.vstack([dirs[k] for k in bank_names])
    bank_hits = {}
    for dk in DIRS3:
        pc = pcs[f'{dk}@1.0']
        cbest = bank @ pc
        k = int(np.argmax(np.abs(cbest)))
        bank_hits[f'{dk}@1.0'] = {
            'dir': bank_names[k], 'cos': float(cbest[k])}
    hits = [v['dir'] for v in bank_hits.values()]
    g_bank_ok = bool(
        all(abs(v['cos']) >= 0.6 for v in bank_hits.values()) and
        max(set(hits), key=hits.count) in hits and
        hits.count(max(set(hits), key=hits.count)) >= 2)
    log(f'G_BANK ok={g_bank_ok} hits={hits} '
        f'cos={ {k: round(v["cos"], 3) for k, v in bank_hits.items()} }')

    # ---- G_READ (PREREG v1.1): remove residual's PC0 component only;
    # remaining residual read on signature background. dev_corr per arm
    # from frozen P4275 arms minus prof(sig).
    readout = {}
    g_read_ok = True
    for dk, a in AN:
        pc = pcs[f'{dk}@{a}']
        dr, dt, sig = d_res_of('rem', dk, a)
        bg = hf0 + sig
        d_res_rm = dr - ((dr @ pc)[:, None] * pc[None, :])
        devp = prof(d_res_rm, bg)
        ar = json.load(open(os.path.join(P4275D, 'report_main.json'),
                            encoding='utf-8'))['results']['arms'][
            f'rem_{dk}@{a}']
        mr = prof(sig, hf0)
        dev_corr = {g: ar[g] - mr[g] for g in FAMS}
        ratio = devp['服装'] / dev_corr['服装']
        readout[f'{dk}@{a}'] = {
            'dev_prime_residual': devp, 'dev_corr': dev_corr,
            'remaining_ratio': float(ratio)}
        ok = devp['服装'] <= 0.6 * dev_corr['服装']
        g_read_ok = g_read_ok and ok
        log(f'G_READ {dk}@{a} rem_clothing={devp["服装"]:+.3f} '
            f'dev_corr={dev_corr["服装"]:+.3f} ratio={ratio:.3f} '
            f'ok={ok}')
    log(f'G_READ ok={g_read_ok}')

    # ---- holdout: dose0.25 rem arms (H1) + inj arms (H2, all doses
    # vs same-dose rem PC per PREREG v1.1 fix)
    all_rem_pc = dict(pcs)
    holdout = {}
    for dk in DIRS3:
        dr, dt, sig = d_res_of('rem', dk, 0.25)
        pc = top_pc(dr)
        if float(pc @ pc0_ref) < 0:
            pc = -pc
        all_rem_pc[f'{dk}@0.25'] = pc
        holdout[f'rem_{dk}@0.25'] = {
            'cos_vs_pc0frozen': float(pc @ pc0_ref),
            'cos_vs_same_d1': float(pc @ pcs[f'{dk}@1.0'])}
    for dk in DIRS3:
        for a in DOSES:
            dri, dti, sigi = d_res_of('inj', dk, a)
            pci = top_pc(dri)
            if float(pci @ pc0_ref) < 0:
                pci = -pci
            holdout[f'inj_{dk}@{a}'] = {
                'cos_vs_pc0frozen': float(pci @ pc0_ref),
                'signed_cos_vs_rem_same': float(
                    pci @ all_rem_pc[f'{dk}@{a}']),
                'res_norm_ratio': float(np.linalg.norm(dri) /
                                        max(np.linalg.norm(sigi), 1e-12))}
    h1_ok = bool(all(abs(holdout[f'rem_{dk}@0.25']['cos_vs_same_d1'])
                     >= 0.8 for dk in DIRS3))
    h2_low = [holdout[f'inj_{dk}@{a}']['signed_cos_vs_rem_same']
              for dk in DIRS3 for a in (0.25, 0.5)]
    h2_hi = [holdout[f'inj_{dk}@{a}']['signed_cos_vs_rem_same']
             for dk in DIRS3 for a in (1.0,)]
    h2_ok = bool(all(v <= -0.8 for v in h2_low) and
                 all(v >= 0.8 for v in h2_hi))
    log(f'H1 ok={h1_ok} {[round(holdout[f"rem_{dk}@0.25"]["cos_vs_same_d1"], 3) for dk in DIRS3]}')
    log(f'H2 ok={h2_ok} low={[round(v, 3) for v in h2_low]} '
        f'high={[round(v, 3) for v in h2_hi]}')

    # ---- verdict (gate order per PREREG)
    if not g_id_ok:
        verdict = 'REPRO_FAIL'
    elif not g_rep_ok:
        verdict = 'AXIS_PARTIAL_FAMILY_SPECIFIC'
    elif not g_bank_ok:
        verdict = 'AXIS_NO_BANK_ALIGNMENT'
    elif not g_read_ok:
        verdict = 'AXIS_READOUT_INCONSISTENT'
    else:
        verdict = 'AXIS_GENERALITY_CONFIRMED'
    log(f'verdict: {verdict}  (H1={h1_ok} H2={h2_ok})')

    report = {
        'prereg': 'PREREG_v1.md sha 5ef6ec17 + PREREG_v1_1.md sha 6fd2194c (G_READ quantity revised: residual-component-only removal)',
        'gates': {'G_ID': g_id_ok, 'G_REP': g_rep_ok,
                  'G_BANK': g_bank_ok, 'G_READ': g_read_ok},
        'g_id_detail': idet,
        'cos_matrix_names': names,
        'cos_matrix': cm.tolist(),
        'null_mean_abs_cos': null_mean,
        'min_pair_abs_cos': float(min(off)),
        'bank_hits': bank_hits,
        'readout': readout,
        'holdout': holdout,
        'blind': {'H1': h1_ok, 'H2': h2_ok},
        'verdict': verdict,
        'orientation_rule': 'each arm PC0 sign-flipped so cos(pc, pc0_frozen) >= 0 (declared convention, not a gate constant)',
        'elapsed': time.time() - t0}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    raw = {'cos_matrix': cm.tolist(), 'names': names,
           'info': info,
           'null_all_pairs': ncm}
    json.dump(raw, open(os.path.join(RES, 'report_raw.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False)
    np.savez(os.path.join(RES, 'pcs_all.npz'),
             **{k.replace('@', '_'): v for k, v in pcs.items()},
             pc0_frozen=pc0_ref)
    log('report written')

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    stage = sys.argv[sys.argv.index('--stage') + 1] \
        if '--stage' in sys.argv else 'selftest'
    if stage == 'selftest':
        run_selftest()
    elif stage == 'main':
        run_main()
