"""P4073 norm-profile provenance & module alignment (zero GPU).
Where does readout-position norm growth come from (which layers), is
it conditional on ISA vs BASE, does it align with P4066 axis-write
module profile (D_mlp), and does the growth band shift between GLM
and qwen like the enable band does?

Stages: selftest | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4073_normtrace'
SEED = 4073
N_PERM = 2000
ST24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
ST23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
P66 = ROOT / 'tests/glm5/result/p4066_axwrite/report_main.json'
P72_GLM_PROF = None  # filled from P4072 run log if present


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_glm():
    m = json.loads((ST24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(ST24 / 'states_all_layers.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    return st, idx, keys, m


def load_qwen():
    m = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                    'materials.json').read_text(encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(ST23 / 'states_qwen14.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    return st, idx, keys, m


def norms_all(st):
    """(n_samples, n_layers) norms."""
    nL = st.shape[0]
    out = np.zeros((st.shape[1], nL), dtype=np.float64)
    for L in range(nL):
        out[:, L] = np.linalg.norm(np.asarray(st[L], dtype=np.float64),
                                   axis=1)
    return out


def cond_gap(norms, is_isa, rng, n_perm=N_PERM):
    """Median gap ISA-BASE per layer + label-permutation z.
    is_isa: (n,) bool."""
    gap = np.zeros(norms.shape[1])
    for L in range(norms.shape[1]):
        gap[L] = np.median(norms[is_isa, L]) - np.median(
            norms[~is_isa, L])
    null = np.zeros((n_perm, norms.shape[1]))
    n = len(is_isa)
    for p in range(n_perm):
        perm = rng.permutation(n)
        lp = is_isa[perm]
        for L in range(norms.shape[1]):
            null[p, L] = np.median(norms[lp, L]) - np.median(
                norms[~lp, L])
    mu, sd = null.mean(axis=0), null.std(axis=0) + 1e-12
    z = (gap - mu) / sd
    return gap, z, mu, sd


def spearman_block_perm(x, y, rng, n_perm=N_PERM):
    """Spearman(x,y) + block-permutation p (permute y's layer order in
    contiguous blocks of 4, destroys alignment not marginal stats)."""
    from scipy.stats import spearmanr
    r, _ = spearmanr(x, y)
    n = len(x)
    nb = (n + 3) // 4
    cnt = 0
    for _ in range(n_perm):
        blocks = [rng.permutation(nb) for _ in range(1)]
        # build permuted order: shuffle block assignment
        order = []
        bs = rng.permutation(nb)
        for b in bs:
            lo = b * 4
            order.extend(range(lo, min(lo + 4, n)))
        r_p, _ = spearmanr(x, np.asarray(y)[order[:n]])
        if abs(r_p) >= abs(r):
            cnt += 1
    return float(r), float((cnt + 1) / (n_perm + 1))


def growth_profile(norms):
    med = np.median(norms, axis=0)
    g = np.zeros_like(med)
    g[1:] = med[1:] - med[:-1]
    return med, g


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap1: synthetic norm+cond recovery
    n, nL, H = 72, 40, 64
    is_isa = np.array([i % 2 == 0 for i in range(n)])
    base_norm = 5 + 0.35 * np.arange(nL)          # linear growth
    peak = 30
    bump = np.exp(-0.5 * ((np.arange(nL) - peak) / 1.5) ** 2) * 6.0
    norms = np.zeros((n, nL))
    for L in range(nL):
        norms[:, L] = (base_norm[L] + bump[L]
                       + 0.3 * rng.standard_normal(n))
        norms[is_isa, L] += 0.5 + 0.05 * rng.standard_normal(
            int(is_isa.sum()))
    med, g = growth_profile(norms)
    gap, z, _, _ = cond_gap(norms, is_isa, rng, n_perm=300)
    Lstar = int(np.argmax(g))
    assert peak - 3 <= Lstar <= peak, f'trap1 L*={Lstar}'
    assert min(z[34:40]) > 2, f'trap1 cond z={z[34:40]}'
    log(f'trap1 synthetic recovery PASS (L*={Lstar}, '
        f'cond z median={np.median(z[34:40]):.1f})')
    # trap-A: identity vs P4072 zero-GPU profiles
    st24, _, _, _ = load_glm()
    st23, _, _, _ = load_qwen()
    mg = np.median(norms_all(st24), axis=0)
    mq = np.median(norms_all(st23), axis=0)
    log(f'trap-A GLM med[0]={mg[0]:.4f} med[39]={mg[39]:.4f}; '
        f'qwen med[0]={mq[0]:.4f} med[39]={mq[39]:.4f}')
    # cross-check vs P4072 reported profile if report exists
    p72 = ROOT / 'tests/glm5/result/p4072_qfine/report_main.json'
    if p72.exists():
        d72 = json.loads(p72.read_text(encoding='utf-8'))
        gq = np.array(d72['geom']['qwen_med_by_layer'])
        gg = np.array(d72['geom']['glm_med_by_layer'])
        assert np.abs(gq - mq).max() < 1e-3, 'trap-A qwen profile mismatch'
        assert np.abs(gg - mg).max() < 1e-3, 'trap-A glm profile mismatch'
        log('trap-A identity vs P4072 PASS')
    else:
        log('trap-A: P4072 report not yet present; identity deferred '
            'to main-stage recheck')
    # trap-B: P4066 anchors
    d66 = json.loads(P66.read_text(encoding='utf-8'))
    assert len(d66['module']['D_mlp']) == 40
    log('trap-B P4066 rows present PASS')
    log('selftest ALL PASS (trap2/3 folded into trap-A/B)')


def run_main():
    log('main begin (zero GPU)')
    rng = np.random.default_rng(SEED)
    st24, idx24, keys24, m24 = load_glm()
    st23, idx23, keys23, m23 = load_qwen()

    # ---- GLM ----
    norms_g = norms_all(st24)
    med_g, growth_g = growth_profile(norms_g)
    is_isa_g = np.array(['ISA' in k for k in keys24])
    assert is_isa_g.sum() == len(keys24) // 2
    gap_g, zg, mu_g, sd_g = cond_gap(norms_g, is_isa_g, rng)
    Lstar_g = int(np.argmax(growth_g))
    log(f'GLM: med L20={med_g[20]:.2f} L30={med_g[30]:.2f} '
        f'L39={med_g[39]:.2f}; growth peak L{Lstar_g} '
        f'({growth_g[Lstar_g]:.3f})')
    log(f'GLM gap z: L30={zg[30]:.1f} L34={zg[34]:.1f} L37={zg[37]:.1f} '
        f'L39={zg[39]:.1f}')

    # ---- qwen ----
    norms_q = norms_all(st23)
    med_q, growth_q = growth_profile(norms_q)
    is_isa_q = np.array(['ISA' in k for k in keys23])
    assert is_isa_q.sum() == len(keys23) // 2
    gap_q, zq, mu_q, sd_q = cond_gap(norms_q, is_isa_q, rng)
    Lstar_q = int(np.argmax(growth_q))
    log(f'qwen: med L20={med_q[20]:.2f} L30={med_q[30]:.2f} '
        f'L39={med_q[39]:.2f}; growth peak L{Lstar_q} '
        f'({growth_q[Lstar_q]:.3f})')
    log(f'qwen gap z: L30={zq[30]:.1f} L34={zq[34]:.1f} L37={zq[37]:.1f} '
        f'L39={zq[39]:.1f}')

    # ---- module alignment (GLM) ----
    d66 = json.loads(P66.read_text(encoding='utf-8'))
    D_mlp = np.array(d66['module']['D_mlp'])
    D_attn = np.array(d66['module']['D_attn'])
    r_mlp, p_mlp = spearman_block_perm(growth_g[20:40],
                                       np.abs(D_mlp[20:40]), rng)
    r_attn, p_attn = spearman_block_perm(growth_g[20:40],
                                         np.abs(D_attn[20:40]), rng)
    log(f'GLM align: growth~|D_mlp| rho={r_mlp:.3f} p={p_mlp:.4f}; '
        f'growth~|D_attn| rho={r_attn:.3f} p={p_attn:.4f}')

    # trap-A final identity vs P4072
    p72 = ROOT / 'tests/glm5/result/p4072_qfine/report_main.json'
    trap_a = None
    if p72.exists():
        d72 = json.loads(p72.read_text(encoding='utf-8'))
        gq = np.array(d72['geom']['qwen_med_by_layer'])
        gg = np.array(d72['geom']['glm_med_by_layer'])
        e1 = float(np.abs(gq - med_q).max())
        e2 = float(np.abs(gg - med_g).max())
        trap_a = bool(e1 < 1e-3 and e2 < 1e-3)
        log(f'trap-A identity vs P4072: qwen_maxerr={e1:.2e} '
            f'glm_maxerr={e2:.2e} -> {trap_a}')

    # ---- gates ----
    g_p1 = bool(r_mlp >= 0.5 and p_mlp < 0.05)
    z_glm_deep = float(np.max(np.abs(zg[34:40])))
    z_qwen_deep = float(np.max(np.abs(zq[34:40])))
    g_p2 = bool(z_glm_deep >= 2.0)
    g_p3 = bool(abs(Lstar_q - Lstar_g) >= 4)
    verdict = (f'NORM_GROWTH_{"MLP_ALIGNED" if g_p1 else "UNALIGNED"}'
               f'|{"NORM_CONDITIONAL" if g_p2 else "NORM_UNCONDITIONAL"}'
               f'|{"GROWTH_BAND_SHIFTED" if g_p3 else "GROWTH_BAND_SHARED"}')
    res = {'meta': {'phase': 4073, 'n_perm': N_PERM},
           'glm': {'med_by_layer': [round(x, 3) for x in med_g],
                   'growth_peak_layer': Lstar_g,
                   'growth_peak_val': round(float(growth_g[Lstar_g]), 4),
                   'gap_z_deep_max': round(z_glm_deep, 2),
                   'gap_z_by_layer_sel': {str(L): round(float(zg[L]), 2)
                                          for L in (28, 30, 32, 34, 36,
                                                    38)}},
           'qwen': {'med_by_layer': [round(x, 3) for x in med_q],
                    'growth_peak_layer': Lstar_q,
                    'growth_peak_val': round(float(growth_q[Lstar_q]), 4),
                    'gap_z_deep_max': round(z_qwen_deep, 2),
                    'gap_z_by_layer_sel': {str(L): round(float(zq[L]), 2)
                                           for L in (28, 30, 32, 34, 36,
                                                     38)}},
           'alignment': {'rho_mlp': round(r_mlp, 3), 'p_mlp': round(p_mlp, 4),
                         'rho_attn': round(r_attn, 3),
                         'p_attn': round(p_attn, 4)},
           'trap_A_identity_vs_P4072': trap_a,
           'gates': {'G_P1_mlp_aligned': g_p1,
                     'G_P2_norm_conditional': g_p2,
                     'G_P3_band_shifted': g_p3},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'gates: {res["gates"]}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
