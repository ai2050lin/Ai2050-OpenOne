"""P4156 - centroid-axis sufficiency cross-family scan (glm4-9b).

Qwen column is cited frozen from P4149 (identical channel: all-layer x last
column, raw mu field x alpha; TENSE delta@1=0.847 bit-identical with P4155
qwen mu@1). glm runs POL/TENSE/NUM/CLS with M142 v2 frames, single-column
protocol (M130 SUF_LEN=1). Arms per family: full / mu@{0.5,1,2} / PC1@1 /
rand_tan@1 x4. G-GEO: cross-family centroid cosine matrix, mu energy outside
top-90% variance subspace, wrong-delta geometry (task-1 pairing).
Verdict: CENTROID_CROSSFAMILY_{n}of4. See PREREG_v1.md.
GPU serial: --stage selftest, then --stage main.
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
SEED = 20261219
LAYERS = M130.LAYERS
LAST = LAYERS - 1
RES = os.path.join(HERE, 'result', 'p4156_centroid_xfam')
ALPHAS = [0.5, 1.0, 2.0]
N_SEED_RAND = 4
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
MIN_PROBE = 5

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines(tag):
    with open(os.path.join(RES, f'{tag}_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def unit(v):
    return M153.unit(v)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum()) + 1e-12
    return float((rx * ry).sum() / den)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def probe_ids(fam, tok):
    """Filter A/B probe words to single-token glm vocab; keep raw strings
    for roundtrip assertion (P4153 discipline)."""
    out = {}
    for side in ('A', 'B'):
        ids, dropped = [], []
        for w in fam[side]:
            enc = tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
            else:
                dropped.append(w)
        out[side] = {'ids': ids, 'dropped': dropped}
    return out


def run_selftest():
    # CPU: math helpers
    rng = np.random.RandomState(SEED)
    x = np.linspace(0, 1, 5)
    assert abs(spearman(x, x ** 2) - 1.0) < 1e-6, 'spearman monotonic'
    assert abs(spearman(x, -x) + 1.0) < 1e-6, 'spearman anti-monotonic'
    a = rng.standard_normal(32).astype(np.float32)
    assert abs(np.linalg.norm(unit(a)) - 1) < 1e-5, 'unit'
    Q, _ = np.linalg.qr(rng.standard_normal((64, 12)))
    U_t = Q[:, :8]
    c = cosine(U_t[:, 0], U_t[:, 1])
    assert abs(c) < 1e-5, 'cosine of orthonormal cols'
    # mu energy outside subspace: mu orthogonal to U_t -> top-k share 0
    mu = rng.standard_normal(64).astype(np.float32)
    mu -= U_t @ (U_t.T @ mu)          # project out the U_t subspace
    e = (U_t.T @ mu) ** 2
    assert e.sum() < 1e-6, 'mu orthogonal to U_t'
    log('selftest CPU PASS (spearman/unit/cosine/mu-energy)')

    # GPU: capture + mu inject + full swap finite, POL family
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['POL']
    pid = probe_ids(fam, tok)
    assert len(pid['A']['ids']) >= MIN_PROBE and \
        len(pid['B']['ids']) >= MIN_PROBE, 'POL probes too few'
    for w in (pid['A']['ids'][:3]):
        assert tok.decode([w]) , 'decode'
    lg, st = M130._fwd_capture(model, fam['lock'][:4])
    assert st.shape[2] == 1, 'glm single-column'
    mu = (st[0, :, 0, :] - st[1, :, 0, :]).astype(np.float32)
    dst = st[1:3].copy()
    dst[:, :, 0, :] += 0.5 * mu[None]
    lg2 = M130._fwd_swap(model, fam['lock'][1:3], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all(), 'swap finite'
    log('selftest GPU PASS (POL capture/mu-inject/swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    rng = np.random.RandomState(SEED + 11)

    report = {'phase': 4156, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'alphas': ALPHAS, 'precheck': {}, 'families': {},
              'geometry': {}, 'qwen_cited_from': 'p4149 report_main.json'}

    st_seen_all, st_lock_all, mu_all = {}, {}, {}
    base_g = {}
    for f in ORDER:
        fam = fams[f]
        pid = probe_ids(fam, tok)
        aid, bid = pid['A']['ids'], pid['B']['ids']
        n_s = len(fam['seen']) // 2
        n_r = len(fam['lock']) // 2
        log(f'{f}: seen_pairs={n_s} lock_pairs={n_r} '
            f'probes A={len(aid)} B={len(bid)} '
            f'dropped={len(pid["A"]["dropped"])}/{len(pid["B"]["dropped"])}')
        _, st_seen = M130._fwd_capture(model, fam['seen'])
        base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
        g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
        g_rec_base = float(g[1::2].mean())
        nat = float(g[0::2].mean() - g[1::2].mean())
        ok = nat >= NAT_GATE[f]
        report['precheck'][f] = {
            'nat_logit': nat, 'gate': NAT_GATE[f], 'pass': bool(ok),
            'aid': aid, 'bid': bid,
            'dropped_A': pid['A']['dropped'],
            'dropped_B': pid['B']['dropped']}
        log(f'{f} precheck nat={nat:.3f} gate={NAT_GATE[f]} pass={ok}')
        if not ok:
            report['families'][f] = {'aborted': True, 'reason': 'nat gate'}
            continue
        D = st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]  # (n_d, L, W)
        U_t, U_n, pc1_share, k = M153.pca_subspace(D[:, LAST, :], 0.90)
        prof = np.linalg.norm(D, axis=2).mean(0)
        mu = D.mean(0).astype(np.float32)                    # (L, W)
        st_seen_all[f], st_lock_all[f], mu_all[f] = st_seen, st_lock, mu
        base_g[f] = (g_rec_base, nat)
        c = (mu[LAST] @ U_t) ** 2
        report['geometry'][f] = {
            'pc1_share_diff': pc1_share, 'k': int(k),
            'cos_mu_pc1': cosine(mu[LAST], U_t[:, 0]),
            'mu_energy_topk': float(c.sum()
                                    / (np.linalg.norm(mu[LAST]) ** 2 + 1e-12)),
            'mu_energy_outside': float(1.0 - c.sum()
                                       / (np.linalg.norm(mu[LAST]) ** 2 + 1e-12))}
        log(f'{f} geometry k={k} cos(mu,PC1)='
            f'{report["geometry"][f]["cos_mu_pc1"]:+.3f} '
            f'mu_outside_topk={report["geometry"][f]["mu_energy_outside"]:.3f}')

    # arms per family
    for f in ORDER:
        if f not in st_seen_all:
            continue
        fam = fams[f]
        aid = report['precheck'][f]['aid']
        bid = report['precheck'][f]['bid']
        st_seen, st_lock = st_seen_all[f], st_lock_all[f]
        mu = mu_all[f]
        D = st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]
        U_t, _, _, k = M153.pca_subspace(D[:, LAST, :], 0.90)
        prof = np.linalg.norm(D, axis=2).mean(0)
        n_s = st_seen.shape[0] // 2
        n_r = st_lock.shape[0] // 2
        don_full = np.stack([st_seen[2 * (i % n_s)]
                             for i in range(n_r)]).astype(np.float32)
        rec_st = st_lock[1::2].astype(np.float32)
        rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]
        g_rec_base, nat = base_g[f]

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
        log(f'{f} full: {np.mean(arms["full"]):+.3f}')
        for a in ALPHAS:
            arms[f'mu@{a}'] = restore(inject(
                np.repeat((a * mu)[None], n_r, axis=0)))
            log(f'{f} mu@{a}: {np.mean(arms[f"mu@{a}"]):+.3f}')
        arms['PC1@1'] = restore(inject(np.repeat(
            (1.0 * prof[None, :, None] * U_t[:, 0][None, None, :]),
            n_r, axis=0)))
        log(f'{f} PC1@1: {np.mean(arms["PC1@1"]):+.3f}')
        rand_vals = []
        for s in range(N_SEED_RAND):
            a = rng.standard_normal(k).astype(np.float32)
            a /= np.linalg.norm(a)
            u = (a @ U_t.T).astype(np.float32)
            rand_vals.append(restore(inject(np.repeat(
                (1.0 * prof[None, :, None] * u[None, None, :]),
                n_r, axis=0))))
            log(f'{f} rand_tan@1 seed{s}: {np.mean(rand_vals[-1]):+.3f}')
        arms['rand_tan@1'] = [float(np.mean(v)) for v in rand_vals]
        report['families'][f] = {
            'nat': nat, 'arms': {kk: v for kk, v in arms.items()},
            'per_sentence': {kk: v for kk, v in arms.items()}}

    # G-GEO: cross-family centroid cosine matrix + wrong-delta geometry
    geo = report['geometry']
    for key, agg in (('last', lambda m: m[LAST]),
                     ('field', lambda m: m.reshape(-1))):
        M = {}
        for f in mu_all:
            M[f] = {}
            for g2 in mu_all:
                M[f][g2] = cosine(agg(mu_all[f]), agg(mu_all[g2]))
        report['geometry'][f'cos_mu_matrix_{key}'] = M
        log(f'cos matrix ({key}): ' + json.dumps(
            {f: {g2: round(v, 3) for g2, v in M[f].items()} for f in M}))
    # wrong-delta: mean over pairs of (donor_g - recipient_f) last col
    for f in mu_all:
        row = {}
        for g2 in mu_all:
            if g2 == f:
                continue
            n_sg = st_seen_all[g2].shape[0] // 2
            n_rf = st_lock_all[f].shape[0] // 2
            n_p = min(n_sg, n_rf)
            don_g = st_seen_all[g2][0::2][:n_p]
            rec_f = st_lock_all[f][1::2][:n_p]
            wd = (don_g[:, :, 0, :] - rec_f[:, :, 0, :]).mean(0)
            row[g2] = cosine(mu_all[f][LAST], wd[LAST])
        report['geometry'][f'cos_mu_wrongdelta_{f}'] = row
        log(f'cos(mu_{f}, wrong-delta): '
            + json.dumps({g2: round(v, 3) for g2, v in row.items()}))

    # ---------- frozen gates ----------
    gates = {}
    ratios = {}
    for f in ORDER:
        if f not in report['families'] or \
                report['families'][f].get('aborted'):
            continue
        fr = report['families'][f]
        full = float(np.mean(fr['arms']['full']))
        mu1 = float(np.mean(fr['arms']['mu@1.0']))
        r = mu1 / (abs(full) + 1e-12)
        ratios[f] = r
        rand1 = float(np.mean(fr['arms']['rand_tan@1']))
        gates[f] = {
            'mu_over_full': round(r, 4),
            'pass_C1': bool(r >= 0.5),
            'rand_over_full': round(rand1 / (abs(full) + 1e-12), 4),
            'pass_C3': bool(rand1 / (abs(full) + 1e-12) < 0.15)}
        if f == 'POL':
            doses = [float(np.mean(fr['arms'][f'mu@{a}']))
                     for a in ALPHAS]
            gates[f]['spearman_dose'] = round(spearman(ALPHAS, doses), 4)
            gates[f]['pass_C2'] = bool(gates[f]['spearman_dose'] >= 0.9)
    g_c0 = ratios.get('TENSE', 0) >= 0.8
    n_c1 = sum(1 for f in gates if gates[f]['pass_C1'])
    n_c3 = sum(1 for f in gates if gates[f]['pass_C3'])
    if not g_c0:
        verdict = 'REPRO_FAIL_TENSE'
    else:
        verdict = f'CENTROID_CROSSFAMILY_{n_c1}of{len(gates)}'
    report['gates'] = gates
    report['verdict_parts'] = {
        'G_C0_tense_repro': bool(g_c0), 'n_C1': n_c1,
        'n_C3': n_c3, 'ratios': {f: round(v, 4) for f, v in ratios.items()}}
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('main')
    log(f'VERDICT: {verdict} (C1 {n_c1}/{len(gates)}, C3 {n_c3}/{len(gates)})')
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
        save_lines('selftest')
    else:
        run_main()


if __name__ == '__main__':
    main()
