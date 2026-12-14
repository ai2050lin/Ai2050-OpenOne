"""P4157 - wrong-family carrying linear bridge (glm4-9b).

Injects the mean wrong-family delta field wd_fg = mean(donor_g - recipient_f)
into family-f lock recipients (12 arms), plus mu@1 reference and full anchor.
Bridge prediction (frozen): pred = mu@1_f * cos_field(mu_f, wd_fg) *
(||wd_fg|| / ||mu_f||). Gates G-W0/G-W1/G-W2 in PREREG_v1.md.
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
import p4153_manifold as M153       # noqa: E402

M130.SUF_LEN = 1
SEED = 20261220
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4157_wrong_bridge')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
MIN_PROBE = 5
MIN_PROBE_SINGLE = 1   # NUM structurally has 1 probe word per side
P4151_WHOLESTATE_LOW = 0.64   # glm whole-state wrong-family range (P4151)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines(tag):
    with open(os.path.join(RES, f'{tag}_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum()) + 1e-12
    return float((rx * ry).sum() / den)


def run_selftest():
    rng = np.random.RandomState(SEED)
    x = np.linspace(0, 1, 6)
    assert abs(spearman(x, 2 * x + 1) - 1.0) < 1e-6, 'spearman linear'
    # through-origin slope
    a = 3.0 * rng.standard_normal(20)
    b = 1.5 * a + 0.1 * rng.standard_normal(20)
    slope = float((a @ b) / (a @ a))
    assert 1.2 < slope < 1.8, 'through-origin slope'
    log('selftest CPU PASS (spearman/slope)')

    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['TENSE']
    lg, st = M130._fwd_capture(model, fam['lock'][:4])
    wd = (st[0, :, 0, :] - st[1, :, 0, :]).astype(np.float32)
    dst = st[1:3].copy()
    dst[:, :, 0, :] += wd[None]
    lg2 = M130._fwd_swap(model, fam['lock'][1:3], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all(), 'wd swap finite'
    log('selftest GPU PASS (TENSE capture/wd-inject/swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    report = {'phase': 4157, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'precheck': {}, 'families': {}, 'bridge': {}}

    st_seen_all, st_lock_all, mu_all, meta = {}, {}, {}, {}
    for f in ORDER:
        fam = fams[f]
        pid = {}
        for side in ('A', 'B'):
            ids = [tok.encode(w, add_special_tokens=False)[0]
                   for w in fam[side]
                   if len(tok.encode(w, add_special_tokens=False)) == 1]
            pid[side] = ids
        aid, bid = pid['A'], pid['B']
        minp = MIN_PROBE_SINGLE if f == 'NUM' else MIN_PROBE
        assert len(aid) >= minp and len(bid) >= minp, \
            f'{f} probes too few'
        base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
        _, st_seen = M130._fwd_capture(model, fam['seen'])
        g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
        g_rec_base = float(g[1::2].mean())
        nat = float(g[0::2].mean() - g[1::2].mean())
        ok = nat >= NAT_GATE[f]
        report['precheck'][f] = {'nat_logit': nat, 'gate': NAT_GATE[f],
                                 'pass': bool(ok)}
        log(f'{f} precheck nat={nat:.3f} pass={ok}')
        if not ok:
            report['families'][f] = {'aborted': True}
            continue
        D = st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]
        mu = D.mean(0).astype(np.float32)
        st_seen_all[f], st_lock_all[f], mu_all[f] = st_seen, st_lock, mu
        meta[f] = {'aid': aid, 'bid': bid, 'g_rec_base': g_rec_base,
                   'nat': nat, 'rec_texts': [fam['lock'][r] for r in
                                             range(1, len(fam['lock']), 2)]}

    def swap(rt, dst):
        outs = []
        for i in range(0, len(rt), CHUNK):
            outs.append(M130._fwd_swap(model, rt[i:i + CHUNK],
                                       dst[i:i + CHUNK],
                                       set(range(1, LAYERS)), 'last'))
        return np.concatenate(outs, 0)

    results = {}
    for f in ORDER:
        if f not in mu_all:
            continue
        m = meta[f]
        st_seen, st_lock = st_seen_all[f], st_lock_all[f]
        mu = mu_all[f]
        n_s = st_seen.shape[0] // 2
        n_r = st_lock.shape[0] // 2
        don_full = np.stack([st_seen[2 * (i % n_s)]
                             for i in range(n_r)]).astype(np.float32)
        rec_st = st_lock[1::2].astype(np.float32)

        def restore(lg_after):
            g2 = lg_after[:, m['aid']].mean(1) - \
                lg_after[:, m['bid']].mean(1)
            return float((g2.mean() - m['g_rec_base']) / (m['nat'] + 1e-12))

        def inject(comp):
            dst = rec_st.copy()
            dst[:, :, 0, :] += comp
            return swap(m['rec_texts'], dst)

        fr = {}
        fr['full'] = restore(swap(m['rec_texts'], don_full))
        log(f'{f} full: {fr["full"]:+.3f}')
        fr['mu@1'] = restore(inject(np.repeat(mu[None], n_r, axis=0)))
        log(f'{f} mu@1: {fr["mu@1"]:+.3f}')
        for g2 in ORDER:
            if g2 == f or g2 not in mu_all:
                continue
            n_sg = st_seen_all[g2].shape[0] // 2
            n_p = min(n_sg, n_r)
            don_g = st_seen_all[g2][0::2][:n_p]
            rec_f = st_lock[1::2][:n_p]
            wd = (don_g[:, :, 0, :] - rec_f[:, :, 0, :]).mean(0)
            fr[f'wd_{g2}'] = restore(inject(
                np.repeat(wd[None].astype(np.float32), n_r, axis=0)))
            log(f'{f} wd_{g2}: {fr[f"wd_{g2}"]:+.3f}')
        results[f] = fr

    # bridge analysis
    pairs = []
    for f in results:
        mu = mu_all[f].reshape(-1).astype(np.float64)
        nmu = np.linalg.norm(mu) + 1e-12
        mu1 = results[f]['mu@1']
        for g2 in ORDER:
            if g2 == f or g2 not in results:
                continue
            n_sg = st_seen_all[g2].shape[0] // 2
            n_rf = st_lock_all[f].shape[0] // 2
            n_p = min(n_sg, n_rf)
            don_g = st_seen_all[g2][0::2][:n_p]
            rec_f = st_lock_all[f][1::2][:n_p]
            wd = (don_g[:, :, 0, :] - rec_f[:, :, 0, :]).mean(0).reshape(-1)
            cwd = float(wd @ mu / (np.linalg.norm(wd) * nmu))
            nrm_ratio = float(np.linalg.norm(wd) / nmu)
            pred = mu1 * cwd * nrm_ratio
            meas = results[f][f'wd_{g2}']
            pairs.append({'f': f, 'g': g2, 'cos': round(cwd, 4),
                          'norm_ratio': round(nrm_ratio, 4),
                          'pred': round(pred, 4), 'measured': round(meas, 4),
                          'mu1': round(mu1, 4)})
    report['bridge']['pairs'] = pairs
    px = np.array([p['pred'] for p in pairs], dtype=np.float64)
    py = np.array([p['measured'] for p in pairs], dtype=np.float64)
    slope = float((px @ py) / (px @ px + 1e-12))
    rho = spearman(px, py)
    report['bridge']['slope_through_origin'] = round(slope, 4)
    report['bridge']['spearman'] = round(rho, 4)

    # gates
    g_w0 = all(results[f]['mu@1'] / (abs(results[f]['full']) + 1e-12) >= 0.5
               for f in results)
    g_w1 = bool(rho >= 0.7 and 0.5 <= slope <= 2.0)
    wd_max = max((p['measured'] for p in pairs), default=0.0)
    g_w2_gap = bool(wd_max < P4151_WHOLESTATE_LOW)
    if not g_w0:
        verdict = 'REPRO_FAIL'
    elif g_w1:
        verdict = 'LINEAR_BRIDGE_PASS'
    elif rho > 0:
        verdict = 'LINEAR_BRIDGE_PARTIAL'
    else:
        verdict = 'LINEAR_BRIDGE_FAIL'
    report['gates'] = {'G_W0_repro': bool(g_w0),
                       'G_W1_bridge': g_w1, 'spearman': round(rho, 4),
                       'slope': round(slope, 4),
                       'G_W2_wholestate_gap': g_w2_gap,
                       'wd_measured_max': round(wd_max, 4)}
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('main')
    log(f'VERDICT: {verdict} (rho={rho:.3f} slope={slope:.3f} '
        f'wd_max={wd_max:.3f} G-W0={g_w0})')
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
        save_lines('selftest')
    else:
        run_main()


if __name__ == '__main__':
    main()
