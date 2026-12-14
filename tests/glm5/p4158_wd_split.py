"""P4158 - wd component split (glm4-9b).

Exact decomposition (linearity of means): wd_fg = mu_g + b_fg, where
mu_g = mean(donor_g - alt_g) is pure wrong-family diff content and
b_fg = mean(alt_g - recipient_f) is the cross-material baseline shift.
Arms per (f,g): wd replication / mu_g raw / mu_g norm-matched to ||mu_f|| /
b_fg, plus full anchor and mu_f@1 reference. Gates G-D0..G-D3 in
PREREG_v1.md. GPU serial: --stage selftest, then --stage main.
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

M130.SUF_LEN = 1
SEED = 20261221
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4158_wd_split')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
MIN_PROBE = 5
MIN_PROBE_SINGLE = 1
P4157_REPORT = os.path.join(HERE, 'result', 'p4157_wrong_bridge',
                            'report_main.json')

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
    # decomposition identity: mean(donor - recip) = mean(donor - alt) +
    # mean(alt - recip) — exact for equal pair counts
    d = rng.standard_normal((7, 5, 3)).astype(np.float32)
    a = rng.standard_normal((7, 5, 3)).astype(np.float32)
    r = rng.standard_normal((7, 5, 3)).astype(np.float32)
    wd = (d - r).mean(0)
    mu = (d - a).mean(0)
    b = (a - r).mean(0)
    assert np.allclose(wd, mu + b, atol=1e-5), 'wd = mu + b identity'
    # norm-match scale
    v = rng.standard_normal(11).astype(np.float32)
    w = rng.standard_normal(11).astype(np.float32)
    v_nm = v * (np.linalg.norm(w) / (np.linalg.norm(v) + 1e-12))
    assert abs(np.linalg.norm(v_nm) - np.linalg.norm(w)) < 1e-4, 'norm match'
    assert abs(spearman([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-6
    log('selftest CPU PASS (identity/norm-match/spearman)')

    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['TENSE']
    _, st = M130._fwd_capture(model, fam['seen'][:4])
    mu = (st[0::2, :, 0, :] - st[1::2, :, 0, :]).mean(0)
    lg, stl = M130._fwd_capture(model, fam['lock'][:4])
    dst = stl[1:3].copy()
    dst[:, :, 0, :] += mu[None]
    lg2 = M130._fwd_swap(model, fam['lock'][1:3], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all(), 'mu swap finite'
    log('selftest GPU PASS (TENSE capture/mu-inject/swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    report = {'phase': 4158, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'precheck': {}, 'families': {}, 'gates': {}}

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
        assert len(aid) >= minp and len(bid) >= minp, f'{f} probes too few'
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
        mu = (st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]).mean(0)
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
        mu_f = mu_all[f].astype(np.float32)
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
        fr['mu_f@1'] = restore(inject(np.repeat(mu_f[None], n_r, axis=0)))
        log(f'{f} full={fr["full"]:+.3f} mu_f@1={fr["mu_f@1"]:+.3f}')
        n_mu_f = np.linalg.norm(mu_f.reshape(-1))
        for g2 in ORDER:
            if g2 == f or g2 not in mu_all:
                continue
            n_sg = st_seen_all[g2].shape[0] // 2
            n_p = min(n_sg, n_r)
            don_g = st_seen_all[g2][0::2][:n_p]
            alt_g = st_seen_all[g2][1::2][:n_p]
            rec_f = st_lock[1::2][:n_p]
            mu_g = (don_g[:, :, 0, :] - alt_g[:, :, 0, :]).mean(0).astype(
                np.float32)
            b_fg = (alt_g[:, :, 0, :] - rec_f[:, :, 0, :]).mean(0).astype(
                np.float32)
            wd = mu_g + b_fg
            n_mu_g = np.linalg.norm(mu_g.reshape(-1))
            mu_g_nm = (mu_g * (n_mu_f / (n_mu_g + 1e-12))
                       ).astype(np.float32)
            fr[f'wd_{g2}'] = restore(inject(np.repeat(wd[None], n_r,
                                                      axis=0)))
            fr[f'mu_g_{g2}'] = restore(inject(np.repeat(mu_g[None], n_r,
                                                        axis=0)))
            fr[f'mu_g_nm_{g2}'] = restore(inject(
                np.repeat(mu_g_nm[None], n_r, axis=0)))
            fr[f'b_fg_{g2}'] = restore(inject(np.repeat(b_fg[None], n_r,
                                                        axis=0)))
            log(f'{f}<-{g2}: wd={fr[f"wd_{g2}"]:+.3f} '
                f'mu_g={fr[f"mu_g_{g2}"]:+.3f} '
                f'mu_g_nm={fr[f"mu_g_nm_{g2}"]:+.3f} '
                f'b_fg={fr[f"b_fg_{g2}"]:+.3f}')
        results[f] = fr
        report['families'][f] = fr

    # G-D0: wd replication vs P4157
    r57 = json.load(open(P4157_REPORT, encoding='utf-8'))
    m57 = {(p['f'], p['g']): p['measured']
           for p in r57['bridge']['pairs']}
    diffs, w_new, w_old = [], [], []
    for f in results:
        for g2 in ORDER:
            key = f'wd_{g2}'
            if g2 == f or (f, g2) not in m57:
                continue
            w_new.append(results[f][key])
            w_old.append(m57[(f, g2)])
            diffs.append(abs(results[f][key] - m57[(f, g2)]))
    rho_d0 = spearman(w_new, w_old) if len(w_new) >= 3 else 0.0
    max_d = max(diffs) if diffs else 9.9
    g_d0 = bool(rho_d0 >= 0.99 and max_d < 0.1)
    report['gates']['G_D0_repro'] = {'spearman': round(rho_d0, 4),
                                     'max_abs_diff': round(max_d, 4),
                                     'pass': g_d0}

    # G-D1: TENSE negative-source attribution
    neg_arms = []
    if 'TENSE' in results:
        fr = results['TENSE']
        for comp, keys in (
                ('wd', [k for k in fr if k.startswith('wd_')]),
                ('content_nm', [k for k in fr
                                if k.startswith('mu_g_nm_')]),
                ('baseline', [k for k in fr if k.startswith('b_fg_')])):
            vals = [fr[k] for k in keys]
            neg_arms.append({'component': comp,
                             'n_negative': sum(1 for v in vals if v < -0.3),
                             'n_arms': len(vals),
                             'mean': round(float(np.mean(vals)), 4)})
    report['gates']['G_D1_tense_negative'] = neg_arms
    if 'TENSE' in results:
        fr = results['TENSE']
        neg_content = any(fr[k] < -0.3 for k in fr
                          if k.startswith('mu_g_nm_'))
        neg_base = any(fr[k] < -0.3 for k in fr if k.startswith('b_fg_'))
        if not any(fr[k] < -0.3 for k in fr if k.startswith('wd_')):
            d1 = 'NEG_NOT_REPLICATED'
        elif neg_content and neg_base:
            d1 = 'NEG_MIXED'
        elif neg_content:
            d1 = 'NEG_FROM_CONTENT'
        elif neg_base:
            d1 = 'NEG_FROM_BASELINE'
        else:
            d1 = 'NEG_WEAK_UNATTRIBUTED'
        report['gates']['G_D1_verdict'] = d1
    else:
        d1 = 'TENSE_ABORTED'

    # G-D2: dominance majority across 12 pairs
    dom = {'content_nm': 0, 'baseline': 0}
    pair_rows = []
    for f in results:
        fr = results[f]
        for g2 in ORDER:
            if g2 == f or g2 not in mu_all:
                continue
            c = abs(fr[f'mu_g_nm_{g2}'])
            b = abs(fr[f'b_fg_{g2}'])
            w = fr[f'wd_{g2}']
            add_gap = abs(w - (fr[f'mu_g_{g2}'] + fr[f'b_fg_{g2}']))
            which = 'content_nm' if c >= b else 'baseline'
            dom[which] += 1
            pair_rows.append({
                'f': f, 'g': g2,
                'mu_g_nm': round(fr[f'mu_g_nm_{g2}'], 4),
                'b_fg': round(fr[f'b_fg_{g2}'], 4),
                'mu_g_raw': round(fr[f'mu_g_{g2}'], 4),
                'wd': round(w, 4),
                'additivity_gap': round(add_gap, 4),
                'dominant': which,
                'mu_g_nm_over_full': round(
                    fr[f'mu_g_nm_{g2}'] / (abs(fr['full']) + 1e-12), 4)})
    report['gates']['G_D2_dominance'] = dom
    verdict_d2 = ('WDCOMP_CONTENT_DOMINANT' if dom['content_nm'] > dom['baseline']
                  else 'WDCOMP_BASELINE_DOMINANT' if dom['baseline'] > dom['content_nm']
                  else 'WDCOMP_SPLIT')
    n_d3 = sum(1 for p in pair_rows if p['mu_g_nm_over_full'] >= 0.5)
    report['gates']['G_D3_wrong_centroid_sufficient_pairs'] = n_d3
    report['gates']['pairs'] = pair_rows

    if not g_d0:
        verdict = 'REPRO_FAIL'
    else:
        verdict = f'{verdict_d2}|{d1}'
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('main')
    log(f'VERDICT: {verdict} (G-D0={g_d0} dom={dom} D3={n_d3}/12)')
    return verdict


def run_judge():
    """Offline recompute of gates from saved reports (no GPU). Fixes the
    G-D0 false REPRO_FAIL caused by P4157/P4158 report-storage omission."""
    rep = json.load(open(os.path.join(RES, 'report_main.json'),
                         encoding='utf-8'))
    r57 = json.load(open(P4157_REPORT, encoding='utf-8'))
    m57 = {(p['f'], p['g']): p['measured'] for p in r57['bridge']['pairs']}
    rows = rep['gates']['pairs']
    diffs = [abs(p['wd'] - m57[(p['f'], p['g'])]) for p in rows
             if (p['f'], p['g']) in m57]
    w_new = [p['wd'] for p in rows if (p['f'], p['g']) in m57]
    w_old = [m57[(p['f'], p['g'])] for p in rows
             if (p['f'], p['g']) in m57]
    rho = spearman(w_new, w_old)
    max_d = max(diffs)
    g_d0 = bool(rho >= 0.99 and max_d < 0.1)
    # G-D1 from TENSE rows
    t_rows = [p for p in rows if p['f'] == 'TENSE']
    neg_w = any(p['wd'] < -0.3 for p in t_rows)
    neg_c = any(p['mu_g_nm'] < -0.3 for p in t_rows)
    neg_b = any(p['b_fg'] < -0.3 for p in t_rows)
    if not neg_w:
        d1 = 'NEG_NOT_REPLICATED'
    elif neg_c and neg_b:
        d1 = 'NEG_MIXED'
    elif neg_c:
        d1 = 'NEG_FROM_CONTENT'
    elif neg_b:
        d1 = 'NEG_FROM_BASELINE'
    else:
        d1 = 'NEG_WEAK_UNATTRIBUTED'
    dom = rep['gates']['G_D2_dominance']
    v2 = ('WDCOMP_CONTENT_DOMINANT' if dom['content_nm'] > dom['baseline']
          else 'WDCOMP_BASELINE_DOMINANT'
          if dom['baseline'] > dom['content_nm'] else 'WDCOMP_SPLIT')
    n_d3 = sum(1 for p in rows if p['mu_g_nm_over_full'] >= 0.5)
    verdict = 'REPRO_FAIL' if not g_d0 else f'{v2}|{d1}'
    rep['gates']['G_D0_repro'] = {'spearman': round(rho, 4),
                                  'max_abs_diff': round(max_d, 4),
                                  'pass': g_d0,
                                  'note': 'source=P4157 bridge pairs'}
    rep['gates']['G_D1_verdict'] = d1
    rep['gates']['G_D3_wrong_centroid_sufficient_pairs'] = n_d3
    rep['verdict'] = verdict
    with open(os.path.join(RES, 'report_verdict.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, indent=1, default=bool)
    save_lines('judge')
    log(f'JUDGE VERDICT: {verdict} (G-D0={g_d0} rho={rho:.3f} '
        f'max_d={max_d:.4f} D1={d1} D3={n_d3}/12)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main', 'judge'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
        save_lines('selftest')
    elif a.stage == 'judge':
        run_judge()
    else:
        run_main()


if __name__ == '__main__':
    main()
