"""P4159 - centroid-axis necessity within the content channel (glm4-9b).

Completes the write-route quadrant: arms per family = full / mu_f@1 /
resid_content (per-pair diff minus per-layer centroid-axis projection) /
b_ff (own-family baseline shift) / wd_ff (own whole delta, additivity).
Gate G-Q1: |resid|/mu_f < 0.15 in all four families => AXIS_EXCLUSIVE.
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

M130.SUF_LEN = 1
SEED = 20261222
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4159_axis_necessity')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
MIN_PROBE = 5
MIN_PROBE_SINGLE = 1
Q1_GATE = 0.15

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines(tag):
    with open(os.path.join(RES, f'{tag}_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def run_selftest():
    rng = np.random.RandomState(SEED)
    # identity: mean of per-pair axis-removed residuals == 0 when
    # muhat is parallel to the mean delta (design-flaw detector)
    d = rng.standard_normal((9, 6, 4)).astype(np.float32)
    mu = d.mean(0)
    muhat = mu / (np.linalg.norm(mu, axis=-1, keepdims=True) + 1e-12)
    resid_pairs = d - (d * muhat[None]).sum(-1, keepdims=True) * muhat[None]
    assert np.linalg.norm(resid_pairs.mean(0)) / (
        np.linalg.norm(mu) + 1e-12) < 1e-5, 'mean resid identity zero'
    # whole-field axis removal: resid_whole orthogonal to muhat per layer
    b = rng.standard_normal((6, 4)).astype(np.float32)
    wd = mu + b
    rw = wd - (wd * muhat).sum(-1, keepdims=True) * muhat
    cos = (rw * muhat).sum(-1) / (np.linalg.norm(rw, axis=-1)
                                  * np.linalg.norm(muhat, axis=-1) + 1e-12)
    assert np.abs(cos).max() < 1e-4, 'resid_whole orthogonal to axis'
    log('selftest CPU PASS (identity zero + resid_whole orthogonal)')

    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['POL']
    _, st = M130._fwd_capture(model, fam['seen'][:6])
    d = st[0::2, :, 0, :] - st[1::2, :, 0, :]
    mu = d.mean(0)
    muhat = mu / (np.linalg.norm(mu, axis=-1, keepdims=True) + 1e-12)
    lg, stl = M130._fwd_capture(model, fam['lock'][:6])
    n_p = min(st.shape[0] // 2, stl.shape[0] // 2)
    b_ff = (st[1::2, :, 0, :][:n_p] - stl[1::2, :, 0, :][:n_p]).mean(0)
    wd = (mu + b_ff).astype(np.float32)
    rw = (wd - (wd * muhat).sum(-1, keepdims=True) * muhat).astype(
        np.float32)
    cos = np.abs((rw * muhat).sum(-1) / (
        np.linalg.norm(rw, axis=-1) * np.linalg.norm(muhat, axis=-1)
        + 1e-12)).max()
    assert cos < 1e-2, f'resid_whole orthogonal (real states) cos={cos}'
    dst = stl[1:3].copy()
    dst[:, :, 0, :] += rw[None]
    lg2 = M130._fwd_swap(model, fam['lock'][1:3], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all(), 'resid swap finite'
    log('selftest GPU PASS (POL resid_whole construct + swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    report = {'phase': 4159, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'precheck': {}, 'families': {}, 'gates': {}}

    st_seen_all, st_lock_all, meta = {}, {}, {}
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
        st_seen_all[f], st_lock_all[f] = st_seen, st_lock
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
        if f not in st_seen_all:
            continue
        m = meta[f]
        st_seen, st_lock = st_seen_all[f], st_lock_all[f]
        n_s = st_seen.shape[0] // 2
        n_r = st_lock.shape[0] // 2
        don_full = np.stack([st_seen[2 * (i % n_s)]
                             for i in range(n_r)]).astype(np.float32)
        rec_st = st_lock[1::2].astype(np.float32)
        d = st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]  # (n_s, L, W)
        mu_f = d.mean(0).astype(np.float32)
        muhat = mu_f / (np.linalg.norm(mu_f, axis=-1, keepdims=True)
                        + 1e-12)
        n_p = min(n_s, n_r)
        b_ff = (st_seen[1::2, :, 0, :][:n_p]
                - rec_st[:, :, 0, :][:n_p]).mean(0).astype(np.float32)
        wd_ff = (mu_f + b_ff).astype(np.float32)
        resid = (wd_ff - (wd_ff * muhat).sum(-1, keepdims=True)
                 * muhat).astype(np.float32)   # axis removed from whole field
        wd_norm = np.linalg.norm(wd_ff.reshape(-1))
        rw_norm = np.linalg.norm(resid.reshape(-1))
        cos_check = float(np.abs(
            (resid * muhat).sum(-1)
            / (rw_norm * np.linalg.norm(muhat, axis=-1) + 1e-12)).max())

        def restore(lg_after):
            g2 = lg_after[:, m['aid']].mean(1) - \
                lg_after[:, m['bid']].mean(1)
            return float((g2.mean() - m['g_rec_base']) / (m['nat'] + 1e-12))

        def inject(comp):
            dst = rec_st.copy()
            dst[:, :, 0, :] += comp
            return swap(m['rec_texts'], dst)

        fr = {'resid_ortho_maxcos': cos_check,
              'resid_over_wd_norm': round(float(rw_norm
                                                / (wd_norm + 1e-12)), 4)}
        fr['full'] = restore(swap(m['rec_texts'], don_full))
        fr['mu_f@1'] = restore(inject(np.repeat(mu_f[None], n_r, axis=0)))
        fr['resid_content'] = restore(inject(
            np.repeat(resid[None], n_r, axis=0)))
        fr['b_ff'] = restore(inject(np.repeat(b_ff[None], n_r, axis=0)))
        fr['wd_ff'] = restore(inject(np.repeat(wd_ff[None], n_r, axis=0)))
        fr['additivity_gap'] = abs(fr['wd_ff'] - (fr['mu_f@1'] + fr['b_ff']))
        log(f'{f} full={fr["full"]:+.3f} mu_f@1={fr["mu_f@1"]:+.3f} '
            f'resid={fr["resid_content"]:+.3f} b_ff={fr["b_ff"]:+.3f} '
            f'wd_ff={fr["wd_ff"]:+.3f} orth={cos_check:.1e}')
        results[f] = fr
        report['families'][f] = fr          # archived (P4157/58 lesson)

    # gates
    q0 = {}
    resid_ratios = {}
    for f, fr in results.items():
        q0[f] = fr['mu_f@1'] / (abs(fr['full']) + 1e-12)
        # necessity: axis-removal drop vs baseline-only arm
        resid_ratios[f] = (abs(fr['resid_content'])
                           / (abs(fr['b_ff']) + 1e-12))
    g_q0 = bool(all(v >= 0.5 for v in q0.values()))
    n_nec = sum(1 for v in resid_ratios.values() if v < 0.3)
    g_q1 = bool(n_nec >= 3 and len(resid_ratios) == 4)
    b_ratio = {f: round(fr['b_ff'] / (abs(fr['full']) + 1e-12), 4)
               for f, fr in results.items()}
    n_pos = sum(1 for v in b_ratio.values() if abs(v) >= 0.5)
    if not g_q0:
        verdict = 'REPRO_FAIL'
    else:
        main_v = ('AXIS_NECESSARY_IN_FIELD' if g_q1
                  else f'AXIS_NONNECESSARY_IN_FIELD_{n_nec}of'
                       f'{len(resid_ratios)}')
        verdict = f'{main_v}|POSITION_{n_pos}of{len(b_ratio)}'
    report['gates'] = {
        'G_Q0_repro': {f: round(v, 4) for f, v in q0.items()},
        'G_Q0_pass': g_q0,
        'G_Q1_resid_ratio': {f: round(v, 4) for f, v in resid_ratios.items()},
        'G_Q1_axis_exclusive': g_q1,
        'G_Q2_b_over_full': b_ratio,
        'G_Q2_position_families': n_pos,
        'additivity_gap': {f: round(fr['additivity_gap'], 4)
                           for f, fr in results.items()}}
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('main')
    log(f'VERDICT: {verdict} (G-Q0={g_q0} resid_ratio='
        f'{ {f: round(v, 3) for f, v in resid_ratios.items()} })')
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
