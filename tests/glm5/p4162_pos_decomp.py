"""P4162 - position-route decomposition inside the own-family field (glm).

Two new arms complete the P4159 separation:
  Arm A = mu_f + b_ff_perp  (full axis + orthogonal baseline)
  Arm B = mu_f + b_ff_para  (full axis + parallel baseline component)
Anchors recomputed identically to P4159 (full / mu_f@1 / wd_ff / resid /
b_ff) and compared against the frozen P4159 report (G-P0, max|diff|<0.1).
Parallel-baseline contribution = restore(B) - restore(mu); orthogonal
contribution = restore(A) - restore(mu).  PREREG_v1 frozen.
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
SEED = 20261222                     # identical to P4159 (anchor comparability)
LAYERS = M130.LAYERS
RES = os.path.join(HERE, 'result', 'p4162_pos_decomp')
P4159_REPORT = os.path.join(HERE, 'result', 'p4159_axis_necessity',
                            'report_main.json')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
MIN_PROBE = 5
MIN_PROBE_SINGLE = 1
REPRO_GATE = 0.1
PARA_GATE = 0.1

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
    # decomposition identity: A + B == 2*mu + b (up to fp), and
    # wd - A == b_para, wd - B == b_perp, b_perp orthogonal to muhat
    mu = rng.standard_normal((9, 6)).astype(np.float32)
    b = rng.standard_normal((9, 6)).astype(np.float32)
    muhat = mu / (np.linalg.norm(mu, axis=-1, keepdims=True) + 1e-12)
    b_para = (b * muhat).sum(-1, keepdims=True) * muhat
    b_perp = b - b_para
    A, B, wd = mu + b_perp, mu + b_para, mu + b
    assert np.abs(A + B - 2 * mu - b).max() < 1e-4, 'A+B identity'
    assert np.abs(wd - A - b_para).max() < 1e-4, 'wd-A=b_para'
    assert np.abs(wd - B - b_perp).max() < 1e-4, 'wd-B=b_perp'
    cos = np.abs((b_perp * muhat).sum(-1) / (
        np.linalg.norm(b_perp, axis=-1) * np.linalg.norm(muhat, axis=-1)
        + 1e-12)).max()
    assert cos < 1e-4, 'b_perp orthogonal'
    log('selftest CPU PASS (A/B decomposition identities)')
    # GPU smoke: construct + swap finite on POL
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    fam = fams['POL']
    _, st = M130._fwd_capture(model, fam['seen'][:6])
    d = st[0::2, :, 0, :] - st[1::2, :, 0, :]
    mu_f = d.mean(0)
    muhat = mu_f / (np.linalg.norm(mu_f, axis=-1, keepdims=True) + 1e-12)
    lg, stl = M130._fwd_capture(model, fam['lock'][:6])
    n_p = min(st.shape[0] // 2, stl.shape[0] // 2)
    b_ff = (st[1::2, :, 0, :][:n_p] - stl[1::2, :, 0, :][:n_p]).mean(0)
    b_para = ((b_ff * muhat).sum(-1, keepdims=True) * muhat).astype(np.float32)
    b_perp = (b_ff - b_para).astype(np.float32)
    dst = stl[1:3].copy()
    dst[:, :, 0, :] += (mu_f + b_perp)[None]
    lg2 = M130._fwd_swap(model, fam['lock'][1:3], dst,
                         set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg2).all(), 'Arm A swap finite'
    log('selftest GPU PASS (POL Arm A construct + swap finite)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    report = {'phase': 4162, 'model': 'glm', 'seed': SEED,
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
        b_para = ((b_ff * muhat).sum(-1, keepdims=True)
                  * muhat).astype(np.float32)
        b_perp = (b_ff - b_para).astype(np.float32)
        wd_ff = (mu_f + b_ff).astype(np.float32)
        resid = b_perp.copy()            # identical to P4159 resid_whole
        arm_A = (mu_f + b_perp).astype(np.float32)   # wd_ff - b_para
        arm_B = (mu_f + b_para).astype(np.float32)   # wd_ff - b_perp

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
        fr['wd_ff'] = restore(inject(np.repeat(wd_ff[None], n_r, axis=0)))
        fr['resid_perp'] = restore(inject(np.repeat(resid[None], n_r,
                                                    axis=0)))
        fr['b_ff'] = restore(inject(np.repeat(b_ff[None], n_r, axis=0)))
        fr['arm_A_mu_plus_perp'] = restore(inject(np.repeat(arm_A[None], n_r,
                                                            axis=0)))
        fr['arm_B_mu_plus_para'] = restore(inject(np.repeat(arm_B[None], n_r,
                                                            axis=0)))
        fr['para_contrib'] = fr['arm_B_mu_plus_para'] - fr['mu_f@1']
        fr['perp_contrib'] = fr['arm_A_mu_plus_perp'] - fr['mu_f@1']
        log(f'{f} full={fr["full"]:+.3f} mu={fr["mu_f@1"]:+.3f} '
            f'wd={fr["wd_ff"]:+.3f} resid={fr["resid_perp"]:+.3f} '
            f'b_ff={fr["b_ff"]:+.3f} A={fr["arm_A_mu_plus_perp"]:+.3f} '
            f'B={fr["arm_B_mu_plus_para"]:+.3f} '
            f'para={fr["para_contrib"]:+.3f} perp={fr["perp_contrib"]:+.3f}')
        results[f] = fr
        report['families'][f] = fr          # archived (P4157/58 lesson)

    # ---------- gates ----------
    r59 = json.load(open(P4159_REPORT, encoding='utf-8'))
    anchor_pairs = [('mu_f@1', 'mu_f@1'), ('wd_ff', 'wd_ff'),
                    ('resid_perp', 'resid_content'), ('b_ff', 'b_ff')]
    repro = {}
    n_ok = 0
    for f, fr in results.items():
        fr59 = r59['families'].get(f, {})
        diffs = {new_k: abs(fr[new_k] - fr59[old_k])
                 for new_k, old_k in anchor_pairs if old_k in fr59}
        repro[f] = {k: round(v, 4) for k, v in diffs.items()}
        if diffs and max(diffs.values()) < REPRO_GATE:
            n_ok += 1
    g_p0 = bool(n_ok == len(results) and len(results) == 4)
    para = {f: round(fr['para_contrib'], 4) for f, fr in results.items()}
    n_inert = sum(1 for v in para.values() if abs(v) < PARA_GATE)
    g_p1 = bool(n_inert >= 3)
    if not g_p0:
        verdict = f'ANCHOR_REPRO_FAIL_{n_ok}of4'
    else:
        verdict = (f'POSITION_DECOMP_PARALLEL_INERT_{n_inert}of4'
                   if g_p1 else f'POSITION_DECOMP_PARALLEL_ACTIVE_{4 - n_inert}of4')
    report['gates'] = {
        'G_P0_anchor_repro_maxdiff': repro,
        'G_P0_pass': g_p0,
        'G_P1_para_contrib': para,
        'G_P1_parallel_inert_families': n_inert,
        'G_P2_perp_contrib': {f: round(fr['perp_contrib'], 4)
                              for f, fr in results.items()}}
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('main')
    log(f'VERDICT: {verdict} (P0={g_p0} para={para})')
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
