# -*- coding: utf-8 -*-
"""P4277 residual background-dependent readout: attribution of the
Vpr1 x clothing residual (+4.98) and general res-on-sig decomposition.

Zero-GPU phase. Materials = P4275 frozen states_final.npz (19 arms) +
P4271 offline readout machine (float64). Core identity:
  margin(hf_arm) - margin(hf0) = [margin(hf0+d_sig) - margin(hf0)]
                               + [margin(hf0+d_sig+d_res)
                                  - margin(hf0+d_sig)]
so dev_corr (GPU dm - M_sig_rem) is EXACTLY the residual readout on the
signature background, up to gpu-vs-offline readout error.

  Gates (dose1, 9 cells; dose0.25/0.5 = preregistered holdout; v1.1):
  G_CLOSE    |dev_corr - res_on_sig| <= 0.10 (all 9)
  G_INTERACT Vpr1 clothing |res_on_sig - res_on_nat| >= 2.0 and
             >= 0.5|dev_corr|
  G_DIFFUSE  carrier EXISTS iff min_v |dev_corr'(v)| < 0.6|dev_corr|
             over {54 bank + top-5 PC + rand10} AND argmin is not a
             rand direction (PREREG v1.1: v1 max-logic was wrong).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4277_residual')
P4275D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
P4271D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
SEED = 4277
FAMS = ['家电', '乐器', '服装']
DIRS3 = ['Vpr3', 'Vsh4', 'Vpr1']
DOSES = [0.25, 0.5, 1.0]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def load_everything():
    import p4271_signature as P71
    import p4266_reset as P66
    import p4077_gemmascale as P77
    _, e2g, es = P77.cloze_rows()
    W7, norm_w, eps, cids = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(es, e2g)
    Z = dict(np.load(os.path.join(P4275D, 'states_final.npz')).items())
    hf0 = Z['hfA0'].astype(np.float64)
    m0 = P71.margins_from_h(hf0[rows], W7, norm_w, eps, gcol)
    fam = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    h31 = np.load(os.path.join(P66.RES, 'captures_A0.npz'))[
        'h31'].astype(np.float64)
    return P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, m0, \
        fam, h31


def make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, m0, fam):
    def prof(delta, base=None):
        b = hf0 if base is None else base
        m1 = P71.margins_from_h(b[rows] + delta[rows], W7, norm_w, eps,
                                gcol)
        m0b = P71.margins_from_h(b[rows], W7, norm_w, eps, gcol)
        dm = m1 - m0b
        return {g: float(dm[fam[g]].mean()) for g in FAMS}
    return prof


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: decomposition identity on synthetic states + linear readout
    d = 32
    hf0 = rng.standard_normal((8, d))
    W = rng.standard_normal((6, d))
    rows = np.arange(8)
    gcol = np.zeros(8, dtype=int)
    # margin = W[gcol]@h - max_j W[j]@h (lse-free surrogate, linear-ish)
    def margins(h):
        s = h @ W.T
        return s[np.arange(len(h)), gcol] - s.max(1)
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    c = hf0 @ u
    d_sig = -c[:, None] * u[None, :]
    d_res = rng.standard_normal((8, d)) * 0.3
    dt = hf0 + d_sig + d_res
    def prof(delta, base):
        return float((margins(base + delta) - margins(base)).mean())
    tot = prof(dt - hf0, hf0)
    direct = prof(d_sig, hf0)
    ros = prof(d_res, hf0 + d_sig)
    assert abs(tot - (direct + ros)) < 1e-10, \
        f'trap-A identity {tot} vs {direct + ros}'
    log('trap-A exact decomposition identity PASS')
    # trap-B: identity holds even with nonlinear readout
    def margins_nl(h):
        s = h @ W.T
        return s[np.arange(len(h)), gcol] - \
            np.log(np.exp(s).sum(1)) + np.log(6.0)
    tot = float((margins_nl(dt) - margins_nl(hf0)).mean())
    direct = float((margins_nl(hf0 + d_sig) - margins_nl(hf0)).mean())
    ros = float((margins_nl(hf0 + d_sig + d_res) -
                 margins_nl(hf0 + d_sig)).mean())
    assert abs(tot - (direct + ros)) < 1e-10, 'trap-B nonlinear identity'
    log('trap-B nonlinear readout identity PASS')
    # trap-C: d_res construction round trip
    d_res2 = (dt - hf0) - d_sig
    assert np.abs(d_res2 - d_res).max() < 1e-12, 'trap-C roundtrip'
    log('trap-C residual roundtrip PASS')
    # trap-D: base-shift changes residual readout (background dependence
    # is possible, not identity) — sanity that ros != res_on_nat generally
    ros2 = prof(d_res, hf0 + 2.0 * d_sig)
    assert ros2 != ros, 'trap-D background sensitivity'
    log('trap-D background-shift sensitivity PASS')
    # trap-E: materials consistency — prof(d_sig) matches frozen
    # P4275 decomp M_sig_removal to 1e-9 (PREREG requirement)
    P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, m0, fam, \
        h31 = load_everything()
    prof = make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, m0, fam)
    decomp = json.load(open(os.path.join(
        P4275D, 'report_decomp.json'), encoding='utf-8'))
    import p4275_collateral as P75
    dirs = P75.load_dirs(h31.shape[1])
    worst = 0.0
    for dk in DIRS3:
        u = dirs[dk]
        c = h31 @ u
        sig = -c[:, None] * u[None, :]
        p = prof(sig)
        ref = decomp['offline'][dk]['M_sig_removal']
        worst = max(worst, max(abs(p[g] - ref[g]) for g in FAMS))
    assert worst < 1e-9, f'trap-E frozen signature mismatch {worst}'
    log(f'trap-E frozen M_sig_removal consistency PASS (max dev '
        f'{worst:.2e})')
    # trap-F: gate logic behavior on synthetic states (PREREG v1.1)
    # carrier present -> gate detects it; pure noise -> diffuse.
    def gate_diffuse_synth(d_res_s, dev_s, cands_s, rand_mask_s,
                           thr=0.6):
        """dev_corr'(v) via LINEAR surrogate readout; returns
        (carrier_found, argmin_name, min_abs, rand_min_abs)."""
        vals = {}
        for name, v in cands_s.items():
            vv = v / np.linalg.norm(v)
            dt2 = d_res_s - (d_res_s @ vv)[:, None] * vv[None, :]
            # surrogate: projection of residual on a fixed readout row
            vals[name] = float(np.abs(dt2 @ wread).mean())
        mn_name = min(vals, key=lambda k: abs(vals[k]))
        rand_min = min(abs(vals[k]) for k in vals if rand_mask_s[k])
        found = abs(vals[mn_name]) < thr * abs(dev_s) and \
            not rand_mask_s[mn_name]
        return found, mn_name, abs(vals[mn_name]), rand_min
    d2 = 64
    wread = rng.standard_normal(d2)
    # case 1: carrier = known direction
    u_c = rng.standard_normal(d2)
    u_c /= np.linalg.norm(u_c)
    noise = rng.standard_normal((40, d2)) * 0.1
    d_res_c = 3.0 * (noise @ u_c)[:, None] * u_c[None, :] + noise
    cands_c = {'carrier': u_c, 'other': np.eye(d2)[0]}
    rand_c = {'other': True, 'carrier': False}
    found, nm, mn, rmn = gate_diffuse_synth(d_res_c, 3.0, cands_c,
                                            rand_c)
    assert found and nm == 'carrier', f'trap-F carrier miss {nm}'
    # case 2: isotropic noise (no carrier) -> diffuse
    d_res_n = rng.standard_normal((40, d2))
    cands_n = {'PC': np.eye(d2)[1], 'r1': rng.standard_normal(d2),
               'r2': rng.standard_normal(d2)}
    rand_n = {'PC': False, 'r1': True, 'r2': True}
    found2, nm2, mn2, rmn2 = gate_diffuse_synth(d_res_n, 1.0, cands_n,
                                                rand_n, thr=0.05)
    assert not found2, f'trap-F false carrier {nm2}'
    log('trap-F gate logic (carrier detect / noise diffuse) PASS')
    log('selftest ALL PASS')


# ---------------------------------------------------------------- main

def run_main():
    import p4275_collateral as P75
    t0 = time.time()
    (P71, P66, e2g, es, W7, norm_w, eps, rows, gcol, Z, hf0, m0,
     fam, h31) = load_everything()
    prof = make_prof(P71, W7, norm_w, eps, rows, gcol, hf0, m0, fam)
    dirs = P75.load_dirs(h31.shape[1])
    raw = json.load(open(os.path.join(P4275D, 'report_raw.json'),
                         encoding='utf-8'))
    decomp75 = json.load(open(os.path.join(
        P4275D, 'report_decomp.json'), encoding='utf-8'))

    # ---- per-arm analysis (dose1 primary; 0.25/0.5 holdout)
    arms_out = {}
    for dk in DIRS3:
        u = dirs[dk]
        c = h31 @ u
        sig = -c[:, None] * u[None, :]
        mr = prof(sig)
        for a in DOSES:
            dt = Z[f'rem_{dk}_d{str(a).replace(".", "p")}'].astype(
                np.float64)
            dti = Z[f'inj_{dk}_d{str(a).replace(".", "p")}'].astype(
                np.float64)
            d_res = (dt - hf0) - sig
            d_res_i = (dti - hf0) + sig
            ros = prof(d_res, base=hf0 + sig)
            ron = prof(d_res)
            gpu = {g: raw['results']['arms'][f'rem_{dk}@{a}'][g]
                   for g in FAMS}
            dev_corr = {g: gpu[g] - mr[g] for g in FAMS}
            geom = {
                'norm_ratio_r': float(np.linalg.norm(d_res) /
                                      max(np.linalg.norm(sig), 1e-12)),
                'norm_ratio_i': float(
                    np.linalg.norm(d_res_i) /
                    max(np.linalg.norm(sig), 1e-12)),
                'cos_r_neg_i': float(np.mean(
                    (d_res * (-d_res_i)).sum(1) /
                    (np.linalg.norm(d_res, axis=1) *
                     np.linalg.norm(-d_res_i, axis=1) + 1e-12)))}
            arms_out[f'{dk}@{a}'] = {
                'M_sig_rem': mr, 'dev_corr': dev_corr,
                'res_on_sig': ros, 'res_on_nat': ron, 'geom': geom}
            log(f'{dk}@{a}: dev_corr=' +
                ' '.join(f'{g}={dev_corr[g]:+.3f}' for g in FAMS) +
                f' | ros=' +
                ' '.join(f'{g}={ros[g]:+.3f}' for g in FAMS) +
                f' | ron=' +
                ' '.join(f'{g}={ron[g]:+.3f}' for g in FAMS) +
                f" | cos_r/-i={geom['cos_r_neg_i']:+.3f}")

    # ---- G_CLOSE (dose1, 9 cells)
    close_errs = {}
    g_close = True
    for dk in DIRS3:
        e = arms_out[f'{dk}@1.0']
        for g in FAMS:
            err = abs(e['dev_corr'][g] - e['res_on_sig'][g])
            close_errs[f'{dk}|{g}'] = err
            if err > 0.10:
                g_close = False
    log(f'G_CLOSE max_err={max(close_errs.values()):.4f} -> {g_close}')

    # ---- G_INTERACT (Vpr1 x clothing)
    e1 = arms_out['Vpr1@1.0']
    inter = {g: e1['res_on_sig'][g] - e1['res_on_nat'][g]
             for g in FAMS}
    dev_cl = e1['dev_corr']['服装']
    g_interact = bool(abs(inter['服装']) >= 2.0 and
                      abs(inter['服装']) >= 0.5 * abs(dev_cl))
    log(f'G_INTERACT interact_cl={inter["服装"]:+.3f} '
        f'dev_corr_cl={dev_cl:+.3f} -> {g_interact}')

    # ---- G_DIFFUSE (single-direction carrier test, PREREG v1.1)
    dt = Z['rem_Vpr1_d1p0'].astype(np.float64)
    u1 = dirs['Vpr1']
    c = h31 @ u1
    sig = -c[:, None] * u1[None, :]
    d_res = (dt - hf0) - sig
    m_bg = P71.margins_from_h((hf0 + sig)[rows], W7, norm_w, eps, gcol)
    dev_cl = e1['dev_corr']['服装']
    cands = dict(dirs)
    Xc = d_res - d_res.mean(0, keepdims=True)
    Usv, Sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    for i in range(5):
        upc = Vt[i] / np.linalg.norm(Vt[i])
        cands[f'PC{i}'] = upc
    rng_r = np.random.default_rng(4277)
    is_rand = {}
    for i in range(10):
        v = rng_r.standard_normal(hf0.shape[1])
        v = v / np.linalg.norm(v)
        cands[f'rand{i}'] = v
        is_rand[f'rand{i}'] = True
    for k in cands:
        is_rand.setdefault(k, False)
    devp = {}
    for name, v in cands.items():
        v = v / np.linalg.norm(v)
        dt2 = dt - (dt @ v)[:, None] * v[None, :]
        m2 = P71.margins_from_h(dt2[rows], W7, norm_w, eps, gcol)
        devp[name] = float((m2 - m_bg)[fam['服装']].mean())
    order = sorted(devp.items(), key=lambda kv: abs(kv[1]))
    mn_name, mn_val = order[0]
    rand_min = min(abs(devp[k]) for k in devp if is_rand[k])
    carrier_found = bool(abs(mn_val) < 0.6 * abs(dev_cl) and
                         not is_rand[mn_name])
    g_diffuse = not carrier_found
    log(f'G_DIFFUSE argmin={mn_name} dev\'={mn_val:+.3f} '
        f'(thr={0.6 * abs(dev_cl):.3f}) rand_min={rand_min:.3f} '
        f'carrier={carrier_found} -> diffuse={g_diffuse}')

    # ---- holdout: dose 0.25/0.5 closure (opened only after gates)
    holdout = {}
    for dk in DIRS3:
        for a in (0.25, 0.5):
            e = arms_out[f'{dk}@{a}']
            holdout[f'{dk}@{a}'] = {
                g: abs(e['dev_corr'][g] - e['res_on_sig'][g])
                for g in FAMS}
    holdout_max = max(max(v.values()) for v in holdout.values())
    log(f'holdout closure max_err={holdout_max:.4f}')

    gates = {'G_CLOSE': g_close, 'G_INTERACT': g_interact,
             'G_DIFFUSE': g_diffuse}
    if not g_close:
        verdict = 'DECOMP_NOT_CLOSED'
    elif not g_interact:
        verdict = 'RESIDUAL_ADDITIVE_READOUT'
    elif g_diffuse:
        verdict = 'RESIDUAL_BACKGROUNDCONTENT_DIFFUSE'
    else:
        verdict = 'RESIDUAL_SINGLEDIRECTION_CARRIER'
    log(f'verdict: {verdict}')

    out = {'meta': {'phase': SEED, 'zero_gpu': True},
           'gates': gates, 'verdict': verdict,
           'close_errs': close_errs,
           'holdout_closure_max': holdout_max,
           'interact_vpr1': inter, 'dev_prime': devp,
           'carrier': {'found': carrier_found, 'dir': mn_name,
                       'val': mn_val, 'rand_min': rand_min},
           'arms': arms_out, 'elapsed': time.time() - t0}
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s verdict={verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
