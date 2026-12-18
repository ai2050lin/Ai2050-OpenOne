# -*- coding: utf-8 -*-
"""P4275 collateral-masking mechanism: even/odd dose decomposition +
state-level residual carrier.

P4272 observed: removal off-target family deviations all negative,
rem+inj NOT antisymmetric. The removal and injection operators are
SYMMETRIC perturbations around the natural state (h ∓ α·(h@u)u), so
exactly:
  E(α) = (rem+inj)/2 = even response  (α² leading term)
  O(α) = (rem−inj)/2 = odd response   (linear signature S + α³ ...)
Collateral damage = even part + odd excess (O+S). State-level
carrier: Δ_res = (hf_arm − hf_A0) ∓ c·u, its readout effect M_res.

Arms: A0 + {rem,inj}×{Vpr3,Vsh4,Vpr1}×dose{0.25,0.5,1.0} = 19,
final states captured (float32).
Gates: G_ANCHOR (a0 bit), G_EVEN (e2<0 & R²>0.85, Vpr3 off-target),
G_RES (M_res<0 & ≥0.5|dev|, Vpr3 off-target).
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
SEED = 4275
N_LAYERS = 34
A0_1215 = -1.8955500721931458
P4271D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
P4266D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')
FAMS = ['家电', '乐器', '服装']
DOSES = [0.25, 0.5, 1.0]
DIRS3 = ['Vpr3', 'Vsh4', 'Vpr1']


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def load_dirs(dim):
    """Bank recipe identical to P4271/P4274 (census subset)."""
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    dirs = {}
    for k in range(6):
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    return dirs


# ------------------------------------------------- GPU capture forward

def forward_capture(model, t, prompts_meta, Q, inj_l, dose=1.0,
                    v_res=None, alpha=0.0):
    """P4269.forward_gain verbatim op + final-state capture."""
    from p3962_d2_qwen14_cross import build_batch
    import torch
    import p4077_gemmascale as P77
    out_lg, out_hf = [], []
    n = len(prompts_meta)
    qt = None
    if Q is not None and dose != 0.0:
        qt = torch.from_numpy(np.ascontiguousarray(
            Q.astype(np.float32))).cuda()
    vt = None
    if v_res is not None and alpha != 0.0:
        vt = torch.from_numpy(np.ascontiguousarray(
            v_res.astype(np.float32))).cuda()
    with torch.no_grad():
        for st_ in range(0, n, 72):
            chunk = prompts_meta[st_:st_ + 72]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            ro_t = torch.from_numpy(cols).to(ids.device)
            idx_t = torch.arange(nn, device=ids.device)
            xb, ang = P77.forward_to(model, ids, pos, mask, width,
                                     inj_l)
            h = xb[idx_t, ro_t].float()
            if qt is not None or vt is not None:
                coeff_v = (h @ vt) if vt is not None else None
                if qt is not None:
                    h = h - dose * ((h @ qt.T) @ qt)
                if vt is not None:
                    h = h + alpha * coeff_v[:, None] * vt[None, :]
                assert bool(torch.isfinite(h).all())
            xb = xb.clone()
            xb[idx_t, ro_t] = h.to(xb.dtype)
            for b in range(inj_l, N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    hh = model.mlp_hidden(
                        layer, layer.pre_feedforward_layernorm(pp))
                    xb = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_hf.append(hf.detach().cpu().numpy().astype(np.float32))
            log(f'packet rows={st_ + nn}/{n} L{inj_l} dose={dose} '
                f'alpha={alpha} Q={"Y" if qt is not None else "N"} '
                f'inj={"Y" if vt is not None else "N"}')
    return (np.concatenate(out_lg), np.concatenate(out_hf))


# ------------------------------------------------------ offline math

def fit_alpha2(doses, E):
    """Through-origin E ≈ e2·α² regression; returns (e2, R2)."""
    a2 = np.array(doses) ** 2
    E = np.asarray(E, dtype=np.float64)
    denom = float((a2 * a2).sum())
    if denom < 1e-20 or float((E * E).sum()) < 1e-20:
        return 0.0, 0.0
    e2 = float((a2 * E).sum() / denom)
    resid = E - e2 * a2
    r2 = 1.0 - float((resid * resid).sum()) / float((E * E).sum())
    return e2, r2


def fit_odd(doses, O):
    """O(α)/α = S + g3·α²: returns (S_hat, g3)."""
    x = np.array(doses) ** 2
    y = np.array(O) / np.array(doses)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1])


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: even/odd exactness on a scalar Taylor function
    # g(h±αδ) = g0 ± αg1 + α²g2 ± α³g3 (simulate rem/inj margins)
    g1, g2, g3 = 1.7, -2.3, 0.9
    def g(sign, a):
        return 0.5 + sign * (a * g1 + a ** 3 * g3) + a ** 2 * g2
    g0 = 0.5
    for a in DOSES:
        rem, inj = g(-1, a) - g0, g(+1, a) - g0
        E = (rem + inj) / 2
        O = (rem - inj) / 2
        assert abs(E - a ** 2 * g2) < 1e-12, 'trap-A even'
        assert abs(O + (a * g1 + a ** 3 * g3)) < 1e-12, 'trap-A odd'
    e2, r2 = fit_alpha2(DOSES, [(g(-1, a) + g(1, a)) / 2 - g0
                                for a in DOSES])
    assert abs(e2 - g2) < 1e-9 and r2 > 0.999999, \
        f'trap-A fit e2={e2} r2={r2}'
    log('trap-A even/odd exactness + fit PASS')
    # trap-B: operator vector arithmetic (symmetric perturbations)
    d = 48
    h = rng.standard_normal((6, d))
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    c = h @ u
    rem = h - 1.0 * c[:, None] * u[None, :]
    inj = h + 1.0 * c[:, None] * u[None, :]
    assert np.abs((rem - h) + (inj - h)).max() < 1e-12, 'trap-B sym'
    assert np.abs(rem @ u).max() < 1e-10, 'trap-B zeroed'
    log('trap-B operator symmetry PASS')
    # trap-C: odd fit recovers S on synthetic O(α) = S·α + g3·α³
    S_true, g3v = -1.911, 0.7
    O = [S_true * a + g3v * a ** 3 for a in DOSES]
    s_hat, g3_hat = fit_odd(DOSES, O)
    assert abs(s_hat - S_true) < 1e-9 and abs(g3_hat - g3v) < 1e-9, \
        f'trap-C odd fit {s_hat} {g3_hat}'
    log('trap-C odd decomposition fit PASS')
    # trap-D: residual identity construction
    hf0 = rng.standard_normal((6, d))
    d_sig = -c[:, None] * u[None, :]
    hf_arm = hf0 + d_sig + rng.standard_normal((6, d)) * 0.1
    d_res = (hf_arm - hf0) - d_sig
    assert d_res.shape == hf0.shape and np.isfinite(d_res).all()
    assert np.abs((hf_arm - hf0) - d_sig - d_res).max() < 1e-12
    log('trap-D residual identity PASS')
    # trap-E: bank recipe — dirs unit norm, Vpr3 matches P4271 census
    dirs = load_dirs(2560)
    z = np.load(os.path.join(P4266D, 'captures_A0.npz'))
    assert abs(np.linalg.norm(dirs['Vpr3']) - 1.0) < 1e-8
    assert dirs['Vpr3'].shape == (z['h31'].shape[1],)
    log('trap-E bank recipe PASS')
    log('selftest ALL PASS')


# ---------------------------------------------------------------- main

def run_main():
    import torch
    from kv_bf_gemma3 import Engine
    import p4269_gainscan as P69
    import p4266_reset as P66
    import p4271_signature as P71
    import p4077_gemmascale as P77
    t0 = time.time()
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    dirs = load_dirs(2560)

    # A0 capture (states + logits); cross-check vs frozen captures
    L0, hfA0 = forward_capture(model, t, pm, None, 31)
    m0, ents = P69.margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_1215)
    zf = np.load(os.path.join(P4271D, 'captures_final.npz'))
    state_dev = float(np.abs(hfA0 - zf['hf']).max())
    log(f'anchor: a0={a0:.10f} dev_vs_1215={dev:.2e} '
        f'state_dev_vs_frozen={state_dev:.2e}')
    if dev >= 1e-4:
        log('ANCHOR_EVENT -> abort verdict, raw saved only')
        json.dump({'meta': {'phase': SEED}, 'a0': a0, 'dev': dev,
                   'verdict': 'ANCHOR_EVENT'},
                  open(os.path.join(RES, 'report_main.json'), 'w',
                       encoding='utf-8'))
        model.close()
        return

    fam_mask = {g: np.array([e2g[e] == g for e in ents])
                for g in FAMS}
    arms = {}
    for dk in DIRS3:
        u = dirs[dk]
        for a in DOSES:
            arms[f'rem_{dk}@{a}'] = dict(Q=u[None, :], dose=a,
                                         v_res=None, alpha=0.0)
            arms[f'inj_{dk}@{a}'] = dict(Q=None, dose=0.0,
                                         v_res=u, alpha=a)
    results = {'ents': ents, 'm0': m0.tolist(), 'a0': a0,
               'dev_vs_1215': dev, 'state_dev': state_dev,
               'arms': {}}
    H = {}
    for an, spec in arms.items():
        La, hfa = forward_capture(model, t, pm, spec['Q'], 31,
                                  dose=spec['dose'],
                                  v_res=spec['v_res'],
                                  alpha=spec['alpha'])
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        assert ma.shape == (36,) and np.isfinite(ma).all()
        dm = ma - m0
        results['arms'][an] = {
            'dm': dm.tolist(),
            **{f'{g}': float(dm[fam_mask[g]].mean()) for g in FAMS}}
        H[an] = hfa
        log(f'{an}: ' + ' '.join(
            f'{g}={results["arms"][an][g]:+.4f}' for g in FAMS))
    model.close()

    # ---- states npz (raw BEFORE any verdict)
    np.savez(os.path.join(RES, 'states_final.npz'),
             hfA0=hfA0,
             **{an.replace('@', '_d').replace('.', 'p'): H[an]
                for an in arms})
    json.dump({'meta': {'phase': SEED}, 'results': results},
              open(os.path.join(RES, 'report_raw.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('raw + states saved')
    del H

    # ---- offline decomposition (P4271 readout machine)
    _, e2g2, es2 = P77.cloze_rows()
    assert es2 == ents
    W7, norm_w, eps, cids7 = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(ents, e2g)
    hf0 = hfA0.astype(np.float64)
    m0_off = P71.margins_from_h(hf0[rows], W7, norm_w, eps, gcol)
    fam_off = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}

    def prof(delta):
        m1 = P71.margins_from_h(hf0[rows] + delta[rows], W7, norm_w,
                                eps, gcol)
        dm = m1 - m0_off
        return {g: float(dm[fam_off[g]].mean()) for g in FAMS}, dm

    h31 = np.load(os.path.join(P4266D, 'captures_A0.npz'))[
        'h31'].astype(np.float64)
    Z = dict(np.load(os.path.join(RES, 'states_final.npz')).items())
    cen_all = json.load(open(os.path.join(P4271D, 'report_main.json'),
                             encoding='utf-8'))['results']['census']
    offline = {}
    for dk in DIRS3:
        u = dirs[dk]
        c = h31 @ u
        d_sig = -c[:, None] * u[None, :]            # removal signature
        d_sig_i = +c[:, None] * u[None, :]          # injection signature
        p_sig_r, _ = prof(d_sig)
        p_sig_i, _ = prof(d_sig_i)
        # signature cross-check vs frozen census (frozen-state machine)
        m1f = P71.margins_from_h(
            zf['hf'].astype(np.float64)[rows] + d_sig_i[rows], W7,
            norm_w, eps, gcol)
        sig_dev = max(abs((m1f - P71.margins_from_h(
            zf['hf'].astype(np.float64)[rows], W7, norm_w, eps,
            gcol))[fam_off[g]].mean() - cen_all[dk][g])
            for g in FAMS)
        assert sig_dev == 0.0, f'{dk} frozen signature dev {sig_dev}'
        entry = {'M_sig_removal': p_sig_r, 'M_sig_injection': p_sig_i,
                 'sig_dev_vs_frozen': sig_dev}
        for a in DOSES:
            dt_r = Z[f'rem_{dk}_d{str(a).replace(".", "p")}'] \
                .astype(np.float64)
            dt_i = Z[f'inj_{dk}_d{str(a).replace(".", "p")}'] \
                .astype(np.float64)
            d_res_r = (dt_r - hf0) - d_sig
            d_res_i = (dt_i - hf0) - d_sig_i
            m_tot_r, _ = prof(dt_r - hf0)
            m_res_r, _ = prof(d_res_r)
            m_res_i, _ = prof(d_res_i)
            gpu_dm_r = results['arms'][f'rem_{dk}@{a}']
            gpu_dm_i = results['arms'][f'inj_{dk}@{a}']
            entry[f'dose{a}'] = {
                'M_tot_removal': m_tot_r,
                'M_res_removal': m_res_r, 'M_res_injection': m_res_i,
                'gpu_vs_offline_max': max(
                    abs(m_tot_r[g] - gpu_dm_r[g]) for g in FAMS),
                'res_geom': {
                    'norm_ratio_r': float(
                        np.linalg.norm(d_res_r) /
                        max(np.linalg.norm(d_sig), 1e-12)),
                    'norm_ratio_i': float(
                        np.linalg.norm(d_res_i) /
                        max(np.linalg.norm(d_sig_i), 1e-12)),
                    'cos_r_neg_i': float(np.mean(
                        (d_res_r * (-d_res_i)).sum(1) /
                        (np.linalg.norm(d_res_r, axis=1) *
                         np.linalg.norm(-d_res_i, axis=1) + 1e-12)))}}
        offline[dk] = entry

    # ---- even/odd decomposition per dir per family
    decomp = {}
    for dk in DIRS3:
        decomp[dk] = {}
        for g in FAMS:
            rem = [results['arms'][f'rem_{dk}@{a}'][g] for a in DOSES]
            inj = [results['arms'][f'inj_{dk}@{a}'][g] for a in DOSES]
            E = [(r + i) / 2 for r, i in zip(rem, inj)]
            O = [(r - i) / 2 for r, i in zip(rem, inj)]
            e2c, r2c = fit_alpha2(DOSES, E)
            s_hat, g3c = fit_odd(DOSES, O)
            cen = cen_all[dk][g]
            decomp[dk][g] = {
                'E': E, 'O': O, 'e2': e2c, 'R2': r2c,
                'S_hat': s_hat, 'g3': g3c, 'S_census_inj': cen,
                'odd_excess_at1': O[-1] + cen,
                'M_res': offline[dk][f'dose{DOSES[-1]}'][
                    'M_res_removal'][g],
                'M_sig_rem': offline[dk]['M_sig_removal'][g],
                'dev_at1': rem[-1] - (-cen)}
            log(f'{dk} {g}: E={["%+.3f" % v for v in E]} '
                f'e2={e2c:+.3f} R2={r2c:.3f} '
                f'S_hat={s_hat:+.3f} vs S={cen:+.3f} '
                f'M_res={decomp[dk][g]["M_res"]:+.3f} '
                f'dev={decomp[dk][g]["dev_at1"]:+.3f}')

    # ---- raw2 save (offline decomposition before gates)
    json.dump({'meta': {'phase': SEED}, 'offline': offline,
               'decomp': decomp},
              open(os.path.join(RES, 'report_decomp.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('decomp saved')

    # ---- gates
    g_anchor = bool(dev < 1e-9)
    vg = decomp['Vpr3']
    g_even = bool(all(vg[g]['e2'] < 0 and vg[g]['R2'] > 0.85
                      for g in ('乐器', '服装')))
    g_res = bool(all(vg[g]['M_res'] < 0 and
                     abs(vg[g]['M_res']) >=
                     0.5 * abs(vg[g]['dev_at1'])
                     for g in ('乐器', '服装')))
    gates = {'G_ANCHOR': g_anchor, 'G_EVEN': g_even, 'G_RES': g_res}
    if g_even and g_res:
        verdict = 'COLLATERAL_EVEN_RESIDUAL_CARRIED'
    elif g_even:
        verdict = 'COLLATERAL_EVEN_COMPONENT_ONLY'
    elif g_res:
        verdict = 'COLLATERAL_RESIDUAL_CARRIED_ONLY'
    else:
        verdict = 'COLLATERAL_MECHANISM_OPEN'
    log(f'gates: {gates} -> {verdict}')

    out = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
           'results': results, 'decomp': decomp,
           'offline': offline, 'elapsed': time.time() - t0}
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
