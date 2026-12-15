#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4216 DR_PROJ_SWAP — state-side projection decomposition of the
selectivity swap. Zero GPU; frozen states only.

Exact identity:  Delta-r = s_a*Delta-h + (s_a-s_b)*h_base
  direct term = s_a*Delta_h   (Delta-h direction, dose-scaled)
  radial term = (s_a-s_b)*h_base   (pure norm change via h_base projection)
cand logit_j = Delta-r . (gamma*W_j);  maxother = max over 6 other rows.

H-A  swap located in Delta-r other-row projections (state side).
H-A2 radial/direct contribution split (registry).
H-C  glm full-vocab maxother vs cand maxother (non-cand interference scope).
H-D  Spearman(gold delta-logit, delta|norm|) — norm shrink <-> gold
     relative boost, cross-arm (queue item 2).
Verdicts: STATE_SIDE_PROJECTION_SWAP / PARTIAL_STATE_SIDE /
          PROJ_DECOMP_CONTRADICTION / ANCHOR_FAIL.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4216_dr_proj_swap')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_QWEN = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
MODEL_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
EPS_Q = 1e-06
EPS_G = 1.5625e-07
GATE_D = 0.6485
TOL_R3 = 6e-4
TOL_BF16_MED, TOL_BF16_MAX = 0.02, 0.31
SMOKE = '--smoke' in sys.argv


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    tag = 'smoke_log.txt' if SMOKE else 'run_log.txt'
    with open(os.path.join(OUT, tag), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_entities():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    return e2g, e2c, es


def selftest():
    rng = np.random.default_rng(4216)
    hb = rng.standard_normal((4, 32))
    dh = rng.standard_normal((4, 32))
    ha = hb + dh
    ra = np.linalg.norm(ha, axis=1, keepdims=True)
    rb = np.linalg.norm(hb, axis=1, keepdims=True)
    dr = ha / ra - hb / rb
    direct = dh / ra
    radial = (1 / ra - 1 / rb) * hb
    assert np.abs(dr - direct - radial).max() < 1e-12, 'a4 identity'
    print('SELFTEST PASS (G-A4 identity)')


def analyze():
    from safetensors.torch import safe_open

    def load_two(model_dir):
        idx = json.load(open(os.path.join(model_dir,
                                          'model.safetensors.index.json'),
                             encoding='utf-8'))['weight_map']
        with safe_open(os.path.join(model_dir, idx['lm_head.weight']),
                       framework='pt') as f:
            Wg = f.get_tensor('lm_head.weight').float().numpy().astype(
                np.float64)
            gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
                np.float64)
        return Wg, gamma

    e2g, _, es = load_entities()
    n = len(es)
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    m20_all = json.loads(open(MAT20, encoding='utf-8').read())
    es_all = sorted({p['e'] for p in m20_all['pairs']})
    row_ix = np.array([es_all.index(e) for e in es])
    rep = {'phase': 4216, 'smoke': SMOKE, 'n_ent': n}
    anchors = {}
    log(f'analyze start n={n} smoke={SMOKE}')

    def proj_table(z_or_hq, get_h, Wrows, gamma, eps, hb=None):
        """Δr, direct, radial projections onto 7 cand effective rows.
        get_h(key) -> (n,W) states already row-mapped."""
        if hb is None:
            hb = get_h('base')
        rms_b = np.sqrt((hb ** 2).mean(-1, keepdims=True) + eps)
        s_b = 1 / rms_b
        out = {}
        arms = [('same', DOSES), ('rand', RAND_DOSES)]
        for arm, doses in arms:
            for d in doses:
                key = f'{arm}_{d}'
                try:
                    ha = get_h(key)
                except KeyError:
                    continue
                ra = np.sqrt((ha ** 2).mean(-1, keepdims=True) + eps)
                s_a = 1 / ra
                dh = ha - hb
                dr = ha / ra - hb / rms_b
                direct = s_a * dh
                radial = (s_a - s_b) * hb
                pr = dr @ Wrows.T
                pd_ = direct @ Wrows.T
                prd = radial @ Wrows.T
                om = np.ones((n, 7), bool)
                om[np.arange(n), gold_j] = False
                out[key] = {
                    'dr_other': pr[om].reshape(n, 6),
                    'direct_other': pd_[om].reshape(n, 6),
                    'radial_other': prd[om].reshape(n, 6),
                    'dr_gold': pr[np.arange(n), gold_j],
                    'dr_norm': np.linalg.norm(dr, axis=1),
                    's_a': s_a[:, 0], 's_b': s_b[:, 0],
                }
        return out

    def other_stats(tab, key):
        po = tab[key]['dr_other']
        return {'med': float(np.median(po)), 'max6_med':
                float(np.median(po.max(1))),
                'std6_med': float(np.median(po.std(1))),
                'posfrac': float((po > 0).mean())}

    # ---------------- qwen ----------------
    hq = np.load(os.path.join(RES, 'p4212_cand_geom_mock', 'h39_states.npz'))
    Wq, gq = load_two(MODEL_QWEN)
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(MODEL_QWEN, local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(g, add_special_tokens=False)[0]
                   for g in PARENTS])
    Wr_q = gq[None, :] * Wq[cq]

    h39b_q = hq['h39_base'][row_ix].astype(np.float64)
    tab_q = proj_table(hq, lambda k: hq[f'h39_{k}'][row_ix].astype(
        np.float64), Wr_q, gq, EPS_Q, hb=h39b_q)

    # G-A3 state self-consistency (bf16 vs captured GPU logits)
    rms = np.sqrt((h39b_q ** 2).mean(-1, keepdims=True) + EPS_Q)
    lg_re = (h39b_q / rms) * gq[None, :] @ Wq[cq].T
    dl = np.abs(lg_re - hq['lg_true_base'][row_ix])
    g_a3 = (float(np.median(dl)) <= TOL_BF16_MED and
            float(dl.max()) <= TOL_BF16_MAX)
    anchors['g_a3'] = {'pass': bool(g_a3), 'med': float(np.median(dl)),
                       'max': float(dl.max())}
    log(f'G-A3 qwen state self-consistency pass={g_a3}')

    # G-A1: projection max6 med vs P4212 frozen maxother_med (round3)
    r4212 = json.load(open(os.path.join(RES, 'p4212_cand_geom_mock',
                                        'report_main.json'),
                           encoding='utf-8'))
    if SMOKE:
        anchors['g_a1'] = 'skipped_smoke'
        log('G-A1 skipped in smoke (subset med vs frozen 36-ent med)')
    else:
        g_a1 = True
        for arm, d in (('same', '2.0'), ('rand', '2.0')):
            ref = r4212['qwen_true_vs_m1']['true'][f'{arm}@2']['maxother_med']
            mine = other_stats(tab_q, f'{arm}_{d}')['max6_med']
            g_a1 &= abs(mine - ref) <= TOL_R3
            log(f'G-A1 qwen {arm}@2.0 proj max6 med={mine:+.4f} vs frozen '
                f'{ref:+.3f} diff={abs(mine - ref):.5f}')
        anchors['g_a1'] = bool(g_a1)
        log(f'G-A1 qwen projection-implementation anchor pass={g_a1}')

    # G-B1: swap located in Delta-r other projections
    g_b1 = {}
    for mname, tab in (('qwen', tab_q),):
        for d in ('1.0', '2.0'):
            sm = tab[f'same_{d}']['dr_other'].max(1)
            rd_ = tab[f'rand_{d}']['dr_other'].max(1)
            diff = sm - rd_
            w = stats.wilcoxon(diff)
            g_b1[f'{mname}@{d}'] = {
                'med_diff': float(np.median(diff)), 'p': float(w.pvalue),
                'pass_qwen': bool(np.median(diff) <= -GATE_D and
                                  w.pvalue < 0.001)}
    # glm side below; combine verdict after.
    log('G-B1 qwen: ' + json.dumps(
        {k: {'med': round(v['med_diff'], 4), 'p': round(v['p'], 5),
             'pass': v['pass_qwen']} for k, v in g_b1.items()
         if 'pass_qwen' in v}))

    # H-A2 radial/direct split of the same-rand swap difference
    ha2 = {}
    for d in ('1.0', '2.0'):
        dd_sm = (tab_q[f'same_{d}']['dr_other'] -
                 tab_q[f'rand_{d}']['dr_other'])
        dir_sm = (tab_q[f'same_{d}']['direct_other'] -
                  tab_q[f'rand_{d}']['direct_other'])
        rad_sm = (tab_q[f'same_{d}']['radial_other'] -
                  tab_q[f'rand_{d}']['radial_other'])
        # identity check per entity
        ident = np.abs(dd_sm - dir_sm - rad_sm).max()
        tot = np.abs(dir_sm).sum() + np.abs(rad_sm).sum()
        ha2[f'@{d}'] = {
            'identity_maxdev': float(ident),
            'direct_med': float(np.median(dir_sm)),
            'radial_med': float(np.median(rad_sm)),
            'radial_share_abs': float(np.abs(rad_sm).sum() / tot),
            'same_radial_med': float(np.median(
                tab_q[f'same_{d}']['radial_other'])),
            'rand_radial_med': float(np.median(
                tab_q[f'rand_{d}']['radial_other'])),
        }
        log(f"H-A2 @{d}: identity dev={ident:.2e} direct med="
            f"{ha2[f'@{d}']['direct_med']:+.4f} radial med="
            f"{ha2[f'@{d}']['radial_med']:+.4f} radial_share="
            f"{ha2[f'@{d}']['radial_share_abs']:.3f}")

    # H-D: Spearman(gold delta-logit, delta|norm|) — qwen
    hd = {}
    gcol = gold_j
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            key = f'{arm}_{d}'
            if key not in tab_q:
                continue
            lg = hq[f'lg_true_{arm}_{d}'][row_ix] - \
                hq['lg_true_base'][row_ix]
            gold_dlg = lg[np.arange(n), gcol].astype(np.float64)
            nb = np.linalg.norm(h39b_q, axis=1)
            na = np.linalg.norm(hq[f'h39_{key}'][row_ix].astype(
                np.float64), axis=1)
            dn = na - nb
            w = stats.spearmanr(gold_dlg, dn)
            hd[key] = {'rho': float(w.statistic), 'p': float(w.pvalue),
                       'gold_med': float(np.median(gold_dlg)),
                       'dnorm_med': float(np.median(dn))}
    log('H-D qwen: ' + json.dumps(
        {k: {'rho': round(v['rho'], 3), 'p': round(v['p'], 4)}
         for k, v in hd.items()}))
    if SMOKE:
        g_d1 = True
        anchors['g_d1'] = 'skipped_smoke'
        log('G-D1 skipped in smoke (n=12 stats)')
    else:
        g_d1 = (hd['same_0.125']['rho'] <= -0.3 and
                hd['same_0.125']['p'] < 0.01 and
                hd['rand_0.5']['rho'] <= -0.3 and
                hd['rand_0.5']['p'] < 0.01)
        anchors['g_d1'] = bool(g_d1)
        log(f'G-D1 norm-shrink <-> gold-boost association pass={g_d1}')

    # ---------------- glm ----------------
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose', 'goldrow_data.npz'))
    Wg, gg = load_two(MODEL_GLM)
    tg = AutoTokenizer.from_pretrained(MODEL_GLM, local_files_only=True,
                                       trust_remote_code=True)
    cg = np.array([tg.encode(g, add_special_tokens=False)[0]
                   for g in PARENTS])
    Wrg = gg[None, :] * Wg[cg]
    h39b_g = z['h39_base'][row_ix].astype(np.float64)
    tab_g = proj_table(z, lambda k: z[f'h39_{k}'][row_ix].astype(
        np.float64), Wrg, gg, EPS_G, hb=h39b_g)

    # G-A2: glm projection vs P4205 E4 maxother_med
    r4205 = json.load(open(os.path.join(RES, 'p4205_align_split',
                                        'report_main.json'),
                           encoding='utf-8'))
    if SMOKE:
        anchors['g_a2'] = 'skipped_smoke'
        log('G-A2 skipped in smoke (subset med vs frozen 36-ent med)')
    else:
        g_a2 = True
        for arm, d in (('same', '2.0'), ('rand', '2.0')):
            ref = r4205['E4_selectivity']['curve'][arm][d]['maxother_med']
            mine = other_stats(tab_g, f'{arm}_{d}')['max6_med']
            # v1.1: P4182 lg is float16-stored (quantum ~0.016 at |lg|~20)
            # + state-recompute bf16 noise -> bf16 med tolerance
            g_a2 &= abs(mine - ref) <= TOL_BF16_MED
            log(f'G-A2 glm {arm}@2.0 proj max6 med={mine:+.4f} vs frozen '
                f'{ref:+.3f} diff={abs(mine - ref):.5f}')
        anchors['g_a2'] = bool(g_a2)
        log(f'G-A2 glm projection-implementation anchor pass={g_a2}')

    for d in ('1.0', '2.0'):
        sm = tab_g[f'same_{d}']['dr_other'].max(1)
        rd_ = tab_g[f'rand_{d}']['dr_other'].max(1)
        diff = sm - rd_
        w = stats.wilcoxon(diff)
        g_b1[f'glm@{d}'] = {
            'med_diff': float(np.median(diff)), 'p': float(w.pvalue),
            'pass_glm': bool(np.median(diff) >= GATE_D and
                             w.pvalue < 0.001)}
    log('G-B1 glm: ' + json.dumps(
        {k: {'med': round(v['med_diff'], 4), 'p': round(v['p'], 5)}
         for k, v in g_b1.items() if k.startswith('glm')}))

    # H-A2 glm
    ha2g = {}
    for d in ('2.0',):
        dd_sm = tab_g[f'same_{d}']['dr_other'] - tab_g[f'rand_{d}']['dr_other']
        dir_sm = (tab_g[f'same_{d}']['direct_other'] -
                  tab_g[f'rand_{d}']['direct_other'])
        rad_sm = (tab_g[f'same_{d}']['radial_other'] -
                  tab_g[f'rand_{d}']['radial_other'])
        tot = np.abs(dir_sm).sum() + np.abs(rad_sm).sum()
        ha2g[f'@{d}'] = {
            'identity_maxdev': float(np.abs(dd_sm - dir_sm - rad_sm).max()),
            'direct_med': float(np.median(dir_sm)),
            'radial_med': float(np.median(rad_sm)),
            'radial_share_abs': float(np.abs(rad_sm).sum() / tot)}

    # H-C: glm full-vocab maxother vs cand maxother
    hc = {}
    if not SMOKE:
        lgb_full = z['logits_base'].astype(np.float64)
        gcol_full = np.array([cg[gold_j[i]] for i in range(n)])
        for arm, d in (('same', '2.0'), ('rand', '2.0')):
            dl_full = z[f'lg_{arm}_{d}'][row_ix].astype(np.float64) - lgb_full
            omv = np.ones((n, dl_full.shape[1]), bool)
            omv[np.arange(n), gcol_full] = False
            omv[:, cg] = False
            k_out = int(omv.sum(1)[0])
            mv_full = dl_full[omv].reshape(n, k_out).max(1)
            dl_c = dl_full[:, cg]
            omc = np.ones((n, 7), bool)
            omc[np.arange(n), gold_j] = False
            mv_cand = dl_c[omc].reshape(n, 6).max(1)
            rho = float(stats.spearmanr(mv_full, mv_cand).statistic)
            dl_m = dl_full.copy()
            dl_m[np.arange(n), gcol_full] = -1e9
            am = dl_m.argmax(1)
            incand = float(np.isin(am, cg).mean())
            hc[f'{arm}_{d}'] = {'full_maxother_med':
                                float(np.median(mv_full)),
                                'cand_maxother_med':
                                float(np.median(mv_cand)),
                                'spearman': rho, 'argmax_incand_frac':
                                incand, 'full_posfrac':
                                float((mv_full > 0).mean())}
            log(f'H-C glm {arm}@{d}: full med={np.median(mv_full):+.3f} '
                f'cand med={np.median(mv_cand):+.3f} rho={rho:.3f} '
                f'argmax-in-cand={incand:.3f}')
        g_c1 = all(hc[k]['spearman'] < 0.5 and
                   hc[k]['argmax_incand_frac'] < 0.1 for k in hc)
    else:
        g_c1 = True
        hc = 'skipped_smoke'
    anchors['g_c1'] = bool(g_c1)
    log(f'G-C1 full-vocab decoupling pass={g_c1}')

    # ---------------- verdict ----------------
    # v1.1: PREREG primary criterion = @2.0 only; @1.0 is registry.
    q_ok = g_b1['qwen@2.0']['pass_qwen']
    g_ok = g_b1['glm@2.0']['pass_glm']
    def _anchor_ok(a):
        if a == 'skipped_smoke':
            return True
        if isinstance(a, bool):
            return a
        return bool(a.get('pass', True))

    if not all(_anchor_ok(a) for a in anchors.values()):
        verdict = 'ANCHOR_FAIL'
    elif q_ok and g_ok:
        verdict = 'STATE_SIDE_PROJECTION_SWAP'
    elif q_ok or g_ok:
        verdict = 'PARTIAL_STATE_SIDE'
    else:
        verdict = 'PROJ_DECOMP_CONTRADICTION'
    log(f'VERDICT: {verdict}')

    rep.update({
        'verdict': verdict, 'anchors': anchors,
        'h_a_qwen_curves': {k: other_stats(tab_q, k) for k in tab_q},
        'h_a_glm_curves': {k: other_stats(tab_g, k) for k in tab_g},
        'g_b1': {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                     for kk, vv in v.items()} for k, v in g_b1.items()},
        'h_a2_qwen': {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                          for kk, vv in v.items()} for k, v in ha2.items()},
        'h_a2_glm': {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                         for kk, vv in v.items()} for k, v in ha2g.items()},
        'h_d': {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                    for kk, vv in v.items()} for k, v in hd.items()},
        'h_c_glm': hc, 'gate_d': GATE_D,
    })
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        np.savez_compressed(
            os.path.join(OUT, 'dr_proj.npz'),
            qwen_dr_other_same_2=tab_q['same_2.0']['dr_other'],
            qwen_dr_other_rand_2=tab_q['rand_2.0']['dr_other'],
            qwen_direct_other_same_2=tab_q['same_2.0']['direct_other'],
            qwen_radial_other_same_2=tab_q['same_2.0']['radial_other'],
            qwen_dr_gold_same_2=tab_q['same_2.0']['dr_gold'],
            glm_dr_other_same_2=tab_g['same_2.0']['dr_other'],
            glm_dr_other_rand_2=tab_g['rand_2.0']['dr_other'])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if '--selftest' in sys.argv:
        selftest()
        sys.exit(0)
    t0 = time.time()
    analyze()
    log(f'analyze elapsed {time.time() - t0:.1f}s')
