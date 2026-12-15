#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4210 SWAP_LOCUS — locate the cross-model selectivity swap (P4208) at
state level vs readout level. Zero GPU: pure offline recomputation of frozen
P4205/P4199/P4206/P4208 artifacts.

Verdicts: READOUT_SIDE_MODEL_SPECIFIC / STATE_LEVEL_SWAPPED / MIXED_LOCUS /
ANCHOR_FAIL.
"""
import hashlib
import json
import os
import time

import numpy as np
from safetensors.torch import safe_open
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4210_swap_locus')
MODEL_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
MODEL_QWEN = os.path.join(ROOT, 'models', 'hf', 'qwen3-14b')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
COMMON_DOSES = ['0.5', '1.0', '2.0']
EPS = 1.5625e-07
TOL = 5e-5  # v1.1: frozen reports round medians to 4 decimals
SMOKE = '--smoke' in os.sys.argv


def log(msg):
    print(msg, flush=True)
    tag = 'smoke_log.txt' if SMOKE else 'run_log.txt'
    with open(os.path.join(OUT, tag), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_shard(model_dir, key):
    idx = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.exists(idx):
        m = json.load(open(idx, encoding='utf-8'))['weight_map']
        return os.path.join(model_dir, m[key])
    raise FileNotFoundError(key)


def cand_cos_matrix(model_dir, cand_ids):
    """7x7 cosine matrix of cand rows of lm_head (diagnostic E6)."""
    shard = find_shard(model_dir, 'lm_head.weight')
    with safe_open(shard, framework='pt') as f:
        W = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
    Wc = W[cand_ids]
    Wc = Wc / (np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12)
    return Wc @ Wc.T


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rep = {'phase': 4210, 'smoke': SMOKE, 'n_ent': 36, 'elapsed_s': None}
    log(f'--- P4210 SWAP_LOCUS start smoke={SMOKE} ---')

    # ---- load frozen artifacts -------------------------------------------
    g = np.load(os.path.join(RES, 'p4205_align_split', 'align_curves.npz'))
    qs = np.load(os.path.join(RES, 'p4199_qwen_align_profile',
                              'signed_cos_qwen.npz'))
    qr = np.load(os.path.join(RES, 'p4206_qwen_generic_absorb',
                              'rand_signed_cos.npz'))
    lg = np.load(os.path.join(RES, 'p4208_qwen_selectivity', 'lg_cand.npz'))
    r4205 = json.load(open(os.path.join(RES, 'p4205_align_split',
                                        'report_main.json'), encoding='utf-8'))
    r4199 = json.load(open(os.path.join(RES, 'p4199_qwen_align_profile',
                                        'report_main.json'), encoding='utf-8'))
    r4206 = json.load(open(os.path.join(RES, 'p4206_qwen_generic_absorb',
                                        'report_main.json'), encoding='utf-8'))
    r4208 = json.load(open(os.path.join(RES, 'p4208_qwen_selectivity',
                                        'report_main.json'), encoding='utf-8'))

    gld = {str(d): i for i, d in enumerate(g['doses'])}
    glr = {str(d): i for i, d in enumerate(g['rand_doses'])}
    L39 = int(np.where(qs['layers'] == 39)[0][0])
    li_s = {str(d): i for i, d in enumerate(qs['doses'])}
    li_r = {str(d): i for i, d in enumerate(qr['doses'])}
    gold_j = lg['gold_rows'] % 7                    # (36,) family index
    cand_ids = lg['cand_ids']
    gi = np.arange(36)
    oth_mask = np.ones((36, 7), bool)
    oth_mask[gi, gold_j] = False

    anchors, ok = {}, True

    # ---- G-A1a: qwen same L39 med vs P4199 report ------------------------
    a1 = {}
    for d in ('1.0', '2.0'):
        live = float(np.median(qs['signed_cos'][L39, li_s[d]]))
        frz = r4199['signed_med']['39'][d]
        a1[f'same@{d}'] = {'live': round(live, 6), 'frozen': frz}
        ok &= abs(live - frz) <= TOL
    # ---- G-A1b: qwen rand L39 med vs P4206 report ------------------------
    for d in ('0.5', '1.0', '2.0'):
        live = float(np.median(qr['signed_cos'][L39, li_r[d]]))
        frz = r4206['signed_med']['39'][d]
        a1[f'rand@{d}'] = {'live': round(live, 6), 'frozen': frz}
        ok &= abs(live - frz) <= TOL
    # ---- G-A1c: glm L39 med vs P4205 report ------------------------------
    r39 = g['same_signed'][gld['1.0']] if '1.0' in gld else None
    for d in ('1.0', '2.0'):
        live = float(np.median(g['same_signed'][gld[d]]))
        frz = r4205['E2_split'][d]['same']
        a1[f'glm_same@{d}'] = {'live': round(live, 6), 'frozen': frz}
        ok &= abs(live - frz) <= TOL
    for d in ('1.0', '2.0'):
        live = float(np.median(g['rand_signed'][glr[d]]))
        frz = r4205['E2_split'][d]['rand']
        a1[f'glm_rand@{d}'] = {'live': round(live, 6), 'frozen': frz}
        ok &= abs(live - frz) <= TOL
    # ---- G-A1d: qwen behavior recompute vs P4208 margins -----------------
    lgb = lg['base']

    def margins(key):
        dl = lg[key].astype(np.float64) - lgb.astype(np.float64)
        gold = dl[gi, gold_j]
        maxoth = dl[oth_mask].reshape(36, 6).max(1)
        return {'gold_med': round(float(np.median(gold)), 3),
                'maxother_med': round(float(np.median(maxoth)), 3)}

    checks = [('same_1.0', 'same', '1.0'), ('same_2.0', 'same', '2.0'),
              ('rand_1.0', 'rand', '1.0'), ('rand_2.0', 'rand', '2.0')]
    for key, arm, d in checks:
        m = margins(key)
        frz = r4208['margin_curves'][arm][d]
        good = (abs(m['gold_med'] - frz['gold_med']) <= TOL and
                abs(m['maxother_med'] - frz['maxother_med']) <= TOL)
        a1[f'behav_{key}'] = {'live': m, 'frozen': [frz['gold_med'],
                                                    frz['maxother_med']],
                              'pass': good}
        ok &= good
    mb = margins('base')
    good_b = abs(mb['gold_med'] - 0.0) <= TOL
    a1['behav_base'] = {'live': mb, 'pass': good_b}
    ok &= good_b
    anchors['g_a1'] = {'detail': a1, 'pass': bool(ok)}
    log(f'G-A1 anchors pass={ok}')
    if not ok:
        rep['verdict'] = 'ANCHOR_FAIL'
        rep['anchors'] = anchors
        json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                            encoding='utf-8'), indent=1)
        log('ANCHOR FAIL — abort')
        return

    # ---- v1.2: recompute glm L34-38 state signed cos from P4182 frozen ----
    from transformers import AutoTokenizer

    z4182 = np.load(os.path.join(RES, 'p4182_r5a_gain_dose',
                                 'goldrow_data.npz'))
    m20 = json.load(open(os.path.join(RES, 'p4020_cone_src',
                                      'materials.json'), encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    gj = np.array([PARENTS.index(e2g[e]) for e in es])
    tok = AutoTokenizer.from_pretrained(MODEL_GLM, local_files_only=True,
                                        trust_remote_code=True)
    cand_t = [tok.encode(gname, add_special_tokens=False)[0]
              for gname in PARENTS]
    gold_tok = np.array(cand_t)[gj]
    shard = find_shard(MODEL_GLM, 'lm_head.weight')
    with safe_open(shard, framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        gamma_g = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    wu_g = (Wg[gold_tok] /
            (np.linalg.norm(Wg[gold_tok], axis=1, keepdims=True) + 1e-12))

    def rmsn_g(h):
        return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS) * gamma_g

    glm_layer_sc = {}
    for layer in range(34, 40):
        hb = rmsn_g(z4182[f'h{layer}_base'].astype(np.float64))
        same_sc, rand_sc = {}, {}
        for d in ('0.125', '0.25', '0.5', '1.0', '2.0', '4.0'):
            dn = rmsn_g(z4182[f'h{layer}_same_{d}'].astype(np.float64)) - hb
            same_sc[d] = (dn * wu_g).sum(-1) / (np.linalg.norm(dn, axis=1)
                                                + 1e-12)
        for d in ('0.5', '1.0', '2.0'):
            dn = rmsn_g(z4182[f'h{layer}_rand_{d}'].astype(np.float64)) - hb
            rand_sc[d] = (dn * wu_g).sum(-1) / (np.linalg.norm(dn, axis=1)
                                                + 1e-12)
        glm_layer_sc[layer] = {'same': same_sc, 'rand': rand_sc}

    # G-A1e: recomputed L39 must match P4205 align_curves bitwise (TOL)
    ok_e = True
    for d in ('0.5', '1.0', '2.0'):
        d_a = float(np.max(np.abs(glm_layer_sc[39]['same'][d] -
                                  g['same_signed'][gld[d]])))
        d_r = float(np.max(np.abs(glm_layer_sc[39]['rand'][d] -
                                  g['rand_signed'][glr[d]])))
        anchors.setdefault('g_a1e', {})[f'L39@{d}'] = {
            'maxdiff_same': round(d_a, 7), 'maxdiff_rand': round(d_r, 7)}
        ok_e &= (d_a <= TOL and d_r <= TOL)
    anchors['g_a1e']['pass'] = bool(ok_e)
    log(f'G-A1e glm recompute anchor pass={ok_e} '
        f'{json.dumps(anchors["g_a1e"])}')
    if not ok_e:
        rep['verdict'] = 'ANCHOR_FAIL'
        rep['anchors'] = anchors
        json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                            encoding='utf-8'), indent=1)
        log('ANCHOR FAIL (G-A1e) — abort')
        return

    # ---- G-B1: state-level separation ------------------------------------
    def sep(same_arr, rand_arr, sid, rid):
        """per-entity paired separation at one (layer, dose)."""
        dsc = same_arr - rand_arr
        mr = float(np.median(np.abs(rand_arr)))
        med_d = float(np.median(dsc))
        r = abs(med_d) / max(mr, 1e-12)
        frac = float(np.mean(np.abs(dsc) > 0.5 * np.abs(rand_arr)))
        if np.allclose(dsc, 0):
            w_p = 1.0
        else:
            try:
                w_p = float(stats.wilcoxon(dsc, alternative='two-sided',
                                           zero_method='wilcox').pvalue)
            except ValueError:
                w_p = 1.0
        return {'med_dsc': round(med_d, 6), 'med_abs_rand': round(mr, 6),
                'ratio': round(r, 4), 'frac_gt_half': round(frac, 3),
                'wilcoxon_p': round(w_p, 5)}, dsc

    sep_tab = {}
    dsc_store = {}
    # glm L34-39 (v1.2 symmetric recompute from P4182 frozen states)
    for layer in range(34, 40):
        for d in COMMON_DOSES:
            key = f'glm_L{layer}@{d}'
            s, dsc = sep(glm_layer_sc[layer]['same'][d],
                         glm_layer_sc[layer]['rand'][d], 0, 0)
            sep_tab[key] = s
            dsc_store[key] = dsc
    # qwen L34-39
    for li, layer in enumerate(qs['layers']):
        for d in COMMON_DOSES:
            key = f'qwen_L{layer}@{d}'
            s, dsc = sep(qs['signed_cos'][li, li_s[d]],
                         qr['signed_cos'][li, li_r[d]], li_s[d], li_r[d])
            sep_tab[key] = s
            dsc_store[key] = dsc

    q39_1 = sep_tab['qwen_L39@1.0']
    q39_2 = sep_tab['qwen_L39@2.0']
    g39_1 = sep_tab['glm_L39@1.0']
    g39_2 = sep_tab['glm_L39@2.0']

    def band_ratio(model):
        vals = [sep_tab[f'{model}_L{l}@{d}']['ratio']
                for l in (35, 36, 37, 38) for d in COMMON_DOSES]
        return float(np.median(vals))

    r_glm_mid = band_ratio('glm')
    r_qwen_mid = band_ratio('qwen')
    q39_indiff = (q39_1['ratio'] < 0.5 and q39_2['ratio'] < 0.5 and
                  q39_1['wilcoxon_p'] >= 0.01 and q39_2['wilcoxon_p'] >= 0.01)
    q39_swap = ((q39_1['ratio'] >= 0.5 or q39_2['ratio'] >= 0.5) and
                min(q39_1['wilcoxon_p'], q39_2['wilcoxon_p']) < 0.01)
    if q39_swap:
        verdict = 'STATE_LEVEL_SWAPPED'
    elif q39_indiff:
        if r_glm_mid >= 0.5 and r_qwen_mid >= 0.5:
            verdict = 'READOUT_SIDE_MODEL_SPECIFIC'   # midband split symmetric
        elif r_qwen_mid >= 0.5 and r_glm_mid < 0.5:
            verdict = 'STATE_LEVEL_SWAPPED_MIDBAND'
        elif r_glm_mid < 0.5 and r_qwen_mid < 0.5:
            verdict = 'READOUT_SIDE_MODEL_SPECIFIC'
        else:
            verdict = 'MIXED_LOCUS'
    else:
        verdict = 'MIXED_LOCUS'
    log(f'G-B1 L39: qwen@1.0 {q39_1} | qwen@2.0 {q39_2}')
    log(f'G-B1 L39: glm@1.0 {g39_1} | glm@2.0 {g39_2}')
    log(f'midband ratio glm={r_glm_mid:.4f} qwen={r_qwen_mid:.4f} '
        f'-> verdict {verdict}')

    # ---- G-C1: profile symmetry (registry) -------------------------------
    c1 = {}
    for d in ('1.0', '2.0'):
        qs_prof = [float(np.median(qs['signed_cos'][li, li_s[d]]))
                   for li in range(6)]
        qr_prof = [float(np.median(qr['signed_cos'][li, li_r[d]]))
                   for li in range(6)]
        rho = float(stats.spearmanr(qs_prof, qr_prof).statistic)
        c1[f'qwen_same_vs_rand_L34-39@{d}'] = round(rho, 4)
    # glm vs qwen L39 dose profile (common doses)
    glm_prof = [float(np.median(g['same_signed'][gld[d]]))
                for d in COMMON_DOSES]
    qwen_prof = [float(np.median(qs['signed_cos'][L39, li_s[d]]))
                 for d in COMMON_DOSES]
    c1['glm_vs_qwen_L39_same_doseprofile'] = round(
        float(stats.spearmanr(glm_prof, qwen_prof).statistic), 4)
    log(f'G-C1 profile symmetry: {c1}')

    # ---- E6: cand row geometry diagnostic --------------------------------
    e6 = {}
    try:
        cg = cand_cos_matrix(MODEL_GLM, cand_ids.tolist())
        cq = cand_cos_matrix(MODEL_QWEN, cand_ids.tolist())
        iu = np.triu_indices(7, 1)
        e6 = {'glm_offdiag_med': round(float(np.median(cg[iu])), 4),
              'qwen_offdiag_med': round(float(np.median(cq[iu])), 4),
              'glm_matrix': np.round(cg, 3).tolist(),
              'qwen_matrix': np.round(cq, 3).tolist()}
    except Exception as e:  # noqa: BLE001
        e6 = {'error': str(e)}
    e6_s = json.dumps({k: v for k, v in e6.items() if "matrix" not in k})
    log(f'E6 cand geometry: {e6_s}')

    # ---- save ------------------------------------------------------------
    np.savez_compressed(os.path.join(OUT, 'swap_locus.npz'),
                        dsc_glm=np.stack([dsc_store[f'glm_L39@{d}']
                                          for d in COMMON_DOSES]),
                        dsc_qwen=np.stack(
                            [dsc_store[f'qwen_L39@{d}']
                             for d in COMMON_DOSES]),
                        dsc_qwen_all_layers=np.stack(
                            [dsc_store[f'qwen_L{l}@{d}']
                             for l in qs['layers'] for d in COMMON_DOSES]),
                        layers=qs['layers'], common_doses=COMMON_DOSES)
    rep.update({'verdict': verdict, 'anchors': anchors,
                'separation_table': sep_tab,
                'g_b1': {'q39_swap': q39_swap, 'q39_indifferent': q39_indiff,
                         'midband_ratio_glm': round(r_glm_mid, 4),
                         'midband_ratio_qwen': round(r_qwen_mid, 4)},
                'g_c1_profile_symmetry': c1, 'e6_cand_geometry': e6,
                'elapsed_s': round(time.time() - t0, 1)})
    json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                        encoding='utf-8'), indent=1)
    log(f'VERDICT: {verdict} elapsed={rep["elapsed_s"]}s')


if __name__ == '__main__':
    main()
