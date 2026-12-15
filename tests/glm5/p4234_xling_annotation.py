#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4234 MATE_XLING_ENTITY_ANNOTATION — zero-GPU per-entity annotation of the
bimodal cross-lingual other-profile heterogeneity found in P4227 (glm 25/36
positive). Features: class g/subcat c, surface lengths, op geometry.
"""
import importlib.util
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BASE = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4227_mate_xling')
MAT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4020_cone_src',
                   'materials.json')
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4234_xling_annotation')
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

spec = importlib.util.spec_from_file_location(
    'p2', os.path.join(HERE, 'p4222_complement_intervention.py'))
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)
spec7 = importlib.util.spec_from_file_location(
    'p7', os.path.join(HERE, 'p4227_mate_xling.py'))
p7 = importlib.util.module_from_spec(spec7)
spec7.loader.exec_module(p7)

LOGF = os.path.join(OUT, 'run_log.txt')


def log(msg):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def load_two(md):
    return p2.load_two(md)


def build_U(mkey):
    cfg = p7.MODELS[mkey]
    W, g = load_two(cfg['dir'])
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(cfg['dir'], local_files_only=True,
                                       trust_remote_code=True)
    cand_ids = np.array([tq.encode(x, add_special_tokens=False)[0]
                         for x in p7.PARENTS])
    return g[None, :] * W[cand_ids]


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    z = np.load(os.path.join(BASE, 'glm_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(BASE, 'glm_vectors.npz'))
    es = [str(x) for x in z['es']]
    gold_j = vz['gold_j'].astype(int)
    n = len(es)
    U = build_U('glm')
    coords, sub = p2.build_decomp(U)
    op_en = vz['op_en'].astype(np.float64)
    op_zh = vz['op_zh'].astype(np.float64)
    c_en = np.array([coords(vi) for vi in op_en])
    c_zh = np.array([coords(vi) for vi in op_zh])
    om = np.ones((n, 7), bool)
    om[np.arange(n), gold_j] = False
    prof_en = c_en[om].reshape(n, 6)
    prof_zh = c_zh[om].reshape(n, 6)
    cos_arr = np.array([float(prof_en[i] @ prof_zh[i] /
                              (np.linalg.norm(prof_en[i]) *
                               np.linalg.norm(prof_zh[i])))
                        for i in range(n)])
    frozen = json.load(open(os.path.join(BASE, 'report_main_glm.json'),
                            encoding='utf-8'))['descriptive']['other_cos_arr']
    d1 = float(np.abs(cos_arr - np.array(frozen)).max())
    res['s1_cos_dev'] = d1
    assert d1 < 1e-12, 's1'
    frac_en = np.linalg.norm(prof_en, axis=1) / np.linalg.norm(op_en, axis=1)
    frac_zh = np.linalg.norm(prof_zh, axis=1) / np.linalg.norm(op_zh, axis=1)
    d2 = abs(float(np.median(frac_en)) - 0.019969375354439663)
    d3 = abs(float(np.median(frac_zh)) - 0.022434461016118283)
    res['s2_frac_dev'] = max(d2, d3)
    assert max(d2, d3) < 1e-9, 's2'
    # s3: spearman constant branch
    r = stats.spearmanr(np.ones(6), np.arange(6)).statistic
    assert np.isnan(r) or r == 0.0, 's3'
    log('selftest PASS ' + json.dumps(res))
    return res


# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4234, 'anchors': {}, 'gates': {}, 'secondary': {},
              'verdict': {}, 'annotation': {}}
    # ---- entity table -----------------------------------------------------
    m20 = json.load(open(MAT, encoding='utf-8'))
    e2g, e2c = {}, {}
    for p in m20['pairs']:
        e2g[p['e']] = p['g']
        e2c[p['e']] = p['c']
    z = np.load(os.path.join(BASE, 'glm_states.npz'), allow_pickle=True)
    es = [str(x) for x in z['es']]
    n = len(es)
    assert all(e in p7.ENT_EN for e in es), 'translation coverage'
    vz_g = np.load(os.path.join(BASE, 'glm_vectors.npz'))
    vz_q = np.load(os.path.join(BASE, 'qwen_vectors.npz'))
    rep_g = json.load(open(os.path.join(BASE, 'report_main_glm.json'),
                           encoding='utf-8'))['descriptive']
    rep_q = json.load(open(os.path.join(BASE, 'report_main_qwen.json'),
                           encoding='utf-8'))['descriptive']
    cos_g = np.array(rep_g['other_cos_arr'])
    cos_q = np.array(rep_q['other_cos_arr'])

    # recompute fracs & norms per model (P4227 verbatim)
    def geom(vz, mkey):
        U = build_U(mkey)
        coords, _ = p2.build_decomp(U)
        op_en = vz['op_en'].astype(np.float64)
        op_zh = vz['op_zh'].astype(np.float64)
        gold_j = vz['gold_j'].astype(int)
        om = np.ones((n, 7), bool)
        om[np.arange(n), gold_j] = False
        pe = np.array([coords(vi) for vi in op_en])[om].reshape(n, 6)
        pz = np.array([coords(vi) for vi in op_zh])[om].reshape(n, 6)
        return {
            'frac_en': np.linalg.norm(pe, axis=1)
                       / np.linalg.norm(op_en, axis=1),
            'frac_zh': np.linalg.norm(pz, axis=1)
                       / np.linalg.norm(op_zh, axis=1),
            'norm_en': np.linalg.norm(op_en, axis=1),
            'norm_zh': np.linalg.norm(op_zh, axis=1),
        }
    G, Q = geom(vz_g, 'glm'), geom(vz_q, 'qwen')

    rows = []
    for i, e in enumerate(es):
        rows.append({
            'e': e, 'g': e2g[e], 'c': e2c[e],
            'en': p7.ENT_EN[e],
            'zh_len': len(e), 'en_words': len(p7.ENT_EN[e].split()),
            'cos_glm': float(cos_g[i]), 'cos_qwen': float(cos_q[i]),
            'frac_zh_glm': float(G['frac_zh'][i]),
            'frac_en_glm': float(G['frac_en'][i]),
            'frac_zh_qwen': float(Q['frac_zh'][i]),
            'frac_en_qwen': float(Q['frac_en'][i]),
            'norm_ratio_glm': float(G['norm_en'][i] / G['norm_zh'][i]),
            'norm_ratio_qwen': float(Q['norm_en'][i] / Q['norm_zh'][i]),
        })
    report['annotation']['table'] = rows

    # ---- G-M1 class structure (glm) ---------------------------------------
    cls = {}
    for g_ in sorted(set(e2g[e] for e in es)):
        vals = [r['cos_glm'] for r in rows if r['g'] == g_]
        cls[g_] = {'n': len(vals), 'med': float(np.median(vals)),
                   'pos': int(sum(v > 0 for v in vals)),
                   'neg': int(sum(v < 0 for v in vals))}
    pmin, pmin_g = 1.0, None
    for g_ in cls:
        a = sum(1 for r in rows if r['g'] == g_ and r['cos_glm'] > 0)
        b = sum(1 for r in rows if r['g'] == g_ and r['cos_glm'] < 0)
        c = sum(1 for r in rows if r['g'] != g_ and r['cos_glm'] > 0)
        d = sum(1 for r in rows if r['g'] != g_ and r['cos_glm'] < 0)
        p = float(stats.fisher_exact([[a, b], [c, d]]).pvalue)
        if p < pmin:
            pmin, pmin_g = p, g_
    g_m1 = bool(pmin < 0.05)
    report['gates']['g_m1_class'] = {'per_class': cls,
                                     'p_min': pmin, 'p_min_class': pmin_g,
                                     'pass': g_m1}

    # ---- G-M2 cross-model heterogeneity consistency ------------------------
    rho, pv = stats.spearmanr(cos_g, cos_q)
    rho = float(rho) if np.isfinite(rho) else 0.0
    pv = float(pv) if np.isfinite(pv) else 1.0
    g_m2 = bool(rho > 0.5 and pv < 0.01)
    report['gates']['g_m2_xmodel'] = {'rho': rho, 'p': pv, 'pass': g_m2}

    # ---- secondary ---------------------------------------------------------
    sec = report['secondary']
    sec['spearman'] = {}
    for mk, cos in (('glm', cos_g), ('qwen', cos_q)):
        geo = G if mk == 'glm' else Q
        for feat, arr in (('frac_zh', geo['frac_zh']),
                          ('frac_en', geo['frac_en']),
                          ('norm_ratio',
                           geo['norm_en'] / geo['norm_zh'])):
            r = stats.spearmanr(cos, arr)
            sec['spearman'][f'cos_{mk}~{feat}'] = {
                'rho': float(r.statistic) if np.isfinite(r.statistic) else 0.0,
                'p': float(r.pvalue) if np.isfinite(r.pvalue) else 1.0}
        for feat, arr in (('zh_len', [r['zh_len'] for r in rows]),
                          ('en_words', [r['en_words'] for r in rows])):
            r = stats.spearmanr(cos, arr)
            sec['spearman'][f'cos_{mk}~{feat}'] = {
                'rho': float(r.statistic) if np.isfinite(r.statistic) else 0.0,
                'p': float(r.pvalue) if np.isfinite(r.pvalue) else 1.0}
    # subcat medians
    sub = {}
    for c_ in sorted(set(e2c[e] for e in es)):
        vals = [r['cos_glm'] for r in rows if r['c'] == c_]
        sub[c_] = {'n': len(vals), 'med': float(np.median(vals))}
    sec['subcat_glm'] = sub
    # negative group listing
    sec['neg_group_glm'] = [r for r in rows if r['cos_glm'] < 0]
    sec['frac_rho_recheck'] = {
        'glm': sec['spearman']['cos_glm~frac_en'],
        'qwen': sec['spearman']['cos_qwen~frac_en']}

    # ---- verdict -----------------------------------------------------------
    verdict = (('CLASS_STRUCTURED' if g_m1 else 'CLASS_UNSTRUCTURED') + 'x' +
               ('ENTITY_LEVEL_CONSISTENT' if g_m2 else
                'MODEL_LOCAL_HETEROGENEITY'))
    report['verdict'] = {'name': verdict, 'g_m1': g_m1, 'g_m2': g_m2}
    log('VERDICT: ' + verdict)

    with open(os.path.join(OUT, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=float)
    log('report saved')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        analyze()


if __name__ == '__main__':
    main()
