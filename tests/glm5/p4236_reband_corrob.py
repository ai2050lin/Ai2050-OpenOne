# -*- coding: utf-8 -*-
"""P4236 READOUT_REBAND_CORROB — qwen gold 重加权层定位 + glm svd 骤死检验（零 GPU）。

数据全部来自冻结 profiles.npz：
  qwen: p4228_comp_rank_dose/profiles.npz   (10 臂 x L34-39 x max6/gold)
  glm : p4233_rank_dose_k35/profiles_glm.npz (5 臂 x L34-39 x max6/gold)
口径：通道 sep = paired_sep(arm_ch, rand_ch).med（配对差 med，P4231 同口径）。
"""
import os, sys, json, hashlib, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'result', 'p4236_reband_corrob')
sys.path[:0] = [HERE]

LAYERS = [34, 35, 36, 37, 38, 39]
ARMS_QWEN = ['same_2.0', 'svd2_2.0', 'svd4_2.0', 'svd6_2.0', 'comp_rand_2.0']
ARMS_QWEN_DOSE = ['svd6_1.0', 'comp_rand_1.0']
ARMS_GLM = ['svd1_2.0', 'svd3_2.0', 'svd6_2.0']
# P4231 冻结（report_main.json separation_table）：max6 sep
FROZEN_SAME_MAX6_L39 = -1.5603
TOL_A2 = 5e-4
GQ1_K = 4          # >=4/5 臂拐点层 in {37,38}
GQ1_BAND = {37, 38}
GQ2_RATIO = 0.5    # |sep(l)| >= 0.5*|sep(34)|


def log(msg):
    print(msg, flush=True)


def load_p2():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'p2', os.path.join(HERE, 'p4222_complement_intervention.py'))
    p2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p2)
    return p2


def channel_sep(p2, arm_ch, rand_ch):
    """配对差 med：arm_ch - rand_ch（逐实体配对）。"""
    return p2.paired_sep(np.asarray(arm_ch, dtype=np.float64),
                         np.asarray(rand_ch, dtype=np.float64))


def inflection_layer(curve):
    """拐点层 = argmax_l |c(l)-c(l-1)|，返回 (layer, delta)。curve 按 LAYERS 序。"""
    d = [abs(curve[i] - curve[i - 1]) for i in range(1, len(curve))]
    i = int(np.argmax(d))
    return LAYERS[i + 1], d[i]


def selftest(p2):
    rng = np.random.default_rng(0)
    # paired_sep 恒等：x vs x => med 0, p 1
    x = rng.standard_normal(36)
    m, p = channel_sep(p2, x, x)
    assert abs(m) < 1e-12 and p == 1.0, (m, p)
    # 拐点检测：阶梯（L37 处跳变）
    curve = [1.0, 1.1, 0.9, 3.0, 3.1, 3.0]
    lay, d = inflection_layer(curve)
    assert lay == 37 and abs(d - 2.1) < 1e-12, (lay, d)
    # 单调：拐点=最大步差层（L35）
    curve2 = [1.0, 1.5, 1.9, 2.2, 2.4, 2.5]
    lay2, _ = inflection_layer(curve2)
    assert lay2 == 35, lay2
    # paired_sep 全零防护
    z = np.zeros(36)
    m2, p2_ = channel_sep(p2, z, z)
    assert m2 == 0.0
    log('selftest OK: paired_sep identity, inflection step/monotone, zero guard')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    p2 = load_p2()
    if args.selftest:
        selftest(p2)
        return
    os.makedirs(OUT, exist_ok=True)
    zq = np.load(os.path.join(HERE, 'result', 'p4228_comp_rank_dose',
                              'profiles.npz'))
    zg = np.load(os.path.join(HERE, 'result', 'p4233_rank_dose_k35',
                              'profiles_glm.npz'))

    report = {'phase': 4236, 'prereg': 'v1', 'layers': LAYERS}

    # ---- anchors ----
    anchors = {}
    # G-A2: 重算 P4231 冻结 max6 sep（same_2.0 L39）
    m_chk, _ = channel_sep(p2, zq['same_2.0_L39_max6'], zq['rand_2.0_L39_max6'])
    d2 = abs(m_chk - FROZEN_SAME_MAX6_L39)
    anchors['g_a2'] = bool(d2 <= TOL_A2)
    anchors['g_a2_dev'] = d2
    # G-A1: gold sep 自检路径一致性（两条独立读路径同值）
    m1, _ = channel_sep(p2, zq['same_2.0_L39_gold'], zq['rand_2.0_L39_gold'])
    m1b, _ = channel_sep(p2, np.load(os.path.join(
        HERE, 'result', 'p4228_comp_rank_dose', 'profiles.npz'))['same_2.0_L39_gold'],
        np.load(os.path.join(HERE, 'result', 'p4228_comp_rank_dose',
                             'profiles.npz'))['rand_2.0_L39_gold'])
    d1 = abs(m1 - m1b)
    anchors['g_a1'] = bool(d1 < 1e-10)
    anchors['g_a1_dev'] = d1
    log(f"anchors: g_a1 dev={d1:.2e} g_a2 dev={d2:.2e} "
        f"pass={anchors['g_a1'] and anchors['g_a2']}")
    report['anchors'] = anchors

    # ---- G-Q1: qwen gold sep curves + inflection ----
    curves = {}
    infl = {}
    for arm in ARMS_QWEN + ARMS_QWEN_DOSE:
        c = []
        for l in LAYERS:
            m, p = channel_sep(p2, zq[f'{arm}_L{l}_gold'],
                               zq[f'rand_2.0_L{l}_gold'])
            c.append(float(m))
        curves[arm] = c
        lay, dmax = inflection_layer(c)
        infl[arm] = {'layer': lay, 'delta': float(dmax)}
    band_hits = [a for a in ARMS_QWEN if infl[a]['layer'] in GQ1_BAND]
    gq1_pass = len(band_hits) >= GQ1_K
    report['gates'] = {
        'g_q1': {
            'pass': bool(gq1_pass),
            'band_hits': band_hits,
            'n_arms': len(ARMS_QWEN),
            'k_need': GQ1_K,
            'inflections': infl,
        },
        'g_q2': {},
    }
    log('qwen gold sep curves (vs rand):')
    for a, c in curves.items():
        log(f"  {a:14s} {[round(x, 3) for x in c]} infl=L{infl[a]['layer']}")

    # ---- G-Q2: glm svd sudden-death ----
    glm_curves = {}
    gq2 = {}
    for arm in ARMS_GLM:
        c = []
        for l in LAYERS:
            m, p = channel_sep(p2, zg[f'{arm}_L{l}_max6'],
                               zg[f'rand_2.0_L{l}_max6'])
            c.append(float(m))
        glm_curves[arm] = c
        s34 = c[0]
        flips = [LAYERS[i] for i in range(1, len(c))
                 if c[i] * s34 < 0 and abs(s34) > 1e-9]
        weaks = [LAYERS[i] for i in range(1, len(c))
                 if abs(c[i]) < GQ2_RATIO * abs(s34)]
        gq2[arm] = {'sign_flips': flips, 'weak_layers': weaks,
                    'sudden_death': bool(flips or weaks)}
    no_death = all(not gq2[a]['sudden_death'] for a in ARMS_GLM)
    report['gates']['g_q2'] = {
        'no_sudden_death': bool(no_death),
        'per_arm': gq2,
        'ratio_thres': GQ2_RATIO,
    }
    log('glm svd max6 sep curves (vs rand):')
    for a, c in glm_curves.items():
        log(f"  {a:14s} {[round(x, 3) for x in c]} death={gq2[a]['sudden_death']}")

    # ---- verdict ----
    glm_gold_event_layer = 38  # P4232 冻结判决（LATE_DECAY, gold med 骤降 L38-39）
    if gq1_pass and no_death:
        verdict = 'BAND_CROSS_MODEL_CONFIRMED'
    elif gq1_pass and not no_death:
        verdict = 'BAND_QWEN_ONLY'
    elif not gq1_pass:
        verdict = 'NO_QWEN_REBAND'
    else:
        verdict = 'INCONSISTENT'
    report['verdict'] = verdict
    report['glm_gold_event_layer_frozen'] = glm_gold_event_layer
    report['secondary'] = {
        'qwen_gold_curves': curves,
        'glm_svd_curves': glm_curves,
        'dose_inflections': {a: infl[a] for a in ARMS_QWEN_DOSE},
    }
    log(f"verdict: {verdict}")

    rp = os.path.join(OUT, 'report_main.json')
    with open(rp, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f"report -> {rp}")


if __name__ == '__main__':
    main()
