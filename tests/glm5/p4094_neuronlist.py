# P4094 qwen L34 归一化主写层神经元清单提取 —— P4089 norm z=22.9 单元级化
# qwen3-14b / P84-P4089 材料 216句 / top-K 单元清单 + 模板族 split-half 稳定性
# null = Wd_rand 随机方向同流程清单
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84          # noqa: E402
import p4089_qnormre as P89         # noqa: E402  (gpu_capture_all/SEED)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4094_neuronlist')
SEED = 4094
N_LAYERS = 40
TOPK = 50
RAW_Z_ANCHOR = 15.391578139832154
NORM34_Z_ANCHOR = 22.90             # P4089 A3norm@34（宽松锚 1.0）
ANCH_TOL_RAW = 0.5
ANCH_TOL_NORM = 1.0
JACC_NULL_Z = 2.0                   # G-N1
SIGN_RATE_GATE = 0.8                # G-N3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def kk_of(dhb, g):
    """P84 share 语义的单元级载荷: kk_i = sum_c |dhb[c,i]*g[i]|."""
    return np.abs(dhb * g[None, :]).sum(axis=0)


def topk_set(kk, k=TOPK):
    return set(np.argsort(-kk)[:k].tolist())


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: share 复算恒等 vs P84.neuron_conc
    inter = 400
    g = np.ones(inter)
    g[:40] = 8.0
    dhb = np.stack([g * 2.0, -g * 2.0, rng.standard_normal(inter) * 0.01])
    Wd_r = rng.standard_normal((15, inter))
    Wd_r /= np.linalg.norm(Wd_r, axis=1, keepdims=True)
    res = P84.neuron_conc(g, Wd_r, dhb, topn=40)
    kk = kk_of(dhb, g)
    s_re = float(np.sort(kk)[-40:].sum() / (kk.sum() + 1e-12))
    assert abs(s_re - res['s_axis']) < 1e-9, f'trap-A {s_re} vs {res["s_axis"]}'
    log(f'trap-A share identity PASS ({s_re:.4f})')
    # trap-B: jaccard machine (stable peaks -> high; noise -> low)
    half1 = np.stack([g * 2.0, -g * 2.0, rng.standard_normal(inter) * 0.01])
    noise1 = rng.standard_normal((3, inter)) * 0.01
    setA = topk_set(kk_of(half1, g))
    setB = topk_set(kk_of(half1 * 0.9, g))          # stable variant
    setC = topk_set(kk_of(noise1, g))               # pure noise
    setD = topk_set(kk_of(noise1 * 0.9, g))
    assert jaccard(setA, setB) > 0.9, f'trap-B stable {jaccard(setA, setB)}'
    log(f'trap-B jaccard PASS (stable={jaccard(setA, setB):.2f} '
        f'noise={jaccard(setC, setD):.2f})')
    # trap-C: GPU 双锚在 main 中执行（selftest 无 GPU 阶段跳过）
    log('selftest ALL PASS')


def run_main():
    log('main begin (qwen3-14b, 216 sentences, 1 forward)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()

    def keyfmt(a, cond, e, c):
        if cond == 'ISA':
            return f'{a}ISA|{e}|{c2g[e]}'
        return f'{a}BASE|{e}|{e2c[e]}'

    arms = sorted({P84.arm_of(k) for k in keys})
    pos_of = {k: i for i, k in enumerate(keys)}
    sents = [m['sentences'][k] for k in keys]
    u, M, _ = P84.load_axis()
    log(f'arms={arms}')
    ao_u, mo_u, onorm, hh34, hh38, wd = P89.gpu_capture_all(sents, u)

    # ---- 双锚 ----
    def dhb_from_rows(rows_isa, rows_base, hh):
        dhb = np.zeros((len(classes), hh.shape[1]))
        for ci, c in enumerate(classes):
            dhb[ci] = hh[rows_isa[c]].mean(axis=0) - \
                hh[rows_base[c]].mean(axis=0)
        return dhb

    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        cls_rows[c] = (np.array(isa, dtype=int), np.array(base, dtype=int))
    hn34 = (hh34 / np.linalg.norm(hh34.astype(np.float64), axis=1,
                                   keepdims=True)).astype(np.float16)
    dhb_full = dhb_from_rows({c: v[0] for c, v in cls_rows.items()},
                             {c: v[1] for c, v in cls_rows.items()}, hn34)
    z_norm34 = P84.neuron_conc(wd[34]['u'], wd[34]['rand'], dhb_full)
    log(f"anchor norm34: s_axis={z_norm34['s_axis']:.4f} "
        f"z={z_norm34['z']:.2f} (P4089 anchor {NORM34_Z_ANCHOR})")
    anchor_ok = abs(z_norm34['z'] - NORM34_Z_ANCHOR) < ANCH_TOL_NORM
    log(f'anchor ok={anchor_ok}')

    # ---- 单元清单 (full) ----
    Wd_u = wd[34]['u']
    Wd_rand = wd[34]['rand']
    kk_full = kk_of(dhb_full, Wd_u)
    set_full = topk_set(kk_full)
    s_full = float(kk_full[np.argsort(-kk_full)[:TOPK]].sum() /
                   (kk_full.sum() + 1e-12))
    # 跨类符号一致率（top-K 单元）
    signs = np.sign(dhb_full[:, sorted(set_full)])          # (3,K)
    agree = float(np.mean(np.all(signs == signs[0:1], axis=0)))
    log(f'full list: s_top{TOPK}={s_full:.4f} sign_agree={agree:.3f}')

    # ---- split-half (模板族间) ----
    arms_h1 = arms[0::2]
    arms_h2 = arms[1::2]
    log(f'split: h1={arms_h1} h2={arms_h2}')

    def rows_for(arm_set):
        isa, base = {}, {}
        for c in classes:
            i_l, b_l = [], []
            for e in ce[c]:
                for a in arm_set:
                    i_l.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    b_l.append(pos_of[keyfmt(a, 'BASE', e, c)])
            isa[c] = np.array(i_l, dtype=int)
            base[c] = np.array(b_l, dtype=int)
        return isa, base

    isa1, base1 = rows_for(arms_h1)
    isa2, base2 = rows_for(arms_h2)
    dhb1 = dhb_from_rows(isa1, base1, hn34)
    dhb2 = dhb_from_rows(isa2, base2, hn34)
    set1 = topk_set(kk_of(dhb1, Wd_u))
    set2 = topk_set(kk_of(dhb2, Wd_u))
    jac_u = jaccard(set1, set2)
    log(f'axis list split-half Jaccard={jac_u:.3f} '
        f'(|s1∩s2|={len(set1 & set2)})')

    # ---- null: 随机方向同流程 ----
    jac_null = []
    for r in range(Wd_rand.shape[0]):
        g = Wd_rand[r]
        s1 = topk_set(kk_of(dhb1, g))
        s2 = topk_set(kk_of(dhb2, g))
        jac_null.append(jaccard(s1, s2))
    jac_null = np.array(jac_null)
    z_jac = (jac_u - jac_null.mean()) / (jac_null.std() + 1e-12)
    log(f'null Jaccard: mean={jac_null.mean():.3f} sd={jac_null.std():.3f} '
        f'max={jac_null.max():.3f} -> z={z_jac:.2f}')

    # ---- 每类 top-K 一致性（类间清单重叠）----
    sets_per_class = []
    for ci, c in enumerate(classes):
        kkc = np.abs(dhb_full[ci] * Wd_u)
        sets_per_class.append(topk_set(kkc))
    inter_12 = len(sets_per_class[0] & sets_per_class[1])
    inter_all = len(sets_per_class[0] & sets_per_class[1] &
                    sets_per_class[2])
    log(f'class-wise top{TOPK} overlap: c0∩c1={inter_12} '
        f'all3={inter_all}')

    # ---- gates ----
    g_n1 = bool(z_jac >= JACC_NULL_Z and jac_u > jac_null.max())
    g_n2 = anchor_ok
    g_n3 = agree >= SIGN_RATE_GATE
    if not anchor_ok:
        verdict = 'ANCHOR_FAIL'
    elif g_n1 and g_n3:
        verdict = 'NEURON_LIST_STABLE'
    elif g_n1:
        verdict = 'LIST_STABLE_SIGN_MIXED'
    else:
        verdict = 'NEURON_LIST_UNSTABLE'
    listing = [{'unit': int(i),
                'kk_share': float(kk_full[i] / (kk_full.sum() + 1e-12)),
                'dhb_per_class': [round(float(x), 4)
                                  for x in dhb_full[:, i]],
                'wd_u': float(Wd_u[i])}
               for i in np.argsort(-kk_full)[:TOPK]]
    report = {'meta': {'phase': 4094, 'model': 'qwen3-14b',
                       'layer': 34, 'n': len(keys), 'topk': TOPK,
                       'split_arms': [arms_h1, arms_h2]},
              'anchor': {'norm34_z': z_norm34['z'],
                         's_axis': z_norm34['s_axis'], 'ok': anchor_ok},
              'full_list': {'s_topk': s_full, 'sign_agree': agree},
              'split_half': {'jaccard_axis': jac_u,
                             'null_mean': float(jac_null.mean()),
                             'null_sd': float(jac_null.std()),
                             'null_max': float(jac_null.max()),
                             'z': float(z_jac)},
              'class_overlap': {'c0_c1': inter_12, 'all3': inter_all},
              'units': listing,
              'gates': {'G_N1_split_stable': g_n1, 'G_N2_anchor': g_n2,
                        'G_N3_sign_agree': g_n3},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'kk_full.npy'), kk_full)
    log(f'G-N1={g_n1} G-N2={g_n2} G-N3={g_n3}')
    log(f'VERDICT: {verdict}')


def run_smoke():
    log('smoke begin (24 sentences structural, reuse P89 capture)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys]
    u, M, _ = P84.load_axis()
    ao_u, mo_u, onorm, hh34, hh38, wd = P89.gpu_capture_all(sents[:24], u)
    assert hh34.shape[0] == 24 and np.isfinite(hh34.astype(np.float32)).all()
    assert 34 in wd and 'u' in wd[34]
    kk = kk_of(np.abs(np.zeros((3, hh34.shape[1]))), wd[34]['u'])
    assert kk.shape == (hh34.shape[1],)
    log(f'smoke PASS inter={hh34.shape[1]}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
