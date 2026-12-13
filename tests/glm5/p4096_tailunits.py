# P4096 qwen L34 尾部载荷单元结构 (P4094 top50 的 rank 27-50 = 24 单元)
# 三问: G-T1 跨臂 kk 重现(vs 随机非核心 null) / G-T2 载荷量级 /
#       G-T3 族分化 eta²(vs null)。锚 norm34 z=22.90 复现。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4089_qnormre as P89          # noqa: E402  (gpu_capture_all)
import p4084_qwrite as P84           # noqa: E402  (neuron_conc/load_material)
import p4094_neuronlist as P94       # noqa: E402  (kk_of/topk_set)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4096_tailunits')
TOPK = 50
N_CORE = 26           # P4094 split-half 重叠单元数
N_TAIL = TOPK - N_CORE
N_NULL_PERM = 200
NORM34_Z_ANCHOR = 22.90
ANCH_TOL_NORM = 0.3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def eta2(dhb_u):
    """类分化度: 12 类 dhb 值的类间方差/总方差."""
    x = dhb_u - dhb_u.mean()
    ss_tot = float((x ** 2).sum()) + 1e-24
    mu = dhb_u.mean()
    ss_between = float(len(dhb_u) * mu * mu)      # 单值组均值=均值本身
    return ss_between / ss_tot                    # 恒 0 占位(见下)


def eta2_grouped(dhb, groups):
    """dhb (n_class, n_unit), groups: list of class-index lists.
    eta² = 组间SS/总SS, 按单元."""
    n_unit = dhb.shape[1]
    out = np.zeros(n_unit)
    mu_all = dhb.mean(axis=0)                      # (n_unit,)
    ss_tot = ((dhb - mu_all) ** 2).sum(axis=0)
    ss_bet = np.zeros(n_unit)
    for g in groups:
        idx = np.array(g, dtype=int)
        if len(idx) == 0:
            continue
        mu_g = dhb[idx].mean(axis=0)               # (n_unit,)
        ss_bet += len(idx) * (mu_g - mu_all) ** 2
    out = ss_bet / np.maximum(ss_tot, 1e-24)
    return out


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4096)
    # trap-A: eta2 正确性 (3 组, 组间差大 -> eta2 高; 常数 -> eta2≈0)
    d = 4
    dhb = np.zeros((9, d))
    dhb[0:3] += 5.0       # 组 A 高
    dhb[3:6] -= 5.0       # 组 B 低
    dhb[6:9] += 0.0
    dhb += rng.standard_normal((9, d)) * 0.01
    groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    e = eta2_grouped(dhb, groups)
    assert (e > 0.95).all(), f'trap-A eta2 sep {e}'
    flat = np.tile(rng.standard_normal((9, d)) * 1.0, (1, 1))
    e0 = eta2_grouped(flat, groups)
    e0_exp = []
    mu_all = flat.mean(axis=0)
    ss_tot = ((flat - mu_all) ** 2).sum(axis=0)
    ss_bet = sum(len(g) * (flat[g].mean(axis=0) - mu_all) ** 2
                 for g in groups)
    assert np.allclose(e0, ss_bet / ss_tot), 'trap-A eta2 identity'
    # trap-B: kk machine 复用自检 (P94 selftest 已覆盖; 此处验证导入)
    g = rng.standard_normal(64)
    Wd = np.abs(rng.standard_normal(64))
    dhb3 = np.abs(g)[None, :].repeat(3, axis=0)
    kk = P94.kk_of(dhb3, Wd)
    assert kk.shape == (64,) and np.isfinite(kk).all(), 'trap-B kk shape'
    assert np.allclose(kk, np.abs(dhb3 * Wd[None, :]).sum(axis=0)
                       ), 'trap-B kk identity'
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
    ao_u, mo_u, onorm, hh34, hh38, wd = P89.gpu_capture_all(sents, u)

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
    log(f"anchor norm34: z={z_norm34['z']:.2f} (anchor {NORM34_Z_ANCHOR})")
    anchor_ok = abs(z_norm34['z'] - NORM34_Z_ANCHOR) < ANCH_TOL_NORM
    assert anchor_ok, 'anchor mismatch'

    Wd_u = wd[34]['u']
    kk_full = P94.kk_of(dhb_full, Wd_u)
    order = np.argsort(-kk_full)
    set_full = sorted(int(x) for x in order[:TOPK])

    # 重建 split-half 核心清单 (arms 奇偶, 复刻 P4094)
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

    h1, h2 = arms[0::2], arms[1::2]
    def dhb_half(arm_set):
        isa, base = rows_for(arm_set)
        return dhb_from_rows(isa, base, hn34)
    dhb_h1 = dhb_half(h1)
    dhb_h2 = dhb_half(h2)
    inter = sorted(set(P94.topk_set(P94.kk_of(dhb_h1, Wd_u))) &
                   set(P94.topk_set(P94.kk_of(dhb_h2, Wd_u))))
    core = sorted(int(x) for x in inter)
    tail = [x for x in set_full if x not in core]
    assert len(core) == N_CORE, f'core recount {len(core)} != {N_CORE}'
    assert len(tail) == N_TAIL, f'tail recount {len(tail)}'
    log(f'core={len(core)} tail={len(tail)}')
    jacc = len(set(P94.topk_set(P94.kk_of(dhb_h1, Wd_u))) &
               set(P94.topk_set(P94.kk_of(dhb_h2, Wd_u)))) / \
        len(set(P94.topk_set(P94.kk_of(dhb_h1, Wd_u))) |
            set(P94.topk_set(P94.kk_of(dhb_h2, Wd_u))))
    log(f'split-half jaccard reproduces P4094: {jacc:.4f} (0.3514)')

    # G-T2: 尾部合计载荷
    kk_share = kk_full / (kk_full.sum() + 1e-12)
    tail_share = float(kk_share[tail].sum())
    core_share = float(kk_share[core].sum())
    log(f'G-T2 load share: core={core_share:.4f} tail={tail_share:.4f}')

    # G-T1: 尾部跨臂 kk 重现 vs 随机非核心 24 单元 null (置换 200)
    k1 = P94.kk_of(dhb_h1, Wd_u)
    k2 = P94.kk_of(dhb_h2, Wd_u)
    from scipy.stats import spearmanr
    rho_tail = float(spearmanr(k1[tail], k2[tail]).statistic)
    rng = np.random.default_rng(4096)
    pool = np.array([i for i in range(kk_full.shape[0])
                     if i not in set(core) and i not in set(tail)])
    null_rho = []
    for _ in range(N_NULL_PERM):
        sel = rng.choice(pool, N_TAIL, replace=False)
        null_rho.append(spearmanr(k1[sel], k2[sel]).statistic)
    null_rho = np.array(null_rho)
    p_gt1 = float((null_rho >= rho_tail).mean())
    g_t1 = p_gt1 < 0.05
    log(f'G-T1 tail cross-arm rho={rho_tail:.4f} '
        f'null mean={null_rho.mean():.4f} sd={null_rho.std():.4f} '
        f'p={p_gt1:.3f} pass={g_t1}')

    # G-T3: 族分化 eta² (上位组聚合) vs null
    # 组 = 每 4 个类共享一个上位组 (c2g: entity -> group)
    cls_group = {}
    for c in classes:
        cls_group.setdefault(c2g[ce[c][0]], []).append(classes.index(c))
    grp_lists = [v for v in cls_group.values() if len(v) > 1]
    e2 = eta2_grouped(dhb_full, grp_lists)          # (n_unit,)
    tail_e2_med = float(np.median(e2[tail]))
    core_e2_med = float(np.median(e2[core]))
    null_e2 = []
    for _ in range(N_NULL_PERM):
        sel = rng.choice(pool, N_TAIL, replace=False)
        null_e2.append(np.median(e2[sel]))
    null_e2 = np.array(null_e2)
    p_gt3 = float((null_e2 >= tail_e2_med).mean())
    g_t3 = p_gt3 < 0.05
    log(f'G-T3 tail eta2 med={tail_e2_med:.4f} core={core_e2_med:.4f} '
        f'null med={np.median(null_e2):.4f} p={p_gt3:.3f} pass={g_t3}')

    verdict = ('TAIL_STRUCTURED' if (g_t1 and g_t3)
               else 'TAIL_NOISE' if (not g_t1 and not g_t3)
               else 'TAIL_MIXED')
    report = {'meta': {'phase': 4096, 'model': 'qwen3-14b', 'layer': 34,
                       'n': 216, 'topk': TOPK, 'n_core': N_CORE,
                       'n_tail': N_TAIL},
              'anchor': {'norm34_z': z_norm34['z'], 'ok': anchor_ok},
              'split_recount': {'jaccard': jacc, 'core': core,
                                'tail': tail},
              'gates': {'G_T1_crossarm': g_t1, 'G_T2_share_desc': None,
                        'G_T3_eta2': g_t3},
              'g_t1': {'rho_tail': rho_tail, 'null_mean':
                       float(null_rho.mean()), 'null_sd':
                       float(null_rho.std()), 'p': p_gt1},
              'g_t2': {'core_share': core_share, 'tail_share': tail_share},
              'g_t3': {'tail_e2_med': tail_e2_med,
                       'core_e2_med': core_e2_med,
                       'null_e2_med': float(np.median(null_e2)),
                       'p': p_gt3,
                       'tail_unit_e2': [round(float(x), 4)
                                        for x in e2[tail]]},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


def run_smoke():
    log('smoke begin (24 sentences structural)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    arms = sorted({P84.arm_of(k) for k in keys})
    pos_of = {k: i for i, k in enumerate(keys)}
    sents = [m['sentences'][k] for k in keys[:24]]
    u, M, _ = P84.load_axis()
    ao_u, mo_u, onorm, hh34, hh38, wd = P89.gpu_capture_all(sents, u)
    assert hh34.shape[0] == 24 and np.isfinite(hh34.astype(np.float64)).all()
    assert np.isfinite(wd[34]['u']).all()
    log('smoke PASS')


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
