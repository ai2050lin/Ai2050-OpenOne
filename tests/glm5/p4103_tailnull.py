# P4103 qwen L34 尾部负相关: 选择效应排除 (置换 null 匹配选择流程)
# P4096 发现尾部 24 单元跨臂 kk 秩相关 rho=-0.63 (随机 null +0.77)。
# 假设: 负相关 = 选择构造 (tail = 全量榜内 - h1∩h2 核心者, 天然偏置
# 「一高一低」型)。零假设置换: 独立置换 kk_h1/kk_h2 的单元关联 (保留
# 各自边缘分布), 执行同一选择流程取 tail', 计算 rho'。真实 rho 落入
# 置换分布内 -> 选择效应充分解释; 更极端 -> 真实交替使用。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4089_qnormre as P89          # noqa: E402  (gpu_capture_all)
import p4084_qwrite as P84           # noqa: E402
import p4094_neuronlist as P94       # noqa: E402  (kk_of/topk_set)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4103_tailnull')
TOPK = 50
N_PERM = 200
NORM34_Z_ANCHOR = 22.90
ANCH_TOL = 0.3
RHO_TAIL_REF = -0.6322               # P4096 实测


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def select_tail(kk_full, kk_h1, kk_h2, topk=TOPK):
    """P4096 同一选择流程: full 榜内 - h1∩h2 核心."""
    set_full = P94.topk_set(kk_full, topk)
    set_h1 = P94.topk_set(kk_h1, topk)
    set_h2 = P94.topk_set(kk_h2, topk)
    core = set_h1 & set_h2
    tail = sorted(set_full - core)
    return sorted(core), tail, set_full


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4103)
    # trap-A: 置换机器 (独立 rank 空间下, 选择流程产生的 tail' 负偏)
    # 构造: 1024 单元, kk_h1/kk_h2 独立同分布 -> tail' 的 rho 应近 0
    # 或负偏 (选择效应); 真实交替数据 -> 更负
    n = 4096
    base = rng.standard_normal(n)
    kk1 = np.abs(base)
    kk2 = np.abs(rng.standard_normal(n))          # 独立
    kfull = np.abs(rng.standard_normal(n))
    rho1 = []
    for _ in range(30):
        p1 = rng.permutation(n)
        p2 = rng.permutation(n)
        core, tail, _ = select_tail(kfull, kk1[p1], kk2[p2])
        if len(tail) > 3:
            rho1.append(float(
                np.corrcoef(np.argsort(np.argsort(kk1[p1][tail])),
                            np.argsort(np.argsort(kk2[p2][tail])))[0, 1]))
    rho1 = np.array(rho1)
    log(f'trap-A synthetic null tail rho: mean={rho1.mean():.3f} '
        f'min={rho1.min():.3f}')
    assert rho1.mean() < 0.2, 'trap-A expected selection bias'
    # trap-B: 交替注入数据 -> rho 更负 (区分度)
    # 构造 kk2 与 kk1 单元级强负相关 (保序反转+小噪声, 非负),
    # 不置换直接选择 (置换会打乱负相关结构本身)
    kk2b = np.maximum(kk1.max() - kk1, 0) + \
        np.abs(rng.standard_normal(n)) * 0.05
    core, tail, _ = select_tail(kfull, kk1, kk2b)
    if len(tail) > 3:
        rho_b = float(np.corrcoef(
            np.argsort(np.argsort(kk1[tail])),
            np.argsort(np.argsort(kk2b[tail])))[0, 1])
        assert rho_b < rho1.min(), f'trap-B rho_b={rho_b}'
        log(f'trap-B alternated rho={rho_b:.3f} < null min '
            f'{rho1.min():.3f} PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (24 sentences structural)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys[:24]]
    u, M, _ = P84.load_axis()
    P89.gpu_capture_all(sents, u)
    log('smoke PASS')


def run_main():
    log('main begin (qwen3-14b, 216 sentences, 1 forward + perm null)')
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
    hn34 = (hh34 / np.linalg.norm(hh34.astype(np.float64), axis=1,
                                   keepdims=True)).astype(np.float16)

    def dhb_half(arm_set):
        dhb = np.zeros((len(classes), hn34.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = [], []
            for e in ce[c]:
                for a in arm_set:
                    isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    base.append(pos_of[keyfmt(a, 'BASE', e, c)])
            dhb[ci] = hn34[isa].astype(np.float64).mean(axis=0) - \
                hn34[base].astype(np.float64).mean(axis=0)
        return dhb

    h1, h2 = arms[0::2], arms[1::2]
    Wd_u = wd[34]['u']
    kk_h1 = P94.kk_of(dhb_half(h1), Wd_u)
    kk_h2 = P94.kk_of(dhb_half(h2), Wd_u)
    dhb_full = dhb_half(arms)
    z_norm34 = P84.neuron_conc(wd[34]['u'], wd[34]['rand'], dhb_full)
    log(f"anchor z={z_norm34['z']:.2f} (ref {NORM34_Z_ANCHOR})")
    assert abs(z_norm34['z'] - NORM34_Z_ANCHOR) < ANCH_TOL, 'anchor'
    kk_full = P94.kk_of(dhb_full, Wd_u)
    np.save(os.path.join(RES, 'kk_h1.npy'), kk_h1)
    np.save(os.path.join(RES, 'kk_h2.npy'), kk_h2)
    np.save(os.path.join(RES, 'kk_full.npy'), kk_full)

    core, tail, set_full = select_tail(kk_full, kk_h1, kk_h2)
    log(f'core={len(core)} tail={len(tail)} '
        f'(P4096: 26/24)')
    from scipy.stats import spearmanr
    rho_tail = float(spearmanr(kk_h1[tail], kk_h2[tail]).statistic)
    log(f'real tail rho={rho_tail:.4f} (P4096 ref {RHO_TAIL_REF})')
    assert abs(rho_tail - RHO_TAIL_REF) < 0.05, 'rho reproduce'

    # ---- 置换 null: 独立置换 kk_h1/kk_h2 单元关联, 同一选择流程 ----
    rng = np.random.default_rng(4103)
    n_units = kk_full.shape[0]
    null_rho = []
    for it in range(N_PERM):
        p1 = rng.permutation(n_units)
        p2 = rng.permutation(n_units)
        core_p, tail_p, _ = select_tail(kk_full, kk_h1[p1], kk_h2[p2])
        if len(tail_p) < 5:
            continue
        null_rho.append(float(spearmanr(kk_h1[p1][tail_p],
                                        kk_h2[p2][tail_p]).statistic))
    null_rho = np.array(null_rho)
    p_one = float((null_rho <= rho_tail).mean())
    log(f'null tail rho: mean={null_rho.mean():.4f} '
        f'sd={null_rho.std():.4f} min={null_rho.min():.4f} '
        f'max={null_rho.max():.4f} (n={len(null_rho)})')
    g_alt = p_one < 0.05
    log(f'G-A1 alternation beyond selection: p={p_one:.3f} pass={g_alt}')

    verdict = ('SELECTION_EXPLAINED' if not g_alt
               else 'TRUE_ALTERNATION')
    report = {'meta': {'phase': 4103, 'model': 'qwen3-14b', 'layer': 34,
                       'n_perm': N_PERM},
              'anchor': {'norm34_z': z_norm34['z']},
              'tail': {'n': len(tail), 'rho': rho_tail,
                       'units': tail},
              'null': {'mean': float(null_rho.mean()),
                       'sd': float(null_rho.std()),
                       'min': float(null_rho.min()),
                       'max': float(null_rho.max()),
                       'p_one_sided': p_one},
              'gates': {'G_A1_true_alternation': g_alt},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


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
