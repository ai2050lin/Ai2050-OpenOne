# perm_utils — 符号翻转配对置换检验公共函数 (P4124 沉淀)
# 背景: P4122/P4123 门内手写 sign-flip 置换两次复发 abs 折叠 bug
# (|perm| 折叠在同号 diff 时 null≡obs, 单侧 p 退化为 1.0)。
# 纪律: 禁止门内内联手写置换; 一律 import 本模块。
# 口径:
#   upper: p = P(null >= obs),  null = mean(sign*delta)   (备择: delta 均值>0)
#   lower: p = P(null <= obs)                              (备择: delta 均值<0)
#   two_sided: p = P(|null| >= |obs|)
import numpy as np


def signflip_perm_p(deltas, n_perm=1000, seed=0, tail='upper',
                    two_sided=False):
    """配对符号翻转置换检验. deltas: 1-D float array (配对差分).
    返回 float p. 禁止对单侧检验使用 abs 折叠 (P4122 教训)."""
    d = np.asarray(deltas, dtype=np.float64).ravel()
    assert d.size > 0, 'empty deltas'
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = signs @ d / d.size
    obs = d.mean()
    if two_sided:
        return float((np.abs(null) >= abs(obs)).mean())
    if tail == 'upper':
        return float((null >= obs).mean())
    if tail == 'lower':
        return float((null <= obs).mean())
    raise ValueError(f'bad tail: {tail}')


def bootstrap_ci(deltas, stat=np.mean, n_boot=2000, seed=0, ci=0.95):
    """百分位 bootstrap CI. 返回 (lo, hi, point)."""
    d = np.asarray(deltas, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    stats = stat(d[idx], axis=1)
    a = (1.0 - ci) / 2.0
    return (float(np.percentile(stats, 100 * a)),
            float(np.percentile(stats, 100 * (1 - a))),
            float(stat(d)))


def run_selftest():
    # trap-A: 全正差分 -> upper 显著, lower 不显著
    d = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    pu = signflip_perm_p(d, seed=1)
    pl = signflip_perm_p(d, seed=1, tail='lower')
    assert pu <= 0.05, pu
    assert pl >= 0.5, pl
    # trap-B (P4122 回归 trap): 同号差分单侧 upper 禁止退化为 1.0
    assert pu < 0.5, f'abs-fold regression: upper p={pu}'
    # trap-C: 零均值对称 -> 双侧不显著
    dz = np.array([1.0, -1.0, 2.0, -2.0, 1.5, -1.5, 0.5, -0.5])
    pz = signflip_perm_p(dz, seed=2, two_sided=True)
    assert pz >= 0.5, pz
    # trap-D: 全负差分 -> lower 显著
    dn = -d
    pn = signflip_perm_p(dn, seed=3, tail='lower')
    assert pn <= 0.05, pn
    # trap-E: bootstrap CI 覆盖点估计
    lo, hi, pt = bootstrap_ci(d, seed=4)
    assert lo <= pt <= hi
    # trap-F: 确定性 (同 seed 同结果)
    assert signflip_perm_p(d, seed=7) == signflip_perm_p(d, seed=7)
    print('perm_utils selftest ALL PASS')


if __name__ == '__main__':
    run_selftest()
