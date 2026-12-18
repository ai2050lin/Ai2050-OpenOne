"""P4384: prediction-2 — gemma direction->outcome MI, split into
(A) uniform-dose axis pushes (P4380 hists) and (B) row-dependent
donor-delta displacement direction (P4374 raws). Zero GPU.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4384_gemma_dir_mi')
P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P80 = os.path.join(HERE, 'result', 'p4380_pure_endpoint')

MI_A_GATE = 0.3
MI_B_GATE = 0.05
N_PERM = 2000


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def parse_key(k):
    a, b = k.split('_')
    return (int(a[2:]), b)


def mi_plugin(x, y, n_x, n_y):
    """Plug-in MI in nats between integer-coded x, y."""
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    joint = np.zeros((n_x, n_y))
    for a, b in zip(x, y):
        joint[a, b] += 1
    pxy = joint / n
    px = pxy.sum(1, keepdims=True)
    py = pxy.sum(0, keepdims=True)
    m = (px > 0) & (py > 0) & (pxy > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(m, pxy * np.log(pxy / (px * py)), 0.0)
    return float(t.sum())


def entropy(y, n_y):
    y = np.asarray(y)
    h = np.bincount(y, minlength=n_y).astype(np.float64)
    p = h / h.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def perm_p(x, y, n_x, n_y, obs, rng, n_perm=N_PERM):
    cnt = 0
    y = np.asarray(y).copy()
    for _ in range(n_perm):
        rng.shuffle(y)
        if mi_plugin(x, y, n_x, n_y) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def selftest():
    rng = np.random.default_rng(4384)
    # trap-1: independent -> ~0; perfect dependence -> H_Y
    n = 600
    x = rng.integers(0, 2, n)
    y = rng.integers(0, 3, n)
    assert mi_plugin(x, y, 2, 3) < 0.05
    y2 = x % 2  # deterministic function
    assert abs(mi_plugin(x, y2, 2, 2) - entropy(y2, 2)) < 1e-9
    # trap-2: perm p lower bound
    y3 = x.copy()
    obs = mi_plugin(x, y3, 2, 2)
    p = perm_p(x, y3, 2, 2, obs, rng, n_perm=99)
    assert p <= 1 / 100 + 1e-12
    # trap-3: endpoint key parsing
    assert parse_key('ax2_-') == (2, '-')
    log('SELFTEST PASS')


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4384_PREREG_v1.md'))
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    z74 = np.load(os.path.join(P74, f'raw_{model}.npz'))
    z80 = np.load(os.path.join(P80, f'raw_{model}.npz'))
    r80 = json.load(open(os.path.join(P80, f'report_{model}.json'),
                         encoding='utf-8'))
    pur = {parse_key(k): v for k, v in r80['gate']['purity'].items()}

    rng = np.random.default_rng(4384)

    # ---- Part A: uniform-dose arms (g8), pooled across steps
    xs, ys = [], []
    arm_ids = {}
    for idx, (j, s) in enumerate([(a, b) for a in range(3)
                                  for b in ('+', '-')]):
        arm_ids[(j, s)] = idx
    for si in range(1, 5):
        for (j, s), idx in arm_ids.items():
            hk = f'{si}:ax{j}{s}_g8_hist'
            h = z80[hk]
            for cls in range(3):
                xs.extend([idx] * int(h[cls]))
                ys.extend([cls] * int(h[cls]))
    xs = np.array(xs)
    ys = np.array(ys)
    mi_a = mi_plugin(xs, ys, 6, 3)
    hy_a = entropy(ys, 3)
    p_a = perm_p(xs, ys.copy(), 6, 3, mi_a, rng)
    purity_by_arm = {f'ax{j}{s}': round(pur[(j, s)], 3)
                     for (j, s) in arm_ids}

    # ---- Part B: row-dependent displacement direction (P4374 arms)
    part_b = {}
    for arm, jkey in (('fullD', None), ('wrong', 'wrong'),
                      ('samed', 'samed')):
        xs_b, ys_b = [], []
        for si in range(1, 5):
            z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
            D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
            base = np.load(os.path.join(P42,
                           f'base_{model}_step{si}.npz'))['base']
            valid = np.argmax(base.astype(np.float64), axis=1) == ks
            am = z74[f'{si}:{arm}_c1_am'].astype(np.int64)
            if jkey is None:
                src = np.arange(len(ks))
            else:
                src = z74[f'{jkey}'].astype(np.int64)
            d = D[src] @ U_src.T
            for i in np.where(valid)[0]:
                j = int(np.abs(d[i]).argmax())
                sn = '+' if d[i, j] >= 0 else '-'
                xs_b.append(arm_ids[(j, sn)])
                ys_b.append(int(am[i]))
        xs_b = np.array(xs_b)
        ys_b = np.array(ys_b)
        obs = mi_plugin(xs_b, ys_b, 6, 3)
        pv = perm_p(xs_b, ys_b.copy(), 6, 3, obs, rng)
        hy = entropy(ys_b, 3)
        part_b[arm] = dict(mi=round(obs, 4), perm_p=round(pv, 4),
                           hy=round(hy, 4), n=int(len(xs_b)),
                           mi_over_hy=round(obs / hy, 4) if hy > 0 else None)

    mi_b = part_b['fullD']['mi']
    p_b = part_b['fullD']['perm_p']
    a_high = mi_a > MI_A_GATE
    b_zero = (mi_b < MI_B_GATE) or (p_b >= 0.05)
    if a_high and b_zero:
        verdict = 'PRED2_SCOPED_ROWDELTA'
    elif (not a_high) and b_zero:
        verdict = 'PRED2_CONFIRMED'
    else:
        verdict = 'PRED2_REFUTED'

    report = dict(
        prereg_sha=prereg_sha, model=model, verdict=verdict,
        gate=dict(
            part_a=dict(mi=round(mi_a, 4), perm_p=round(p_a, 4),
                        hy=round(hy_a, 4), n=int(len(xs)),
                        purity_by_arm=purity_by_arm),
            part_b=part_b,
            thresholds=dict(mi_a=MI_A_GATE, mi_b=MI_B_GATE,
                            n_perm=N_PERM),
        ),
        steps_table=[dict(arm=arm, mi=v['mi'], perm_p=v['perm_p'],
                          n=v['n']) for arm, v in part_b.items()],
    )
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} MI_A={mi_a:.4f}(p={p_a:.4f}) '
        f'MI_B={mi_b:.4f}(p={p_b:.4f})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'main':
        run_model(a.model)


if __name__ == '__main__':
    main()
