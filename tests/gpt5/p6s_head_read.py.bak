# -*- coding: utf-8 -*-
"""P6s (3928): head-level distribution of the gap attention read (L32/36),
reusing p6k machinery unchanged. Descriptive — prereg P6S_HEAD_READ_PREREG_v1.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402

OUT = Path('tests/gpt5/result/p6s_head_read')
BLKS = (32, 36)
N_PERM = 300
SEED = 39281
PR_SPEC = 8          # participation ratio below this = few-head specialist
PR_DIST = 16
RATIO_GATE = 3.0


def head_read(P_b, cond, act, idx, n_perm, rng):
    """Per-head ratio + per-head placement permutation p."""
    Pb = P_b[idx]                                   # (n, H, width)
    cm = np.stack([Pb[i][:, cond[i]].sum(-1) for i in range(len(idx))])
    am = np.stack([Pb[i][:, act[i]].mean(-1) for i in range(len(idx))])
    ratio = cm.mean(0) / np.maximum(am.mean(0), 1e-9)
    n, H, W = Pb.shape
    Ls = [len(c) for c in cond]
    nulls = np.zeros((n_perm, H))
    for k in range(n_perm):
        ms = np.zeros((n, H))
        for i in range(n):
            st = int(rng.integers(cond[i][0], max(W - Ls[i],
                                                  cond[i][0] + 1)))
            ms[i] = Pb[i][:, st:st + Ls[i]].sum(-1)
        nulls[k] = ms.mean(0)
    p = (nulls >= cm.mean(0)[None, :] - 1e-12).mean(0)
    return ratio, p


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = p6k.build_rows(smoke)
    model = Engine()
    try:
        spans = [p6k.spans_for_row(model, r) for r in rows]
        prompts = [r['prompt'] for r in rows]
        P, LG, widths, width = p6k.forward_attn_fixed(model, prompts, BLKS)
    finally:
        model.close()
    rng = np.random.default_rng(SEED)
    res = {}
    for arm in ('STD', 'BLANK', 'INV'):
        idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
        cond = [spans[i]['cond'] for i in idx]
        act = [spans[i]['act'] for i in idx]
        res[arm] = {}
        for b in BLKS:
            ratio, p = head_read(P[b], cond, act, idx, N_PERM, rng)
            heads = [int(h) for h in np.where((ratio >= RATIO_GATE) &
                                              (p < 0.01))[0]]
            pr = float(ratio.sum() ** 2 / max((ratio ** 2).sum(), 1e-9))
            res[arm][str(b)] = dict(
                ratio=[round(float(x), 2) for x in ratio],
                p=[round(float(x), 4) for x in p],
                read_heads=heads, n_read=len(heads),
                pr=round(pr, 1),
                top5=[int(h) for h in np.argsort(-ratio)[:5]])
            print(f'{arm} L{b}: n_read={len(heads)} pr={pr:.1f} '
                  f'top5={res[arm][str(b)]["top5"]}', flush=True)
    # stability + disappearance spectrum
    stab = {}
    for arm in ('STD', 'BLANK'):
        s32 = set(res[arm]['32']['read_heads'])
        s36 = set(res[arm]['36']['read_heads'])
        stab[arm] = round(len(s32 & s36) / max(len(s32 | s36), 1), 3)
    dis = {}
    for h in range(32):
        dis[h] = (res['STD']['32']['ratio'][h] -
                  res['INV']['32']['ratio'][h])
    dis_top5 = sorted(dis, key=dis.get, reverse=True)[:5]
    body = dict(phase=3928, smoke=smoke,
                prereg='research/glm5/docs/P6S_HEAD_READ_PREREG_v1.md',
                per_head=res, jaccard_L32_L36=stab,
                inv_disappear_top5=dis_top5,
                inv_disappear_vals=[round(dis[h], 2) for h in dis_top5])
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'jaccard={stab} inv_top5={dis_top5}', flush=True)
    print('DONE', flush=True)
    return body


def selftest():
    rng = np.random.default_rng(0)
    P = np.zeros((3, 4, 10))
    P[:, :, 5] = 1.0
    ratio, p = head_read(P, [[5], [5], [5]], [[1], [1], [1]],
                         [0, 1, 2], 200, rng)
    assert ratio[0] > 100 and p[0] < 0.05, (ratio, p)
    P2 = np.ones((3, 4, 10)) / 10
    r2, p2 = head_read(P2, [[3], [3], [3]], [[1], [1], [1]],
                       [0, 1, 2], 30, rng)
    assert abs(r2[0] - 1.0) < 0.05, r2
    rows = p6k.build_rows(True)
    assert len(rows) == 40, len(rows)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
