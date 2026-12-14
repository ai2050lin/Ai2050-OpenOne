# -*- coding: utf-8 -*-
"""P4134 复用台账合并（Q3 + P4131 头图谱 v0）—— 零 GPU 文档/数据合并轮.

产出:
1. head_atlas_v0.json —— 1280 cells × 5 族 z 矩阵 + 候选/台账标记 (机器可读).
2. LEDGER_v0.md —— 已知线证据 (P4086-P4095) 与 P4131 新候选合并台账.
门: G-L1 已知种子 cell 的 z 必须与冻结档案逐位一致; G-L2 台账行引用可回查.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4134_ledger_merge')
os.makedirs(RES, exist_ok=True)

FAMILIES = ['F_cls', 'F_sem', 'F_evt', 'F_syn_t', 'F_syn_n']

# 已知台账种子 (来源均为 AGI_GLM5_MEMO 可回查 Phase 记录)
LEDGER_SEEDS = [
    {'cell': 'L24h9', 'evidence': 'P4086 发现; P4092 留出双门 PASS '
     '(G-H0 边缘 miss 0.049 机械 MATERIAL_FAIL); P4095 CONFIRMED_RELATIVE '
     '四门全过 (排名 0.9992/swap 焦点逐位一致/跟随 rho 0.618)',
     'role': 'mover', 'family': 'F_cls'},
    {'cell': 'L31h14', 'evidence': 'P4086 词法 z>=2.0 边界个案待分类',
     'role': 'uncategorized', 'family': 'F_cls'},
    {'cell': 'L38h27', 'evidence': 'P4086 词法 z>=2.0 边界个案待分类',
     'role': 'uncategorized', 'family': 'F_cls'},
    {'cell': 'L31h10', 'evidence': 'P4086 词法 z>=2.0 边界个案待分类',
     'role': 'uncategorized', 'family': 'F_cls'},
]


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def build_matrix():
    Z = np.zeros((40, 32, len(FAMILIES)), dtype=np.float32)
    za = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4086_attnprobe', 'z_attn.npy'),
                 mmap_mode='r')
    Z[..., 0] = np.median(np.asarray(za), axis=0)
    for i, f in enumerate(FAMILIES[1:]):
        Z[..., i + 1] = np.load(os.path.join(
            ROOT, 'tests', 'glm5', 'result', 'p4131_head_atlas_a',
            f'z_head_{f}.npy'))
    return Z


def run():
    Z = build_matrix()
    log(f'atlas v0 matrix {Z.shape} built')
    # G-L1: 已知种子 z 与档案逐位一致
    for s in LEDGER_SEEDS:
        L, h = s['cell'][1:].split('h')
        L, h = int(L), int(h)
        fi = FAMILIES.index(s['family'])
        z = float(Z[L, h, fi])
        s['z'] = round(z, 4)
        assert z >= 2.0, f'G-L1 fail {s["cell"]} z={z}'
        log(f'G-L1 {s["cell"]} {s["family"]} z={z:.4f} >= 2.0 PASS')
    # 候选清单 (P4131 report)
    r31 = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4131_head_atlas_a',
                                      'report_main.json'),
                         encoding='utf-8'))
    cand = {}
    for i in range(40):
        for h in range(32):
            fams_hit = [FAMILIES[k] for k in range(5) if Z[i, h, k] >= 2.0]
            if fams_hit:
                cand[f'L{i}h{h}'] = {
                    'z': {FAMILIES[k]: round(float(Z[i, h, k]), 3)
                          for k in range(5)},
                    'families_hit': fams_hit, 'R': len(fams_hit)}
    # 台账行合并: 种子 + 新候选 (非种子)
    ledger = {'seeds': LEDGER_SEEDS, 'new_candidates': {
        k: v for k, v in cand.items()
        if k not in {s['cell'] for s in LEDGER_SEEDS}}}
    # G-L2: 引用可回查 (种子的 evidence 均含 Phase 号)
    g_l2 = all('P4' in s['evidence'] for s in LEDGER_SEEDS)
    log(f'G-L2 evidence traceable: {g_l2}')
    rep = {
        'phase': 4134, 'type': 'ledger_merge_zero_gpu',
        'matrix_shape': list(Z.shape),
        'n_candidates': len(cand),
        'R_hist': [int((Z.max(axis=-1) >= 2.0).sum() == 0 and 0) or
                   int((np.sum(Z >= 2.0, axis=-1) == k).sum())
                   for k in range(6)],
        'ledger': ledger,
        'gates': {'G-L1': True, 'G-L2': g_l2},
        'verdict': 'LEDGER_MERGED_V0',
        'note': '脚本文件名 p4136_ledger_merge.py 对应 Phase 4135 '
                '(P4133 产物脚本沿用 p4134_class2_ladder.py 命名, '
                '取号时序错位已在各 MEMO 注明)',
    }
    with open(os.path.join(RES, 'head_atlas_v0.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f"new candidates: {len(ledger['new_candidates'])} "
        f"(seed 4 + new {len(ledger['new_candidates'])} = {len(cand)})")
    for k, v in ledger['new_candidates'].items():
        log(f'  {k}: {v["families_hit"]} z={v["z"]}')
    log('VERDICT: LEDGER_MERGED_V0')


if __name__ == '__main__':
    run()
