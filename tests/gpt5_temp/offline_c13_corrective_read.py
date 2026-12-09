# -*- coding: utf-8 -*-
"""
C13 离线配对分析 v2：纠错读案例级机制刻画（零 GPU，纯 npz 复算）
数据源: tests/gpt5/result/unaided_colour_c13_q4_bands_v1/scan-raw.npz (160 案例/臂 x 8 臂)
          + questions.jsonl (base_winner / wrong / case_id)
依据: R-MTH-38 (按 case_id 重排配对), R-MTH-41 (同源臂布局断言: near-k4 与 block* 臂
      input_ids 逐位一致, 阻断只改 KV 不改文本), D15 (先扣共同方向/基线对照)。
问题: C13 判决 MAP-SUPERADD 中 B1/B2 负份额 (阻断反而加剧翻转) 被解释为
      "中层纠错读"。本分析在案例级检验该解释的三个可证伪预测:
      P1 (错误载入): near-k4 中最终正确的案例 (集合 C), 其早期层 (L0-5) 名词位
          margin 应为负/低 (错误已被载入), 中层 (L6-17) 修复转正。
      P2 (修复量化): 集合 C 的修复增量 m(L17)-m(L5) 显著大于双错集合 W。
      P3 (因果一致): 同一集合 C 在 blockB0 臂 (错误未载入) 应呈 base 形轨迹
          (无早期亏损), 即纠错需求随载入一同消失。
输出: tests/gpt5/result/unaided_colour_c13_offline_corrective_v1/
      corrective-read.json + corrective-read.md
"""
import json, os, sys, collections
import numpy as np

SRC_DIR = 'tests/gpt5/result/unaided_colour_c13_q4_bands_v1'
OUT_DIR = 'tests/gpt5/result/unaided_colour_c13_offline_corrective_v1'
COLORS = None  # 从 technical/protocol 取, 兜底硬编码与脚本一致
FALLBACK_COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()  # 与 C13 脚本/plan.json choices 列序一致

def log(msg):
    print(msg, flush=True)

def load():
    z = np.load(os.path.join(SRC_DIR, 'scan-raw.npz'), allow_pickle=True)
    qs = [json.loads(l) for l in open(os.path.join(SRC_DIR, 'questions.jsonl'), encoding='utf-8')]
    groups = z['groups'].tolist()
    case_ids = z['case_ids'].tolist()
    scores = z['scores'].astype(np.float32)      # (N, K) 末位 logits
    proj = z['proj'].astype(np.float32)          # (N, 36, K) 名词位逐层投影
    return z, qs, groups, case_ids, scores, proj

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log('[1/6] 载入 npz 与 questions ...')
    z, qs, groups, case_ids, scores, proj = load()

    # 全局 COLORS 顺序: 以 QUESTIONS 内 base_winner/wrong 都能命中的顺序校验兜底表
    global COLORS
    COLORS = FALLBACK_COLORS
    sample_winners = {q['base_winner'] for q in qs} | {q['wrong'] for q in qs}
    missing = sample_winners - set(COLORS)
    if missing:
        # 尝试从 technical.json 找 colors
        tech_p = os.path.join(SRC_DIR, 'technical.json')
        if os.path.exists(tech_p):
            tech = json.load(open(tech_p, encoding='utf-8'))
            def find_colors(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if k in ('colors', 'COLORS') and isinstance(v, list) and len(v) == 11:
                            return v
                        r = find_colors(v)
                        if r: return r
                elif isinstance(o, list):
                    for v in o:
                        r = find_colors(v)
                        if r: return r
                return None
            c = find_colors(tech)
            if c: COLORS = [str(x) for x in c]
    missing = sample_winners - set(COLORS)
    assert not missing, f'COLORS 顺序无法确定, 缺失 {missing}'
    log(f'      COLORS = {COLORS}')

    N, L, K = proj.shape
    log(f'      N={N} L={L} K={K}')

    # 索引: 组 -> 内容键 -> [row,...]; 内容键 = input_ids 元组 (near/block 同源)
    log('[2/6] 构建内容键索引; 去重并断言重复行一致 (R-MTH-41/R-MTH-38) ...')
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    qmap = {(q['group'], q['case_id']): q for q in qs}  # 按 (组,case_id) 映射, 不依赖行序 (实测两文件行序错位)
    for i, (g, cid) in enumerate(zip(groups, case_ids)):
        rows[g][tuple(qmap[(g, cid)]['input_ids'])].append(i)
    for g in rows:
        for key in rows[g]:
            rs = rows[g][key]
            if len(rs) > 1:
                assert np.allclose(scores[rs[0]], scores[rs[-1]], atol=1e-3), f'{g} 重复行 scores 不一致'
                assert np.allclose(proj[rs[0]], proj[rs[-1]], atol=1e-3), f'{g} 重复行 proj 不一致'
                rows[g][key] = [rs[0]]
    # base 臂 prompt 与 near 不同 (教学语境), 按 (noun, frame) 对齐
    base_by_nf = {}
    for key, rs in rows['base'].items():
        q = qmap[("base", case_ids[rs[0]])]
        base_by_nf[q['noun']] = rs[0]
    ARMS_A = 'near-k4'; ARMS_B = ['near-k4-blockB0','near-k4-blockB1','near-k4-blockB2',
                                   'near-k4-blockB3','near-k4-blockB4','near-k4-blockB5']
    keys_near = set(rows[ARMS_A].keys())
    for gb in ARMS_B:
        assert keys_near == set(rows[gb].keys()), f'{gb} 内容键集合与 near-k4 不一致'
    nf_near = {qmap[(ARMS_A, case_ids[rows[ARMS_A][k][0]])]['noun'] for k in keys_near}
    assert nf_near == set(base_by_nf.keys()), 'base noun 覆盖不一致'
    log(f'      唯一内容案例 {len(keys_near)}; 同源键集断言通过 (6 臂), base 按 noun 对齐')
    n_content = len(keys_near)

    # 案例 -> 正确/错误色索引 (跨臂一致, 按 near-k4 定义)
    ckeys = sorted(keys_near)
    win_idx, wrong_idx = [], []
    for key in ckeys:
        q = qmap[(ARMS_A, case_ids[rows[ARMS_A][key][0]])]
        win_idx.append(COLORS.index(q['base_winner']))
        wrong_idx.append(COLORS.index(q['wrong']))
    win_idx = np.array(win_idx); wrong_idx = np.array(wrong_idx)
    nc = len(ckeys)

    def arm_idx(g):
        if g == 'base':
            return [base_by_nf[qmap[(ARMS_A, case_ids[rows[ARMS_A][k][0]])]['noun']] for k in ckeys]
        return [rows[g][k][0] for k in ckeys]

    log('[3/6] 末位行为: 各臂正确数 ...')
    beh = {}
    for g in ['base', ARMS_A] + ARMS_B:
        pred = scores[arm_idx(g)].argmax(-1)
        beh[g] = int((pred == win_idx).sum())
    log(f'      {beh}')

    # 集合定义 (以 near-k4 vs blockB2 末位行为为准; B2 阻断 flip=1.000 -> C 集最大)
    pred_near = scores[arm_idx(ARMS_A)].argmax(-1)
    pred_b2 = scores[arm_idx('near-k4-blockB2')].argmax(-1)
    set_C = np.where((pred_near == win_idx) & (pred_b2 != win_idx))[0]  # 纠错依赖案例
    set_W = np.where((pred_near != win_idx) & (pred_b2 != win_idx))[0]  # 双错案例
    set_R = np.where((pred_near != win_idx) & (pred_b2 == win_idx))[0]  # 阻断反救 (应≈0)
    log(f'      |C|纠错依赖={len(set_C)}  |W|双错={len(set_W)}  |R|阻断反救={len(set_R)}')

    def margin_traj(g, sel):
        """名词位 margin m(l)=proj[winner,l]-proj[wrong,l], 案例 x 层 (R-MET-54: 禁跨 slice 混合索引)"""
        idx = arm_idx(g)
        p = proj[idx].transpose(0, 2, 1)  # (nc, K, L)
        wv = p[np.arange(nc), win_idx]    # 相邻高级索引 -> (nc, L)
        wrv = p[np.arange(nc), wrong_idx]  # (nc, L)
        m = wv - wrv
        return m[sel]  # (ns, L)

    log('[4/6] margin 轨迹提取 ...')
    mC = {g: margin_traj(g, set_C) for g in ['base', ARMS_A, 'near-k4-blockB0', 'near-k4-blockB2']}
    mW = {g: margin_traj(g, set_W) for g in [ARMS_A, 'near-k4-blockB2']}
    mR = {g: margin_traj(g, set_R) for g in [ARMS_A, 'near-k4-blockB2']} if len(set_R) else {}

    out = {'colors': COLORS, 'n_cases_total': nc,
           'layout_pairs_checked': n_content,
           'behaviour_correct_counts': beh,
           'sets': {'C_corrective_dependent': len(set_C),
                    'W_wrong_both': len(set_W),
                    'R_rescued_by_blockB2': len(set_R)},
           'trajectories': {}, 'summary': {}}

    def traj_stats(m):
        mean = m.mean(0)  # (L,)
        return {'mean_per_layer': [round(float(x), 4) for x in mean],
                'mean_L0_5': round(float(mean[:6].mean()), 4),
                'mean_L6_17': round(float(mean[6:18].mean()), 4),
                'mean_L18_35': round(float(mean[18:].mean()), 4),
                'repair_L17_minus_L5': round(float(mean[17] - mean[5]), 4),
                'first_positive_layer': int(np.argmax(mean > 0)) if (mean > 0).any() else None,
                'frac_neg_early_L0_5': round(float((m[:, :6].mean(1) < 0).mean()), 4)}

    log('[5/6] 统计汇总 ...')
    for g, m in mC.items():
        out['trajectories'][f'C/{g}'] = traj_stats(m)
    for g, m in mW.items():
        out['trajectories'][f'W/{g}'] = traj_stats(m)
    for g, m in mR.items():
        out['trajectories'][f'R/{g}'] = traj_stats(m)

    # 预注册式判据
    s = out['summary']
    tC = out['trajectories']['C/near-k4']; tW = out['trajectories']['W/near-k4']
    tC0 = out['trajectories']['C/near-k4-blockB0']; tCb2 = out['trajectories']['C/near-k4-blockB2']
    s['P1_error_loaded'] = bool(tC['frac_neg_early_L0_5'] >= 0.6 and tC['mean_L0_5'] < 0)
    s['P2_repair'] = bool(tC['repair_L17_minus_L5'] > tW['repair_L17_minus_L5'] + 0.5)
    s['P3_no_error_when_B0_blocked'] = bool(
        tC0['mean_L0_5'] > tC['mean_L0_5'] + 0.5 and tC0['frac_neg_early_L0_5'] < tC['frac_neg_early_L0_5'])
    s['P3_detail'] = {'C_blockB0_mean_L0_5': tC0['mean_L0_5'], 'C_near_mean_L0_5': tC['mean_L0_5'],
                      'C_blockB2_mean_L0_5': tCb2['mean_L0_5']}
    s['repair_values'] = {'C_near': tC['repair_L17_minus_L5'], 'W_near': tW['repair_L17_minus_L5'],
                          'C_blockB0': tC0['repair_L17_minus_L5']}
    s['verdict_note'] = ('P1/P2/P3 全部成立 => 中层纠错读机制在案例级成立: '
                         '早期载入读把 rival 色写入名词位几何, B1/B2 中层读取将其纠正; '
                         '阻断 B0 则错误与纠错需求同时消失 (P3)。')

    log('[6/6] 落盘 ...')
    with open(os.path.join(OUT_DIR, 'corrective-read.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = ['# C13 纠错读案例级配对分析 (offline v1, 零 GPU)',
             '',
             f"案例总数 {nc} | 集合: C(纠错依赖)={len(set_C)}, W(双错)={len(set_W)}, R(阻断反救)={len(set_R)}",
             f"末位正确数: {json.dumps(beh, ensure_ascii=False)}",
             '',
             '| 集合/臂 | m(L0-5) | m(L6-17) | 修复量 m17-m5 | 首个正层 | 早期亏损占比 |',
             '|---|---|---|---|---|---|']
    for k, t in out['trajectories'].items():
        lines.append(f"| {k} | {t['mean_L0_5']} | {t['mean_L6_17']} | {t['repair_L17_minus_L5']} | {t['first_positive_layer']} | {t['frac_neg_early_L0_5']} |")
    lines += ['', '## 判据', json.dumps(s, ensure_ascii=False, indent=1)]
    with open(os.path.join(OUT_DIR, 'corrective-read.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    log('DONE -> ' + OUT_DIR)

if __name__ == '__main__':
    main()
