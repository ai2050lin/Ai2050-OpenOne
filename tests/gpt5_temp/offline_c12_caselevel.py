# -*- coding: utf-8 -*-
"""
C12 离线案例级复算 v1（零 GPU，纯 npz 复算）
数据源: tests/gpt5/result/unaided_colour_c12_q4_blockall_v1/scan-raw.npz (5 臂 x 160)
依据: R-MTH-38 (按内容键配对), R-MTH-41 (同源臂 input_ids 逐位一致断言),
      D5/D6 (分布与备择), R-MET-54 (禁跨 slice 混合索引)。
问题（四问，预注册式判据）:
  Q1 逐案恢复: blockALL 的逐案预测色是否与 base 逐案一致 (而非仅聚合一致)?
      判据: 逐案预测色一致率 >= 0.95 => CASE-EXACT-RESTORE;
            聚合一致但逐案 <0.95 => AGGREGATE-ONLY。
  Q2 EL 恢复预测子: blockEL 恢复的案例是否由 base 先验强度 (末位 margin) 预测?
      判据: 恢复组 base margin 中位数 > 未恢复组 + 0.5 且秩相关 rho>=0.3 => PRIOR-STRENGTH-PREDICTS。
  Q3 rnd 对照: blockrndALL 翻转集与 near-k4 翻转集的包含关系 (rnd 是否只增不减)。
  Q4 名词位亏损在 blockALL 下是否持续 (载入侧答案位载体检验, 承接 Phase 3802):
      near-k4 翻转集在 blockALL 臂名词位 margin 轨迹 vs base 同集轨迹。
      判据: blockALL 下该集早期 (L0-5) margin 仍 <0 且晚层未恢复 => LOAD-SURVIVES;
            恢复到接近 base => LOAD-REMOVED。
输出: tests/gpt5/result/unaided_colour_c12_offline_caselevel_v1/
"""
import json, os, collections
import numpy as np

SRC_DIR = 'tests/gpt5/result/unaided_colour_c12_q4_blockall_v1'
OUT_DIR = 'tests/gpt5/result/unaided_colour_c12_offline_caselevel_v1'
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()  # 与 C12 脚本/plan choices 列序一致

def log(m): print(m, flush=True)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log('[1/6] 载入 ...')
    z = np.load(os.path.join(SRC_DIR, 'scan-raw.npz'), allow_pickle=True)
    qs = [json.loads(l) for l in open(os.path.join(SRC_DIR, 'questions.jsonl'), encoding='utf-8')]
    groups = z['groups'].tolist(); case_ids = z['case_ids'].tolist()
    scores = z['scores'].astype(np.float32)   # (N,11) 末位选择 logits, 列=COLORS 字母序
    proj = z['proj'].astype(np.float32)       # (N,36,11) 名词位逐层投影
    qmap = {(q['group'], q['case_id']): q for q in qs}
    log(f'      N={len(groups)}; arms={sorted(set(groups))}')

    log('[2/6] 内容键配对 (R-MTH-38/41) ...')
    # 全局配对键 = (noun, base_winner, wrong)（rnd 臂 prompt 文本重新生成, 与 near 无共同 input_ids;
    # 实测三臂文本键 (noun,winner,wrong) 100% 共配）。同文本臂间另做 input_ids 逐位一致断言。
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, (g, cid) in enumerate(zip(groups, case_ids)):
        q = qmap[(g, cid)]
        rows[g][(q['noun'], q['base_winner'], q['wrong'])].append(i)
    for g in rows:
        for key in rows[g]:
            rs = rows[g][key]
            if len(rs) > 1:
                if g == 'near-k4-blockrndALL':
                    # rnd 臂重复行 = 独立随机阻断副本 (随机键逐副本不同), 分数应不同; 取首行作配对代表
                    continue
                assert np.allclose(scores[rs[0]], scores[rs[-1]], atol=1e-3), f'{g} 重复行 scores 不一致'
                assert np.allclose(proj[rs[0]], proj[rs[-1]], atol=1e-3), f'{g} 重复行 proj 不一致'
                rows[g][key] = [rs[0]]
    # 同文本臂 input_ids 逐位一致断言 (R-MTH-41)
    def ids_of(g, key):
        return qmap[(g, case_ids[rows[g][key][0]])]['input_ids']
    for gb in ['near-k4-blockALL', 'near-k4-blockEL']:
        for key in rows['near-k4']:
            assert ids_of('near-k4', key) == ids_of(gb, key), f'同文本臂 input_ids 不一致: {key}'
    # base 臂按同一三元组键对齐
    base_by_noun = {k: rs[0] for k, rs in rows['base'].items()}
    ARMS_A = 'near-k4'
    BLOCK_ARMS = ['near-k4-blockALL', 'near-k4-blockEL', 'near-k4-blockrndALL']
    keys = sorted(set(rows[ARMS_A].keys()))
    for gb in BLOCK_ARMS:
        assert set(keys) == set(rows[gb].keys()), f'{gb} 内容键集合与 near-k4 不一致'
    assert set(keys) == set(base_by_noun.keys()), 'base 键覆盖不一致'
    n = len(keys)
    log(f'      唯一内容 {n}; 同源断言通过')

    win, wrong = [], []
    for k in keys:
        win.append(COLORS.index(k[1])); wrong.append(COLORS.index(k[2]))
    win = np.array(win); wrong = np.array(wrong)

    def arm_pred(g):
        if g == 'base':
            idx = [base_by_noun[k] for k in keys]
        else:
            idx = [rows[g][k][0] for k in keys]
        return scores[idx].argmax(-1), idx

    log('[3/6] 末位行为与集合 ...')
    pred = {}; idx_of = {}
    for g in ['base', ARMS_A] + BLOCK_ARMS:
        pred[g], idx_of[g] = arm_pred(g)
    beh = {g: int((pred[g] == win).sum()) for g in pred}
    log(f'      keep_prior 计数 {beh}')

    flip_near = pred[ARMS_A] == wrong
    out = {'n': n, 'keep_prior_counts': beh, 'results': {}}

    # Q1 逐案恢复
    log('[4/6] Q1 逐案恢复 ...')
    same_all = (pred['near-k4-blockALL'] == pred['base']).mean()
    corr_all = (pred['near-k4-blockALL'] == win).mean()
    corr_base = (pred['base'] == win).mean()
    # 逐案 2x2: blockALL correct vs base correct
    ba_c = pred['near-k4-blockALL'] == win; bs_c = pred['base'] == win
    q1 = {'pred_color_agree_rate': round(float(same_all), 4),
          'blockALL_keep_prior': round(float(corr_all), 4),
          'base_keep_prior': round(float(corr_base), 4),
          'both_correct': int((ba_c & bs_c).sum()), 'blockALL_only': int((ba_c & ~bs_c).sum()),
          'base_only': int((~ba_c & bs_c).sum()), 'both_wrong': int((~ba_c & ~bs_c).sum())}
    q1['verdict'] = 'CASE-EXACT-RESTORE' if same_all >= 0.95 else 'AGGREGATE-ONLY'
    out['results']['Q1'] = q1
    log(f'      预测色逐案一致率 {same_all:.3f}; 2x2 {q1["both_correct"]}/{q1["blockALL_only"]}/{q1["base_only"]}/{q1["both_wrong"]} -> {q1["verdict"]}')

    # Q2 EL 恢复预测子: base 末位 margin 强度
    log('[5/6] Q2 EL 恢复预测子 ...')
    s_base = scores[[base_by_noun[k] for k in keys]]
    m_base_last = s_base[np.arange(n), win] - s_base[np.arange(n), wrong]
    s_el = scores[[rows['near-k4-blockEL'][k][0] for k in keys]]
    el_c = s_el.argmax(-1) == win
    rec = flip_near & el_c          # near 错但 EL 恢复
    norec = flip_near & ~el_c       # near 错且 EL 未恢复
    q2 = {'n_flip_near': int(flip_near.sum()), 'EL_recovered': int(rec.sum()), 'EL_not_recovered': int(norec.sum()),
          'base_margin_median_recovered': round(float(np.median(m_base_last[rec])), 4) if rec.any() else None,
          'base_margin_median_not_recovered': round(float(np.median(m_base_last[norec])), 4) if norec.any() else None}
    if rec.any() and norec.any():
        from scipy.stats import pointbiserialr
        x = np.concatenate([np.ones(rec.sum()), np.zeros(norec.sum())])
        y = np.concatenate([m_base_last[rec], m_base_last[norec]])
        r, p = pointbiserialr(x, y)
        q2['point_biserial_r'] = round(float(r), 4); q2['p_value'] = round(float(p), 5)
        gap = q2['base_margin_median_recovered'] - q2['base_margin_median_not_recovered']
        q2['verdict'] = 'PRIOR-STRENGTH-PREDICTS' if (gap > 0.5 and r >= 0.3) else 'NO-PRIOR-PREDICTION'
    else:
        q2['verdict'] = 'INSUFFICIENT-SET'
    out['results']['Q2'] = q2
    log(f'      EL 恢复 {q2["EL_recovered"]}/{q2["n_flip_near"]}; margin 中位数 {q2.get("base_margin_median_recovered")} vs {q2.get("base_margin_median_not_recovered")} -> {q2["verdict"]}')

    # Q3 rnd 对照翻转集包含关系
    flip_rnd = pred['near-k4-blockrndALL'] == wrong
    q3 = {'flip_near': int(flip_near.sum()), 'flip_rnd': int(flip_rnd.sum()),
          'both': int((flip_near & flip_rnd).sum()),
          'rnd_only': int((flip_rnd & ~flip_near).sum()),
          'near_only_recovered_by_rnd_block': int((flip_near & ~flip_rnd).sum())}
    q3['verdict'] = 'RND-SUPERSET' if q3['near_only_recovered_by_rnd_block'] == 0 else 'RND-PARTIAL-OVERLAP'
    out['results']['Q3'] = q3
    log(f'      Q3 {q3} -> {q3["verdict"]}')

    # Q4 名词位轨迹: near 翻转集在 base/near-k4/blockALL/blockEL 下
    log('[6/6] Q4 名词位亏损轨迹 ...')
    def traj(g, sel):
        p = proj[idx_of[g]].transpose(0, 2, 1)  # (n,K,L)
        m = p[np.arange(n), win] - p[np.arange(n), wrong]
        return m[sel]
    sel = flip_near
    q4 = {}
    for g in ['base', ARMS_A, 'near-k4-blockALL', 'near-k4-blockEL']:
        m = traj(g, sel)
        mean = m.mean(0)
        q4[g] = {'mean_L0_5': round(float(mean[:6].mean()), 4),
                 'mean_L6_17': round(float(mean[6:18].mean()), 4),
                 'mean_L18_35': round(float(mean[18:].mean()), 4),
                 'frac_neg_early': round(float((m[:, :6].mean(1) < 0).mean()), 4)}
    load_surv = (q4['near-k4-blockALL']['mean_L0_5'] < 0 and q4['near-k4-blockALL']['mean_L18_35'] < 0)
    load_rm = abs(q4['near-k4-blockALL']['mean_L0_5'] - q4['base']['mean_L0_5']) < 0.15
    q4['verdict'] = 'LOAD-SURVIVES' if load_surv else ('LOAD-REMOVED' if load_rm else 'LOAD-PARTIAL')
    out['results']['Q4'] = q4
    log(f'      Q4 blockALL 早期 {q4["near-k4-blockALL"]["mean_L0_5"]} vs base {q4["base"]["mean_L0_5"]} -> {q4["verdict"]}')

    with open(os.path.join(OUT_DIR, 'c12-caselevel.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = ['# C12 案例级复算 (offline v1, 零 GPU)', '',
             f'n={n} (80 内容 x 2 重复行去重), keep_prior 计数 {json.dumps(beh, ensure_ascii=False)}', '',
             '## Q1 逐案恢复', json.dumps(q1, ensure_ascii=False, indent=1), '',
             '## Q2 EL 恢复预测子 (base 先验强度)', json.dumps(q2, ensure_ascii=False, indent=1), '',
             '## Q3 rnd 对照翻转集', json.dumps(q3, ensure_ascii=False, indent=1), '',
             '## Q4 名词位亏损轨迹 (near 翻转集)', json.dumps(q4, ensure_ascii=False, indent=1)]
    with open(os.path.join(OUT_DIR, 'c12-caselevel.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    log('DONE -> ' + OUT_DIR)

if __name__ == '__main__':
    main()
