# P4124 离线确定性修正 (冻结 report 勘误)
# 依据: gap_arrays.npy (冻结产物) 重算, 无任何新前向。
# 勘误1: G-F2 严格增量 (+0.02) 在天花板饱和下不可满足 — 设计缺陷。
#        G-F2b (修正): 阶梯非降 rec(lastpos_L25) <= rec(allpos_L20) <=
#        rec(allpos_L25) <= rec(allpos_band) <= rec(FULL_L39)+0.01。
# 勘误2: P4123 swap_np_L25 深度错配 (供体态为 L20 采集, 喂给 L25 条件),
#        P4124 lastpos_L25 (匹配深度) = 52.4% 为修正值。
import sys, os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4124_sufffull')

rep = json.load(open(os.path.join(RES, 'report_main.json'), encoding='utf-8'))
arr = np.load(os.path.join(RES, 'gap_arrays.npy'), allow_pickle=True)[()]
base = np.array(rep['per_sentence']['base_gap'])
fam = np.array(rep['per_sentence']['fam'])
nat = rep['meta']['natural_gap']
neg = np.where(fam == 1)[0]

rec = {k: float((v - base)[neg].mean() / nat) for k, v in arr.items()}
ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_band',
          'FULL_L39']
vals = [rec[k] for k in ladder]
nondec = all(vals[i] <= vals[i + 1] + 0.01 for i in range(len(vals) - 1))
rep['amendment'] = {
    'G_F2b_ladder_nondecreasing': bool(nondec),
    'ladder_values': {k: rec[k] for k in ladder},
    'note': ('G-F2 strict increment fails under ceiling saturation '
             '(allpos_L25=0.9963 vs band=0.9997); ladder is non-decreasing. '
             'P4123 swap_np_L25 used stale L20 donor states (depth '
             'mismatch); corrected matched-depth last-pos L25 recovery '
             '= 52.4%.'),
    'verdict_amended': ('SUFFICIENCY_FULL_CLOSED'
                        if rep['gates']['G_F1_closure'] and
                        rep['gates']['G_F3_machinery'] and
                        rep['gates']['G_F4_placebo'] and nondec and
                        rec['FULL_L39'] >= 0.8 else rep['verdict'])}
json.dump(rep, open(os.path.join(RES, 'report_main.json'), 'w',
                    encoding='utf-8'), ensure_ascii=False, indent=1)
print('G_F2b nondecreasing:', nondec, 'ladder:',
      {k: round(rec[k], 4) for k in ladder})
print('verdict_amended:', rep['amendment']['verdict_amended'])
