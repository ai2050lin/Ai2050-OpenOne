# D4 两账脱钩 —— T 线毕业考试离线裁决 (零新采集, 纯 CPU)
# PREREG: tests/glm5/result/d4_twoladger_adjud/PREREG_v1.md
# 预测源: research/glm5/docs/previews/THEORY_COMPOSITION_v1.md §3 D4 行 (2026-12-12)
# 数据源: tests/gpt5/result/p3984_d21_crossdomain/report.json (冻结, sha 见 FREEZE)
#         tests/gpt5/result/p3985_d22_attrib_grad/report.json (冻结)
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'd4_twoladger_adjud')

R84 = os.path.join(ROOT, 'tests', 'gpt5', 'result', 'p3984_d21_crossdomain',
                   'report.json')
R85 = os.path.join(ROOT, 'tests', 'gpt5', 'result', 'p3985_d22_attrib_grad',
                   'report.json')


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run():
    r84 = json.load(open(R84, encoding='utf-8'))
    r85 = json.load(open(R85, encoding='utf-8'))
    dom = r84['domains']
    # 冻结数值直接读取 (禁手调; 预算容差 ±0.05 只进比较, 不改数据)
    fg = {d: float(dom[d]['fgain_rate']) for d in ('NEUTRAL', 'ISA_A',
                                                   'ISA_B')}
    fu = {d: float(dom[d]['fuall_rate']) for d in ('NEUTRAL', 'ISA_A',
                                                   'ISA_B')}
    log(f'frozen rates: fgain={fg} fuall={fu}')

    # G-D4a 补偿残差非零 (主门): ISA 两域回滚反噬差 >= 0.05
    gaps = {d: fg[d] - fu[d] for d in ('ISA_A', 'ISA_B')}
    g_a = bool(all(v >= 0.05 for v in gaps.values()))
    log(f'G-D4a rollback-backfire gaps ISA_A={gaps["ISA_A"]:.4f} '
        f'ISA_B={gaps["ISA_B"]:.4f} (>=0.05) pass={g_a}')

    # G-D4b 功能账 ISA 预算窗 [0.343,0.493] + NEUTRAL 分离 >= 0.20
    in_win = all(0.343 <= fg[d] <= 0.493 for d in ('ISA_A', 'ISA_B'))
    sep = fg['NEUTRAL'] - max(fg['ISA_A'], fg['ISA_B'])
    g_b = bool(in_win and sep >= 0.20)
    log(f'G-D4b fgain ISA in [0.343,0.493]={in_win}, '
        f'NEUTRAL sep={sep:.4f} (>=0.20) pass={g_b}')

    # G-D4c 双账方向跨域一致: fuall < fgain 三域全成立
    g_c = bool(all(fu[d] < fg[d]
                   for d in ('NEUTRAL', 'ISA_A', 'ISA_B')))
    log(f'G-D4c fuall<fgain all 3 domains pass={g_c}')

    # G-D4d 补偿账独立性旁证 (P3985 NEUTRAL): ZREST<0 且 FGAIN_ZREST>FGAIN
    zrest = float(r85['rate_ZREST'])
    fzr = float(r85['rate_FGAIN_ZREST'])
    g_d = bool(zrest < 0 and fzr > float(r85['rate_FGAIN']))
    log(f'G-D4d supporting: rate_ZREST={zrest:.4f} (<0), '
        f'rate_FGAIN_ZREST={fzr:.4f} > rate_FGAIN='
        f'{float(r85["rate_FGAIN"]):.4f} pass={g_d}')

    verdict = 'D4_PASS' if (g_a and g_b and g_c) else 'D4_FAIL'
    rep = {
        'phase_slot': 'D4 (T-line graduation exam; 规划名 P4101, 实际取号见 MEMO)',
        'prediction_source': 'THEORY_COMPOSITION_v1 §3 D4 + §5.5 预算条款',
        'inputs': {'p3984': R84, 'p3985': R85},
        'frozen_rates': {'fgain': fg, 'fuall': fu},
        'gates': {'G-D4a': g_a, 'G-D4b': g_b, 'G-D4c': g_c,
                  'G-D4d_supporting': g_d},
        'gaps_isa': gaps,
        'p3985': {'rate_ZREST': zrest, 'rate_FGAIN_ZREST': fzr,
                  'rate_FGAIN': float(r85['rate_FGAIN'])},
        'verdict': verdict,
        'meaning': ('C4a 两账脱钩获证级: 功能账域条件化 (ISA 预算), '
                    '补偿账独立在场且回滚反噬跨域一致'
                    if verdict == 'D4_PASS' else
                    '复合在补偿域同步, γ 解释收窄'),
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    run()
