# -*- coding: utf-8 -*-
"""把 Qwen3-14B 的五条规则写入 data/rules/ledger.json（规则账本 R-MTH-32 的三道闸）。

  1. 写前先落备份 data/rules/ledger.json.bak_pre_q14_20261130
  2. 新条目编号由账本现算：各前缀最大号加一
  3. 同号条目主题不同就中止（那是撞号，不是更新）

每条规则的数字都能回查到运行、回执与逐题文件。14B 的规则各自在 scope 里写明模型快照，
账本顶部的 model_scope 同步改成两个模型的说明。本脚本不跑模型、不联网。

用法（仓库根目录）：
  python -B tools/rules_ingest_q14_20261130.py            # 预演，只打印将要新增的编号
  python -B tools/rules_ingest_q14_20261130.py --apply
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'data' / 'rules' / 'ledger.json'
BACKUP = ROOT / 'data' / 'rules' / 'ledger.json.bak_pre_q14_20261130'
SNAP = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
MODEL = 'Qwen3-14B'

# 运行与回执（逐字取自研究记录与中心回执文件）
RUN_PANEL = 'routine-run-ss287sjf-1796043424863629100'
RECEIPT_PANEL = '6781a542f314e4c456e0d7463a7e85df438c0b0d28b8b7ba24c88323543ef1e4'
RUN_BOUNDARY = 'q14-u16269-status-boundary-failure-v1'
RECEIPT_BOUNDARY = '2c1e3fdc9bd1d1cd734e0d89f560985fd04064c9d6502177f65b244a48e3044b'
RUN_DOSE = 'q14-16269-roles-f16be295-dose-v2-calibration'
RECEIPT_DOSE = '7446ff012d1cb6d6376b2fccda16583d5550179183c21b7df1ac25377d0a14e8'
RUNS_C022 = [
    ('c022-genus-rank-validation-3599-v1-chunk_a', 'e6c5cf90f6ef156f5663c8100f049c707ef8d0cb4af9ad069966f32d279fcce1'),
    ('c022-genus-rank-validation-3599-v1-chunk_b', '107797a86e5830f5c465c1f9712074086f746575abb1ea963e2ffb0fbc74e905'),
    ('c022-genus-rank-validation-3599-v1-score', 'beff698f951836f63362f5c4753eedf6f88e78d7592beb7249c8c06802bb837a'),
]

NEW = [
    {
        'prefix': 'R-MLP', 'domain': 'mlp', 'topic': 'B39/U16269 单元增量能否预测状态分差变化',
        'title': '单个 MLP 单元的实测激活变化对换答分差无额外预测力',
        'claim': '第 39 块 U16269 的实测激活变化 ΔA 加入前缀特征后，能改善对状态失效题首 token「备选减绿」分差变化的预测。',
        'status': 'refuted', 'confidence': 'high',
        'criterion': '两种正文相对前缀 MAE 至少改善 10%，配对改善的 95% 区间下界大于零，且胜过等维的换家族对照。三项都没达到即否证。',
        'measure': {
            'S3_交接': {'n_pairs': 96, 'mae_prefix': 5.041, 'mae_add_unit': 5.024, 'mae_swapped_family_unit': 4.973,
                     'unit_gain': '+0.33%', 'ci95': '[-0.048, 0.082]'},
            'S4_核对': {'n_pairs': 96, 'mae_prefix': 7.081, 'mae_add_unit': 7.105, 'mae_swapped_family_unit': 7.108,
                     'unit_gain': '-0.35%', 'ci95': '[-0.069, 0.017]'},
            'failures_with_backup_not_exceeding_green': '154/157',
            'ridge_alpha': 1,
        },
        'evidence': [{'phase': '3646', 'script': 'tests/gpt5/b39_status_boundary_diagnostic.py',
                       'data': 'tests/gpt5/result/status_boundary_failure_v1/conclusion.json', 'model': MODEL,
                       'run': RUN_BOUNDARY, 'receipt_sha256': RECEIPT_BOUNDARY,
                       'note': '旧面板 96 家族拟合，新面板 96 家族 192 对评价；CPU 复算，无新增前向'}],
        'retest': {'status': 'block', 'count': 1,
                   'note': '限定于线性对照、末输入位、这一个单元。其他单元、非线性交互、早层或其他位置未测，口径变了可以另开新规则。'},
        'why': '读得出不等于用得上：单元在两种状态下确有响应，但它携带的信息已被前缀里可见的状态、颜色、长度、位置与角色先后关系覆盖。'
               '继续给这一个单元加题不能改变结论。',
        'keywords': ['14B', 'U16269', '单元增量', '换答', '分差', 'MAE', '状态失效', '线性对照'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': 'Qwen3-14B 原生 BF16；S3 交接 / S4 核对各 96 家族 192 对；四种正文合计 768 题',
                  'protocol': '末输入位首 token 颜色别名 logsumexp 分差；岭回归 α=1；按正文抽家族 4000 次的自助区间'},
    },
    {
        'prefix': 'R-MLP', 'domain': 'mlp', 'topic': '早层分项差预测 B39/U5605 句式间活动变化',
        'title': '同属早层 G/U 差可预测 B39/U5605 的活动变化',
        'claim': '同一物种在 B28、B38 的早层 G/U 投影差，经岭回归可以预测 B39/U5605 在未见属、未见句式下的原生活动变化。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': 'C 对每个对照至少降低 20% MAE，三项配对误差差值的单侧同时下界均高于零，稳健倒序精确率与召回率各至少 50%。',
        'measure': {
            'n_genera': 96, 'n_items': 192,
            'mae': {'A_共同仿射': 0.03604, 'B_共同位移': 0.04667, 'C_同属早层差': 0.01094, 'D_等长错属': 0.05839},
            'mae_reduction_vs_A_B_D': ['69.65%', '76.56%', '81.27%'],
            'spearman_C': 0.9623, 'reversal_precision': '229/229', 'reversal_recall': '229/292',
            'robust_reversal_rate': {'point': '292/3235 = 9.03%', 'ci95_one_sided': '[5.22%, 13.72%]'},
        },
        'evidence': [{'phase': '3600', 'script': 'tests/gpt5/run_c022_genus_rank_validation.py',
                      'data': 'tests/gpt5/result/c022_goodfire_paired_frame_rank_audit_v1/prospective/execution/score/conclusion.json',
                      'model': MODEL, 'note': '预测门通过；稳定倒序率门未过（点估计 9.03% 低于 10%，分级待定）'}]
        + [{'phase': '3600', 'script': '-', 'data': '-', 'model': MODEL, 'run': r, 'receipt_sha256': s,
            'note': '正式私有运行与 SHA-256 回执'} for r, s in RUNS_C022],
        'retest': {'status': 'block', 'count': 1,
                   'note': '限于本快照、两种原句式、末输入位与这一个单元；预测时已知博物馆句式的 B39 起点。只是对应关系，未建立因果边。'},
        'why': '同属变化携带统一校正与等长错属都给不出的预测信息，可作为两图谱之间的一条条件化预测边；'
               '但倒序率只有 9.03%，排序总体稳定，不能据此说句式改变会重排属的次序。',
        'keywords': ['14B', 'U5605', 'C022', '早层', 'G/U', '岭回归', '句式', '倒序', 'MAE'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '96 个未见属、192 道同种同长题，博物馆与野外指南两种原句式',
                  'protocol': 'B28/B38 早层 G/U 投影差的岭回归预测野外指南句式下的 B39 原生乘积'},
    },
    {
        'prefix': 'R-MET', 'domain': 'measurement', 'topic': '状态失效换答由色名决定',
        'title': '配平面板上的换答几乎只朝「绿」发生',
        'claim': '在角色、标签、颜色与记录位置全部配平的状态面板上，Qwen3-14B 的失效句是否改答备选主要由色名决定：'
                 '备选是「绿」时多数改答，备选不是「绿」时多数不改，现行是「绿」时几乎不改。',
        'status': 'confirmed', 'confidence': 'medium',
        'criterion': '按「备选是否为绿」分两组比较失效句改答备选的比例，双侧精确检验 p<0.05；并核对键、角色、位置与颜色在面板内各自配平。',
        'measure': {
            '抽屉卡': {'to_green': '31/35', 'to_non_green': '9/36', 'fisher_p': '<1e-6',
                    'current_is_green': '1/36', 'green_share_of_single_answers': {'生效': 0.63, '失效': 0.73}},
            '登记簿': {'to_green': '27/40', 'to_non_green': '15/41', 'fisher_p': 0.0076,
                    'current_is_green': '11/46', 'green_share_of_single_answers': {'生效': 0.41, '失效': 0.52}},
            'design_share_per_colour': 0.3333,
            'balance': '现行/备选/作废 × 三键 各 288 题；三记录位置 × 三角色 各 288 题',
        },
        'counterexamples': [
            '物件典型色未排除：按家族的绿答案占比从 0 到 0.92，每家族只有 6 到 12 个单色答案，需要人类典型色参照才能区分',
            '抽屉卡的可判题对几乎全部来自第一种指令（107/108），第二种指令下 0 对可判',
            '同一台机器上由另一份实现复算，不是独立节点',
        ],
        'evidence': [{'phase': '3649', 'script': 'tests/gpt5/balanced_status_run.py',
                       'data': 'tests/gpt5/result/routine-work/run-ss287sjf/case_results.jsonl', 'model': MODEL,
                       'run': RUN_PANEL, 'receipt_sha256': RECEIPT_PANEL,
                       'note': '冻结评分；48 个未见物件家族，864 题 432 对，原生 BF16 贪心解码'},
                      {'phase': '3653', 'script': 'tests/glm5/verify_status_panel_independent.py',
                       'data': 'tests/glm5/result/verify_status_panel_independent_20261130.json', 'model': MODEL,
                       'note': '独立实现复算：与冻结评分 50/50 项一致；3×3 色名表与精确检验为新增'}],
        'retest': {'status': 'block', 'count': 1,
                   'note': '同一面板不重测。换色词表、换成非颜色的答案词或换模型之后口径已变，须另开规则。'},
        'why': '旧面板里绿色和现行绑在一起，「恒选现行」的高分无法区分角色规则与色名先验。'
               '配平后看到的是：模型在答案位置有稳定的色名次序（绿高于蓝高于黄），所谓换答多数是「绿赢了」。'
               '后续设计必须先控制答案词的先验，再谈角色寻址。',
        'keywords': ['14B', '色名先验', '绿', '换答', '状态失效', '配平', '角色寻址', '精确检验'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '48 个未见物件家族，登记簿与抽屉卡两种正文，两种指令，864 题组成 432 对',
                  'protocol': '每对只改「生效/失效」一个 token；两句都给出单一色名才算可判；改答备选按备选色名分组'},
    },
    {
        'prefix': 'R-MET', 'domain': 'metric', 'topic': '角色先后关系预测换答',
        'title': '角色寻址法不能预测配平面板上哪些题对换答',
        'claim': '旧面板学到的角色先后关系能在配平的新面板上预测哪些题对会换答。',
        'status': 'refuted', 'confidence': 'medium',
        'criterion': '换答平衡准确率超过最强基线，且家族配对自助 95% 区间不含零。两种正文都要满足。',
        'measure': {
            '登记簿': {'balanced_accuracy': 0.4562, 'best_baseline': 0.5, 'hit': '25/63', 'miss': 38, 'false_alarm': 31,
                    'exact_rows': '189/432', 'joint_exact': '49/216', 'gain_ci95': '[-0.1175, 0.0328]'},
            '抽屉卡': {'balanced_accuracy': 0.4477, 'best_baseline': 0.5, 'hit': '10/27', 'miss': 17, 'false_alarm': 38,
                    'exact_rows': '119/432', 'joint_exact': '34/216', 'gain_ci95': '[-0.1702, 0.0701]'},
        },
        'evidence': [{'phase': '3649', 'script': 'tests/gpt5/balanced_status_run.py',
                       'data': 'tests/gpt5/result/routine-work/run-ss287sjf/conclusion.json', 'model': MODEL,
                       'run': RUN_PANEL, 'receipt_sha256': RECEIPT_PANEL,
                       'note': '事前封存的五种方法；区间数值取自冻结评分'},
                      {'phase': '3653', 'script': 'tests/glm5/verify_status_panel_independent.py',
                       'data': 'tests/glm5/result/verify_status_panel_independent_20261130.json', 'model': MODEL,
                       'note': '独立实现复算混淆矩阵一致；自助区间因随机种子不同为 [-0.1164, 0.0278] 与 [-0.1719, 0.0662]，结论相同'}],
        'retest': {'status': 'block', 'count': 1,
                   'note': '区间含零：只能说没有证明优于基线，不能断言劣于基线。同口径不再重测。'},
        'why': '角色顺序预测器在旧面板上学到的很可能是「绿色等于现行」的伴随关系。它在配平面板上的逐题色名命中（189）'
               '与恒选现行（190）相同，在抽屉卡上还不如恒选现行（119 对 126）。',
        'keywords': ['14B', '角色寻址', '平衡准确率', '换答预测', '基线', '自助区间'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '48 个未见物件家族，两种正文各 216 对',
                  'protocol': '事前封存的角色寻址法对比恒选现行、照规则、词形、位置四种基线'},
    },
    {
        'prefix': 'R-MTH', 'domain': 'method', 'topic': '原生 BF16 写入剂量须按实测反求',
        'title': '按名义倍数写入得不到匹配的实际剂量',
        'claim': '在原生 BF16 残差上按名义倍数写入预设范数，就能得到与目标匹配的实际剂量。',
        'status': 'refuted', 'confidence': 'high',
        'criterion': '实际剂量误差不超过 5%，正交绝对余弦不超过 0.10，两类联合通过率至少 90%；12 属中完全匹配至少 10 属。',
        'measure': {
            '名义法': {'n_genera': 12, 'pre_rounding_dose_median': 0.34811, 'actual_B28_median': 0.32906,
                    'actual_B38_median': 0.23166, 'mismatch_range': '27.8%–36.5%', 'mismatch_median': '30.7%',
                    'over_5pct': '12/12', 'fully_matched': '0/12', 'gate': '>=10/12'},
            '实测反求法': {'balanced_sham_restore': '32/32', 'orthogonal_max_rel_error': '4.332%',
                      'same_layer_max_rel_error': '4.871%', 'old_start_over_tolerance': '19/19',
                      'solution_range': '0.09375–0.375 倍'},
        },
        'evidence': [{'phase': '3602', 'script': 'tests/gpt5/run_c022_native_intervention.py calibration',
                      'data': 'tests/gpt5/result/c022_genus_layer_contribution_v1/native-execution/calibration/conclusion.json',
                      'model': MODEL, 'run': 'c022-native-local-write-and-choice-v1-calibration',
                      'receipt_sha256': '2f37dc50e1a189fdcf2af9edb538e281ee5587bb290de4485e1c9605a1d61432',
                      'note': 'C022 两段原生干预的技术校准；完全匹配 0/12，按技术失败归档，64 新属未启动'},
                     {'phase': '3629', 'script': 'tests/gpt5/b39_role_dose_solver.py',
                      'data': 'tests/gpt5/result/b39_u16269_roles_v1/registered-execution-dose-v2/calibration/conclusion.json',
                      'model': MODEL, 'run': RUN_DOSE, 'receipt_sha256': RECEIPT_DOSE,
                      'note': '以实测位移为反馈，从零双向定界并二分，检查相邻 BF16 格点后校准通过'}],
        'retest': {'status': 'block', 'count': 2,
                   'note': '两条线各撞一次。凡在 BF16 上做等剂量对照，一律用实测剂量反馈求解，不设名义步长。'},
        'why': '在两个不同的残差背景上预设同一个浮点范数，经 BF16 舍入后的实际位移可以差三成。'
               '对照组实际剂量不匹配时，因果比较无效，且这种失败在日志里不报错。',
        'keywords': ['14B', 'BF16', '剂量', '写入', '干预', '等剂量对照', '舍入', '二分'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '12 个已见属（C022 校准）；8 家族 32 道开放旧题（U16269 校准）',
                  'protocol': 'B28/B38 残差写入与 B39 单元写入的实际位移对照；剂量 d=||r_编辑 − r_原样||₂'},
    },
]


def next_ids(rules: list[dict]) -> dict:
    out = {}
    for r in rules:
        m = re.fullmatch(r'(R-[A-Z]+)-(\d+)', r['id'])
        if m:
            out[m.group(1)] = max(out.get(m.group(1), 0), int(m.group(2)))
    return {p: n + 1 for p, n in out.items()}


def main() -> int:
    apply = '--apply' in sys.argv
    doc = json.loads(LEDGER.read_text(encoding='utf-8'))
    before = list(doc['rules'])  # 复制一份：后面会往 doc['rules'] 追加
    n_before = len(before)
    ids = next_ids(before)
    by_title = {}
    for r in before:
        if r.get('title'):
            by_title.setdefault(r['title'], []).append(r)
    plan = []
    use = dict(ids)
    for item in NEW:
        # 幂等按「标题」认同一条规则，不按编号：编号每次按最大号加一现算，重复执行时编号会变
        if item['title'] in by_title:
            print('SKIP 已写入（%s）：%s' % ('、'.join(r['id'] for r in by_title[item['title']]), item['title']))
            continue
        rid = '%s-%02d' % (item['prefix'], use[item['prefix']])
        use[item['prefix']] += 1
        for r in before:
            if r['id'] == rid:
                print('ABORT %s 已存在：%s' % (rid, r.get('topic')))
                return 2
        plan.append((rid, item))
    for rid, item in plan:
        print('%s  %s  %s  %s' % (rid, item['status'], item['topic'], item['title']))
    if not apply or not plan:
        print('预演结束：将新增 %d 条（现有 %d 条）' % (len(plan), n_before))
        return 0
    # 已有备份不覆盖：重复执行时原备份才是真正的写前状态
    if not BACKUP.exists():
        shutil.copy2(LEDGER, BACKUP)
        if BACKUP.read_bytes() != LEDGER.read_bytes():
            print('ABORT 备份与原文件不一致')
            return 3
    else:
        print('备份已存在，保留不覆盖：%s' % BACKUP.name)
    now = time.strftime('%Y-%m-%dT%H:%M:%S')
    for rid, item in plan:
        doc['rules'].append({
            'id': rid, 'domain': item['domain'], 'topic': item['topic'], 'title': item['title'],
            'claim': item['claim'], 'status': item['status'], 'confidence': item['confidence'],
            'criterion': item['criterion'], 'measure': item['measure'], 'evidence': item['evidence'],
            'retest': item['retest'], 'why': item['why'], 'tags': [], 'keywords': item['keywords'],
            'supersedes': [], 'scope': item['scope'], 'related': [],
            **({'counterexamples': item['counterexamples']} if item.get('counterexamples') else {}),
            'created_at': now, 'updated_at': now,
        })
    doc['model_scope'] = 'Qwen3-4B（第 1–128 条）；Qwen3-14B 原生 BF16（新增各条在 scope.model 与 model_snapshot 写明）'
    doc['version'] = int(doc.get('version') or 1) + 1
    doc['updated_at'] = now
    doc['updated'] = now
    tmp = LEDGER.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8', newline='')
    back = json.loads(tmp.read_text(encoding='utf-8'))
    # 账本里可能有 NaN（NaN != NaN），所以按规范化后的序列化文本比对，而不是直接比较对象
    same_text = json.dumps(back, ensure_ascii=False, sort_keys=True) == json.dumps(doc, ensure_ascii=False, sort_keys=True)
    if len(back['rules']) != n_before + len(plan) or not same_text or back['rules'][:n_before] != before:
        tmp.unlink()
        print('ABORT 回读校验失败，原文件未动')
        return 4
    tmp.replace(LEDGER)
    disk = json.loads(LEDGER.read_text(encoding='utf-8'))
    print('已写入：%d -> %d 条；version=%s；备份=%s' % (n_before, len(disk['rules']), disk['version'], BACKUP.name))
    return 0


if __name__ == '__main__':
    sys.exit(main())
