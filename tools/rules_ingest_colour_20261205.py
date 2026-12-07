# -*- coding: utf-8 -*-
"""把颜色线（B2–C4，Phase 3767–3774）的六条规则写入 data/rules/ledger.json。

R-MTH-32 三道闸：
  1. 写前先落备份 data/rules/ledger.json.bak_pre_colour_20261205
  2. 新条目编号由账本现算：各前缀最大号加一（MEMO 里的候选编号
     R-MET-49/50/51/53、R-MTH-52/54 与实际入库编号的对应关系写在
     每条的 keywords['memo_tag'] 里）
  3. 同号条目主题不同就中止（那是撞号，不是更新）

用法（仓库根目录）：
  python -B tools/rules_ingest_colour_20261205.py            # 预演
  python -B tools/rules_ingest_colour_20261205.py --apply
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'data' / 'rules' / 'ledger.json'
BACKUP = ROOT / 'data' / 'rules' / 'ledger.json.bak_pre_colour_20261205'
MODEL = 'Qwen3-14B'
SNAP = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'

RUN_B2V1_VOID = 'run-6um983z0（作废）'
RUN_B2V2 = 'routine-run-6dv_whyy-1796304260330390600'
RUN_B3 = 'routine-run-ib6yequn-1796371783528686300'
RUN_B4 = 'routine-run-43kqy1r1-1796430173582775000'
RUN_B5V1 = 'run-ijma229m（TECH-FAIL）'
RUN_B5V3 = 'routine-run-5izsaklu-1796468582139534600'
RUN_C1 = 'routine-run-zun81ecs-1796475047209346000'
RUN_C2V1 = 'run-7hwoahnz（TECH-FAIL）'
RUN_C2V2 = 'routine-run-opvughf8-1796481875606404500'
RUN_C4 = 'routine-run-9awn97em-1796486581695753700'


def ev(phase, script, data, run, note):
    return {'phase': phase, 'script': script, 'data': data, 'model': MODEL, 'run': run, 'note': note}


NEW = [
    {
        'prefix': 'R-MET', 'domain': 'met',
        'topic': '判据在退化输入上的定义性（B2–B3 连环 TECH-FAIL 的共同根因）',
        'title': '判据统计量必须在退化输入上有定义，合成自检终点必须用真实编码',
        'claim': '零方差/全零终点直接喂给 effect() 会得到"有定义但语义错误"的读数（d=0 被记成不过；`p or 1.` 把 p=0 吃成 1；词表 id 未映射到判据序号使 D₁ 恒 0），三起都是量具缺陷不是数据缺陷。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '同族缺陷在同一判据族内三起独立复现（B2 v1 作废、B2 v2 终点合并、B3 零方差），且后续所有判据在自检中加退化用例后不再复发。',
        'measure': {
            'B2_v1_作废': {'defect': 'TOP 词表 id 未映射到颜色序号 → D₁ 恒 0', 'run': RUN_B2V1_VOID},
            'B2_v2_终点合并': {'defect': '`p or 1.` 吃掉 p=0；结论 >60 KB 422', 'run': RUN_B2V2},
            'B3_零方差': {'defect': 'effect() 在零方差时 d=0，98.6–100% 行翻转被记成不过', 'run': RUN_B3},
            '后续复发': {'count': 0, 'note': 'B4 起 selftest 强制退化用例，至 C4 未复发'},
        },
        'evidence': [
            ev('3767', 'tests/gpt5/unaided_colour_unit_parameter_swap.py',
               'research/gpt5/docs/COLOUR_B2_PARAMETER_SWAP_PREREG_v1.md', RUN_B2V1_VOID, 'v1 作废：合成自检终点用错编码'),
            ev('3768', 'tests/gpt5/unaided_colour_coefficient_confirm.py',
               'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/conclusion.json', RUN_B2V2, 'v2 终点合并缺陷'),
            ev('3768', 'tests/gpt5/unaided_colour_coefficient_confirm.py',
               'research/gpt5/docs/AGI_GPT5_MEMO.md#phase-3768', RUN_B3, '零方差 d=0；头检验 T-H2 符号写反'),
        ],
        'retest': {'status': 'block', 'count': 3,
                   'note': '限定"判据须在退化输入上有定义+自检含退化用例"这一口径；其他量具缺陷（方向、锚）另立规则。'},
        'why': '退化输入（零方差/全 0/全 1）是判据定义域的边界；量具在边界上无定义时，正式运行的读数不可判读，等于整轮作废。',
        'keywords': ['判据', '退化输入', '零方差', '自检', '真实编码', 'or-默认', '量具缺陷', 'memo_tag:R-MET-49/R-MET-48(B2)'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 B2–B3 三起 TECH-FAIL 与 B4–C4 零复发记录',
                  'protocol': '判据审计：每个主判据统计量在退化输入上人工验证有定义且方向正确'},
    },
    {
        'prefix': 'R-MET', 'domain': 'met',
        'topic': '判据统计量与判据方向的一致性（B4 头线第三处量具缺陷）',
        'title': 'p 值方向、BH 拒绝构造必须与判据方向一致；双侧判据配双侧 p',
        'claim': 'effect() 的 p 单侧向上（m<0 恒 p=1）使负向效应的 BH 拒绝构造不可能；BH 过门只看 p 不带方向门会把负向 Δspec 也判过。三起同族：B4 头线、C1 自检 BH 漏方向门、C2 自检 BH 复现。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '判据写作（单侧/双侧、期望符号）与统计量实现逐条对上；BH 多重校正后仍须过方向门（d≥阈值且符号符合预注册期望）；同族缺陷三起复现且修正后不再复发。',
        'measure': {
            'B4_头线': {'defect': 'p 单侧向上，负向拒绝构造不可能', 'run': RUN_B4, 'resolution': '头线排除集不落账，B5 用双侧 p 重做后 HEAD-WRITER-CONFIRMED'},
            'B5_v3_修正': {'result': '双侧 p + 期望符号，两个主层位过门', 'run': RUN_B5V3},
            'C1_C2_自检复发': {'count': 2, 'note': 'BH 过门补方向门后合成 nonspec 场景正确判负'},
        },
        'evidence': [
            ev('3769', 'tests/gpt5/unaided_colour_b4_new_material_confirm.py',
               'research/gpt5/docs/AGI_GPT5_MEMO.md#phase-3769', RUN_B4, '第三处同族量具缺陷：p 方向单侧向上'),
            ev('3770', 'tests/gpt5/unaided_colour_b5_headline_confirm.py',
               'tests/gpt5/result/unaided_colour_b5_confirm_v3/conclusion.json', RUN_B5V3, 'R-MET 口径修正后头线升级 E2'),
            ev('3771', 'tests/gpt5/unaided_colour_c1_noun_path_localize.py',
               'tests/glm5_temp/c1_selftest.txt', RUN_C1, '自检抓出 BH 漏方向门（负向 Δspec 侥幸过）'),
        ],
        'retest': {'status': 'block', 'count': 3,
                   'note': '限定"p/BH 与判据方向一致性"；锚设计另立规则。'},
        'why': '判据的方向在预注册里写死，统计实现若与之错位，等于用另一把尺子量预注册的假设——拒绝构造在机制上不可达时，该分支永远不可能被判显著，判决失去意义。',
        'keywords': ['p 方向', '双侧', 'BH', '方向门', '量具', '单侧向上', 'memo_tag:R-MET-50'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 B4/B5/C1/C2 判据实现审计',
                  'protocol': '自检场景必须含"期望方向为负/为零"的用例并断言判负'},
    },
    {
        'prefix': 'R-MET', 'domain': 'met',
        'topic': '跨运行锚的对象选择（B5 v1 TECH-FAIL）',
        'title': '跨运行锚只能锚种子不变量，METHOD 派生量只锚构造约束',
        'claim': '把"头提名所用的匹配集合"设为跨运行锚，换 METHOD（选样哈希、门限、材料标签解耦）后集合必然不同，锚注定失败——锚必须是种子不变量（头序列、对齐能量等由冻结提名决定的量），构造性派生量只锚其约束（如 ≤1e-3 的能量守恒）。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '锚失败即判 TECH-FAIL 的运行中，失败项是否为 METHOD 派生量：是→锚设计错误（本规则），修锚重跑；否→引擎/数据问题。B5 v1 命中前者，v3 改锚（头序列+对齐能量 ≤1e-3）后全过。',
        'measure': {
            'B5_v1': {'defect': '锚了匹配集合（METHOD 种子派生量）', 'run': RUN_B5V1},
            'B5_v3_修正': {'anchor': '头序列 + 对齐能量（≤1e-3）+ 种子不变量', 'result': '全过', 'run': RUN_B5V3},
        },
        'evidence': [
            ev('3770', 'tests/gpt5/unaided_colour_b5_headline_confirm.py',
               'research/gpt5/docs/COLOUR_B5_HEADLINE_CONFIRM_PREREG_v1.md', RUN_B5V1, 'v1 TECH-FAIL：锚对象选错'),
        ],
        'retest': {'status': 'block', 'count': 1,
                   'note': '限定"锚对象选择"；C2/C3/C4 的跨轮数值复现锚（如 D_none=1.561）属报告级对照，不在本口径。'},
        'why': '锚的用途是"这轮和上轮跑的是同一个东西"；种子不变量才满足这个定义。把会随方法演化的量设为锚，等于禁止方法升级。',
        'keywords': ['锚', '种子不变量', 'METHOD 派生量', 'TECH-FAIL', '对齐能量', 'memo_tag:R-MET-51'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 B5 三次尝试的锚设计演化',
                  'protocol': '锚清单逐项标注"种子不变量 / 构造约束"，后者禁止作硬门'},
    },
    {
        'prefix': 'R-MET', 'domain': 'met',
        'topic': '掩码/保留类判据的方向映射（C4 verdict 反置）',
        'title': '掩码判据必须写明"保留=支持"的方向映射，禁字面跌幅直映标签',
        'claim': 'C4 预注册把"att0-self 不显著（行为保留）"映射为冻结标签 CONTEXT-WRITE，与机制语义相反：self-only 保留行为恰证明原料来自自身。掩码类实验里"不受伤"是支持信号，字面跌幅映射会把支持方向写反。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '预注册 §verdict 的每个标签分支必须显式写出"观测模式→结论"的映射并人工复核一遍方向；冻结归档的 verdict 字符串照旧保留，科学结论以数值为准（追加修订修正读法）。',
        'measure': {
            'C4': {'frozen_verdict': 'CONTEXT-WRITE HEAD-UNRESOLVED MASK-SUB COLOUR-SPECIFIC',
                    'numeric_truth': 'self 必要且充分（att0-self 跌 0.041 p=0.07；att0-nonself 跌 3.164）',
                    'resolution': '预注册 §10.1 追加修正', 'run': RUN_C4},
        },
        'evidence': [
            ev('3774', 'tests/gpt5/unaided_colour_c4_donor_source.py',
               'tests/gpt5/result/unaided_colour_c4_donor_v1/conclusion.json', RUN_C4, '冻结标签与数值语义反置，§10.1 修正'),
        ],
        'retest': {'status': 'block', 'count': 1,
                   'note': '限定"掩码/保留类判据的方向映射"；C2 通道份额类判据不在本口径。'},
        'why': '干预实验的判决标签是给人读的压缩；压缩发生在预注册期、方向由观测模式决定——映射写反后，归档字符串与事实相反，且冻结纪律使事后只能靠追加修订补救。写预注册时花一分钟把"看到什么算支持什么"写成表，可以避免整轮读法返工。',
        'keywords': ['掩码判据', '方向映射', '保留=支持', 'verdict 反置', '追加修订', 'memo_tag:R-MET-53'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 C4 源掩码实验',
                  'protocol': '预注册 verdict 节强制附"观测模式→标签"映射表'},
    },
    {
        'prefix': 'R-MTH', 'domain': 'method',
        'topic': '臂族接线自检门（C2 v1 实现缺陷）',
        'title': '累计/分层切断臂必须过"臂族前向互异"自检，防干预条件失效',
        'claim': 'C2 v1 的干预激活条件漏掉 b<cut，12 个 cut@L 臂全部执行全层切断（曲线 L=1..40 逐值相同才暴露）；接线门（cut@1 与 cut@40 前向最大差 12.75/13.47 >0）在 v2 加入后此类缺陷不再可能漏检。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '每个臂族至少取两臂（含最极端位形），要求其 logits 最大绝对差 >0 且写入 technical.json；smoke/排练断言该门。v1 缺陷在 v2 门下必然拦截。',
        'measure': {
            'C2_v1': {'defect': 'act 条件漏 b<cut，曲线逐值相同暴露', 'run': RUN_C2V1, 'cost': '整轮 TECH-FAIL + v2 重跑 897.7 s'},
            'C2_v2_门': {'family_max_abs': {'mask': '>0', 'head': '>0'}, 'result': '全过', 'run': RUN_C2V2},
            'C3_C4_沿用': {'note': '接线门三臂/两臂全过，零复发'},
        },
        'evidence': [
            ev('3772', 'tests/gpt5/unaided_colour_c2_write_path_localize.py',
               'research/gpt5/docs/AGI_GPT5_MEMO.md#phase-3772', RUN_C2V1, 'v1 全层切断缺陷'),
            ev('3772', 'tests/gpt5/unaided_colour_c2_write_path_localize.py',
               'tests/gpt5/result/unaided_colour_c2_write_path_v2/technical.json', RUN_C2V2, 'v2 接线门生效'),
        ],
        'retest': {'status': 'block', 'count': 1,
                   'note': '限定"臂族接线门"；判据/锚缺陷另立规则。'},
        'why': '干预实验最大的静默风险是"臂没接上但跑完了"——基线锚验证的是不改臂的正确性，验证不了干预臂的正确性。臂族互异门是唯一能在正式运行前抓住这类缺陷的机械防线。',
        'keywords': ['臂族接线', '自检门', 'b<cut', '前向互异', '累计切断', 'memo_tag:R-MTH-52'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 C2–C4 臂接线审计',
                  'protocol': 'technical.json 强制 family_max_abs 字段并在 smoke/排练断言'},
    },
    {
        'prefix': 'R-MTH', 'domain': 'method',
        'topic': '派生脚本的旧轮标识残留（C2/C4 排练连环机械错）',
        'title': '派生脚本改轮次时，文件名/键名/路径等派生面必须全局 grep 旧轮标识',
        'claim': '从上一轮脚本派生新轮脚本时，旧轮专属的键名（acquire 汇总 family 键 mlp/att/emb）、文件名（c3-profile.md）、多余参数（record 残留）会静默残留并在排练/正式期爆错。C2 与 C4 各连环 2–3 起，全部是机械残留而非逻辑错误。',
        'status': 'confirmed', 'confidence': 'high',
        'criterion': '派生后、冻结前对旧轮标识做全局 grep（旧 OUT/SMOKE/SYNTHETIC 目录名、旧方法键、旧 family 键名、旧 profile 文件名），命中即逐一处理；排练期机械错应降为零。',
        'measure': {
            'C2': {'residues': ['record 参数残留（run_stream 重构后调用处未删）'], 'caught_at': '排练'},
            'C4': {'residues': ["acquire 汇总 family 键 ('mlp','att','emb') 未改 ('mask','head')", "c3-profile.md 引用残留 ×2"], 'caught_at': '排练'},
            '纪律化后': {'count': 0, 'note': 'C4 重新冻结重走排练后全绿'},
        },
        'evidence': [
            ev('3772', 'tests/gpt5/unaided_colour_c2_write_path_localize.py',
               'tests/glm5_temp/c2_rehearsal.log', RUN_C2V2, 'record 残留；冻结后修复须重跑排练'),
            ev('3774', 'tests/gpt5/unaided_colour_c4_donor_source.py',
               'tests/glm5_temp/c4_rehearsal.log', RUN_C4, '键名/文件名残留连环 2 起，重新冻结后全绿'),
        ],
        'retest': {'status': 'block', 'count': 3,
                   'note': '限定"派生面残留"；跨轮锚/判据设计另立规则。'},
        'why': '派生脚本的错误分布高度偏斜：逻辑错误被自检/排练抓住，机械残留是主要漏网者，而它们零信息量、纯浪费 GPU 轮次。一次 grep 的成本远低于一次重跑。',
        'keywords': ['派生', '残留', '键名', '文件名', '全局 grep', '排练', 'memo_tag:R-MTH-54'],
        'scope': {'model': MODEL, 'model_snapshot': SNAP,
                  'data': '颜色线 C2–C4 派生排练日志',
                  'protocol': '派生检查单：旧标识 grep → 自检 → 冻结 → 排练 → smoke → launch'},
    },
]


def main(apply: bool):
    d = json.loads(LEDGER.read_text(encoding='utf-8'))
    rules = d['rules']
    mx = defaultdict(int)
    for r in rules:
        m = re.match(r'(R-[A-Z]+)-(\d+)$', r['id'])
        if m:
            mx[m.group(1)] = max(mx[m.group(1)], int(m.group(2)))
    print('现算编号基线:', dict(mx))
    plan = []
    for spec in NEW:
        nid = f"{spec['prefix']}-{mx[spec['prefix']] + 1}"
        mx[spec['prefix']] += 1
        plan.append((nid, spec))
    print('预演：将新增', [nid for nid, _ in plan])
    if not apply:
        print('(预演模式，未写盘)')
        return
    if not BACKUP.exists():
        shutil.copy2(LEDGER, BACKUP)
        print('备份 →', BACKUP.name)
    now = time.strftime('%Y-%m-%d %H:%M')
    for nid, spec in plan:
        hit = [r for r in rules if r['id'] == nid]
        if hit and hit[0]['topic'] != spec['topic']:
            raise SystemExit(f'撞号且主题不同：{nid}，中止')
        entry = {
            'id': nid, 'domain': spec['domain'], 'topic': spec['topic'], 'title': spec['title'],
            'claim': spec['claim'], 'status': spec['status'], 'confidence': spec['confidence'],
            'criterion': spec['criterion'], 'measure': spec['measure'], 'evidence': spec['evidence'],
            'retest': spec['retest'], 'why': spec['why'], 'keywords': spec['keywords'],
            'supersedes': [], 'scope': spec['scope'], 'related': [],
            'created_at': now, 'updated_at': now,
        }
        if hit:
            entry['created_at'] = hit[0].get('created_at', now)
            rules[rules.index(hit[0])] = entry
        else:
            rules.append(entry)
    d['version'] = d.get('version', 0) + 1
    d['updated_at'] = now
    d['updated'] = f"{now} 颜色线 B2–C4（Phase 3767–3774）方法/判据教训六条入库（MEMO 候选编号映射：R-MET-49→R-MET-45、R-MET-50→R-MET-46、R-MET-51→R-MET-47、R-MET-53→R-MET-48、R-MTH-52→R-MTH-35、R-MTH-54→R-MTH-36）"
    LEDGER.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"已写入 {len(plan)} 条 → {LEDGER.name}；规则总数 {len(rules)}，version → {d['version']}")


if __name__ == '__main__':
    main('--apply' in sys.argv)
