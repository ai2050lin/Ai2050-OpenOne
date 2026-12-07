# -*- coding: utf-8 -*-
"""Derive W4 script (unaided_wgt_xmodel_qwen14_v1.py) from W3 (unaided_wgt_xmodel_qwen4_v1.py).

Marker-slice strategy (W2b/W3 lesson: long CJK verbatim matching is fragile).
End-state assertions reject stale references.
"""
from pathlib import Path

SRC = Path('tests/gpt5/unaided_wgt_xmodel_qwen4_v1.py')
DST = Path('tests/gpt5/unaided_wgt_xmodel_qwen14_v1.py')

s = SRC.read_text(encoding='utf-8')

def cut(s, start, end):
    i = s.index(start)
    j = s.index(end, i) + len(end)
    return i, j

# ---- 1. docstring (marker slice) ----
i, j = cut(s, '"""Step W3:', 'D10/D22.\n"""')
doc = '''"""Step W4: magnitude-axis cross-model E3 on Qwen3-14B, third model point (W-line follow-up).

W1 (AXIS-MONOTONE both attrs) + W2/W2b (PARTIAL-STEERABLE) held on GLM4-9B; W3
(CROSS-MODEL-TRANSFERRED) held on Qwen3-4B. This run tests the mechanism family on the
third model point Qwen3-14B (40L/5120/GQA 40-8/full rotary/UNTIED head, 3.5x params):
E1 = held-out rank axis (W1 gates verbatim) plus E2 = injection steerability at
preregistered primaries (size L20 / weight L24, same layer numbers as GLM since both are
40 layers; dose 6 + rand 16 each) and probe at L28. Directions rebuilt in-run from band-B
residuals (W1 recipe verbatim, never transported across models). Both conditions jointly
required for CROSS-MODEL-TRANSFERRED (E3, third point). Conclusion words capped per
D10/D22.
"""'''
s = s[:i] + doc + s[j:]

# ---- 2. simple string replacements ----
pairs = [
    ("QWENDL=REPO/'models/hf/qwen3-4b'", "QWENDL=REPO/'models/hf/Qwen3-14B'"),
    ("OUT=RESULT/'unaided_wgt_xmodel_qwen4_v1'", "OUT=RESULT/'unaided_wgt_xmodel_qwen14_v1'"),
    ("unaided_wgt_xmodel_smoke_v1", "unaided_wgt_xmodel14_smoke_v1"),
    ("unaided_wgt_xmodel_selftest_v1", "unaided_wgt_xmodel14_selftest_v1"),
    ("unaided_wgt_xmodel_rehearsal_v1", "unaided_wgt_xmodel14_rehearsal_v1"),
    ("METHOD='unaided-wgt-xmodel-qwen4.v1'", "METHOD='unaided-wgt-xmodel-qwen14.v1'"),
    ("RUN='unaided-wgt-xmodel-qwen4-v1'", "RUN='unaided-wgt-xmodel-qwen14-v1'"),
    ("SEED=2026120604", "SEED=2026120614"),
    ("LAYERS=36", "LAYERS=40"),
    ("CAP=4000", "CAP=4800"),
    ("DOSE_LAYERS=dict(weight=(18,22),size=(18,22))", "DOSE_LAYERS=dict(weight=(20,24),size=(20,24))"),
    ("RAND_LAYERS=dict(weight=(18,22),size=(18,22))", "RAND_LAYERS=dict(weight=(20,24),size=(20,24))"),
    ("PRIMARY=dict(weight=22,size=18)", "PRIMARY=dict(weight=24,size=20)"),
    ("MATERIAL_TAG='unaided-wgt-xmodel.material.v1'", "MATERIAL_TAG='unaided-wgt-xmodel-qwen14.material.v1'"),
    ("'tests/glm5/kv_bf_qwen4.py'", "'tests/glm5/kv_bf_qwen14.py'"),
    ("'research/gpt5/docs/WGT_XMODEL_QWEN4_E3_PREREG_v1.md'", "'research/gpt5/docs/WGT_XMODEL_QWEN14_E3_PREREG_v1.md'"),
    ("model='Qwen3-4B'", "model='Qwen3-14B'"),
    ("from kv_bf_qwen4 import Engine", "from kv_bf_qwen14 import Engine"),
    ("Loading BF16 Qwen3-4B engine", "Loading BF16 Qwen3-14B engine"),
    ("# engine returns merged (n,seq,q_dim); q_dim 4096 != hidden 2560 (rehearsal catch)",
     "# engine returns merged (n,seq,q_dim); q_dim 5120 == hidden 5120 for 14B (keep generic merge)"),
    ("# hidden width (4096); shape[0] is the layer count (R-MET-48 rehearsal catch)",
     "# hidden width (5120); shape[0] is the layer count (R-MET-48 rehearsal catch)"),
    ("schema='unaided-wgt-xmodel-qwen4.conclusion.v1'", "schema='unaided-wgt-xmodel-qwen14.conclusion.v1'"),
    ("dataset=old['dataset']|dict(id='unaided-wgt-xmodel-qwen4'", "dataset=old['dataset']|dict(id='unaided-wgt-xmodel-qwen14'"),
    ("checked_dir(SMOKE,256*2**20,operation='W3 Qwen3-4B", "checked_dir(SMOKE,256*2**20,operation='W4 Qwen3-14B"),
    ("W线W3：幅度轴跨模型Qwen3-4B E3——表征扫描与换算深度注入", "W线W4：幅度轴跨模型Qwen3-14B E3——第三模型点复测"),
    ("# W3 Qwen3-4B 幅度轴跨模型 E3 剖面", "# W4 Qwen3-14B 幅度轴跨模型 E3 剖面"),
]
for old, new in pairs:
    assert s.count(old) >= 1, f'missing: {old!r}'
    s = s.replace(old, new)
# dose/rand (18,22) may appear again inside RULE slice (rewritten below) - assert no leftovers after

# ---- 3. RULE block (marker slice) ----
i, j = cut(s, 'RULE=dict(', "禁推广到一切 LLM 或一切连续量属性（D10/D22）。Q6-B 边界同 W1/W2/W2b。')")
rule = '''RULE=dict(
 question='(Q1 主判) 「连续量属性=幅度轴+每物体一标量」机制族已获 E3 级跨模型证据（GLM4-9B + Qwen3-4B，W3）。W4 检验第三模型点 Qwen3-14B（40 层/hidden 5120/GQA 40-8/全旋转/untied head，参数 3.5x 于 4B）上是否同样成立：E1=held-out 排序幅度轴存在（W1 门逐字：rho_ho>=max(0.40,null_q95)、p_perm<0.05、sign>=0.70、D15 扣共同分量）；E2=主判层位（size L20/weight L24）注入可操纵（T1/T2/T3，W2b 门逐字）。两条件同时成立→CROSS-MODEL-TRANSFERRED（E3 第三点）。(Q2 次级) 深度换算检验：14B 与 GLM 同为 40 层，换算退化为主判同层号（GLM L20=50%/L24=60%）；probe L28(70%) 探测级。',
 material='与 W 线同源生成器（40 常识名词/预注册序位/同模板，MATERIAL_TAG=unaided-wgt-xmodel-qwen14.material.v1 区分 case_id）。模型快照 models/hf/Qwen3-14B（BF16/40 层/hidden 5120/intermediate 17408/GQA 40-8/全旋转/tie_word_embeddings=false 不 tied）；新引擎 tests/glm5/kv_bf_qwen14.py（镜像 W3 引擎同一实现路径，仅换快照配置与 untied 差异，embed/norm/lm_head 三者独立 assign-load + untied 断言）。R-MET-52 官方对照门：RTX 5080 16GB 不能整载 27.5GB bf16，官方参考改分块逐层驱动（官方 meta 模型逐层 assign 官方权重+官方层 forward，CPU bf16，RAM 峰值约 5GB），门=单 prompt top-token 一致+逐层 hidden 等价（累积 bf16 容差 <0.5）+pad/无 pad 双配置。B 档（方向重算，80 题）抓末位残差全 40 层 fp16；方向在 Qwen3-14B 残差上按 W1 配方重建，不跨模型搬运向量。A 档（注入靶，160 题）模板同 W1/W2b/W3；held-out=偶数序位（D17/D24）。tokenizer roundtrip 实测校验（40/40+四词变体+词集无交）。',
 layout='批 16 右对齐 pad（宽<=96）。先跑 B 档算方向/sigma，再按属性跑 A 档。注入=末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。臂/属性：dose 6@L20 + dose 6@L24 + rand 8x{±2}@L20 + rand 8x{±2}@L24 + probe 2@L28 = 46 臂；两属性 92 臂 + base。无 sweep（峰层位已由 W2/W2b/W3 测得，主判同 GLM 层号）。',
 arms='R-MTH-37：每臂显式记录 (attr,layer,alpha,kind,di) 字段；analyse 断言 dose 层位集合==DOSE_LAYERS、rand 层位∈RAND_LAYERS 且含 di、probe 层位==PROBE_LAYERS、每层 dose alpha 集完整；臂差异断言（dose/rand/probe 臂 max|Delta|>1e-6）。技术门=roundtrip 全量逐位 + base 批与 dose(+2) 批 repeat 逐位相等。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。',
 endpoints='gap(row,arm)=max_logit(高档词 id 集)-max_logit(低档词 id 集)（W1 强制二选一口径，R-MET-50）；Delta gap=gap(arm)-gap(base)。flip(+2→高档)=held-out 低档物体中 winner 变高档词比例；flip(-2→低档) 对称。退化守卫（R-MET-49）：sigma_l<1e-8 → 该层位强制 NOT-STEERABLE 并标 degenerate。',
 gates='E1（每属性，W1 门逐字）：L*=|rho_der| 最大层（仅用 derivation 选层）；rho_ho(L*)>=max(0.40,null_q95) 且 p_perm<0.05 且 sign acc>=0.70 → AXIS-MONOTONE；rho>=0.25 门为 AXIS-PARTIAL；否则 NO-AXIS。E2（每 dose 层位）：T1 rho>=0.80；T2 Delta gap(+2)>=max(0.30,3x rand@同层位 |alpha|=2 中位)；T3 flip(+2)>=0.30 且 flip(-2)>=0.30；层位级判决只用该层位自身 rand 对照。probe L28 仅报告 Delta gap(±2)，不入主判。',
 main='E3 合并规则（预注册固定，同 W3）：CROSS-MODEL-TRANSFERRED=两属性 AXIS-MONOTONE ∧ 两属性主判层位（size L20/weight L24）∈{DIRECTION-,PARTIAL-STEERABLE}；PARTIAL-TRANSFER=恰一属性 AXIS-MONOTONE ∧ 该属性主判层位可操纵；NOT-TRANSFERRED=其余（W 线 E 集+1）。次级层位（size L24/weight L20）同规格判据作对冲，不入主判但如实报告。',
 verdict='1 技术门败→TECH-FAIL。2 可用性门：base 强制二选一 acc<0.60/属性→BASELINE-WEAK（注入结果只作线索附注）。3 退化→该属性 NOT-STEERABLE（R-MET-49）。4 主判按 E3 合并规则；NOT-TRANSFERRED→定位断裂级（E1 轴不存在 vs E2 不可操纵）。V3 混杂 rho(Delta gap,rank)@主判层位+2；V4 base acc 报告（描述性，跨模型不设等值假设）；V5 rho_der 全层曲线（D25）。引擎对照门败→引擎诊断（R-MET-52），修复重走 freeze。',
 power='held-out n=20/属性（低档 10）：T3 flip 0.30↔二项单侧 p≈0.18，靠 T1/T2 联合门补（同 W2/W2b/W3）；E1 置换检验 BOOT=2000。预算 GPU 估算 2400 s（W3 实测 660.7 s × 参数比 3.5 × 层比 40/36 ≈ 2570 s，R-MTH-40 估算仅供排练对照），CAP 4800 s；排练实测超估算 1.3×→重冻结。',
 scope='单模型单快照（Qwen3-14B BF16）；英文材料；E3 结论词上限：「幅度轴机制族在 GLM4-9B、Qwen3-4B、Qwen3-14B 三模型间成立/不成立」，禁推广到一切 LLM 或一切连续量属性（D10/D22）。Q6-B 边界同 W1/W2/W2b/W3。')'''
s = s[:i] + rule + s[j:]

# ---- 4. hypothesis / archive_reason / next_step strings ----
pairs2 = [
    ("hypothesis='主假设 CROSS-MODEL-TRANSFERRED：Qwen3-4B 上两属性 AXIS-MONOTONE（E1）∧ 主判层位（size L18/weight L22，深度换算）可操纵（E2）。备择一 仅一属性成立→PARTIAL-TRANSFER；备择两 均不成立→NOT-TRANSFERRED（E 集+1）；备择三 TECH-FAIL/退化/BASELINE-WEAK。'",
     "hypothesis='主假设 CROSS-MODEL-TRANSFERRED（第三模型点）：Qwen3-14B 上两属性 AXIS-MONOTONE（E1）∧ 主判层位（size L20/weight L24，同 GLM 层号）可操纵（E2）。备择一 仅一属性成立→PARTIAL-TRANSFER；备择两 均不成立→NOT-TRANSFERRED（E 集+1）；备择三 TECH-FAIL/退化/BASELINE-WEAK。'"),
    ("archive_reason='WGT_XMODEL_QWEN4_E3_PREREG_v1 的预注册执行：幅度轴跨模型 E3（Qwen3-4B 表征扫描 + 换算深度注入；dose 6@L18/L22 + rand 16@L18/L22 + probe 2@L28 ×两属性 = 92 臂；主判层位 size L18/weight L22 跑完整 T1/T2/T3 + E1 轴判据）。中心无同口径运行（方法键与关键词查重）。'",
     "archive_reason='WGT_XMODEL_QWEN14_E3_PREREG_v1 的预注册执行：幅度轴跨模型 E3 第三模型点（Qwen3-14B 表征扫描 + 主判层位注入；dose 6@L20/L24 + rand 16@L20/L24 + probe 2@L28 ×两属性 = 92 臂；主判层位 size L20/weight L24 跑完整 T1/T2/T3 + E1 轴判据）。中心无同口径运行（方法键与关键词查重）。'"),
    ("next_step='幅度轴机制族未在 Qwen3-4B 复现（W 线 E 集+1）：定位断裂级（E1 轴不存在 vs E2 不可操纵），决定 Qwen3-14B 复测或换机制假设'",
     "next_step='幅度轴机制族未在 Qwen3-14B 复现（W 线 E 集+1）：定位断裂级（E1 轴不存在 vs E2 不可操纵），区分规模不稳定与架构族特异，决定深度细化扫描或换机制假设'"),
    ("next_step='幅度轴机制族跨模型成立（GLM4-9B+Qwen3-4B）：扩展 Qwen3-14B 复测 + 细化换算深度扫描，再上任务级推广'",
     "next_step='幅度轴机制族三模型点成立（GLM4-9B+Qwen3-4B+Qwen3-14B）：细化换算深度扫描（probe 端杠杆），再上任务级推广（训练态写入成本）'"),
    ("depth_conversion=dict(glm_L20_50pct_to='qwen_L18',glm_L24_60pct_to='qwen_L22_nearest',primary=J(PRIMARY)),",
     "depth_conversion=dict(same_layer_count_as_glm=True,glm_L20_50pct_to='L20',glm_L24_60pct_to='L24',primary=J(PRIMARY)),"),
]
for old, new in pairs2:
    assert s.count(old) >= 1, f'missing: {old[:60]!r}'
    s = s.replace(old, new)

DST.write_text(s, encoding='utf-8')

# ---- end-state stale-reference assertions ----
t = s
for bad in ("qwen3-4b", "qwen4", "(18,22)", "weight=22", "size=18", "L18", "L22", "LAYERS=36",
            "QWEN4_E3_PREREG", "rotary/tied head", "2560", "SEED=2026120604"):
    assert bad not in t, f'stale reference in derived file: {bad!r}'
# 14B-specific tokens must be present
for need in ("Qwen3-14B", "kv_bf_qwen14", "LAYERS=40", "PRIMARY=dict(weight=24,size=20)",
             "DOSE_LAYERS=dict(weight=(20,24),size=(20,24))", "unaided-wgt-xmodel-qwen14.material.v1",
             "WGT_XMODEL_QWEN14_E3_PREREG_v1", "SEED=2026120614", "L20", "L24"):
    assert need in t, f'missing token: {need!r}'
# python syntax check
import ast
ast.parse(t)
print('derived OK:', DST, len(t), 'chars')
