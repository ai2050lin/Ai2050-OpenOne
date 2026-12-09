# -*- coding: utf-8 -*-
"""C19 derive: block-level replacements from C18 script, each with occurrence assertions."""
from pathlib import Path
import sys

SRC = Path('tests/gpt5/unaided_colour_c19_glm9_subband.py')
text = SRC.read_text(encoding='utf-8')
fails = []

def rep(old, new, n=1):
    global text
    c = text.count(old)
    if c != n:
        fails.append(f'count={c} expect={n}: {old[:80]!r}')
        return
    text = text.replace(old, new)

# --- docstring ---
rep('''  + chain2-blockT / chain2-blockR2 (full-depth ceiling probes)
  + chain2-blockT-early(L0-13) / -mid(L14-27) / -late(L28-39) (localization).''',
'''  + chain2-blockT / chain2-blockR2 (full-depth ceiling anchors, C18 replication)
  + six half-bands: ear1(0-6) ear2(7-13) mid1(14-20) mid2(21-27) lat1(28-33) lat2(34-39).''')
rep('''Main judgement (prereg COLOUR_C18_GLM9_DEREF_PREREG_v1):
  CHAIN2-RESOLVED-<LOC> (E2, E+1): chain2 >= 0.50 and (share_T > 0.10 or
      share_R2 > 0.10); LOC = REBIND-EARLY if share_early >= 0.10 and is the
      max of the three window shares; DIRECT-LATE if share_late dominates;
      else MIXED-WINDOWS. Rebind-write gain side-report (no hard gate).
  CHAIN2-DISTRIBUTED (D16): chain2 >= 0.50 but both shares <= 0.10.
  CHAIN2-NULL (E-negative): chain2 < 0.50 while chain1 >= 0.50 (composition''',
'''Main judgement (prereg COLOUR_C19_GLM9_SUBBAND_PREREG_v1; C15/C18 family round 3):
  CHAIN2-LOC-<BAND> (E2, E+1): chain2 >= 0.50 and (share_T > 0.10 or share_R2 > 0.10)
      and max subband share >= 2 x second-max and >= 0.10 (shape criterion, no
      absolute-difference threshold).
  CHAIN2-MIXED-CONFIRMED (D16): chain2 >= 0.50 and (share_T > 0.10 or share_R2 > 0.10)
      but no dominant subband -> additive breakdown robust across scales (C13/C18 same shape).
  CHAIN2-NULL (E-negative): chain2 < 0.50 while chain1 >= 0.50 (composition''')
rep('''  TECH-FAIL: wiring gates (windowed arms additionally require exact-zero''',
'''  White-fallback stratification (C18 side-report upgrade): chain2 failures split
  by winner==white (format-prior fallback) vs other - retrieval vs prior process
  separation without new data.
  TECH-FAIL: wiring gates (windowed arms additionally require exact-zero''')

# --- constants ---
rep("OUT = RESULT / 'unaided_colour_c18_glm9_deref_v1'", "OUT = RESULT / 'unaided_colour_c19_glm9_subband_v1'")
rep("SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c18_glm9_smoke'", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c19_glm9_smoke'")
rep("SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c18_glm9_selftest'", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c19_glm9_selftest'")
rep("REH = REPO / 'tests/gpt5_temp/unaided_colour_c18_glm9_rehearsal'", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c19_glm9_rehearsal'")
rep("METHOD = 'unaided-colour-c18-glm9-deref.v1'", "METHOD = 'unaided-colour-c19-glm9-subband.v1'")
rep("RUN = 'unaided-colour-c18-glm9-deref-v1'", "RUN = 'unaided-colour-c19-glm9-subband-v1'")

# --- windows / groups ---
rep("""BLOCK_ARMS = ('chain2-blockT', 'chain2-blockR2', 'chain2-blockT-early', 'chain2-blockT-mid', 'chain2-blockT-late')
WINDOWS = {'chain2-blockT': tuple(range(LAYERS)), 'chain2-blockR2': tuple(range(LAYERS)),
           'chain2-blockT-early': EARLY, 'chain2-blockT-mid': MID, 'chain2-blockT-late': LATE}
GROUPS = ('base', 'direct2', 'chain1', 'chain2') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 9 臂全覆 smoke/rehearsal（门全 exercised）
MATERIAL_TAG = 'unaided-colour-c18-glm9-deref.material.v1'
RAND_TAG = 'colour-c18-glm9-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain1=.50, chain2=.50, share=.10)""",
"""BLOCK_ARMS = ('chain2-blockT', 'chain2-blockR2', 'chain2-blockT-ear1', 'chain2-blockT-ear2',
              'chain2-blockT-mid1', 'chain2-blockT-mid2', 'chain2-blockT-lat1', 'chain2-blockT-lat2')
WINDOWS = {'chain2-blockT': tuple(range(LAYERS)), 'chain2-blockR2': tuple(range(LAYERS)),
           'chain2-blockT-ear1': (0, 1, 2, 3, 4, 5, 6), 'chain2-blockT-ear2': tuple(range(7, 14)),
           'chain2-blockT-mid1': tuple(range(14, 21)), 'chain2-blockT-mid2': tuple(range(21, 28)),
           'chain2-blockT-lat1': tuple(range(28, 34)), 'chain2-blockT-lat2': tuple(range(34, LAYERS))}
GROUPS = ('base', 'direct2', 'chain1', 'chain2') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 12 臂全覆 smoke/rehearsal（门全 exercised）
MATERIAL_TAG = 'unaided-colour-c19-glm9-subband.material.v1'
RAND_TAG = 'colour-c19-glm9-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain1=.50, chain2=.50, share=.10, dom=2.0)""")

# --- RULE text ---
rep("question='(推理维度首战/解引用-再绑定定位) C15-GLM 判 CHAIN-RESOLVED-TEACH-DOMINANT（E2，单跳链 KV 读取介导，share_T=0.8047）且名词位无预绑定（纯 H1）。C18 问两跳复合如何实现：H-REBIND（跳内解引用→再绑定写穿 rel2 C 位 KV，预测 teach 早/中窗阻断杀伤）vs H-DIRECT（答案位长程直读 teach，预测晚窗主导且 rebind 位无信号）vs H-MIXED。判决：chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) → CHAIN2-RESOLVED-<LOC>（E2 E+1；LOC=REBIND-EARLY 当 share_early≥0.10 且为三窗最大 / DIRECT-LATE 当 share_late 最大 / MIXED-WINDOWS）；chain2≥0.50 但两 share≤0.10 → CHAIN2-DISTRIBUTED（D16）；chain2<0.50 且 chain1≥0.50 → CHAIN2-NULL（两跳复合失败，E 负结果记账，止损）；chain1<0.50 → CHAIN1-LOW（异常复检，C15 同生成器 0.8906）；direct2<0.60 → NULL-CONTROL-ABSENT；base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。'",
"question='(家族第 3 轮/亚带细化) C18 判 CHAIN2-RESOLVED-MIXED-WINDOWS（E2 线索 E+1）：chain2=0.5625、share_T=0.4844、share_R2=0.0078、三窗 share 0.4219/0.4297/0.3672（Σ≈1.22 无单窗主导，同 C13 可加性破坏）。C19 问：三窗均匀是「每窗独立承重」还是「更细亚带内存在主导核」？H-NARROW（某半带主导，max≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>，E2 E+1）vs H-ROBUST-MIXED（六半带仍均匀 → CHAIN2-MIXED-CONFIRMED，D16：可加性破坏跨尺度稳健）。判决：chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 且 max 亚带份额≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>（E2 E+1；BAND∈ear1/ear2/mid1/mid2/lat1/lat2）；chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 但无主导亚带 → CHAIN2-MIXED-CONFIRMED（D16）；chain2<0.50 且 chain1≥0.50 → CHAIN2-NULL（止损）；chain1<0.50 → CHAIN1-LOW；direct2<0.60 → NULL-CONTROL-ABSENT；base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。'"),
rep("material='64 伪词三元组 (A,B,C)（C15 gen_pseudowords 移植复用，GLM 分词器：排除色词子串、roundtrip、≤3 token、确定性 seed=2026120818）。句式：teach=The {A} is {c}.；rel=The {B} has the same color as the {A}.；rel2=The {C} has the same color as the {B}.；dirC=The {C} is {c}.；filler×2 同 C15；ask=Question: ... the {X}? Answer:。新增行字段 rebind_span=被问名词在 ask 前最近提及句中的 token 跨度（GLM BPE char-offset 定位+连续性断言；E4b 验证模式）：chain2 族=rel2 内 C；chain1=rel 内 B；direct2=dirC 内 C；base=ask 内 C。9 臂 × 64 三元组 × 2 帧=1152 行；MATERIAL_TAG=unaided-colour-c18-glm9-deref.material.v1。单模型 GLM-4-9B BF16 单快照。'",
"material='64 伪词三元组 (A,B,C)（C15/C18 同生成器同 seed=2026120818：三元组与帧与 C18 逐位一致，跨轮可比；GLM 分词器：排除色词子串、roundtrip、≤3 token）。句式同 C18：teach/rel/rel2/dirC/filler×2/ask；rebind_span 行字段同 C18。12 臂 × 64 三元组 × 2 帧=1536 行；MATERIAL_TAG=unaided-colour-c19-glm9-subband.material.v1。单模型 GLM-4-9B BF16 单快照。'"),
rep("layout='9 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=span 级 keys（R-MET-56 家族）：全深度 blockT/blockR2=天花板；三分窗 blockT-early(L0-13)/mid(L14-27)/late(L28-39)=解引用定位（架构先验带；GLM 读出峰 L23-27[e3r]/颜色读出 L28-32[C12]，带边界不按数据峰微调）。窗口化臂接线门附加：窗口起点前各层投影差恒 0（因果性）且窗内最大差>0。颜色读出方向=glm_choices 输入嵌入行单位化（自包含）。'",
"layout='12 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=span 级 keys（R-MET-56 家族）：全深度 blockT/blockR2=天花板锚（复现 C18）；六半带=三窗各分半（ear1 L0-6/ear2 L7-13；mid1 L14-20/mid2 L21-27；lat1 L28-33/lat2 L34-39；C18 三窗的等分细化，边界仍架构先验不按数据峰微调）。窗口化臂接线门附加：窗口起点前各层投影差恒 0（因果性）且窗内最大差>0。颜色读出方向=glm_choices 输入嵌入行单位化（自包含）。'"),
rep("arms='9 臂：base（仅 ask C，地板 1/11）；direct2（teach(A)+filler+dirC+ask C，控制）；chain1（teach+filler+rel+ask B，单跳参照，复现门 ≥0.50）；chain2（teach+filler+rel+filler2+rel2+ask C，两跳主臂）；chain2-blockT/blockR2（全深度）；chain2-blockT-early/mid/late（窗口化）。R-MTH-37：行字段显式，臂差异断言（chain2 vs base logits 差>0；各阻断臂 vs chain2 逐层投影差>0，窗口化臂加 pre=0 断言）。'",
"arms='12 臂：base（仅 ask C，地板 1/11）；direct2（teach+filler+dirC+ask C，控制）；chain1（teach+filler+rel+ask B，单跳参照，复现门 ≥0.50）；chain2（teach+filler+rel+filler2+rel2+ask C，两跳主臂）；chain2-blockT/blockR2（全深度锚）；chain2-blockT-ear1/ear2/mid1/mid2/lat1/lat2（六半带）。R-MTH-37：行字段显式，臂差异断言（chain2 vs base logits 差>0；各阻断臂 vs chain2 逐层投影差>0，半带臂加 pre=0 断言）。'"),
rep("endpoints='行为终点：末位十一色组分 argmax==taught。三位置投影终点：ask 名词位、末位、rebind 位（各 40 层 × 11 色全曲线，D25）。rebind 写穿剖面（无硬门）：rebind 位 taught-margin 逐层曲线，chain2−direct2 差按四段带（L0-9/10-19/20-29/30-39）取峰；>0.05 → 写穿信号存在（H2-KV 剖面级）。基线硬门 direct2≥0.60；泄漏门 base≤0.30；复现门 chain1≥0.50。判据优先级 预测>剖面>点陈述（D24）。'",
"endpoints='行为终点：末位十一色组分 argmax==taught。三位置投影终点：ask 名词位、末位、rebind 位（各 40 层 × 11 色全曲线，D25）。rebind 写穿剖面（无硬门）同 C18。新增副报（C18 离线再分析升级为预注册剖面）：white 回退分层——chain2 失败 case 中 winner==white 占比（格式先验回退，C15 79%/C18 80% 复现锚），并报六半带 share 在检索成功子集的分量。基线硬门 direct2≥0.60；泄漏门 base≤0.30；复现门 chain1≥0.50。判据优先级 预测>剖面>点陈述（D24）。'"),
rep("gates='技术门：roundtrip 1152/1152 逐位；每臂首包 repeat 逐位相等；chain2 vs base logits 差>0；全深度阻断臂 vs chain2 全深度投影差>0；窗口化臂 pre 窗差恒 0+窗内差>0；三投影形状断言 (n,40,11)×3。基线硬门：direct2≥0.60 否则 NULL-CONTROL-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED。复现门：chain1<0.50 → CHAIN1-LOW（禁解读 chain2）。'",
"gates='技术门：roundtrip 1536/1536 逐位；每臂首包 repeat 逐位相等；chain2 vs base logits 差>0；全深度阻断臂 vs chain2 全深度投影差>0；半带臂 pre 窗差恒 0+窗内差>0；三投影形状断言 (n,40,11)×3。基线硬门：direct2≥0.60 否则 NULL-CONTROL-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED。复现门：chain1<0.50 → CHAIN1-LOW（禁解读 chain2）。全深度锚复现检查（非门）：share_T 与 C18 0.4844 同量级（±0.15 带内报告）。'"),
rep("main='acc(arm)=P(argmax==taught)。share_T=acc(chain2)−acc(chain2-blockT)；share_R2=acc(chain2)−acc(chain2-blockR2)；share_early/mid/late=acc(chain2)−acc(对应窗臂)。主判：CHAIN2-RESOLVED-<LOC> 当 acc(chain2)≥0.50 且 (share_T>0.10 或 share_R2>0.10)，LOC 按三窗份额定位。跨模型对照锚（报告非门）：C15 4B chain=0.984 / GLM chain=0.8906。副报：rebind 位写穿增益曲线；blockR2 混淆并列（同时移除 B 线索与 C 上下文第二键）。'",
"main='acc(arm)=P(argmax==taught)。share_T=acc(chain2)−acc(chain2-blockT)；share_R2=acc(chain2)−acc(chain2-blockR2)；share_ear1/ear2/mid1/mid2/lat1/lat2=acc(chain2)−acc(对应半带臂)。主判（形状判据，禁绝对差阈值）：max 亚带份额≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>；否则 → CHAIN2-MIXED-CONFIRMED（D16）。副报：white 回退分层（失败 case winner==white 占比，对照 C15 0.7857/C18 0.8036）；rebind 位写穿增益曲线；blockR2 混淆并列（同 C18）。'"),
rep("verdict='1 技术门未过或泄漏→TECH-FAIL/LEAK-DETECTED。2 direct2<0.60→NULL-CONTROL-ABSENT（E 集 NULL）。3 chain1<0.50→CHAIN1-LOW（异常复检；E 集 NULL）。4 CHAIN2-RESOLVED-<LOC>→E2 线索 E+1（两跳复合 KV 读取介导+窗口定位；rebind 增益副报）。5 CHAIN2-DISTRIBUTED→D16。6 CHAIN2-NULL→E 负结果记账（推理维度：再绑定环节缺失；止损不重开同设计，转 P2）。判决后不调阈值；修订仅预注册追加 §7。'",
"verdict='1 技术门未过或泄漏→TECH-FAIL/LEAK-DETECTED。2 direct2<0.60→NULL-CONTROL-ABSENT（E 集 NULL）。3 chain1<0.50→CHAIN1-LOW（异常复检；E 集 NULL）。4 CHAIN2-LOC-<BAND>→E2 线索 E+1（复合链读取核定位）。5 CHAIN2-MIXED-CONFIRMED→D16（可加性破坏跨尺度稳健：读取分布式结构入账，止损亚带路线）。6 CHAIN2-NULL→E 负结果记账（止损不重开同设计，转 P2）。判决后不调阈值；修订仅预注册追加 §7。家族预算：C15/C18/C19=3 轮满额（D12），本轮后本子空间止损。'"),
rep("power='64 三元组 × 2 帧（n=128/臂）。floor 0.091 vs 主门 0.50 power>0.999；share MDE≈0.10（D19/D23）。1152 行 GLM 层流估单段 ≤22 min；CAP=2400s。smoke=rehearsal=全部 9 臂（门全 exercised）。'",
"power='64 三元组 × 2 帧（n=128/臂）。floor 0.091 vs 主门 0.50 power>0.999；share MDE≈0.10（D19/D23）；2× 主导判据 MDE：次大份额 ~0.1 时主导份额检出阈 ~0.24。1536 行 GLM 层流估单段 ≤28 min；CAP=2400s。smoke=rehearsal=全部 12 臂（门全 exercised）。'"),
rep("scope='只检验伪词颜色域、GLM-4-9B 单快照（D10/D22）。层带为架构先验非数据峰。rebind 位投影是剖面不是因果（几何≠计算已证：写穿不存在不否定 KV 级再绑定——双流解耦）。CHAIN2-NULL 止损：不重开同设计（预注册 §6）。E 集记账见 verdict。'",
"scope='只检验伪词颜色域、GLM-4-9B 单快照（D10/D22）。半带边界为架构先验非数据峰。MIXED-CONFIRMED 只说「无主导核」不否定分布式读取（D5/D16）。white 分层是剖面副报非门。家族预算满额止损（D12）。E 集记账见 verdict。'"),

# --- analyse: shares ---
rep("""    shT=round(acc_chain2-acc.get('chain2-blockT',float('nan')),4)
    shR2=round(acc_chain2-acc.get('chain2-blockR2',float('nan')),4)
    shE=round(acc_chain2-acc.get('chain2-blockT-early',float('nan')),4)
    shM=round(acc_chain2-acc.get('chain2-blockT-mid',float('nan')),4)
    shL=round(acc_chain2-acc.get('chain2-blockT-late',float('nan')),4)""",
"""    shT=round(acc_chain2-acc.get('chain2-blockT',float('nan')),4)
    shR2=round(acc_chain2-acc.get('chain2-blockR2',float('nan')),4)
    SB_KEYS=('chain2-blockT-ear1','chain2-blockT-ear2','chain2-blockT-mid1','chain2-blockT-mid2','chain2-blockT-lat1','chain2-blockT-lat2')
    sb={k:round(acc_chain2-acc.get(k,float('nan')),4) for k in SB_KEYS}
    shE,shM,shL=sb['chain2-blockT-ear2'],sb['chain2-blockT-mid2'],sb['chain2-blockT-lat1']  # 兼容字段
    c2m=S[G=='chain2'].argmax(-1);c2t=win[G=='chain2']
    c2fail=~(c2m==c2t)
    white_n=int((c2m[c2fail]==COLORS.index('white')).sum());fail_n=int(c2fail.sum())
    white_fallback=round(white_n/max(1,fail_n),4)
    ok_only={k:round(float((S[G==k].argmax(-1)[S[G=='chain2'].argmax(-1)==win[G=='chain2']]==win[G==k][S[G=='chain2'].argmax(-1)==win[G=='chain2']]).mean()),4) for k in SB_KEYS}""")

# --- verdict logic ---
rep("""    th=THRESHOLDS;label='DEREF@9arm'""",
"""    th=THRESHOLDS;label='SUBBAND@12arm'""")
rep("""    elif acc_chain2>=th['chain2'] and (shT>th['share'] or shR2>th['share']):
        if shE>=th['share'] and shE>=max(shM,shL): loc='REBIND-EARLY'
        elif shL>=th['share'] and shL>=max(shE,shM): loc='DIRECT-LATE'
        else: loc='MIXED-WINDOWS'
        rw='rebind写穿信号存在' if rebind_gain>0.05 else 'rebind位无写穿信号'
        verdict=dict(verdict=f'CHAIN2-RESOLVED-{loc}（chain2={acc_chain2}，chain1={acc_chain1}，share_T={shT}，share_R2={shR2}；early/mid/late={shE}/{shM}/{shL}；{rw}增益={rebind_gain}@{rebind_band}；E2 线索 E+1）× {label}',
            next_step='两跳复合 KV 读取介导成立：亚带细化定位；rebind 位 KV 级 patch 检验；P2 结晶扫描')
    elif acc_chain2>=th['chain2']:
        verdict=dict(verdict=f'CHAIN2-DISTRIBUTED（chain2={acc_chain2} 但 share≤{th["share"]}，D16）× {label}',
            next_step='读取分布超出现有 span/窗探针；升亚带扫描')""",
"""    elif acc_chain2>=th['chain2'] and (shT>th['share'] or shR2>th['share']):
        svals=[sb[k] for k in SB_KEYS]
        smax=max(svals);s2=sorted(svals)[-2]
        band=SB_KEYS[svals.index(smax)].replace('chain2-blockT-','').upper()
        rw='rebind写穿信号存在' if rebind_gain>0.05 else 'rebind位无写穿信号'
        wf=f'white回退={white_fallback}（C15 0.7857/C18 0.8036 锚）'
        if smax>=th['dom']*max(s2,1e-9) and smax>th['share']:
            verdict=dict(verdict=f'CHAIN2-LOC-{band}（chain2={acc_chain2}，chain1={acc_chain1}，share_T={shT}，share_R2={shR2}；半带份额 ear1/ear2/mid1/mid2/lat1/lat2={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]}；{rw}增益={rebind_gain}@{rebind_band}；{wf}；E2 线索 E+1）× {label}',
                next_step='读取核定位：核内逐层细化+keys/values 分离 patch；P2 结晶扫描')
        else:
            verdict=dict(verdict=f'CHAIN2-MIXED-CONFIRMED（chain2={acc_chain2}，share_T={shT}，share_R2={shR2}；半带份额={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]}；max={smax}<{th["dom"]}×次大={s2}；{rw}增益={rebind_gain}@{rebind_band}；{wf}；D16）× {label}',
                next_step='可加性破坏跨尺度稳健：分布式读取结构入账，止损亚带路线；keys/values 分离 patch 与 P2 结晶扫描续')
    elif acc_chain2>=th['chain2']:
        verdict=dict(verdict=f'CHAIN2-DISTRIBUTED（chain2={acc_chain2} 但 share≤{th["share"]}，D16）× {label}',
            next_step='读取分布超出现有 span/半带探针；keys/values 分离 patch')""")

# --- conclusion dict ---
rep("        share_T=J(shT),share_R2=J(shR2),share_early=J(shE),share_mid=J(shM),share_late=J(shL),",
    "        share_T=J(shT),share_R2=J(shR2),share_early=J(shE),share_mid=J(shM),share_late=J(shL),\n        subband_shares=J(sb),subband_ok_only=J(ok_only),white_fallback=J(white_fallback),white_fail_n=J(fail_n),")
rep("        rules_note='R-MTH-37 wiring (windowed arms pre-window zero + in-window >0); R-MTH-41 family#frame pairing; R-MET-55-family baseline hard gate (direct2 >= 0.60); leak gate; replication gate chain1 >= 0.50; windowed span blocks localize dereference reads (prereg section 2).')",
    "        rules_note='R-MTH-37 wiring (half-band arms pre-window zero + in-window >0); R-MTH-41 family#frame pairing; R-MET-55-family baseline hard gate (direct2 >= 0.60); leak gate; replication gate chain1 >= 0.50; shape-based dominance criterion (max >= 2x second, no absolute thresholds); white-fallback stratification side-report (prereg section 5).')")
rep("    prof=['# C18 解引用-再绑定定位（GLM-4-9B，64 伪词三元组）剖面','',",
    "    prof=['# C19 两跳链亚带细化（GLM-4-9B，64 伪词三元组×12 臂）剖面','',")
rep("""        f"share_T={shT} share_R2={shR2} | early/mid/late={shE}/{shM}/{shL} | rebind增益={rebind_gain}@{rebind_band}",""",
"""        f"share_T={shT} share_R2={shR2} | 半带 ear1/ear2/mid1/mid2/lat1/lat2={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]} | white回退={white_fallback} | rebind增益={rebind_gain}@{rebind_band}",""")

# --- selftest FR ---
rep("""    FR_RES=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-early':26/32,
           'chain2-blockT-mid':14/32,'chain2-blockT-late':12/32})
    FR_NULL2=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=28/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':28/32,'chain2-blockT-early':28/32,
           'chain2-blockT-mid':28/32,'chain2-blockT-late':28/32})
    FR_CA=dict(base=30/32,direct2=24/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-early':26/32,
           'chain2-blockT-mid':14/32,'chain2-blockT-late':12/32})
    FR_LOW1=dict(base=30/32,direct2=3/32,chain1=28/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-early':26/32,
           'chain2-blockT-mid':14/32,'chain2-blockT-late':12/32})""",
"""    FR_RES=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})
    FR_MIX=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':12/32,'chain2-blockT-ear1':14/32,
           'chain2-blockT-ear2':14/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':14/32,
           'chain2-blockT-lat1':14/32,'chain2-blockT-lat2':14/32})
    FR_NULL2=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=28/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':28/32,'chain2-blockT-ear1':28/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':28/32,'chain2-blockT-mid2':28/32,
           'chain2-blockT-lat1':28/32,'chain2-blockT-lat2':28/32})
    FR_CA=dict(base=30/32,direct2=24/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})
    FR_LOW1=dict(base=30/32,direct2=3/32,chain1=28/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})""")
rep("""        FR={'null2':FR_NULL2,'controlabsent':FR_CA,'low1':FR_LOW1}.get(scen,FR_RES)""",
"""        FR={'null2':FR_NULL2,'controlabsent':FR_CA,'low1':FR_LOW1,'mixed':FR_MIX}.get(scen,FR_RES)""")
rep("""    got={sc:run(sc) for sc in ('resolved','null2','controlabsent','low1','techfail')}
    assert got['resolved'].startswith('CHAIN2-RESOLVED-REBIND-EARLY'),got
    assert got['null2'].startswith('CHAIN2-NULL'),got""",
"""    got={sc:run(sc) for sc in ('resolved','mixed','null2','controlabsent','low1','techfail')}
    assert got['resolved'].startswith('CHAIN2-LOC-EAR2'),got
    assert got['mixed'].startswith('CHAIN2-MIXED-CONFIRMED'),got
    assert got['null2'].startswith('CHAIN2-NULL'),got""")

# --- freeze plan / launch reason ---
rep("""    plan=old|dict(title='C18 解引用-再绑定 span×层联合定位：两跳链复合机制检验（GLM-9B，窗口化 span 阻断）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 运行时解引用）：答位经关系句解引用第一跳 → blockT 最伤（share_T>share_R）→ CHAIN-RESOLVED-TEACH-DOMINANT（E2 线索 E+1）；备择一（H2 预绑定）：blockR 最伤且 B 名词位出现 taught-margin 抬升 → CHAIN-RESOLVED-REL-MEDIATED；备择二：两 share≤0.10 → CHAIN-DISTRIBUTED（D16）；备择三：chain<0.50 → CHAIN-NULL（组合失败，E 负结果）；备择四：NULL-CONTROL-ABSENT / LEAK-DETECTED / TECH-FAIL。',""",
"""    plan=old|dict(title='C19 两跳链亚带细化：三窗分半定位读取核（GLM-9B，六半带 span 阻断）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H-NARROW）：三窗均匀内有主导半带核 → CHAIN2-LOC-<BAND>（E2 线索 E+1）；备择一（H-ROBUST-MIXED）：六半带仍均匀 → CHAIN2-MIXED-CONFIRMED（D16，可加性破坏跨尺度稳健）；备择二：chain2<0.50 → CHAIN2-NULL（止损）；备择三：NULL-CONTROL-ABSENT / LEAK-DETECTED / TECH-FAIL。',""")
rep("""        dataset=old['dataset']|dict(id='unaided-colour-c18-glm9-deref',revision='v1',case_count=len(qs),exposure=RULE['material'],""",
"""        dataset=old['dataset']|dict(id='unaided-colour-c19-glm9-subband',revision='v1',case_count=len(qs),exposure=RULE['material'],""")
rep("""        archive_reason='COLOUR_C18_GLM9_DEREF_PREREG_v1 的预注册执行（推理维度首战）：C15-GLM 判 CHAIN-RESOLVED-TEACH-DOMINANT（E2）后，两跳复合实现结构定位（H-REBIND vs H-DIRECT）。9 臂 × 64 伪词三元组 × 2 帧=1152 行；窗口化 span 阻断（L0-13/14-27/28-39，架构先验带）+ rebind 位第三投影。中心无同口径运行（方法键与关键词查重）。',""",
"""        archive_reason='COLOUR_C19_GLM9_SUBBAND_PREREG_v1 的预注册执行（C15/C18 家族第 3 轮，D12 预算满额）：C18 判 CHAIN2-RESOLVED-MIXED-WINDOWS（三窗 0.42/0.43/0.37 无单窗主导）后，三窗各分半定位读取核（H-NARROW vs H-ROBUST-MIXED）。12 臂 × 64 伪词三元组 × 2 帧=1536 行（材料与 C18 同 seed 同生成器逐位一致）；半带 span 阻断（ear1/ear2/mid1/mid2/lat1/lat2）+ white 回退分层副报。中心无同口径运行（方法键与关键词查重）。',""")

# --- schema / titles ---
rep("conclusion=dict(schema='unaided-colour-c18-glm9-deref.conclusion.v1',method=METHOD,rules=RULE,",
    "conclusion=dict(schema='unaided-colour-c19-glm9-subband.conclusion.v1',method=METHOD,rules=RULE,")

# --- prereg filename refs ---
if fails:
    print('FAIL')
    for f in fails:
        print(' ', f)
    sys.exit(1)
SRC.write_text(text, encoding='utf-8')
print('all replacements ok')
