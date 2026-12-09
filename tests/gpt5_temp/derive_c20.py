# -*- coding: utf-8 -*-
"""Derive C20 (keys/values split) from C18 script. Line/anchor-level replacement."""
import re
from pathlib import Path

SRC = Path('tests/gpt5/unaided_colour_c18_glm9_deref.py')
DST = Path('tests/gpt5/unaided_colour_c20_glm9_kvsplit.py')
t = SRC.read_text(encoding='utf-8')
n_sub = 0


def rep(old, new):
    global t, n_sub
    c = t.count(old)
    assert c == 1, (c, old[:80])
    t = t.replace(old, new)
    n_sub += 1


def rep_line(prefix, new_line):
    global t, n_sub
    lines = t.split('\n')
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    assert len(hits) == 1, (len(hits), prefix[:60])
    lines[hits[0]] = new_line
    t = '\n'.join(lines)
    n_sub += 1


# ---------- 1. docstring ----------
NEW_DOC = '''"""
Step C20-GLM: keys/values split span blocking to adjudicate the rel2 value-path
hypothesis (GLM-4-9B, 40 layers, kv_bf_glm9 layer-streaming engine). C18 judged
CHAIN2-RESOLVED-MIXED-WINDOWS (E2) with share_R2(keys)=0.0078 ~ zero: rel2 keys
are NOT on the answer addressing path. Unexcluded alternative: rel2 may act via
the VALUE path (attention reads its values even if keys are masked). C20 blocks
teach/rel2 spans on keys only / values only (v rows zeroed) / both, full depth.

Design: 10 arms x 64 pseudo triples (A,B,C) x 2 frames = 1280 rows:
  base / direct2 (hard gate >= 0.60) / chain1 (replication gate >= 0.50) /
  chain2 (two-hop main; C18/C19 anchor 0.5625)
  + chain2-blockT-keys / -values / -kv  (full-depth; keys arm = C18 anchor 0.0781)
  + chain2-blockR2-keys / -values / -kv (full-depth; keys arm = C18 anchor 0.5625).

Main judgement (prereg COLOUR_C20_GLM9_KVSPLIT_PREREG_v1):
  TECH-FAIL(values shim): share_Tv < 0.10 (v-zeroing has no behavioural effect).
  REPLICATION-FAIL: share_T < 0.10 or share_R2k > 0.03 (C18 anchors lost).
  VALUE-PATH-CONFIRMED (E2, E+1): share_R2v >= 0.10 (rel2 acts via values).
  REL2-ABSENT-ADDRESSING (E1): share_R2v < 0.05 and share_R2k < 0.05
      (rel2 carries neither keys nor values into answer addressing; H1 reinforced).
  MIXED-PARTIAL (D16): share_R2v in [0.05, 0.10) or inconsistent with keys.
  CHAIN1-LOW / CHAIN2-LOW: anchors lost.  NULL-CONTROL-ABSENT: direct2 < 0.60.
  LEAK-DETECTED: base > 0.30.  TECH-FAIL: wiring gates.
"""'''
t = re.sub(r'^""".*?"""', NEW_DOC, t, count=1, flags=re.S)
n_sub += 1

# ---------- 2. identity lines ----------
rep_line("METHOD = ", "METHOD = 'unaided-colour-c20-glm9-kvsplit.v1'")
rep_line("RUN = ", "RUN = 'unaided-colour-c20-glm9-kvsplit-v1'")
rep_line("OUT = RESULT / 'unaided_colour_c18_glm9_deref_v1'", "OUT = RESULT / 'unaided_colour_c20_glm9_kvsplit_v1'")
rep_line("SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c18_glm9_smoke'", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c20_kvsplit_smoke'")
rep_line("SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c18_glm9_selftest'", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c20_glm9_selftest'")
rep_line("REH = REPO / 'tests/gpt5_temp/unaided_colour_c18_glm9_rehearsal'", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c20_kvsplit_rehearsal'")
rep_line("MATERIAL_TAG = ", "MATERIAL_TAG = 'unaided-colour-c20-glm9-kvsplit.material.v1'  # generator identical to C18 (same seed); tag distinguishes run")

# ---------- 3. arms ----------
rep("""BLOCK_ARMS = ('chain2-blockT', 'chain2-blockR2', 'chain2-blockT-early', 'chain2-blockT-mid', 'chain2-blockT-late')
WINDOWS = {'chain2-blockT': tuple(range(LAYERS)), 'chain2-blockR2': tuple(range(LAYERS)),
           'chain2-blockT-early': EARLY, 'chain2-blockT-mid': MID, 'chain2-blockT-late': LATE}""",
    """BLOCK_ARMS = ('chain2-blockT-keys', 'chain2-blockT-values', 'chain2-blockT-kv',
              'chain2-blockR2-keys', 'chain2-blockR2-values', 'chain2-blockR2-kv')
WINDOWS = {arm: tuple(range(LAYERS)) for arm in BLOCK_ARMS}  # C20: full depth only (keys/values split, no windowed arms)""")

# ---------- 4. run_group block_mode ----------
rep("    is_block=gname in WINDOWS  # 阻断臂按 WINDOWS[gname] 层集阻断（全深度或窗口化）",
    """    is_block=gname in WINDOWS
    block_mode=('values' if gname.endswith('-values') else ('kv' if gname.endswith('-kv') else 'keys'))""")
rep("""            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)  # glm9: GQA q_dim!=hidden""",
    """            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                if is_block and b in blocked_layers and block_mode in ('values','kv'):
                    v=v.masked_fill(blocked,0.)  # C20: zero v rows at blocked positions (keys stay visible)
                z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)  # glm9: GQA q_dim!=hidden""")
rep("""                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)""",
    """                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    if is_block and b in blocked_layers and block_mode in ('values','kv'):
                        v=v.masked_fill(blocked,0.)
                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)""")

# ---------- 5. analyse shares ----------
rep("""    shT=round(acc_chain2-acc.get('chain2-blockT',float('nan')),4)
    shR2=round(acc_chain2-acc.get('chain2-blockR2',float('nan')),4)
    shE=round(acc_chain2-acc.get('chain2-blockT-early',float('nan')),4)
    shM=round(acc_chain2-acc.get('chain2-blockT-mid',float('nan')),4)
    shL=round(acc_chain2-acc.get('chain2-blockT-late',float('nan')),4)""",
    """    shT=round(acc_chain2-acc.get('chain2-blockT-keys',float('nan')),4)
    shTv=round(acc_chain2-acc.get('chain2-blockT-values',float('nan')),4)
    shR2k=round(acc_chain2-acc.get('chain2-blockR2-keys',float('nan')),4)
    shR2v=round(acc_chain2-acc.get('chain2-blockR2-values',float('nan')),4)
    shR2kv=round(acc_chain2-acc.get('chain2-blockR2-kv',float('nan')),4)""")

# ---------- 6. rebind curve arm refs ----------
rep("        if 'chain2-blockT' in arms:\n            rebind_curves['chain2-blockT']={f'L{l}':round(float(margin(PRB,'chain2-blockT')[l]),3) for l in range(0,LAYERS,4)}",
    "        if 'chain2-blockT-keys' in arms:\n            rebind_curves['chain2-blockT-keys']={f'L{l}':round(float(margin(PRB,'chain2-blockT-keys')[l]),3) for l in range(0,LAYERS,4)}")

# ---------- 7. verdict block ----------
i = t.index("    th=THRESHOLDS;label=")
j = t.index("    conclusion=dict(")
NEW_VERDICT = """    th=THRESHOLDS;label='KVSplit@10arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif floor>th['leak']:
        verdict=dict(verdict=f'LEAK-DETECTED（base acc={floor} > {th["leak"]}）× {label}',
            next_step='核查材料与计分后重跑')
    elif acc_direct2<th['base_gate']:
        verdict=dict(verdict=f'NULL-CONTROL-ABSENT（direct2 acc={acc_direct2} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='直接教学控制失败：禁继续解读，先修控制')
    elif acc_chain1<th['chain1']:
        verdict=dict(verdict=f'CHAIN1-LOW（chain1={acc_chain1} < {th["chain1"]}；C15/C18 同生成器判 0.8906/0.9375，异常复检）× {label}',
            next_step='禁解读 chain2；核查材料/引擎后复检')
    elif acc_chain2<th['chain2']:
        verdict=dict(verdict=f'CHAIN2-LOW（chain2={acc_chain2} < {th["chain2"]}；C18/C19 锚 0.5625，异常复检）× {label}',
            next_step='禁解读 share；核查材料/引擎后复检')
    elif shTv<th['share']:
        verdict=dict(verdict=f'TECH-FAIL（values shim 阳性对照未达：share_Tv={shTv} < {th["share"]}，v 置零无行为效应）× {label}',
            next_step='values 阻断 shim 无效：改干预形式（均值替换/降幂）后重跑')
    elif shT<th['share'] or shR2k>0.03:
        verdict=dict(verdict=f'REPLICATION-FAIL（C18 锚不复现：share_T={shT}（锚 0.4844）/ share_R2k={shR2k}（锚 0.0078））× {label}',
            next_step='先解释锚漂移再解读')
    elif shR2v>=th['share']:
        verdict=dict(verdict=f'VALUE-PATH-CONFIRMED（chain2={acc_chain2}，share_R2v={shR2v}≥{th["share"]}；rel2 经 value 路径参与答案寻址；share_R2k={shR2k} share_Tv={shTv} share_R2kv={shR2kv}；E2 线索 E+1）× {label}',
            next_step='rel2 有 value 侧贡献：拆协同结构；zh-conflict 机理')
    elif shR2v<0.05 and shR2k<0.05:
        verdict=dict(verdict=f'REL2-ABSENT-ADDRESSING（chain2={acc_chain2}，share_R2v={shR2v}<0.05 且 share_R2k={shR2k}<0.05；rel2 keys+values 双零效应，H1 单解引用强化；E1 剖面）× {label}',
            next_step='rel2 非寻址载体：查 rel2 格式作用；zh-conflict 机理；P2 几何重设计')
    else:
        verdict=dict(verdict=f'MIXED-PARTIAL（chain2={acc_chain2}，share_R2v={shR2v}∈[0.05,0.10) 或与 keys 不一致，D16）× {label}',
            next_step='效应存在未达阈：升样本量或按语言键分层复核')
"""
t = t[:i] + NEW_VERDICT + t[j:]
n_sub += 1

# ---------- 8. conclusion dict share line ----------
rep("        share_T=J(shT),share_R2=J(shR2),share_early=J(shE),share_mid=J(shM),share_late=J(shL),",
    "        share_T=J(shT),share_Tv=J(shTv),share_R2k=J(shR2k),share_R2v=J(shR2v),share_R2kv=J(shR2kv),")

# ---------- 9. profile lines ----------
rep("    prof=['# C18 解引用-再绑定定位（GLM-4-9B，64 伪词三元组）剖面','',",
    "    prof=['# C20 keys/values 分离阻断（GLM-4-9B，64 伪词三元组）剖面','',")
rep("        f\"share_T={shT} share_R2={shR2} | early/mid/late={shE}/{shM}/{shL} | rebind增益={rebind_gain}@{rebind_band}\",",
    "        f\"share_T={shT} share_Tv={shTv} | share_R2k={shR2k} share_R2v={shR2v} share_R2kv={shR2kv} | rebind增益={rebind_gain}@{rebind_band}\",")
rep("    (out/'c18-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')",
    "    (out/'c20-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')")

# ---------- 10. selftest FR dicts ----------
i = t.index("    FR_RES=dict(")
j = t.index("    def make():")
NEW_FR = """    FR_RES=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':20/32,'chain2-blockR2-kv':28/32})
    FR_REL2ABS=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':10/32,'chain2-blockR2-kv':10/32})
    FR_MIXED=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':12/32,'chain2-blockR2-kv':12/32})
    FR_VSHIM=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':10/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':10/32,'chain2-blockR2-kv':10/32})
    FR_REPL=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':10/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':20/32,'chain2-blockR2-kv':28/32})
    FR_NULL2=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=28/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':28/32,'chain2-blockR2-values':28/32,'chain2-blockR2-kv':28/32})
    FR_CA=dict(base=30/32,direct2=24/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':20/32,'chain2-blockR2-kv':28/32})
    FR_LOW1=dict(base=30/32,direct2=3/32,chain1=28/32,chain2=10/32,
        **{'chain2-blockT-keys':28/32,'chain2-blockT-values':28/32,'chain2-blockT-kv':28/32,
           'chain2-blockR2-keys':10/32,'chain2-blockR2-values':20/32,'chain2-blockR2-kv':28/32})
"""
t = t[:i] + NEW_FR + t[j:]
n_sub += 1

# ---------- 11. selftest FR selector + scenario rebind branch + assertions ----------
rep("        FR={'null2':FR_NULL2,'controlabsent':FR_CA,'low1':FR_LOW1}.get(scen,FR_RES)",
    "        FR={'rel2absent':FR_REL2ABS,'mixedpartial':FR_MIXED,'valuestechfail':FR_VSHIM,'replicationfail':FR_REPL,\n"
    "            'null2':FR_NULL2,'controlabsent':FR_CA,'low1':FR_LOW1}.get(scen,FR_RES)")
rep("            elif g=='chain2-blockT':", "            elif g=='chain2-blockT-keys':")
rep("""    got={sc:run(sc) for sc in ('resolved','null2','controlabsent','low1','techfail')}
    assert got['resolved'].startswith('CHAIN2-RESOLVED-REBIND-EARLY'),got
    assert got['null2'].startswith('CHAIN2-NULL'),got
    assert got['controlabsent'].startswith('NULL-CONTROL-ABSENT'),got
    assert got['low1'].startswith('CHAIN1-LOW'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""",
    """    got={sc:run(sc) for sc in ('resolved','rel2absent','mixedpartial','valuestechfail','replicationfail','null2','controlabsent','low1','techfail')}
    assert got['resolved'].startswith('VALUE-PATH-CONFIRMED'),got
    assert got['rel2absent'].startswith('REL2-ABSENT-ADDRESSING'),got
    assert got['mixedpartial'].startswith('MIXED-PARTIAL'),got
    assert got['valuestechfail'].startswith('TECH-FAIL'),got
    assert got['replicationfail'].startswith('REPLICATION-FAIL'),got
    assert got['null2'].startswith('CHAIN2-LOW'),got
    assert got['controlabsent'].startswith('NULL-CONTROL-ABSENT'),got
    assert got['low1'].startswith('CHAIN1-LOW'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""")

# ---------- 12. RULE dict ----------
i = t.index("RULE = dict(")
j = t.index("\n", t.index("    scope=", i))
NEW_RULE = """RULE = dict(
    question='（K/V 分离裁决）C18/C19 判两跳链 share_R2(keys)=0.0078 零效应但未排除 rel2 经 value 路径参与（attention 可读其 values 而不依赖 keys 可见性）。C20 问 rel2 在答案寻址中的真实角色：H-VALUE（rel2 经 value 路径，预测 blockR2-values 份额≥0.10）vs H-ABSENT（rel2 完全不参与寻址，keys+values 双零效应，H1 单解引用强化）vs H-MIXED。判决：share_Tv<0.10→TECH-FAIL（values shim 阳性对照未达）；share_T<0.10 或 share_R2k>0.03→REPLICATION-FAIL（C18 锚 0.4844/0.0078 漂移）；share_R2v≥0.10→VALUE-PATH-CONFIRMED（E2 线索 E+1）；share_R2v<0.05 且 share_R2k<0.05→REL2-ABSENT-ADDRESSING（E1 剖面）；其余→MIXED-PARTIAL（D16）。锚门：chain1≥0.50、chain2≥0.50、direct2≥0.60、base≤0.30。',
    material='64 伪词三元组 (A,B,C)（C15/C18 gen_pseudowords 同 seed=2026120818 移植复用，材料逐位一致实现跨轮可比）。句式同 C18：teach/rel/rel2/dirC/filler×2/ask。行字段同 C18（noun_span/rebind_span/teach_span/block_span）。10 臂 × 64 三元组 × 2 帧=1280 行；MATERIAL_TAG=unaided-colour-c20-glm9-kvsplit.material.v1。单模型 GLM-4-9B BF16 单快照。',
    layout='10 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=全深度 span 级（L0-39），三种模态：keys=attention 掩码遮列（C18 shim 原样）；values=qkv 后对被遮位置 v 行置零（keys 保持可见）；kv=两者同施。全部臂为全深度（无窗口化臂，接线门统一 _off 键——吸取 C18 round1 键名契约教训）。',
    arms='10 臂：base（仅 ask C，地板 1/11）；direct2（teach+filler+dirC+ask C，控制门≥0.60）；chain1（单跳参照≥0.50）；chain2（两跳主臂，锚 0.5625）；chain2-blockT-keys/-values/-kv（teach 全深度三模态）；chain2-blockR2-keys/-values/-kv（rel2 全深度三模态）。blockT-keys=C18 blockT 复现锚；blockR2-keys=C18 blockR2 复现锚。',
    endpoints='行为终点：末位十一色组分 argmax==taught。三位置投影终点同 C18（ask 名词位/末位/rebind 位，各 40 层×11 色全曲线）。rebind 写穿剖面（无硬门）同 C18。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 1280/1280 逐位；每臂首包 repeat 逐位相等（values/kv 臂 repeat 段同款 v 置零）；chain2 vs base logits 差>0；全部阻断臂 vs chain2 全深度投影差>0（_off=0、_in>0）。shim 阳性对照硬门：share_Tv≥0.10（v 置零必须有行为效应，否则 TECH-FAIL）。基线硬门 direct2≥0.60；泄漏门 base≤0.30；复现门 chain1≥0.50、chain2≥0.50、share_T≥0.10、share_R2k≤0.03。',
    main='acc(arm)=P(argmax==taught)。share_T=acc(chain2)−acc(chain2-blockT-keys)；share_Tv=acc(chain2)−acc(chain2-blockT-values)；share_R2k=acc(chain2)−acc(chain2-blockR2-keys)；share_R2v=acc(chain2)−acc(chain2-blockR2-values)；share_R2kv=acc(chain2)−acc(chain2-blockR2-kv)。主判见 question。跨模型对照锚（报告非门）：C18 share_T=0.4844/share_R2=0.0078；C19 复现逐位一致。',
    verdict='1 技术门未过或泄漏→TECH-FAIL/LEAK-DETECTED。2 direct2<0.60→NULL-CONTROL-ABSENT。3 chain1<0.50→CHAIN1-LOW。4 chain2<0.50→CHAIN2-LOW（C18/C19 锚 0.5625）。5 share_Tv<0.10→TECH-FAIL（values shim 无效）。6 share_T<0.10 或 share_R2k>0.03→REPLICATION-FAIL。7 share_R2v≥0.10→VALUE-PATH-CONFIRMED（E2 线索 E+1）。8 share_R2v<0.05 且 share_R2k<0.05→REL2-ABSENT-ADDRESSING（E1 剖面，H1 强化）。9 其余→MIXED-PARTIAL（D16）。判决后不调阈值；修订仅预注册追加 §7。',
    power='64 三元组 × 2 帧（n=128/臂）。share MDE≈0.10（D19/D23）；share_R2v 检测门 0.10 power>0.90（单侧，参照 C18 同 n）。1280 行 GLM 层流估单段 ≤24 min；CAP=2400s。smoke=rehearsal=全部 10 臂（门全 exercised）。',
    scope='只检验伪词颜色域、GLM-4-9B 单快照（D10/D22）。阻断为全深度架构先验非数据峰（C18/C19 已证分布式读取，全深度=天花板裁决位）。values 置零是强干预：行为效应由 share_Tv 阳性对照门把关。E 集记账见 verdict。')
"""
t = t[:i] + NEW_RULE + t[j + 1:]
n_sub += 1

# ---------- 13. schema + archive_reason ----------
rep_line("    conclusion=dict(schema=", "    conclusion=dict(schema='unaided-colour-c20-glm9-kvsplit.conclusion.v1',method=METHOD,rules=RULE,")
rep_line("        archive_reason=",
    "        archive_reason='COLOUR_C20_GLM9_KVSPLIT_PREREG_v1 的预注册执行（K/V 分离裁决）：C18/C19 判 share_R2(keys)=0.0078 零效应但 value 路径未排除。10 臂 × 64 伪词三元组 × 2 帧=1280 行；全深度 keys/values/kv 三模态 span 阻断 + values shim 阳性对照硬门。中心无同口径运行（方法键与关键词查重）。',")

DST.write_text(t, encoding='utf-8')
import ast
ast.parse(t)
print('derive ok, subs =', n_sub, '->', DST)

# residual scan
for pat in ('chain2-blockT-early', 'chain2-blockT-mid', 'chain2-blockT-late',
            "chain2-blockT'", "chain2-blockR2'", 'c18_glm9_deref', 'C18_',
            'share_R2=', 'DEREF@9arm', 'c18-profile', 'c18_glm9_selftest',
            'unaided-colour-c18', 'unaided_colour_c18'):
    c = t.count(pat)
    if c:
        print('RESIDUAL:', pat, c)
print('scan done')
