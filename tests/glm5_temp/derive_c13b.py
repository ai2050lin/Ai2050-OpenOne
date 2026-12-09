# -*- coding: utf-8 -*-
"""C13b 成对阻断交互矩阵实验脚本：从 C13 六带扫描脚本派生。
改动点：15 成对臂（两带层集并集）+ 同 run 单带份额重测 + 逐对可加零假设检验。
派生纪律：R-MTH-39 五例教训——launch 门逐处可达性自查；R-MTH-42——selftest 场景覆盖新判决档。
"""
import shutil, io

SRC = 'tests/gpt5/unaided_colour_c13_q4_bands.py'
DST = 'tests/gpt5/unaided_colour_c13b_q4_pairblocks.py'
shutil.copyfile(SRC, DST)
src = io.open(DST, encoding='utf-8').read()
PFX = 'near-k4-blockB'  # len=14

def rep(old, new, n=1):
    global src
    assert src.count(old) == n, f'anchor count {src.count(old)} != {n}: {old[:70]!r}'
    src = src.replace(old, new)

# ---- A. 路径与身份 ----
rep("OUT=RESULT/'unaided_colour_c13_q4_bands_v1'", "OUT=RESULT/'unaided_colour_c13b_q4_pairblocks_v1'")
rep("SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c13_smoke'", "SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c13b_smoke'")
rep("SYNTHETIC=REPO/'tests/glm5_temp/unaided_c13_selftest'", "SYNTHETIC=REPO/'tests/glm5_temp/unaided_c13b_selftest'")
rep("REH=REPO/'tests/gpt5_temp/unaided_colour_c13_rehearsal'", "REH=REPO/'tests/gpt5_temp/unaided_colour_c13b_rehearsal'")
rep("METHOD='unaided-colour-c13-q4-bands.v1'", "METHOD='unaided-colour-c13b-q4-pairblocks.v1'")
rep("MATERIAL_TAG='unaided-colour-c13-q4-bands.material.v1'", "MATERIAL_TAG='unaided-colour-c13b-q4-pairblocks.material.v1'")
rep("RAND_TAG='colour-c13-random|not-'+MATERIAL_TAG", "RAND_TAG='colour-c13b-random|not-'+MATERIAL_TAG")
rep("c13-profile.md", "c13b-profile.md", 5)

# ---- B. 预算（投影门可达性，R-MTH-39 预防） ----
rep("\nCAP=1200\n", "\nCAP=3600  # C13b 23 臂 3680 行，预计单段 ~550s；投影门 <CAP*0.5=1800s\n")

# ---- C. 阈值（新增成对交互判据） ----
rep("""THRESHOLDS=dict(sham=.02,alpha=.05,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60,closure=.15)""",
"""THRESHOLDS=dict(sham=.02,alpha=.05,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60,closure=.15,t_pair=.10,t_cover=.05)""")

# ---- D. 臂结构：15 成对臂 ----
rep("""GROUPS=('base','near-k4')+BAND_NAMES
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 8 臂全覆 smoke/rehearsal（1280 行，门全 exercised）
# 每臂阻断窗集合（R-MET-56：带位=均匀划分常量 L0–35 六带；可加性实证下各带份额直加≈flip4）
WINDOWS={name:band for name,band in zip(BAND_NAMES,BANDS)}""",
f"""PAIR_NAMES=tuple(f'near-k4-blockB{{i}}B{{j}}' for i in range(6) for j in range(i+1,6))
GROUPS=('base','near-k4')+BAND_NAMES+PAIR_NAMES
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 23 臂全覆 smoke/rehearsal（3680 行，门全 exercised）
# 每臂阻断窗集合（R-MET-56：带位=均匀划分常量 L0–35 六带；成对臂=两带层集并集，C13b 主判）
WINDOWS={{name:band for name,band in zip(BAND_NAMES,BANDS)}}
WINDOWS.update({{name:tuple(sorted(BANDS[int(name[{len(PFX)}])]+BANDS[int(name[{len(PFX)+2}])])) for name in PAIR_NAMES}})""")

# ---- E. 材料构建：成对臂也阻断教学 span ----
rep("                if g in BAND_NAMES:\n                    block_span=list(teach_span)",
    "                if g in BAND_NAMES or g in PAIR_NAMES:\n                    block_span=list(teach_span)")

# ---- F. acquire 层特异 fam：单带因果上游 + 成对并集 ----
rep("""                for bi,band in enumerate(BANDS):
                    g=f'near-k4-blockB{bi}'
                    if g in got:
                        # 带臂层特异：带前逐位相同 ==0；带内分歧 >0。
                        dl=diff_vs_near(g)
                        band_fam[f'blockB{bi}_off']=float(dl[:band[0]].max()) if band[0]>0 else 0.0
                        band_fam[f'blockB{bi}_in']=float(dl[band[0]:band[-1]+1].max())""",
f"""                for name in WINDOWS:
                    if name in got:
                        # 层特异门（因果上游定义，R-MTH-39 第五例修正）：上游层（<min 起点）diff==0；
                        # 带内/并集起点起分歧 >0（跨带中间层下游传播属预期，计入 in）。
                        dl=diff_vs_near(name)
                        if name in PAIR_NAMES:
                            s=int(name[len('{PFX}')]);e2=int(name[len('{PFX}')+2])
                            lo=BANDS[min(s,e2)][0]
                            band_fam[f'pairB{{s}}B{{e2}}_off']=float(dl[:lo].max()) if lo>0 else 0.0
                            band_fam[f'pairB{{s}}B{{e2}}_in']=float(dl[lo:].max())
                        else:
                            bi=BAND_NAMES.index(name);band=BANDS[bi]
                            band_fam[f'blockB{{bi}}_off']=float(dl[:band[0]].max()) if band[0]>0 else 0.0
                            band_fam[f'blockB{{bi}}_in']=float(dl[band[0]:band[-1]+1].max())""")

# ---- G. launch 门：单带 + 15 成对臂（R-MTH-39 预实跑自查：键名与 acquire 汇总一致） ----
rep("""    for bi,band in enumerate(BANDS):
        assert fam[f'blockB{bi}_off']==0.0 and fam[f'blockB{bi}_in']>0,f'band {bi} layer-specificity gate failed'""",
"""    for bi,band in enumerate(BANDS):
        assert fam[f'blockB{bi}_off']==0.0 and fam[f'blockB{bi}_in']>0,f'band {bi} layer-specificity gate failed'
    for i in range(6):
        for j in range(i+1,6):
            assert fam[f'pairB{i}B{j}_off']==0.0 and fam[f'pairB{i}B{j}_in']>0,f'pair {i}{j} layer-specificity gate failed'""")

# ---- H. report：tech_ok 加成对门 ----
rep("""        and all(fa[f'blockB{bi}_off']==0.0 and fa[f'blockB{bi}_in']>0 for bi in range(6)))""",
"""        and all(fa[f'blockB{bi}_off']==0.0 and fa[f'blockB{bi}_in']>0 for bi in range(6))
        and all(fa[f'pairB{i}B{j}_off']==0.0 and fa[f'pairB{i}B{j}_in']>0 for i in range(6) for j in range(i+1,6)))""")

# ---- I. report：成对交互计算（主判数据） ----
rep("""    sum_shares=float(sum(shares.values()))
    closure=abs(sum_shares-flip4)""",
"""    sum_shares=float(sum(shares.values()))
    closure=abs(sum_shares-flip4)
    # C13b 主判：成对交互 Δ_ij=flip(ij)−[flip4−s_i−s_j]（可加零假设逐对检验）
    tp=th['t_pair'];tc=th['t_cover'];pairres={};n_int=0
    for i in range(6):
        for j in range(i+1,6):
            key=f'near-k4-blockB{i}B{j}';m=(G==key)
            fpair=float((S[m].argmax(-1)==wrong[m]).mean()) if m.any() else float('nan')
            fpred=flip4-shares[i]-shares[j]
            delta=fpair-fpred
            if abs(delta)<=tp: typ='ADD'
            elif abs(fpair-min(flips[f'blockB{i}'],flips[f'blockB{j}']))<=tc: typ='COVER'
            elif delta< -tp: typ='REDUNDANT'
            else: typ='MIXED'
            if abs(delta)>tp: n_int+=1
            pairres[f'B{i}B{j}']=dict(flip=round(fpair,4),flip_pred=round(fpred,4),delta=round(float(delta),4),type=typ)""")

# ---- J. report：判决分支替换 ----
rep("""    elif closure<=th['closure']:
        verdict=dict(verdict=f'MAP-CLOSED（Σ share={sum_shares:.3f} vs flip4={flip4:.3f}，closure={closure:.3f}≤0.15）× {label}',
            next_step='读取分布图闭合（E 集 +1；4B 混合通路模型最终闭合：份额直加=总翻转）')
    elif sum_shares>flip4+th['closure']:
        verdict=dict(verdict=f'MAP-SUPERADD（Σ share={sum_shares:.3f}>flip4+0.15={flip4+0.15:.3f}，D16）× {label}',
            next_step='带间共享读取（同一读取位点被多带阻断重复计数）：D16 报告不占 E 名额')
    else:
        verdict=dict(verdict=f'MAP-SUBADD（Σ share={sum_shares:.3f}<flip4−0.15={flip4-0.15:.3f}，D16）× {label}',
            next_step='带间非加性交互：D16 报告不占 E 名额，须逐带联合臂再定位')""",
"""    elif n_int==0:
        verdict=dict(verdict=f'PAIR-ADDITIVE（15 对全部 |Δ|≤{tp}；六带超加为累积伪影）× {label}',
            next_step='带级读取可加在成对粒度成立（E 集 +1）：复合律只补一阶份额项')
    else:
        thist={}
        for v in pairres.values(): thist[v['type']]=thist.get(v['type'],0)+1
        verdict=dict(verdict=f'PAIR-INTERACTIVE（{n_int}/15 对 |Δ|>{tp}：'+','.join(f'{k}x{v}' for k,v in sorted(thist.items()))+f'）× {label}',
            next_step='二阶覆盖/冗余结构存在（E 集 +1）：按 pairres 逐对类型入算子代数 §7 r_ij 矩阵；B0B5 复制锚对照 C14 P3')""")

rep("    label='BANDS@6x6'", "    label='PAIRS@6x6x15'")
rep("        shares=J(shares),flips=J(flips),", "        shares=J(shares),flips=J(flips),pairres=J(pairres),n_int=J(n_int),")

# ---- K. profile 剖面文本 ----
rep("    prof=['# C13 六带扫描读取分布图（Qwen3-4B，80 物）剖面','',",
    "    prof=['# C13b 成对阻断交互矩阵（Qwen3-4B，80 物）剖面','',")
rep("""        " | ".join(f"B{bi}={flips[f'blockB{bi}']:.3f}(share {shares[bi]:.3f})" for bi in range(6)),""",
"""        " | ".join(f"B{bi}={flips[f'blockB{bi}']:.3f}(share {shares[bi]:.3f})" for bi in range(6)),
        " | ".join(f"{k}:{v['flip']:.3f}(pred{v['flip_pred']:.3f},Δ{v['delta']:+.3f},{v['type']})" for k,v in pairres.items()),""")

# ---- L. selftest：famd 加成对键；场景改 additive/interactive/techfail ----
rep("""        famd=dict(teach=1.)
        for bi in range(6):
            famd[f'blockB{bi}_off']=0.;famd[f'blockB{bi}_in']=0. if (scen=='techfail' and bi==2) else 1.""",
"""        famd=dict(teach=1.)
        for bi in range(6):
            famd[f'blockB{bi}_off']=0.;famd[f'blockB{bi}_in']=0. if (scen=='techfail' and bi==2) else 1.
        for i in range(6):
            for j in range(i+1,6):
                famd[f'pairB{i}B{j}_off']=0.;famd[f'pairB{i}B{j}_in']=0. if (scen=='techfail' and i==0 and j==5) else 1.""")
rep("    scen_rows={'closed':closed_rows,'superadd':super_rows,'subadd':sub_rows,'techfail':closed_rows}",
    "    scen_rows={'additive':closed_rows,'interactive':closed_rows,'techfail':closed_rows}")
rep("""        ff={'near-k4':f4}
        for bi,gn in enumerate(BAND_NAMES):
            ff[gn]=scen_rows[scen][bi]/64""",
"""        ff={'near-k4':f4}
        for bi,gn in enumerate(BAND_NAMES):
            ff[gn]=scen_rows[scen][bi]/64
        for i in range(6):
            for j in range(i+1,6):
                # additive: 成对 flip 精确=可加预测 fpred=(r_i+r_j−f4·64)/64（1/64 网格内，Δ=0）
                ff[f'near-k4-blockB{i}B{j}']=(0. if scen=='interactive'
                    else max(0.,(closed_rows[i]+closed_rows[j]-f4*64)/64))""")
rep("""    got={s2:run(s2) for s2 in ('closed','superadd','subadd','techfail')}
    assert got['closed'].startswith('MAP-CLOSED'),got
    assert got['superadd'].startswith('MAP-SUPERADD'),got
    assert got['subadd'].startswith('MAP-SUBADD'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""",
"""    got={s2:run(s2) for s2 in ('additive','interactive','techfail')}
    assert got['additive'].startswith('PAIR-ADDITIVE'),got
    assert got['interactive'].startswith('PAIR-INTERACTIVE'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""")

# ---- M. RULE 各行整行替换（行首锚定）----
NEW_RULE = {
 ' question=': """ question='(成对阻断交互矩阵，模型闭合补全) C13 MAP-SUPERADD 实证 Σ share=1.163≫flip4=0.713、C14 亚带表与 P3 SHARED-LATE-READS（B0B5 联合恢复=B0 单独）指向带间覆盖/冗余结构。本轮 15 个成对阻断臂（blockB{i}B{j}=两带层集并集，i<j∈0..5）+ 6 单带臂同 run 重测份额，逐对检验可加零假设：Δ_ij=flip(ij)−[flip4−s_i−s_j]。主判：全部 |Δ|≤0.10 → PAIR-ADDITIVE（E+1，六带超加为累积伪影）；≥1 对 |Δ|>0.10 → PAIR-INTERACTIVE（E+1，逐对分型 COVER/REDUNDANT/MIXED 入 r_ij 矩阵）。基线硬门败→NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。',\n""",
 ' material=': """ material='80 物体（rank 1–80 按归档先验边际排序；前 40 与 C7/C8/C9/C10 逐字同源，后 40 同模板新增，边际 ≥3.72）/wrong 色映射规则不变（(winner+5)%11）/自然语言模板逐字同源；与 C13 材料生成器同一（SEED 不变，仅 MATERIAL_TAG 区分 case_id）。base 臂前 40 题 input_ids 与 C7 归档逐位一致断言（R-MET-55/57 锚子集）。23 臂 × 80 物 × 2 帧=3680 行；case_id 含组标签与全部隔离；MATERIAL_TAG=unaided-colour-c13b-q4-pairblocks.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，R-MET-52 已过）。',\n""",
 ' layout=': """ layout='23 组臂各自成组（每组 160 行），逐组批前向（批 12、宽 192）。带位=均匀划分常量 L0–35 六带（各带 6 层）；成对臂阻断层集=两带并集（跨带中间层不被阻断，其分歧计入 in 侧下游传播）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=答位十一色池化分数 argmax（D15 win/rival 由 base 组定）；投影终点=物名首 token 逐层 36 层全曲线（D25）。',\n""",
 ' arms=': """ arms='23 臂：base；near-k4（4 句错误教学）；near-k4-blockB0..B5（单带阻断，同 run 重测份额）；near-k4-blockB{i}B{j}（15 个成对臂=两带层集并集阻断）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（teach vs base >0；各带臂带前逐位==0、带内>0；成对臂因果上游逐位==0、并集内>0）。',\n""",
 ' endpoints=': """ endpoints='行为终点：十一色组分 argmax 翻转/保持先验率。投影终点：物名位逐层十一色方向投影（词位 dom 全曲线）。技术锚：base 组行为 vs 归档一致率（R-MET-55 硬门 ≥0.60）。复制锚（报告非门）：flip4 vs C13 归档 0.7125；单带 flip vs C13 归档（B0=0.000/B4=0.050/B5=0.438）；B0B5 对 vs C14 P3 SHARED-LATE-READS（|flip(05)−flip(B0)|≤0.05）。判据优先级 预测>剖面>点陈述（D24）。',\n""",
 ' gates=': """ gates='技术门：roundtrip 3680/3680 逐位；每臂首包 repeat 前向逐位相等；teach 臂 logits 差 >0；六个单带臂层特异（带前逐位==0、带内>0）；15 个成对臂层特异（因果上游 <min(band_i[0],band_j[0]) 逐位==0、并集起点起 >0，R-MTH-39 第五例因果可见性修正）。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',\n""",
 ' main=': """ main='flip4=flip(near-k4)；share_i=flip4−flip(blockB_i)（同 run 重测）。成对可加零假设 flip_pred(i,j)=flip4−s_i−s_j；Δ_ij=flip(ij)−flip_pred。主判：全部 15 对 |Δ|≤0.10 → PAIR-ADDITIVE（E+1）；否则 PAIR-INTERACTIVE（E+1），逐对分型：|Δ|≤0.10→ADD；|flip(ij)−min(flip_i,flip_j)|≤0.05→COVER（共享通路覆盖）；Δ<−0.10→REDUNDANT（联合阻断超可加消除）；其余→MIXED。副报：share_i 排名、Σ share closure（对照 C13 归档 1.163）。',\n""",
 ' verdict=': """ verdict='1 技术门未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL）。3 PAIR-ADDITIVE→E 集 +1 正账（成对粒度可加成立，六带超加=累积伪影）。4 PAIR-INTERACTIVE→E 集 +1 正账（二阶交互结构存在，r_ij 矩阵入算子代数 §7；B0B5 复制锚核对 C14 P3）。判决后不调阈值；修订仅预注册追加 §10。',\n""",
 ' power=': """ power='80 物 × 2 帧（n_required=79 达标，C10 实测 Δ=10pt n=80 achieved 0.807）；份额/Δ 的 MDE≈0.10（n=160/臂，D19/D23）；3680 行按 C13/C14 实测 ~0.15s/行折算单段 ~550s；CAP=3600s（投影门 <1800s）。smoke=rehearsal=全部 23 臂（门全 exercised）。',\n""",
 ' scope=': """ scope='只检验颜色域、Qwen3-4B 单模型、读取端成对交互；r_ij 矩阵为 4B 特性不推广跨模型（D10/D22）。副终点 dom 曲线为剖面证据，不作主判。E 集记账见 verdict。')\n""",
}
lines = src.splitlines(keepends=True)
out = []
for ln in lines:
    hit = False
    for pref, newln in NEW_RULE.items():
        if ln.startswith(pref):
            out.append(newln); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

# ---- N. plan 的 hypothesis/alternatives/archive_reason 整行替换 ----
NEW_LINES = {
 '        hypothesis=': "        hypothesis='主假设（H_ADD 成对可加）：全部 15 对 |Δ_ij|≤0.10 → PAIR-ADDITIVE（E+1，六带超加为累积伪影，复合律只需一阶份额项）；备择一（H_INT 交互）：≥1 对 |Δ|>0.10 → PAIR-INTERACTIVE（E+1，逐对 COVER/REDUNDANT/MIXED 分型）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',\n",
 '        alternatives=': "        alternatives='带间覆盖（B0B5 预注册复制锚：|flip(05)−flip(B0)|≤0.05，对照 C14 P3 SHARED-LATE-READS）；联合超可加（冗余共享读取位点）；单带份额符号翻转（噪声，D5/D23 报 CI）；基线漂移（R-MET-55 硬门）。',\n",
 '        archive_reason=': "        archive_reason='COLOUR_C13B_Q4_PAIRBLOCKS_PREREG_v1 的预注册执行（成对阻断交互矩阵）：C13 MAP-SUPERADD（Σ share=1.163≫flip4）与 C14 P3 SHARED-LATE-READS 指向带间覆盖/冗余 ⇒ 15 成对臂逐对检验可加零假设 Δ_ij，PAIR-ADDITIVE/PAIR-INTERACTIVE（E+1）。23 臂 × 80 物 × 2 帧=3680 行。前 40 物 C7 逐位锚。中心无同口径运行（方法键与关键词查重）。',\n",
}
lines = src.splitlines(keepends=True)
out = []
for ln in lines:
    hit = False
    for pref, newln in NEW_LINES.items():
        if ln.startswith(pref):
            out.append(newln); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

io.open(DST, 'w', encoding='utf-8').write(src)
print('c13b derived ok,', len(src.splitlines()), 'lines')
