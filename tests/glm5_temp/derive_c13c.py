# -*- coding: utf-8 -*-
"""C13c 三带臂+B3 亚带细分实验脚本：从 C13b 成对阻断脚本派生。
改动点：4 个三带臂（B0B3B4/B0B3B5/B1B2B3/B3B4B5，检验 B3 独立性假说）
+ B3a[18-20]/B3b[21-23] 亚带臂（对照 C14 B3a 二次载入）。
派生纪律：R-MTH-39——launch 门键名与 acquire 汇总键逐处自查；R-MTH-42——selftest 覆盖新判决档。
"""
import shutil, io

SRC = 'tests/gpt5/unaided_colour_c13b_q4_pairblocks.py'
DST = 'tests/gpt5/unaided_colour_c13c_q4_triads.py'
shutil.copyfile(SRC, DST)
src = io.open(DST, encoding='utf-8').read()

def rep(old, new, n=1):
    global src
    assert src.count(old) == n, f'anchor count {src.count(old)} != {n}: {old[:70]!r}'
    src = src.replace(old, new)

# ---- A. 路径与身份 ----
rep("OUT=RESULT/'unaided_colour_c13b_q4_pairblocks_v1'", "OUT=RESULT/'unaided_colour_c13c_q4_triads_v1'")
rep("SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c13b_smoke'", "SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c13c_smoke'")
rep("SYNTHETIC=REPO/'tests/glm5_temp/unaided_c13b_selftest'", "SYNTHETIC=REPO/'tests/glm5_temp/unaided_c13c_selftest'")
rep("REH=REPO/'tests/gpt5_temp/unaided_colour_c13b_rehearsal'", "REH=REPO/'tests/gpt5_temp/unaided_colour_c13c_rehearsal'")
rep("METHOD='unaided-colour-c13b-q4-pairblocks.v1'", "METHOD='unaided-colour-c13c-q4-triads.v1'")
rep("MATERIAL_TAG='unaided-colour-c13b-q4-pairblocks.material.v1'", "MATERIAL_TAG='unaided-colour-c13c-q4-triads.material.v1'")
rep("RAND_TAG='colour-c13b-random|not-'+MATERIAL_TAG", "RAND_TAG='colour-c13c-random|not-'+MATERIAL_TAG")
rep("c13b-profile.md", "c13c-profile.md", 5)

# ---- B. 预算（14 臂 2240 行，预计单段 ~340s；投影门 <1200s） ----
rep("\nCAP=3600  # C13b 23 臂 3680 行，预计单段 ~550s；投影门 <CAP*0.5=1800s\n",
    "\nCAP=2400  # C13c 14 臂 2240 行，预计单段 ~340s；投影门 <CAP*0.5=1200s\n")

# ---- D. 臂结构：B3 亚带 ×2 + 三带臂 ×4 ----
rep("""PAIR_NAMES=tuple(f'near-k4-blockB{i}B{j}' for i in range(6) for j in range(i+1,6))
GROUPS=('base','near-k4')+BAND_NAMES+PAIR_NAMES
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 23 臂全覆 smoke/rehearsal（3680 行，门全 exercised）
# 每臂阻断窗集合（R-MET-56：带位=均匀划分常量 L0–35 六带；成对臂=两带层集并集，C13b 主判）
WINDOWS={name:band for name,band in zip(BAND_NAMES,BANDS)}
WINDOWS.update({name:tuple(sorted(BANDS[int(name[14])]+BANDS[int(name[16])])) for name in PAIR_NAMES})""",
"""SUB_NAMES=('near-k4-blockB3a','near-k4-blockB3b')   # B3=L[18-23] 亚带细分（对照 C14 B3a 二次载入）
SUB_WINDOWS={'near-k4-blockB3a':(18,19,20),'near-k4-blockB3b':(21,22,23)}
TRIPLE_NAMES=('near-k4-blockB0B3B4','near-k4-blockB0B3B5','near-k4-blockB1B2B3','near-k4-blockB3B4B5')
TRIPLES={'near-k4-blockB0B3B4':(0,3,4),'near-k4-blockB0B3B5':(0,3,5),
         'near-k4-blockB1B2B3':(1,2,3),'near-k4-blockB3B4B5':(3,4,5)}
GROUPS=('base','near-k4')+BAND_NAMES+SUB_NAMES+TRIPLE_NAMES
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 14 臂全覆 smoke/rehearsal（2240 行，门全 exercised）
# 每臂阻断窗集合（R-MET-56：带位=均匀划分常量 L0–35 六带；三带臂=三带层集并集，C13c 主判）
WINDOWS={name:band for name,band in zip(BAND_NAMES,BANDS)}
WINDOWS.update(SUB_WINDOWS)
WINDOWS.update({name:tuple(sorted(BANDS[t[0]]+BANDS[t[1]]+BANDS[t[2]])) for name,t in TRIPLES.items()})""")

# ---- E. 材料构建：全部 block 臂阻断教学 span ----
rep("                if g in BAND_NAMES or g in PAIR_NAMES:\n                    block_span=list(teach_span)",
    "                if g in WINDOWS:  # 全部阻断臂（单带/亚带/三带）同款\n                    block_span=list(teach_span)")

# ---- F. acquire 层特异 fam：单带 + 亚带 + 三带（键名统一后缀，launch 门同键自查） ----
rep("""                        dl=diff_vs_near(name)
                        if name in PAIR_NAMES:
                            s=int(name[len('near-k4-blockB')]);e2=int(name[len('near-k4-blockB')+2])
                            lo=BANDS[min(s,e2)][0]
                            band_fam[f'pairB{s}B{e2}_off']=float(dl[:lo].max()) if lo>0 else 0.0
                            band_fam[f'pairB{s}B{e2}_in']=float(dl[lo:].max())
                        else:""",
"""                        dl=diff_vs_near(name)
                        if name in SUB_NAMES:
                            lo=SUB_WINDOWS[name][0]
                            band_fam[f'sub{name[-2:]}_off']=float(dl[:lo].max()) if lo>0 else 0.0
                            band_fam[f'sub{name[-2:]}_in']=float(dl[lo:].max())
                        elif name in TRIPLE_NAMES:
                            key='tri'+''.join(str(b) for b in TRIPLES[name])
                            lo=BANDS[min(TRIPLES[name])][0]
                            band_fam[f'{key}_off']=float(dl[:lo].max()) if lo>0 else 0.0
                            band_fam[f'{key}_in']=float(dl[lo:].max())
                        else:""")

# ---- G. launch 门：单带 + 亚带 + 三带臂（键名与 acquire 汇总一致，R-MTH-39 预实跑自查） ----
rep("""    for i in range(6):
        for j in range(i+1,6):
            assert fam[f'pairB{i}B{j}_off']==0.0 and fam[f'pairB{i}B{j}_in']>0,f'pair {i}{j} layer-specificity gate failed'""",
"""    for name in SUB_NAMES:
        key=f'sub{name[-2:]}'
        assert fam[key+'_off']==0.0 and fam[key+'_in']>0,f'{key} layer-specificity gate failed'
    for name in TRIPLE_NAMES:
        key='tri'+''.join(str(b) for b in TRIPLES[name])
        assert fam[key+'_off']==0.0 and fam[key+'_in']>0,f'{key} layer-specificity gate failed'""")

# ---- H. analyse tech_ok 门 ----
rep("""        and all(fa[f'blockB{bi}_off']==0.0 and fa[f'blockB{bi}_in']>0 for bi in range(6))
        and all(fa[f'pairB{i}B{j}_off']==0.0 and fa[f'pairB{i}B{j}_in']>0 for i in range(6) for j in range(i+1,6)))""",
"""        and all(fa[f'blockB{bi}_off']==0.0 and fa[f'blockB{bi}_in']>0 for bi in range(6))
        and all(fa[f'sub{name[-2:]}_off']==0.0 and fa[f'sub{name[-2:]}_in']>0 for name in SUB_NAMES)
        and all(fa['tri'+''.join(str(b) for b in TRIPLES[name])+'_off']==0.0
                and fa['tri'+''.join(str(b) for b in TRIPLES[name])+'_in']>0 for name in TRIPLE_NAMES))""")

# ---- I. analyse：三带交互主判 + B3 亚带副报 ----
rep("""    # C13b 主判：成对交互 Δ_ij=flip(ij)−[flip4−s_i−s_j]（可加零假设逐对检验）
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
            pairres[f'B{i}B{j}']=dict(flip=round(fpair,4),flip_pred=round(fpred,4),delta=round(float(delta),4),type=typ)""",
"""    # C13c 主判：三带交互 Δ3_ijk=flip(ijk)−[flip4−s_i−s_j−s_k]（B3 独立性假说检验）
    tp=th['t_pair'];tc=th['t_cover'];trires={};n_int=0
    for name,tri in TRIPLES.items():
        key='B'+''.join(str(b) for b in tri);m=(G==name)
        ftri=float((S[m].argmax(-1)==wrong[m]).mean()) if m.any() else float('nan')
        fpred=flip4-sum(shares[b] for b in tri)
        delta=ftri-fpred
        if abs(delta)<=tp: typ='ADD'
        elif abs(ftri-min(flips[f'blockB{b}'] for b in tri))<=tc: typ='COVER'
        elif delta< -tp: typ='REDUNDANT'
        else: typ='MIXED'
        if abs(delta)>tp: n_int+=1
        trires[key]=dict(flip=round(ftri,4),flip_pred=round(fpred,4),delta=round(float(delta),4),type=typ)
    # B3 亚带细分（副报，对照 C14 B3a 二次载入）：s3a=flip4−flip(B3a)、s3b 同理
    subres={}
    for name in SUB_NAMES:
        m=(G==name)
        subres[f'sub{name[-2:]}_flip']=float((S[m].argmax(-1)==wrong[m]).mean()) if m.any() else float('nan')
    subres['sub3a_share']=flip4-subres['sub3a_flip']
    subres['sub3b_share']=flip4-subres['sub3b_flip']
    subres['sub3_sum']=subres['sub3a_share']+subres['sub3b_share']""")

# ---- J. analyse：判决分支 ----
rep("""    elif n_int==0:
        verdict=dict(verdict=f'PAIR-ADDITIVE（15 对全部 |Δ|≤{tp}；六带超加为累积伪影）× {label}',
            next_step='带级读取可加在成对粒度成立（E 集 +1）：复合律只补一阶份额项')
    else:
        thist={}
        for v in pairres.values(): thist[v['type']]=thist.get(v['type'],0)+1
        verdict=dict(verdict=f'PAIR-INTERACTIVE（{n_int}/15 对 |Δ|>{tp}：'+','.join(f'{k}x{v}' for k,v in sorted(thist.items()))+f'）× {label}',
            next_step='二阶覆盖/冗余结构存在（E 集 +1）：按 pairres 逐对类型入算子代数 §7 r_ij 矩阵；B0B5 复制锚对照 C14 P3')""",
"""    elif n_int==0:
        verdict=dict(verdict=f'TRIPLE-ADDITIVE（4 三带臂全部 |Δ3|≤{tp}；B3 与载入/纠偏两区可加性外推到三元）× {label}',
            next_step='B3 独立性成立（E 集 +1）：C11 第三通路落点确认，读取端复合律补三阶线性项')
    else:
        thist={}
        for v in trires.values(): thist[v['type']]=thist.get(v['type'],0)+1
        verdict=dict(verdict=f'TRIPLE-INTERACTIVE（{n_int}/4 三带臂 |Δ3|>{tp}：'+','.join(f'{k}x{v}' for k,v in sorted(thist.items()))+f'）× {label}',
            next_step='三元交互存在（E 集 +1）：对照 C13b r_ij 矩阵逐臂归因（B3 独立性破缺位置）；C17b 重设计排队')""")

rep("    label='PAIRS@6x6x15'", "    label='TRIPLES@4'")
rep("        shares=J(shares),flips=J(flips),pairres=J(pairres),n_int=J(n_int),",
    "        shares=J(shares),flips=J(flips),trires=J(trires),subres=J(subres),n_int=J(n_int),")

# ---- K. profile 剖面文本 ----
rep("    prof=['# C13b 成对阻断交互矩阵（Qwen3-4B，80 物）剖面','',",
    "    prof=['# C13c 三带臂+B3 亚带细分（Qwen3-4B，80 物）剖面','',")
rep("""        " | ".join(f"{k}:{v['flip']:.3f}(pred{v['flip_pred']:.3f},Δ{v['delta']:+.3f},{v['type']})" for k,v in pairres.items()),""",
"""        " | ".join(f"{k}:{v['flip']:.3f}(pred{v['flip_pred']:.3f},Δ{v['delta']:+.3f},{v['type']})" for k,v in trires.items()),
        " | ".join(f"{k}={v:.3f}" for k,v in subres.items()),""")

# ---- L. selftest：famd 加亚带/三带键；场景改 additive/interactive/techfail ----
rep("""        for i in range(6):
            for j in range(i+1,6):
                famd[f'pairB{i}B{j}_off']=0.;famd[f'pairB{i}B{j}_in']=0. if (scen=='techfail' and i==0 and j==5) else 1.""",
"""        for name in SUB_NAMES:
            key=f'sub{name[-2:]}'
            famd[key+'_off']=0.;famd[key+'_in']=0. if (scen=='techfail' and name[-1]=='b') else 1.
        for name in TRIPLE_NAMES:
            key='tri'+''.join(str(b) for b in TRIPLES[name])
            famd[key+'_off']=0.;famd[key+'_in']=0. if (scen=='techfail' and '034' in key) else 1.""")
rep("""        for i in range(6):
            for j in range(i+1,6):
                # additive: 成对 flip 精确=可加预测 fpred=(r_i+r_j−f4·64)/64（1/64 网格内，Δ=0）
                ff[f'near-k4-blockB{i}B{j}']=(0. if scen=='interactive'
                    else max(0.,(closed_rows[i]+closed_rows[j]-f4*64)/64))""",
"""        for name in SUB_NAMES:
            ff[name]=closed_rows[3]/64
        for name,tri in TRIPLES.items():
            # additive: 三带 flip 精确=可加预测 fpred=(r_i+r_j+r_k−2·f4·64)/64（1/64 网格内，Δ=0）
            ff[name]=(0. if scen=='interactive'
                else max(0.,(closed_rows[tri[0]]+closed_rows[tri[1]]+closed_rows[tri[2]]-2*f4*64)/64))""")
rep("""    got={s2:run(s2) for s2 in ('additive','interactive','techfail')}
    assert got['additive'].startswith('PAIR-ADDITIVE'),got
    assert got['interactive'].startswith('PAIR-INTERACTIVE'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""",
"""    got={s2:run(s2) for s2 in ('additive','interactive','techfail')}
    assert got['additive'].startswith('TRIPLE-ADDITIVE'),got
    assert got['interactive'].startswith('TRIPLE-INTERACTIVE'),got
    assert got['techfail'].startswith('TECH-FAIL'),got""")

# ---- M. RULE 各行整行替换 ----
NEW_RULE = {
 ' question=': """ question='(三带臂+B3 亚带细分，模型闭合补全) C13b PAIR-INTERACTIVE 实证三区结构：B0 载入主导（成对全 COVER）、B1/B2 纠偏冗余（REDUNDANT）、B3 近可加区（与 B0/B1/B4/B5 四对全 ADD）——B3 是 C11 第三通路带内可加分量的候选落点。本轮 4 个三带臂检验 B3 独立性假说（Δ3_ijk=flip(ijk)−[flip4−s_i−s_j−s_k]，同 run 重测 6 单带份额），另设 B3a[18-20]/B3b[21-23] 亚带臂（对照 C14 B3a 二次载入）。主判：全部 |Δ3|≤0.10 → TRIPLE-ADDITIVE（E+1）；≥1 臂 |Δ3|>0.10 → TRIPLE-INTERACTIVE（E+1，逐臂对照 C13b r_ij 归因）。基线硬门败→NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。',\n""",
 ' material=': """ material='80 物体（rank 1–80 按归档先验边际排序；前 40 与 C7/C8/C9/C10 逐字同源，后 40 同模板新增，边际 ≥3.72）/wrong 色映射规则不变（(winner+5)%11）/自然语言模板逐字同源；与 C13/C13b 材料生成器同一（SEED 不变，仅 MATERIAL_TAG 区分 case_id）。base 臂前 40 题 input_ids 与 C7 归档逐位一致断言（R-MET-55/57 锚子集）。14 臂 × 80 物 × 2 帧=2240 行；case_id 含组标签与全部隔离；MATERIAL_TAG=unaided-colour-c13c-q4-triads.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，R-MET-52 已过）。',\n""",
 ' layout=': """ layout='14 组臂各自成组（每组 160 行），逐组批前向（批 12、宽 192）。带位=均匀划分常量 L0–35 六带（各带 6 层）；B3 亚带=常量切分 B3a=[18,19,20]/B3b=[21,22,23]（C14 实测签名窗的等分细化，非自适应）；三带臂阻断层集=三带并集（跨带中间层不被阻断，其分歧计入 in 侧下游传播）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=答位十一色池化分数 argmax（D15 win/rival 由 base 组定）；投影终点=物名首 token 逐层 36 层全曲线（D25）。',\n""",
 ' arms=': """ arms='14 臂：base；near-k4（4 句错误教学）；near-k4-blockB0..B5（单带阻断，同 run 重测份额）；near-k4-blockB3a/B3b（B3 亚带）；near-k4-blockB0B3B4/B0B3B5/B1B2B3/B3B4B5（4 个三带臂=三带层集并集阻断）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（teach vs base >0；各带臂带前逐位==0、带内>0；三带臂因果上游逐位==0、并集内>0）。',\n""",
 ' endpoints=': """ endpoints='行为终点：十一色组分 argmax 翻转/保持先验率。投影终点：物名位逐层十一色方向投影（词位 dom 全曲线）。技术锚：base 组行为 vs 归档一致率（R-MET-55 硬门 ≥0.60）。复制锚（报告非门）：flip4 vs C13b 归档 0.7125；单带 flip vs C13b 归档（B0=0.000/B4=0.050/B5=0.438）；B0B3B5 与 B0B3B4 三带 flip ≤ 单带 B0 flip+0.05（B0 载入主导 COVER 外推锚，对照 C13b B0B4/B0B5 全 COVER）。判据优先级 预测>剖面>点陈述（D24）。',\n""",
 ' gates=': """ gates='技术门：roundtrip 2240/2240 逐位；每臂首包 repeat 前向逐位相等；teach 臂 logits 差 >0；六个单带臂层特异（带前逐位==0、带内>0）；2 亚带臂层特异（亚带起点前逐位==0）；4 个三带臂层特异（因果上游 <min(三带起点) 逐位==0、并集起点起 >0）。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',\n""",
 ' main=': """ main='flip4=flip(near-k4)；share_i=flip4−flip(blockB_i)（同 run 重测）。三带可加零假设 flip_pred(i,j,k)=flip4−s_i−s_j−s_k；Δ3_ijk=flip(ijk)−flip_pred。主判：全部 4 臂 |Δ3|≤0.10 → TRIPLE-ADDITIVE（E+1）；否则 TRIPLE-INTERACTIVE（E+1），逐臂分型：|Δ3|≤0.10→ADD；|flip(ijk)−min(flip_i,flip_j,flip_k)|≤0.05→COVER；Δ3<−0.10→REDUNDANT；其余→MIXED。副报：B3a/B3b 亚带 flip 与份额拆分（对照 C14 B3a 二次载入）；Σ share closure（对照 C13b 归档 1.1625）。',\n""",
 ' verdict=': """ verdict='1 技术门未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL）。3 TRIPLE-ADDITIVE→E 集 +1 正账（B3 独立性成立，C11 第三通路落点确认）。4 TRIPLE-INTERACTIVE→E 集 +1 正账（三元交互存在，逐臂对照 C13b r_ij 矩阵归因 B3 破缺位置）。判决后不调阈值；修订仅预注册追加 §10。',\n""",
 ' power=': """ power='80 物 × 2 帧（n_required=79 达标，C10 实测 Δ=10pt n=80 achieved 0.807）；Δ3 的 MDE≈0.10（n=160/臂，D19/D23）；2240 行按 C13b 实测 ~0.15s/行折算单段 ~340s；CAP=2400s（投影门 <1200s）。smoke=rehearsal=全部 14 臂（门全 exercised）。',\n""",
 ' scope=': """ scope='只检验颜色域、Qwen3-4B 单模型、读取端三元交互与 B3 亚带结构；结论为 4B 特性不推广跨模型（D10/D22）。副终点 dom 曲线与亚带份额为剖面证据，不作主判。E 集记账见 verdict。')\n""",
}
lines_ = src.splitlines(keepends=True)
out = []
for ln in lines_:
    hit = False
    for pref, newln in NEW_RULE.items():
        if ln.startswith(pref):
            out.append(newln); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

# ---- N. plan 标题/hypothesis/alternatives/archive_reason 整行替换 ----
NEW_LINES = {
 "        plan=old|dict(title=": "        plan=old|dict(title='C13c 三带臂+B3 亚带细分：B3 独立性假说检验（读取端三元交互）',\n",
 '        hypothesis=': "        hypothesis='主假设（H_B3IND B3 独立可加外推）：全部 4 个三带臂 |Δ3|≤0.10 → TRIPLE-ADDITIVE（E+1，B3 与载入/纠偏两区在三阶仍可加，C11 第三通路落点确认）；备择一（H_B3INT 破缺）：≥1 臂 |Δ3|>0.10 → TRIPLE-INTERACTIVE（E+1，逐臂对照 C13b r_ij 归因）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',\n",
 '        alternatives=': "        alternatives='B0 载入主导外推（B0B3B5 与 B0B3B4 flip≤B0 单独+0.05，复制锚）；B1B2B3 冗余区破缺（B3 加入改变 B1B2 冗余深度）；亚带份额不对称（B3a 承载 B3 份额，对照 C14）；基线漂移（R-MET-55 硬门）。',\n",
 '        archive_reason=': "        archive_reason='COLOUR_C13C_Q4_TRIADS_PREREG_v1 的预注册执行（三带臂+B3 亚带细分）：C13b PAIR-INTERACTIVE 三区结构中 B3 与两区全 ADD，是 C11 第三通路候选落点 ⇒ 4 三带臂检验独立性假说 Δ3，另设 B3a/B3b 亚带臂对照 C14。14 臂 × 80 物 × 2 帧=2240 行。前 40 物 C7 逐位锚。中心无同口径运行（方法键与关键词查重）。',\n",
}
lines_ = src.splitlines(keepends=True)
out = []
for ln in lines_:
    hit = False
    for pref, newln in NEW_LINES.items():
        if ln.startswith(pref):
            out.append(newln); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

# ---- O. 依赖清单：加 C13b 归档与预注册 ----
rep("""           'research/gpt5/docs/COLOUR_C13_Q4_BANDS_PREREG_v1.md','research/gpt5/docs/COLOUR_C12_Q4_BLOCKALL_PREREG_v1.md','research/gpt5/docs/COLOUR_C11_Q4_COMBINED_PREREG_v1.md',""",
"""           'research/gpt5/docs/COLOUR_C13C_Q4_TRIADS_PREREG_v1.md','research/gpt5/docs/COLOUR_C13B_Q4_PAIRBLOCKS_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C13_Q4_BANDS_PREREG_v1.md','research/gpt5/docs/COLOUR_C12_Q4_BLOCKALL_PREREG_v1.md','research/gpt5/docs/COLOUR_C11_Q4_COMBINED_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c13b_q4_pairblocks_v1/conclusion.json',""")

io.open(DST, 'w', encoding='utf-8').write(src)
print('c13c derived ok,', len(src.splitlines()), 'lines')
