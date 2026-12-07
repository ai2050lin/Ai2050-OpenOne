# -*- coding: utf-8 -*-
"""Derive tests/gpt5/unaided_wgt_xmodel_qwen4_v1.py from W2b (Phase 3783 -> 3784 W3).

Every replacement asserts exactly one match (or declared count); long Chinese blocks use
marker-slice replacement instead of verbatim matching. Final stale-reference assertions
guarantee no W2b leftovers survive (R-MTH-38 style discipline).
"""
from pathlib import Path

SRC=Path('tests/gpt5/unaided_wgt_peakinject_glm9_v1.py')
DST=Path('tests/gpt5/unaided_wgt_xmodel_qwen4_v1.py')
t=SRC.read_text(encoding='utf-8')

def rep(old,new,count=1):
    global t
    assert t.count(old)==count,(old[:70],t.count(old))
    t=t.replace(old,new)

def slice_rep(start,end,new):
    """Replace [start..end] inclusive with new; markers must be unique."""
    global t
    assert t.count(start)==1,(start[:60],t.count(start))
    i=t.index(start)
    j=t.index(end,i)
    assert t.count(end,0,i)==0 or True
    t=t[:i]+new+t[j+len(end):]

# ---- R1 docstring ----
slice_rep('"""Step W2b:','(D10).\n"""', '''"""Step W3: magnitude-axis cross-model E3 on Qwen3-4B (W-line follow-up).

W1 (AXIS-MONOTONE both attrs) + W2/W2b (PARTIAL-STEERABLE at depth-converted mains) held on
GLM4-9B. This run tests the mechanism family on the architecturally different Qwen3-4B
(36L/2560/GQA 32-8/full rotary/tied head): E1 = held-out rank axis (W1 gates verbatim) plus
E2 = injection steerability at preregistered depth-converted primaries (size L18 / weight L22,
dose 6 + rand 16 each) and probe at L28. Directions rebuilt in-run from band-B residuals (W1
recipe verbatim, never transported across models). Both conditions jointly required for
CROSS-MODEL-TRANSFERRED (E3). Conclusion words capped per D10/D22.
"""''')

# ---- R2/R3 header constants ----
slice_rep("CAP_OUT=RESULT/'unaided_colour_cap_glm9_scale_v2'","SEED=2026120603", '''PARENT=RESULT/'unaided_wgt_peakinject_glm9_v1'
QWENDL=REPO/'models/hf/qwen3-4b'
OUT=RESULT/'unaided_wgt_xmodel_qwen4_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_wgt_xmodel_smoke_v1'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_wgt_xmodel_selftest_v1'
REH=REPO/'tests/gpt5_temp/unaided_wgt_xmodel_rehearsal_v1'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-wgt-xmodel-qwen4.v1'
RUN='unaided-wgt-xmodel-qwen4-v1'
SEED=2026120604''')
rep('SEED=2026120603','SEED=2026120604',0) if False else None
rep('LAYERS=40','LAYERS=36')

# ---- R4 arm/layers/thresholds/material ----
slice_rep("DOSE_LAYERS=dict(weight=(24,26,28),size=(20,24))","MATERIAL_TAG='unaided-wgt-peakinject.material.v1'","""DOSE_LAYERS=dict(weight=(18,22),size=(18,22))
RAND_LAYERS=dict(weight=(18,22),size=(18,22))
PRIMARY=dict(weight=22,size=18)
PROBE_LAYERS=dict(weight=(28,),size=(28,))
PROBE_ALPHAS=(-2,2)
THRESHOLDS=dict(alpha=.05,avail=.75,base_fail=.60,t1_rho=.80,t2_abs=.30,t2_rand_mult=3.0,
    t3_flip=.30,deg_sigma=1e-8,axis_strong=.40,axis_partial=.25,sign_strong=.70,sign_partial=.65)
MATERIAL_TAG='unaided-wgt-xmodel.material.v1'""")

# ---- R5 RULE block (marker slice) ----
slice_rep("RULE=dict(\n question='(Q1 主判) W2 sweep","Q6-B 边界同 W1/W2。')", '''RULE=dict(
 question='(Q1 主判) GLM4-9B 上已证的「连续量属性=幅度轴+每物体一标量」机制族（W1 E1 + W2/W2b E2）是否在架构不同的 Qwen3-4B 上同样成立：E1=held-out 排序幅度轴存在（W1 门逐字：rho_ho>=max(0.40,null_q95)、p_perm<0.05、sign>=0.70、D15 扣共同分量）；E2=换算深度主判层位（size L18/weight L22）注入可操纵（T1/T2/T3，W2b 门逐字）。两条件同时成立→CROSS-MODEL-TRANSFERRED（E3）。(Q2 次级) 深度换算预测检验：GLM L20(50%)->Qwen L18、GLM L24(60%)->Qwen L22，两层位均全判据；L28(78%) 探测级。',
 material='与 W 线同源生成器（40 常识名词/预注册序位/同模板，MATERIAL_TAG=unaided-wgt-xmodel.material.v1 区分 case_id）。模型快照 models/hf/qwen3-4b（BF16/36 层/hidden 2560/GQA 32-8/全旋转/tied head）；新引擎 tests/glm5/kv_bf_qwen4.py（接口镜像 GLM 参考引擎，tie_weights 重链断言）。B 档（方向重算，80 题）抓末位残差全 36 层 fp16；方向在 Qwen 残差上按 W1 配方重建，不跨模型搬运向量。A 档（注入靶，160 题）模板同 W1/W2b；held-out=偶数序位（D17/D24）。Qwen tokenizer 已预核（40 名词 roundtrip 全过/四词变体齐/词集无交）。',
 layout='批 16 右对齐 pad（宽<=96）。先跑 B 档算方向/sigma，再按属性跑 A 档。注入=末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。臂/属性：dose 6@L18 + dose 6@L22 + rand 8x{±2}@L18 + rand 8x{±2}@L22 + probe 2@L28 = 46 臂；两属性 92 臂 + base。无 sweep（峰层位已由 W2/W2b 测得，深度换算给出靶）。',
 arms='R-MTH-37：每臂显式记录 (attr,layer,alpha,kind,di) 字段；analyse 断言 dose 层位集合==DOSE_LAYERS、rand 层位∈RAND_LAYERS 且含 di、probe 层位==PROBE_LAYERS、每层 dose alpha 集完整；臂差异断言（dose/rand/probe 臂 max|Delta|>1e-6）。技术门=roundtrip 全量逐位 + base 批与 dose(+2) 批 repeat 逐位相等。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。',
 endpoints='gap(row,arm)=max_logit(高档词 id 集)-max_logit(低档词 id 集)（W1 强制二选一口径，R-MET-50）；Delta gap=gap(arm)-gap(base)。flip(+2→高档)=held-out 低档物体中 winner 变高档词比例；flip(-2→低档) 对称。退化守卫（R-MET-49）：sigma_l<1e-8 → 该层位强制 NOT-STEERABLE 并标 degenerate。',
 gates='E1（每属性，W1 门逐字）：L*=|rho_der| 最大层（仅用 derivation 选层）；rho_ho(L*)>=max(0.40,null_q95) 且 p_perm<0.05 且 sign acc>=0.70 → AXIS-MONOTONE；rho>=0.25 门为 AXIS-PARTIAL；否则 NO-AXIS。E2（每 dose 层位）：T1 rho>=0.80；T2 Delta gap(+2)>=max(0.30,3x rand@同层位 |alpha|=2 中位)；T3 flip(+2)>=0.30 且 flip(-2)>=0.30；层位级判决只用该层位自身 rand 对照。probe L28 仅报告 Delta gap(±2)，不入主判。',
 main='E3 合并规则（预注册固定）：CROSS-MODEL-TRANSFERRED=两属性 AXIS-MONOTONE ∧ 两属性主判层位（size L18/weight L22）∈{DIRECTION-,PARTIAL-STEERABLE}；PARTIAL-TRANSFER=恰一属性 AXIS-MONOTONE ∧ 该属性主判层位可操纵；NOT-TRANSFERRED=其余（W 线 E 集+1）。次级层位（size L22/weight L18）同规格判据作换算风险对冲，不入主判但如实报告。',
 verdict='1 技术门败→TECH-FAIL。2 可用性门：base 强制二选一 acc<0.60/属性→BASELINE-WEAK（注入结果只作线索附注）。3 退化→该属性 NOT-STEERABLE（R-MET-49）。4 主判按 E3 合并规则；NOT-TRANSFERRED→定位断裂级（E1 轴不存在 vs E2 不可操纵）。V3 混杂 rho(Delta gap,rank)@主判层位+2；V4 base acc 报告（Qwen vs GLM 仅描述性，跨模型不设等值假设）；V5 rho_der 全层曲线（D25）。',
 power='held-out n=20/属性（低档 10）：T3 flip 0.30↔二项单侧 p≈0.18，靠 T1/T2 联合门补（同 W2/W2b）；E1 置换检验 BOOT=2000。预算 GPU 估算 2400 s（92 臂×80 行+base+B 档；臂单价按 W2b 实测 12.8 s/arm×参数比~0.5≈6.5 s/arm 估算，R-MTH-40 估算仅供排练对照），CAP 4000 s；排练实测超估算 1.3×→重冻结。',
 scope='单模型单快照（Qwen3-4B BF16）；英文材料；E3 结论词上限：「幅度轴机制族在 GLM4-9B 与 Qwen3-4B 两模型间成立/不成立」，禁推广到一切 LLM 或一切连续量属性（D10/D22）。Q6-B 边界同 W1/W2/W2b。')''')

# ---- R6 arm_list ----
slice_rep('def arm_list():','    return arms', '''def arm_list():
    """Global arm table (R-MTH-37). Layers preregistered (W3 depth conversion); no sweep (W2/W2b measured peaks)."""
    arms=[]
    for a in ATTRS:
        for l in DOSE_LAYERS[a]:
            for al in DOSE_ALPHAS:
                arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='dose',di=-1))
        for l in RAND_LAYERS[a]:
            for j in range(N_RAND):
                for al in RAND_ALPHAS:
                    arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='rand',di=j))
        for l in PROBE_LAYERS[a]:
            for al in PROBE_ALPHAS:
                arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='probe',di=-1))
    assert len(arms)==sum(len(DOSE_LAYERS[a])*len(DOSE_ALPHAS)+len(RAND_LAYERS[a])*N_RAND*len(RAND_ALPHAS)+len(PROBE_LAYERS[a])*len(PROBE_ALPHAS) for a in ATTRS)
    return arms''')

# ---- R7 dependencies ----
slice_rep("    names=['tests/glm5/kv_bf_glm9.py'","research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']", '''    names=['tests/glm5/kv_bf_qwen4.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py',
           'research/gpt5/docs/WGT_XMODEL_QWEN4_E3_PREREG_v1.md',
           'research/gpt5/docs/WGT_PEAKINJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_INJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']''')

# ---- R8 provisional_spec material_source model name ----
rep("material_source=dict(model='GLM4-9B',model_snapshot=snapshot(GLMDL),","material_source=dict(model='Qwen3-4B',model_snapshot=snapshot(QWENDL),")

# ---- R9 search keywords ----
rep("('q','GLM')","('q','Qwen')")

# ---- R10 freeze plan chunk ----
slice_rep("    plan=old|dict(title=","entrypoint_sha256=code,execution_args=['worker'])", '''    plan=old|dict(title='W线W3：幅度轴跨模型Qwen3-4B E3——表征扫描与换算深度注入',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设 CROSS-MODEL-TRANSFERRED：Qwen3-4B 上两属性 AXIS-MONOTONE（E1）∧ 主判层位（size L18/weight L22，深度换算）可操纵（E2）。备择一 仅一属性成立→PARTIAL-TRANSFER；备择两 均不成立→NOT-TRANSFERRED（E 集+1）；备择三 TECH-FAIL/退化/BASELINE-WEAK。',
        alternatives='roundtrip/repeat 技术门失败；base 行为不过 0.60 门；sigma 退化；held-out 轴不超置换零分布；注入效应不超随机方向零分布；符号不对称。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-wgt-xmodel-qwen4',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(QWENDL/'tokenizer.json'),model_snapshot=snapshot(QWENDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(QWENDL),tokenizer_sha256=file_sha(QWENDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch='per-band 16',width='dynamic per-packet pad (<=96)',greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','residual_all_layers','injected_forwards'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])''')

# ---- R11 launch archive_reason ----
slice_rep("        archive_reason=","中心无同口径运行（方法键与关键词查重）。',", '''        archive_reason='WGT_XMODEL_QWEN4_E3_PREREG_v1 的预注册执行：幅度轴跨模型 E3（Qwen3-4B 表征扫描 + 换算深度注入；dose 6@L18/L22 + rand 16@L18/L22 + probe 2@L28 ×两属性 = 92 臂；主判层位 size L18/weight L22 跑完整 T1/T2/T3 + E1 轴判据）。中心无同口径运行（方法键与关键词查重）。',''')

# ---- R12 acquire engine + print ----
rep('    from kv_bf_glm9 import Engine','    from kv_bf_qwen4 import Engine')
rep("Loading BF16 GLM4-9B engine","Loading BF16 Qwen3-4B engine")

# ---- R13 smoke checked_dir text ----
rep("operation='W2b GLM4-9B weight L24 注入峰正对照技术试跑'","operation='W3 Qwen3-4B 幅度轴跨模型 E3 技术试跑'")

# ---- R14 analyse: E1 axis block + probe assertions + E3 verdict ----
slice_rep("    # per-attribute decision (primary layer: full criteria; secondary layers: T1 shape / exploratory)","    axes={};layer_tab={}", '''    # E1 axis criteria (W1 gates verbatim; D15 centering; BOOT permutation)
    def axis_block(RES,rank,pole,rng,th):
        nB,L,D=RES.shape
        der=np.flatnonzero(rank%2==1);ho2=np.flatnonzero(rank%2==0)
        med=float(np.median(rank[der]))
        hi=der[rank[der]>med];lo=der[rank[der]<med]
        rho_der2=np.zeros(L);dmat=np.zeros((L,D),np.float32);zero_dir=np.zeros(L,bool)
        for l in range(L):
            d=RES[hi,l].mean(0)-RES[lo,l].mean(0)
            nrm=float(np.linalg.norm(d))
            if nrm<1e-8:
                zero_dir[l]=True;continue
            dmat[l]=d/nrm
            rho_der2[l],_=spearman(RES[der,l]@dmat[l],rank[der])
        lst=int(np.argmax(np.abs(rho_der2)))
        dL=dmat[lst]
        deg_dir=bool(zero_dir[lst])
        proj=RES[ho2,lst]@dL
        mu=float((RES[der,lst]@dL).mean())
        proj_c=proj-mu
        deg_std=bool(proj_c.std()<1e-12)
        rho_ho,deg_rho=spearman(proj_c,rank[ho2])
        degenerate=bool(deg_dir or deg_std or deg_rho)
        null=np.zeros(BOOT,np.float32)
        for b in range(BOOT):
            p=rng.permutation(rank[ho2])
            null[b],_=spearman(proj_c,p)
        null_q95=float(np.quantile(np.abs(null),.95));null_med=float(np.median(np.abs(null)))
        p_perm=float((1+int((np.abs(null)>=rho_ho).sum()))/(1+BOOT))
        s=1. if rho_der2[lst]>=0 else -1.
        pred=np.where(s*proj_c>0,1,-1)
        sign_acc=float((pred==pole[ho2]).mean()) if len(ho2) else 0.
        rr=np.random.default_rng(int.from_bytes(hashlib.sha256(('wgt-random-directions|'+MATERIAL_TAG).encode()).digest()[:8],'little'))
        R=rr.normal(size=(16,D)).astype(np.float32)
        R=R/np.linalg.norm(R,axis=1,keepdims=True)
        rand_rho=[abs(spearman(RES[ho2,lst]@R[j],rank[ho2])[0]) for j in range(len(R))]
        gate_strong=rho_ho>=max(th['axis_strong'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_strong'] and not degenerate
        gate_partial=(not gate_strong) and rho_ho>=max(th['axis_partial'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_partial'] and not degenerate
        lab='AXIS-MONOTONE' if gate_strong else ('AXIS-PARTIAL' if gate_partial else 'NO-AXIS')
        return dict(layer=lst,rho_der=round(float(rho_der2[lst]),4),rho_ho=round(float(rho_ho),4),p_perm=round(float(p_perm),5),
            null_q95=round(float(null_q95),4),null_med=round(float(null_med),4),sign_acc=round(float(sign_acc),4),label=lab,
            degenerate=degenerate,rand_anchor_med=round(float(np.median(rand_rho)),4),
            rand_anchor_max=round(float(np.max(rand_rho)),4),n_der=int(len(der)),n_ho=int(len(ho2)),
            rho_der_curve=[round(float(x),4) for x in rho_der2])
    axes_e1={}
    rng_e1=np.random.default_rng(SEED)
    for a in ATTRS:
        sel=[i for i,q in enumerate(qs_b) if q['attr']==a]
        rank=np.array([qs_b[i]['size_rank'] if a=='size' else qs_b[i]['weight_rank'] for i in sel],float)
        pole=np.where(rank>np.median(rank),1,-1)
        axes_e1[a]=axis_block(RES[sel],rank,pole,rng_e1,th)
    # per-attribute decision (primary layer: full criteria; secondary layers: T1 shape / exploratory)
    axes={};layer_tab={}''')

# probe assertions + arm-difference inclusion
rep("""        assert all(arms[i]['di']>=0 for i in rnd),'rand arms missing di field'
        # arm-difference assertion: injected arms must move logits (R-MTH-37)
        for i in dose+rnd:""","""        assert all(arms[i]['di']>=0 for i in rnd),'rand arms missing di field'
        prb=arms_of(a,'probe')
        assert len(prb)==len(PROBE_ALPHAS)*len(PROBE_LAYERS[a]) and all(arms[i]['layer'] in PROBE_LAYERS[a] for i in prb),'probe arm count (R-MTH-37)'
        # arm-difference assertion: injected arms must move logits (R-MTH-37)
        for i in dose+rnd+prb:""")

# axes[a] gains axis field
rep("label=prim['label'],degenerate=bool(prim['degenerate']),n_ho=int(prim['n_ho']))",
    "label=prim['label'],degenerate=bool(prim['degenerate']),n_ho=int(prim['n_ho']),axis=axes_e1[a])")

# probe report block (insert before base behavior)
slice_rep("    # base behavior (availability gate, all A rows)","    beh={}", '''    # probe L28 report (exploratory, no gates)
    probe_tab={}
    for a in ATTRS:
        sel_ho=[i for i in np.flatnonzero(attrA==a) if rankA[i]%2==0]
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dgp2=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]-(SCS[:,i0]-SCS[:,i1])
        probe_tab[a]={}
        for l in PROBE_LAYERS[a]:
            di={arms[i]['alpha']:i for i in arms_of(a,'probe') if arms[i]['layer']==l}
            if di:
                probe_tab[a][str(l)]=dict(dgap_plus2=round(float(dgp2(di[2.0])[sel_ho].mean()),4),
                    dgap_minus2=round(float(dgp2(di[-2.0])[sel_ho].mean()),4))
    # base behavior (availability gate, all A rows)
    beh={}''')

# ---- R15 main merge + verdict ----
slice_rep("    labs=[axes[a]['label'] for a in ATTRS]","    else: main='NOT-STEERABLE'", '''    stlabs=[axes[a]['label'] for a in ATTRS]
    axlabs=[axes[a]['axis']['label'] for a in ATTRS]
    steerable={'DIRECTION-STEERABLE','PARTIAL-STEERABLE'}
    mono=[l=='AXIS-MONOTONE' for l in axlabs]
    steer=[l in steerable for l in stlabs]
    if all(mono) and all(steer): main='CROSS-MODEL-TRANSFERRED（两属性）'
    elif any(mono) and any(steer):
        main='PARTIAL-TRANSFER（'+';'.join(f"{ATTRS[i]}:{axlabs[i]}/{stlabs[i]}" for i in range(len(ATTRS)) if mono[i] or steer[i])+'）'
    else: main='NOT-TRANSFERRED'
''')

slice_rep("    elif main=='NOT-STEERABLE':","为注入靶')", '''    elif main=='NOT-TRANSFERRED':
        verdict=dict(verdict='NOT-TRANSFERRED（E3 跨模型）',
            next_step='幅度轴机制族未在 Qwen3-4B 复现（W 线 E 集+1）：定位断裂级（E1 轴不存在 vs E2 不可操纵），决定 Qwen3-14B 复测或换机制假设')
    else:
        verdict=dict(verdict=f'{main}（E3 跨模型判决）',
            next_step='幅度轴机制族跨模型成立（GLM4-9B+Qwen3-4B）：扩展 Qwen3-14B 复测 + 细化换算深度扫描，再上任务级推广')''')

# ---- R16 conclusion ----
rep("conclusion=dict(schema='unaided-wgt-peakinject-glm9.conclusion.v1',","conclusion=dict(schema='unaided-wgt-xmodel-qwen4.conclusion.v1',")
rep("""        behavior=J(beh),axes=J(axes),verdict=J(verdict),dose_layers=J(layer_tab),
        w2_sweep_consistency=dict(weight_L24_measured=J(axes['weight']['t2_delta_gap']),w2_sweep_ref=2.68),""",
    """        behavior=J(beh),axes=J(axes),verdict=J(verdict),dose_layers=J(layer_tab),probe=J(probe_tab),
        depth_conversion=dict(glm_L20_50pct_to='qwen_L18',glm_L24_60pct_to='qwen_L22_nearest',primary=J(PRIMARY)),""")
rep("rules_note='R-MTH-37 arm fields explicit + arm-difference assertions; R-MTH-38 analyse reorders by case_id; R-MET-47/51 decoupled random directions; R-MET-49 degenerate guards; held-out main criterion (D17/D24).')",
    "rules_note='R-MTH-37 arm fields explicit + arm-difference assertions; R-MTH-38 analyse reorders by case_id; R-MET-47/51 decoupled random directions; R-MET-49 degenerate guards; held-out main criterion (D17/D24); E1 axis gates ported from W1 verbatim (D15 centering).')")

# ---- R17 profile lines ----
slice_rep("    prof=['# W2b","'',f\"判决：{verdict['verdict']}\",'']", '''    prof=['# W3 Qwen3-4B 幅度轴跨模型 E3 剖面','',
        ' '.join(f"{a}: base acc={beh[a]['acc']:.3f} P=L{axes[a]['primary_layer']} L*={axes[a]['lstar']}" for a in ATTRS),
        ' '.join(f"{a}@P: T1 rho={axes[a]['t1_rho']:.3f} T2 dgap={axes[a]['t2_delta_gap']:.3f}(rand {axes[a]['rand_med_abs']:.3f}) T3 flip +{axes[a]['t3_flip_plus']:.2f}/-{axes[a]['t3_flip_minus']:.2f} -> {axes[a]['label']}" for a in ATTRS),
        ' '.join(f"{a} E1: rho_ho={axes[a]['axis']['rho_ho']:.3f}@L{axes[a]['axis']['layer']} p={axes[a]['axis']['p_perm']} sign={axes[a]['axis']['sign_acc']:.2f} rand锚={axes[a]['axis']['rand_anchor_med']:.3f} -> {axes[a]['axis']['label']}" for a in ATTRS),
        f"probe L28: {J(probe_tab)}",
        f"V3 混杂 ρ(Δgap,rank): {conf}   V4 base(Qwen) vs W1(GLM 0.9125/0.8375) flag: {v4_flag}",
        '',f"判决：{verdict['verdict']}",'']''')

# ---- R18 selftest expectations + per-attr partial kk ----
rep("""        for gi,arm in enumerate(arms):
            a=arm['attr'];kk=k_rand if arm['kind']=='rand' else k_real""",
    """        for gi,arm in enumerate(arms):
            a=arm['attr'];kk=k_rand if arm['kind']=='rand' else (k_real if (scenario!='partial' or a=='size') else 0.)
            if kk==0.: kk=1e-3  # arm-difference assertion (R-MTH-37): every injected arm must move logits""")
rep("""    assert 'DIRECTION-STEERABLE（两属性）' in got['steer'],got
    assert 'PARTIAL-STEERABLE' in got['partial'],got
    assert got['flat'].startswith('NOT-STEERABLE'),got
    assert got['nonspec'].startswith('NOT-STEERABLE'),got
    assert got['signflip'].startswith('NOT-STEERABLE'),got
    assert 'NOT-STEERABLE' in got['degenerate'],got""",
    """    assert got['steer'].startswith('CROSS-MODEL-TRANSFERRED'),got
    assert got['partial'].startswith('PARTIAL-TRANSFER'),got
    assert got['flat'].startswith('NOT-TRANSFERRED'),got
    assert got['nonspec'].startswith('NOT-TRANSFERRED'),got
    assert got['signflip'].startswith('NOT-TRANSFERRED'),got
    assert got['degenerate'].startswith('NOT-TRANSFERRED'),got""")

# ---- R19 global renames (word-safe) ----
import re
t=re.sub(r'\bGLMDL\b','QWENDL',t)
t=re.sub(r'\bCAP_OUT\b','PARENT',t)
t=t.replace('wgt-peakinject-profile.md','wgt-xmodel-profile.md')
t=t.replace('unaided_wgt_peakinject_glm9_v1','unaided_wgt_xmodel_qwen4_v1')
t=t.replace('unaided-wgt-peakinject-glm9-v1','unaided-wgt-xmodel-qwen4-v1')
# restore PARENT to the W2b result dir (global rename above caught it too)
rep("PARENT=RESULT/'unaided_wgt_xmodel_qwen4_v1'","PARENT=RESULT/'unaided_wgt_peakinject_glm9_v1'")

# ---- final stale-reference assertions ----
for stale in ('GLMDL','CAP_OUT','kv_bf_glm9','W2 sweep 峰层位正对照校准','WGT_PEAKINJECT_GLM9_E2_PREREG_v1 的预注册执行','wgt-peakinject-profile'):
    assert stale not in t,('stale reference remains',stale)
assert t.count('unaided_wgt_peakinject_glm9_v1')==1  # PARENT only
assert 'PROBE_LAYERS' in t and 'axes_e1' in t and 'CROSS-MODEL-TRANSFERRED' in t
import ast
ast.parse(t)
DST.write_text(t,encoding='utf-8')
print('derived',DST,'lines',t.count('\n')+1)
