# -*- coding: utf-8 -*-
"""Derive tests/gpt5/unaided_wgt_peakinject_glm9_v1.py from unaided_wgt_inject_glm9_v1.py (W2b).
Every replacement asserts exactly-one match. Run from repo root with .venv python."""
from pathlib import Path

SRC = Path('tests/gpt5/unaided_wgt_inject_glm9_v1.py')
DST = Path('tests/gpt5/unaided_wgt_peakinject_glm9_v1.py')
t = SRC.read_text(encoding='utf-8')

def rep(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, f'match count {n} != {count} for: {old[:80]!r}'
    t = t.replace(old, new)

# ---- R1 header docstring ----
rep('''"""Step W2: weight/size magnitude-direction injection E2 in GLM4-9B (W1 transplant).

Rebuilds the W1 axis directions in-run from band-B residuals (same recipe verbatim:
derivation=odd ranks, high/low split at derivation median, d_l=normalize(mean(hi)-mean(lo)));
then injects alpha*sigma_proj(l)*d_unit into the last-position residual before layer l on
band-A forced-choice prompts. Arms per attribute: dose (6 alphas at L*), full 40-layer
sweep at +2sigma (report level), and 8 decoupled random directions x {+-2} as null.
Endpoints: Delta gap (forced two-choice logit margin) and flip-to-injected-pole rate on
held-out (even-rank) rows only. Gates T1 dose-response / T2 effect vs random null /
T3 sign-symmetric flip. Conclusion words capped at E2 'lead' (D10).
"""''',
'''"""Step W2b: weight/size direction-injection peak-layer full-criteria control (W2 follow-up).

W2 sweep (report level) hinted weight injection efficacy peaks at L24-28 (dgap 2.68@L24 >> 0.20
at representation peak L8). This run calibrates that hint with the full T1/T2/T3 criteria at
preregistered layers: weight dose at L24/L26/L28 + random null at L24; size dose at L20 (T3
retest) and L24 (exploratory) + random nulls. No sweep arm table (peaks already measured).
Directions rebuilt in-run from band-B residuals (W1 recipe verbatim). Endpoints: Delta gap and
flip-to-pole on held-out (even-rank) rows only. Conclusion words capped at E2 'lead' (D10).
"""''')

# ---- R2..R11 constants ----
rep("OUT=RESULT/'unaided_wgt_inject_glm9_v1'", "OUT=RESULT/'unaided_wgt_peakinject_glm9_v1'")
rep("SMOKE=REPO/'tests/gpt5_temp/unaided_wgt_inject_smoke_v1'", "SMOKE=REPO/'tests/gpt5_temp/unaided_wgt_peakinject_smoke_v1'")
rep("SYNTHETIC=REPO/'tests/glm5_temp/unaided_wgt_inject_selftest_v1'", "SYNTHETIC=REPO/'tests/glm5_temp/unaided_wgt_peakinject_selftest_v1'")
rep("REH=REPO/'tests/gpt5_temp/unaided_wgt_inject_rehearsal_v1'", "REH=REPO/'tests/gpt5_temp/unaided_wgt_peakinject_rehearsal_v1'")
rep("METHOD='unaided-wgt-inject-glm9.v1'", "METHOD='unaided-wgt-peakinject-glm9.v1'")
rep("RUN='unaided-wgt-inject-glm9-v1'", "RUN='unaided-wgt-peakinject-glm9-v1'")
rep('SEED=2026120902', 'SEED=2026120603')
rep('CAP=6000', 'CAP=4000')
rep("MATERIAL_TAG='unaided-wgt-inject.material.v1'", "MATERIAL_TAG='unaided-wgt-peakinject.material.v1'")
rep("RAND_SEED_TAG='wgt-inject-random|not-'+MATERIAL_TAG", "RAND_SEED_TAG='wgt-peakinject-random|not-'+MATERIAL_TAG")

# ---- R12 layer constants ----
rep("RAND_ALPHAS=(-2,2)\n",
    "RAND_ALPHAS=(-2,2)\n"
    "DOSE_LAYERS=dict(weight=(24,26,28),size=(20,24))\n"
    "RAND_LAYERS=dict(weight=(24,),size=(20,24))\n"
    "PRIMARY=dict(weight=24,size=20)\n")

# ---- R13 RULE block (marker-slice replace: long CJK exact match is brittle) ----
i0 = t.index('RULE=dict(')
END = "Q6-B 边界同 W1。')"
i1 = t.index(END) + len(END)
NEW_RULE = """RULE=dict(
 question='(Q1 主判) W2 sweep 报告级线索（weight 注入效力峰 L24：Delta gap 2.68@+2sigma 远大于表征峰 L8 的 0.20）能否通过完整判据校准：在预注册层位 L24 跑 T1 剂量响应 + T2 随机方向零分布 + T3 符号对称翻转？(Q2 次级) weight@L26/L28 仅 T1 形状；size@L20 T3 复测（W2 flip 0.25/0.20 未达 0.30 门）+ size@L24 探测级。主判层位 P(weight)=24、P(size)=20 预注册固定。',
 material='与 W1/W2 同源生成器（40 常识名词/预注册序位/同模板，MATERIAL_TAG 区分 case_id）。B 档（方向重算，80 题）：The {attr} of a/an {noun} is——抓末位残差全 40 层 fp16；方向构造与 W1 逐字同配方（derivation=奇序位 20 物体，high/low=derivation 中位数两侧各 10，d_l=normalize(mean(hi)-mean(lo))，sigma_l=derivation 投影标准差）。A 档（注入靶，160 题）：Q: Is a/an {noun} {w1} or {w2}?\\nA: {Art} {noun} is。held-out=偶数序位，主判据只用 held-out（D17/D24）。',
 layout='批 16 右对齐 pad（宽 <=96）。先跑 B 档算方向/sigma，再按属性跑 A 档。注入=末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。臂/属性：weight dose 6@L24 + dose 6@L26 + dose 6@L28 + rand 8×{±2}@L24 = 34 臂；size dose 6@L20 + dose 6@L24 + rand 8×{±2}@L20 + rand 8×{±2}@L24 = 44 臂。共 78 臂 + base。无 sweep（峰层位已由 W2 测得）。',
 arms='R-MTH-37：每臂显式记录 (attr,layer,alpha,kind,di) 字段；analyse 断言 dose 层位集合==DOSE_LAYERS、rand 层位∈RAND_LAYERS 且含 di、每层 dose alpha 集完整；臂差异断言（dose/rand 臂 max|Delta|>1e-6）。技术门=roundtrip 全量逐位 + base 批与 dose(+2) 批 repeat 逐位相等。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。',
 endpoints='gap(row,arm)=max_logit(高档词 id 集)-max_logit(低档词 id 集)（W1 强制二选一口径）；Delta gap=gap(arm)-gap(base)。flip(+2→高档)=held-out 低档物体中 winner 变高档词比例；flip(-2→低档) 对称。退化守卫（R-MET-49）：sigma_l<1e-8 → 该层位强制 NOT-STEERABLE 并标 degenerate。',
 gates='T1 剂量响应（每 dose 层位）：Spearman rho(alpha 网格 7 点含 0, mean_ho Delta gap)>=0.80。T2（限 rand 层位）：mean_ho Delta gap(alpha=+2)>=max(0.30, 3x median|Delta gap| rand@同层位 |alpha|=2)。T3（限 rand 层位）：flip(+2→高档)>=0.30 且 flip(-2→低档)>=0.30（held-out）。层位级判决只用该层位自身的 rand 对照。',
 main='层位级：DIRECTION-STEERABLE=T1∧T2∧T3；PARTIAL-STEERABLE=T1∧(T2∨T3)；否则 NOT-STEERABLE。主判决按主判层位 P(weight)=24、P(size)=20 合并（规则同 W2）；L26/L28 与 size@L24 为次级/探测（T1 形状或探测级，不入主判）。报告级：weight@L24 实测 Delta gap(+2) 与 W2 sweep 参考值 2.68 的一致性。',
 verdict='1 技术门败→TECH-FAIL。2 可用性门：base 强制二选一 acc<0.60/属性→BASELINE-WEAK（注入结果只作线索附注）。3 退化→该属性 NOT-STEERABLE（R-MET-49）。4 主判层位 NOT→「L24 sweep 线索未获完整判据支持：W3 注入靶改 size L20，weight 杠杆需另设计（如 L24 整值交换）」；STEERABLE/PARTIAL→「W3 跨模型以 weight L24 / size L20 为注入靶」。V3 混杂（Delta gap 与 rank 相关）；V4 base acc 与 W1 正式值(0.9125/0.8375)差>0.02 记 flag。',
 power='held-out n=20/属性（低档 10）：T3 flip 0.30↔二项单侧 p≈0.18，靠 T1/T2 联合门补（同 W2）。预算 GPU 估算 2400 s（78 臂×80 行+base+B 档；臂单价 24.6 s 由 W2 排练实测，R-MTH-40 实测定标），CAP 4000 s；排练实测若超估算 1.3×→重冻结。',
 scope='单模型单快照（GLM4-9B BF16）；英文材料；E2 only——结论词上限「干预线索」，禁写「机制是 M」（D10/D22）。这是 W2 sweep 线索的正对照校准轮；Q6-B 边界同 W1/W2。')"""
t = t[:i0] + NEW_RULE + t[i1:]

# ---- R14 dependencies ----
rep("""    names=['tests/glm5/kv_bf_glm9.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py',
           'research/gpt5/docs/WGT_INJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']""",
"""    names=['tests/glm5/kv_bf_glm9.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py',
           'research/gpt5/docs/WGT_PEAKINJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_INJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']""")

# ---- R15 arm_list ----
rep('''def arm_list(lstar):
    """Global arm table (R-MTH-37: explicit fields, shared by acquire/analyse/selftest)."""
    arms=[]
    for a in ATTRS:
        for al in DOSE_ALPHAS:
            arms.append(dict(attr=a,layer=int(lstar[a]),alpha=float(al),kind='dose',di=-1))
        for l in range(LAYERS):
            arms.append(dict(attr=a,layer=l,alpha=2.0,kind='sweep',di=-1))
        for j in range(N_RAND):
            for al in RAND_ALPHAS:
                arms.append(dict(attr=a,layer=int(lstar[a]),alpha=float(al),kind='rand',di=j))
    assert len(arms)==2*(len(DOSE_ALPHAS)+LAYERS+N_RAND*len(RAND_ALPHAS))
    return arms''',
'''def arm_list():
    """Global arm table (R-MTH-37). Layers preregistered (W2b); no sweep (W2 already measured peaks)."""
    arms=[]
    for a in ATTRS:
        for l in DOSE_LAYERS[a]:
            for al in DOSE_ALPHAS:
                arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='dose',di=-1))
        for l in RAND_LAYERS[a]:
            for j in range(N_RAND):
                for al in RAND_ALPHAS:
                    arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='rand',di=j))
    assert len(arms)==sum(len(DOSE_LAYERS[a])*len(DOSE_ALPHAS)+len(RAND_LAYERS[a])*N_RAND*len(RAND_ALPHAS) for a in ATTRS)
    return arms''')

# ---- R16/R17 freeze title + hypothesis ----
rep("    plan=old|dict(title='W线W2：GLM4-9B重量尺寸幅度方向注入E2——剂量响应与符号对称翻转',",
    "    plan=old|dict(title='W线W2b：GLM4-9B重量轴L24注入峰完整判据正对照——sweep线索校准与W3定靶',")
rep("        hypothesis='主假设 DIRECTION-STEERABLE（两属性）：沿幅度轴正向注入推行为向高档词、反向注入反向偏移，T1 rho>=0.80 且 T2 超随机零分布且 T3 双向 flip>=0.30；备择一 单属性；备择二 PARTIAL-STEERABLE；备择三 NOT-STEERABLE（幅度轴=可读指纹，「几何≠计算」第五例，E 集+1）；备择四 TECH-FAIL/退化。',",
    "        hypothesis='主假设 STEERABLE@P(weight)=24：W2 sweep 峰层位通过完整判据（T1∧T2∧T3 或 T1∧(T2∨T3) PARTIAL）；备择一 仅 size@L20 复现而 weight@L24 NOT；备择两主判层位均 NOT（sweep Delta gap 为伪信号，W3 靶改判 size L20）；备择三 TECH-FAIL/退化/BASELINE-WEAK。',")

# ---- R18 archive_reason ----
rep("        archive_reason='WGT_INJECT_GLM9_E2_PREREG_v1 的预注册执行：GLM4-9B 幅度方向注入 E2（B 档重算 W1 配方方向；A 档 124 臂注入：dose 6 alpha + 全层 sweep@+2sigma + 8 条解耦随机方向 x +-2 对照；held-out 主判据 T1 剂量响应 + T2 零分布校准效应量 + T3 符号对称翻转）。中心无同口径运行（方法键与关键词查重）。',",
    "        archive_reason='WGT_PEAKINJECT_GLM9_E2_PREREG_v1 的预注册执行：GLM4-9B W2 sweep 峰层位正对照校准（weight dose 6@L24/L26/L28 + rand@L24；size dose 6@L20/L24 + rand@L20/L24；共 78 臂；主判层位 weight L24/size L20 跑完整 T1/T2/T3）。中心无同口径运行（方法键与关键词查重）。',")

# ---- R19 arm_list call sites ----
rep('arms=arm_list(lstar)', 'arms=arm_list()', count=2)
rep('[json.dumps(x) for x in arm_list(lstar)]', '[json.dumps(x) for x in arm_list()]', count=1)
assert 'arm_list(lstar)' not in t

# ---- R20 provisional_spec extra fields ----
rep("        alphas=list(DOSE_ALPHAS),alpha_grid=list(ALPHA_GRID),n_rand=N_RAND,layers=LAYERS,",
    "        alphas=list(DOSE_ALPHAS),alpha_grid=list(ALPHA_GRID),n_rand=N_RAND,layers=LAYERS,\n"
    "        dose_layers=J(DOSE_LAYERS),rand_layers=J(RAND_LAYERS),primary=J(PRIMARY),")

# ---- R21 analyse assertions block ----
rep("""    for a in ATTRS:
        dose=arms_of(a,'dose');sweep=arms_of(a,'sweep');rnd=arms_of(a,'rand')
        assert len(dose)==len(DOSE_ALPHAS) and len(sweep)==LAYERS and len(rnd)==N_RAND*len(RAND_ALPHAS)
        assert [arms[i]['layer'] for i in dose]==[lstar[a]]*len(dose),'dose layer != L* (R-MTH-37)'
        assert sorted(arms[i]['layer'] for i in sweep)==list(range(LAYERS)),'sweep must cover all layers'
        assert all(arms[i]['di']>=0 for i in rnd),'rand arms missing di field'
        assert sorted(arms[i]['alpha'] for i in dose)==sorted(DOSE_ALPHAS)
        # arm-difference assertion: injected arms must move logits (R-MTH-37)
        for i in dose+rnd:
            d=np.abs(AMSC[i,AMVAL[i]]-np.where(AMVAL[i][:,None],SCS,0.)[AMVAL[i]]).max()
            assert d>1e-6,f'arm {i} produced no change'""",
"""    for a in ATTRS:
        dose=arms_of(a,'dose');rnd=arms_of(a,'rand')
        assert len(dose)==len(DOSE_ALPHAS)*len(DOSE_LAYERS[a]),'dose arm count'
        assert sorted(arms[i]['layer'] for i in dose)==sorted([l for l in DOSE_LAYERS[a] for _ in DOSE_ALPHAS]),'dose layers != preregistered (R-MTH-37)'
        assert sorted(arms[i]['alpha'] for i in dose)==sorted(DOSE_ALPHAS*len(DOSE_LAYERS[a]))
        assert len(rnd)==N_RAND*len(RAND_ALPHAS)*len(RAND_LAYERS[a]),'rand arm count'
        assert all(arms[i]['layer'] in RAND_LAYERS[a] for i in rnd),'rand layer not preregistered (R-MTH-37)'
        assert all(arms[i]['di']>=0 for i in rnd),'rand arms missing di field'
        # arm-difference assertion: injected arms must move logits (R-MTH-37)
        for i in dose+rnd:
            d=np.abs(AMSC[i,AMVAL[i]]-np.where(AMVAL[i][:,None],SCS,0.)[AMVAL[i]]).max()
            assert d>1e-6,f'arm {i} produced no change'""")

# ---- R22 analyse per-attribute decision block ----
rep("""    # per-attribute decision
    axes={};sweep_tab={}
    for a in ATTRS:
        sel=np.flatnonzero(attrA==a);sel_ho=[i for i in sel if rankA[i]%2==0]
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dose=arms_of(a,'dose')
        dose_by_alpha={round(arms[i]['alpha'],2):i for i in dose}
        dg=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]-(SCS[:,i0]-SCS[:,i1])
        cur=np.array([float(dg(dose_by_alpha[al])[sel_ho].mean()) if al!=0 else 0. for al in ALPHA_GRID])
        rho_t1,deg_t1=spearman(ALPHA_GRID,cur)
        rnd=arms_of(a,'rand')
        rand_abs=np.concatenate([np.abs(dg(i)[sel_ho]) for i in rnd if abs(arms[i]['alpha'])==2.])
        rand_med=float(np.median(rand_abs)) if len(rand_abs) else 0.
        dgp=float(dg(dose_by_alpha[2.0])[sel_ho].mean())
        t2_pass=dgp>=max(th['t2_abs'],th['t2_rand_mult']*rand_med)
        # T3 sign-symmetric flips (forced-choice winner from injected gap)
        gap_of=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]
        low_ho=[i for i in sel_ho if expA[i]==PAIR[a][1]]
        high_ho=[i for i in sel_ho if expA[i]==PAIR[a][0]]
        flip_p=float((gap_of(dose_by_alpha[2.0])[low_ho]>0).mean()) if low_ho else 0.
        flip_m=float((gap_of(dose_by_alpha[-2.0])[high_ho]<0).mean()) if high_ho else 0.
        t3_pass=flip_p>=th['t3_flip'] and flip_m>=th['t3_flip']
        sigma_l=float(sigmas[a][lstar[a]])
        degenerate=bool(zero[a][lstar[a]] or sigma_l<th['deg_sigma'] or deg_t1)
        if degenerate: lab='NOT-STEERABLE';degen=True
        elif rho_t1>=th['t1_rho'] and t2_pass and t3_pass: lab='DIRECTION-STEERABLE';degen=False
        elif rho_t1>=th['t1_rho'] and (t2_pass or t3_pass): lab='PARTIAL-STEERABLE';degen=False
        else: lab='NOT-STEERABLE';degen=False
        axes[a]=dict(lstar=int(lstar[a]),sigma_lstar=round(sigma_l,4),rho_der_lstar=round(float(rho_der[a][lstar[a]]),4),
            t1_rho=round(float(rho_t1),4),dose_curve=J(cur),t2_delta_gap=round(dgp,4),
            rand_med_abs=round(rand_med,4),t2_pass=bool(t2_pass),t3_flip_plus=round(flip_p,4),
            t3_flip_minus=round(flip_m,4),t3_pass=bool(t3_pass),label=lab,degenerate=degenerate,
            n_ho=int(len(sel_ho)))
        sweep_tab[a]=[dict(layer=l,mean_dgap=round(float(dg([i for i in sweep if arms[i]['layer']==l][0])[sel_ho].mean()),4),
            flip_to_high=round(float((gap_of([i for i in sweep if arms[i]['layer']==l][0])[sel_ho]>0).mean()),4)) for l in range(LAYERS)]""",
"""    # per-attribute decision (primary layer: full criteria; secondary layers: T1 shape / exploratory)
    axes={};layer_tab={}
    for a in ATTRS:
        sel=np.flatnonzero(attrA==a);sel_ho=[i for i in sel if rankA[i]%2==0]
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dg=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]-(SCS[:,i0]-SCS[:,i1])
        gap_of=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]
        low_ho=[i for i in sel_ho if expA[i]==PAIR[a][1]]
        high_ho=[i for i in sel_ho if expA[i]==PAIR[a][0]]
        dose=arms_of(a,'dose');rnd_all=arms_of(a,'rand')
        layer_tab[a]={}
        for l in DOSE_LAYERS[a]:
            di=[i for i in dose if arms[i]['layer']==l]
            assert len(di)==len(DOSE_ALPHAS)
            by_alpha={round(arms[i]['alpha'],2):i for i in di}
            cur=np.array([float(dg(by_alpha[al])[sel_ho].mean()) if al!=0 else 0. for al in ALPHA_GRID])
            rho_t1,deg_t1=spearman(ALPHA_GRID,cur)
            blk=dict(t1_rho=round(float(rho_t1),4),dose_curve=J(cur),n_ho=int(len(sel_ho)))
            if l in RAND_LAYERS[a]:
                rnd=[i for i in rnd_all if arms[i]['layer']==l]
                assert len(rnd)==N_RAND*len(RAND_ALPHAS) and all(arms[i]['di']>=0 for i in rnd)
                rand_abs=np.concatenate([np.abs(dg(i)[sel_ho]) for i in rnd if abs(arms[i]['alpha'])==2.])
                rand_med=float(np.median(rand_abs)) if len(rand_abs) else 0.
                dgp=float(dg(by_alpha[2.0])[sel_ho].mean())
                t2_pass=dgp>=max(th['t2_abs'],th['t2_rand_mult']*rand_med)
                flip_p=float((gap_of(by_alpha[2.0])[low_ho]>0).mean()) if low_ho else 0.
                flip_m=float((gap_of(by_alpha[-2.0])[high_ho]<0).mean()) if high_ho else 0.
                t3_pass=flip_p>=th['t3_flip'] and flip_m>=th['t3_flip']
                sigma_l=float(sigmas[a][l]);deg_l=bool(zero[a][l] or sigma_l<th['deg_sigma'] or deg_t1)
                if deg_l: lab='NOT-STEERABLE'
                elif rho_t1>=th['t1_rho'] and t2_pass and t3_pass: lab='DIRECTION-STEERABLE'
                elif rho_t1>=th['t1_rho'] and (t2_pass or t3_pass): lab='PARTIAL-STEERABLE'
                else: lab='NOT-STEERABLE'
                blk|=dict(t2_delta_gap=round(dgp,4),rand_med_abs=round(rand_med,4),t2_pass=bool(t2_pass),
                    t3_flip_plus=round(flip_p,4),t3_flip_minus=round(flip_m,4),t3_pass=bool(t3_pass),
                    sigma=round(sigma_l,4),degenerate=bool(deg_l),label=lab)
            else:
                blk|=dict(label='T1-SHAPE-ONLY',degenerate=bool(deg_t1))
            layer_tab[a][str(l)]=blk
        prim=layer_tab[a][str(PRIMARY[a])]
        axes[a]=dict(primary_layer=int(PRIMARY[a]),lstar=int(lstar[a]),
            sigma_primary=round(float(sigmas[a][PRIMARY[a]]),4),rho_der_lstar=round(float(rho_der[a][lstar[a]]),4),
            t1_rho=prim['t1_rho'],dose_curve=prim['dose_curve'],t2_delta_gap=prim['t2_delta_gap'],
            rand_med_abs=prim['rand_med_abs'],t2_pass=bool(prim['t2_pass']),
            t3_flip_plus=prim['t3_flip_plus'],t3_flip_minus=prim['t3_flip_minus'],t3_pass=bool(prim['t3_pass']),
            label=prim['label'],degenerate=bool(prim['degenerate']),n_ho=int(prim['n_ho']))""")

# ---- R23 V3 confound dose selection ----
rep("        dose=[i for i in arms_of(a,'dose') if arms[i]['alpha']==2.][0]",
    "        dose=[i for i in arms_of(a,'dose') if arms[i]['layer']==PRIMARY[a] and arms[i]['alpha']==2.][0]")

# ---- R24 verdict NOT / STEERABLE branches ----
rep("""    elif main=='NOT-STEERABLE':
        verdict=dict(verdict='NOT-STEERABLE（E2 干预线索）',
            next_step='幅度轴=可读指纹非因果通路：「几何≠计算」第五例，W 线 E 集+1；如实记录')
    else:
        verdict=dict(verdict=f'{main}（E2 干预线索，D10）',
            next_step='幅度方向因果通路成立（线索级）：下一步 W3 跨模型 Qwen3-4B 冲 E3')""",
"""    elif main=='NOT-STEERABLE':
        verdict=dict(verdict='NOT-STEERABLE@primary（E2 干预线索）',
            next_step='L24 sweep 线索未获完整判据支持（W 线 E 集+1）：W3 注入靶改 size L20；weight 杠杆需另设计（如 L24 整值交换 E3-C 口径）')
    else:
        verdict=dict(verdict=f'{main}（E2 干预线索，D10）',
            next_step='sweep 峰层位因果杠杆获完整判据支持（线索级）：W3 跨模型 Qwen3-4B 以 weight L24 / size L20 为注入靶')""")

# ---- R25 conclusion schema + fields ----
rep("    conclusion=dict(schema='unaided-wgt-inject-glm9.conclusion.v1',method=METHOD,rules=RULE,",
    "    conclusion=dict(schema='unaided-wgt-peakinject-glm9.conclusion.v1',method=METHOD,rules=RULE,")
rep("        behavior=J(beh),axes=J(axes),verdict=J(verdict),sweep=J(sweep_tab),",
    "        behavior=J(beh),axes=J(axes),verdict=J(verdict),dose_layers=J(layer_tab),\n"
    "        w2_sweep_consistency=dict(weight_L24_measured=J(axes['weight']['t2_delta_gap']),w2_sweep_ref=2.68),")

# ---- R26 profile block ----
rep("""    prof=['# W2 GLM4-9B 幅度方向注入 E2 剖面','',
        ' '.join(f"{a}: base acc={beh[a]['acc']:.3f} L*={axes[a]['lstar']} sigma={axes[a]['sigma_lstar']:.3f}" for a in ATTRS),
        ' '.join(f"{a}: T1 rho={axes[a]['t1_rho']:.3f} T2 dgap={axes[a]['t2_delta_gap']:.3f}(rand {axes[a]['rand_med_abs']:.3f}) T3 flip +{axes[a]['t3_flip_plus']:.2f}/-{axes[a]['t3_flip_minus']:.2f} -> {axes[a]['label']}" for a in ATTRS),
        f"V3 混杂 ρ(Δgap,rank): {conf}   V4 base vs W1 flag: {v4_flag}",
        '',f"判决：{verdict['verdict']}",'']""",
"""    prof=['# W2b GLM4-9B weight L24 注入峰正对照剖面','',
        ' '.join(f"{a}: base acc={beh[a]['acc']:.3f} P=L{axes[a]['primary_layer']} L*={axes[a]['lstar']}" for a in ATTRS),
        ' '.join(f"{a}@P: T1 rho={axes[a]['t1_rho']:.3f} T2 dgap={axes[a]['t2_delta_gap']:.3f}(rand {axes[a]['rand_med_abs']:.3f}) T3 flip +{axes[a]['t3_flip_plus']:.2f}/-{axes[a]['t3_flip_minus']:.2f} -> {axes[a]['label']}" for a in ATTRS),
        f"W2 sweep 一致性: weight@L24 Δgap 实测 {axes['weight']['t2_delta_gap']:.3f} vs sweep 参考 2.68",
        f"V3 混杂 ρ(Δgap,rank): {conf}   V4 base vs W1 flag: {v4_flag}",
        '',f"判决：{verdict['verdict']}",'']""")

# ---- R27/R28/R29 profile file name ----
rep("keep('wgt-inject-profile.md','derived')", "keep('wgt-peakinject-profile.md','derived')")
rep("    for n in ('conclusion.json','technical.json','wgt-inject-profile.md','scan-raw.npz','case_results.jsonl'):",
    "    for n in ('conclusion.json','technical.json','wgt-peakinject-profile.md','scan-raw.npz','case_results.jsonl'):")
rep("    for stale in ('conclusion.json','technical.json','wgt-inject-profile.md','rehearsal.json'):",
    "    for stale in ('conclusion.json','technical.json','wgt-peakinject-profile.md','rehearsal.json'):")
rep("(REH/'wgt-inject-profile.md').exists()",
    "(REH/'wgt-peakinject-profile.md').exists()")
rep("(out/'wgt-inject-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')",
    "(out/'wgt-peakinject-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')")

rep("        dataset=old['dataset']|dict(id='unaided-wgt-inject-glm9',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],",
    "        dataset=old['dataset']|dict(id='unaided-wgt-peakinject-glm9',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],")

# ---- R30 smoke message ----
rep("checked_dir(SMOKE,256*2**20,operation='W2 GLM4-9B 幅度方向注入技术试跑')",
    "checked_dir(SMOKE,256*2**20,operation='W2b GLM4-9B weight L24 注入峰正对照技术试跑')")

# sanity: no stale references
for bad in ("arm_list(lstar)", "sweep_tab", "'sweep'", "wgt-inject-profile", "unaided_wgt_inject_",
            "unaided-wgt-inject", "2026120902"):
    assert bad not in t, f'stale reference remains: {bad}'
assert t.count('DOSE_LAYERS') >= 4 and 'PRIMARY=dict(weight=24,size=20)' in t
DST.write_text(t, encoding='utf-8')
print('derived', DST, 'bytes', len(t.encode('utf-8')))
