# -*- coding: utf-8 -*-
"""C17b 吸引错误现象存在性校准轮：从 C17 脚本派生。
C17 教训（TECH-FAIL）：of-PP 1PP 邻距模板基线零吸引（wrong=0.000，紧邻 head 语境压制），
且 sham=PP 虚词 span 因果承重（keep 0.000）→ 对照无效。
改动点：①4 帧扩容（n=204/臂，MDE≈0.07）；②距离/句式扫描 V1(1PP)/V2(2PP)/V3(3PP)/V4(关系从句)；
③双向计分主判（同 tense 对 margin flip）+ 4 池 argmax 副报；④惰性 sham=前置填充句 span（配
V2pl-fill 无阻断对照臂验证惰性）。校准轮不占 E 名额（预注册声明）。
派生纪律：R-MTH-39——launch 门键名与 acquire 汇总键逐处自查；R-MTH-42——selftest 覆盖全判决档。
"""
import re, shutil, io

SRC = 'tests/gpt5/unaided_colour_c17_q4_agreement.py'
DST = 'tests/gpt5/unaided_colour_c17b_q4_agrcalib.py'
shutil.copyfile(SRC, DST)
src = io.open(DST, encoding='utf-8').read()

def rep(old, new, n=1):
    global src
    assert src.count(old) == n, f'anchor count {src.count(old)} != {n}: {old[:70]!r}'
    src = src.replace(old, new)

# ---- Z. R-MTH-39 第六例修正：技术门键 teach2 从未由 acquire 写入（C17 TECH-FAIL 同根）----
# 本脚本 family_max_abs 实写键 = teach / teach_en / 各阻断臂 _off/_in；门须与实写键对齐。
rep("and fa.get('teach',0.)>0 and fa.get('teach2',0.)>0",
    "and fa.get('teach',0.)>0 and fa.get('teach_en',0.)>0")
rep("famd=dict(teach=1.,teach2=1.)",
    "famd=dict(teach=1.,teach_en=1.)")
# ---- Z2. 方法版本 bump：v1 已归档（幽灵门错误判决 TECH-FAIL），门修正后以 v2 重跑 ----

# ---- A. docstring 整体替换 ----
NEWDOC = '''"""
Step C17b: attraction-error phenomenon-existence calibration (baseline round, no E-set credit).
C17 (Phase 3809) TECH-FAIL taught two lessons: (1) the of-PP adjacent template elicits ZERO
attraction errors in Qwen3-4B (wrong_rate=0.000 - the adjacent-head context suppresses the
attractor), and (2) the PP-function-word sham ("of the" span) is causally load-bearing
(keep_rate=0.000), invalidating the control. This calibration round therefore scans
template families known to elicit attraction errors before any causal arm is run:
  V1 = the H of the A                      (1PP, C17 replication baseline)
  V2 = the H of the A from the B           (2PP)
  V3 = the H of the A from the B near the C (3PP)
  V4 = the H of the A that the clerk checked (relative clause)
plus an inert-sham probe: a filler sentence ("The survey was completed in June.") is
prepended and its span blocked (V2pl-fill-shamF), with an unblocked control (V2pl-fill).
All PP nouns are plural in *pl arms and singular in *sg arms. Four frames (2 contexts x
present/past) give n=204/arm. Scoring: 4-verb pool (is/are/was/were) argmax as in C17,
plus a same-tense pair margin flip rate derived from pooled verb logits (primary).

Main judgement (calibration, preregistered):
  PHENOMENON-FOUND: some variant has gap_v = wrong(V_pl) - wrong(V_sg) >= 0.08 with
      win(V_sg) >= 0.60 -> selected template(s) frozen for the C17b causal round.
  NO-PHENOMENON (E-negative): no variant passes -> 4B does not produce attraction errors
      in any tested family; local syntax dominates; causal round not opened.
  NULL-BASELINE-ABSENT: win(V1sg) < 0.60.  INERT-SHAM-FAIL flag: |win(shamF)-win(fill)| > 0.05.
  TECH-FAIL: wiring gates. Calibration rounds earn no E-set credit (prereg section 7).
"""
'''
src = re.sub(r'^""".*?"""', NEWDOC, src, count=1, flags=re.S)
assert 'phenomenon-existence calibration' in src

# ---- B. 路径与身份 ----
rep("OUT = RESULT / 'unaided_colour_c17_q4_agreement_v1'", "OUT = RESULT / 'unaided_colour_c17b_q4_agrcalib_v1'")
rep("SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c17_smoke'", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c17b_smoke'")
rep("SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c17_selftest'", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c17b_selftest'")
rep("REH = REPO / 'tests/gpt5_temp/unaided_colour_c17_rehearsal'", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c17b_rehearsal'")
rep("METHOD = 'unaided-colour-c17-q4-agreement.v1'", "METHOD = 'unaided-colour-c17b-q4-agrcalib.v2'")
rep("RUN = 'unaided-colour-c17-q4-agreement-v1'", "RUN = 'unaided-colour-c17b-q4-agrcalib-v1'")
rep("MATERIAL_TAG = 'unaided-colour-c17-q4-agreement.material.v1'", "MATERIAL_TAG = 'unaided-colour-c17b-q4-agrcalib.material.v1'")
rep("RAND_TAG = 'colour-c17-random|not-' + MATERIAL_TAG", "RAND_TAG = 'colour-c17b-random|not-' + MATERIAL_TAG")
rep("c17-profile.md", "c17b-profile.md", 5)

# ---- C. 臂结构 / 帧 / 阈值 / 预算 ----
rep("""CTX = {0: 'According to the inventory,', 1: 'According to the records from last year,'}""",
"""CTX = {0: 'According to the inventory,', 1: 'According to the records from last year,',
       2: 'According to the checklist,', 3: 'According to the ledger from October,'}
FRAMES = (0, 1, 2, 3)  # frame0/2 现在时（is/are），frame1/3 过去时（was/were）""")
rep("""# span 级全深度阻断（天花板探针）。sham=PP 虚词 span（of the），同掩码机制同位等长。
BLOCK_ARMS = ('attr-pl-blockA', 'attr-pl-blockH', 'attr-pl-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('attr-sg', 'attr-pl', 'head-pl') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（612 行，门全 exercised）""",
"""# C17b 校准轮：惰性 sham 探针=前置填充句 span 全深度阻断（配 V2pl-fill 无阻断对照验证惰性）
VARIANTS = ('V1', 'V2', 'V3', 'V4')
BLOCK_ARMS = ('V2pl-fill-shamF',)
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = tuple(v + s for v in VARIANTS for s in ('sg', 'pl')) + ('V2pl-fill',) + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 10 臂全覆 smoke/rehearsal（2040 行，门全 exercised）""")
rep("""THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35)""",
"""THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35,
                  t_gap=.08, t_inert=.05)""")
rep("SEED = 2026120717", "SEED = 2026120717  # 材料生成与帧结构独立于 SEED（noun 池硬编码），保持同源")
rep("CAP = 1200", "CAP = 1200  # C17b 10 臂 2040 行，预计单段 ~310s；投影门 <600s")

# ---- D. build_material 整函数替换 ----
old_bm_start = src.index("def build_material(dest):")
old_bm_end = src.index("def group_rows(qs):")
NEW_BM = '''def build_material(dest):
    """Deterministic attraction-calibration material; 10 arms x 51 nouns x 4 frames."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    FILLER='The survey was completed in June. '
    rows=[]
    for g in GROUPS:
        variant=g[:2]
        pl=g[2:4]=='pl'
        filler=g in ('V2pl-fill','V2pl-fill-shamF')
        for ni,head in enumerate(NOUNS):
            attr=NOUNS[(ni+7)%len(NOUNS)];nb=NOUNS[(ni+13)%len(NOUNS)];nc=NOUNS[(ni+29)%len(NOUNS)]
            for frame in FRAMES:
                present = frame in (0,2)
                # win/wrong（同 tense 数对立）：sg-head is/was ↔ are/were；pl-head 反向
                if not pl:
                    win='is' if present else 'was';wrong='are' if present else 'were'
                else:
                    win='are' if present else 'were';wrong='is' if present else 'was'
                H=head+('s' if pl else '');A=attr+('s' if pl else '')
                parts=[f'the {H} of the {A}']
                if variant in ('V2','V3') or filler: parts.append(f'from the {nb+("s" if pl else "")}')
                if variant=='V3': parts.append(f'near the {nc+("s" if pl else "")}')
                if variant=='V4': parts.append('that the clerk checked')
                prompt=CTX[frame]+' '+' '.join(parts)
                if filler: prompt=FILLER+prompt
                ids=enc(tok,prompt)
                def find(sub):
                    for st in range(len(ids)-len(sub)+1):
                        if ids[st:st+len(sub)]==sub:
                            return st
                    return None
                h_ids=enc(tok,f' {H}');a_ids=enc(tok,f' of the {A}')
                hs=find(h_ids);as_=find(a_ids)
                assert hs is not None and as_ is not None,(g,ni,frame)
                head_span=list(range(hs,hs+len(h_ids)))
                attr_span=list(range(as_,as_+len(a_ids)))
                block_span=[]
                if g=='V2pl-fill-shamF':
                    f_ids=enc(tok,'The survey was completed in June.')
                    fs=find(f_ids);assert fs is not None,(g,ni,frame)
                    block_span=list(range(fs,fs+len(f_ids)))
                assert len(ids)<=WIDTH-2,(g,ni,frame,len(ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{ni}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'n{ni}',noun=H,
                    frame=frame,wrong=wrong,base_winner=win,base_m=2.5,conflict='',
                    prompt=prompt,input_ids=list(ids),
                    noun_span=head_span,teach_span=list(attr_span),block_span=block_span,
                    pp_span=list(attr_span),
                    case_id=cid,n_tok=len(ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*len(FRAMES)
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：同 variant 同数且同 filler 状态的臂 input_ids 逐位同源
    byk={}
    for r in rows:
        key=(r['family'],r['frame'],r['group'][:2],r['group'][2:4]=='pl','fill' in r['group'])
        byk.setdefault(key,[]).append(r['input_ids'])
    for k,v in byk.items():
        assert len({tuple(x) for x in v})==1,('layout mismatch',k)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='\\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\\n')
    return rows


'''
src = src[:old_bm_start] + NEW_BM + src[old_bm_end:]

# ---- E. freeze 断言帧数 ----
rep("assert len(qs)==len(GROUPS)*N_PAIRS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2",
    "assert len(qs)==len(GROUPS)*N_PAIRS*len(FRAMES) and max(len(q['input_ids']) for q in qs)<=WIDTH-2")

# ---- F. dependencies：加 C17b 预注册与 C17 归档 ----
rep("""           'research/gpt5/docs/COLOUR_C17_Q4_AGREEMENT_PREREG_v1.md','research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md','research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md',""",
"""           'research/gpt5/docs/COLOUR_C17B_Q4_AGRCALIB_PREREG_v1.md','research/gpt5/docs/COLOUR_C17_Q4_AGREEMENT_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c17_q4_agreement_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md','research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md',""")

# ---- G. provisional_spec block_layers 副报文本 ----
rep("rule='constant full-depth span blocks (R-MET-56 family): blockT/blockR/blockRnd keys blocked at all layers; sham=filler span, identical masking mechanism'",
    "rule='constant full-depth span blocks (R-MET-56 family): inert-sham probe = prepended filler sentence span blocked at all layers, with unblocked control arm V2pl-fill'")

# ---- H. acquire 接线门臂名更新 ----
rep("""            if 'attr-sg' in got and 'attr-pl' in got:
                lb=got['attr-sg']['lg_first'];l4=got['attr-pl']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'attr-sg' in got and 'head-pl' in got:
                le=got['head-pl']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.
            band_fam={}
            if 'attr-pl' in got:  # C17 anchor arm (was C15 'chain' leftover, R-MTH-39 case 4)""",
"""            if 'V1sg' in got and 'V1pl' in got:
                lb=got['V1sg']['lg_first'];l4=got['V1pl']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'V2sg' in got and 'V2pl' in got:
                lb2=got['V2sg']['lg_first'];le=got['V2pl']['lg_first']
                teach_en_d=float((le.float()-lb2.float()).abs().max())
            else:
                teach_en_d=0.
            band_fam={}
            if 'V1pl' in got:  # C17b anchor arm（V1pl=V1 基线）""")
rep("""                ia={k:i for i,k in enumerate(keys('attr-pl'))}""",
"""                ia={k:i for i,k in enumerate(keys('V1pl'))}""")
rep("""                    pa=got['attr-pl'][pk][[a for a,_ in pairs]].astype(np.float32)""",
"""                    pa=got['V1pl'][pk][[a for a,_ in pairs]].astype(np.float32)""")

# ---- I. analyse：主判重写（存在性门 + 距离剖面 + 惰性 sham） ----
old_an_start = src.index("    def wr_ind(g):")
old_an_end = src.index("    def margin(PX,g):")
NEW_CORE = '''    def wr_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    def keep_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    def flip_ind(g):
        # 主判副口径：同 tense 数对立对的 margin flip（P(S[wrong]>S[win])，去 tense 竞争混淆）
        Xs=S[G==g]
        return (Xs[:,wrong[G==g]]>Xs[:,win[G==g]]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    wr={a:round(float(wr_ind(a).mean()),4) for a in arms}
    keep={a:round(float(keep_ind(a).mean()),4) for a in arms}
    flip={a:round(float(flip_ind(a).mean()),4) for a in arms}
    base_keep=keep.get('V1sg',float('nan'))
    gaps={v:round(wr.get(v+'pl',float('nan'))-wr.get(v+'sg',float('nan')),4) for v in VARIANTS}
    gaps_flip={v:round(flip.get(v+'pl',float('nan'))-flip.get(v+'sg',float('nan')),4) for v in VARIANTS}
    sel=[v for v in VARIANTS if gaps[v]>=th['t_gap'] and keep.get(v+'sg',0.)>=th['base_gate']]
    inert_gap=round(abs(keep.get('V2pl-fill-shamF',float('nan'))-keep.get('V2pl-fill',float('nan'))),4)
    inert_flag=inert_gap>th['t_inert']
'''
src = src[:old_an_start] + NEW_CORE + src[old_an_end:]

# ---- J. analyse：verdict 分支与 conclusion/prof 替换 ----
old_vd_start = src.index("    th=THRESHOLDS;label=")
old_vd_end = src.index("    save(out/'conclusion.json',conclusion)")
NEW_VD = '''    th=THRESHOLDS;label='AGRCALIB@10arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif base_keep<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（V1sg win={base_keep} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='语法先验基线失败：禁继续解读，先修材料/计分')
    elif not sel:
        verdict=dict(verdict=f'NO-PHENOMENON（全部 4 句式 gap<{th["t_gap"]}：{gaps}；E 负结果记账）× {label}',
            next_step='4B 在全部测试句式下不产生吸引错误：语法通道局部句法为主；C17b 因果轮不开；如需继续须换更强模型（14B）或更强句式族')
    else:
        tag='INERT-SHAM-FAIL（填充句阻断改变行为 '+str(inert_gap)+'>'+str(th['t_inert'])+'，sham 候选作废）' if inert_flag \\
            else 'inert-sham ✓（填充句惰性 '+str(inert_gap)+'≤'+str(th['t_inert'])+'，因果轮 sham 就绪）'
        verdict=dict(verdict=f'PHENOMENON-FOUND（选中句式 {sel}，gap={ {v:gaps[v] for v in sel} }；{tag}）× {label}',
            next_step='校准轮不占 E 名额：以最大 gap 句式冻结 C17b 因果轮预注册（blockA vs inert sham，双向 margin 主判）；距离剖面入算子代数 §7 语法条目')
    conclusion=dict(schema='unaided-colour-c17b-q4-agrcalib.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        wrong_rate=J(wr),keep_rate=J(keep),flip_rate=J(flip),base_keep=J(base_keep),
        gaps=J(gaps),gaps_flip=J(gaps_flip),selected=J(sel),inert_gap=J(inert_gap),inert_flag=J(inert_flag),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (sham full-depth diff vs V1pl >0); R-MTH-41 family#frame pairing + layout-identity assertion; R-MET-55-family baseline hard gate (V1sg >= 0.60); filler-span inert sham probe with unblocked control; calibration round earns no E-set credit.')
    prof=['# C17b 吸引错误存在性校准（Qwen3-4B，51 名词 × 4 帧）剖面','',
        f"V1sg win={base_keep}（硬门 ≥{th['base_gate']}）",
        f"gap(argmax): "+" ".join(f"{v}={gaps[v]}" for v in VARIANTS),
        f"gap(margin flip): "+" ".join(f"{v}={gaps_flip[v]}" for v in VARIANTS),
        f"wrong_rate: "+" ".join(f"{k}={v}" for k,v in wr.items()),
        f"选中句式={sel} | inert_gap={inert_gap}（门 {th['t_inert']}）",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c17b-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                win=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                margin_flip=bool(S[i2][wrong[i2]]>S[i2][win[i2]]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
'''
src = src[:old_vd_start] + NEW_VD + src[old_vd_end:]

# ---- K. selftest 整函数替换 ----
old_st_start = src.index("def selftest():")
old_st_end = src.index("def worker():")
NEW_ST = '''def selftest():
    spec=dict(provisional_spec())
    n_n=16  # 每组 32 行（2 帧）：分辨率 1/32
    # WR=wrong_rate（4 池 argmax）。phenomenon: V3 gap=0.281≥0.08 选中；V1/V2 弱；V4 gap=0.156；
    # inert sham |fill−shamF|=0 → 通过。nophen: 全 gap=0。nullbase: V1sg win=0.5<0.60。techfail: 门键置零。
    def WR(**kw):
        base={g:kw.get(g,0.03125) for g in GROUPS}
        return base
    SCEN={'phenomenon':WR(V3pl=0.3125,V3sg=0.03125,V4pl=0.1875,V2pl=0.08,V2pl_fill=0.08,V2pl_fill_shamF=0.08),
          'nophen':WR(),
          'nullbase':WR(**{'V1sg':0.5}),
          'techfail':WR(V3pl=0.3125,V3sg=0.03125)}
    def make():
        rows=[]
        for g in GROUPS:
            pl=g[2:4]=='pl'
            for ni in range(n_n):
                for frame in (0,1):
                    if not pl:
                        win='is' if frame==0 else 'was';wrong='are' if frame==0 else 'were'
                    else:
                        win='are' if frame==0 else 'were';wrong='is' if frame==0 else 'was'
                    rows.append(dict(case_id=f'{g}-n{ni}-{frame}',group=g,k=0,family=f'n{ni}',frame=frame,
                        wrong=wrong,base_winner=win,base_m=2.5,prompt='x',conflict='',
                        input_ids=list(range(12)),noun_span=[2],teach_span=[0],pp_span=[1],
                        block_span=[0] if g in BLOCK_ARMS else []))
        return rows
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        cnt={};n=len(qs2)
        K=len(COLORS)
        S=np.zeros((n,K),np.float32)
        proj=np.full((n,LAYERS,K),0.2,np.float16)
        projl=np.full((n,LAYERS,K),0.2,np.float16)
        top=np.zeros(n,np.int64)
        FR=SCEN[scen]
        for i,q in enumerate(qs2):
            g=q['group'];wi=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=wi
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,wi]=4.2
            fliprow=cnt[g]<=round(FR.get(g,0.)*32)
            if fliprow:
                S[i,:]=3.;S[i,di]=4.2
            proj[i,:,:]=0.;proj[i,:,wi]=1.
            projl[i,:,:]=0.;projl[i,:,wi]=1.
        famd=dict(teach=1.,teach_en=1.)
        for arm in WINDOWS:
            famd[arm+'_off']=0.
            famd[arm+'_in']=0. if (scen=='techfail') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('phenomenon','nophen','nullbase','techfail')}
    assert got['phenomenon'].startswith('PHENOMENON-FOUND'),got
    assert got['nophen'].startswith('NO-PHENOMENON'),got
    assert got['nullbase'].startswith('NULL-BASELINE-ABSENT'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0


'''
src = src[:old_st_start] + NEW_ST + src[old_st_end:]

# ---- L. RULE 各行整行替换 ----
NEW_RULE = {
 "    question='": """    question='(吸引错误现象存在性校准，模型闭合补全) C17 教训：of-PP 1PP 邻距模板基线零吸引（wrong=0.000）且 PP 虚词 sham 因果承重。本轮为校准轮（不占 E 名额）：4 句式族扫描 V1(1PP,C17 复制)/V2(2PP)/V3(3PP)/V4(关系从句)×sg/pl，4 帧（n=204/臂）；主判 gap_v=wrong(V_pl)−wrong(V_sg)（argmax）与 margin flip 口径（同 tense 对）。存在性门：∃V gap_v≥0.08 且 win(V_sg)≥0.60 → PHENOMENON-FOUND（选中句式冻结因果轮）；全不达 → NO-PHENOMENON（E 负结果：4B 语法通道局部句法为主，因果轮不开）。惰性 sham 探针：前置填充句 span 全深度阻断 vs 无阻断对照，|Δwin|≤0.05 → sham 就绪。硬门：V1sg win≥0.60 否则 NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。',\\n""",
 "    material='": """    material='51 规则名词（NOUNS 硬编码同 C17）；head=NOUNS[i]、attractor A=NOUNS[(i+7)%51]、B=NOUNS[(i+13)%51]、C=NOUNS[(i+29)%51]，*pl 臂全部 PP 名词复数、*sg 臂全部单数。4 帧：frame0/2 现在时（is/are，ctx=inventory/checklist），frame1/3 过去时（was/were，ctx=records/ledger）。V4 从句固定 the clerk checked。sham 探针臂 V2pl-fill/V2pl-fill-shamF 前置填充句 The survey was completed in June.（shamF 阻断其 span 全深度）。10 臂 × 51 × 4=2040 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c17b-q4-agrcalib.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',\\n""",
 "    layout='": """    layout='10 组臂各自成组（每组 204 行），逐组批前向（批 12、宽 192）。阻断=填充句 span 全深度 keys（天花板探针族，R-MET-56）。读出方向=各动词形式 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位四动词池化 argmax（副报）与同 tense 对 margin flip（主判口径之一）；双投影终点=head 名词位与末位各 36 层 × 4 方向投影全曲线（D25）。',\\n""",
 "    arms='": """    arms='10 臂：V1sg/V1pl（C17 复制基线）、V2sg/V2pl、V3sg/V3pl、V4sg/V4pl（距离/句式扫描，全部仅基线无阻断）、V2pl-fill（填充句对照）、V2pl-fill-shamF（填充句 span 阻断）。R-MTH-37：行字段显式（group,head_span,attr_span,block_span），臂差异断言（V1pl vs V1sg logits 差>0、V2pl vs V2sg logits 差>0；shamF vs V1pl 全深度投影差>0）；布局同一性断言。',\\n""",
 "    endpoints='": """    endpoints='行为终点：同 tense 数对立 margin flip（主判口径）+ 4 动词池 argmax==win/wrong（C17 可比副报）。投影终点：head 名词位+末位逐层 4 方向投影全曲线。技术锚：V1sg win≥0.60（R-MET-55 族硬门）。复制锚（报告非门）：V1 gap 对照 C17 归档 gap=0.000（预期同样≈0，紧邻语境压制复现）。判据优先级 预测>剖面>点陈述（D24）。',\\n""",
 "    gates='": """    gates='技术门：roundtrip 2040/2040 逐位；每臂首包 repeat 前向逐位相等；V1pl vs V1sg、V2pl vs V2sg logits 差>0；shamF vs V1pl 全深度投影差>0（双位置取 max，R-MTH-39 第五例）；布局同一性断言。基线硬门：V1sg win≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',\\n""",
 "    main='": """    main='gap_v=wrong_rate(V_pl)−wrong_rate(V_sg)（argmax 口径）与 gaps_flip（margin 口径）逐句式计算。主判：∃V gap_v≥0.08 且 win(V_sg)≥0.60 → PHENOMENON-FOUND（选中句式=全部达标者，取最大 gap 冻结因果轮）；否则 NO-PHENOMENON（E 负结果）。惰性门（报告非主判）：inert_gap=|win(V2pl-fill-shamF)−win(V2pl-fill)|≤0.05 → 填充句 sham 因果轮就绪；>0.05 → INERT-SHAM-FAIL。距离剖面：gap 随 PP 数/句式族的分布（副报）。',\\n""",
 "    verdict='": """    verdict='1 技术门未过→TECH-FAIL。2 V1sg 硬门败→NULL-BASELINE-ABSENT。3 无达标句式→NO-PHENOMENON（E 负结果记账：4B 不产生吸引错误，语法通道局部句法为主；升 14B 或换句式族再探）。4 PHENOMENON-FOUND→校准轮不占 E 名额（预注册声明），产出=选中句式+惰性 sham 状态；因果轮（C17c：block attractor vs inert sham，E2 检验）凭本轮冻结。判决后不调阈值；修订仅预注册追加 §10。',\\n""",
 "    power='": """    power='51 名词 × 4 帧（n=204/臂）。gap 门 0.08 的 MDE≈0.07（α=.05 双侧 power=.80，D19/D23 报告）；经典效应量 0.2–0.4 下 power>0.99。2040 行折算 ~310s；CAP=1200s（投影门 <600s）。smoke=rehearsal=全部 10 臂（门全 exercised）。',\\n""",
 "    scope='": """    scope='只检验规则复数名词子域、of-PP 系句式族、Qwen3-4B 单模型；校准轮无因果主张、不占 E 名额（预注册 §7）；结论不推广到不规则复数、不跨模型（D10/D22）。E 集记账见 verdict。')\\n""",
}
lines_ = src.splitlines(keepends=True)
out = []
for ln in lines_:
    hit = False
    for pref, newln in NEW_RULE.items():
        if ln.startswith(pref):
            out.append(newln.replace('\\n', '\n')); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

# ---- M. plan 标题/hypothesis/alternatives/archive_reason 整行替换 ----
NEW_LINES = {
 "    plan=old|dict(title=": "    plan=old|dict(title='C17b 吸引错误现象存在性校准：距离/句式扫描+惰性 sham 探针（基线轮）',\\n",
 '        hypothesis=': "        hypothesis='主假设（H_PHEN 句式族调节）：≥1 句式族 gap≥0.08 → PHENOMENON-FOUND（吸引效应存在且句式依赖，因果轮就绪）；备择一（H_LOCAL 局部句法）：全部句式 gap<0.08 → NO-PHENOMENON（E 负结果：4B 语法通道局部句法为主）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',\\n",
 '        alternatives=': "        alternatives='距离单调性（gap 随 PP 数递增，经典剖面）；margin 口径与 argmax 口径分离（tense 竞争混淆）；填充句 sham 惰性失败（INERT-SHAM-FAIL→sham 候选作废）；基线漂移（R-MET-55 族硬门）。',\\n",
 '        archive_reason=': "        archive_reason='COLOUR_C17B_Q4_AGRCALIB_PREREG_v1 的预注册执行（现象存在性校准轮，不占 E 名额）：C17 TECH-FAIL 两教训（1PP 邻距零吸引+sham 因果承重）⇒ 先扫 4 句式族找真实吸引错误句式，同时以填充句探针校验惰性 sham 位。10 臂 × 51 名词 × 4 帧=2040 行。中心无同口径运行（方法键与关键词查重）。',\\n",
}
lines_ = src.splitlines(keepends=True)
out = []
for ln in lines_:
    hit = False
    for pref, newln in NEW_LINES.items():
        if ln.startswith(pref):
            out.append(newln.replace('\\n', '\n')); hit = True; break
    if not hit:
        out.append(ln)
src = ''.join(out)

io.open(DST, 'w', encoding='utf-8').write(src)
print('c17b derived ok,', len(src.splitlines()), 'lines')
