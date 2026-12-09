# -*- coding: utf-8 -*-
"""C16 -> C17 派生补丁（文件化）。"""
P = 'tests/gpt5/unaided_colour_c17_q4_agreement.py'
src = open(P, encoding='utf-8').read()


def rep(old, new, count=1):
    global src
    assert old in src, 'MISSING: ' + old[:80]
    src = src.replace(old, new, count)


# ---------- 1. docstring ----------
rep('Step C16: cross-language key swap - is attribute value retrievable across surface keys?',
    'Step C17: agreement attraction - is syntactic number-feature computation cue-based KV retrieval?')

# ---------- 2. 路径/方法/常量 ----------
rep("OUT = RESULT / 'unaided_colour_c16_q4_langkey_v1'", "OUT = RESULT / 'unaided_colour_c17_q4_agreement_v1'")
rep("SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c16_smoke'", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c17_smoke'")
rep("SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c16_selftest'", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c17_selftest'")
rep("REH = REPO / 'tests/gpt5_temp/unaided_colour_c16_rehearsal'", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c17_rehearsal'")
rep("METHOD = 'unaided-colour-c16-q4-langkey.v1'", "METHOD = 'unaided-colour-c17-q4-agreement.v1'")
rep("RUN = 'unaided-colour-c16-q4-langkey-v1'", "RUN = 'unaided-colour-c17-q4-agreement-v1'")
rep('SEED = 2026120716', 'SEED = 2026120717')
rep("""COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()""",
    """# 计分池重定义：4 个动词形式（全部实测单 token）。变量名沿用引擎的 COLORS（=池名列表）。
COLORS = ['is', 'are', 'was', 'were']""")
rep("""# 中文色词（与 COLORS 一一对应；实测 Qwen3-4B tokenizer 全部可分词，橙色 2 token）
ZH_COLORS = dict(zip(COLORS, '黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色'.split()))""",
    """# 64 个规则复数名词（head/attractor 共用池；避免不规则复数）
NOUNS = ('owner manager driver engine ticket garden window mirror handle package printer letter cabin door roof chair '
         'table fridge oven lamp clock wallet camera laptop sweater jacket cupboard locker mailbox notebook calendar '
         'curtain blanket pillow towel basket bottle kettle plate spoon fork cup mug tray pan pot bowl jar bag case '
         'folder binder pencil marker eraser ruler gadget sensor cable charger battery motor pump valve filter heater '
         'boiler furnace ladder hammer wrench shovel bucket rope chain wire nail bolt screw').split()
assert len(NOUNS) == len(set(NOUNS)) == 64""")
rep("""# span 级全深度阻断（天花板探针；层定位留给后续 span×层联合扫描）。sham=filler span，同掩码机制。
BLOCK_ARMS = ('direct-zh-block', 'direct-zh-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct-en', 'direct-zh', 'zh-conflict') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（768 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c16-q4-langkey.material.v1'
RAND_TAG = 'colour-c16-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, zh=.30, share=.10, block_drop=.20)""",
    """# span 级全深度阻断（天花板探针）。sham=PP 虚词 span（of the），同掩码机制同位等长。
BLOCK_ARMS = ('attr-pl-blockA', 'attr-pl-blockH', 'attr-pl-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('attr-sg', 'attr-pl', 'head-pl') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（768 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c17-q4-agreement.material.v1'
RAND_TAG = 'colour-c17-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35)
CTX = {0: 'According to the inventory,', 1: 'According to the records from last year,'}""")

# ---------- 3. RULE 整体替换 ----------
a = src.index("RULE=dict(")
b = src.index("E 集记账见 verdict。')") + len("E 集记账见 verdict。')")
new_rule = '''RULE = dict(
    question='(语法系统第一刀：主谓一致吸引子=线索检索检验，模型闭合补全) 经典吸引子效应：The owner of the cabins is——正确动词数由远距主语决定，attractor 复数时 are 错误率上升。竞争假设 H1 线索检索（答位 query 按内容寻址检索名词数特征，阻断 attractor keys 消除吸引错误）vs H2 非检索（局部句法解析，阻断无效）。主判 gap=wrong_rate(attr-pl)−wrong_rate(attr-sg)：gap<0.05→NO-ATTRACTION（E 负结果）；gap≥0.15 且 gap_blockA≤0.05 且 gap_sham≥0.5×gap→AGREEMENT-CUE-RETRIEVAL（E2 线索 E+1，语法特征与属性绑定共用检索算子）；0.05<gap_blockA<0.5×gap→AGREEMENT-PARTIAL-RETRIEVAL（D16）；gap_blockA≥0.5×gap→AGREEMENT-NOT-RETRIEVAL（D16，H1 证伪）；其余→WEAK-ATTRACTION（D16）。硬门 G1 attr-sg≥0.60 否则 NULL-BASELINE-ABSENT；G2 head-pl≥0.60 否则 NULL-HEAD-PL；技术门败→TECH-FAIL。',
    material='64 规则名词（NOUNS 硬编码，head=NOUNS[i]、attractor=NOUNS[(i+7)%64]）。句框 frame0=According to the inventory,（现在时）/frame1=According to the records from last year,（过去时）；prompt={ctx} the {head} of the {attr}（答位=末位下一 token）。计分池 K=4：is/are/was/were（实测单 token；池名沿用引擎 COLORS 变量）。行级 win/wrong：sg-head 组 frame0 win=is wrong=are、frame1 win=was wrong=were；head-pl 组 frame0 win=are wrong=is、frame1 win=were wrong=was。6 臂 × 64 × 2=768 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c17-q4-agreement.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
    layout='6 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192）。阻断=span 级全深度 keys（blockA=attractor det+名词 2 token / blockH=head 名词 1 token / sham=PP 虚词 of the 2 token，同掩码机制同位等长，R-MET-56 家族）。读出方向=各动词形式 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位四动词池化 argmax==win；双投影终点=head 名词位与末位各 36 层 × 4 方向投影全曲线（D25）。',
    arms='6 臂：attr-sg（head sg+attr sg，基线）；attr-pl（head sg+attr pl，主臂）；attr-pl-blockA/blockH/sham（同 attr-pl 布局+对应 span 全深度阻断）；head-pl（head pl+attr sg，方向性泛化）。R-MTH-37：行字段显式（group,head_span,attr_span,pp_span,block_span），臂差异断言（attr-pl vs attr-sg logits 差>0；block 臂 vs attr-pl 全深度投影差>0）；布局同一性：全部 attr-pl 系臂 input_ids 逐位同源。',
    endpoints='行为终点：末位四动词组分 argmax==win（逐行）。双投影终点：head 名词位+末位逐层四方向投影（36 层全曲线）。副报：blockH win_rate 崩塌对照（预期<0.35）；head 名词位 win−wrong 双向边际轨迹（数特征 lens）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 768/768 逐位；每臂首包 repeat 前向逐位相等；attr-pl vs attr-sg logits 差>0；block/sham vs attr-pl 全深度投影差>0；双投影形状断言 (n,36,4)×2；布局同一性断言。硬门 G1：attr-sg win_rate≥0.60 否则 NULL-BASELINE-ABSENT。硬门 G2：head-pl win_rate≥0.60 否则 NULL-HEAD-PL。',
    main='wrong_rate(arm)=P(argmax==wrong)。gap=wrong(attr-pl)−wrong(attr-sg)；gap_blockA=wrong(blockA)−wrong(attr-sg)；gap_sham=wrong(sham)−wrong(attr-sg)。分支见 question（0.05/0.15/0.5×gap 三判据）。副报：blockH 崩塌、win−wrong 边际轨迹。sham 与 attractor span 语法角色不同（虚词 vs 实词）如实登记（预注册 §6）。',
    verdict='1 技术门未过→TECH-FAIL。2 G1 败→NULL-BASELINE-ABSENT（E 负结果）。3 G2 败→NULL-HEAD-PL（D16）。4 AGREEMENT-CUE-RETRIEVAL→E2 线索 E+1（语法特征计算与属性绑定共用内容寻址检索算子；语义/语法统一进读取端机制）。5 PARTIAL/NOT-RETRIEVAL/WEAK→D16。6 NO-ATTRACTION→E 负结果记账（吸引效应缺失，复查材料与计分）。判决后不调阈值；修订仅预注册追加 §10。',
    power='64 名词 × 2 帧（n=128/臂）。经典吸引子效应量 0.2–0.4，gap 门 0.15 power>0.99；blockA 残差 MDE≈0.08 报告（D19/D23）。768 行折算 ~115s；CAP=900s。smoke=rehearsal=全部 6 臂。',
    scope='只检验规则复数名词子域、of-PP 句式、Qwen3-4B 单模型；结论不推广到不规则复数、其他句式、不跨模型（D10/D22）。全深度 span 阻断是天花板探针不定位层。计分池含 was/were 而时态由句框诱发，池间竞争如实登记。E 集记账见 verdict。')'''
src = src[:a] + new_rule + src[b:]

# ---------- 4. build_material 整体替换 ----------
a = src.index("def build_material(dest):")
b = src.index("def group_rows(qs):")
new_mat = '''def build_material(dest):
    """Deterministic agreement-attraction material; returns rows."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rows=[]
    for g in GROUPS:
        for ni,head in enumerate(NOUNS):
            attr=NOUNS[(ni+7)%len(NOUNS)]
            for frame in (0,1):
                h_pl=g=='head-pl'
                H=head+('s' if h_pl else '');A=attr+('s' if (not h_pl) else '')
                # win/wrong：sg-head frame0 is/are frame1 was/were；head-pl 反向
                if not h_pl:
                    win='is' if frame==0 else 'was';wrong='are' if frame==0 else 'were'
                else:
                    win='are' if frame==0 else 'were';wrong='is' if frame==0 else 'was'
                prompt=f'{CTX[frame]} the {H} of the {A}'
                ids=enc(tok,prompt)
                h_ids=enc(tok,f' {H}')
                a_ids=enc(tok,f'the {A}')   # det+名词（2 token 断言在下方）
                pp_ids=enc(tok,'of the')    # 虚词（2 token）
                def find(sub):
                    for st in range(len(ids)-len(sub)+1):
                        if ids[st:st+len(sub)]==sub:
                            return st
                    return None
                hs=find(h_ids);as_=find(a_ids);ps=find(pp_ids)
                assert hs is not None and as_ is not None and ps is not None,(g,ni,frame)
                head_span=list(range(hs,hs+len(h_ids)))
                attr_span=list(range(as_,as_+len(a_ids)))
                pp_span=list(range(ps,ps+len(pp_ids)))
                assert len(attr_span)==len(pp_span)==2,(g,ni,frame,len(attr_span),len(pp_span))
                block_span=[]
                if g=='attr-pl-blockA': block_span=list(attr_span)
                elif g=='attr-pl-blockH': block_span=list(head_span)
                elif g=='attr-pl-sham': block_span=list(pp_span)
                assert len(ids)<=WIDTH-2,(g,ni,frame,len(ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{ni}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'n{ni}',noun=H,
                    frame=frame,wrong=wrong,base_winner=win,base_m=2.5,conflict='',
                    prompt=prompt,input_ids=list(ids),
                    noun_span=head_span,teach_span=list(attr_span),block_span=block_span,
                    pp_span=list(pp_span),
                    case_id=cid,n_tok=len(ids)))
    assert len(rows)==len(GROUPS)*len(NOUNS)*2
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：全部 attr-pl 系臂 input_ids 逐位同源
    byk={}
    for r in rows:
        if r['group'].startswith('attr-pl'):
            byk.setdefault((r['family'],r['frame']),{})[r['group']]=r['input_ids']
    for k,d in byk.items():
        assert len({tuple(x) for x in d.values()})==1,('layout mismatch',k)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='\\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\\n')
    return rows


'''
src = src[:a] + new_mat + src[b:]

# ---------- 5. acquire 接线门 ----------
rep("""            if 'base' in got and 'direct-zh' in got:
                lb=got['base']['lg_first'];l4=got['direct-zh']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'base' in got and 'direct-en' in got:
                le=got['direct-en']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.""",
    """            if 'attr-sg' in got and 'attr-pl' in got:
                lb=got['attr-sg']['lg_first'];l4=got['attr-pl']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'attr-sg' in got and 'head-pl' in got:
                le=got['head-pl']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.""")
rep("""                ia={k:i for i,k in enumerate(keys('direct-zh'))}""",
    """                ia={k:i for i,k in enumerate(keys('attr-pl'))}""")
rep("""                    pa=got['direct-zh']['proj'][[a for a,_ in pairs]].astype(np.float32)""",
    """                    pa=got['attr-pl']['proj'][[a for a,_ in pairs]].astype(np.float32)""")

# ---------- 6. analyse 整体替换 ----------
a = src.index("def analyse(work,spec,qs,out=None):")
b = src.index("def selftest():")
new_an = '''def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    th=spec['thresholds']
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    groups=raw['groups'].tolist();cases=raw['case_ids'].tolist()
    row_of={c:i for i,c in enumerate(cases)}
    qs=[q for q in qs if q['case_id'] in row_of]
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    PL=raw['proj_last'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    wrong=np.array([COLORS.index(q['wrong']) for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    def wr_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    def keep_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    wr={a:round(float(wr_ind(a).mean()),4) for a in arms}
    keep={a:round(float(keep_ind(a).mean()),4) for a in arms}
    base_keep=keep.get('attr-sg',float('nan'))
    head_keep=keep.get('head-pl',float('nan'))
    gap=round(wr.get('attr-pl',float('nan'))-wr.get('attr-sg',float('nan')),4)
    gap_blockA=round(wr.get('attr-pl-blockA',float('nan'))-wr.get('attr-sg',float('nan')),4)
    gap_sham=round(wr.get('attr-pl-sham',float('nan'))-wr.get('attr-sg',float('nan')),4)
    blockH_keep=keep.get('attr-pl-blockH',float('nan'))
    # head 名词位 win−wrong 双向边际轨迹（K=4 方向 lens）
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        e=win[G==g];w2=wrong[G==g]
        return (np.take_along_axis(X,e[:,None,None],axis=2)-np.take_along_axis(X,w2[:,None,None],axis=2)).mean(0)
    traj={}
    for arm in arms:
        mn=margin(PR,arm);ml=margin(PL,arm)
        traj[arm]=dict(noun=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}))
    beh={a2:dict(wrong_rate=wr[a2],keep_rate=keep[a2]) for a2 in arms}
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa.get('teach',0.)>0 and fa.get('teach2',0.)>0
        and all(fa.get(a2+'_off',1.0)==0.0 and fa.get(a2+'_in',0.0)>0
            for a2 in WINDOWS if (G==a2).any()))
    th=THRESHOLDS;label='AGREE@6arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif base_keep<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（attr-sg win={base_keep} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='语法先验基线失败：禁继续解读，先修材料/计分')
    elif head_keep<th['base_gate']:
        verdict=dict(verdict=f'NULL-HEAD-PL（head-pl win={head_keep} < {th["base_gate"]}，方向性泛化失败，D16）× {label}',
            next_step='head 数特征决定方向的泛化未成立：复查材料')
    elif gap<th['resid']:
        verdict=dict(verdict=f'NO-ATTRACTION（gap={gap} < {th["resid"]}，吸引效应缺失，E 负结果记账）× {label}',
            next_step='与经典效应矛盾：复查材料难度/计分池；必要时升模型或改句式')
    elif gap>=th['gap'] and gap_blockA<=th['resid'] and gap_sham>=0.5*gap:
        verdict=dict(verdict=f'AGREEMENT-CUE-RETRIEVAL（gap={gap}，blockA 残差={gap_blockA}，sham={gap_sham}，blockH win={blockH_keep}；E2 线索 E+1）× {label}',
            next_step='语法特征计算与属性绑定共用内容寻址检索算子（语义/语法统一进读取端）；升 span×层联合扫描定位层位；E4 跨族复跑')
    elif gap>=th['gap'] and gap_blockA<0.5*gap:
        verdict=dict(verdict=f'AGREEMENT-PARTIAL-RETRIEVAL（gap={gap}，blockA 残差={gap_blockA}∈({th["resid"]},0.5×gap)，D16）× {label}',
            next_step='部分检索介导：升 span×层联合扫描分离残余通路')
    elif gap>=th['gap']:
        verdict=dict(verdict=f'AGREEMENT-NOT-RETRIEVAL（gap={gap} 但 blockA 残差={gap_blockA}≥0.5×gap；H1 证伪，D16）× {label}',
            next_step='吸引错误不经答位检索：转向局部句法解析专项')
    else:
        verdict=dict(verdict=f'WEAK-ATTRACTION（gap={gap} ∈ [{th["resid"]},{th["gap"]})，D16）× {label}',
            next_step='弱吸引：加长 PP 或换嵌入深度复测')
    conclusion=dict(schema='unaided-colour-c17-q4-agreement.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        wrong_rate=J(wr),keep_rate=J(keep),base_keep=J(base_keep),head_keep=J(head_keep),
        gap=J(gap),gap_blockA=J(gap_blockA),gap_sham=J(gap_sham),blockH_keep=J(blockH_keep),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (block/sham full-depth diff vs attr-pl >0); R-MTH-41 family#frame pairing + layout-identity assertion (attr-pl arms input_ids identical); R-MET-55-family baseline hard gates (attr-sg/head-pl >= 0.60); span-level full-depth blocks are ceiling probes (R-MET-56 family).')
    prof=['# C17 主谓一致吸引子（Qwen3-4B，64 名词）剖面','',
        f"attr-sg win={base_keep}（G1≥{th['base_gate']}）head-pl win={head_keep}（G2）",
        f"gap={gap}（门 {th['gap']}）blockA 残差={gap_blockA}（门 {th['resid']}）sham={gap_sham} | blockH win={blockH_keep}（崩塌对照 {th['headcol']}）",
        f"wrong_rate: "+" ".join(f"{k}={v}" for k,v in wr.items()),
        '',f"判决：{verdict['verdict']}",'']
    (out/'c17-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                win=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


'''
src = src[:a] + new_an + src[b:]

# ---------- 7. selftest 整体替换 ----------
a = src.index("def selftest():")
b = src.index("def worker():")
new_st = '''def selftest():
    spec=dict(provisional_spec())
    n_n=16  # 每组 32 行：分辨率 1/32
    # WR=wrong_rate。基线 attr-sg wr 4/32（win 0.875≥0.60）；attr-pl wr 16/32（gap 0.375≥0.15）；
    # retrieval: blockA wr 4/32（残差 0≤0.05）sham wr 14/32（0.3125≥0.1875）→ CUE-RETRIEVAL
    WR_OK=dict(attr_sg=4/32,attr_pl=16/32,head_pl=6/32,
        **{'attr-pl-blockA':4/32,'attr-pl-blockH':14/32,'attr-pl-sham':14/32})
    WR_NR=dict(attr_sg=4/32,attr_pl=16/32,head_pl=6/32,
        **{'attr-pl-blockA':14/32,'attr-pl-blockH':14/32,'attr-pl-sham':14/32})
    WR_NB=dict(attr_sg=24/32,attr_pl=28/32,head_pl=6/32,
        **{'attr-pl-blockA':28/32,'attr-pl-blockH':28/32,'attr-pl-sham':28/32})
    def make():
        rows=[]
        for g in GROUPS:
            for ni in range(n_n):
                for frame in (0,1):
                    h_pl=g=='head-pl'
                    if not h_pl:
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
        FR={'retrieval':WR_OK,'notret':WR_NR,'nullbase':WR_NB}.get(scen,WR_OK)
        WKEY=dict([('attr-sg','attr_sg'),('attr-pl','attr_pl'),('head-pl','head_pl'),
            ('attr-pl-blockA','attr-pl-blockA'),('attr-pl-blockH','attr-pl-blockH'),('attr-pl-sham','attr-pl-sham')])
        for i,q in enumerate(qs2):
            g=q['group'];wi=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=wi
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,wi]=4.2
            fliprow=cnt[g]<=round(FR.get(WKEY[g],0.)*32)
            if fliprow:
                S[i,:]=3.;S[i,di]=4.2
            if g=='attr-sg':
                proj[i,:,:]=0.;proj[i,:,wi]=1.
            elif g=='head-pl':
                proj[i,:,:]=0.;proj[i,:,wi]=1.
            else:
                proj[i,:,:]=0.2;proj[i,24:,wi]=1.
            projl[i,:,:]=0.;projl[i,:,wi]=1.
        famd=dict(teach=1.,teach2=1.)
        for arm in WINDOWS:
            famd[arm+'_off']=0.
            famd[arm+'_in']=0. if (scen=='techfail' and arm=='attr-pl-blockA') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('retrieval','notret','nullbase','techfail')}
    assert got['retrieval'].startswith('AGREEMENT-CUE-RETRIEVAL'),got
    assert got['notret'].startswith('AGREEMENT-NOT-RETRIEVAL'),got
    assert got['nullbase'].startswith('NULL-BASELINE-ABSENT'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0


'''
src = src[:a] + new_st + src[b:]

# ---------- 8. 残留引用 ----------
rep("'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md'",
    "'research/gpt5/docs/COLOUR_C17_Q4_AGREEMENT_PREREG_v1.md','research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md'")
rep("plan=old|dict(title='C16 跨语言重键：翻译=重键不重存属性级检验（中文教学→英文提问）'",
    "plan=old|dict(title='C17 主谓一致吸引子：语法特征=线索检索检验（span 级全深度阻断主判）'")
rep("dataset=old['dataset']|dict(id='unaided-colour-c16-q4-langkey',revision='v1'",
    "dataset=old['dataset']|dict(id='unaided-colour-c17-q4-agreement',revision='v1'")
rep("(REH/'c16-profile.md')","(REH/'c17-profile.md')")
rep("archive_reason='COLOUR_C16_Q4_LANGKEY_PREREG_v1 的预注册执行：阶段四跨语言重键第一刀——同一伪词实体属性经中文教学句编码、英文色词池提问，检验属性值是否跨 surface 键可检索（翻译=重键不重存的属性级检验）。6 臂 × 64 伪词 × 2 帧=768 行；span 级全深度阻断（block/sham）。direct-en 为控制硬门。中心无同口径运行（方法键与关键词查重）。'",
    "archive_reason='COLOUR_C17_Q4_AGREEMENT_PREREG_v1 的预注册执行：语法系统第一刀——主谓一致吸引子（The owner of the cabins is）检验数特征计算是否线索检索介导：阻断 attractor span 使吸引错误消失则 AGREEMENT-CUE-RETRIEVAL（语法与语义属性绑定共用检索算子）。6 臂 × 64 名词 × 2 帧=768 行；计分池=is/are/was/were 四动词形式。中心无同口径运行（方法键与关键词查重）。'")
rep("keep('c16-profile.md','derived')","keep('c17-profile.md','derived')")
rep("('conclusion.json','technical.json','c16-profile.md','scan-raw.npz','case_results.jsonl')",
    "('conclusion.json','technical.json','c17-profile.md','scan-raw.npz','case_results.jsonl')")
rep("('conclusion.json','technical.json','c16-profile.md','rehearsal.json')",
    "('conclusion.json','technical.json','c17-profile.md','rehearsal.json')")
rep("operation='C16 跨语言重键技术试跑'","operation='C17 主谓一致吸引子技术试跑'")

open(P, 'w', encoding='utf-8', newline='\n').write(src)
print('patched OK')
