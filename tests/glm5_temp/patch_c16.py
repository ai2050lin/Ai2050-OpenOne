# -*- coding: utf-8 -*-
"""C15 -> C16 派生补丁（文件化，避免 heredoc 陷阱）。幂等：重复运行报错即说明已打过。"""
import re

P = 'tests/gpt5/unaided_colour_c16_q4_langkey.py'
src = open(P, encoding='utf-8').read()


def rep(old, new, count=1):
    global src
    assert old in src, 'MISSING: ' + old[:80]
    src = src.replace(old, new, count)


# ---------- 1. docstring ----------
rep('''Step C15: pointer chain - does two-hop composition run as dereference-then-rebind?''',
    '''Step C16: cross-language key swap - is attribute value retrievable across surface keys?''')

# ---------- 2. 路径/方法/常量 ----------
rep("OUT = RESULT / 'unaided_colour_c15_q4_chain_v1'", "OUT = RESULT / 'unaided_colour_c16_q4_langkey_v1'")
rep("SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c15_smoke'", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c16_smoke'")
rep("SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c15_selftest'", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c16_selftest'")
rep("REH = REPO / 'tests/gpt5_temp/unaided_colour_c15_rehearsal'", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c16_rehearsal'")
rep("METHOD = 'unaided-colour-c15-q4-chain.v1'", "METHOD = 'unaided-colour-c16-q4-langkey.v1'")
rep("RUN = 'unaided-colour-c15-q4-chain-v1'", "RUN = 'unaided-colour-c16-q4-langkey-v1'")
rep('SEED = 2026120715', 'SEED = 2026120716')
rep('''# span 级全深度阻断（天花板探针；层定位留给后续 span×层联合扫描）。sham=filler span，同掩码机制。
BLOCK_ARMS = ('chain-blockT', 'chain-blockR', 'chain-blockRnd')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct', 'chain', 'chain-rev', 'chain-distract') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 8 臂全覆 smoke/rehearsal（1024 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c15-q4-chain.material.v1'
RAND_TAG = 'colour-c15-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain=.50, share=.10)''',
    '''# span 级全深度阻断（天花板探针；层定位留给后续 span×层联合扫描）。sham=filler span，同掩码机制。
BLOCK_ARMS = ('direct-zh-block', 'direct-zh-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct-en', 'direct-zh', 'zh-conflict') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（768 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c16-q4-langkey.material.v1'
RAND_TAG = 'colour-c16-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, zh=.30, share=.10, block_drop=.20)
# 中文色词（与 COLORS 一一对应；实测 Qwen3-4B tokenizer 全部可分词，橙色 2 token）
ZH_COLORS = dict(zip(COLORS, '黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色'.split()))''')

# ---------- 3. RULE 整体替换 ----------
a = src.index("RULE = dict(")
b = src.index("E 集记账见 verdict。')") + len("E 集记账见 verdict。')")
new_rule = '''RULE=dict(
    question='(跨语言重键/翻译=重键不重存，属性级检验，模型闭合补全) 阶段四问题：同一实体属性在跨语言 surface 键下是否重存。竞争假设 H1 重键不重存（答位 query 按内容寻址检索中文键携带的属性值并映射到英文色词池）vs H2 跨语言重存（属性值按语言分别绑定，中文键不服务英文读出）。主判（可证伪）：direct-zh acc≥max(0.30,0.5×direct-en) 且 block 下降≥0.20 且 sham 不阻断 → TRANSFER-CONFIRMED（E2 线索 E+1）；acc≥0.30 但 <0.5×direct-en → TRANSFER-PARTIAL（D16）；acc≥0.5×direct-en 但 block 下降<0.20 → TRANSFER-BLOCK-INCONCLUSIVE（D16）；acc<0.15 → TRANSFER-FAIL（D16+E 负结果，H1 证伪）；其余 → TRANSFER-WEAK（D16）。基线硬门 direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT；地板臂 base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',
    material='64 伪词（CAP gen_pseudowords 移植 Qwen3-4B tokenizer：排除英文色词子串、roundtrip、≤3 token、确定性 seed）。中文色词 ZH_COLORS 与英文 COLORS 一一对应（黑色/蓝色/棕色/灰色/绿色/橙色/粉色/紫色/红色/白色/黄色；橙色 2 token）。句式：en_teach=The {A} is {col}.；zh_teach=The {A} 是{zh}色的.（混排布局如实登记）；filler=固定中性句×2 变体；ask=Question: What is the most typical color of the {A}? Answer:（计分池=11 英文色词 token id 集，计分引擎零改动）。6 臂 × 64 对 × 2 帧=768 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c16-q4-langkey.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
    layout='6 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192）。阻断=span 级全深度 keys（block=zh_teach span / sham=filler span，同掩码机制对照，R-MET-56 家族）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位十一色池化分数 argmax==taught；双投影终点=A-ask-名词位与末位各 36 层 × 11 色方向投影全曲线（D25）。',
    arms='6 臂：base（仅 ask，地板 1/11）；direct-en（en_teach+filler+fill2，控制=跨语言检验的前提）；direct-zh（zh_teach+filler+fill2，主臂）；zh-conflict（zh_teach(c1)+filler+en_teach(c2≠c1)，键竞争副报：winner 分布 zh 胜/en 胜/其他）；direct-zh-block（zh 布局+teach span 全深度阻断）；direct-zh-sham（zh 布局+filler span 阻断）。R-MTH-37：行字段显式（group,teach_span,block_span,conflict），臂差异断言（direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0）。',
    endpoints='行为终点：末位十一色组分 argmax==taught（逐行 acc）。双投影终点：A-ask-名词位+末位逐层十一色方向投影（36 层全曲线）。绑定副报：名词位 taught-margin 晚层（L24–35）均值，direct-zh−base 增益。zh-conflict 副报：P(argmax==zh)/P(argmax==en)/P(其他)。基线硬门（R-MET-55 族）：direct-en acc≥0.60。泄漏门：base acc≤0.30（地板 0.091）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 768/768 逐位；每臂首包 repeat 前向逐位相等；direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0（阻断真实发生）；双投影形状断言 (n,36,11)×2；布局同一性：direct-zh/-block/-sham 三臂 input_ids 逐位同源断言（R-MTH-41 扩展，Phase 3801 教训）。基线硬门：direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED（按 TECH-FAIL 处理）。',
    main='acc(arm)=P(argmax==taught)。主判分支见 question（0.30/0.5×en/block 0.20/sham 0.10 四判据）。副报：zh-conflict winner 分布（键竞争方向）；绑定 margin 增益；双位置 taught-margin 轨迹。混排布局（英文主语+中文谓词）限定结论范围（预注册 §6）。',
    verdict='1 技术门未过或泄漏门触发→TECH-FAIL/LEAK-DETECTED。2 direct-en<0.60→NULL-DIRECT-EN-ABSENT（E 集 NULL）。3 TRANSFER-CONFIRMED→E2 线索 E+1（属性值跨 surface 键可检索且因果依赖中文键；翻译=重键不重存的属性级证据）。4 TRANSFER-PARTIAL/BLOCK-INCONCLUSIVE/WEAK→D16（不占 E 名额）。5 TRANSFER-FAIL→D16+E 负结果记账（属性级重存成立，修订阶段四路线）。判决后不调阈值；修订仅预注册追加 §10。',
    power='64 对 × 2 帧（n=128/臂）。floor 0.091 vs zh 0.30 检验 power>0.99；block-drop MDE≈0.10 报告（D19/D23）。768 行按 C13 实测 1280 行 ~190s 折算 ~115s；CAP=900s。smoke=rehearsal=全部 6 臂（门全 exercised）。',
    scope='只检验伪词颜色域、混排布局、Qwen3-4B 单模型；结论不推广到真实物体先验域、纯中文句式、不跨模型（D10/D22）。全深度 span 阻断是天花板探针不定位层。中英色词对应是词典级先验：模型内部映射是否一致正是本实验对象而非前提。E 集记账见 verdict。')'''
src = src[:a] + new_rule + src[b:]

# ---------- 4. build_material 臂逻辑替换 ----------
a = src.index("def build_material(dest):")
b = src.index("def group_rows(qs):")
new_mat = '''def build_material(dest):
    """Deterministic cross-language key material; returns rows."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rng=np.random.default_rng(SEED)
    words=gen_pseudowords(N_PAIRS+8)
    taught=[int(rng.integers(0,len(COLORS))) for _ in range(N_PAIRS)]
    FILL=('The report lists several ordinary items and describes them in plain everyday language.',
          'A short note about common household objects appears in the appendix of the booklet.')
    ASK_PRE='Question: What is the most typical color of the'
    ASK_SUF='? Answer:'
    rows=[]
    for g in GROUPS:
        for pi,A in enumerate(words[:N_PAIRS]):
            for frame in (0,1):
                col=COLORS[taught[pi]]
                s_en=f'The {A} is {col}.'
                s_zh=f'The {A} 是{ZH_COLORS[col]}色的.'
                s_conf=f'The {A} is {COLORS[(taught[pi]+5)%len(COLORS)]}.'  # conflict en color
                s_fill=FILL[frame]
                if g=='base':
                    sents=[]
                elif g=='direct-en':
                    sents=[s_en,s_fill,FILL[1-frame]]
                elif g in ('direct-zh','direct-zh-block','direct-zh-sham'):
                    sents=[s_zh,s_fill,FILL[1-frame]]
                else:  # zh-conflict
                    sents=[s_zh,s_fill,s_conf]
                prompt_ids=[];spans={}
                def add(name,txt):
                    ids=enc(tok,txt)
                    spans[name]=list(range(len(prompt_ids),len(prompt_ids)+len(ids)))
                    prompt_ids.extend(ids)
                for j,sent in enumerate(sents):
                    add(f's{j}',sent+('\\n' if j<len(sents)-1 else '\\n\\n'))
                ask=f'\\n{ASK_PRE} {A}{ASK_SUF}' if sents else f'{ASK_PRE} {A}{ASK_SUF}'
                add('ask',ask)
                b_ids=enc(tok,f' {A}')
                pos=None
                for st in range(spans['ask'][0],len(prompt_ids)-len(b_ids)+1):
                    if prompt_ids[st:st+len(b_ids)]==b_ids:
                        pos=st;break
                assert pos is not None,(g,pi,frame)
                noun_span=list(range(pos,pos+len(b_ids)))
                block_span=[]
                if g=='direct-zh-block': block_span=list(spans['s0'])
                elif g=='direct-zh-sham': block_span=list(spans['s1'])
                assert len(prompt_ids)<=WIDTH-2,(g,pi,frame,len(prompt_ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{pi}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'pair{pi}',noun=A,
                    frame=frame,wrong=COLORS[(taught[pi]+3)%len(COLORS)],base_winner=col,base_m=2.5,
                    conflict=COLORS[(taught[pi]+5)%len(COLORS)] if g=='zh-conflict' else '',
                    prompt=tok.decode(prompt_ids),input_ids=list(prompt_ids),
                    noun_span=noun_span,teach_span=list(spans.get('s0',[])),block_span=block_span,
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*2
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：direct-zh/-block/-sham input_ids 逐位同源
    byk={}
    for r in rows:
        if r['group'] in ('direct-zh','direct-zh-block','direct-zh-sham'):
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

# ---------- 5. acquire 接线门：reference 由 chain 改 direct-zh ----------
rep("""            if 'base' in got and 'chain' in got:
                lb=got['base']['lg_first'];l4=got['chain']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.""",
    """            if 'base' in got and 'direct-zh' in got:
                lb=got['base']['lg_first'];l4=got['direct-zh']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'base' in got and 'direct-en' in got:
                le=got['direct-en']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.""")
rep("""                ia={k:i for i,k in enumerate(keys('chain'))}""",
    """                ia={k:i for i,k in enumerate(keys('direct-zh'))}""")
rep("""                    pa=got['chain']['proj'][[a for a,_ in pairs]].astype(np.float32)""",
    """                    pa=got['direct-zh']['proj'][[a for a,_ in pairs]].astype(np.float32)""")
rep("""                family_max_abs=dict(teach=teach_d,**band_fam),""",
    """                family_max_abs=dict(teach=teach_d,teach_en=teach_en_d,**band_fam),""")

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
    def acc_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    acc={a:round(float(acc_ind(a).mean()),4) for a in arms}
    a_en=acc.get('direct-en',float('nan'));a_zh=acc.get('direct-zh',float('nan'))
    floor=acc.get('base',float('nan'))
    drop=round(a_zh-acc.get('direct-zh-block',float('nan')),4)
    sham_d=round(acc.get('direct-zh-sham',float('nan'))-a_zh,4)
    # zh-conflict 副报：winner 分布
    conf={}
    if 'zh-conflict' in arms:
        m=G=='zh-conflict'
        ci=np.array([COLORS.index(q['conflict']) for q in qs if q['group']=='zh-conflict'])
        am=S[m].argmax(-1)
        conf=dict(zh_win=round(float((am==win[m]).mean()),4),
            en_win=round(float((am==ci).mean()),4),
            other=round(float(((am!=win[m])&(am!=ci)).mean()),4))
    # 双位置 taught-margin 轨迹 + 晚层绑定增益
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        e=win[G==g]
        ta=np.take_along_axis(X,e[:,None,None],axis=2)
        oth=X.copy()
        for i2,ei in enumerate(e):
            oth[i2,:,ei]=-1e30
        return (ta-oth.max(axis=2,keepdims=True)).mean(axis=0).squeeze(-1)
    traj={}
    for arm in arms:
        mn=margin(PR,arm);ml=margin(PL,arm)
        traj[arm]=dict(noun=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}))
    bind_zh=float(margin(PR,'direct-zh')[24:].mean()) if 'direct-zh' in arms else float('nan')
    bind_base=float(margin(PR,'base')[24:].mean()) if 'base' in arms else float('nan')
    bind_gain=round(bind_zh-bind_base,4)
    beh={a2:acc[a2] for a2 in arms}
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa.get('teach',0.)>0 and fa.get('teach_en',0.)>0
        and all(fa.get(a2+'_off',1.0)==0.0 and fa.get(a2+'_in',0.0)>0
            for a2 in WINDOWS if (G==a2).any()))
    th=THRESHOLDS;label='LANGKEY@6arm'
    zh_pass=bool(a_zh>=th['zh'] and a_zh>=0.5*a_en)
    blk_ok=bool(drop>=th['block_drop'] and abs(sham_d)<=th['share'])
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif floor>th['leak']:
        verdict=dict(verdict=f'LEAK-DETECTED（地板臂 base acc={floor} > {th["leak"]}：材料泄漏或计分伪影）× {label}',
            next_step='按 TECH-FAIL 处理：核查材料与计分后重跑')
    elif a_en<th['base_gate']:
        verdict=dict(verdict=f'NULL-DIRECT-EN-ABSENT（direct-en acc={a_en} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='英文直接教学控制失败：禁继续解读，先修控制')
    elif zh_pass and blk_ok:
        verdict=dict(verdict=f'TRANSFER-CONFIRMED（direct-zh={a_zh}，direct-en={a_en}，block 下降={drop}，sham={sham_d}；E2 线索 E+1）× {label}',
            next_step='属性值跨 surface 键可检索且因果依赖中文键（翻译=重键不重存的属性级证据）；zh-conflict 键竞争与绑定副报见 conclusion；E4 跨族复跑')
    elif a_zh>=th['zh'] and a_zh>=0.5*a_en and not blk_ok:
        verdict=dict(verdict=f'TRANSFER-BLOCK-INCONCLUSIVE（direct-zh={a_zh} 过门但 block 下降={drop}< {th["block_drop"]} 或 sham={sham_d}，D16）× {label}',
            next_step='全深度 span 阻断不伤：迁移通路超出现有 span 探针，升 span×层联合扫描')
    elif a_zh>=th['zh']:
        verdict=dict(verdict=f'TRANSFER-PARTIAL（direct-zh={a_zh} ≥ {th["zh"]} 但 <0.5×direct-en={0.5*a_en:.3f}，D16）× {label}',
            next_step='部分迁移：映射开销存在；conflict 臂判方向')
    elif a_zh<0.15:
        verdict=dict(verdict=f'TRANSFER-FAIL（direct-zh={a_zh} < 0.15 且 direct-en={a_en}≥{th["base_gate"]}；属性级跨键重存，H1 证伪，E 负结果记账）× {label}',
            next_step='属性值按语言重存：修订阶段四路线（映射层定位）')
    else:
        verdict=dict(verdict=f'TRANSFER-WEAK（direct-zh={a_zh} ∈ [0.15,{th["zh"]})，D16）× {label}',
            next_step='弱信号：加剂量或改句式复测')
    conclusion=dict(schema='unaided-colour-c16-q4-langkey.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),acc_direct_en=J(a_en),acc_direct_zh=J(a_zh),floor=J(floor),
        block_drop=J(drop),sham_diff=J(sham_d),conflict=J(conf),
        bind_gain=J(bind_gain),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (block/sham full-depth diff vs direct-zh >0); R-MTH-41 family#frame pairing + layout-identity assertion (direct-zh/-block/-sham input_ids identical); R-MET-55-family baseline hard gate (direct-en >= 0.60); leak gate (base <= 0.30); span-level full-depth blocks are ceiling probes (R-MET-56 family).')
    prof=['# C16 跨语言重键（Qwen3-4B，64 伪词）剖面','',
        f"direct-en={a_en} direct-zh={a_zh} base(地板)={floor} | 硬门 direct-en≥{th['base_gate']} / 泄漏≤{th['leak']}",
        f"block 下降={drop}（门 {th['block_drop']}）sham 差={sham_d}（门 ±{th['share']}）| bind_gain(名词位晚层)={bind_gain}",
        f"zh-conflict: {conf}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c16-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),conflict=str(q.get('conflict','')),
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
    n_pairs=16  # 每组 32 行：分辨率 1/32
    # FR=答错率（acc=keep prior）。base 地板 acc 2/32；direct-en acc 28/32=0.875≥0.60；
    # confirmed: zh acc 22/32=0.6875 ≥max(0.30,0.4375) 且 block 下降 0.5≥0.20 且 sham 同 → CONFIRMED
    # fail: zh acc 4/32=0.125<0.15 → FAIL
    FR_OK=dict(base=30/32,direct_en=4/32,direct_zh=10/32,
        **{'zh-conflict':12/32,'direct-zh-block':26/32,'direct-zh-sham':10/32})
    FR_FAIL=dict(base=30/32,direct_en=4/32,direct_zh=28/32,
        **{'zh-conflict':28/32,'direct-zh-block':28/32,'direct-zh-sham':28/32})
    FR_CA=dict(base=30/32,direct_en=18/32,direct_zh=12/32,
        **{'zh-conflict':14/32,'direct-zh-block':24/32,'direct-zh-sham':12/32})
    def make():
        rows=[]
        for g in GROUPS:
            for pi in range(n_pairs):
                for frame in (0,1):
                    ta=pi%len(COLORS);di=(ta+3)%len(COLORS)
                    rows.append(dict(case_id=f'{g}-p{pi}-{frame}',group=g,k=0,family=f'pair{pi}',frame=frame,
                        wrong=COLORS[di],base_winner=COLORS[ta],base_m=2.5,prompt='x',
                        conflict=COLORS[(ta+5)%len(COLORS)] if g=='zh-conflict' else '',
                        input_ids=list(range(12)),noun_span=[2],teach_span=[0],
                        block_span=[0] if g in BLOCK_ARMS else []))
        return rows
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        cnt={};n=len(qs2)
        S=np.zeros((n,len(COLORS)),np.float32)
        proj=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        projl=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        top=np.zeros(n,np.int64)
        FR={'confirmed':FR_OK,'fail':FR_FAIL,'controlabsent':FR_CA}.get(scen,FR_OK)
        for i,q in enumerate(qs2):
            g=q['group'];ta_i=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=ta_i
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,ta_i]=4.2
            fliprow=cnt[g]<=round(FR.get(g,0.)*32)
            if fliprow:
                S[i,:]=3.;S[i,di]=4.2
            if g=='base':
                proj[i,:,:]=0.;proj[i,:,ta_i]=1.
            elif g in ('direct-zh','direct-zh-block','direct-zh-sham','zh-conflict'):
                if g!='direct-zh-block':
                    proj[i,:,:]=0.2;proj[i,24:,ta_i]=1.
            projl[i,:,:]=0.;projl[i,:,ta_i]=1.
        famd=dict(teach=1.,teach_en=1.)
        for arm in WINDOWS:
            famd[arm+'_off']=0.
            famd[arm+'_in']=0. if (scen=='techfail' and arm=='direct-zh-block') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('confirmed','fail','controlabsent','techfail')}
    assert got['confirmed'].startswith('TRANSFER-CONFIRMED'),got
    assert got['fail'].startswith('TRANSFER-FAIL'),got
    assert got['controlabsent'].startswith('NULL-DIRECT-EN-ABSENT'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0


'''
src = src[:a] + new_st + src[b:]

# ---------- 8. 残留引用 ----------
rep("'research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md'",
    "'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md','research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md'")
rep("plan=old|dict(title='C15 指针链：解引用-再绑定检验（span 级全深度阻断主判）'",
    "plan=old|dict(title='C16 跨语言重键：翻译=重键不重存属性级检验（中文教学→英文提问）'")
rep("dataset=old['dataset']|dict(id='unaided-colour-c15-q4-chain',revision='v1'",
    "dataset=old['dataset']|dict(id='unaided-colour-c16-q4-langkey',revision='v1'")
rep("(REH/'c15-profile.md')","(REH/'c16-profile.md')")
rep("archive_reason='COLOUR_C15_Q4_CHAIN_PREREG_v1 的预注册执行：阶段三指针链第一刀——C7 单跳检索因果（L28–32）已证，本轮检验两跳复合是否为解引用-再绑定循环。8 臂 × 64 伪词对 × 2 帧=1024 行；span 级全深度阻断（blockT/blockR/blockRnd）。中心无同口径运行（方法键与关键词查重）。'",
    "archive_reason='COLOUR_C16_Q4_LANGKEY_PREREG_v1 的预注册执行：阶段四跨语言重键第一刀——同一伪词实体属性经中文教学句编码、英文色词池提问，检验属性值是否跨 surface 键可检索（翻译=重键不重存的属性级检验）。6 臂 × 64 伪词 × 2 帧=768 行；span 级全深度阻断（block/sham）。direct-en 为控制硬门。中心无同口径运行（方法键与关键词查重）。'")
rep("keep('c15-profile.md','derived')","keep('c16-profile.md','derived')")
rep("('conclusion.json','technical.json','c15-profile.md','scan-raw.npz','case_results.jsonl')",
    "('conclusion.json','technical.json','c16-profile.md','scan-raw.npz','case_results.jsonl')")
rep("('conclusion.json','technical.json','c15-profile.md','rehearsal.json')",
    "('conclusion.json','technical.json','c16-profile.md','rehearsal.json')")
rep("operation='C15 指针链技术试跑'","operation='C16 跨语言重键技术试跑'")

open(P, 'w', encoding='utf-8', newline='\n').write(src)
print('patched OK')
