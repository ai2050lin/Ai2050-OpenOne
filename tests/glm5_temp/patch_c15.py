# -*- coding: utf-8 -*-
"""Patch tests/gpt5/unaided_colour_c15_q4_chain.py from the c14 copy. Run once."""
from pathlib import Path

P = Path('tests/gpt5/unaided_colour_c15_q4_chain.py')
s = P.read_text(encoding='utf-8')
n0 = len(s)

# ---------- A. docstring ----------
a = s.index('"""\nStep C14')
b = s.index('import argparse')
DOC = '''"""
Step C15: pointer chain - does two-hop composition run as dereference-then-rebind?
C7 proved single-hop context retrieval is causal (answer position reads teaching
keys, L28-32). Stage-3 question: is multi-hop composition a runtime dereference
loop (H1: answer query reads the relation span, then dereferences to the teach-A
span) or a pre-binding write (H2: the relation sentence writes A's colour into
B's residual representation at B's noun position)?

Design: pseudo-word pairs (A,B); teach A's colour, then either state B's colour
directly (control) or relate B to A. Eight arms x 64 pairs x 2 frames = 1024 rows:
base (ask only, floor 1/11); direct; chain; chain-rev (relation first);
chain-distract (fillers interleaved); chain-blockT / chain-blockR / chain-blockRnd
(full-depth key blocks of teach / relation / filler spans - ceiling probes,
R-MET-56 family sham). Behaviour: last-position 11-colour pooled argmax == taught.
Dual projection capture at the ask-noun position AND the last position (36 x 11).

Main judgement (falsifiable):
  CHAIN-RESOLVED (E2, E+1): chain >= 0.50 and (share_T > 0.10 or share_R > 0.10);
      sub-label REL-MEDIATED if share_R >= share_T else TEACH-DOMINANT;
      binding side-report: noun-position taught-margin gain (chain - direct).
  CHAIN-DISTRIBUTED (D16): chain >= 0.50 but both shares <= 0.10.
  CHAIN-NULL (E-negative): chain < 0.50 while direct >= 0.60 (composition fails).
  NULL-CONTROL-ABSENT: direct < 0.60.  LEAK-DETECTED: base floor arm > 0.30.
  TECH-FAIL: wiring gates. Baseline hard gate per R-MET-55 family; D10/D22 caps.
"""
'''
s = s[:a] + DOC + s[b:]

# ---------- B. constants block ----------
a = s.index("OUT=RESULT/'unaided_colour_c14_q4_dualpos_v1'")
b = s.index('def lines(path):')
CONST = '''FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 结构继承基底（acquisition 骨架）
OUT = RESULT / 'unaided_colour_c15_q4_chain_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c15_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c15_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c15_rehearsal'
METHOD = 'unaided-colour-c15-q4-chain.v1'
RUN = 'unaided-colour-c15-q4-chain-v1'
BATCH = 12
WIDTH = 192
LAYERS = 36
SEED = 2026120715
BOOT = 2000
CAP = 1200
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
N_PAIRS = 64
# span 级全深度阻断（天花板探针；层定位留给后续 span×层联合扫描）。sham=filler span，同掩码机制。
BLOCK_ARMS = ('chain-blockT', 'chain-blockR', 'chain-blockRnd')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct', 'chain', 'chain-rev', 'chain-distract') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 8 臂全覆 smoke/rehearsal（1024 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c15-q4-chain.material.v1'
RAND_TAG = 'colour-c15-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain=.50, share=.10)
RULE = dict(
    question='(指针链/解引用-再绑定检验，模型闭合补全) C7 已证单跳上下文检索的因果通路（答位读教学 keys，L28–32）。阶段三问题：两跳复合是否以「解引用-再绑定」循环实现。竞争假设 H1 运行时解引用（答位先读关系句再解引用第一跳教学句）vs H2 预绑定（关系句把 A 色写入 B 名词位表征）。主判（可证伪）：chain acc≥0.50 且 (share_T>0.10 或 share_R>0.10) → CHAIN-RESOLVED（E2 线索 E+1；子标签 REL-MEDIATED 当 share_R≥share_T / TEACH-DOMINANT 当 share_T>share_R+0.05）；chain≥0.50 但两 share≤0.10 → CHAIN-DISTRIBUTED（D16）；chain<0.50 且 direct≥0.60 → CHAIN-NULL（组合失败，E 负结果记账，理论级信号）。基线硬门 direct≥0.60 否则 NULL-CONTROL-ABSENT；地板臂 base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',
    material='64 伪词对 (A,B)（CAP gen_pseudowords 移植 Qwen3-4B tokenizer：排除色词子串、roundtrip、≤3 token、确定性 seed）+ 每对 taught 色确定性指派。句式：teach=The {A} is {color}.；rel=The {B} has the same color as the {A}.；dir=The {B} is {color}.；filler=固定中性句×2 变体（frame 选择）；ask=Question: What is the most typical color of the {B}? Answer:（末位预测色；B 名词 span=ask 内 B 的 token 段，兼作第二读出位）。8 臂 × 64 对 × 2 帧=1024 行；case_id 含组标签全隔离；MATERIAL_TAG=unaided-colour-c15-q4-chain.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4；freeze 继承 C13 acquisition 骨架显式覆盖快照字段）。',
    layout='8 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192）。阻断=span 级全深度 keys（blockT=teach span / blockR=rel span / blockRnd=filler span，同掩码机制对照，R-MET-56 家族）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位十一色池化分数 argmax==taught；双投影终点=B-ask-名词位与末位各 36 层 × 11 色方向投影全曲线（D25）。',
    arms='8 臂：base（仅 ask，地板 1/11）；direct（teach+filler+dir，控制）；chain（teach+filler+rel）；chain-rev（rel+filler+teach，语序控制）；chain-distract（teach+3 fillers+rel，抗干扰副报）；chain-blockT/blockR/blockRnd（chain 布局 + 对应 span 全深度阻断）。R-MTH-37：行字段显式（group,teach_span,block_span），臂差异断言（chain vs base logits 差>0；各 block 臂 vs chain 全深度投影差>0；rnd 臂同断言）。',
    endpoints='行为终点：末位十一色组分 argmax==taught（逐行 acc）。双投影终点：B-ask-名词位+末位逐层十一色方向投影（36 层全曲线）。绑定副报：名词位 taught-margin（taught−max-other）晚层（L24–35）均值，chain−direct>0.05 → 预绑定分量存在（H2 混合）。基线硬门（R-MET-55 族）：direct acc≥0.60。泄漏门：base acc≤0.30（地板 0.091）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 1024/1024 逐位；每臂首包 repeat 前向逐位相等；chain vs base logits 差>0；block 臂 vs chain 全深度投影差>0（阻断真实发生；rnd 臂同断言）；双投影形状断言 (n,36,11)×2。基线硬门：direct≥0.60 否则 NULL-CONTROL-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED（按 TECH-FAIL 处理）。',
    main='acc(arm)=P(argmax==taught)。share_X=acc(chain)−acc(chain-blockX)。主判：CHAIN-RESOLVED 当 acc(chain)≥0.50 且 (share_T>0.10 或 share_R>0.10)；子标签 share_R≥share_T→REL-MEDIATED / share_T>share_R+0.05→TEACH-DOMINANT；confound 如实并列：blockR 同时移除关系线索与 A 的上下文第二键（预注册 §6）。副报：chain-rev / chain-distract acc（语序与抗干扰稳健性）；绑定 margin 增益。',
    verdict='1 技术门未过或泄漏门触发→TECH-FAIL/LEAK-DETECTED。2 direct<0.60→NULL-CONTROL-ABSENT（E 集 NULL）。3 CHAIN-RESOLVED→E2 线索 E+1（子标签 REL-MEDIATED/TEACH-DOMINANT；绑定副报）。4 CHAIN-DISTRIBUTED→D16（不占 E 名额）。5 CHAIN-NULL→E 负结果记账（修订阶段三路线）。判决后不调阈值；修订仅预注册追加 §7。',
    power='64 对 × 2 帧（n=128/臂）。floor 0.091 vs main 0.50 检验 power>0.999；share MDE≈0.10 报告（D19/D23）。1024 行按 C13 实测 1280 行 ~190s 折算 ~200s；CAP=1200s。smoke=rehearsal=全部 8 臂（门全 exercised）。',
    scope='只检验伪词颜色域、Qwen3-4B 单模型；结论不推广到真实物体先验域、不跨模型（D10/D22）。全深度 span 阻断是天花板探针不定位层。伪词对间键相似度未测：若键碰撞，chain-distract 会放大衰减（CAP 实证抗干扰背书）。E 集记账见 verdict。')

'''
s = s[:a] + CONST + s[b:]

# ---------- C. helpers + build_material ----------
a = s.index('def archived_priors():')
b = s.index('def group_rows(qs):')
HELPERS = '''def enc(tok,s):
    return tok.encode(s).ids


def gen_pseudowords(n,seed=SEED):
    """CAP gen_pseudowords ported to the Qwen3-4B tokenizer (deterministic)."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    onsets='b d f g k l m n p r s t v z br dr gl pl st tr sl fr cl cr fl gr pr sk sm sn sp sw tw bl ch'.split()
    nuclei='a e i o u ai ea oo ou ee ay'.split()
    codas='b d f g k l m n p r s t z nk mp nd rk sh ck sk ft lt nt ng rt ct st th'.split()
    lc=[c.lower() for c in COLORS]
    rng=np.random.default_rng(seed)
    words=[];seen=set();rounds=0
    while len(words)<n:
        rounds+=1
        assert rounds<n*400,'pseudoword space exhausted'
        w=str(rng.choice(onsets))+str(rng.choice(nuclei))+str(rng.choice(codas))
        if w in seen: continue
        seen.add(w)
        if any(cl in w for cl in lc): continue
        e=tok.encode(w)
        if len(e.ids)>3 or tok.decode(e.ids)!=w: continue
        words.append(w)
    return words


def build_material(dest):
    """Deterministic pseudo-pair chain material; returns rows."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rng=np.random.default_rng(SEED)
    words=gen_pseudowords(N_PAIRS*2+8)
    pairs=[(words[2*i],words[2*i+1]) for i in range(N_PAIRS)]
    taught=[int(rng.integers(0,len(COLORS))) for _ in pairs]
    FILL=('The report lists several ordinary items and describes them in plain everyday language.',
          'A short note about common household objects appears in the appendix of the booklet.')
    ASK_PRE='Question: What is the most typical color of the'
    ASK_SUF='? Answer:'
    rows=[]
    for g in GROUPS:
        for pi,(A,B) in enumerate(pairs):
            for frame in (0,1):
                col=COLORS[taught[pi]]
                s_teach=f'The {A} is {col}.'
                s_rel=f'The {B} has the same color as the {A}.'
                s_dir=f'The {B} is {col}.'
                s_fill=FILL[frame]
                if g=='base':
                    sents=[]
                elif g=='direct':
                    sents=[s_teach,s_fill,s_dir]
                elif g=='chain-rev':
                    sents=[s_rel,s_fill,s_teach]
                elif g=='chain-distract':
                    sents=[s_teach,s_fill,FILL[1-frame],s_rel,FILL[frame]]
                else:  # chain 及全部 block 臂同布局
                    sents=[s_teach,s_fill,s_rel]
                prompt_ids=[];spans={}
                def add(name,txt):
                    ids=enc(tok,txt)
                    spans[name]=list(range(len(prompt_ids),len(prompt_ids)+len(ids)))
                    prompt_ids.extend(ids)
                for j,sent in enumerate(sents):
                    add(f's{j}',sent+('\\n' if j<len(sents)-1 else '\\n\\n'))
                ask=f'\\n{ASK_PRE} {B}{ASK_SUF}' if sents else f'{ASK_PRE} {B}{ASK_SUF}'
                add('ask',ask)
                b_ids=enc(tok,f' {B}')
                pos=None
                for st in range(spans['ask'][0],len(prompt_ids)-len(b_ids)+1):
                    if prompt_ids[st:st+len(b_ids)]==b_ids:
                        pos=st;break
                assert pos is not None,(g,pi,frame)
                noun_span=list(range(pos,pos+len(b_ids)))
                block_span=[]
                if g=='chain-blockT': block_span=list(spans['s0'])
                elif g=='chain-blockR': block_span=list(spans['s2'])
                elif g=='chain-blockRnd': block_span=list(spans['s1'])
                assert len(prompt_ids)<=WIDTH-2,(g,pi,frame,len(prompt_ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{pi}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'pair{pi}',noun=B,
                    frame=frame,wrong=COLORS[(taught[pi]+3)%len(COLORS)],base_winner=col,base_m=2.5,
                    prompt=tok.decode(prompt_ids),input_ids=list(prompt_ids),
                    noun_span=noun_span,teach_span=list(spans.get('s0',[])),block_span=block_span,
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*2
    assert len({r['case_id'] for r in rows})==len(rows)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='\\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\\n')
    return rows


'''
s = s[:a] + HELPERS + s[b:]

# ---------- D. dependencies / power / provisional_spec ----------
a = s.index('def dependencies():')
b = s.index('def client():')
DEPS = '''def dependencies():
    names=['tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/glm5/kv_bf_qwen4.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C14_Q4_DUALPOS_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C13_Q4_BANDS_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    return dict(unit='64 pseudo pairs (two frames each)',per_arm=128,
        floor_vs_chain='floor 1/11=0.091 vs main gate 0.50: binomial power>0.999 at n=128',
        mde_note='share MDE ~0.10 reported before entry (D19/D23); no archive anchor for pseudo pairs, replication via direct-control hard gate (R-MET-55 family)')


def provisional_spec():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    vocab=tok.get_vocab()
    choices=[]
    for c in COLORS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)
        assert ids,f'no single-token id for colour {c}'
        choices.append(list(ids))
    return dict(choices=choices,colors=COLORS,objects=[],groups=list(GROUPS),
        block_layers=dict(windows={k:list(v) for k,v in WINDOWS.items()},
            rule='constant full-depth span blocks (R-MET-56 family): blockT/blockR/blockRnd keys blocked at all layers; sham=filler span, identical masking mechanism'),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
        layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())


'''
s = s[:a] + DEPS + s[b:]

# ---------- E. acquire wiring ----------
reps = [
 ("if 'base' in got and 'near-k4' in got:", "if 'base' in got and 'chain' in got:"),
 ("lb=got['base']['lg_first'];l4=got['near-k4']['lg_first']",
  "lb=got['base']['lg_first'];l4=got['chain']['lg_first']"),
 ("if 'near-k4' in got:", "if 'chain' in got:"),
 ("ia={k:i for i,k in enumerate(keys('near-k4'))}", "ia={k:i for i,k in enumerate(keys('chain'))}"),
 ("pa=got['near-k4']['proj'][[a for a,_ in pairs]].astype(np.float32)",
  "pa=got['chain']['proj'][[a for a,_ in pairs]].astype(np.float32)"),
]
for x,y in reps:
    assert x in s, 'MISS-A: '+x[:50]
    s = s.replace(x,y)

OLD_LOOP = """                for name,band in WINDOWS.items():
                    g=name
                    if g in got:
                        # 带臂层特异：窗外逐位相同 ==0；窗内分歧 >0（联合臂两窗同断言）。
                        dl=diff_vs_near(g)
                        wset=set(band)
                        off_layers=[l for l in range(LAYERS) if l not in wset]
                        band_fam[name+'_off']=max(float(dl[l]) for l in off_layers) if off_layers else 0.0
                        band_fam[name+'_in']=max(float(dl[l]) for l in band)"""
NEW_LOOP = """                for name in WINDOWS:
                    if name in got:
                        # span 臂全深度阻断：阻断 vs chain 的逐层投影差必须 >0（阻断真实发生；rnd 臂同断言）。
                        dl=diff_vs_near(name)
                        band_fam[name+'_off']=0.0
                        band_fam[name+'_in']=float(dl.max())"""
assert OLD_LOOP in s, 'MISS: windows loop'
s = s.replace(OLD_LOOP, NEW_LOOP)

# ---------- F. freeze / launch ----------
s = s.replace("assert len(qs)==len(GROUPS)*N_OBJECTS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2",
              "assert len(qs)==len(GROUPS)*N_PAIRS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2")
a = s.index("plan=old|dict(title=")
b = s.index("validate_plan(plan);save(OUT/'protocol.json',plan)")
PLAN = """plan=old|dict(title='C15 指针链：解引用-再绑定检验（span 级全深度阻断主判）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 运行时解引用）：答位经关系句解引用第一跳 → blockT 最伤（share_T>share_R）→ CHAIN-RESOLVED-TEACH-DOMINANT（E2 线索 E+1）；备择一（H2 预绑定）：blockR 最伤且 B 名词位出现 taught-margin 抬升 → CHAIN-RESOLVED-REL-MEDIATED；备择二：两 share≤0.10 → CHAIN-DISTRIBUTED（D16）；备择三：chain<0.50 → CHAIN-NULL（组合失败，E 负结果）；备择四：NULL-CONTROL-ABSENT / LEAK-DETECTED / TECH-FAIL。',
        alternatives='share_R 的混淆（同时移除关系线索与 A 的第二键，预注册 §6 如实并列）；伪词键碰撞（chain-distract 副报捕获）；地板臂泄漏（LEAK-DETECTED）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c15-q4-chain',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    """
s = s[:a] + PLAN + s[b:]

OLD_BANDS = """    fam=st['family_max_abs']
    for bi,band in enumerate(BANDS):
        assert fam[f'blockB{bi}_off']==0.0 and fam[f'blockB{bi}_in']>0,f'band {bi} layer-specificity gate failed'"""
NEW_BANDS = """    fam=st['family_max_abs']
    for arm in WINDOWS:
        assert fam[arm+'_off']==0.0 and fam[arm+'_in']>0,f'{arm} span-block gate failed'"""
assert OLD_BANDS in s, 'MISS: launch bands loop'
s = s.replace(OLD_BANDS, NEW_BANDS)

OLD_REASON = """archive_reason='COLOUR_C14_Q4_DUALPOS_PREREG_v1 的预注册执行：C13 MAP-SUPERADD（D16）+ Phase 3800 离线再分析（名词位/行为双向解耦）⇒ 双读出位并行捕获检验 P1 位置分裂主判，副报 P2 亚带细分 / P3 B0+B5 联合可加性 / P4 B3 定位。15 臂 × 80 物 × 2 帧=2400 行。前 40 物 C7 逐位锚。中心无同口径运行（方法键与关键词查重）。'"""
NEW_REASON = """archive_reason='COLOUR_C15_Q4_CHAIN_PREREG_v1 的预注册执行：阶段三指针链第一刀——C7 单跳检索因果（L28–32）已证，本轮检验两跳复合是否为解引用-再绑定循环。8 臂 × 64 伪词对 × 2 帧=1024 行；span 级全深度阻断（blockT/blockR/blockRnd）。中心无同口径运行（方法键与关键词查重）。'"""
assert OLD_REASON in s, 'MISS: archive reason'
s = s.replace(OLD_REASON, NEW_REASON)

# ---------- G. analyse ----------
a = s.index("    def flip_ind(g):")
END_ANCHOR = "    save(out/'conclusion.json',conclusion)\n    return conclusion"
b = s.index(END_ANCHOR) + len(END_ANCHOR)
ANALYSE = '''    def flip_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    acc={a:round(float(flip_ind(a).mean()),4) for a in arms}
    acc_chain=acc.get('chain',float('nan'));acc_direct=acc.get('direct',float('nan'))
    floor=acc.get('base',float('nan'))
    share_T=round(acc_chain-acc.get('chain-blockT',float('nan')),4)
    share_R=round(acc_chain-acc.get('chain-blockR',float('nan')),4)
    share_Rnd=round(acc_chain-acc.get('chain-blockRnd',float('nan')),4)
    # 双位置 taught-margin（taught − max-other），逐层均值曲线 + 晚层绑定增益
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
    bind_chain=float(margin(PR,'chain')[24:].mean()) if 'chain' in arms else float('nan')
    bind_direct=float(margin(PR,'direct')[24:].mean()) if 'direct' in arms else float('nan')
    bind_gain=round(bind_chain-bind_direct,4)
    beh={a2:acc[a2] for a2 in arms}
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa.get('teach',0.)>0
        and all(fa.get(a2+'_off',1.0)==0.0 and fa.get(a2+'_in',0.0)>0
            for a2 in WINDOWS if (G==a2).any()))
    th=THRESHOLDS;label='CHAIN@8arm'
    binding='预绑定分量存在（H2 混合）' if bind_gain>th['share'] else '名词位无预绑定分量（纯 H1）'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif floor>th['leak']:
        verdict=dict(verdict=f'LEAK-DETECTED（地板臂 base acc={floor} > {th["leak"]}：材料泄漏或计分伪影）× {label}',
            next_step='按 TECH-FAIL 处理：核查材料与计分后重跑')
    elif acc_direct<th['base_gate']:
        verdict=dict(verdict=f'NULL-CONTROL-ABSENT（direct acc={acc_direct} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='直接教学控制失败：禁继续解读，先修控制')
    elif acc_chain>=th['chain'] and (share_T>th['share'] or share_R>th['share']):
        sub='REL-MEDIATED' if share_R>=share_T else 'TEACH-DOMINANT'
        binding='预绑定分量存在（H2 混合）' if bind_gain>th['share'] else '名词位无预绑定分量（纯 H1）'
        verdict=dict(verdict=f'CHAIN-RESOLVED-{sub}（chain={acc_chain}，share_T={share_T}，share_R={share_R}，sham={share_Rnd}；{binding}；E2 线索 E+1）× {label}',
            next_step='解引用-再绑定定位（span×层联合扫描）；blockR 混淆并列报告；E4 跨族复跑')
    elif acc_chain>=th['chain']:
        verdict=dict(verdict=f'CHAIN-DISTRIBUTED（chain={acc_chain} 但两 share≤{th["share"]}，D16）× {label}',
            next_step='全深度 span 阻断均不伤：读取分布超出现有 span 探针，升 span×层联合扫描')
    else:
        verdict=dict(verdict=f'CHAIN-NULL（chain={acc_chain} < {th["chain"]} 且 direct={acc_direct}≥{th["base_gate"]}；两跳复合不成立，E 负结果记账）× {label}',
            next_step='单跳检索已证而链式复合失败：修订阶段三路线（再绑定环节缺失定位）')
    conclusion=dict(schema='unaided-colour-c15-q4-chain.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),acc_chain=J(acc_chain),acc_direct=J(acc_direct),floor=J(floor),
        share_T=J(share_T),share_R=J(share_R),share_Rnd=J(share_Rnd),
        bind_gain=J(bind_gain),binding=J(binding),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (block arms full-depth diff vs chain >0, rnd sham identical); R-MTH-41 family#frame pairing; R-MET-55-family baseline hard gate (direct >= 0.60); leak gate (base <= 0.30); span-level full-depth blocks are ceiling probes (R-MET-56 family).')
    prof=['# C15 指针链（Qwen3-4B，64 伪词对）剖面','',
        f"direct={acc_direct} chain={acc_chain} base(地板)={floor} | 硬门 direct≥{th['base_gate']} / 泄漏≤{th['leak']}",
        f"share_T={share_T} share_R={share_R} share_Rnd(sham)={share_Rnd} | bind_gain(名词位晚层)={bind_gain}",
        f"chain-rev={acc.get('chain-rev')} chain-distract={acc.get('chain-distract')}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c15-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
'''
s = s[:a] + ANALYSE + s[b:]

# ---------- H. selftest ----------
a = s.index('def selftest():')
b = s.index('def worker():')
SELFTEST = '''def selftest():
    spec=dict(provisional_spec())
    n_pairs=16  # 每组 32 行：分辨率 1/32
    FR_RES=dict(base=2/32,direct=28/32,chain=22/32,**{'chain-rev':21/32,'chain-distract':20/32,
        'chain-blockT':8/32,'chain-blockR':18/32,'chain-blockRnd':20/32})
    FR_DIS=dict(base=2/32,direct=28/32,chain=22/32,**{'chain-rev':21/32,'chain-distract':20/32,
        'chain-blockT':20/32,'chain-blockR':20/32,'chain-blockRnd':22/32})
    FR_CA=dict(base=2/32,direct=14/32,chain=20/32,**{'chain-rev':19/32,'chain-distract':18/32,
        'chain-blockT':9/32,'chain-blockR':18/32,'chain-blockRnd':19/32})
    def make():
        rows=[]
        rng=np.random.default_rng(9)
        for g in GROUPS:
            for pi in range(n_pairs):
                for frame in (0,1):
                    ta=pi%len(COLORS);di=(ta+3)%len(COLORS)
                    rows.append(dict(case_id=f'{g}-p{pi}-{frame}',group=g,k=0,family=f'pair{pi}',frame=frame,
                        wrong=COLORS[di],base_winner=COLORS[ta],base_m=2.5,prompt='x',
                        input_ids=list(range(12)),noun_span=[2],teach_span=[0],
                        block_span=[0] if g in BLOCK_ARMS else []))
        return rows,ta
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2,ta=make()
        cnt={};n=len(qs2)
        S=np.zeros((n,len(COLORS)),np.float32)
        proj=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        projl=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        top=np.zeros(n,np.int64)
        FR={'resolved':FR_RES,'distributed':FR_DIS,'controlabsent':FR_CA}[scen]
        for i,q in enumerate(qs2):
            g=q['group'];ta_i=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=ta_i
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,ta_i]=4.2
            fliprow=cnt[g]<=round(FR.get(g,0.)*32)
            if fliprow:
                S[i,:]=3.;S[i,di]=4.2
            # 名词位投影：base 一热（margin+1）；direct 平坦（margin 0）；
            # chain/block 臂 L24 起 taught 抬升（margin 0.8，绑定分量）
            if g=='base':
                proj[i,:,:]=0.;proj[i,:,ta_i]=1.
            elif g=='direct':
                proj[i,:,:]=0.2
            elif g=='chain-rev':
                proj[i,:,:]=0.2
            else:
                proj[i,:,:]=0.2;proj[i,24:,ta_i]=1.
            projl[i,:,:]=0.;projl[i,:,ta_i]=1.
        famd=dict(teach=1.)
        for arm in WINDOWS:
            famd[arm+'_off']=0.
            famd[arm+'_in']=0. if (scen=='techfail' and arm=='chain-blockR') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('resolved','distributed','controlabsent','techfail')}
    assert got['resolved'].startswith('CHAIN-RESOLVED-TEACH-DOMINANT'),got
    assert got['distributed'].startswith('CHAIN-DISTRIBUTED'),got
    assert got['controlabsent'].startswith('NULL-CONTROL-ABSENT'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0


'''
s = s[:a] + SELFTEST + s[b:]

# ---------- I. profile names & operation ----------
for x,y in [("keep('c14-profile.md','derived')","keep('c15-profile.md','derived')"),
            ("('conclusion.json','technical.json','c14-profile.md','scan-raw.npz','case_results.jsonl')",
             "('conclusion.json','technical.json','c15-profile.md','scan-raw.npz','case_results.jsonl')"),
            ("('conclusion.json','technical.json','c14-profile.md','rehearsal.json')",
             "('conclusion.json','technical.json','c15-profile.md','rehearsal.json')"),
            ("(REH/'c14-profile.md')","(REH/'c15-profile.md')"),
            ("operation='C14 双读出位带阻断技术试跑'","operation='C15 指针链技术试跑'")]:
    assert x in s,'MISS-I: '+x[:50]
    s = s.replace(x,y)

P.write_text(s,encoding='utf-8',newline='\n')
print('patched ok; size', n0, '->', len(s))
