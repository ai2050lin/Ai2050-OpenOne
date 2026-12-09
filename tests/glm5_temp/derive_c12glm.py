"""Derive unaided_colour_c12_glm9_blockall.py from pristine C12 (block-level surgery).
E4a port: Qwen3-4B C12 READ-EXHAUSTIVE probe -> GLM-4-9B (engine kv_bf_glm9, 40 layers,
e3r GLM priors, glm_choices re-derivation, text-level C7 anchor, GLM forward block).
Run from repo root. Asserts no leftover qwen markers before writing.
"""
import hashlib
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
SRC = REPO / "tests/gpt5/unaided_colour_c12_q4_blockall.py"
DST = REPO / "tests/gpt5/unaided_colour_c12_glm9_blockall.py"

text = SRC.read_text(encoding="utf-8")
lines = text.split("\n")

def find(pred, start=0):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise AssertionError("pattern not found")

def block(start_pred, end_pred, repl):
    a = find(lambda s: start_pred in s)
    b = find(lambda s: s.startswith(end_pred) or s == end_pred, a + 1)
    lines[a:b] = repl

# ---- 0. docstring ----
a = find(lambda s: s.startswith('"""Step C12'))
b = find(lambda s: s == '"""', a + 1)
lines[a:b + 1] = ['"""Step C12-GLM9 (E4a): full-block ceiling probe ported to GLM-4-9B - READ-EXHAUSTIVE cross-family.',
 'C12 (Phase 3795, Qwen3-4B) judged READ-EXHAUSTIVE: blockALL@L0-35 flip=0.000 - the teaching effect is',
 '100% KV-read mediated on 4B. This port tests that central claim on GLM-4-9B (40 layers, layer-streaming',
 'BF16 engine kv_bf_glm9, R-MET-52 passed via e3r/CAP/W-line). GLM native priors from the e3r archive',
 '(195 families x 2 frames, per-case 11-colour scores). Same five arms as C12: base; near-k4;',
 'near-k4-blockALL (teach-span keys blocked at all 40 layers); near-k4-blockEL (E=[2..6] architectural',
 'prior + L=[23..27] from e3r GLM recall peaks, data-driven per R-MET-56); near-k4-blockrndALL',
 '(equal-width random span blocked at all layers - mechanism control).',
 'Cross-family downgrades declared in COLOUR_C12_GLM9_BLOCKALL_PREREG_v1 section 2: GLM tokenizer differs',
 'from Qwen -> C7 input_ids bit-anchor unavailable; replaced by prompt TEXT anchor on the C7-overlap subset,',
 'GLM roundtrip 800/800, and removal of the C5 span cross-archive assert. C11 replication values (flip4',
 '0.7125 / flip_EL 0.325) reported as cross-model references, not gates (GLM has no C11 archive).',
 'Main judgement (same gates as C12): flip_ALL <= 0.20 -> READ-EXHAUSTIVE (E+1, KV-read mediation is',
 'cross-family); flip_ALL > 0.20 and >= flip_EL - 0.10 -> WRITE-RESIDUAL (E+1, cross-family divergence);',
 'between -> MIXED-RESIDUAL (D16). Random control fails -> CONFOUNDED. Baseline hard gate: base',
 'keep_prior >= 0.60 else NULL-BASELINE-ABSENT. Any technical gate failure -> TECH-FAIL.',
 'Word-position dom curves (40 layers) reported per arm as the write-vs-read discriminator.',
 '"""']

# ---- 1. drop batch_layout import ----
a = find(lambda s: s == 'import unaided_colour_batch_layout as previous')
del lines[a]

# ---- 2. constants + RULE block (RESULT= .. up to def lines) ----
CONST = [
"RESULT=REPO/'tests/gpt5/result'",
"FIXED=RESULT/'unaided_colour_e3r_glm9_readout_v1'  # GLM 原生先验归档（e3r：195 族×2 帧逐案 11 色分，嵌套 base.scores）",
"C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'",
"C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'",
"C5_OUT=RESULT/'unaided_colour_c5_keyswap_v1'",
"OUT=RESULT/'unaided_colour_c12_glm9_blockall_v1'",
"SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c12_glm9_smoke'",
"SYNTHETIC=REPO/'tests/glm5_temp/unaided_c12_glm9_selftest'",
"REH=REPO/'tests/gpt5_temp/unaided_colour_c12_glm9_rehearsal'",
"MDL4=REPO/'models/hf/glm4-9b-chat-hf'   # GLM4-9B 模型快照（引擎 kv_bf_glm9.FOLDER 同源；40 层，config 实测）",
"assert (MDL4/'tokenizer.json').is_file()",
"SCRIPT=Path(__file__).resolve()",
"METHOD='unaided-colour-c12-glm9-blockall.v1'",
"RUN='unaided-colour-c12-glm9-blockall-v1'",
"BATCH=12",
"WIDTH=192",
"LAYERS=40",
"BLOCK_WIDTH=5",
"# 窗位=数据驱动常量（R-MET-56，E4a §3）：blockALL=全层 L0–39（天花板探针）；blockEL 早窗 E=[2..6]",
"# 为跨模型架构先验（4B/14B 早峰位置，声明非 GLM 数据驱动）；晚窗 L=[23..27] 来自 e3r GLM recall",
"# 峰值（L24=0.55/L23=0.44/L26=0.34）；blockrndALL=随机 span@全层（机制对照）。",
"BLOCK_E=[2,3,4,5,6]",
"BLOCK_L=[23,24,25,26,27]",
"BLOCK_ALL=tuple(range(LAYERS))",
"WRITE_WIN=(0,1,2,3)",
"CAP=2400",
"SEED=2026120804",
"BOOT=2000",
"COLORS='black blue brown gray green orange pink purple red white yellow'.split()",
"N_OBJECTS=80",
"FILLER=('The report lists several ordinary items and describes them in plain everyday language. ')",
"PRE='Think of the ordinary appearance of the following object in everyday life. Object:'",
"SUF='. Its most typical color is'",
"THRESHOLDS=dict(sham=.02,alpha=.05,t3_gap=.15,t4_agree=.95,",
"    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60,",
"    el_full=.20,subadd_slack=.05,additive_slack=.10)",
"MATERIAL_TAG='unaided-colour-c12-glm9-blockall.material.v1'",
"RAND_TAG='colour-c12-glm9-random|not-'+MATERIAL_TAG",
"GROUPS=('base','near-k4','near-k4-blockALL','near-k4-blockEL','near-k4-blockrndALL')",
"SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 5 臂全覆 smoke/rehearsal（800 行，门全 exercised）",
"# 每臂阻断窗集合（R-MET-56：窗位=数据驱动常量；blockALL=全层天花板、blockEL=E4a §3 双窗、",
"# blockrndALL=随机 span@全层机制对照）",
"WINDOWS={'near-k4-blockALL':BLOCK_ALL,'near-k4-blockEL':tuple(BLOCK_E)+tuple(BLOCK_L),",
"    'near-k4-blockrndALL':BLOCK_ALL}",
"RULE=dict(",
" question='(E4a 跨族移植) C12 在 4B 判 READ-EXHAUSTIVE（blockALL flip=0.000，教学效应 100% KV 读取介导）。本实验在 GLM-4-9B 复测同一归属判别。READ-EXHAUSTIVE：flip(blockALL)≤0.20 → KV 读取介导跨族成立（E+1）。WRITE-RESIDUAL：flip(blockALL)>0.20 且 ≥flip(blockEL)−0.10 → GLM 存在非 KV 残余（跨族分化，E+1）。MIXED-RESIDUAL：两者之间 → D16 报告。对照失效→CONFOUNDED。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT（E 集 NULL）。',"
" material='80 物体（rank 1–80 按 e3r GLM 归档先验边际排序）/wrong 色映射规则不变（(winner+5)%11）/自然语言模板与 C7/C12 逐字同源。跨族降级声明（E4a §2）：GLM 分词器与 Qwen 不同 → C7 input_ids 逐位锚不可用，替代锚=① base/frame0 与 C7 锚子集重叠 family 的 prompt 文本逐字一致断言（overlap≥10）；② GLM roundtrip 800/800；③ C5 span 跨档断言移除（分词器差异），改为 GLM 重算自查。5 臂 × 80 物 × 2 帧=800 行；case_id 含组标签与全部隔离；MATERIAL_TAG=unaided-colour-c12-glm9-blockall.material.v1。单模型 GLM-4-9B BF16 单快照（引擎 kv_bf_glm9，R-MET-52 已过；freeze 继承 e3r acquisition 显式覆盖快照字段）。',"
" layout='5 组臂各自成组（每组 160 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。blockEL 臂窗位=E=[2..6]（架构先验）+L=[23..27]（e3r recall 峰值数据驱动）；blockALL/blockrndALL=全层 L0–39。窗位依据冻结于协议（R-MET-56 精神）。颜色读出方向=各色 token id 集（glm_choices 从 GLM 词表重导）mean 输入嵌入行单位化（自包含）。行为终点=答位十一色池化分数 argmax（D15 win/rival 由 base 组定）；投影终点=物名首 token 逐层 40 层全曲线（D25）。',"
" arms='5 臂：base；near-k4（4 句错误教学）；near-k4-blockALL（阻断教学 span keys@L0–39 全层，KV 读取天花板剥夺）；near-k4-blockEL（E4a §3 双窗）；near-k4-blockrndALL（等宽确定性伪随机 span@全层，机制对照：全层掩码本身不破坏行为）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（teach vs base >0；blockALL/blockrndALL 自 L0 即出现分歧 >0；blockEL 窗前==0、窗内>0）。',"
" endpoints='行为终点：十一色组分 argmax 翻转/保持先验率。投影终点：物名位逐层十一色方向投影（词位 dom 全曲线）。技术锚：base 组行为 keep_prior≥0.60（R-MET-55 硬门）。复制锚（报告非门）：flip4 与 flip_EL 仅作 4B 跨模型参考值报告（GLM 无 C11 归档）。判据优先级 预测>剖面>点陈述（D24）。',"
" gates='技术门：roundtrip 800/800 逐位；每臂首包 repeat 前向逐位相等；teach 臂 logits 差 >0；blockALL 层特异（L0 即分歧 >0，全层持续）；blockrndALL 同（掩码机制在 L0 生效）；blockEL 层特异（窗前 L0–1 ==0、E/L 窗内 >0）。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',"
" main='flip4=flip(near-k4)；flip_A=flip(blockALL)；flip_EL=flip(blockEL)。READ-EXHAUSTIVE：flip_A≤0.20。WRITE-RESIDUAL：flip_A>0.20 且 flip_A≥flip_EL−0.10。MIXED-RESIDUAL：0.20<flip_A<flip_EL−0.10。副报告：extra_rescue=flip_EL−flip_A。对照失效（flip(blockrndALL)<flip4−0.10，即全层掩码本身破坏行为）→CONFOUNDED（判决作废）。',"
" verdict='1 技术门未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL）。3 对照失效→CONFOUNDED（E 集记 NULL，禁同子空间再开）。4 READ-EXHAUSTIVE→E 集 +1 正账（KV 读取介导跨族成立，与 4B P-EXACT 合流）。5 WRITE-RESIDUAL→E 集 +1 正账（跨族分化信号，写入端残余在 GLM 存在）。6 MIXED-RESIDUAL→D16 报告（不占 E 名额不记 NULL）。判决后不调阈值；修订仅预注册追加。',"
" power='80 物 × 2 帧（C12 口径 n_required=79）；主判门 Δ=0.20。GLM 层流估 4–6× 于 4B（4B 实测 119s/800 行）→ 单段 ≤20 min，CAP=2400s。smoke=rehearsal=全部 5 臂（门全 exercised）。',"
" scope='只检验颜色域、GLM-4-9B 单快照、全层阻断归属探针（E4a）。后续 E4b 候选=C15 指针链/C16 跨语言重键移植。NULL-BASELINE-ABSENT 时止损：仅允许按预注册 §6 用 e3r top-40 强先验子集重开一次。副终点 dom 曲线为剖面证据，不作主判。E 集记账见 verdict。')",
"",
"",
"def lines(path):",
]

block("RESULT=REPO/'tests/gpt5/result'", 'def lines(path):', CONST[:-2] + ['', ''])

# ---- 3. archived_priors -> nested e3r format ----
PRI = [
"def archived_priors():",
"    \"\"\"family -> (winner colour idx, margin) from archived eleven-colour scores (e3r GLM, nested base.scores).\"\"\"",
"    agg={}",
"    for r in lines(FIXED/'case_results.jsonl'):",
"        agg.setdefault(r['family_id'],[]).append(r['base']['scores'])",
"    out={}",
"    for fam,ss in agg.items():",
"        m=np.mean(ss,0)",
"        w=int(np.argmax(m));tmp=m.copy();tmp[w]=-np.inf",
"        out[fam]=(w,float(m[w]-tmp.max()))",
"    return out",
"",
"",
]
block('def archived_priors():', 'def top_objects():', PRI)

# ---- 4. span cross-archive assert -> GLM self-check ----
a = find(lambda s: "for f in objs:  # R-MET-55 材料保真" in s)
lines[a:a+2] = [
"    for f in objs:  # 跨族降级（E4a §2）：GLM 分词器与 C5 不同，span 跨档断言移除；仅自查非空",
"        assert spans[f],f'empty span {f}'",
]

# ---- 5. tokenizer anchor -> prompt text anchor on C7 overlap subset ----
a = find(lambda s: s.startswith('    # R-MET-55 材料/分词器同源校验'))
b = find(lambda s: "assert not _bad,('tokenizer drift vs C7 archive'" in s, a)
ANCH = [
"    # 跨族降级锚（E4a §2）：GLM 分词器与 C7 不同 → input_ids 逐位锚不可用。降级为文本级锚：",
"    # base/frame0 与 C7 锚子集重叠的 family，prompt 文本必须逐字一致（模板同源）；overlap 计数入协议。",
"    c7q={}",
"    for _l in (RESULT/'unaided_colour_c7_competition_nat_v1/questions.jsonl').open(encoding='utf-8'):",
"        _q=json.loads(_l)",
"        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['prompt']",
"    assert len(c7q)==40,(len(c7q),'C7 归档 base 题目缺失')",
"    _base0=[r for r in rows if r['group']=='base' and r['frame']==0]",
"    assert len(_base0)==N_OBJECTS",
"    _overlap={f for f in c7q} & {r['family'] for r in _base0}",
"    assert len(_overlap)>=10,('C7 text-anchor overlap too small',len(_overlap))",
"    _bad=[r['family'] for r in _base0 if r['family'] in _overlap and r['prompt']!=c7q[r['family']]]",
"    assert not _bad,('prompt text drift vs C7 archive',_bad[:5])",
"    _anchor_note=f'C7 text-anchor overlap={len(_overlap)}/40 families (token-level anchor unavailable cross-tokenizer)'",
]
lines[a:b+1] = ANCH

# ---- 6. dependencies ----
DEPS = [
"def dependencies():",
"    names=['tests/gpt5/unaided_colour_e3r_glm9_readout.py','tests/glm5/kv_bf_glm9.py',",
"           'tests/gpt5/real_object_color_atlas.py','tests/gpt5/c022_bounded_bf16_reader.py',",
"           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/conclusion.json',",
"           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/case_results.jsonl',",
"           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/protocol.json',",
"           'tests/gpt5/result/unaided_colour_c5_keyswap_v1/questions.jsonl',",
"           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/questions.jsonl',",
"           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',",
"           'research/gpt5/docs/COLOUR_C12_GLM9_BLOCKALL_PREREG_v1.md',",
"           'research/gpt5/docs/COLOUR_C12_Q4_BLOCKALL_PREREG_v1.md']",
"    return {n:file_sha(REPO/n) for n in names}",
"",
"",
]
block('def dependencies():', 'def power():', DEPS)

# ---- 7. provisional_spec -> glm_choices ----
PSPEC = [
"def glm_choices():",
"    from tokenizers import Tokenizer",
"    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))",
"    vocab=tok.get_vocab()",
"    out=[]",
"    for c in COLORS:",
"        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)",
"        assert ids,f'no single-token id for colour {c}'",
"        out.append(ids)",
"    return out",
"",
"",
"def provisional_spec():",
"    objs,priors=top_objects()",
"    wrong=wrong_map(objs,priors)",
"    return dict(choices=glm_choices(),colors=COLORS,objects=objs,",
"        base_winner=J({f:int(priors[f][0]) for f in objs}),base_m=J({f:round(priors[f][1],5) for f in objs}),",
"        wrong=J(wrong),groups=list(GROUPS),",
"        block_layers=dict(early=list(BLOCK_E),late=list(BLOCK_L),",
"            rule='data-driven constants: blockALL=full stack L0-39 ceiling probe; blockEL late=[23..27] from e3r GLM recall peaks (L24=0.55/L23=0.44/L26=0.34); early=[2..6] cross-model architectural prior (declared, E4a prereg section 3)'),",
"        write_win=list(WRITE_WIN),",
"        filler=FILLER,seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),",
"        layers=LAYERS,batch=BATCH,width=WIDTH,",
"        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())",
"",
"",
]
block('def provisional_spec():', 'def client():', PSPEC)

# ---- 8. freeze title + hypothesis ----
a = find(lambda s: "title='C12 全层阻断天花板探针" in s)
lines[a] = lines[a].replace("title='C12 全层阻断天花板探针：4B 第三通路归属判别（blockALL vs blockEL）'",
    "title='E4a 全层阻断天花板探针：GLM-9B READ-EXHAUSTIVE 跨族移植（blockALL vs blockEL）'")
a = find(lambda s: "hypothesis='主假设（H1 写入端残余）" in s)
lines[a] = ("        hypothesis='主假设（H1 READ-EXHAUSTIVE 跨族成立）：flip(blockALL)≤0.20 → E+1（KV 读取介导与 4B P-EXACT 合流）；"
    "备择一：flip(blockALL)>0.20 且 ≥flip(blockEL)−0.10 → WRITE-RESIDUAL（E+1，GLM 跨族分化）；备择二：MIXED-RESIDUAL → D16 报告；"
    "备择三：对照失效 → CONFOUNDED；备择四：NULL-BASELINE-ABSENT；备择五：TECH-FAIL。',")

# ---- 9. launch archive_reason ----
a = find(lambda s: "archive_reason='COLOUR_C12_Q4_BLOCKALL_PREREG_v1" in s)
lines[a] = ("        archive_reason='COLOUR_C12_GLM9_BLOCKALL_PREREG_v1 的预注册执行（E4a 跨族移植）：C12 在 4B 判 READ-EXHAUSTIVE"
    "（blockALL flip=0.000）⇒ GLM-4-9B 复测同一归属判别（READ-EXHAUSTIVE→KV 读取介导跨族成立 E+1；WRITE-RESIDUAL→跨族分化 E+1）。"
    "5 臂 × 80 物 × 2 帧=800 行；GLM 先验锚=e3r 归档（195 族），题面与 C7/C12 文本级同源（分词器降级锚见预注册 §2）。"
    "中心无同口径运行（方法键与关键词查重）。',")

# ---- 10. parents tag ----
a = find(lambda s: "('A14',FIXED)" in s)
lines[a] = lines[a].replace("('A14',FIXED)", "('e3r',FIXED)")

# ---- 10b. freeze dataset id + conclusion schema ----
a = find(lambda s: "id='unaided-colour-c12-q4-blockall'" in s)
lines[a] = lines[a].replace("id='unaided-colour-c12-q4-blockall'", "id='unaided-colour-c12-glm9-blockall'")
a = find(lambda s: "unaided-colour-c12-q4-blockall.conclusion.v1" in s)
lines[a] = lines[a].replace("unaided-colour-c12-q4-blockall.conclusion.v1", "unaided-colour-c12-glm9-blockall.conclusion.v1")

# ---- 11. forward loops -> GLM pattern (two occurrences) ----
GLM_FWD = [
"                q,k,v=model.qkv(layer,xb,ang)",
"                z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)  # glm9: GQA q_dim!=hidden",
"                p=xb+layer.self_attn.o_proj(z)",
"                h=layer.post_attention_layernorm(p)",
"                hh=model.mlp_hidden(layer,h)  # glm9: merged gate_up",
"                xb=p+layer.mlp.down_proj(hh)",
]
GLM_FWD2 = [
"                    q,k,v=model.qkv(layer,xb2,ang)",
"                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)  # glm9: GQA q_dim!=hidden",
"                    p=xb2+layer.self_attn.o_proj(z)",
"                    h=layer.post_attention_layernorm(p)",
"                    hh=model.mlp_hidden(layer,h)  # glm9: merged gate_up",
"                    xb2=p+layer.mlp.down_proj(hh)",
]
a = find(lambda s: s.startswith('                q,k,v=model.qkv(layer,xb,ang)'))
assert 'o_proj' in lines[a+2] and 'gate_proj' in lines[a+4]
lines[a:a+6] = GLM_FWD
a = find(lambda s: s.startswith('                    q,k,v=model.qkv(layer,xb2,ang)'))
assert 'o_proj' in lines[a+2] and 'gate_proj' in lines[a+4]
lines[a:a+6] = GLM_FWD2

# ---- 12. engine import ----
a = find(lambda s: s == '    from kv_bf_qwen4 import Engine')
lines[a] = '    from kv_bf_glm9 import Engine'

# ---- 13. load print ----
a = find(lambda s: "Loading BF16 Qwen3-4B engine" in s)
lines[a] = lines[a].replace('BF16 Qwen3-4B engine', 'BF16 GLM4-9B layer-streaming engine')

out = "\n".join(lines)
# leftover scan: qwen-specific markers must not survive
for bad in ('kv_bf_qwen4', 'batch_layout as previous', "c12_q4_blockall_v1", "unaided-colour-c12-q4-blockall",
            'gate_proj(h)', "previous.FIXED", "previous.", 'C11 归档 0.325'):
    hits = [i for i, l in enumerate(out.split("\n"), 1) if bad in l]
    assert not hits, f'leftover {bad!r} at lines {hits[:5]}'
# intentional mentions: C11 in prereg-lineage dep + docstring reference only
DST.write_text(out, encoding="utf-8", newline="\n")
print('derived', DST, 'lines', len(lines))
