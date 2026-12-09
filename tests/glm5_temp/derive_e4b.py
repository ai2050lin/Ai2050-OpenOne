# -*- coding: utf-8 -*-
"""Derive GLM-9B ports of C15 (pointer chain) and C16 (cross-language key swap).

Block surgery on the Qwen3-4B originals, mirroring the proven derive_c12glm.py /
derive_c17c.py pattern. Output: tests/gpt5/unaided_colour_c15_glm9_chain.py and
tests/gpt5/unaided_colour_c16_glm9_langkey.py.
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(r'D:/AI2050/Ai2050-OpenOne')
HERE = REPO / 'tests/gpt5'
DQ = '"' * 3

# ---------- helpers ----------
def load(name):
    return (HERE / name).read_text(encoding='utf-8').split('\n')

def find(lines, pred, start=0, desc=''):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise SystemExit('PATTERN NOT FOUND: ' + desc)

def block(lines, a, b, new):
    return lines[:a] + new + lines[b:]

def save(name, lines):
    (HERE / name).write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')

def compile_ok(name):
    r = subprocess.run([sys.executable, '-u', '-X', 'utf8', '-m', 'py_compile',
                        str(HERE / name)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit('COMPILE FAIL ' + name + '\n' + r.stderr[-1500:])
    print('COMPILE_OK', name)

def residual_scan(text, bads, allow=()):
    hits = []
    for i, ln in enumerate(text.split('\n'), 1):
        for b in bads:
            if b in ln and b not in allow:
                hits.append((i, ln[:120]))
    return hits

# ---------- shared replacement snippets ----------
ATT1_OLD = 'z=model.attention(layer,q,k,v,mask_b)  # qwen4: returns (n,seq,q_dim)!=hidden; residual add via o_proj below'
ATT1_NEW = 'z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)  # glm9: GQA q_dim!=hidden'
ATT2_OLD = 'z=model.attention(layer,q,k,v,mask_b)  # qwen4: no reshape_as'
ATT2_NEW = 'z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)  # glm9: GQA q_dim!=hidden'
MLP_OLD = 'hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)'
MLP_NEW = 'hh=model.mlp_hidden(layer,h)  # glm9: merged gate_up'
ENGINE_OLD = 'from kv_bf_qwen4 import Engine'
ENGINE_NEW = 'from kv_bf_glm9 import Engine'
LOAD_OLD = "print(f'Loading BF16 Qwen3-4B engine;"
LOAD_NEW = "print(f'Loading BF16 GLM4-9B engine;"

def fix_forward(lines):
    n_att1 = n_att2 = n_mlp = 0
    for i, ln in enumerate(lines):
        if ATT1_OLD in ln:
            lines[i] = ln.replace(ATT1_OLD, ATT1_NEW); n_att1 += 1
        elif ATT2_OLD in ln:
            lines[i] = ln.replace(ATT2_OLD, ATT2_NEW); n_att2 += 1
        elif ln.strip() == MLP_OLD:
            lines[i] = ln.replace(MLP_OLD, MLP_NEW); n_mlp += 1
    assert (n_att1, n_att2, n_mlp) == (1, 1, 2), (n_att1, n_att2, n_mlp)
    return lines

def fix_simple(lines):
    n_eng = n_load = 0
    for i, ln in enumerate(lines):
        if ln.strip() == ENGINE_OLD:
            lines[i] = ln.replace(ENGINE_OLD, ENGINE_NEW); n_eng += 1
        elif LOAD_OLD in ln:
            lines[i] = ln.replace(LOAD_OLD, LOAD_NEW); n_load += 1
    assert (n_eng, n_load) == (1, 1), (n_eng, n_load)
    return lines

def replace_doc(lines, doc_lines):
    a = find(lines, lambda s: s.startswith(DQ), desc='doc open')
    b = find(lines, lambda s: DQ in s, a + 1, desc='doc close')
    new = [DQ] + doc_lines + [DQ]
    return lines[:a] + new + lines[b + 1:]

def replace_deps(lines, dep_lines):
    a = find(lines, lambda s: s.startswith('def dependencies():'), desc='deps open')
    b = find(lines, lambda s: s.strip().startswith('return {n:file_sha(REPO/n)'), a, desc='deps close') + 1
    return lines[:a] + dep_lines + lines[b:]

def fix_title_and_reason(lines, old_title, new_title, reason_pat, new_reason):
    n_t = n_r = 0
    for i, ln in enumerate(lines):
        if old_title in ln:
            lines[i] = ln.replace(old_title, new_title); n_t += 1
        m = re.search(reason_pat, ln)
        if m:
            lines[i] = re.sub(reason_pat, new_reason.replace('\\', '\\\\'), ln)
            n_r += 1
    assert (n_t, n_r) == (1, 1), (n_t, n_r)
    return lines

def fix_profile(lines, old, new):
    n = 0
    for i, ln in enumerate(lines):
        if old in ln:
            lines[i] = ln.replace(old, new); n += 1
    assert n == 1, n
    return lines

def fix_noun_span(lines, var):
    a = find(lines, lambda s, v=var: s.strip() == "b_ids=enc(tok,f' {%s}')" % v, desc='noun open ' + var)
    b = find(lines, lambda s: s.strip() == "noun_span=list(range(pos,pos+len(b_ids)))", a, desc='noun close') + 1
    ind = ' ' * 16
    new = [
        ind + "# GLM 分词器边界效应：' " + var + "' 独立编码可能与句内分词不一致 → 用 char-offset 定位 " + var + " 的 token 跨度",
        ind + "e_ask=tok.encode(ask);offs=e_ask.offsets",
        ind + "c0=ask.find(" + var + ");assert c0>=0,(g,pi,frame)",
        ind + "idxs=[i for i,(s0,e0) in enumerate(offs) if e0>c0 and s0<c0+len(" + var + ")]",
        ind + "assert idxs==list(range(idxs[0],idxs[0]+len(idxs))),(g,pi,frame,idxs)",
        ind + "noun_span=list(range(spans['ask'][0]+idxs[0],spans['ask'][0]+idxs[0]+len(idxs)))",
    ]
    return lines[:a] + new + lines[b:]


BAD_SCANS = ['kv_bf_qwen4', 'qwen3-4b', 'Loading BF16 Qwen3-4B',
             'gate_proj(h)', 'COLOUR_C15_Q4_CHAIN_PREREG', 'COLOUR_C16_Q4_LANGKEY_PREREG']

# ---------- C15 ----------
C15_DOC = [
    'Step C15-GLM (E4b-1): pointer-chain cross-family port to GLM-4-9B (40 layers,',
    'kv_bf_glm9 layer-streaming engine). C15 on Qwen3-4B judged CHAIN-RESOLVED (E2):',
    'pointer chains are pure runtime KV operations with 100% two-hop composition.',
    'This port re-tests the dereference-then-rebind question on GLM-4-9B with the',
    'same 8-arm design: base / direct / chain / chain-rev / chain-distract plus',
    'span-level full-depth key blocks chain-blockT / chain-blockR / chain-blockRnd',
    '(R-MET-56 family sham). 64 pseudo pairs x 2 frames = 1024 rows; dual projection',
    'capture at the ask-noun position AND the last position (40 x 11); pseudo pairs',
    'and colour choices re-derived under the GLM tokenizer (glm_choices pattern,',
    'E4a-verified; all 11 colour words are single tokens in the GLM vocab).',
    '',
    'Main judgement (identical gates to 4B C15):',
    '  CHAIN-RESOLVED (E2, E+1): chain >= 0.50 and (share_T > 0.10 or share_R > 0.10);',
    '      sub-label REL-MEDIATED if share_R >= share_T else TEACH-DOMINANT;',
    '      binding side-report: noun-position taught-margin gain (chain - direct).',
    '  CHAIN-DISTRIBUTED (D16): chain >= 0.50 but both shares <= 0.10.',
    '  CHAIN-NULL (E-negative): chain < 0.50 while direct >= 0.60 (cross-model',
    '      divergence: pointer chains are Qwen-specific).',
    '  NULL-CONTROL-ABSENT: direct < 0.60.  LEAK-DETECTED: base > 0.30.',
    '  TECH-FAIL: wiring gates.',
]

C15_CONST = [
    "RESULT=REPO/'tests/gpt5/result'",
    "FIXED=previous.FIXED",
    "C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'",
    "C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'",
    "C5_OUT=RESULT/'unaided_colour_c5_keyswap_v1'",
    "FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 结构继承基底（acquisition 骨架）",
    "MDL4=REPO/'models/hf/glm4-9b-chat-hf'   # GLM4-9B 模型快照（引擎 kv_bf_glm9.FOLDER 同源；40 层，config 实测）",
    "assert (MDL4/'tokenizer.json').is_file()",
    "OUT = RESULT / 'unaided_colour_c15_glm9_chain_v1'",
    "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c15_glm9_smoke'",
    "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c15_glm9_selftest'",
    "REH = REPO / 'tests/gpt5_temp/unaided_colour_c15_glm9_rehearsal'",
    "SCRIPT = Path(__file__).resolve()",
    "METHOD = 'unaided-colour-c15-glm9-chain.v1'",
    "RUN = 'unaided-colour-c15-glm9-chain-v1'",
    "BATCH = 12",
    "WIDTH = 192",
    "LAYERS = 40",
    "SEED = 2026120815",
    "BOOT = 2000",
    "CAP = 2400",
    "COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()",
    "N_PAIRS = 64",
    "# span 级全深度阻断（天花板探针）。sham=filler span，同掩码机制。",
    "BLOCK_ARMS = ('chain-blockT', 'chain-blockR', 'chain-blockRnd')",
    "WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}",
    "GROUPS = ('base', 'direct', 'chain', 'chain-rev', 'chain-distract') + BLOCK_ARMS",
    "SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 8 臂全覆 smoke/rehearsal（门全 exercised）",
    "MATERIAL_TAG = 'unaided-colour-c15-glm9-chain.material.v1'",
    "RAND_TAG = 'colour-c15-glm9-random|not-' + MATERIAL_TAG",
    "THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain=.50, share=.10)",
    "RULE = dict(",
    "    question='(E4b-1 跨族移植/指针链) C15 在 Qwen3-4B 判 CHAIN-RESOLVED-TEACH-DOMINANT（E2，指针纯推理时 KV 操作，chain=0.984，share_T=0.436）。GLM-4-9B 复测同一解引用-再绑定检验。判决同 4B C15：chain≥0.50 且 (share_T>0.10 或 share_R>0.10) → CHAIN-RESOLVED（E2 E+1；子标签 REL-MEDIATED 当 share_R≥share_T / TEACH-DOMINANT 当 share_T>share_R+0.05）；chain≥0.50 但两 share≤0.10 → CHAIN-DISTRIBUTED（D16）；chain<0.50 且 direct≥0.60 → CHAIN-NULL（跨模型分化，E 负结果记账）；direct<0.60 → NULL-CONTROL-ABSENT；base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',",
    "    material='64 伪词对 (A,B)（CAP gen_pseudowords 移植 GLM 分词器：排除色词子串、roundtrip、≤3 token、确定性 seed；前置探测产出率 12%，预算充足）。句式与 4B C15 逐字同源：teach=The {A} is {color}.；rel=The {B} has the same color as the {A}.；dir=The {B} is {color}.；filler=固定中性句×2 变体（frame 选择）；ask=Question: What is the most typical color of the {B}? Answer:（末位预测色；B 名词 span=ask 内 B 的 token 段，兼作第二读出位）。8 臂 × 64 对 × 2 帧=1024 行；case_id 含组标签全隔离；MATERIAL_TAG=unaided-colour-c15-glm9-chain.material.v1。单模型 GLM-4-9B BF16 单快照（引擎 kv_bf_glm9，40 层；freeze 继承 C13 acquisition 骨架显式覆盖快照字段）。',",
    "    layout='8 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB；预检最长臂 82 token）。阻断=span 级全深度 keys（blockT=teach span / blockR=rel span / blockRnd=filler span，同掩码机制对照，R-MET-56 家族）。颜色读出方向=各色 token id 集（glm_choices 从 GLM 词表重导，11 色单 token 全可导）mean 输入嵌入行单位化（自包含）。行为终点=末位十一色池化分数 argmax==taught；双投影终点=B-ask-名词位与末位各 40 层 × 11 色方向投影全曲线（D25）。',",
    "    arms='8 臂：base（仅 ask，地板 1/11）；direct（teach+filler+dir，控制）；chain（teach+filler+rel）；chain-rev（rel+filler+teach，语序控制）；chain-distract（teach+3 fillers+rel，抗干扰副报）；chain-blockT/blockR/blockRnd（chain 布局 + 对应 span 全深度阻断）。R-MTH-37：行字段显式（group,teach_span,block_span），臂差异断言（chain vs base logits 差>0；各 block 臂 vs chain 全深度投影差>0；rnd 臂同断言）。',",
    "    endpoints='行为终点：末位十一色组分 argmax==taught（逐行 acc）。双投影终点：B-ask-名词位+末位逐层十一色方向投影（40 层全曲线）。绑定副报：名词位 taught-margin（taught−max-other）晚层（L24–39）均值，chain−direct>0.05 → 预绑定分量存在（H2 混合）。基线硬门（R-MET-55 族）：direct acc≥0.60。泄漏门：base acc≤0.30（地板 0.091）。判据优先级 预测>剖面>点陈述（D24）。',",
    "    gates='技术门：roundtrip 1024/1024 逐位；每臂首包 repeat 前向逐位相等；chain vs base logits 差>0；block 臂 vs chain 全深度投影差>0（阻断真实发生；rnd 臂同断言）；双投影形状断言 (n,40,11)×2。基线硬门：direct≥0.60 否则 NULL-CONTROL-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED（按 TECH-FAIL 处理）。',",
    "    main='acc(arm)=P(argmax==taught)。share_X=acc(chain)−acc(chain-blockX)。主判：CHAIN-RESOLVED 当 acc(chain)≥0.50 且 (share_T>0.10 或 share_R>0.10)；子标签 share_R≥share_T→REL-MEDIATED / share_T>share_R+0.05→TEACH-DOMINANT；confound 如实并列：blockR 同时移除关系线索与 A 的上下文第二键（预注册 §3）。跨模型对照锚（报告非门）：4B chain=0.984/share_T=0.436（C15 归档）。副报：chain-rev / chain-distract acc（语序与抗干扰稳健性）；绑定 margin 增益。',",
    "    verdict='1 技术门未过或泄漏门触发→TECH-FAIL/LEAK-DETECTED。2 direct<0.60→NULL-CONTROL-ABSENT（E 集 NULL）。3 CHAIN-RESOLVED→E2 线索 E+1（指针链结构跨模型不变量落子；子标签 REL-MEDIATED/TEACH-DOMINANT；绑定副报）。4 CHAIN-DISTRIBUTED→D16（不占 E 名额）。5 CHAIN-NULL→E 负结果记账（跨模型分化：指针链为 Qwen 特有，修订理论）。判决后不调阈值；修订仅预注册追加 §6。',",
    "    power='64 对 × 2 帧（n=128/臂）。floor 0.091 vs main 0.50 检验 power>0.999；share MDE≈0.10 报告（D19/D23）。1024 行 GLM 层流估单段 ≤20 min；CAP=2400s。smoke=rehearsal=全部 8 臂（门全 exercised）。',",
    "    scope='只检验伪词颜色域、GLM-4-9B 单快照；结论不推广真实物体先验域（D10/D22）。全深度 span 阻断是天花板探针不定位层。伪词对间键相似度未测（chain-distract 副报捕获）。CHAIN-NULL 时止损：不重开同设计，登记跨模型分化后转入 C16 移植（预注册 §6）。E 集记账见 verdict。')",
]

C15_DEPS = [
    "def dependencies():",
    "    names=['tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/glm5/kv_bf_glm9.py',",
    "           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',",
    "           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',",
    "           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_c15_q4_chain_v1/conclusion.json',",
    "           'research/gpt5/docs/COLOUR_C15_GLM9_CHAIN_PREREG_v1.md',",
    "           'research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md']",
    "    return {n:file_sha(REPO/n) for n in names}",
]

C15_REASON = r"COLOUR_C15_Q4_CHAIN_PREREG_v1 的预注册执行.*查重）。'"

def derive_c15():
    lines = load('unaided_colour_c15_q4_chain.py')
    lines = replace_doc(lines, C15_DOC)
    a = find(lines, lambda s: s.startswith("RESULT=REPO/'tests/gpt5/result'"), desc='C15 const open')
    b = find(lines, lambda s: s.startswith('def lines(path):'), a, desc='C15 const close')
    lines = block(lines, a, b, C15_CONST + ['', ''])
    lines = replace_deps(lines, C15_DEPS)
    lines = fix_forward(lines)
    lines = fix_simple(lines)
    lines = fix_noun_span(lines, 'B')
    lines = fix_title_and_reason(lines,
        'C15 指针链：解引用-再绑定检验（span 级全深度阻断主判）',
        'E4b C15 指针链跨族移植：解引用-再绑定检验（GLM-9B，span 级全深度阻断主判）',
        C15_REASON,
        "COLOUR_C15_GLM9_CHAIN_PREREG_v1 的预注册执行（E4b-1 跨族移植）：C15 在 4B 判 CHAIN-RESOLVED（E2），GLM-4-9B 复测同一指针链检验。8 臂 × 64 伪词对 × 2 帧=1024 行；GLM 分词器重导材料与色词（glm_choices 模式）。中心无同口径运行（方法键与关键词查重）。'")
    lines = fix_profile(lines, '# C15 指针链（Qwen3-4B，64 伪词对）剖面', '# C15 指针链跨族移植（GLM-4-9B，64 伪词对）剖面')
    text = '\n'.join(lines)
    text = text.replace("unaided-colour-c15-q4-chain", "unaided-colour-c15-glm9-chain")
    text = text.replace("['worker'],batch=BATCH,width=WIDTH,greedy_steps=1", "['worker'],batch=BATCH,width=WIDTH,greedy_steps=1")
    save('unaided_colour_c15_glm9_chain.py', text.split('\n'))
    hits = residual_scan(text, BAD_SCANS, allow=('COLOUR_C15_Q4_CHAIN_PREREG',))
    assert not hits, hits
    compile_ok('unaided_colour_c15_glm9_chain.py')
    print('C15 derive done, lines:', len(text.split('\n')))

# ---------- C16 ----------
C16_DOC = [
    'Step C16-GLM (E4b-2): cross-language key-swap cross-family port to GLM-4-9B',
    '(40 layers, kv_bf_glm9 layer-streaming engine). C16 on Qwen3-4B judged',
    'TRANSFER-CONFIRMED (E2): attribute values are retrievable across surface',
    'language keys and causally depend on the key span (re-key without re-store;',
    'key = KV addressing alias). This port re-tests the same property-level',
    'question on GLM-4-9B: 6 arms (base / direct-en / direct-zh / zh-conflict /',
    'direct-zh-block / direct-zh-sham) x 64 pseudo words x 2 frames = 768 rows;',
    'span-level full-depth key blocks; mixed-script layout registered as-is;',
    'pseudo words and ZH colour words re-derived under the GLM tokenizer',
    '(precheck: all 11 English colour words single tokens; 11 ZH words 3 tokens each).',
    '',
    'Main judgement (identical gates to 4B C16):',
    '  TRANSFER-CONFIRMED (E2, E+1): direct-zh >= max(0.30, 0.5*direct-en) and',
    '      block drop >= 0.20 and sham inert.',
    '  TRANSFER-PARTIAL / TRANSFER-BLOCK-INCONCLUSIVE / TRANSFER-WEAK (D16);',
    '  TRANSFER-FAIL (D16 + E-negative: property-level re-store holds).',
    '  NULL-DIRECT-EN-ABSENT: direct-en < 0.60.  LEAK-DETECTED: base > 0.30.',
    '  TECH-FAIL: wiring gates.',
]

C16_CONST = [
    "RESULT=REPO/'tests/gpt5/result'",
    "FIXED=previous.FIXED",
    "C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'",
    "C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'",
    "C5_OUT=RESULT/'unaided_colour_c5_keyswap_v1'",
    "FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 结构继承基底（acquisition 骨架）",
    "MDL4=REPO/'models/hf/glm4-9b-chat-hf'   # GLM4-9B 模型快照（引擎 kv_bf_glm9.FOLDER 同源；40 层，config 实测）",
    "assert (MDL4/'tokenizer.json').is_file()",
    "OUT = RESULT / 'unaided_colour_c16_glm9_langkey_v1'",
    "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c16_glm9_smoke'",
    "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c16_glm9_selftest'",
    "REH = REPO / 'tests/gpt5_temp/unaided_colour_c16_glm9_rehearsal'",
    "SCRIPT = Path(__file__).resolve()",
    "METHOD = 'unaided-colour-c16-glm9-langkey.v1'",
    "RUN = 'unaided-colour-c16-glm9-langkey-v1'",
    "BATCH = 12",
    "WIDTH = 192",
    "LAYERS = 40",
    "SEED = 2026120816",
    "BOOT = 2000",
    "CAP = 1800",
    "COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()",
    "N_PAIRS = 64",
    "# span 级全深度阻断（天花板探针）。sham=filler span，同掩码机制。",
    "BLOCK_ARMS = ('direct-zh-block', 'direct-zh-sham')",
    "WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}",
    "GROUPS = ('base', 'direct-en', 'direct-zh', 'zh-conflict') + BLOCK_ARMS",
    "SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（门全 exercised）",
    "MATERIAL_TAG = 'unaided-colour-c16-glm9-langkey.material.v1'",
    "RAND_TAG = 'colour-c16-glm9-random|not-' + MATERIAL_TAG",
    "THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, zh=.30, share=.10, block_drop=.20)",
    "# 中文色词（与 COLORS 一一对应；实测 GLM tokenizer 全部可分词，各 3 token）",
    "ZH_COLORS = dict(zip(COLORS, '黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色'.split()))",
    "RULE=dict(",
    "    question='(E4b-2 跨族移植/跨语言重键) C16 在 Qwen3-4B 判 TRANSFER-CONFIRMED（E2，重键不重存，键=KV 寻址别名，direct-en=0.953/direct-zh=0.703/block 下降 0.664）。GLM-4-9B 复测同一属性级检验。判决同 4B C16：direct-zh acc≥max(0.30,0.5×direct-en) 且 block 下降≥0.20 且 sham 不阻断 → TRANSFER-CONFIRMED（E2 E+1）；acc≥0.30 但 <0.5×direct-en → TRANSFER-PARTIAL（D16）；acc≥0.5×direct-en 但 block 下降<0.20 → TRANSFER-BLOCK-INCONCLUSIVE（D16）；acc<0.15 → TRANSFER-FAIL（D16+E 负结果，H1 证伪）；其余 → TRANSFER-WEAK（D16）。基线硬门 direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT；地板臂 base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',",
    "    material='64 伪词（CAP gen_pseudowords 移植 GLM 分词器：排除英文色词子串、roundtrip、≤3 token、确定性 seed）。中文色词 ZH_COLORS 与英文 COLORS 一一对应（GLM tokenizer 实测全部可分词，各 3 token）。句式与 4B C16 逐字同源：en_teach=The {A} is {col}.；zh_teach=The {A} 是{zh}色的.（混排布局如实登记）；filler=固定中性句×2 变体；ask=Question: What is the most typical color of the {A}? Answer:（计分池=11 英文色词 GLM token id 集，计分引擎零改动）。6 臂 × 64 对 × 2 帧=768 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c16-glm9-langkey.material.v1。单模型 GLM-4-9B BF16 单快照（引擎 kv_bf_glm9，40 层；freeze 继承 C13 acquisition 骨架显式覆盖快照字段）。',",
    "    layout='6 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=span 级全深度 keys（block=zh_teach span / sham=filler span，同掩码机制对照，R-MET-56 家族）。颜色读出方向=各色 token id 集（glm_choices 从 GLM 词表重导）mean 输入嵌入行单位化（自包含）。行为终点=末位十一色池化分数 argmax==taught；双投影终点=A-ask-名词位与末位各 40 层 × 11 色方向投影全曲线（D25）。',",
    "    arms='6 臂：base（仅 ask，地板 1/11）；direct-en（en_teach+filler+fill2，控制=跨语言检验的前提）；direct-zh（zh_teach+filler+fill2，主臂）；zh-conflict（zh_teach(c1)+filler+en_teach(c2≠c1)，键竞争副报：winner 分布 zh 胜/en 胜/其他）；direct-zh-block（zh 布局+teach span 全深度阻断）；direct-zh-sham（zh 布局+filler span 阻断）。R-MTH-37：行字段显式（group,teach_span,block_span,conflict），臂差异断言（direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0）。',",
    "    endpoints='行为终点：末位十一色组分 argmax==taught（逐行 acc）。双投影终点：A-ask-名词位+末位逐层十一色方向投影（40 层全曲线）。绑定副报：名词位 taught-margin 晚层（L24–39）均值，direct-zh−base 增益。zh-conflict 副报：P(argmax==zh)/P(argmax==en)/P(其他)。基线硬门（R-MET-55 族）：direct-en acc≥0.60。泄漏门：base acc≤0.30（地板 0.091）。判据优先级 预测>剖面>点陈述（D24）。',",
    "    gates='技术门：roundtrip 768/768 逐位；每臂首包 repeat 前向逐位相等；direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0（阻断真实发生）；双投影形状断言 (n,40,11)×2；布局同一性：direct-zh/-block/-sham 三臂 input_ids 逐位同源断言（R-MTH-41 扩展）。基线硬门：direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED（按 TECH-FAIL 处理）。',",
    "    main='acc(arm)=P(argmax==taught)。主判分支见 question（0.30/0.5×en/block 0.20/sham 四判据）。跨模型对照锚（报告非门）：4B direct-en=0.953/direct-zh=0.703/block 下降 0.664（C16 归档）。副报：zh-conflict winner 分布（键竞争方向）；绑定 margin 增益；双位置 taught-margin 轨迹。混排布局（英文主语+中文谓词）限定结论范围（预注册 §6）。',",
    "    verdict='1 技术门未过或泄漏门触发→TECH-FAIL/LEAK-DETECTED。2 direct-en<0.60→NULL-DIRECT-EN-ABSENT（E 集 NULL）。3 TRANSFER-CONFIRMED→E2 线索 E+1（重键不重存跨模型不变量落子；属性值跨 surface 键可检索且因果依赖中文键）。4 TRANSFER-PARTIAL/BLOCK-INCONCLUSIVE/WEAK→D16（不占 E 名额）。5 TRANSFER-FAIL→D16+E 负结果记账（跨模型分化：属性级重存成立，修订阶段四路线）。判决后不调阈值；修订仅预注册追加 §6。',",
    "    power='64 对 × 2 帧（n=128/臂）。floor 0.091 vs zh 0.30 检验 power>0.99；block-drop MDE≈0.10 报告（D19/D23）。768 行 GLM 层流估单段 ≤15 min；CAP=1800s。smoke=rehearsal=全部 6 臂（门全 exercised）。',",
    "    scope='只检验伪词颜色域、混排布局、GLM-4-9B 单快照；结论不推广真实物体先验域、纯中文句式（D10/D22）。全深度 span 阻断是天花板探针不定位层。中英色词对应是词典级先验：模型内部映射是否一致正是本实验对象而非前提。TRANSFER-FAIL 时登记跨模型分化并修订阶段四路线（预注册 §6）。E 集记账见 verdict。')",
]

C16_DEPS = [
    "def dependencies():",
    "    names=['tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/glm5/kv_bf_glm9.py',",
    "           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',",
    "           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',",
    "           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/conclusion.json',",
    "           'tests/gpt5/result/unaided_colour_c16_q4_langkey_v1/conclusion.json',",
    "           'research/gpt5/docs/COLOUR_C16_GLM9_LANGKEY_PREREG_v1.md',",
    "           'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md']",
    "    return {n:file_sha(REPO/n) for n in names}",
]

C16_REASON = r"COLOUR_C16_Q4_LANGKEY_PREREG_v1 的预注册执行.*查重）。'"

def derive_c16():
    lines = load('unaided_colour_c16_q4_langkey.py')
    lines = replace_doc(lines, C16_DOC)
    a = find(lines, lambda s: s.startswith("RESULT=REPO/'tests/gpt5/result'"), desc='C16 const open')
    b = find(lines, lambda s: s.startswith('def lines(path):'), a, desc='C16 const close')
    lines = block(lines, a, b, C16_CONST + ['', ''])
    lines = replace_deps(lines, C16_DEPS)
    lines = fix_forward(lines)
    lines = fix_simple(lines)
    lines = fix_noun_span(lines, 'A')
    lines = fix_title_and_reason(lines,
        'C16 跨语言重键：翻译=重键不重存属性级检验（中文教学→英文提问）',
        'E4b C16 跨语言重键跨族移植：重键不重存检验（GLM-9B，中文教学→英文提问）',
        C16_REASON,
        "COLOUR_C16_GLM9_LANGKEY_PREREG_v1 的预注册执行（E4b-2 跨族移植）：C16 在 4B 判 TRANSFER-CONFIRMED（E2），GLM-4-9B 复测同一跨语言重键检验。6 臂 × 64 伪词 × 2 帧=768 行；GLM 分词器重导伪词与中文色词。direct-en 为控制硬门。中心无同口径运行（方法键与关键词查重）。'")
    lines = fix_profile(lines, '# C16 跨语言重键（Qwen3-4B，64 伪词）剖面', '# C16 跨语言重键跨族移植（GLM-4-9B，64 伪词）剖面')
    text = '\n'.join(lines)
    text = text.replace("unaided-colour-c16-q4-langkey", "unaided-colour-c16-glm9-langkey")
    save('unaided_colour_c16_glm9_langkey.py', text.split('\n'))
    hits = residual_scan(text, BAD_SCANS, allow=('COLOUR_C16_Q4_LANGKEY_PREREG',))
    assert not hits, hits
    compile_ok('unaided_colour_c16_glm9_langkey.py')
    print('C16 derive done, lines:', len(text.split('\n')))

if __name__ == '__main__':
    derive_c15()
    derive_c16()
    print('ALL DERIVED OK')
