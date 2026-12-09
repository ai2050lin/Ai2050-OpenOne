# -*- coding: utf-8 -*-
"""Derive C21 (zh-conflict mechanism) from C16 script. Block-level replacement."""
import re
from pathlib import Path

SRC = Path('tests/gpt5/unaided_colour_c16_glm9_langkey.py')
DST = Path('tests/gpt5/unaided_colour_c21_glm9_zhconflict.py')
t = SRC.read_text(encoding='utf-8')
n_sub = 0


def rep(old, new):
    global t, n_sub
    c = t.count(old)
    assert c == 1, (c, old[:80])
    t = t.replace(old, new)
    n_sub += 1


def rep_line(prefix, new_line):
    global t, n_sub
    lines = t.split('\n')
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    assert len(hits) == 1, (len(hits), prefix[:60])
    lines[hits[0]] = new_line
    t = '\n'.join(lines)
    n_sub += 1


# ---------- 1. docstring ----------
NEW_DOC = '''"""
Step C21-GLM: zh-conflict key-competition mechanism adjudication (GLM-4-9B,
40 layers, kv_bf_glm9 layer-streaming engine). C16 zh-conflict side-report:
Chinese teach (colour A) + English conflict sentence (colour B) + English ask
gives en_win 0.8438 vs zh_win 0.1406; hypothesis "ask surface language biases
the retrieval address" was left unresolved. C21 separates three mechanisms:
H1 query-language addressing (retrieval side), H2 position recency (order),
H3 emission prior (output pool, R-MET-55 white-fallback family).

Design: 7 arms x 64 pseudo words (C16 generator, same seed -> identical words
and taught assignment) x 2 frames = 896 rows:
  base (leak gate) / conflict-ask-en (C16 zh-conflict replication anchor,
  en_win gate >= 0.60) / conflict-ask-zh (flip test) /
  conflict-order-swapped (recency control) /
  conflict-ask-en-block-conf / conflict-ask-en-block-zh (full-depth span key
  blocks) / direct-en-ask-zh (ask-zh cross-language readout baseline >= 0.30).

Scoring: dual pool argmax over 22 columns (11 English single-token colour ids
+ 11 ZH colour whole-word single-token ids; ZH whole-word tokens asserted distinct (isolated-encoding ids[-1], decodes back to the colour word)) so ask-zh
arms can emit Chinese colour words. winner in {zh, en, other, white}.

Main judgement (prereg COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1):
  QUERY-LANGUAGE-ADDRESSING (E2, E+1): ask-zh flips zh_win>=0.50 AND
      block-conf restores zh_win>=0.50 AND noun-position attention mass on the
      zh span rises with ask language (profile corroboration gate).
  POSITION-RECENCY-ADDRESSING (E2, E+1): ask-zh does not flip but
      order-swap flips.
  STORAGE-DOMINANT-EN (E1): neither flips, or block-conf collapses zh_win.
  MIXED-PARTIAL (D16): remaining combinations.
  REPLICATION-FAIL: conflict-ask-en en_win < 0.60 (C16 anchor 0.758-0.844).
  NULL-BASELINE: direct-en-ask-zh acc < 0.30 (ask-zh readout path missing).
  LEAK-DETECTED: base dual-pool acc > 0.30.  TECH-FAIL: wiring gates.
"""'''
t = re.sub(r'^""".*?"""', NEW_DOC, t, count=1, flags=re.S)
n_sub += 1

# ---------- 2. identity lines ----------
rep_line("OUT = RESULT / ", "OUT = RESULT / 'unaided_colour_c21_glm9_zhconflict_v1'")
rep_line("SMOKE = REPO / ", "SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c21_zhconflict_smoke'")
rep_line("SYNTHETIC = REPO / ", "SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c21_glm9_selftest'")
rep_line("REH = REPO / ", "REH = REPO / 'tests/gpt5_temp/unaided_colour_c21_zhconflict_rehearsal'")
rep_line("METHOD = ", "METHOD = 'unaided-colour-c21-glm9-zhconflict.v1'")
rep_line("RUN = ", "RUN = 'unaided-colour-c21-glm9-zhconflict-v1'")
rep_line("CAP = ", "CAP = 2400")
rep_line("MATERIAL_TAG = ", "MATERIAL_TAG = 'unaided-colour-c21-glm9-zhconflict.material.v1'  # generator identical to C16 (same seed); tag distinguishes run")
rep_line("RAND_TAG = ", "RAND_TAG = 'colour-c21-glm9-random|not-' + MATERIAL_TAG")
rep("# span 级全深度阻断（天花板探针）。sham=filler span，同掩码机制。",
    "# span 级全深度阻断（天花板探针）：conflict span / zh teach span，同掩码机制（C21 keys-only）。")

# ---------- 3. arms ----------
rep("""BLOCK_ARMS = ('direct-zh-block', 'direct-zh-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct-en', 'direct-zh', 'zh-conflict') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（门全 exercised）""",
    """BLOCK_ARMS = ('conflict-ask-en-block-conf', 'conflict-ask-en-block-zh')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}  # C21: full depth, keys mode only
GROUPS = ('base', 'conflict-ask-en', 'conflict-ask-zh', 'conflict-order-swapped',
          'conflict-ask-en-block-conf', 'conflict-ask-en-block-zh', 'direct-en-ask-zh')
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 7 臂全覆 smoke/rehearsal（门全 exercised）""")
rep_line("THRESHOLDS = dict(", "THRESHOLDS = dict(en_rep=.60, zh_flip=.50, zh_recover=.50, zh_collapse=.20, baseline=.30, leak=.30)")

# ---------- 4. RULE dict ----------
i = t.index("RULE=dict(")
j = t.index("\n", t.index("    scope=", i))
NEW_RULE = """RULE = dict(
    question='（zh-conflict 机理裁决）C16 副报：zh 教学（色 A）+ en conflict 句（色 B）+ en 提问 → en_win 0.8438 vs zh_win 0.1406，假说「ask surface 语言主导检索地址」未裁决。C21 分离三机理：H1 查询语言寻址（检索侧，ask-zh 应翻转）vs H2 位置近因（句序翻转应翻转）vs H3 发射先验（R-MET-55 white 回退同族）。判决：E2(en_win)<0.60→REPLICATION-FAIL（C16 锚 0.758–0.844）；A7(direct-en-ask-zh 双池 acc)<0.30→NULL-BASELINE（ask-zh 读出通路缺失，翻转检验不可解释，降 D7 两级）；A3 zh_win≥0.50 且 A5(block-conf) zh_win≥0.50 且 noun 位 attention 质量随 ask 语言偏移（att_zh(A3)>att_zh(A2)）→QUERY-LANGUAGE-ADDRESSING（E2 线索 E+1）；A3 不翻转且 A4(order-swapped) zh_win≥0.50→POSITION-RECENCY-ADDRESSING（E2 线索 E+1）；A3 不翻转且（A4 不翻转或 A5 zh_win<0.20 塌缩）→STORAGE-DOMINANT-EN（E1 剖面）；其余→MIXED-PARTIAL（D16）。泄漏门 base 双池 acc≤0.30。',
    material='64 伪词（C16 gen_pseudowords 同 seed=2026120816 逐位复用：词表与 taught 指派与 C16 完全一致，conflict=(taught+5)%11 同式）。句式：zh_teach=The {A} 是{zh}色的.；conflict=en 句 The {A} is {B}.；ask_en=Question: What is the most typical color of the {A}? Answer:；ask_zh={A} 最典型的颜色是什么？答：（混排布局如实登记）。计分池 22 列=11 英文色词单 token + 11 中文色词整词 token（GLM 词表实测互异单 token，孤立编码 ids[-1]），winner=跨池 argmax。7 臂 × 64 对 × 2 帧=896 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c21-glm9-zhconflict.material.v1。单模型 GLM-4-9B BF16 单快照。',
    layout='7 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=span 级全深度 keys（block-conf=conflict span / block-zh=zh teach span，同掩码机制，R-MET-56 家族天花板探针）。副报捕获：noun 位逐层 attention 质量于 zh-span 与 conflict-span（GQA 32/2 repeat 后手写 softmax，单 query 位）；色方向投影（en 池 11 色，同 C16 自包含定义）。',
    arms='7 臂：base（仅 en ask，双池地板）；conflict-ask-en（C16 zh-conflict 逐位复现锚，en_win≥0.60）；conflict-ask-zh（同教学中文提问，翻转检验）；conflict-order-swapped（[conf,fill,zh] 句序+en 提问，近因对照）；conflict-ask-en-block-conf（全深度阻断 conflict span）；conflict-ask-en-block-zh（全深度阻断 zh teach span）；direct-en-ask-zh（仅 en 教学+中文提问，ask-zh 读出基线≥0.30）。R-MTH-37：行字段显式（ask_lang,zh_span,conf_span,block_span,sent_ids），臂差异断言（conflict-ask-en vs base logits 差>0；双阻断臂 vs conflict-ask-en 全深度投影差>0）。',
    endpoints='行为终点：22 列跨池 argmax。winner 分类：zh_win=argmax==taught 色 zh 整词 token；en_win=argmax==conflict 色 en token；white=argmax∈{white,白色 整词 token}；other=其余。acc（双池口径）=winner==taught 色（en 或 zh 池）。attention 剖面：noun 位逐层 zh/(zh+conf) 质量份额。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 896/896 逐位；每臂首包 repeat 前向逐位相等；conflict-ask-en vs base logits 差>0；conflict-ask-zh vs base logits 差>0（zh ask 通路真实）；双阻断臂 vs conflict-ask-en 全深度投影差>0（阻断真实发生，_off=0、_in>0）。复现硬门：conflict-ask-en en_win≥0.60。基线硬门：direct-en-ask-zh 双池 acc≥0.30 否则 NULL-BASELINE。泄漏门：base 双池 acc>0.30 → LEAK-DETECTED。',
    main='主判分支见 question（翻转 0.50/恢复 0.50/塌缩 0.20/复现 0.60/基线 0.30 五判据）。跨轮对照锚（报告非门）：C16 zh-conflict en_win=0.8438/zh_win=0.1406（GLM）与 0.758/0.242（第二轮）；词表与 taught 指派同 seed 逐位一致，conflict-ask-en 可与 C16 逐行配对复核。副报：五 conflict 臂 winner 分布与 white 份额；noun 位 attention 质量份额全臂剖面。',
    verdict='1 技术门未过或泄漏→TECH-FAIL/LEAK-DETECTED。2 E2<0.60→REPLICATION-FAIL（锚漂移，D17 只报 held-out）。3 A7<0.30→NULL-BASELINE（E 集 NULL，剖面照报）。4 QUERY-LANGUAGE-ADDRESSING→E2 线索 E+1。5 POSITION-RECENCY-ADDRESSING→E2 线索 E+1。6 STORAGE-DOMINANT-EN→E1 剖面 E+1。7 MIXED-PARTIAL→D16 不占名额。判决后不调阈值；修订仅预注册追加 §7。',
    power='64 对 × 2 帧（n=128/臂）。winner 份额 MDE≈0.10（D19/D23）；en_win 复现门 0.60 vs 锚 0.8438 power>0.99；zh_win 翻转门 0.50 power>0.90（单侧）。896 行 GLM 层流估单段 ≤20 min；CAP=2400s。smoke=rehearsal=全部 7 臂（门全 exercised）。',
    scope='只检验伪词颜色域、混排布局、GLM-4-9B 单快照；ask_zh 句式为本轮新布局（A7 基线臂先行把关，NULL-BASELINE 时结论限定 ask-en 侧）；结论不推广真实物体先验域（D10/D22）。全深度 span 阻断是天花板探针不定位层。中文色词按整词单 token 计分（GLM 词表实测互异，可直接发射）。order-swapped 同时改变 fill 邻接（句多重集断言隔离）。E 集记账见 verdict。')
"""
t = t[:i] + NEW_RULE + t[j + 1:]
n_sub += 1

# ---------- 5. build_material ----------
i = t.index("def build_material(dest):")
j = t.index("\n\ndef group_rows")
NEW_BM = '''def build_material(dest):
    """Deterministic zh-conflict mechanism material; returns rows (C16 generator, same seed)."""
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
                conf=COLORS[(taught[pi]+5)%len(COLORS)]
                s_zh=f'The {A} 是{ZH_COLORS[col]}色的.'
                s_en=f'The {A} is {col}.'
                s_conf=f'The {A} is {conf}.'
                s_fill=FILL[frame]
                # (name, text)：名字跟内容走（order-swapped 交换位置不换名字）
                if g=='base':
                    sents=[]
                elif g in ('conflict-ask-en','conflict-ask-zh','conflict-ask-en-block-conf','conflict-ask-en-block-zh'):
                    sents=[('zh',s_zh),('fill',s_fill),('conf',s_conf)]
                elif g=='conflict-order-swapped':
                    sents=[('conf',s_conf),('fill',s_fill),('zh',s_zh)]
                elif g=='direct-en-ask-zh':
                    sents=[('en',s_en),('fill',s_fill),('fill2',FILL[1-frame])]
                ask_lang='zh' if g in ('conflict-ask-zh','direct-en-ask-zh') else 'en'
                if ask_lang=='en':
                    ask=(f'\\n{ASK_PRE} {A}{ASK_SUF}' if sents else f'{ASK_PRE} {A}{ASK_SUF}')
                else:
                    body=f'{A} 最典型的颜色是什么？答：'
                    ask=f'\\n{body}' if sents else body
                prompt_ids=[];spans={}
                def add(name,txt):
                    ids=enc(tok,txt)
                    spans[name]=list(range(len(prompt_ids),len(prompt_ids)+len(ids)))
                    prompt_ids.extend(ids)
                for j2,(name,sent) in enumerate(sents):
                    add(name,sent+('\\n' if j2<len(sents)-1 else '\\n\\n'))
                add('ask',ask)
                # GLM 分词器边界效应：用 char-offset 定位 A 的 token 跨度（同 C16）
                e_ask=tok.encode(ask);offs=e_ask.offsets
                c0=ask.find(A);assert c0>=0,(g,pi,frame)
                idxs=[i2 for i2,(s0,e0) in enumerate(offs) if e0>c0 and s0<c0+len(A)]
                assert idxs==list(range(idxs[0],idxs[0]+len(idxs))),(g,pi,frame,idxs)
                noun_span=list(range(spans['ask'][0]+idxs[0],spans['ask'][0]+idxs[0]+len(idxs)))
                block_span=[]
                if g=='conflict-ask-en-block-conf': block_span=list(spans['conf'])
                elif g=='conflict-ask-en-block-zh': block_span=list(spans['zh'])
                assert len(prompt_ids)<=WIDTH-2,(g,pi,frame,len(prompt_ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{pi}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'pair{pi}',noun=A,
                    frame=frame,ask_lang=ask_lang,wrong=COLORS[(taught[pi]+3)%len(COLORS)],
                    base_winner=col,base_m=2.5,
                    conflict=conf if g.startswith('conflict') else '',
                    zh_span=list(spans.get('zh',[])),conf_span=list(spans.get('conf',[])),
                    teach_span=list(spans.get('zh',[])),block_span=block_span,
                    sent_ids=[[int(x) for x in enc(tok,s)] for _,s in sents],
                    prompt=tok.decode(prompt_ids),input_ids=list(prompt_ids),
                    noun_span=noun_span,
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*2
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：三个 ask-en conflict 臂 input_ids 逐位同源
    byk={}
    for r in rows:
        if r['group'] in ('conflict-ask-en','conflict-ask-en-block-conf','conflict-ask-en-block-zh'):
            byk.setdefault((r['family'],r['frame']),{})[r['group']]=r['input_ids']
    for k,d in byk.items():
        assert len({tuple(x) for x in d.values()})==1,('layout mismatch',k)
    # 句多重集断言：三个 conflict 布局臂教学句 token 序多重集相等（order-swapped 仅位置互换）
    idm={}
    for r in rows:
        if r['group'] in ('conflict-ask-en','conflict-order-swapped','conflict-ask-zh'):
            idm.setdefault((r['family'],r['frame']),{})[r['group']]=tuple(sorted(tuple(s) for s in r['sent_ids']))
    for k,d in idm.items():
        assert len(set(d.values()))==1,('sentence multiset mismatch',k)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='\\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\\n')
    return rows'''
t = t[:i] + NEW_BM + t[j:]
n_sub += 1

# ---------- 6. provisional_spec choices + rule text ----------
rep("""    choices=[]
    for c in COLORS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)
        assert ids,f'no single-token id for colour {c}'
        choices.append(list(ids))""",
    """    choices=[]
    for c in COLORS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)
        assert ids,f'no single-token id for colour {c}'
        choices.append(list(ids))
    # C21: 中文色词整词单 token 池（ask-zh 臂发射读出；孤立编码 ids[-1]=整词 token，互异断言）
    zh_first=[]
    for c in COLORS:
        zids=tok.encode(ZH_COLORS[c]).ids
        wid=int(zids[-1])
        assert tok.decode([wid])==ZH_COLORS[c],(c,wid,tok.decode([wid]))
        zh_first.append([wid])
    assert len({i2[0] for i2 in zh_first})==len(COLORS),'ZH colour whole-word tokens not distinct'
    choices=choices+zh_first""")
rep("rule='constant full-depth span blocks (R-MET-56 family): blockT/blockR/blockRnd keys blocked at all layers; sham=filler span, identical masking mechanism'",
    "rule='constant full-depth span blocks (R-MET-56 family): conflict-span / zh-teach-span keys blocked at all layers (C21 keys-only, ceiling probes)'")

# ---------- 7. make_masks ----------
i = t.index("def make_masks(rows,width=WIDTH):")
j = t.index("\n\ndef run_group")
NEW_MM = '''def make_masks(rows,width=WIDTH):
    """Right-aligned layout: noun-first column, causal mask, per-row block key mask, zh/conf span columns."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    valid=np.zeros((len(rows),width),dtype=bool)
    noun_first=np.zeros(len(rows),dtype=np.int64)
    block=np.zeros((len(rows),width),dtype=bool)
    zhcols=np.zeros((len(rows),width),dtype=bool)
    confcols=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        n=len(q['input_ids']);valid[i,width-n:]=True
        noun_first[i]=off[i]+q['noun_span'][0]
        for s in q['block_span']:
            block[i,off[i]+s]=True
        for s in q.get('zh_span',[]):
            zhcols[i,off[i]+s]=True
        for s in q.get('conf_span',[]):
            confcols[i,off[i]+s]=True
    return valid,noun_first,block,zhcols,confcols'''
t = t[:i] + NEW_MM + t[j:]
n_sub += 1

# ---------- 8. run_group ----------
rep("    S_all=[];proj_all=[];last_all=[];top_all=[];cids=[];lg_first=None;rep=None",
    "    S_all=[];proj_all=[];last_all=[];top_all=[];am_z_all=[];am_c_all=[];cids=[];lg_first=None;rep=None")
rep("        valid,nfirst,blockm=make_masks(padded)",
    """        valid,nfirst,blockm,zhc,confc=make_masks(padded)
        zhc_any=bool(zhc[:n].any() or confc[:n].any())
        amz=np.zeros((n,LAYERS),np.float16);amc=np.zeros((n,LAYERS),np.float16)""")
rep("""            # C14 双位置捕获：末位（行为决策位）同行同层投影（P1 主判数据）
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)""",
    """            # C14 双位置捕获：末位（行为决策位）同行同层投影（P1 主判数据）
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            if zhc_any:  # C21 noun 位 attention 质量剖面（GQA repeat 后手写 softmax，单 query 位）
                k_rep=k.repeat_interleave(model.groups,dim=1)
                a_sc=(q[t_.arange(n,device='cuda'),:,nf_t].float().unsqueeze(-2)@k_rep[:n].float().transpose(-1,-2)).squeeze(-2)*(128**-0.5)  # (n,H,1,D)@(n,H,D,W)->(n,H,1,W)
                mb=mask_b[t_.arange(n,device='cuda'),0,nf_t]
                aw=a_sc.masked_fill(~mb[:,None,:],float('-inf')).softmax(-1).sum(1).cpu().numpy().astype(np.float32)
                amz[:,b]=(aw*zhc[:n]).sum(1)
                amc[:,b]=(aw*confc[:n]).sum(1)""")
rep("        S_all.append(S);proj_all.append(projp);last_all.append(projl);top_all.append(lgf.argmax(-1).cpu().numpy())",
    "        S_all.append(S);proj_all.append(projp);last_all.append(projl);top_all.append(lgf.argmax(-1).cpu().numpy())\n        am_z_all.append(amz);am_c_all.append(amc)")
rep("""    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=lg_first,rep=rep)""",
    """    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),am_zh=np.concatenate(am_z_all,0),am_conf=np.concatenate(am_c_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=lg_first,rep=rep)""")

# ---------- 9. acquire: npz + wiring anchors ----------
rep("""            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,top=top,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))""",
    """            am_zh=np.concatenate([got[g]['am_zh'] for g in groups],0)
            am_conf=np.concatenate([got[g]['am_conf'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,top=top,
                am_zh=am_zh,am_conf=am_conf,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))""")
rep("""            if 'base' in got and 'direct-zh' in got:
                lb=got['base']['lg_first'];l4=got['direct-zh']['lg_first']""",
    """            if 'base' in got and 'conflict-ask-en' in got:
                lb=got['base']['lg_first'];l4=got['conflict-ask-en']['lg_first']""")
rep("""            if 'base' in got and 'direct-en' in got:
                le=got['direct-en']['lg_first']""",
    """            if 'base' in got and 'conflict-ask-zh' in got:
                le=got['conflict-ask-zh']['lg_first']""")
rep("            if 'direct-zh' in got:  # C16 接线锚臂（原误留 C15 的 'chain'，R-MTH-39 第三例）",
    "            if 'conflict-ask-en' in got:  # C21 接线锚臂（C16 zh-conflict 复现臂）")
rep("                ia={k:i for i,k in enumerate(keys('direct-zh'))}",
    "                ia={k:i for i,k in enumerate(keys('conflict-ask-en'))}")
rep("                    pa=got['direct-zh']['proj'][[a for a,_ in pairs]].astype(np.float32)",
    "                    pa=got['conflict-ask-en']['proj'][[a for a,_ in pairs]].astype(np.float32)")
rep("                family_max_abs=dict(teach=teach_d,teach_en=teach_en_d,**band_fam),",
    "                family_max_abs=dict(teach=teach_d,teach_zh=teach_en_d,**band_fam),")

# ---------- 10. launch sham literal ----------
rep("st['sham_max_kl']<=THRESHOLDS['sham'],'smoke gate failed'",
    "st['sham_max_kl']<=0.02,'smoke gate failed'")

# ---------- 11. analyse ----------
i = t.index("def analyse(work,spec,qs,out=None):")
j = t.index("\n\ndef selftest():")
NEW_AN = '''def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    groups=raw['groups'].tolist();cases=raw['case_ids'].tolist()
    row_of={c:i for i,c in enumerate(cases)}
    qs=[q for q in qs if q['case_id'] in row_of]
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]   # (n,22): 0-10 en pool, 11-21 zh whole-word pool
    AMZ=raw['am_zh'].astype(np.float32)[order]
    AMC=raw['am_conf'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])  # en idx of zh-taught colour
    conf=np.array([COLORS.index(q['conflict']) if q['conflict'] else -1 for q in qs])
    ZH=win+len(COLORS)   # zh whole-word col of taught colour
    WIDX=COLORS.index('white');WZH=WIDX+len(COLORS)
    K2=2*len(COLORS)
    arms=[a for a in GROUPS if (G==a).any()]
    W=S.argmax(-1)   # winner column over 22 pools
    def zh_frac(g):
        m=(G==g)&(conf>=0)
        return float((W[m]==ZH[m]).mean()) if m.any() else float('nan')
    def en_frac(g):
        m=(G==g)&(conf>=0)
        return float((W[m]==conf[m]).mean()) if m.any() else float('nan')
    def white_frac(g):
        m=G==g
        return float(((W[m]==WIDX)|(W[m]==WZH)).mean()) if m.any() else float('nan')
    # acc（双池口径）：winner==taught 色（en 池或 zh 池）；base 臂即为泄漏地板
    acc={}
    for a in arms:
        m=G==a
        acc[a]=round(float(((W[m]==win[m])|(W[m]==ZH[m])).mean()),4)
    floor=acc.get('base',float('nan'))
    dist={}
    for a in ('conflict-ask-en','conflict-ask-zh','conflict-order-swapped',
              'conflict-ask-en-block-conf','conflict-ask-en-block-zh'):
        if a in arms:
            m=G==a
            other=((W[m]!=ZH[m])&(W[m]!=conf[m])&~((W[m]==WIDX)|(W[m]==WZH)))
            dist[a]=dict(zh_win=round(zh_frac(a),4),en_win=round(en_frac(a),4),
                white=round(white_frac(a),4),other=round(float(other.mean()),4))
    # noun 位 attention 质量份额剖面（逐层 zh/(zh+conf)，全行求和后逐层比值再平均）
    att={}
    for a in arms:
        m=G==a
        z=AMZ[m].sum(0);c=AMC[m].sum(0);tot=z+c
        att[a]=round(float((z[tot>1e-6]/tot[tot>1e-6]).mean()),4) if (tot>1e-6).any() else None
    d2=dist.get('conflict-ask-en',{})
    E2=d2.get('en_win',float('nan'))
    Z3=dist.get('conflict-ask-zh',{}).get('zh_win',float('nan'))
    Z4=dist.get('conflict-order-swapped',{}).get('zh_win',float('nan'))
    Z5=dist.get('conflict-ask-en-block-conf',{}).get('zh_win',float('nan'))
    E6=dist.get('conflict-ask-en-block-zh',{}).get('en_win',float('nan'))
    a7=acc.get('direct-en-ask-zh',float('nan'))
    att_s2=att.get('conflict-ask-en');att_s3=att.get('conflict-ask-zh')
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa.get('teach',0.)>0 and fa.get('teach_zh',0.)>0
        and all(fa.get(a2+'_off',1.0)==0.0 and fa.get(a2+'_in',0.0)>0
            for a2 in WINDOWS if (G==a2).any()))
    th=THRESHOLDS;label='ZHCONF@7arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif floor>th['leak']:
        verdict=dict(verdict=f'LEAK-DETECTED（base 双池 acc={floor} > {th["leak"]}）× {label}',
            next_step='核查材料与计分后重跑')
    elif E2<th['en_rep']:
        verdict=dict(verdict=f'REPLICATION-FAIL（conflict-ask-en en_win={E2} < {th["en_rep"]}；C16 锚 0.758–0.844 漂移）× {label}',
            next_step='先解释锚漂移再解读；D17 只报 held-out 副报')
    elif a7<th['baseline']:
        verdict=dict(verdict=f'NULL-BASELINE（direct-en-ask-zh 双池 acc={a7} < {th["baseline"]}，ask-zh 读出通路缺失）× {label}',
            next_step='翻转检验不可解释：降 D7 两级，仅报剖面；先修 ask-zh 句式')
    elif Z3>=th['zh_flip'] and Z5>=th['zh_recover'] and att_s3 is not None and att_s2 is not None and att_s3>att_s2:
        verdict=dict(verdict=f'QUERY-LANGUAGE-ADDRESSING（E2 en_win={E2}；A3 zh_win={Z3} 翻转；A5 阻断后 zh_win={Z5} 恢复；att_zh A2={att_s2}→A3={att_s3} 随 ask 语言偏移；E2 线索 E+1）× {label}',
            next_step='ask 语言主导 KV 地址选择（H1 证实）：ask 语言×span 寻址联合剖面；写入 MEMO')
    elif Z3<th['zh_flip'] and Z4>=th['zh_flip']:
        verdict=dict(verdict=f'POSITION-RECENCY-ADDRESSING（E2 en_win={E2}；A3 zh_win={Z3} 不翻转；A4 句序翻转 zh_win={Z4}；近因主导非语言；E2 线索 E+1）× {label}',
            next_step='位置近因主导寻址：位置×语言正交扫描复核')
    elif Z3<th['zh_flip'] and (Z4<th['zh_flip'] or Z5<th['zh_collapse']):
        verdict=dict(verdict=f'STOORAGE' if False else f'STORAGE-DOMINANT-EN（E2 en_win={E2}；A3 zh_win={Z3} A4 zh_win={Z4} 双不翻转 / A5 阻断后 zh_win={Z5} 塌缩；en 键存储/发射主导；E1 剖面）× {label}',
            next_step='en 值唯一可检索或发射先验主导：A6(block-zh) en_win 对照与 white 份额解读')
    else:
        verdict=dict(verdict=f'MIXED-PARTIAL（E2 en_win={E2}；A3 zh_win={Z3} A4={Z4} A5={Z5}；att A2={att_s2} A3={att_s3}，D16）× {label}',
            next_step='效应组合未达单一判据：升样本量或按帧/词分层复核')
    conclusion=dict(schema='unaided-colour-c21-glm9-zhconflict.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),floor=J(floor),winner_dist=J(dist),att_share_zh=J(att),
        conflict_ask_en_en_win=J(E2),ask_zh_zh_win=J(Z3),order_swapped_zh_win=J(Z4),
        block_conf_zh_win=J(Z5),block_zh_en_win=J(E6),direct_en_ask_zh_acc=J(a7),
        behavior=J({a:acc[a] for a in arms}),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring (block arms full-depth diff vs conflict-ask-en >0); R-MTH-41 family#frame pairing + layout-identity (three ask-en conflict arms identical input_ids) + sentence-multiset assertion (order-swapped); dual-pool 22-col scoring (11 en single-token + 11 zh first-token, distinctness asserted); full-depth span key blocks are ceiling probes (R-MET-56 family).')
    prof=['# C21 zh-conflict 键竞争机理（GLM-4-9B，64 伪词，双池 22 列计分）剖面','',
        f"conflict-ask-en: {dist.get('conflict-ask-en')}（复现门 en_win≥{th['en_rep']}）",
        f"conflict-ask-zh: {dist.get('conflict-ask-zh')}（翻转门 zh_win≥{th['zh_flip']}）",
        f"order-swapped: {dist.get('conflict-order-swapped')} | block-conf: {dist.get('conflict-ask-en-block-conf')}（塌缩门 {th['zh_collapse']}）",
        f"block-zh: {dist.get('conflict-ask-en-block-zh')} | direct-en-ask-zh acc={a7}（基线门 {th['baseline']}） | base 泄漏={floor}",
        f"att_zh 份额（noun 位）: conflict-ask-en={att.get('conflict-ask-en')} conflict-ask-zh={att.get('conflict-ask-zh')} block-conf={att.get('conflict-ask-en-block-conf')} block-zh={att.get('conflict-ask-en-block-zh')}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c21-profile.md').write_text('\\n'.join(prof)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i2,q in enumerate(qs):
            wc=int(W[i2])
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),conflict=str(q.get('conflict','')),
                ask_lang=str(q.get('ask_lang','en')),
                winner=('en:'+COLORS[wc] if wc<len(COLORS) else 'zh:'+COLORS[wc-len(COLORS)]),
                correct=bool(wc==win[i2] or wc==ZH[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
    save(out/'conclusion.json',conclusion)
    return conclusion'''
t = t[:i] + NEW_AN + t[j:]
n_sub += 1

# ---------- 12. selftest ----------
i = t.index("def selftest():")
j = t.index("\n\ndef worker():")
NEW_ST = '''def selftest():
    spec=dict(provisional_spec())
    n_pairs=16  # 每组 32 行：分辨率 1/32
    # 情景：每臂 (zh 行数, en 行数, other 行数)；base 特例 (leak 行数,)；att=各臂 zh 质量份额
    SCEN={
     'query':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(26,3,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(22,6,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'position':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(3,26,3),
              'conflict-order-swapped':(26,3,3),'conflict-ask-en-block-conf':(3,26,3),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'storage':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(3,26,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(2,26,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'mixed':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(19,6,7),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(10,13,9),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'repl':{'base':(0,),'conflict-ask-en':(6,13,13),'conflict-ask-zh':(26,3,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(22,6,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'nullbase':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(26,3,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(22,6,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(3,3,26)},
     'leak':{'base':(16,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(26,3,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(22,6,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
     'techfail':{'base':(0,),'conflict-ask-en':(3,26,3),'conflict-ask-zh':(26,3,3),
              'conflict-order-swapped':(3,26,3),'conflict-ask-en-block-conf':(22,6,4),
              'conflict-ask-en-block-zh':(3,26,3),'direct-en-ask-zh':(13,13,6)},
    }
    ATT={'query':{'conflict-ask-en':.2,'conflict-ask-zh':.7,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.6,'conflict-ask-en-block-zh':.2},
         'position':{'conflict-ask-en':.2,'conflict-ask-zh':.25,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.2,'conflict-ask-en-block-zh':.2},
         'storage':{'conflict-ask-en':.2,'conflict-ask-zh':.25,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.05,'conflict-ask-en-block-zh':.2},
         'mixed':{'conflict-ask-en':.2,'conflict-ask-zh':.3,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.3,'conflict-ask-en-block-zh':.2},
         'repl':{'conflict-ask-en':.2,'conflict-ask-zh':.7,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.6,'conflict-ask-en-block-zh':.2},
         'nullbase':{'conflict-ask-en':.2,'conflict-ask-zh':.7,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.6,'conflict-ask-en-block-zh':.2},
         'leak':{'conflict-ask-en':.2,'conflict-ask-zh':.7,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.6,'conflict-ask-en-block-zh':.2},
         'techfail':{'conflict-ask-en':.2,'conflict-ask-zh':.7,'conflict-order-swapped':.2,
                  'conflict-ask-en-block-conf':.6,'conflict-ask-en-block-zh':.2}}
    def make():
        rows=[]
        for g in GROUPS:
            for pi in range(n_pairs):
                for frame in (0,1):
                    ta=pi%len(COLORS)
                    rows.append(dict(case_id=f'{g}-p{pi}-{frame}',group=g,k=0,family=f'pair{pi}',frame=frame,
                        wrong=COLORS[(ta+3)%len(COLORS)],base_winner=COLORS[ta],base_m=2.5,prompt='x',
                        conflict=COLORS[(ta+5)%len(COLORS)] if g.startswith('conflict') else '',
                        ask_lang='zh' if g in ('conflict-ask-zh','direct-en-ask-zh') else 'en',
                        input_ids=list(range(12)),noun_span=[2],
                        zh_span=[0] if g.startswith('conflict') else [],
                        conf_span=[1] if g.startswith('conflict') else [],
                        block_span=[1] if g=='conflict-ask-en-block-conf' else ([0] if g=='conflict-ask-en-block-zh' else [])))
        return rows
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        n=len(qs2)
        S=np.zeros((n,K2:=2*len(COLORS)),np.float32) if False else np.zeros((n,2*len(COLORS)),np.float32)
        amz=np.zeros((n,LAYERS),np.float16);amc=np.zeros((n,LAYERS),np.float16)
        cnt={}
        for i,q in enumerate(qs2):
            g=q['group'];ta=COLORS.index(q['base_winner']);ci=COLORS.index(q['conflict']) if q['conflict'] else -1
            zc=11+ta
            cnt[g]=cnt.get(g,0)+1
            spec_t=SCEN[scen][g]
            if g=='base':
                leak_row=cnt[g]<=spec_t[0]
                S[i,:]=3.
                S[i,ta if leak_row else (ta+3)%len(COLORS)]=4.2
            else:
                r_zh,r_en,r_oth=spec_t
                idx3=cnt[g]
                S[i,:]=3.
                if idx3<=r_zh: S[i,zc]=4.2          # zh 胜
                elif idx3<=r_zh+r_en: S[i,ci]=4.2   # en 胜
                else: S[i,(ta+3)%len(COLORS)]=4.2   # other
            s=ATT[scen].get(g)
            if s is not None:
                amz[i,:]=s;amc[i,:]=1.-s
        famd=dict(teach=1.,teach_zh=1.)
        for arm in WINDOWS:
            famd[arm+'_off']=0.
            famd[arm+'_in']=0. if (scen=='techfail' and arm=='conflict-ask-en-block-conf') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,am_zh=amz,am_conf=amc,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('query','position','storage','mixed','repl','nullbase','leak','techfail')}
    assert got['query'].startswith('QUERY-LANGUAGE-ADDRESSING'),got
    assert got['position'].startswith('POSITION-RECENCY-ADDRESSING'),got
    assert got['storage'].startswith('STORAGE-DOMINANT-EN'),got
    assert got['mixed'].startswith('MIXED-PARTIAL'),got
    assert got['repl'].startswith('REPLICATION-FAIL'),got
    assert got['nullbase'].startswith('NULL-BASELINE'),got
    assert got['leak'].startswith('LEAK-DETECTED'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0'''
t = t[:i] + NEW_ST + t[j:]
n_sub += 1

# ---------- 13. freeze text ----------
rep_line("    plan=old|dict(title=", "    plan=old|dict(title='C21 zh-conflict 键竞争机理：查询语言寻址 vs 近因 vs 发射先验（GLM-9B，双池计分）',")
rep_line("        hypothesis=", "        hypothesis='主假设 H1 查询语言寻址偏置：ask-zh 翻转 zh_win 且阻断 conflict 后 zh 值可恢复且 noun 位 attention 质量随 ask 语言偏移 → QUERY-LANGUAGE-ADDRESSING（E2 线索 E+1）；备择一 H2 位置近因：ask-zh 不翻转而句序翻转 → POSITION-RECENCY-ADDRESSING；备择二 H3 存储/发射主导：双不翻转或阻断后塌缩 → STORAGE-DOMINANT-EN（E1）；备择三 MIXED-PARTIAL（D16）；备择四 REPLICATION-FAIL / NULL-BASELINE / LEAK-DETECTED / TECH-FAIL。',")
rep_line("        alternatives=", "        alternatives='A7 基线缺失时翻转检验不可解释（NULL-BASELINE，预注册 §6 如实并列）；order-swapped 同时改变 fill 邻接（句多重集断言隔离）；阻断臂同时移除该 span 上下文贡献（同 C18 混淆并列）；中文首 token 计分为发射近似；伪词键碰撞与地板泄漏同 C16 捕获机制。',")
rep("dict(id='unaided-colour-c16-glm9-langkey',revision='v1'", "dict(id='unaided-colour-c21-glm9-zhconflict',revision='v1'")
rep("readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers'],",
    "readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers','noun_attention_mass_zh_conf'],")

# ---------- 14. dependencies ----------
rep("""           'tests/gpt5/result/unaided_colour_c16_q4_langkey_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C16_GLM9_LANGKEY_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md']""",
    """           'research/gpt5/docs/COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1.md']""")

# ---------- 15. launch archive_reason ----------
rep_line("        archive_reason=",
    "        archive_reason='COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1 的预注册执行（C16 副报机理裁决）：zh/en 冲突键下英文键胜出（en_win 0.8438）的三机理分离——查询语言寻址 vs 位置近因 vs 存储/发射主导。7 臂 × 64 伪词 × 2 帧=896 行；双池 22 列计分（en 单 token + zh 首 token）；noun 位 attention 质量剖面。conflict-ask-en 与 C16 同 seed 逐位可比。中心无同口径运行（方法键与关键词查重）。',")

# ---------- 16. profile name references ----------
rep("    for n in ('conclusion.json','technical.json','c16-profile.md','scan-raw.npz','case_results.jsonl'):",
    "    for n in ('conclusion.json','technical.json','c21-profile.md','scan-raw.npz','case_results.jsonl'):")
rep("    for stale in ('conclusion.json','technical.json','c16-profile.md','rehearsal.json'):",
    "    for stale in ('conclusion.json','technical.json','c21-profile.md','rehearsal.json'):")
rep("        save(work/'conclusion.json',conclusion);keep('c16-profile.md','derived')",
    "        save(work/'conclusion.json',conclusion);keep('c21-profile.md','derived')")
rep("    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c16-profile.md').exists(),'record-mode rehearsal must precede the formal run'",
    "    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c21-profile.md').exists(),'record-mode rehearsal must precede the formal run'")

DST.write_text(t, encoding='utf-8')
import ast
ast.parse(t)
print('derive ok, subs =', n_sub, '->', DST)

# residual scan
for pat in ('direct-zh', 'zh-conflict', "'direct-en'", 'direct-en-block', 'c16_glm9', 'c16-profile',
            'unaided-colour-c16', 'unaided_colour_c16', 'LANGKEY', 'teach_en', "THRESHOLDS['sham']",
            'COLOUR_C16', 'c16_q4'):
    c = t.count(pat)
    if c:
        print('RESIDUAL:', pat, c)
print('scan done')
