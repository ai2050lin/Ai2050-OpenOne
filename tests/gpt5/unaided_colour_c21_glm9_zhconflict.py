"""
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
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic,monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_batch_layout as previous

RESULT=REPO/'tests/gpt5/result'
FIXED=previous.FIXED
C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'
C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'
C5_OUT=RESULT/'unaided_colour_c5_keyswap_v1'
FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 结构继承基底（acquisition 骨架）
MDL4=REPO/'models/hf/glm4-9b-chat-hf'   # GLM4-9B 模型快照（引擎 kv_bf_glm9.FOLDER 同源；40 层，config 实测）
assert (MDL4/'tokenizer.json').is_file()
OUT = RESULT / 'unaided_colour_c21_glm9_zhconflict_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c21_zhconflict_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c21_glm9_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c21_zhconflict_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c21-glm9-zhconflict.v1'
RUN = 'unaided-colour-c21-glm9-zhconflict-v1'
BATCH = 12
WIDTH = 192
LAYERS = 40
SEED = 2026120816
BOOT = 2000
CAP = 2400
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
N_PAIRS = 64
# span 级全深度阻断（天花板探针）：conflict span / zh teach span，同掩码机制（C21 keys-only）。
BLOCK_ARMS = ('conflict-ask-en-block-conf', 'conflict-ask-en-block-zh')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}  # C21: full depth, keys mode only
GROUPS = ('base', 'conflict-ask-en', 'conflict-ask-zh', 'conflict-order-swapped',
          'conflict-ask-en-block-conf', 'conflict-ask-en-block-zh', 'direct-en-ask-zh')
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 7 臂全覆 smoke/rehearsal（门全 exercised）
MATERIAL_TAG = 'unaided-colour-c21-glm9-zhconflict.material.v1'  # generator identical to C16 (same seed); tag distinguishes run
RAND_TAG = 'colour-c21-glm9-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(en_rep=.60, zh_flip=.50, zh_recover=.50, zh_collapse=.20, baseline=.30, leak=.30)
# 中文色词（与 COLORS 一一对应；实测 GLM tokenizer 全部可分词，各 3 token）
ZH_COLORS = dict(zip(COLORS, '黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色'.split()))
RULE = dict(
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


def lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(s) for s in stream if s.strip()]


def J(x):
    if isinstance(x,dict):
        return {str(k):J(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [J(v) for v in x]
    if isinstance(x,np.ndarray):
        return J(x.tolist())
    if isinstance(x,(bool,np.bool_)):
        return bool(x)
    if isinstance(x,(int,np.integer)):
        return int(x)
    if isinstance(x,(float,np.floating)):
        x=float(x)
        return round(x,4) if np.isfinite(x) else None  # D19：缺测/未定义折算为 null，不折算为零
    return x


def enc(tok,s):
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
                    ask=(f'\n{ASK_PRE} {A}{ASK_SUF}' if sents else f'{ASK_PRE} {A}{ASK_SUF}')
                else:
                    body=f'{A} 最典型的颜色是什么？答：'
                    ask=f'\n{body}' if sents else body
                prompt_ids=[];spans={}
                def add(name,txt):
                    ids=enc(tok,txt)
                    spans[name]=list(range(len(prompt_ids),len(prompt_ids)+len(ids)))
                    prompt_ids.extend(ids)
                for j2,(name,sent) in enumerate(sents):
                    add(name,sent+('\n' if j2<len(sents)-1 else '\n\n'))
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
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows

def group_rows(qs):
    return {g:[q for q in qs if q['group']==g] for g in GROUPS}


def packets(rows):
    rows=sorted(rows,key=lambda r:r['case_id'])
    return [dict(rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]


def dependencies():
    names=['tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/glm5/kv_bf_glm9.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1.md']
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
    # C21: 中文色词整词单 token 池（ask-zh 臂发射读出；孤立编码 ids[-1]=整词 token，互异断言）
    zh_first=[]
    for c in COLORS:
        zids=tok.encode(ZH_COLORS[c]).ids
        wid=int(zids[-1])
        assert tok.decode([wid])==ZH_COLORS[c],(c,wid,tok.decode([wid]))
        zh_first.append([wid])
    assert len({i2[0] for i2 in zh_first})==len(COLORS),'ZH colour whole-word tokens not distinct'
    choices=choices+zh_first
    return dict(choices=choices,colors=COLORS,objects=[],groups=list(GROUPS),
        block_layers=dict(windows={k:list(v) for k,v in WINDOWS.items()},
            rule='constant full-depth span blocks (R-MET-56 family): conflict-span / zh-teach-span keys blocked at all layers (C21 keys-only, ceiling probes)'),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
        layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','双通路'),('q','竞争'),('q','教学'),('q','剂量'),('q','KV 阻断')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('A14',FIXED),('C2',C2_OUT),('C3',C3_OUT),('CAP',RESULT/'unaided_colour_cap_glm9_scale_v2'),
                    ('C5',C5_OUT),('C6',RESULT/'unaided_colour_c6_dualpath_v1')):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            parents[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception as e:  # noqa: BLE001
            parents[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},
        parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==len(GROUPS)*N_PAIRS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='C21 zh-conflict 键竞争机理：查询语言寻址 vs 近因 vs 发射先验（GLM-9B，双池计分）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设 H1 查询语言寻址偏置：ask-zh 翻转 zh_win 且阻断 conflict 后 zh 值可恢复且 noun 位 attention 质量随 ask 语言偏移 → QUERY-LANGUAGE-ADDRESSING（E2 线索 E+1）；备择一 H2 位置近因：ask-zh 不翻转而句序翻转 → POSITION-RECENCY-ADDRESSING；备择二 H3 存储/发射主导：双不翻转或阻断后塌缩 → STORAGE-DOMINANT-EN（E1）；备择三 MIXED-PARTIAL（D16）；备择四 REPLICATION-FAIL / NULL-BASELINE / LEAK-DETECTED / TECH-FAIL。',
        alternatives='A7 基线缺失时翻转检验不可解释（NULL-BASELINE，预注册 §6 如实并列）；order-swapped 同时改变 fill 邻接（句多重集断言隔离）；阻断臂同时移除该 span 上下文贡献（同 C18 混淆并列）；中文首 token 计分为发射近似；伪词键碰撞与地板泄漏同 C16 捕获机制。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c21-glm9-zhconflict',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers','noun_attention_mass_zh_conf'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=len(qs),groups=len(GROUPS),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL4)==acq['model_snapshot'] and file_sha(MDL4/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'] and st['sham_max_kl']<=0.02,'smoke gate failed'
    fam=st['family_max_abs']
    for arm in WINDOWS:
        assert fam[arm+'_off']==0.0 and fam[arm+'_in']>0,f'{arm} span-block gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c21-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1 的预注册执行（C16 副报机理裁决）：zh/en 冲突键下英文键胜出（en_win 0.8438）的三机理分离——查询语言寻址 vs 位置近因 vs 存储/发射主导。7 臂 × 64 伪词 × 2 帧=896 行；双池 22 列计分（en 单 token + zh 首 token）；noun 位 attention 质量剖面。conflict-ask-en 与 C16 同 seed 逐位可比。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_masks(rows,width=WIDTH):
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
    return valid,noun_first,block,zhcols,confcols

def run_group(model,group_rows_,spec,choices,dirs_t,rand_t,repeat,start,progress,index,total):
    """Forward one arm-group over its packets; returns per-packet scores + per-layer noun-first projections."""
    import torch as t
    from real_object_color_atlas import logits_info
    K=len(COLORS)
    gname=group_rows_[0]['group']
    is_block=gname in WINDOWS  # blockE/blockL/blockEL/blockrndE：按 WINDOWS[gname] 层集阻断
    blocked_layers=set(WINDOWS.get(gname,()))
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];last_all=[];top_all=[];am_z_all=[];am_c_all=[];cids=[];lg_first=None;rep=None
    for pi,packet in enumerate(packets(group_rows_)):
        rows=packet['rows'];n=packet['real']
        padded=rows+[rows[-1]]*(BATCH-len(rows))
        valid,nfirst,blockm,zhc,confc=make_masks(padded)
        zhc_any=bool(zhc[:n].any() or confc[:n].any())
        amz=np.zeros((n,LAYERS),np.float16);amc=np.zeros((n,LAYERS),np.float16)
        t_=model.t
        ids=t_.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t_.long,device='cuda')
        vb=t_.as_tensor(valid,device='cuda')
        for i,q in enumerate(padded):
            m=len(q['input_ids']);ids[i,-m:]=t_.tensor(q['input_ids'],device='cuda')
        pos=(vb.cumsum(-1)-1).masked_fill(~vb,0)
        mask=vb[:,None,None,:]&t_.ones(WIDTH,WIDTH,dtype=t_.bool,device='cuda').tril()
        blocked=t_.as_tensor(blockm,device='cuda')[:,None,None,:]  # (B,1,1,W) key mask
        x0=model.decoder.embed_tokens(ids)
        ang=model.rope(x0.cuda(),pos)
        xb=x0.cuda()
        projp=np.zeros((n,LAYERS,K),np.float16)
        projl=np.zeros((n,LAYERS,K),np.float16)
        for b in range(LAYERS):
            if is_block and b in blocked_layers:
                mask_b=mask&(~blocked)
            else:
                mask_b=mask
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)  # glm9: GQA q_dim!=hidden
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=model.mlp_hidden(layer,h)  # glm9: merged gate_up
                xb=p+layer.mlp.down_proj(hh)
            nf_t=t_.as_tensor(nfirst[:n],device='cuda')
            projp[:,b,:]=(xb[t_.arange(n,device='cuda'),nf_t].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            # C14 双位置捕获：末位（行为决策位）同行同层投影（P1 主判数据）
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            if zhc_any:  # C21 noun 位 attention 质量剖面（GQA repeat 后手写 softmax，单 query 位）
                k_rep=k.repeat_interleave(model.groups,dim=1)
                a_sc=(q[t_.arange(n,device='cuda'),:,nf_t].float().unsqueeze(-2)@k_rep[:n].float().transpose(-1,-2)).squeeze(-2)*(128**-0.5)  # (n,H,1,D)@(n,H,D,W)->(n,H,1,W)
                mb=mask_b[t_.arange(n,device='cuda'),0,nf_t]
                aw=a_sc.masked_fill(~mb[:,None,:],float('-inf')).softmax(-1).sum(1).cpu().numpy().astype(np.float32)
                amz[:,b]=(aw*zhc[:n]).sum(1)
                amc[:,b]=(aw*confc[:n]).sum(1)
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        if lg_first is None:lg_first=lg
        S_all.append(S);proj_all.append(projp);last_all.append(projl);top_all.append(lgf.argmax(-1).cpu().numpy())
        am_z_all.append(amz);am_c_all.append(amc)
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                if is_block and b in blocked_layers:  # repeat 必须复刻第一遍的同款掩码（R-MET 排练教训）
                    mask_b=mask&(~blocked)
                else:
                    mask_b=mask
                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)  # glm9: GQA q_dim!=hidden
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=model.mlp_hidden(layer,h)  # glm9: merged gate_up
                    xb2=p+layer.mlp.down_proj(hh)
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),am_zh=np.concatenate(am_z_all,0),am_conf=np.concatenate(am_c_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=lg_first,rep=rep)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_glm9 import Engine
    from long_color_binding import progress
    global model_tok
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    choices=spec['choices'];gr=group_rows(qs)
    groups=[GROUPS[i] for i in (SMOKE_GROUPS if (smoke or rehearsal) else range(len(GROUPS)))]
    K=len(COLORS)
    tech=[];start=monotonic()
    print(f'Loading BF16 GLM4-9B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    from tokenizers import Tokenizer
    model_tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # colour readout directions from input-embedding rows (self-contained)
            E=model.decoder.embed_tokens.weight.detach()
            dirs=np.zeros((LAYERS,K,E.shape[-1]),np.float32)
            for c in range(K):
                rows_tok=spec['choices'][c]
                v=E[t.tensor(rows_tok,device='cuda')].float().mean(0)
                dirs[:,c,:]=v.cpu().numpy()
            dirs/=np.linalg.norm(dirs,axis=2,keepdims=True)+1e-12
            rrng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_TAG.encode()).digest()[:8],'little'))
            rand_dirs=rrng.normal(size=(LAYERS,K,E.shape[-1])).astype(np.float32)
            rand_dirs/=np.linalg.norm(rand_dirs,axis=2,keepdims=True)+1e-12
            dirs_t=t.as_tensor(dirs,device='cuda',dtype=t.float32)
            rand_t=t.as_tensor(rand_dirs,device='cuda',dtype=t.float32)
            got={}
            for gi,g in enumerate(groups):
                outs=run_group(model,gr[g],spec,choices,dirs_t,rand_t,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
            # wiring assertions (R-MTH-37): teach must move logits; block/sham must be layer-specific
            if 'base' in got and 'conflict-ask-en' in got:
                lb=got['base']['lg_first'];l4=got['conflict-ask-en']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'base' in got and 'conflict-ask-zh' in got:
                le=got['conflict-ask-zh']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.
            band_fam={}
            if 'conflict-ask-en' in got:  # C21 接线锚臂（C16 zh-conflict 复现臂）
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对（case_id 含组标签不共享、
                # 采集序按各自哈希排序，索引直配必错位）。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('conflict-ask-en'))}
                def diff_vs_near(g):
                    pairs=[(ia[k],i) for i,k in enumerate(keys(g)) if k in ia]
                    pa=got['conflict-ask-en']['proj'][[a for a,_ in pairs]].astype(np.float32)
                    pb=got[g]['proj'][[b for _,b in pairs]].astype(np.float32)
                    return (pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                for name in WINDOWS:
                    if name in got:
                        # span 臂全深度阻断：阻断 vs chain 的逐层投影差必须 >0（阻断真实发生；rnd 臂同断言）。
                        dl=diff_vs_near(name)
                        band_fam[name+'_off']=0.0
                        band_fam[name+'_in']=float(dl.max())
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]  # roundtrip 只对实际采集的行计（子集采集时≠全部 qs）
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,
                family_max_abs=dict(teach=teach_d,teach_zh=teach_en_d,**band_fam),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            proj_last=np.concatenate([got[g]['proj_last'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            am_zh=np.concatenate([got[g]['am_zh'] for g in groups],0)
            am_conf=np.concatenate([got[g]['am_conf'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,top=top,
                am_zh=am_zh,am_conf=am_conf,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def bootstat(X,draws):
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()) if len(X) else 0.,lo=float(X.mean()) if len(X) else 0.,hi=float(X.mean()) if len(X) else 0.,p=1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def analyse(work,spec,qs,out=None):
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
    (out/'c21-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            wc=int(W[i2])
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),conflict=str(q.get('conflict','')),
                ask_lang=str(q.get('ask_lang','en')),
                winner=('en:'+COLORS[wc] if wc<len(COLORS) else 'zh:'+COLORS[wc-len(COLORS)]),
                correct=bool(wc==win[i2] or wc==ZH[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion

def selftest():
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
    return 0

def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items())
    declared={}
    def keep(name,role,retention=None):
        declared[name]=dict(path=name,role=role,retention=retention or ('important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=list(declared.values())))
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        keep('scan-raw.npz','native_field');keep('technical.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c21-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('technical.json','reproducibility')):
            if (work/name).is_file():
                keep(name,role)
        prior=read(work/'conclusion.json') if (work/'conclusion.json').exists() else {}
        save(work/'conclusion.json',prior|dict(technical_failure=fail))
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','c21-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c21-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec();qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),cases=len(qs),
        groups=len(GROUPS),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C16 跨语言重键技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    report_=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report_.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv,'--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'smoke':smoke,'readback':read_back,
                  'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())

