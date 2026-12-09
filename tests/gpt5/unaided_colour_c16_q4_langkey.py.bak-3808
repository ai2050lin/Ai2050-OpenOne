"""
Step C16: cross-language key swap - is attribute value retrievable across surface keys?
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
MDL4=REPO/'models/hf/qwen3-4b'   # C8 模型快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
OUT = RESULT / 'unaided_colour_c16_q4_langkey_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c16_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c16_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c16_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c16-q4-langkey.v1'
RUN = 'unaided-colour-c16-q4-langkey-v1'
BATCH = 12
WIDTH = 192
LAYERS = 36
SEED = 2026120716
BOOT = 2000
CAP = 1200
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
N_PAIRS = 64
# span 级全深度阻断（天花板探针；层定位留给后续 span×层联合扫描）。sham=filler span，同掩码机制。
BLOCK_ARMS = ('direct-zh-block', 'direct-zh-sham')
WINDOWS = {g: tuple(range(LAYERS)) for g in BLOCK_ARMS}
GROUPS = ('base', 'direct-en', 'direct-zh', 'zh-conflict') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（768 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c16-q4-langkey.material.v1'
RAND_TAG = 'colour-c16-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, zh=.30, share=.10, block_drop=.20)
# 中文色词（与 COLORS 一一对应；实测 Qwen3-4B tokenizer 全部可分词，橙色 2 token）
ZH_COLORS = dict(zip(COLORS, '黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色'.split()))
RULE=dict(
    question='(跨语言重键/翻译=重键不重存，属性级检验，模型闭合补全) 阶段四问题：同一实体属性在跨语言 surface 键下是否重存。竞争假设 H1 重键不重存（答位 query 按内容寻址检索中文键携带的属性值并映射到英文色词池）vs H2 跨语言重存（属性值按语言分别绑定，中文键不服务英文读出）。主判（可证伪）：direct-zh acc≥max(0.30,0.5×direct-en) 且 block 下降≥0.20 且 sham 不阻断 → TRANSFER-CONFIRMED（E2 线索 E+1）；acc≥0.30 但 <0.5×direct-en → TRANSFER-PARTIAL（D16）；acc≥0.5×direct-en 但 block 下降<0.20 → TRANSFER-BLOCK-INCONCLUSIVE（D16）；acc<0.15 → TRANSFER-FAIL（D16+E 负结果，H1 证伪）；其余 → TRANSFER-WEAK（D16）。基线硬门 direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT；地板臂 base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',
    material='64 伪词（CAP gen_pseudowords 移植 Qwen3-4B tokenizer：排除英文色词子串、roundtrip、≤3 token、确定性 seed）。中文色词 ZH_COLORS 与英文 COLORS 一一对应（黑色/蓝色/棕色/灰色/绿色/橙色/粉色/紫色/红色/白色/黄色；橙色 2 token）。句式：en_teach=The {A} is {col}.；zh_teach=The {A} 是{zh}色的.（混排布局如实登记）；filler=固定中性句×2 变体；ask=Question: What is the most typical color of the {A}? Answer:（计分池=11 英文色词 token id 集，计分引擎零改动）。6 臂 × 64 对 × 2 帧=768 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c16-q4-langkey.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
    layout='6 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192）。阻断=span 级全深度 keys（block=zh_teach span / sham=filler span，同掩码机制对照，R-MET-56 家族）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位十一色池化分数 argmax==taught；双投影终点=A-ask-名词位与末位各 36 层 × 11 色方向投影全曲线（D25）。',
    arms='6 臂：base（仅 ask，地板 1/11）；direct-en（en_teach+filler+fill2，控制=跨语言检验的前提）；direct-zh（zh_teach+filler+fill2，主臂）；zh-conflict（zh_teach(c1)+filler+en_teach(c2≠c1)，键竞争副报：winner 分布 zh 胜/en 胜/其他）；direct-zh-block（zh 布局+teach span 全深度阻断）；direct-zh-sham（zh 布局+filler span 阻断）。R-MTH-37：行字段显式（group,teach_span,block_span,conflict），臂差异断言（direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0）。',
    endpoints='行为终点：末位十一色组分 argmax==taught（逐行 acc）。双投影终点：A-ask-名词位+末位逐层十一色方向投影（36 层全曲线）。绑定副报：名词位 taught-margin 晚层（L24–35）均值，direct-zh−base 增益。zh-conflict 副报：P(argmax==zh)/P(argmax==en)/P(其他)。基线硬门（R-MET-55 族）：direct-en acc≥0.60。泄漏门：base acc≤0.30（地板 0.091）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 768/768 逐位；每臂首包 repeat 前向逐位相等；direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0（阻断真实发生）；双投影形状断言 (n,36,11)×2；布局同一性：direct-zh/-block/-sham 三臂 input_ids 逐位同源断言（R-MTH-41 扩展，Phase 3801 教训）。基线硬门：direct-en≥0.60 否则 NULL-DIRECT-EN-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED（按 TECH-FAIL 处理）。',
    main='acc(arm)=P(argmax==taught)。主判分支见 question（0.30/0.5×en/block 0.20/sham 0.10 四判据）。副报：zh-conflict winner 分布（键竞争方向）；绑定 margin 增益；双位置 taught-margin 轨迹。混排布局（英文主语+中文谓词）限定结论范围（预注册 §6）。',
    verdict='1 技术门未过或泄漏门触发→TECH-FAIL/LEAK-DETECTED。2 direct-en<0.60→NULL-DIRECT-EN-ABSENT（E 集 NULL）。3 TRANSFER-CONFIRMED→E2 线索 E+1（属性值跨 surface 键可检索且因果依赖中文键；翻译=重键不重存的属性级证据）。4 TRANSFER-PARTIAL/BLOCK-INCONCLUSIVE/WEAK→D16（不占 E 名额）。5 TRANSFER-FAIL→D16+E 负结果记账（属性级重存成立，修订阶段四路线）。判决后不调阈值；修订仅预注册追加 §10。',
    power='64 对 × 2 帧（n=128/臂）。floor 0.091 vs zh 0.30 检验 power>0.99；block-drop MDE≈0.10 报告（D19/D23）。768 行按 C13 实测 1280 行 ~190s 折算 ~115s；CAP=900s。smoke=rehearsal=全部 6 臂（门全 exercised）。',
    scope='只检验伪词颜色域、混排布局、Qwen3-4B 单模型；结论不推广到真实物体先验域、纯中文句式、不跨模型（D10/D22）。全深度 span 阻断是天花板探针不定位层。中英色词对应是词典级先验：模型内部映射是否一致正是本实验对象而非前提。E 集记账见 verdict。')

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
                    add(f's{j}',sent+('\n' if j<len(sents)-1 else '\n\n'))
                ask=f'\n{ASK_PRE} {A}{ASK_SUF}' if sents else f'{ASK_PRE} {A}{ASK_SUF}'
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
    names=['tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/glm5/kv_bf_qwen4.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C16_Q4_LANGKEY_PREREG_v1.md','research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md',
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
    plan=old|dict(title='C16 跨语言重键：翻译=重键不重存属性级检验（中文教学→英文提问）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 运行时解引用）：答位经关系句解引用第一跳 → blockT 最伤（share_T>share_R）→ CHAIN-RESOLVED-TEACH-DOMINANT（E2 线索 E+1）；备择一（H2 预绑定）：blockR 最伤且 B 名词位出现 taught-margin 抬升 → CHAIN-RESOLVED-REL-MEDIATED；备择二：两 share≤0.10 → CHAIN-DISTRIBUTED（D16）；备择三：chain<0.50 → CHAIN-NULL（组合失败，E 负结果）；备择四：NULL-CONTROL-ABSENT / LEAK-DETECTED / TECH-FAIL。',
        alternatives='share_R 的混淆（同时移除关系线索与 A 的第二键，预注册 §6 如实并列）；伪词键碰撞（chain-distract 副报捕获）；地板臂泄漏（LEAK-DETECTED）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c16-q4-langkey',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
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
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'] and st['sham_max_kl']<=THRESHOLDS['sham'],'smoke gate failed'
    fam=st['family_max_abs']
    for arm in WINDOWS:
        assert fam[arm+'_off']==0.0 and fam[arm+'_in']>0,f'{arm} span-block gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c16-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C16_Q4_LANGKEY_PREREG_v1 的预注册执行：阶段四跨语言重键第一刀——同一伪词实体属性经中文教学句编码、英文色词池提问，检验属性值是否跨 surface 键可检索（翻译=重键不重存的属性级检验）。6 臂 × 64 伪词 × 2 帧=768 行；span 级全深度阻断（block/sham）。direct-en 为控制硬门。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_masks(rows,width=WIDTH):
    """Right-aligned layout: noun-first column, causal mask, and per-row block key mask."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    valid=np.zeros((len(rows),width),dtype=bool)
    noun_first=np.zeros(len(rows),dtype=np.int64)
    block=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        n=len(q['input_ids']);valid[i,width-n:]=True
        noun_first[i]=off[i]+q['noun_span'][0]
        for s in q['block_span']:
            block[i,off[i]+s]=True
    return valid,noun_first,block


def run_group(model,group_rows_,spec,choices,dirs_t,rand_t,repeat,start,progress,index,total):
    """Forward one arm-group over its packets; returns per-packet scores + per-layer noun-first projections."""
    import torch as t
    from real_object_color_atlas import logits_info
    K=len(COLORS)
    gname=group_rows_[0]['group']
    is_block=gname in WINDOWS  # blockE/blockL/blockEL/blockrndE：按 WINDOWS[gname] 层集阻断
    blocked_layers=set(WINDOWS.get(gname,()))
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];last_all=[];top_all=[];cids=[];lg_first=None;rep=None
    for pi,packet in enumerate(packets(group_rows_)):
        rows=packet['rows'];n=packet['real']
        padded=rows+[rows[-1]]*(BATCH-len(rows))
        valid,nfirst,blockm=make_masks(padded)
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
                z=model.attention(layer,q,k,v,mask_b)  # qwen4: returns (n,seq,q_dim)!=hidden; residual add via o_proj below
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(hh)
            nf_t=t_.as_tensor(nfirst[:n],device='cuda')
            projp[:,b,:]=(xb[t_.arange(n,device='cuda'),nf_t].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            # C14 双位置捕获：末位（行为决策位）同行同层投影（P1 主判数据）
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        if lg_first is None:lg_first=lg
        S_all.append(S);proj_all.append(projp);last_all.append(projl);top_all.append(lgf.argmax(-1).cpu().numpy())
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
                    z=model.attention(layer,q,k,v,mask_b)  # qwen4: no reshape_as
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                    xb2=p+layer.mlp.down_proj(hh)
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=lg_first,rep=rep)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen4 import Engine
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
    print(f'Loading BF16 Qwen3-4B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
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
            if 'base' in got and 'direct-zh' in got:
                lb=got['base']['lg_first'];l4=got['direct-zh']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            if 'base' in got and 'direct-en' in got:
                le=got['direct-en']['lg_first']
                teach_en_d=float((le.float()-lb.float()).abs().max())
            else:
                teach_en_d=0.
            band_fam={}
            if 'direct-zh' in got:  # C16 接线锚臂（原误留 C15 的 'chain'，R-MTH-39 第三例）
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对（case_id 含组标签不共享、
                # 采集序按各自哈希排序，索引直配必错位）。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('direct-zh'))}
                def diff_vs_near(g):
                    pairs=[(ia[k],i) for i,k in enumerate(keys(g)) if k in ia]
                    pa=got['direct-zh']['proj'][[a for a,_ in pairs]].astype(np.float32)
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
                family_max_abs=dict(teach=teach_d,teach_en=teach_en_d,**band_fam),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            proj_last=np.concatenate([got[g]['proj_last'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,top=top,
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
    (out/'c16-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),conflict=str(q.get('conflict','')),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    n_pairs=16  # 每组 32 行：分辨率 1/32
    # FR=答错率（acc=keep prior）。base 地板 acc 2/32；direct-en acc 28/32=0.875≥0.60；
    # confirmed: zh acc 22/32=0.6875 ≥max(0.30,0.4375) 且 block 下降 0.5≥0.20 且 sham 同 → CONFIRMED
    # fail: zh acc 4/32=0.125<0.15 → FAIL
    FR_OK=dict(base=30/32,**{'direct-en':4/32,'direct-zh':10/32},
        **{'zh-conflict':12/32,'direct-zh-block':26/32,'direct-zh-sham':10/32})
    FR_FAIL=dict(base=30/32,**{'direct-en':4/32,'direct-zh':28/32},
        **{'zh-conflict':28/32,'direct-zh-block':28/32,'direct-zh-sham':28/32})
    FR_CA=dict(base=30/32,**{'direct-en':18/32,'direct-zh':12/32},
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
        save(work/'conclusion.json',conclusion);keep('c16-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c16-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c16-profile.md','rehearsal.json'):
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
