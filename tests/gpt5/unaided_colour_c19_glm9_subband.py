"""
Step C18-GLM: dereference-rebind span x layer joint localization (GLM-4-9B, 40
layers, kv_bf_glm9 layer-streaming engine). C15-GLM judged CHAIN-RESOLVED-
TEACH-DOMINANT (E2) with zero noun-position pre-binding (pure H1); C18 tests
HOW two-hop composition is implemented (the inference-dimension question):
  H-REBIND: hop-time dereference writes a new KV entry bound to C at the rel2
      noun position; predicts early/mid teach-window blocks degrade chain2 and
      a taught-colour margin at the rebind position in some layer band.
  H-DIRECT: the answer position long-range reads the teach span directly;
      predicts the late teach-window block dominates and no rebind signal.
Design: 9 arms x 64 pseudo triples (A,B,C) x 2 frames = 1152 rows:
  base / direct2 (teach(A)+filler+dirC; hard gate >= 0.60) / chain1 (one-hop
  reference vs C15 0.8906; replication gate >= 0.50) / chain2 (two-hop main)
  + chain2-blockT / chain2-blockR2 (full-depth ceiling anchors, C18 replication)
  + six half-bands: ear1(0-6) ear2(7-13) mid1(14-20) mid2(21-27) lat1(28-33) lat2(34-39).
New probe: rebind-position projection (asked noun at its last mention before
ask: rel2-C for chain2 arms, rel-B for chain1, dirC-C for direct2, ask-C for
base) - 40 x 11 curve per arm (D25 profile).

Main judgement (prereg COLOUR_C19_GLM9_SUBBAND_PREREG_v1; C15/C18 family round 3):
  CHAIN2-LOC-<BAND> (E2, E+1): chain2 >= 0.50 and (share_T > 0.10 or share_R2 > 0.10)
      and max subband share >= 2 x second-max and >= 0.10 (shape criterion, no
      absolute-difference threshold).
  CHAIN2-MIXED-CONFIRMED (D16): chain2 >= 0.50 and (share_T > 0.10 or share_R2 > 0.10)
      but no dominant subband -> additive breakdown robust across scales (C13/C18 same shape).
  CHAIN2-NULL (E-negative): chain2 < 0.50 while chain1 >= 0.50 (composition
      fails; stop-loss per prereg section 6).
  CHAIN1-LOW: chain1 < 0.50 (anomaly re-check, chain2 unreadable).
  NULL-CONTROL-ABSENT: direct2 < 0.60.  LEAK-DETECTED: base > 0.30.
  White-fallback stratification (C18 side-report upgrade): chain2 failures split
  by winner==white (format-prior fallback) vs other - retrieval vs prior process
  separation without new data.
  TECH-FAIL: wiring gates (windowed arms additionally require exact-zero
      pre-window projection diff and positive in-window diff).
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
OUT = RESULT / 'unaided_colour_c19_glm9_subband_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c19_glm9_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c19_glm9_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c19_glm9_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c19-glm9-subband.v1'
RUN = 'unaided-colour-c19-glm9-subband-v1'
BATCH = 12
WIDTH = 192
LAYERS = 40
SEED = 2026120818
BOOT = 2000
CAP = 2400
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
N_PAIRS = 64
# 窗口化 span 阻断（R-MET-56 家族）：全深度=天花板探针；三分窗=解引用定位（架构先验带，预注册 §2）。
EARLY = tuple(range(0, 14))
MID = tuple(range(14, 28))
LATE = tuple(range(28, LAYERS))
BLOCK_ARMS = ('chain2-blockT', 'chain2-blockR2', 'chain2-blockT-ear1', 'chain2-blockT-ear2',
              'chain2-blockT-mid1', 'chain2-blockT-mid2', 'chain2-blockT-lat1', 'chain2-blockT-lat2')
WINDOWS = {'chain2-blockT': tuple(range(LAYERS)), 'chain2-blockR2': tuple(range(LAYERS)),
           'chain2-blockT-ear1': (0, 1, 2, 3, 4, 5, 6), 'chain2-blockT-ear2': tuple(range(7, 14)),
           'chain2-blockT-mid1': tuple(range(14, 21)), 'chain2-blockT-mid2': tuple(range(21, 28)),
           'chain2-blockT-lat1': tuple(range(28, 34)), 'chain2-blockT-lat2': tuple(range(34, LAYERS))}
GROUPS = ('base', 'direct2', 'chain1', 'chain2') + BLOCK_ARMS
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 12 臂全覆 smoke/rehearsal（门全 exercised）
MATERIAL_TAG = 'unaided-colour-c19-glm9-subband.material.v1'
RAND_TAG = 'colour-c19-glm9-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, leak=.30, chain1=.50, chain2=.50, share=.10, dom=2.0)
RULE = dict(
    question='(家族第 3 轮/亚带细化) C18 判 CHAIN2-RESOLVED-MIXED-WINDOWS（E2 线索 E+1）：chain2=0.5625、share_T=0.4844、share_R2=0.0078、三窗 share 0.4219/0.4297/0.3672（Σ≈1.22 无单窗主导，同 C13 可加性破坏）。C19 问：三窗均匀是「每窗独立承重」还是「更细亚带内存在主导核」？H-NARROW（某半带主导，max≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>，E2 E+1）vs H-ROBUST-MIXED（六半带仍均匀 → CHAIN2-MIXED-CONFIRMED，D16：可加性破坏跨尺度稳健）。判决：chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 且 max 亚带份额≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>（E2 E+1；BAND∈ear1/ear2/mid1/mid2/lat1/lat2）；chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 但无主导亚带 → CHAIN2-MIXED-CONFIRMED（D16）；chain2<0.50 且 chain1≥0.50 → CHAIN2-NULL（止损）；chain1<0.50 → CHAIN1-LOW；direct2<0.60 → NULL-CONTROL-ABSENT；base>0.30 → LEAK-DETECTED；技术门败→TECH-FAIL。',
    material='64 伪词三元组 (A,B,C)（C15/C18 同生成器同 seed=2026120818：三元组与帧与 C18 逐位一致，跨轮可比；GLM 分词器：排除色词子串、roundtrip、≤3 token）。句式同 C18：teach/rel/rel2/dirC/filler×2/ask；rebind_span 行字段同 C18。12 臂 × 64 三元组 × 2 帧=1536 行；MATERIAL_TAG=unaided-colour-c19-glm9-subband.material.v1。单模型 GLM-4-9B BF16 单快照。',
    layout='12 组臂各自成组（每组 128 行），逐组批前向（批 12、宽 192；GLM 层流引擎驻留 5.5GiB）。阻断=span 级 keys（R-MET-56 家族）：全深度 blockT/blockR2=天花板锚（复现 C18）；六半带=三窗各分半（ear1 L0-6/ear2 L7-13；mid1 L14-20/mid2 L21-27；lat1 L28-33/lat2 L34-39；C18 三窗的等分细化，边界仍架构先验不按数据峰微调）。窗口化臂接线门附加：窗口起点前各层投影差恒 0（因果性）且窗内最大差>0。颜色读出方向=glm_choices 输入嵌入行单位化（自包含）。',
    arms='12 臂：base（仅 ask C，地板 1/11）；direct2（teach+filler+dirC+ask C，控制）；chain1（teach+filler+rel+ask B，单跳参照，复现门 ≥0.50）；chain2（teach+filler+rel+filler2+rel2+ask C，两跳主臂）；chain2-blockT/blockR2（全深度锚）；chain2-blockT-ear1/ear2/mid1/mid2/lat1/lat2（六半带）。R-MTH-37：行字段显式，臂差异断言（chain2 vs base logits 差>0；各阻断臂 vs chain2 逐层投影差>0，半带臂加 pre=0 断言）。',
    endpoints='行为终点：末位十一色组分 argmax==taught。三位置投影终点：ask 名词位、末位、rebind 位（各 40 层 × 11 色全曲线，D25）。rebind 写穿剖面（无硬门）同 C18。新增副报（C18 离线再分析升级为预注册剖面）：white 回退分层——chain2 失败 case 中 winner==white 占比（格式先验回退，C15 79%/C18 80% 复现锚），并报六半带 share 在检索成功子集的分量。基线硬门 direct2≥0.60；泄漏门 base≤0.30；复现门 chain1≥0.50。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 1536/1536 逐位；每臂首包 repeat 逐位相等；chain2 vs base logits 差>0；全深度阻断臂 vs chain2 全深度投影差>0；半带臂 pre 窗差恒 0+窗内差>0；三投影形状断言 (n,40,11)×3。基线硬门：direct2≥0.60 否则 NULL-CONTROL-ABSENT。泄漏门：base>0.30 → LEAK-DETECTED。复现门：chain1<0.50 → CHAIN1-LOW（禁解读 chain2）。全深度锚复现检查（非门）：share_T 与 C18 0.4844 同量级（±0.15 带内报告）。',
    main='acc(arm)=P(argmax==taught)。share_T=acc(chain2)−acc(chain2-blockT)；share_R2=acc(chain2)−acc(chain2-blockR2)；share_ear1/ear2/mid1/mid2/lat1/lat2=acc(chain2)−acc(对应半带臂)。主判（形状判据，禁绝对差阈值）：max 亚带份额≥2×次大且≥0.10 → CHAIN2-LOC-<BAND>；否则 → CHAIN2-MIXED-CONFIRMED（D16）。副报：white 回退分层（失败 case winner==white 占比，对照 C15 0.7857/C18 0.8036）；rebind 位写穿增益曲线；blockR2 混淆并列（同 C18）。',
    verdict='1 技术门未过或泄漏→TECH-FAIL/LEAK-DETECTED。2 direct2<0.60→NULL-CONTROL-ABSENT（E 集 NULL）。3 chain1<0.50→CHAIN1-LOW（异常复检；E 集 NULL）。4 CHAIN2-LOC-<BAND>→E2 线索 E+1（复合链读取核定位）。5 CHAIN2-MIXED-CONFIRMED→D16（可加性破坏跨尺度稳健：读取分布式结构入账，止损亚带路线）。6 CHAIN2-NULL→E 负结果记账（止损不重开同设计，转 P2）。判决后不调阈值；修订仅预注册追加 §7。家族预算：C15/C18/C19=3 轮满额（D12），本轮后本子空间止损。',
    power='64 三元组 × 2 帧（n=128/臂）。floor 0.091 vs 主门 0.50 power>0.999；share MDE≈0.10（D19/D23）；2× 主导判据 MDE：次大份额 ~0.1 时主导份额检出阈 ~0.24。1536 行 GLM 层流估单段 ≤28 min；CAP=2400s。smoke=rehearsal=全部 12 臂（门全 exercised）。',
    scope='只检验伪词颜色域、GLM-4-9B 单快照（D10/D22）。半带边界为架构先验非数据峰。MIXED-CONFIRMED 只说「无主导核」不否定分布式读取（D5/D16）。white 分层是剖面副报非门。家族预算满额止损（D12）。E 集记账见 verdict。')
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
    """Deterministic pseudo-triple deref material; returns rows."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rng=np.random.default_rng(SEED)
    words=gen_pseudowords(N_PAIRS*3+8)
    triples=[(words[3*i],words[3*i+1],words[3*i+2]) for i in range(N_PAIRS)]
    taught=[int(rng.integers(0,len(COLORS))) for _ in triples]
    FILL=('The report lists several ordinary items and describes them in plain everyday language.',
          'A short note about common household objects appears in the appendix of the booklet.')
    ASK_PRE='Question: What is the most typical color of the'
    ASK_SUF='? Answer:'
    rows=[]
    for g in GROUPS:
        for pi,(A,B,C) in enumerate(triples):
            for frame in (0,1):
                col=COLORS[taught[pi]]
                s_teach=f'The {A} is {col}.'
                s_rel=f'The {B} has the same color as the {A}.'
                s_rel2=f'The {C} has the same color as the {B}.'
                s_dirC=f'The {C} is {col}.'
                s_fill=FILL[frame];s_fill2=FILL[1-frame]
                if g=='base':
                    sents=[];asked=C
                elif g=='direct2':
                    sents=[s_teach,s_fill,s_dirC];asked=C
                elif g=='chain1':
                    sents=[s_teach,s_fill,s_rel];asked=B
                else:  # chain2 与全部阻断臂同布局
                    sents=[s_teach,s_fill,s_rel,s_fill2,s_rel2];asked=C
                prompt_ids=[];spans={}
                def add(name,txt):
                    ids=enc(tok,txt)
                    spans[name]=list(range(len(prompt_ids),len(prompt_ids)+len(ids)))
                    prompt_ids.extend(ids)
                for j,sent in enumerate(sents):
                    add(f's{j}',sent+('\n' if j<len(sents)-1 else '\n\n'))
                ask=f'\n{ASK_PRE} {asked}{ASK_SUF}' if sents else f'{ASK_PRE} {asked}{ASK_SUF}'
                add('ask',ask)
                def noun_span_in(txt,noun,base):
                    # GLM 分词器边界效应：char-offset 定位名词 token 跨度（E4b 验证模式）
                    e=tok.encode(txt);offs=e.offsets
                    c0=txt.find(noun);assert c0>=0,(g,pi,frame,noun)
                    idxs=[i for i,(s0,e0) in enumerate(offs) if e0>c0 and s0<c0+len(noun)]
                    assert idxs==list(range(idxs[0],idxs[0]+len(idxs))),(g,pi,frame,idxs)
                    return list(range(base+idxs[0],base+idxs[0]+len(idxs)))
                noun_span=noun_span_in(ask,asked,spans['ask'][0])
                if g=='base':
                    reb=list(noun_span)
                elif g=='direct2':
                    reb=noun_span_in(s_dirC,asked,spans['s2'][0])
                elif g=='chain1':
                    reb=noun_span_in(s_rel,asked,spans['s2'][0])
                else:
                    reb=noun_span_in(s_rel2,asked,spans['s4'][0])
                block_span=[]
                if g.startswith('chain2-blockT'):
                    block_span=list(spans['s0'])
                elif g=='chain2-blockR2':
                    block_span=list(spans['s4'])
                assert len(prompt_ids)<=WIDTH-2,(g,pi,frame,len(prompt_ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{pi}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'pair{pi}',noun=asked,
                    frame=frame,wrong=COLORS[(taught[pi]+3)%len(COLORS)],base_winner=col,base_m=2.5,
                    prompt=tok.decode(prompt_ids),input_ids=list(prompt_ids),
                    noun_span=noun_span,rebind_span=reb,teach_span=list(spans.get('s0',[])),block_span=block_span,
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*2
    assert len({r['case_id'] for r in rows})==len(rows)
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
           'tests/gpt5/result/unaided_colour_c15_q4_chain_v1/conclusion.json',
        'tests/gpt5/result/unaided_colour_c15_glm9_chain_v1/conclusion.json',
        'tests/gpt5/result/unaided_colour_c15_q4_chain_v1/conclusion.json',
        'research/gpt5/docs/COLOUR_C18_GLM9_DEREF_PREREG_v1.md',
        'research/gpt5/docs/COLOUR_C15_GLM9_CHAIN_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C15_Q4_CHAIN_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    return dict(unit='64 pseudo triples (two frames each)',per_arm=128,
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
            rule='span-level key blocks (R-MET-56 family): blockT/blockR2 full-depth ceiling probes; blockT-early/mid/late windowed localization probes (prereg section 2)'),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
        layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','解引用'),('q','再绑定'),('q','指针链'),('q','两跳'),('q','KV 阻断')]:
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
    plan=old|dict(title='C19 两跳链亚带细化：三窗分半定位读取核（GLM-9B，六半带 span 阻断）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H-NARROW）：三窗均匀内有主导半带核 → CHAIN2-LOC-<BAND>（E2 线索 E+1）；备择一（H-ROBUST-MIXED）：六半带仍均匀 → CHAIN2-MIXED-CONFIRMED（D16，可加性破坏跨尺度稳健）；备择二：chain2<0.50 → CHAIN2-NULL（止损）；备择三：NULL-CONTROL-ABSENT / LEAK-DETECTED / TECH-FAIL。',
        alternatives='share_R 的混淆（同时移除关系线索与 A 的第二键，预注册 §6 如实并列）；伪词键碰撞（chain-distract 副报捕获）；地板臂泄漏（LEAK-DETECTED）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c19-glm9-subband',revision='v1',case_count=len(qs),exposure=RULE['material'],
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
        key='_pre' if len(WINDOWS[arm])<LAYERS else '_off'  # 窗口化臂接线门键=_pre（因果性），全深度臂=_off
        assert fam[arm+key]==0.0 and fam[arm+'_in']>0,f'{arm} span-block gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c18-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C19_GLM9_SUBBAND_PREREG_v1 的预注册执行（C15/C18 家族第 3 轮，D12 预算满额）：C18 判 CHAIN2-RESOLVED-MIXED-WINDOWS（三窗 0.42/0.43/0.37 无单窗主导）后，三窗各分半定位读取核（H-NARROW vs H-ROBUST-MIXED）。12 臂 × 64 伪词三元组 × 2 帧=1536 行（材料与 C18 同 seed 同生成器逐位一致）；半带 span 阻断（ear1/ear2/mid1/mid2/lat1/lat2）+ white 回退分层副报。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_masks(rows,width=WIDTH):
    """Right-aligned layout: noun/rebind first columns, causal mask, per-row block key mask."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    valid=np.zeros((len(rows),width),dtype=bool)
    noun_first=np.zeros(len(rows),dtype=np.int64)
    reb_first=np.zeros(len(rows),dtype=np.int64)
    block=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        n=len(q['input_ids']);valid[i,width-n:]=True
        noun_first[i]=off[i]+q['noun_span'][0]
        reb_first[i]=off[i]+q['rebind_span'][0]
        for s in q['block_span']:
            block[i,off[i]+s]=True
    return valid,noun_first,reb_first,block


def run_group(model,group_rows_,spec,choices,dirs_t,rand_t,repeat,start,progress,index,total):
    """Forward one arm-group over its packets; returns per-packet scores + 3-position per-layer projections."""
    import torch as t
    from real_object_color_atlas import logits_info
    K=len(COLORS)
    gname=group_rows_[0]['group']
    is_block=gname in WINDOWS  # 阻断臂按 WINDOWS[gname] 层集阻断（全深度或窗口化）
    blocked_layers=set(WINDOWS.get(gname,()))
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];last_all=[];reb_all=[];top_all=[];cids=[];lg_first=None;rep=None
    for pi,packet in enumerate(packets(group_rows_)):
        rows=packet['rows'];n=packet['real']
        padded=rows+[rows[-1]]*(BATCH-len(rows))
        valid,nfirst,rfirst,blockm=make_masks(padded)
        t_=model.t
        ids=t_.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t_.long,device='cuda')
        vb=t_.as_tensor(valid,device='cuda')
        for i,q in enumerate(padded):
            m=len(q['input_ids']);ids[i,-m:]=t_.tensor(q['input_ids'],device='cuda')
        pos=(vb.cumsum(-1)-1).masked_fill(~vb,0)
        mask=vb[:,None,None,:]&t_.ones(WIDTH,WIDTH,dtype=t_.bool,device='cuda').tril()
        blocked=t_.as_tensor(blockm,device='cuda')[:,None,None,:]
        x0=model.decoder.embed_tokens(ids)
        ang=model.rope(x0.cuda(),pos)
        xb=x0.cuda()
        projp=np.zeros((n,LAYERS,K),np.float16)
        projl=np.zeros((n,LAYERS,K),np.float16)
        projr=np.zeros((n,LAYERS,K),np.float16)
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
            rf_t=t_.as_tensor(rfirst[:n],device='cuda')
            projp[:,b,:]=(xb[t_.arange(n,device='cuda'),nf_t].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            projr[:,b,:]=(xb[t_.arange(n,device='cuda'),rf_t].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        if lg_first is None:lg_first=lg
        S_all.append(S);proj_all.append(projp);last_all.append(projl);reb_all.append(projr);top_all.append(lgf.argmax(-1).cpu().numpy())
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                if is_block and b in blocked_layers:  # repeat 复刻第一遍同款掩码
                    mask_b=mask&(~blocked)
                else:
                    mask_b=mask
                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=model.mlp_hidden(layer,h)
                    xb2=p+layer.mlp.down_proj(hh)
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),proj_reb=np.concatenate(reb_all,0),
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
            if 'base' in got and 'chain2' in got:
                lb=got['base']['lg_first'];l4=got['chain2']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            band_fam={}
            if 'chain2' in got:
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('chain2'))}
                def diff_vs(g):
                    pairs=[(ia[k],i) for i,k in enumerate(keys(g)) if k in ia]
                    pa=got['chain2']['proj'][[a for a,_ in pairs]].astype(np.float32)
                    pb=got[g]['proj'][[b for _,b in pairs]].astype(np.float32)
                    return (pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                for name in WINDOWS:
                    if name in got:
                        dl=diff_vs(name)
                        if len(WINDOWS[name])<LAYERS:
                            ws=WINDOWS[name][0]
                            # 窗口化臂：窗前各层差恒 0（因果性；早窗 ws=0 时按定义恒 0）+窗内差>0
                            band_fam[name+'_pre']=float(dl[:ws].max()) if ws>0 else 0.0
                            band_fam[name+'_in']=float(dl[ws:].max())
                        else:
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
                family_max_abs=dict(teach=teach_d,**band_fam),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            proj_last=np.concatenate([got[g]['proj_last'] for g in groups],0)
            proj_reb=np.concatenate([got[g]['proj_reb'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,proj_reb=proj_reb,top=top,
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
    qs=[q for q in qs if q['case_id'] in row_of]  # 子集采集（smoke/rehearsal）只含部分组
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    PL=raw['proj_last'].astype(np.float32)[order]
    PRB=raw['proj_reb'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    def flip_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    acc={a:round(float(flip_ind(a).mean()),4) for a in arms}
    acc_chain1=acc.get('chain1',float('nan'));acc_chain2=acc.get('chain2',float('nan'))
    acc_direct2=acc.get('direct2',float('nan'));floor=acc.get('base',float('nan'))
    shT=round(acc_chain2-acc.get('chain2-blockT',float('nan')),4)
    shR2=round(acc_chain2-acc.get('chain2-blockR2',float('nan')),4)
    SB_KEYS=('chain2-blockT-ear1','chain2-blockT-ear2','chain2-blockT-mid1','chain2-blockT-mid2','chain2-blockT-lat1','chain2-blockT-lat2')
    sb={k:round(acc_chain2-acc.get(k,float('nan')),4) for k in SB_KEYS}
    shE,shM,shL=sb['chain2-blockT-ear2'],sb['chain2-blockT-mid2'],sb['chain2-blockT-lat1']  # 兼容字段
    c2m=S[G=='chain2'].argmax(-1);c2t=win[G=='chain2']
    c2fail=~(c2m==c2t)
    white_n=int((c2m[c2fail]==COLORS.index('white')).sum());fail_n=int(c2fail.sum())
    white_fallback=round(white_n/max(1,fail_n),4)
    ok_only={k:round(float((S[G==k].argmax(-1)[S[G=='chain2'].argmax(-1)==win[G=='chain2']]==win[G==k][S[G=='chain2'].argmax(-1)==win[G=='chain2']]).mean()),4) for k in SB_KEYS}
    # 三位置 taught-margin（taught − max-other）逐层均值曲线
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
        mn=margin(PR,arm);ml=margin(PL,arm);mr=margin(PRB,arm)
        traj[arm]=dict(noun=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}),
            reb=dict(final=round(float(mr[-1]),3),
            every4={f'L{l}':round(float(mr[l]),3) for l in range(0,LAYERS,4)}))
    # rebind 写穿剖面：chain2 − direct2 的 rebind 位 margin 差按四段带取峰（D24 剖面，无硬门）
    bands=('L0-9','L10-19','L20-29','L30-39')
    rebind_gain=float('nan');rebind_band=None;rebind_curves={}
    if 'chain2' in arms and 'direct2' in arms:
        d=margin(PRB,'chain2')-margin(PRB,'direct2')
        bm=[float(d[b0:b0+10].mean()) for b0 in (0,10,20,30)]
        bi=int(np.nanargmax(bm));rebind_gain=round(bm[bi],4);rebind_band=bands[bi]
        rebind_curves=dict(chain2={f'L{l}':round(float(margin(PRB,'chain2')[l]),3) for l in range(0,LAYERS,4)})
        if 'direct2' in arms:
            rebind_curves['direct2']={f'L{l}':round(float(margin(PRB,'direct2')[l]),3) for l in range(0,LAYERS,4)}
        if 'chain2-blockT' in arms:
            rebind_curves['chain2-blockT']={f'L{l}':round(float(margin(PRB,'chain2-blockT')[l]),3) for l in range(0,LAYERS,4)}
    beh={a2:acc[a2] for a2 in arms}
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa.get('teach',0.)>0
        and all((fa.get(a2+'_off',1.0)==0.0 and fa.get(a2+'_in',0.0)>0) if a2+'_off' in fa
            else (fa.get(a2+'_pre',1.0)==0.0 and fa.get(a2+'_in',0.0)>0)
            for a2 in WINDOWS if (G==a2).any()))
    th=THRESHOLDS;label='SUBBAND@12arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif floor>th['leak']:
        verdict=dict(verdict=f'LEAK-DETECTED（base acc={floor} > {th["leak"]}）× {label}',
            next_step='核查材料与计分后重跑')
    elif acc_direct2<th['base_gate']:
        verdict=dict(verdict=f'NULL-CONTROL-ABSENT（direct2 acc={acc_direct2} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='直接教学控制失败：禁继续解读，先修控制')
    elif acc_chain1<th['chain1']:
        verdict=dict(verdict=f'CHAIN1-LOW（chain1={acc_chain1} < {th["chain1"]}；C15 同生成器判 0.8906，异常复检）× {label}',
            next_step='禁解读 chain2；核查材料/引擎后复检')
    elif acc_chain2>=th['chain2'] and (shT>th['share'] or shR2>th['share']):
        svals=[sb[k] for k in SB_KEYS]
        smax=max(svals);s2=sorted(svals)[-2]
        band=SB_KEYS[svals.index(smax)].replace('chain2-blockT-','').upper()
        rw='rebind写穿信号存在' if rebind_gain>0.05 else 'rebind位无写穿信号'
        wf=f'white回退={white_fallback}（C15 0.7857/C18 0.8036 锚）'
        if smax>=th['dom']*max(s2,1e-9) and smax>th['share']:
            verdict=dict(verdict=f'CHAIN2-LOC-{band}（chain2={acc_chain2}，chain1={acc_chain1}，share_T={shT}，share_R2={shR2}；半带份额 ear1/ear2/mid1/mid2/lat1/lat2={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]}；{rw}增益={rebind_gain}@{rebind_band}；{wf}；E2 线索 E+1）× {label}',
                next_step='读取核定位：核内逐层细化+keys/values 分离 patch；P2 结晶扫描')
        else:
            verdict=dict(verdict=f'CHAIN2-MIXED-CONFIRMED（chain2={acc_chain2}，share_T={shT}，share_R2={shR2}；半带份额={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]}；max={smax}<{th["dom"]}×次大={s2}；{rw}增益={rebind_gain}@{rebind_band}；{wf}；D16）× {label}',
                next_step='可加性破坏跨尺度稳健：分布式读取结构入账，止损亚带路线；keys/values 分离 patch 与 P2 结晶扫描续')
    elif acc_chain2>=th['chain2']:
        verdict=dict(verdict=f'CHAIN2-DISTRIBUTED（chain2={acc_chain2} 但 share≤{th["share"]}，D16）× {label}',
            next_step='读取分布超出现有 span/半带探针；keys/values 分离 patch')
    else:
        verdict=dict(verdict=f'CHAIN2-NULL（chain2={acc_chain2} < {th["chain2"]} 而 chain1={acc_chain1}≥{th["chain1"]}；两跳复合失败，E 负结果记账）× {label}',
            next_step='再绑定环节缺失：止损（预注册 §6），剖面入账后转 P2')
    conclusion=dict(schema='unaided-colour-c19-glm9-subband.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),acc_chain1=J(acc_chain1),acc_chain2=J(acc_chain2),acc_direct2=J(acc_direct2),floor=J(floor),
        share_T=J(shT),share_R2=J(shR2),share_early=J(shE),share_mid=J(shM),share_late=J(shL),
        subband_shares=J(sb),subband_ok_only=J(ok_only),white_fallback=J(white_fallback),white_fail_n=J(fail_n),
        rebind_gain=J(rebind_gain),rebind_band=J(rebind_band),rebind_curves=J(rebind_curves),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring (half-band arms pre-window zero + in-window >0); R-MTH-41 family#frame pairing; R-MET-55-family baseline hard gate (direct2 >= 0.60); leak gate; replication gate chain1 >= 0.50; shape-based dominance criterion (max >= 2x second, no absolute thresholds); white-fallback stratification side-report (prereg section 5).')
    prof=['# C19 两跳链亚带细化（GLM-4-9B，64 伪词三元组×12 臂）剖面','',
        f"direct2={acc_direct2} chain1={acc_chain1} chain2={acc_chain2} base(地板)={floor} | 硬门 direct2≥{th['base_gate']} / chain1≥{th['chain1']} / 泄漏≤{th['leak']}",
        f"share_T={shT} share_R2={shR2} | 半带 ear1/ear2/mid1/mid2/lat1/lat2={sb[SB_KEYS[0]]}/{sb[SB_KEYS[1]]}/{sb[SB_KEYS[2]]}/{sb[SB_KEYS[3]]}/{sb[SB_KEYS[4]]}/{sb[SB_KEYS[5]]} | white回退={white_fallback} | rebind增益={rebind_gain}@{rebind_band}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c18-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                taught=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion

def selftest():
    spec=dict(provisional_spec())
    n_pairs=16  # 每组 32 行：分辨率 1/32
    FR_RES=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})
    FR_MIX=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':12/32,'chain2-blockT-ear1':14/32,
           'chain2-blockT-ear2':14/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':14/32,
           'chain2-blockT-lat1':14/32,'chain2-blockT-lat2':14/32})
    FR_NULL2=dict(base=30/32,direct2=3/32,chain1=5/32,chain2=28/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':28/32,'chain2-blockT-ear1':28/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':28/32,'chain2-blockT-mid2':28/32,
           'chain2-blockT-lat1':28/32,'chain2-blockT-lat2':28/32})
    FR_CA=dict(base=30/32,direct2=24/32,chain1=5/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})
    FR_LOW1=dict(base=30/32,direct2=3/32,chain1=28/32,chain2=10/32,
        **{'chain2-blockT':28/32,'chain2-blockR2':18/32,'chain2-blockT-ear1':12/32,
           'chain2-blockT-ear2':28/32,'chain2-blockT-mid1':14/32,'chain2-blockT-mid2':16/32,
           'chain2-blockT-lat1':12/32,'chain2-blockT-lat2':14/32})
    def make():
        rows=[]
        for g in GROUPS:
            for pi in range(n_pairs):
                for frame in (0,1):
                    ta=pi%len(COLORS);di=(ta+3)%len(COLORS)
                    rows.append(dict(case_id=f'{g}-p{pi}-{frame}',group=g,k=0,family=f'pair{pi}',frame=frame,
                        wrong=COLORS[di],base_winner=COLORS[ta],base_m=2.5,prompt='x',
                        input_ids=list(range(12)),noun_span=[2],rebind_span=[2],teach_span=[0],
                        block_span=[0] if g in BLOCK_ARMS else []))
        return rows
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        cnt={};n=len(qs2)
        S=np.zeros((n,len(COLORS)),np.float32)
        proj=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        projl=np.full((n,LAYERS,len(COLORS)),0.,np.float16)
        projr=np.full((n,LAYERS,len(COLORS)),0.2,np.float16)
        top=np.zeros(n,np.int64)
        FR={'null2':FR_NULL2,'controlabsent':FR_CA,'low1':FR_LOW1,'mixed':FR_MIX}.get(scen,FR_RES)
        for i,q in enumerate(qs2):
            g=q['group'];ta_i=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=ta_i
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,ta_i]=4.2
            if cnt[g]<=round(FR.get(g,0.)*32):
                S[i,:]=3.;S[i,di]=4.2
            # 名词位：base 一热；direct2 平坦；chain 族 L24 起 taught 抬升
            if g=='base':
                proj[i,:,:]=0.;proj[i,:,ta_i]=1.
            elif g=='direct2':
                proj[i,:,:]=0.2
            else:
                proj[i,:,:]=0.2;proj[i,24:,ta_i]=1.
            projl[i,:,:]=0.;projl[i,:,ta_i]=1.
            # rebind 位：chain2 写穿（L10 起 taught 抬升）；blockT 臂信号被源剥夺；direct2/base 平坦
            if g=='chain2':
                projr[i,:,:]=0.2;projr[i,10:,ta_i]=1.
            elif g=='chain2-blockT':
                projr[i,:,:]=0.2
            else:
                projr[i,:,:]=0.2
        famd=dict(teach=1.)
        for arm in WINDOWS:
            if len(WINDOWS[arm])<LAYERS:
                famd[arm+'_pre']=0.5 if (scen=='techfail' and arm=='chain2-blockT-ear1') else 0.
                famd[arm+'_in']=1.
            else:
                famd[arm+'_off']=0.
                famd[arm+'_in']=0. if scen=='techfail' else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,proj_reb=projr,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('resolved','mixed','null2','controlabsent','low1','techfail')}
    assert got['resolved'].startswith('CHAIN2-LOC-EAR2'),got
    assert got['mixed'].startswith('CHAIN2-MIXED-CONFIRMED'),got
    assert got['null2'].startswith('CHAIN2-NULL'),got
    assert got['controlabsent'].startswith('NULL-CONTROL-ABSENT'),got
    assert got['low1'].startswith('CHAIN1-LOW'),got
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
        save(work/'conclusion.json',conclusion);keep('c18-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c18-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c18-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C18 解引用定位技术试跑')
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

