"""
Step C19a: surface-form invariance calibration (paraphrase/reorder) — baseline round, no
E-set credit. The colour line (P3763-3780) proved discrete attributes = shared direction
table + per-object pointer + context KV retrieval binding, but every prior experiment used
a SINGLE surface form. This round introduces the surface-form factor for the first time:
  F0 = "The {o} is {c}."            (plain listing, group order)
  F1 = "The {o} has a {c} colour."  (paraphrase)
  F2 = F0 sentences reversed        (reorder)
  Q  = "Question: What colour is the {o}? Answer: ___"
  A  = "Question: The colour of the {o} is ___"
96 singular nouns (hardcoded) x 6 colours (colour-line standard pool, all single tokens);
latin-square listing groups: 16 groups x 6 nouns, colour_idx=(j+g)%6 (each group has all 6
colours exactly once). 6 arms = 3 forms x 2 question styles, 96 rows/arm, 576 rows total.
The queried object appears in the question (addressing key); the answer colour word exists
only in the distant listing (KV retrieval). Readout = slot position, pool argmax.

Main judgement (preregistered, research/gpt5/docs/COLOUR_C19A_Q4_PARAFORM_PREREG_v1.md):
  MEANING-INVARIANT-FOUND: min acc(6 arms) >= 0.60 AND geom_gap = cos_same-content-cross-form
      - cos_diff-content-same-form >= 0.05 (per-arm centered, L2-normalized last-position
      hidden) -> meaning invariant at answer readout; freeze C19b causal round (cross-form
      content patching).
  FORM-DOMINANT-GEOMETRY: anchor passes but geom_gap < 0.05 -> surface form dominates the
      answer-position geometry; relative-encoding unsupported at this readout (E2-cue-level
      negative profile, recorded D16).
  NULL-BASELINE-ABSENT: min acc < 0.60.  TECH-FAIL: wiring gates.
Calibration rounds earn no E-set credit (prereg section 5; stop-loss: C19 budget = 3 rounds).
"""
import argparse
import hashlib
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
FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 4B 结构继承基底（acquisition 骨架）
MDL4=REPO/'models/hf/qwen3-4b'   # C8/C17b 同源 4B 快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
OUT = RESULT / 'unaided_colour_c19a_q4_paraform_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c19a_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c19a_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c19a_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c19a-q4-paraform.v1'
RUN = 'unaided-colour-c19a-q4-paraform-v1'
BATCH = 12
WIDTH = 192
LAYERS = 36  # Qwen3-4B
SEED = 2026120809
BOOT = 2000
CAP = 1200  # 576 行 @B12；C17b 标定外推 <150s；launch 门=smoke 秒数 < CAP*0.5
# 色彩线标准池（全部实测单 token，同 C17c 引擎口径）
COLORS = ['red', 'blue', 'green', 'yellow', 'black', 'white']
# 96 个单数名词（51 来自 C17b NOUNS + 45 扩充；只做 prompt 材料，不进计分池，允许多 token）
NOUNS = ('owner manager driver engine ticket garden window mirror handle package printer letter cabin door roof '
         'chair table lamp clock wallet camera laptop jacket notebook calendar curtain blanket pillow towel basket '
         'bottle plate fork cup tray pan pot bowl jar bag case folder pencil marker ruler gadget sensor cable motor '
         'pump valve apple banana grape lemon tiger rabbit panda eagle river bridge planet castle pepper pilot '
         'lawyer singer temple harbor compass hammer ladder violin spoon candle shell sword drum flag map brick '
         'stone leaf seed branch storm field forest island beach ocean valley fence gate stairs floor').split()
assert len(NOUNS) == 96 and len(set(NOUNS)) == 96
N_OBJ = 96
GROUP_SIZE = 6  # 16 列表组 × 每组 6 名词，拉丁方 colour_idx=(j+g)%6
assert N_OBJ % GROUP_SIZE == 0
FORMS = ('F0', 'F1', 'F2')
STYLES = ('q', 'a')
GROUPS = tuple(f'{f}{s}' for f in FORMS for s in STYLES)  # 6 臂
WINDOWS = {}
BLOCK_ARMS = ()
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 6 臂全覆 smoke/rehearsal（576 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c19a-q4-paraform.material.v1'
RAND_TAG = 'colour-c19a-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35,
                  t_geom=.05)

RULE = dict(
    question='(表层形式不变性校准轮，Qwen3-4B 纯基线) 颜色线已证离散属性=方向表+指针+KV 检索绑定，但既有实验全为单一表层形式。本轮首次引入形式因子：F0 原式/F1 润色 has-a-colour 式/F2 逆序重排 × Q/A 两问式 = 6 臂，行/臂=96 对象（拉丁方 16 组×6 名词，组内 6 色恰全），总 576 行。行为终点=6 臂 acc；几何主判=末位 hidden 逐臂去均值后 cos_same（同对象跨形式）− cos_diff（同形式同组跨对象）≥0.05 → MEANING-INVARIANT-FOUND（冻结 C19b 跨形式内容 patching 因果轮）；<0.05 → FORM-DOMINANT-GEOMETRY（E2 线索级负剖面，D16 如实入账）。锚硬门 min acc≥0.60 否则 NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。校准轮不占 E 名额；止损：C19 预算 3 轮（预注册 §5）。',
    material='96 单数名词（NOUNS 硬编码）× 6 色（COLORS 硬编码）；拉丁方：名词 j 属组 g=j//6，colour_idx=(j+g)%6，组内 6 色恰全。F0=The {o} is {c}.（组序）；F1=The {o} has a {c} colour.；F2=F0 句序逆排。Q 问式= Question: What colour is the {o}? Answer: ___；A 问式= Question: The colour of the {o} is ___。6 臂 × 96=576 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c19a-q4-paraform.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，36 层，C17b 同快照同引擎族）。因果可见性：答案色词仅在远处列表（KV 检索必需），问句含寻址对象词。',
    layout='6 组臂各自成组（每组 96 行），逐组批前向（批 12、宽 192）。无阻断臂（纯基线校准）。读出方向=6 色 token id 集 mean 输入嵌入行单位化（色彩线标准口径）。行为终点=末位池化 argmax==win。几何终点=末位 full hidden（fp16 保存）全局去均值 L2 归一后余弦（R-MTH-42：逐臂去均值有 +0.13 级正空偏，selftest 捕获后修正）：cos_same=同(对象,问式)跨形式对（F0F1/F0F2/F1F2）；cos_diff=同形式同列表组跨对象对（保守：组前缀残差抬高 cos_diff，门偏严）。双投影终点=问句对象位与末位各 36 层 × 6 色方向投影全曲线（D25）。',
    arms='6 臂：F0q/F0a/F1q/F1a/F2q/F2a（形式×问式全交叉）。R-MTH-41：行字段显式（group,noun_span,lgroup），同(对象,问式)跨形式 logits 差>0（F0F1、F0F2 × Q/A 四对，内容键配对禁索引直配）；布局同一性断言（同(对象,问式)问尾 ids 跨形式逐位相同；F2 与 F0 列表句多重集相等）。',
    endpoints='行为终点：6 臂 acc（argmax==win）+ 逐臂 margin。几何主判：geom_gap=mean(cos_same)−mean(cos_diff)（末位 hidden，全局去均值）。投影终点：问句对象位+末位逐层 6 色方向投影全曲线。锚硬门：min acc(6 臂)≥0.60（R-MET-55 族）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 576/576 逐位；每臂首包 repeat 前向逐位相等；四对跨形式 logits 最大差>0（R-MTH-41 内容键配对）；布局同一性断言（问尾逐位同源；F2/F0 列表句多重集相等）。锚硬门：min acc≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',
    main='acc 逐臂；margin 逐臂；geom_gap=mean(cos_same)−mean(cos_diff)（主判）。主判：anchor≥0.60 且 geom_gap≥0.05 → MEANING-INVARIANT-FOUND；anchor≥0.60 且 geom_gap<0.05 → FORM-DOMINANT-GEOMETRY；anchor<0.60 → NULL-BASELINE-ABSENT。形式剖面：acc/margin 随 F0/F1/F2 分布（副报）；问式剖面 Q vs A（副报）。',
    verdict='1 技术门未过→TECH-FAIL。2 锚硬门败→NULL-BASELINE-ABSENT（禁解读 geom_gap）。3 FORM-DOMINANT-GEOMETRY（E 记 NULL，D16 剖面档：表层形式主导读出位几何，相对编码假设在该读出位不支持；C19b 不得假设意义不变量，先定位形式分量来源）。4 MEANING-INVARIANT-FOUND→校准轮不占 E 名额（预注册声明），产出=6 臂 acc+geom_gap+形式剖面；因果轮（C19b：跨形式内容 patching——把 F0 的对象-色绑定 KV 读数投递到 F2 问句，检验绑定算子的形式不变性）凭本轮冻结。判决后不调阈值；修订仅预注册追加。止损：C19 校准+因果预算 3 轮用尽即挂起通道（预注册 §5 明示）。',
    power='96 对象（n=96/臂）。acc 门 0.60 处 MDE≈0.10（α=.05 双侧 power=.80，D19/D23 报告）；几何门为配对连续量（余弦），n_same=576、n_diff=1440，0.05 gap 配对功效 >0.95。576 行 @B12 折算 <150s；CAP=1200s（launch 门=smoke 秒数<600s）。smoke=rehearsal=全部 6 臂（门全 exercised）。',
    scope='只检验 96 名词 × 6 色、英文单语、3 形式 × 2 问式、Qwen3-4B 单模型；校准轮无因果主张、不占 E 名额（预注册声明）；不检验自由生成润色、句法复杂重排、多句条件排序（C19c 后续轮候选）；不跨模型族（D10/D22）。止损条款为预注册明示（§5），非事后追加。E 集记账见 verdict。')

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


def colour_of(j,g):
    return COLORS[(j+g)%6]

def listing_sentences(form,g,j_lo):
    """Sentences of listing group g (nouns j_lo..j_lo+5) under surface form; returns (zh-free) strings."""
    out=[]
    for jj in range(j_lo,j_lo+GROUP_SIZE):
        c=colour_of(jj,g)
        if form=='F0':
            out.append(f'The {NOUNS[jj]} is {c}.')
        elif form=='F1':
            out.append(f'The {NOUNS[jj]} has a {c} colour.')
        else:
            out.append(f'The {NOUNS[jj]} is {c}.')
    if form=='F2':
        out=out[::-1]
    return out

def question_tail(style,o):
    if style=='q':
        return f' Question: What colour is the {o}? Answer: ___'
    return f' Question: The colour of the {o} is ___'

def build_material(dest):
    # Deterministic surface-form calibration material; 6 arms x 96 nouns.
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rows=[]
    n_groups=N_OBJ//GROUP_SIZE
    for gname in GROUPS:
        form=gname[:2];style=gname[2]
        for ni in range(N_OBJ):
            g=ni//GROUP_SIZE;j_lo=g*GROUP_SIZE
            c=colour_of(ni,g)
            listing=' '.join(listing_sentences(form,g,j_lo))
            prompt=listing+question_tail(style,NOUNS[ni])
            ids=enc(tok,prompt)
            def find_last(sub):
                for st in range(len(ids)-len(sub),-1,-1):
                    if ids[st:st+len(sub)]==sub:
                        return st
                return None
            obj_ids=enc(tok,f' {NOUNS[ni]}')
            src=find_last(obj_ids)
            assert src is not None,(gname,ni)
            assert len(ids)<=WIDTH-2,(gname,ni,len(ids))
            wrong=colour_of(ni+1,g)  # 接口兼容字段（case_results 用）；主判只用 win
            cid=hashlib.sha256(f'{MATERIAL_TAG}|{gname}|{ni}'.encode()).hexdigest()[:12]
            rows.append(dict(source=MATERIAL_TAG,group=gname,k=0,id=len(rows),family=f'n{ni}',noun=NOUNS[ni],
                lgroup=g,style=style,form=form,frame=0,wrong=wrong,base_winner=c,base_m=2.5,conflict='',
                prompt=prompt,input_ids=list(ids),
                noun_span=list(range(src,src+len(obj_ids))),teach_span=list(range(src,src+len(obj_ids))),
                pp_span=[],block_span=[],
                case_id=cid,n_tok=len(ids)))
    assert len(rows)==len(GROUPS)*N_OBJ
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：同(对象,问式)问尾 ids 跨形式逐位相同；F2 与 F0 列表句多重集相等
    from tokenizers import Tokenizer as T2
    tok2=T2.from_file(str(MDL4/'tokenizer.json'))
    tail_of={}
    for r in rows:
        tail=tok2.encode(r['prompt'][r['prompt'].rindex('Question:'):]).ids
        key=(r['family'],r['style'])
        if key in tail_of:
            assert tail_of[key]==tail,('tail mismatch',key)
        tail_of[key]=tail
    for g in range(n_groups):
        j_lo=g*GROUP_SIZE
        s0=listing_sentences('F0',g,j_lo);s2=listing_sentences('F2',g,j_lo)
        assert sorted(s0)==sorted(s2) and s0!=s2,('reorder multiset',g)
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
    names=['tests/glm5/kv_bf_qwen4.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c17b_q4_agrcalib_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C19A_Q4_PARAFORM_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}
def power():
    return dict(unit='96 nouns per arm (6 arms)',per_arm=96,
        gate='acc anchor 0.60: MDE~0.10 (alpha=.05 two-sided, power=.80); geom gap 0.05 paired power>0.95 (n_same=576, n_diff=1440)',
        mde_note='MDE reported before entry (D19/D23); anchor gate min acc(6 arms)>=0.60 (R-MET-55 family)')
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
        block_layers=dict(windows={},rule='no blocking arms in C19a (pure baseline calibration)'),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
        layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())
def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','润色'),('q','重排'),('q','形式不变'),('q','改写')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('C13-4B',FIXED),('C17b',RESULT/'unaided_colour_c17b_q4_agrcalib_v1'),
                    ('C17c',RESULT/'unaided_colour_c17c_q14_agrcalib_v1')):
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
    assert len(qs)==len(GROUPS)*N_OBJ and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='C19a 表层形式不变性校准轮：原式/润色/逆排 × Q/A 问式（纯基线，意义不变量首次正面检验）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H_MEANING-INVARIANT，相对编码核心预测）：6 臂 acc≥0.60 且 geom_gap≥0.05 → MEANING-INVARIANT-FOUND（读出位几何按内容组织、跨形式不变，C19b 跨形式内容 patching 因果检验）；备择一（H_FORM-DOMINANT）：acc≥0.60 但 geom_gap<0.05 → 表层形式主导读出位几何（E2 线索级负剖面）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',
        alternatives='意义不变量 vs 形式主导几何（主设计）；行为形式不变性 vs 几何形式不变性分离（副报）；逐形式/逐问式剖面（副报）；基线漂移（R-MET-55 族硬门）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c19a-q4-paraform',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers','last_hidden'],boundary=RULE['arms']+' '+RULE['endpoints'])),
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
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    fam=st['family_max_abs']
    for pair in ('F0F1','F0F2'):
        for s in STYLES:
            assert fam[f'{pair}{s}_dirdiff']>0,f'{pair}{s} form-manipulation gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c19a-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C19A_Q4_PARAFORM_PREREG_v1 的预注册执行（校准轮，不占 E 名额，内置止损条款）：颜色线首次引入表层形式因子，意义不变量（相对编码核心预测）首次正面检验。6 臂 × 96=576 行。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)
def make_masks(rows,width=WIDTH):
    """Right-aligned layout: queried-object column, causal mask, and per-row block key mask."""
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
    """Forward one arm-group over its packets; returns per-packet scores + projections + last hidden."""
    import torch as t
    from real_object_color_atlas import logits_info
    K=len(COLORS)
    gname=group_rows_[0]['group']
    is_block=gname in WINDOWS  # 本轮无阻断臂；接口保留与 C17c 同构
    blocked_layers=set(WINDOWS.get(gname,()))
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];last_all=[];top_all=[];lh_all=[];cids=[];lg_all=[];rep=None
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
            # 双位置捕获：末位（行为决策位）同行同层投影
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        lg_all.append(lg)  # 跨 packet 收集：接线门需全行 logits 与 case_ids 对齐（C17c 修复沿用）
        S_all.append(S);proj_all.append(projp);last_all.append(projl)
        top_all.append(lgf.argmax(-1).cpu().numpy())
        lh_all.append(xb[:n,-1].float().cpu().numpy().astype(np.float16))  # 几何主判数据：末位 full hidden
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                if is_block and b in blocked_layers:  # repeat 必须复刻第一遍的同款掩码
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
        proj_last=np.concatenate(last_all,0),lh=np.concatenate(lh_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=t.cat(lg_all,0),rep=rep)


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
            # colour readout directions from input-embedding rows (line-standard, self-contained)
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
            # 接线门（R-MTH-41）：同(对象,问式)跨形式 logits 最大差 >0（F0F1、F0F2 × Q/A 四对，内容键配对）
            qof={q['case_id']:q for q in qs}
            def keys(g):
                return [qof[c]['family']+'#'+qof[c]['style'] for c in got[g]['case_ids']]
            famdiff={}
            for pair in (('F0','F1'),('F0','F2')):
                for s in STYLES:
                    ga,gb=f'{pair[0]}{s}',f'{pair[1]}{s}'
                    if ga not in got or gb not in got:
                        continue
                    ia={k:i for i,k in enumerate(keys(ga))}
                    pairs=[(ia[k],i) for i,k in enumerate(keys(gb)) if k in ia]
                    aa=[x for x,_ in pairs];bb=[y for _,y in pairs]
                    d=(got[ga]['lg_first'][aa].float()-got[gb]['lg_first'][bb].float()).abs()
                    famdiff[f'{pair[0]}{pair[1]}{s}_dirdiff']=float(d.max())
            for g in got:got[g]['lg_first']=None  # 全行 logits 仅接线门使用，用毕即释（显存预算）
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]  # roundtrip 只对实际采集的行计
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,
                family_max_abs=famdiff,
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            proj_last=np.concatenate([got[g]['proj_last'] for g in groups],0)
            lh=np.concatenate([got[g]['lh'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,last_hidden=lh,top=top,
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
    LH=raw['last_hidden'].astype(np.float32)[order] if 'last_hidden' in raw else None
    G=np.array([q['group'] for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    def acc_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    acc={a:round(float(acc_ind(a).mean()),4) for a in arms}
    def conf_margin(g):
        X=S[G==g]
        w=win[G==g]
        mask=np.ones_like(X,dtype=bool);mask[np.arange(len(X)),w]=False
        return X[np.arange(len(X)),w]-np.where(mask,X,-np.inf).max(-1)
    margins={a:round(float(conf_margin(a).mean()),4) for a in arms}
    # 几何主判：末位 hidden 逐臂去均值 L2 归一后余弦
    geom=dict(cos_same=None,cos_diff=None,gap=None,n_same=0,n_diff=0)
    if LH is not None:
        # 全局去均值（R-MTH-42 教训：逐臂去均值使同臂 cos_diff 对带负偏、跨臂 cos_same 对无偏，
        # 产生 +0.13 级正空偏——selftest formdom 场景捕获后修正为全局去均值，空偏对称归零）
        X=LH.astype(np.float64)
        X=X-X.mean(0,keepdims=True)
        nrm=np.linalg.norm(X,axis=1,keepdims=True)
        H=X/np.where(nrm<1e-8,1.,nrm)
        cos_same=[]
        style_of=np.array([q['style'] for q in qs])
        fam_of=np.array([q['family'] for q in qs])
        for s in STYLES:
            maps={}
            for v in ('0','1','2'):
                arm=f'F{v}{s}'
                if arm in arms:
                    maps[arm]={fam_of[i]:i for i in range(len(qs)) if G[i]==arm}
            if len(maps)<2:
                continue
            arm_lists=list(maps.keys())
            for xa in range(len(arm_lists)):
                for xb in range(xa+1,len(arm_lists)):
                    common=maps[arm_lists[xa]].keys()&maps[arm_lists[xb]].keys()
                    for k in common:
                        v1=H[maps[arm_lists[xa]][k]];v2=H[maps[arm_lists[xb]][k]]
                        if np.linalg.norm(v1)>1e-8 and np.linalg.norm(v2)>1e-8:
                            cos_same.append(float(v1@v2))
        cos_diff=[]
        lgroup_of=np.array([q['lgroup'] for q in qs])
        for a in arms:
            idx=[i for i in range(len(qs)) if G[i]==a]
            byg={}
            for i in idx:
                byg.setdefault(lgroup_of[i],[]).append(i)
            for g_,rows_ in byg.items():
                for x in range(len(rows_)):
                    for y in range(x+1,len(rows_)):
                        cos_diff.append(float(H[rows_[x]]@H[rows_[y]]))
        if cos_same and cos_diff:
            geom=dict(cos_same=round(float(np.mean(cos_same)),4),cos_diff=round(float(np.mean(cos_diff)),4),
                gap=round(float(np.mean(cos_same))-float(np.mean(cos_diff)),4),
                n_same=len(cos_same),n_diff=len(cos_diff))
    anchor=min(acc[a] for a in arms) if arms else float('nan')
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        w=win[G==g]
        return (np.take_along_axis(X,w[:,None,None],axis=2)).mean(0).squeeze(-1)
    traj={}
    for arm in arms:
        mn=margin(PR,arm);ml=margin(PL,arm)
        traj[arm]=dict(noun=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}))
    beh={a2:dict(acc=acc[a2],margin=margins[a2]) for a2 in arms}
    fa=tech['family_max_abs']
    def style_present(s):
        return (G==f'F0{s}').any() and (G==f'F1{s}').any() and (G==f'F2{s}').any()
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and all(fa.get(k,0.)>0 for k in [f'F0F1{s}_dirdiff' for s in STYLES if style_present(s)]
                                        +[f'F0F2{s}_dirdiff' for s in STYLES if style_present(s)]))
    th=THRESHOLDS;label='PARAFORM-CALIB@6arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif not (anchor>=th['base_gate']):
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（六臂锚 min acc={anchor} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='测量口径不成立：禁解读 geom_gap，先修材料/计分')
    elif geom['gap'] is None or geom['gap']<th['t_geom']:
        verdict=dict(verdict=f'FORM-DOMINANT-GEOMETRY（锚过 acc={acc}，geom_gap={geom["gap"] if geom["gap"] is not None else "null"}<{th["t_geom"]}，cos_same={geom["cos_same"]} cos_diff={geom["cos_diff"]}）× {label}',
            next_step='行为成立但读出位几何由表层形式主导：相对编码假设在该读出位不支持（E 记 NULL，D16 剖面档）；C19b 不得假设意义不变量，先定位形式分量来源（问尾/列表前缀分解）')
    else:
        verdict=dict(verdict=f'MEANING-INVARIANT-FOUND（锚过 acc={acc}，geom_gap={geom["gap"]}≥{th["t_geom"]}，cos_same={geom["cos_same"]} vs cos_diff={geom["cos_diff"]}，n_same={geom["n_same"]} n_diff={geom["n_diff"]}）× {label}',
            next_step='校准轮不占 E 名额：按预注册冻结 C19b 因果轮（跨形式内容 patching——把 F0 的对象-色绑定 KV 读数投递到 F2 问句，检验绑定算子的形式不变性）；意义不变量获正面证据，相对编码假设支持')
    conclusion=dict(schema='unaided-colour-c19a-q4-paraform.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),margins=J(margins),anchor_acc=J(anchor),geometry=J(geom),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-41 wiring assertions (4 cross-form pairs logits diff >0, family#style content-key pairing); R-MET-55-family anchor gate min acc>=0.60; stop-loss clause preregistered (C19 budget = 3 rounds then channel suspended); calibration round earns no E-set credit.')
    prof=['# C19a 表层形式不变性校准轮（Qwen3-4B，F0/F1/F2 × Q/A，96 对象=96/臂）剖面','',
        f"anchor min acc={anchor}（硬门 ≥{th['base_gate']}）  acc: "+" ".join(f"{k}={v}" for k,v in acc.items()),
        f"geom_gap={geom['gap']}（门 ≥{th['t_geom']}）  cos_same={geom['cos_same']}（n={geom['n_same']}）  cos_diff={geom['cos_diff']}（n={geom['n_diff']}）",
        f"margin: "+" ".join(f"{k}={v}" for k,v in margins.items()),
        '',f"判决：{verdict['verdict']}",'']
    (out/'c19a-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),
                lgroup=int(q['lgroup']),form=str(q['form']),style=str(q['style']),
                win=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion
def selftest():
    spec=dict(provisional_spec())
    n_o=12;n_f=None  # 12 对象 → 2 组×6；每臂 12 行
    K=len(COLORS)
    H_DIM=64  # 合成 hidden 维度
    # R-MTH-42：四档判决全覆盖 + 门键名对照（F0F1{q,a}_dirdiff / F0F2{q,a}_dirdiff 与 acquire 汇总键一致）。
    # invariant: acc=1 且 geom_gap≈1；formdom: acc=1 且 geom_gap≈0；nullbase: acc=0；techfail: F0F1q_dirdiff=0。
    def make():
        rows=[]
        for gname in GROUPS:
            form=gname[:2];style=gname[2]
            for ni in range(n_o):
                g=ni//6
                rows.append(dict(case_id=f'{gname}-n{ni}',group=gname,k=0,family=f'n{ni}',noun=NOUNS[ni],
                    lgroup=g,style=style,form=form,frame=0,
                    wrong=COLORS[(ni+1)%6],base_winner=colour_of(ni,g),base_m=2.5,prompt='x',conflict='',
                    input_ids=list(range(12)),noun_span=[2],teach_span=[2],pp_span=[],
                    block_span=[]))
        return rows
    def obj_vec(ni):
        v=np.zeros(H_DIM);v[(ni*7)%H_DIM]=1.;v[(ni*7+1)%H_DIM]=.5
        return v
    def form_vec(form):
        v=np.zeros(H_DIM);v[{'F0':10,'F1':20,'F2':30}[form]]=1.
        return v
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make();n=len(qs2)
        S=np.zeros((n,K),np.float32)
        proj=np.full((n,LAYERS,K),0.2,np.float16)
        projl=np.full((n,LAYERS,K),0.2,np.float16)
        top=np.zeros(n,np.int64)
        LH=np.zeros((n,H_DIM),np.float16)
        rng=np.random.default_rng(7)
        for i,q in enumerate(qs2):
            wi=COLORS.index(q['base_winner'])
            top[i]=wi
            if scen=='nullbase':
                S[i,:]=3.;S[i,(wi+1)%K]=3.2
            else:
                S[i,:]=3.;S[i,wi]=4.2
            ni=int(q['family'][1:])
            if scen=='formdom':
                vec=rng.normal(scale=1.0,size=H_DIM)  # 纯行独立噪声：cos_same≈cos_diff≈0，gap≈0
                LH[i]=vec.astype(np.float16)
            else:
                vec=obj_vec(ni)*1.0+form_vec(q['form'])*0.1+rng.normal(scale=0.01,size=H_DIM)
                LH[i]=vec.astype(np.float16)
        famd={}
        for pair in ('F0F1','F0F2'):
            for s in STYLES:
                famd[f'{pair}{s}_dirdiff']=0. if (scen=='techfail' and pair=='F0F1' and s=='q') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,last_hidden=LH,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('invariant','formdom','nullbase','techfail')}
    assert got['invariant'].startswith('MEANING-INVARIANT-FOUND'),got
    assert got['formdom'].startswith('FORM-DOMINANT-GEOMETRY'),got
    assert got['nullbase'].startswith('NULL-BASELINE-ABSENT'),got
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
        save(work/'conclusion.json',conclusion);keep('c19a-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c19a-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c19a-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C19a 表层形式校准技术试跑')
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
