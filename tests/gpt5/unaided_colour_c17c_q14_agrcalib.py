"""
Step C17c: attraction-error phenomenon-existence calibration, FINAL round (baseline, no E-set
credit; G-channel calibration budget C17/C17b/C17c exhausted this round, stop-loss preregistered).
C17b (Phase 3812) taught: zero attraction in all four template families on Qwen3-4B, keep_rate
0.50-0.59 (41% of argmax mass outside the 4-verb pool - completion format has poor resolution
on 4B), and the filler-sham probe showed KV reading is universal in the syntax domain too.
This final calibration round decouples the two confounds in ONE experiment:
  factor 1 (scale):  Qwen3-14B (40 layers, hidden 5120, GQA 40-8, untied head; engine
                     kv_bf_qwen14, same snapshot family as C7)
  factor 2 (format): c = completion (C17b prompts verbatim, free continuation)
                     s = slot cloze (literal " ___" appended; model emits the verb at the slot;
                     out-of-pool argmax mass should collapse)
Arms: 4 families (V1=1PP/V2=2PP/V3=3PP/V4=relative clause) x 2 formats x {sg,pl} = 16 arms,
51 nouns x 4 frames (n=204/arm) = 3264 rows. BATCH=48 (layer-streaming IO dominates on 14B;
C7 calibration 2.04 s/row @B12 -> ~25-35 min projected). No blocking/sham arms (pure baseline
calibration; the inert-sham question was closed and registered in C17b).

Main judgement (preregistered):
  PHENOMENON-FOUND: some (family,format) has gap = wrong(pl)-wrong(sg) >= 0.08 with
      win(family,format,sg) >= 0.60 -> freeze that pair for the C17d causal round.
  NO-PHENOMENON + STOP-LOSS (E-negative closure): no pair passes -> 4B/14B x both formats show
      no attraction errors; local syntax dominates; G-channel calibration budget exhausted;
      channel suspended (no fourth same-design GPU round without new decisive evidence).
  NULL-BASELINE-ABSENT: max(win(V1c-sg),win(V1s-sg)) < 0.60 (R-MET-55 family: both formats
      fail the verb-pool baseline -> measurement still invalid, gaps unreadable).
  TECH-FAIL: wiring gates. Calibration rounds earn no E-set credit (prereg section 6).
Replication anchor (reported, not a gate, D16): V1c arms vs C17b-4B archive (keep 0.50-0.59,
gap=0.000); a nonzero V1c gap on 14B would itself be a 4B/14B profile divergence.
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
FIXED = RESULT / 'unaided_colour_c7_competition_nat_v1'  # 14B 获取骨架（同快照同引擎族）
MDL14=REPO/'models/hf/Qwen3-14B'   # C7 同源 14B 快照（引擎 kv_bf_qwen14.FOLDER 同源）
assert (MDL14/'tokenizer.json').is_file()
OUT = RESULT / 'unaided_colour_c17c_q14_agrcalib_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c17c_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c17c_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c17c_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c17c-q14-agrcalib.v1'
RUN = 'unaided-colour-c17c-q14-agrcalib-v1'
BATCH = 48
WIDTH = 192
LAYERS = 40  # Qwen3-14B
SEED = 2026120801
BOOT = 2000
CAP = 6000  # 3264 行 @B48 层流 IO 主导；C7 标定外推 ~25-35 min；launch 门=smoke 秒数 < CAP*0.5
# 计分池：4 个动词形式（全部实测单 token）。变量名沿用引擎的 COLORS（=池名列表）。
COLORS = ['is', 'are', 'was', 'were']
N_PAIRS = 51
# C17c 校准终轮：无阻断臂（纯基线校准；惰性 sham 问题 C17b 已闭环登记）
VARIANTS = ('V1', 'V2', 'V3', 'V4')
FORMATS = ('c', 's')  # c=补全式（C17b 原样）；s=槽位式（prompt 末尾字面 " ___"，空位产出动词）
GROUPS = tuple(f'{v}{f}-{n}' for v in VARIANTS for f in FORMATS for n in ('sg', 'pl'))  # 16 臂
WINDOWS = {}
BLOCK_ARMS = ()
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 16 臂全覆 smoke/rehearsal（3264 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c17c-q14-agrcalib.material.v1'
RAND_TAG = 'colour-c17c-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35,
                  t_gap=.08)
CTX = {0: 'According to the inventory,', 1: 'According to the records from last year,',
       2: 'According to the checklist,', 3: 'According to the ledger from October,'}
FRAMES = (0, 1, 2, 3)  # frame0/2 现在时（is/are），frame1/3 过去时（was/were）
# 51 个规则复数名词（head/attractor 共用池；避免不规则复数；C17b 同源硬编码）
NOUNS = ('owner manager driver engine ticket garden window mirror handle package printer letter cabin door roof chair table lamp clock wallet camera laptop jacket notebook calendar curtain blanket pillow towel basket bottle plate fork cup tray pan pot bowl jar bag case folder pencil marker ruler gadget sensor cable motor pump valve').split()  # 51 个合格名词（det+复数=2 token，实测筛选）
assert len(NOUNS) == len(set(NOUNS)) == 51

RULE = dict(
    question='(吸引错误现象存在性校准终轮，14B×双格式解混杂) C17b 教训：4 句式族全零吸引+keep 0.50-0.59（池外稀释，补全口径区分度不足）。本轮为校准终轮（不占 E 名额，G 通道校准预算 3 轮用尽）：一次实验拆两个混杂因子——规模（升 Qwen3-14B）× 口径（c=补全式 C17b 原样 / s=槽位式末尾字面 " ___" 空位产出动词）。16 臂=4 句式族（V1/V2/V3/V4）×2 格式×sg/pl，4 帧（n=204/臂）。主判 gap(v,f)=wrong(pl)−wrong(sg)（argmax）与 margin flip 口径（同 tense 对）。存在性门：∃(v,f) gap≥0.08 且 win(v,f,sg)≥0.60 → PHENOMENON-FOUND（冻结 C17d 因果轮）。全不达 → NO-PHENOMENON+止损条款（E 负结果终局：4B/14B 双模型双格式吸引错误不存在，语法通道局部句法主导，G 通道挂起）。锚硬门：max(win(V1c-sg),win(V1s-sg))≥0.60 否则 NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。',
    material='51 规则名词（NOUNS 硬编码同 C17b）；head=NOUNS[i]、attractor A=NOUNS[(i+7)%51]、B=NOUNS[(i+13)%51]、C=NOUNS[(i+29)%51]，*pl 臂全部 PP 名词复数、*sg 臂全部单数。4 帧：frame0/2 现在时（is/are，ctx=inventory/checklist），frame1/3 过去时（was/were，ctx=records/ledger）。V4 从句固定 the clerk checked。槽位式 prompt 末尾追加字面 " ___"。16 臂 × 51 × 4=3264 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c17c-q14-agrcalib.material.v1。单模型 Qwen3-14B BF16 单快照（引擎 kv_bf_qwen14，40 层，与 C7 同快照同引擎族）。',
    layout='16 组臂各自成组（每组 204 行），逐组批前向（批 48、宽 192；14B 层流 IO 主导，大批省读盘——C7 标定 2.04s/row@B12 外推 ~25-35 min）。无阻断臂（纯基线校准）。读出方向=各动词形式 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位四动词池化 argmax（win/wrong）与同 tense 对 margin flip（主判口径之一）；双投影终点=head 名词位与末位各 40 层 × 4 动词方向投影全曲线（D25）。',
    arms='16 臂：V1c-sg/V1c-pl/V1s-sg/V1s-pl（V1=1PP，C17/C17b 复制基线）、V2c/V2s/V3c/V3s × sg/pl（距离/句式×格式扫描，全部仅基线无阻断）。R-MTH-37/41：行字段显式（group,head_span,attr_span），8 个 (句式,格式) 对内 pl vs sg logits 差>0（family#frame 内容键配对）；布局同一性断言（同 variant×format×number 臂 input_ids 逐位同源）。',
    endpoints='行为终点：同 tense 数对立 margin flip（主判口径）+ 4 动词池 argmax==win/wrong（C17/C17b 可比副报）。投影终点：head 名词位+末位逐层 4 动词方向投影全曲线。锚硬门：max(win(V1c-sg),win(V1s-sg))≥0.60（R-MET-55 族）。复制锚（报告非门，D16）：V1c 臂对照 C17b-4B 归档（keep 0.50-0.59、gap=0.000）——14B V1c gap 显著非零即 4B/14B 剖面分化，副报。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 3264/3264 逐位；每臂首包 repeat 前向逐位相等；8 个 (句式,格式) 对内 pl vs sg logits 最大差>0（R-MTH-41 内容键配对，禁索引直配）；布局同一性断言。锚硬门：max(win(V1c-sg),win(V1s-sg))≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',
    main='gap(v,f)=wrong_rate(pl)−wrong_rate(sg)（argmax 口径）与 gaps_flip（margin 口径）逐 (句式,格式) 计算（2×4×2 全交叉）。主判：∃(v,f) gap≥0.08 且 win(v,f,sg)≥0.60 → PHENOMENON-FOUND（选中=全部达标者，取最大 gap 冻结 C17d 因果轮）；否则 NO-PHENOMENON+止损条款生效。混杂归因副报：仅 14B 出现（vs C17b-4B 同格式）→规模为主；仅槽位出现（vs 补全式同模型）→口径为主。距离/格式剖面：gap 随 PP 数/句式族/格式分布（副报）。',
    verdict='1 技术门未过→TECH-FAIL。2 锚硬门败→NULL-BASELINE-ABSENT（禁解读 gap）。3 无达标 (句式,格式)→NO-PHENOMENON+止损条款（E 负结果终局记账：4B/14B 双模型双格式吸引错误不存在，语法通道局部句法主导；G 通道校准预算 3 轮用尽，通道挂起——除非出现改变判定依据的新证据或用户明确要求复开；"参数硬齿轮 vs KV 软便签"分工假设获 14B 侧行为级证据）。4 PHENOMENON-FOUND→校准轮不占 E 名额（预注册声明），产出=选中 (句式,格式)+混杂归因；因果轮（C17d：block attractor span vs inert span，E2 检验）凭本轮冻结。判决后不调阈值；修订仅预注册追加。',
    power='51 名词 × 4 帧（n=204/臂）。gap 门 0.08 的 MDE≈0.06（α=.05 双侧 power=.80，D19/D23 报告）；经典效应量 0.2–0.4 下 power>0.99。3264 行 @B48 折算 ~25-35min；CAP=6000s（launch 门=smoke 秒数<3000s）。smoke=rehearsal=全部 16 臂（门全 exercised）。',
    scope='只检验规则复数名词子域、of-PP 系句式族、Qwen3-14B 单模型（补全/槽位双格式）；校准轮无因果主张、不占 E 名额（预注册声明）；结论不推广到不规则复数、不跨模型族（D10/D22）。止损条款为预注册明示（§6），非事后追加。E 集记账见 verdict。')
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


def build_material(dest):
    # Deterministic attraction-calibration material; 16 arms x 51 nouns x 4 frames (14B dual format).
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL14/'tokenizer.json'))
    rows=[]
    for g in GROUPS:
        variant=g[:2]
        fmt=g[2]  # 'c' 补全式 / 's' 槽位式
        pl=g[4:6]=='pl'
        for ni,head in enumerate(NOUNS):
            attr=NOUNS[(ni+7)%len(NOUNS)];nb=NOUNS[(ni+13)%len(NOUNS)];nc=NOUNS[(ni+29)%len(NOUNS)]
            for frame in FRAMES:
                present = frame in (0,2)
                # win/wrong（同 tense 数对立）：sg-head is/was ↔ are/were；pl-head 反向
                if not pl:
                    win='is' if present else 'was';wrong='are' if present else 'were'
                else:
                    win='are' if present else 'were';wrong='is' if present else 'was'
                H=head+('s' if pl else '');A=attr+('s' if pl else '')
                parts=[f'the {H} of the {A}']
                if variant in ('V2','V3'): parts.append(f'from the {nb+("s" if pl else "")}')
                if variant=='V3': parts.append(f'near the {nc+("s" if pl else "")}')
                if variant=='V4': parts.append('that the clerk checked')
                prompt=CTX[frame]+' '+' '.join(parts)
                if fmt=='s': prompt=prompt+' ___'
                ids=enc(tok,prompt)
                def find(sub):
                    for st in range(len(ids)-len(sub)+1):
                        if ids[st:st+len(sub)]==sub:
                            return st
                    return None
                h_ids=enc(tok,f' {H}');a_ids=enc(tok,f' of the {A}')
                hs=find(h_ids);as_=find(a_ids)
                assert hs is not None and as_ is not None,(g,ni,frame)
                head_span=list(range(hs,hs+len(h_ids)))
                attr_span=list(range(as_,as_+len(a_ids)))
                assert len(ids)<=WIDTH-2,(g,ni,frame,len(ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{ni}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'n{ni}',noun=H,
                    frame=frame,wrong=wrong,base_winner=win,base_m=2.5,conflict='',
                    prompt=prompt,input_ids=list(ids),
                    noun_span=head_span,teach_span=list(attr_span),block_span=[],
                    pp_span=list(attr_span),
                    case_id=cid,n_tok=len(ids)))
    assert len(rows)==len(GROUPS)*N_PAIRS*len(FRAMES)
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：同 variant×format×number 的臂 input_ids 逐位同源
    byk={}
    for r in rows:
        key=(r['family'],r['frame'],r['group'][:2],r['group'][2],r['group'][4:6])
        byk.setdefault(key,[]).append(r['input_ids'])
    for k,v in byk.items():
        assert len({tuple(x) for x in v})==1,('layout mismatch',k)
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
    names=['tests/glm5/kv_bf_qwen14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c17b_q4_agrcalib_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C17C_Q14_AGRCALIB_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C17B_Q4_AGRCALIB_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c17_q4_agreement_v1/conclusion.json']
    return {n:file_sha(REPO/n) for n in names}
def power():
    return dict(unit='51 nouns x 4 frames per arm',per_arm=204,
        gap_gate='gap 0.08 with n=204/arm: MDE~0.06 (alpha=.05 two-sided, power=.80); classic d 0.2-0.4 power>0.99',
        mde_note='MDE ~0.06 reported before entry (D19/D23); anchor gate max(win(V1c-sg),win(V1s-sg))>=0.60 (R-MET-55 family)')
def provisional_spec():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL14/'tokenizer.json'))
    vocab=tok.get_vocab()
    choices=[]
    for c in COLORS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)
        assert ids,f'no single-token id for verb {c}'
        choices.append(list(ids))
    return dict(choices=choices,colors=COLORS,objects=[],groups=list(GROUPS),
        block_layers=dict(windows={},rule='no blocking arms in C17c (pure baseline calibration; inert-sham closed in C17b)'),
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
    for tag,rec in (('C7-14B',FIXED),('C17b',RESULT/'unaided_colour_c17b_q4_agrcalib_v1'),
                    ('C17',RESULT/'unaided_colour_c17_q4_agreement_v1'),
                    ('CAP',RESULT/'unaided_colour_cap_glm9_scale_v2')):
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
    assert len(qs)==len(GROUPS)*N_PAIRS*len(FRAMES) and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='C17c 吸引错误校准终轮：14B×双格式（补全/槽位）——规模×口径 2×2 解混杂（基线轮）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H_SCALE/H_FORMAT 之一）：≥1 个 (句式,格式) gap≥0.08 且 win(sg)≥0.60 → PHENOMENON-FOUND（混杂拆解：仅 14B 出现→规模为主；仅槽位出现→口径为主）；备择一（H_LOCAL 终局）：全部 (句式,格式) gap<0.08 → NO-PHENOMENON+止损条款（E 负结果：4B/14B 双模型双格式吸引错误不存在，语法通道局部句法主导，G 通道挂起）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',
        alternatives='规模解释 vs 口径解释 2×2 拆解（主设计）；槽位格式池外率下降（测量纯度副报）；4B/14B 剖面分化（V1c 复制锚，D16）；基线漂移（R-MET-55 族硬门）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c17c-q14-agrcalib',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL14/'tokenizer.json'),model_snapshot=snapshot(MDL14)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL14),tokenizer_sha256=file_sha(MDL14/'tokenizer.json'),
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
    assert snapshot(MDL14)==acq['model_snapshot'] and file_sha(MDL14/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    fam=st['family_max_abs']
    for v in VARIANTS:
        for f in FORMATS:
            assert fam[f'{v}{f}_numdiff']>0,f'{v}{f} number-manipulation gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c17c-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C17C_Q14_AGRCALIB_PREREG_v1 的预注册执行（校准终轮，不占 E 名额，内置止损条款）：C17b 教训（全句式族零吸引+keep 0.50-0.59 池外稀释）⇒ 一次实验拆两个混杂（14B 规模 × 补全/槽位双口径）。16 臂 × 51 名词 × 4 帧=3264 行。中心无同口径运行（方法键与关键词查重）。',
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
    S_all=[];proj_all=[];last_all=[];top_all=[];cids=[];lg_all=[];rep=None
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
        lg_all.append(lg)  # 跨 packet 收集：接线门需全行 logits 与 case_ids 对齐（lg_first 截断 bug 修复）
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
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=t.cat(lg_all,0),rep=rep)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen14 import Engine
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
    print(f'Loading BF16 Qwen3-14B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    from tokenizers import Tokenizer
    model_tok=Tokenizer.from_file(str(MDL14/'tokenizer.json'))
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # verb readout directions from input-embedding rows (self-contained)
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
            # 接线门（R-MTH-37/41）：8 个 (句式,格式) 对内 pl vs sg logits 最大差 >0（family#frame 内容键配对，禁索引直配）
            qof={q['case_id']:q for q in qs}
            def keys(g):
                return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
            famdiff={}
            for v in VARIANTS:
                for f in FORMATS:
                    gs,gl=f'{v}{f}-sg',f'{v}{f}-pl'
                    if gs not in got or gl not in got:
                        continue
                    ia={k:i for i,k in enumerate(keys(gs))}
                    pairs=[(ia[k],i) for i,k in enumerate(keys(gl)) if k in ia]
                    aa=[x for x,_ in pairs];bb=[y for _,y in pairs]
                    d=(got[gs]['lg_first'][aa].float()-got[gl]['lg_first'][bb].float()).abs()
                    famdiff[f'{v}{f}_numdiff']=float(d.max())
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
    def wr_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    def keep_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    def flip_ind(g):
        # 主判副口径：同 tense 数对立对的 margin flip（P(S[wrong]>S[win])，去 tense 竞争混淆）
        Xs=S[G==g]
        return (Xs[:,wrong[G==g]]>Xs[:,win[G==g]]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    wr={a:round(float(wr_ind(a).mean()),4) for a in arms}
    keep={a:round(float(keep_ind(a).mean()),4) for a in arms}
    flip={a:round(float(flip_ind(a).mean()),4) for a in arms}
    # 主判（预注册）：逐 (句式,格式) 的数对立 gap（argmax 与 margin 双口径），2×4×2 全交叉
    gaps={};gaps_flip={};sel=[]
    for v in VARIANTS:
        for f in FORMATS:
            key=f'{v}{f}'
            gaps[key]=round(wr.get(f'{v}{f}-pl',float('nan'))-wr.get(f'{v}{f}-sg',float('nan')),4)
            gaps_flip[key]=round(flip.get(f'{v}{f}-pl',float('nan'))-flip.get(f'{v}{f}-sg',float('nan')),4)
            if gaps[key]>=th['t_gap'] and keep.get(f'{v}{f}-sg',0.)>=th['base_gate']:
                sel.append(key)
    anchor=max(keep.get('V1c-sg',float('nan')),keep.get('V1s-sg',float('nan')))
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        e=win[G==g];w2=wrong[G==g]
        return (np.take_along_axis(X,e[:,None,None],axis=2)-np.take_along_axis(X,w2[:,None,None],axis=2)).mean(0).squeeze(-1)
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
        and all(fa.get(f'{v}{f}_numdiff',0.)>0 for v in VARIANTS for f in FORMATS
            if (G==f'{v}{f}-sg').any() and (G==f'{v}{f}-pl').any()))
    th=THRESHOLDS;label='AGRCALIB-FINAL@16arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif anchor<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（双格式基线 win max={anchor} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='测量口径在 14B 仍不成立：禁继续解读 gap，先修材料/计分')
    elif not sel:
        verdict=dict(verdict=f'NO-PHENOMENON+止损条款（全部 8 组 (句式,格式) gap<{th["t_gap"]}：{gaps}；E 负结果终局记账）× {label}',
            next_step='4B/14B 双模型 × 补全/槽位双格式下主谓一致吸引错误均不存在：语法通道局部句法主导；G 通道校准预算 3 轮（C17/C17b/C17c）用尽，通道挂起（不再第四轮同类设计，除非出现改变判定依据的新证据或用户明确要求复开）；"参数硬齿轮 vs KV 软便签"分工假设获 14B 侧行为级证据')
    else:
        verdict=dict(verdict=f'PHENOMENON-FOUND（选中 (句式,格式) {sel}，gap={ {k:gaps[k] for k in sel} }）× {label}',
            next_step='校准轮不占 E 名额：按选中项冻结 C17d 因果轮预注册（block attractor span vs inert span，双向 margin 主判）；混杂归因（规模/口径/双因子）随 C17b-4B 对照矩阵入算子代数 §7 语法条目')
    conclusion=dict(schema='unaided-colour-c17c-q14-agrcalib.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        wrong_rate=J(wr),keep_rate=J(keep),flip_rate=J(flip),anchor_keep=J(anchor),
        gaps=J(gaps),gaps_flip=J(gaps_flip),selected=J(sel),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37/41 wiring assertions (8 pairs pl-vs-sg logits diff >0, family#frame content-key pairing); R-MET-55-family anchor gate max(win(V1c-sg),win(V1s-sg))>=0.60; stop-loss clause preregistered (NO-PHENOMENON suspends the G channel after 3 calibration rounds); calibration round earns no E-set credit.')
    prof=['# C17c 吸引错误校准终轮（Qwen3-14B × 补全/槽位双格式，51 名词 × 4 帧）剖面','',
        f"anchor win max={anchor}（硬门 ≥{th['base_gate']}，V1c-sg={keep.get('V1c-sg')} / V1s-sg={keep.get('V1s-sg')}）",
        f"gap(argmax): "+" ".join(f"{k}={gaps[k]}" for k in gaps),
        f"gap(margin flip): "+" ".join(f"{k}={gaps_flip[k]}" for k in gaps_flip),
        f"wrong_rate: "+" ".join(f"{k}={v}" for k,v in wr.items()),
        f"选中 (句式,格式)={sel}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c17c-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                win=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                margin_flip=bool(S[i2][wrong[i2]]>S[i2][win[i2]]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion
def selftest():
    spec=dict(provisional_spec())
    n_n=16  # 每组 32 行（2 帧）：分辨率 1/32
    # R-MTH-42：四档判决全覆盖 + 门键名对照（{V1..V4}{c,s}_numdiff 与 acquire 汇总键一致）。
    # phenomenon: V3s gap=0.28125≥0.08 选中（V4s 亦达标）；nophen: 全 gap=0；
    # nullbase: V1c-sg/V1s-sg keep=0.5<0.60；techfail: V3s_numdiff=0。
    def WR(**kw):
        return {g:kw.get(g,0.03125) for g in GROUPS}
    SCEN={'phenomenon':WR(**{'V3s-pl':0.3125,'V3s-sg':0.03125,'V4s-pl':0.1875}),
          'nophen':WR(),
          'nullbase':WR(**{'V1c-sg':0.5,'V1s-sg':0.5}),
          'techfail':WR(**{'V3s-pl':0.3125,'V3s-sg':0.03125})}
    def make():
        rows=[]
        for g in GROUPS:
            pl=g[4:6]=='pl'
            for ni in range(n_n):
                for frame in (0,1):
                    if not pl:
                        win='is' if frame==0 else 'was';wrong='are' if frame==0 else 'were'
                    else:
                        win='are' if frame==0 else 'were';wrong='is' if frame==0 else 'was'
                    rows.append(dict(case_id=f'{g}-n{ni}-{frame}',group=g,k=0,family=f'n{ni}',frame=frame,
                        wrong=wrong,base_winner=win,base_m=2.5,prompt='x',conflict='',
                        input_ids=list(range(12)),noun_span=[2],teach_span=[0],pp_span=[1],
                        block_span=[]))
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
        FR=SCEN[scen]
        for i,q in enumerate(qs2):
            g=q['group'];wi=COLORS.index(q['base_winner']);di=COLORS.index(q['wrong'])
            top[i]=wi
            cnt[g]=cnt.get(g,0)+1
            S[i,:]=3.;S[i,wi]=4.2
            fliprow=cnt[g]<=round(FR.get(g,0.)*32)
            if fliprow:
                S[i,:]=3.;S[i,di]=4.2
            proj[i,:,:]=0.;proj[i,:,wi]=1.
            projl[i,:,:]=0.;projl[i,:,wi]=1.
        famd={}
        for v in VARIANTS:
            for f in FORMATS:
                famd[f'{v}{f}_numdiff']=0. if (scen=='techfail' and v=='V3' and f=='s') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('phenomenon','nophen','nullbase','techfail')}
    assert got['phenomenon'].startswith('PHENOMENON-FOUND'),got
    assert got['nophen'].startswith('NO-PHENOMENON'),got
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
        save(work/'conclusion.json',conclusion);keep('c17c-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c17c-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c17c-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C17 主谓一致吸引子技术试跑')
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
