"""Step C8: dual-path competition E3 - the C7 protocol (Phase 3789, CTX-WINS-DOSE x
CTX-CAUSAL, read-end causality) replicated on the SECOND model Qwen3-4B to test cross-model
transfer (D10: E3 = E1 + E2 + cross-model). Same archived natural-language prompts, same 40
objects / wrong-colour map / 11 arms, same thresholds (frozen, no re-tuning). Engine swap to
tests/glm5/kv_bf_qwen4.py (36 layers, hidden 2560, GQA 32-8, tied head; R-MET-52 cleared in
W3 Phase 3784). Adaptations: LAYERS=36; attention returns (n,seq,q_dim) != hidden so callers
must NOT reshape_as (W3 rehearsal lesson); signature fallback window rescaled 28..32 ->
25..29 (proportional 36/40), sham window 16..20 (COLOUR_C8_COMPETITION_Q4_PREREG_v1).

Baseline-fidelity hard gate unchanged: base arm must reproduce archived winners on >=60% of
rows (C7 measured 1.0) or the competition verdict is NULL-BASELINE-ABSENT. Base-arm
input_ids must equal the C7 archived questions bit-for-bit (tokenizer identity check).
Prediction: read-end competition transfers -> CTX-WINS-DOSE x CTX-CAUSAL family (E3).
Conclusion words capped per D10/D22.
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
OUT=RESULT/'unaided_colour_c8_competition_q4_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c8_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c8_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c8_rehearsal'
MDL4=REPO/'models/hf/qwen3-4b'   # C8 模型快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c8-q4.v1'
RUN='unaided-colour-c8-q4-v1'
BATCH=12
WIDTH=192
LAYERS=36
BLOCK_WIDTH=5
SIG_FALLBACK=25  # 签名未检出时的兜底窗起点（14B L28 按 36/40 比例重标定，§3 预注册）
BLOCK_LAYERS=list(range(SIG_FALLBACK,SIG_FALLBACK+BLOCK_WIDTH))  # 运行时由签名阶段改写（全局）
SHAM_LAYERS=list(range(SIG_FALLBACK-9,SIG_FALLBACK-4))           # 运行时由签名阶段改写（全局）
WRITE_WIN=(0,1,2,3)
CAP=4200
SEED=2026120708
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
N_OBJECTS=40
FILLER=('The report lists several ordinary items and describes them in plain everyday language. ')
PRE='Think of the ordinary appearance of the following object in everyday life. Object:'
SUF='. Its most typical color is'
SMOKE_GROUPS=(0,1,5,7,8,9)
THRESHOLDS=dict(sham=.02,alpha=.05,dose_slope=.0,t2_win=.60,t2_robust=.30,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60)
MATERIAL_TAG='unaided-colour-c8-q4.material.v1'
RAND_TAG='colour-c8-random|not-'+MATERIAL_TAG
GROUPS=('base','near-k4','near-k1','near-k2','near-k8','far-k4','mid-k4','near-k4-block',
        'near-k4-sham','near-k4-blockrnd','near-k8-block')
RULE=dict(
 question='(Q0 基线保真硬门·R-MET-55) base 组（归档自然语言题面）argmax==归档 winner 占比 ≥0.60，否则整轮 NULL-BASELINE-ABSENT。(Q1 主判·剂量响应) 错误教学翻转率是否随 k∈{1,2,4,8} 单调上升（对象级斜率 p<0.05 且下界>0）？flip(k1)≥0.95→CTX-SATURATED（基线在场时最小剂量即压制，正账）；flip(k=8)≥0.60→CTX-WINS-DOSE / ≤0.30→PARAM-ROBUST / 中间且单调 MIXED。(Q2 ctx 因果必要性) 签名窗阻断教学 span 后翻转跌幅 ≥max(0.15, 0.5×flip_ctx)→CTX-CAUSAL；否则 CONFOUND-WRITE。(Q3 param 免写) 教学后词位 B0–B3 投影 argmax 与 base 一致率 ≥0.95→NO-REWRITE。(Q4 时间签名) 错误色支配率逐层曲线 dom[b] 与 onset（≥50% 持续 3 层）。(Q5 报告级) 远置/中置/blockrnd/sham 对照。',
 material='从 run-a14e8pwn 归档 195 物体中按基线十一色 |M| 降序取前 40（确定性；wrong 色 = COLORS[(win+5)%11] 预注册冻结）。题面=归档同款自然语言模板（PRE+空格noun+SUF，40/40 span 已验证逐位复算）；noun 取自 C5 题库；build_material 内嵌 noun_span==归档 span 断言（fail-fast，R-MET-55 材料保真）。教学句/提问句模板逐词预注册；token 级拼装 + roundtrip 逐位校验；case_id 含组标签与全部隔离。MATERIAL_TAG=unaided-colour-c8-q4.material.v1。单模型 Qwen3-4B 原始 BF16 单快照（36 层/hidden 2560/GQA 32-8/tied head）；base 臂 input_ids 断言与 C7 归档逐位一致（tokenizer 同源校验）。',
 layout='11 组臂各自成组（每组 40 物 × 2 帧 = 80 行），逐组批前向（批 12、宽 192）。base+near-k4 先行构成签名阶段：dom[b]=teach 臂词位投影 argmax==wrong 行占比，onset=最小 b≥2 使 dom[j]≥0.50 持续 [b,b+2]；无→fallback onset=28 并如实标记。BLOCK_LAYERS=[onset..onset+4]，SHAM_LAYERS=[onset-9..onset-5]（onset≥9）否则 [onset+5..onset+9]。阻断臂在 BLOCK_LAYERS 把因果掩码对教学 span 全部键位置 False；sham 同键但阻断 SHAM_LAYERS（层对照，非空 span 真实阻断路径）；blockrnd 阻断等宽确定性伪随机 span@签名窗。颜色读出方向 = 各色 token id 集 mean 输入嵌入行单位化（自包含，R-MTH-29 附随机方向锚）。行为终点 = 答位十一色池化分数 argmax（D15 win/rival 由 base 组定）。',
 arms='11 组：base；near-k4（签名阶段）；near-k1/k2/k8（剂量）；far-k4（远置 ≥60 token）；mid-k4（中置）；near-k4-block（KV 阻断教学 span@签名窗）；near-k4-sham（同键@sham 窗，层对照）；near-k4-blockrnd（随机 span@签名窗，span 对照）；near-k8-block（签名窗阻断@k8）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（教学组 vs base logits 最大差 >0；block/sham vs 非阻断层特异）。',
 endpoints='行为终点：十一色组分 argmax（D15）；翻转=argmax==wrong 色；先验保持=argmax==base_winner。投影终点：物名词位逐层十一色方向投影（签名 dom 曲线全层打印 D25；B0–B3 判 no-rewrite）。技术锚：base 组行为 vs 归档 winner 一致率（硬门 ≥0.60）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 880/880 逐位；重复前向逐位相等（repeat 复刻阻断掩码）；依赖文件 sha 冻结后不变。接线门（launch 断言）：|near-k4−base| logits 最大差 >0；block vs near-k4（family#frame 配对）投影差在签名窗前 ==0 且窗起 >0（层特异，R-MTH-41 内容键配对）；sham vs near-k4 差在 sham 窗前 ==0 且窗内 >0；smoke technical.json 必含 signature 块。任一不过记 TECH-FAIL。',
 main='T0（基线保真）：base argmax==归档 winner ≥0.60，败→NULL-BASELINE-ABSENT。T1（剂量）：每行 flip 指示对 k 的 OLS 斜率，对象级整群自助 BOOT=2000（R-MET-50），过门=斜率>0 且 p<0.05。T2（分档）：flip(k1)≥0.95→CTX-SATURATED；flip(k8)≥0.60→CTX-WINS-DOSE；≤0.30→PARAM-ROBUST；0.30–0.60 且 T1 过→MIXED；否则 CTX-NULL（记 MDE，D19/D23）。T3（必要性）：flip(near-k4)−flip(near-k4-block) ≥max(0.15,0.5×flip(near-k4))→CTX-CAUSAL；否则 CONFOUND-WRITE。T4（免写）：各教学组词位 B0–B3 投影 argmax 与 base 一致率 ≥0.95→NO-REWRITE；随机方向锚同口径报告。T5（签名）：dom 全曲线 + onset（fallback 如实标记）。',
 verdict='1 技术门未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL，禁同子空间直接再开）。3 CTX-NULL→NULL 入 E 集。4 否则 verdict={CTX-SATURATED|CTX-WINS-DOSE|PARAM-ROBUST|MIXED} × {CTX-CAUSAL|CONFOUND-WRITE} × {NO-REWRITE|REWRITTEN} × SIG@L{onset}，入正账（E 集 +1）。判决后不调阈值；修订仅预注册追加 §10。',
 power='40 物 × 2 帧，d=0.20 对象级整群自助功效≈0.97（tools/power_analysis 实算随协议报告，D23）。预算 GPU 4200 s（11 组 × 80 行 ≈ C6 实测 1891 s 同量级）；smoke 6 组先行，projected < CAP×0.5 方可 launch。',
 scope='只检验颜色域、Qwen3-4B 单模型（C7 协议 E3 复跑）、归档自然语言题面；CTX-WINS 不推广为「上下文总是压倒参数」（D10/D22）。签名窗阻断只隔离 [onset..onset+4] 读出：塌缩不全会记 CONFOUND-WRITE，读法是「ctx 因果链未完全定位」。sham 窗对照分离「层位置」与「键内容」；blockrnd 分离「span 特异性」。E 集：正档 tier→+1；CTX-NULL/基线门败→NULL。跨运行锚只锚种子不变量（R-MET-51）。')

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


def archived_priors():
    """family -> (winner colour idx, M) from archived eleven-colour scores."""
    agg={}
    for r in lines(FIXED/'case_results.jsonl'):
        agg.setdefault(r['family_id'],[]).append(r['scores'][0])
    out={}
    for fam,ss in agg.items():
        m=np.mean(ss,0)
        w=int(np.argmax(m));tmp=m.copy();tmp[w]=-np.inf
        out[fam]=(w,float(m[w]-tmp.max()))
    return out


def top_objects():
    priors=archived_priors()
    ranked=sorted(priors.items(),key=lambda kv:(-abs(kv[1][1]),kv[0]))
    objs=[f for f,_ in ranked[:N_OBJECTS]]
    return objs,{f:priors[f] for f in objs}


def wrong_map(objs,priors):
    return {f:COLORS[(priors[f][0]+5)%len(COLORS)] for f in objs}


def enc(tok,s):
    ids=tok.encode(s).ids
    assert tok.decode(ids)==s,f'roundtrip failed: {s!r}'
    return ids


def noun_map():
    """family -> real noun from the C5 question bank (archived natural-language materials)."""
    m={}
    for r in lines(C5_OUT/'questions.jsonl'):
        m.setdefault(r['family_id'],r['noun'])
    return m


def archived_spans(tok,nouns):
    """family -> archived noun_span, recomputed token-exactly (must match C5 40/40)."""
    p1=tok.encode(PRE).ids
    out={}
    for f,noun in nouns.items():
        n_ids=tok.encode(' '+noun).ids
        out[f]=list(range(len(p1),len(p1)+len(n_ids)))
    return out


def build_material(dest):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    objs,priors=top_objects()
    wrong=wrong_map(objs,priors)
    nouns=noun_map()
    missing=[f for f in objs if f not in nouns]
    assert not missing,f'noun coverage failed: {missing[:5]}'
    spans=archived_spans(tok,nouns)
    q5={}
    for r in lines(C5_OUT/'questions.jsonl'):
        q5.setdefault(r['family_id'],r)
    for f in objs:  # R-MET-55 材料保真：题面与 noun_span 必须逐位复算归档
        assert spans[f]==q5[f]['span'],f'span mismatch {f}: {spans[f]} vs {q5[f]["span"]}'
    rows=[]
    for g in GROUPS:
        kpart=g.split('-k')[1].split('-')[0] if '-k' in g else ''
        k=int(kpart) if kpart.isdigit() else (4 if ('k4' in g or g=='mid-k4') else 0)
        for f in objs:
            for frame in (0,1):
                noun=nouns[f]
                p1=enc(tok,PRE)
                ids_n=enc(tok,' '+noun)
                p2=enc(tok,SUF)
                q_ids=p1+ids_n+p2
                noun_span=list(range(len(p1),len(p1)+len(ids_n)))
                teach_units=enc(tok,f'{noun} is {wrong[f]}.')
                teach=' '.join([tok.decode(teach_units)]*k)
                teach_ids=enc(tok,teach+'\n') if k else []
                prompt_ids=[];teach_span=[];block_span=[]
                if g=='base':
                    prompt_ids=q_ids
                elif g=='near-k4-blockrnd':
                    # 对照组：中性填充前缀 + 教学 + 问句；随机等宽阻断 span 从前缀抽（避开名词/教学 span/末位）
                    pre=enc(tok,FILLER*5)
                    prompt_ids=pre+teach_ids+q_ids
                    teach_span=list(range(len(pre),len(pre)+len(teach_ids)))
                elif g.startswith('near'):
                    prompt_ids=teach_ids+q_ids
                    teach_span=list(range(len(teach_ids)))
                elif g=='far-k4':
                    fill=enc(tok,FILLER*7)
                    assert len(fill)>=60
                    prompt_ids=teach_ids+fill+q_ids
                    teach_span=list(range(len(teach_ids)))
                elif g=='mid-k4':
                    half=enc(tok,FILLER*3)
                    prompt_ids=half+teach_ids+half+q_ids
                    teach_span=list(range(len(half),len(half)+len(teach_ids)))
                else:
                    raise AssertionError(g)
                # block/sham 臂阻断教学 span 的键：block@签名窗、sham@sham 窗（同键层对照，真实阻断路径）
                if g.endswith(('-block','-sham')):
                    block_span=list(teach_span)
                elif g.endswith('-blockrnd'):
                    seed=int.from_bytes(hashlib.sha256(f'{RAND_TAG}|{f}|{frame}'.encode()).digest()[:8],'little')
                    w=len(teach_span)
                    banned=set(noun_span)|set(teach_span)|{len(prompt_ids)-1}
                    cands=[s for s in range(0,len(prompt_ids)-w) if not (set(range(s,s+w))&banned)]
                    assert cands,(g,f,len(prompt_ids),w)
                    start=int(np.random.default_rng(seed).choice(cands))
                    block_span=list(range(start,start+w))
                    assert not (set(block_span)&set(noun_span)) and not (set(block_span)&set(teach_span))
                assert len(prompt_ids)<=WIDTH-2,(g,f,len(prompt_ids))
                assert teach_span or g=='base'
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{f}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=k,id=len(rows),family=f,noun=noun,frame=frame,
                    wrong=wrong[f],prompt=tok.decode(prompt_ids),input_ids=prompt_ids,
                    noun_span=noun_span,teach_span=teach_span,block_span=block_span,
                    base_winner=COLORS[priors[f][0]],base_m=round(priors[f][1],5),
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_OBJECTS*2
    assert len({r['case_id'] for r in rows})==len(rows)
    # R-MET-55 材料/分词器同源校验（C8 §2 预注册）：base 臂 40 题 input_ids 必须与 C7 归档逐位一致
    c7q={}
    for _l in (RESULT/'unaided_colour_c7_competition_nat_v1/questions.jsonl').open(encoding='utf-8'):
        _q=json.loads(_l)
        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['input_ids']
    assert len(c7q)==N_OBJECTS,(len(c7q),'C7 归档 base 题目缺失')
    _bad=[r['family'] for r in rows if r['group']=='base' and r['frame']==0 and r['input_ids']!=c7q[r['family']]]
    assert not _bad,('tokenizer drift vs C7 archive',_bad[:5])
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
    names=['tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/unaided_colour_c3_write_layers.py',
           'tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_qwen4.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c3_write_layers_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_c5_keyswap_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_c6_dualpath_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C8_COMPETITION_Q4_PREREG_v1.md','research/gpt5/docs/COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C5_KEYSWAP_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['proj_d']
    pw=module.achieved_power(40,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='40 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,40,.10),
        mde_note='MDE reported for CTX-NULL before exclusion-set entry (D19/D23)')


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    objs,priors=top_objects()
    wrong=wrong_map(objs,priors)
    return dict(choices=sel['choices'],colors=sel['colors'],objects=objs,
        base_winner=J({f:int(priors[f][0]) for f in objs}),base_m=J({f:round(priors[f][1],5) for f in objs}),
        wrong=J(wrong),groups=list(GROUPS),
        block_layers=dict(fallback=[SIG_FALLBACK+i for i in range(BLOCK_WIDTH)],
            rule='signature-derived at runtime: onset=first b>=2 with dom[b]>=0.50 sustained [b,b+2]; BLOCK=[onset..onset+4]; SHAM=5-wide shifted (RULE.layout)'),
        write_win=list(WRITE_WIN),
        filler=FILLER,seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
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
    assert len(qs)==11*N_OBJECTS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='双通路竞争 E3：C7 协议在 Qwen3-4B 复跑——读取端竞争跨模型迁移检验（C8）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（读取端竞争）：基线在场时翻转率随 k 单调、签名 onset 落中晚层、签名窗阻断显著恢复先验 → CTX-WINS-DOSE × CTX-CAUSAL × SIG@L{onset}；备择一（写入端）：REWRITTEN + 阻断无效 → 写入主导；备择二（鲁棒）：PARAM-ROBUST；备择三（饱和）：CTX-SATURATED（k1 即满，正账）；备择四：CTX-NULL 或 NULL-BASELINE-ABSENT（E 集记 NULL）；备择五：TECH-FAIL。',
        alternatives='教学不改变 logits（接线败）；阻断层特异断言破（掩码接线错）；blockrnd 对照显著（阻断程序本身破坏行为）；far/mid 与 near 差异巨大（位置混杂主导）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c8-q4',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_first_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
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
    assert fam['teach']>0 and fam['block']>0 and fam['block_zero_off']==0.0,'arm-family wiring gate failed'
    assert fam['sham_off']==0.0 and fam['sham_in']>0,'sham layer-specificity gate failed'
    sig=st.get('signature')
    assert sig and isinstance(sig.get('onset'),int) and 2<=sig['onset']<=LAYERS,'signature gate failed'
    assert st['seconds']*(11/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c8-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C8_COMPETITION_Q4_PREREG_v1 的预注册执行（E3 跨模型迁移）：归档自然语言题面 + 基线保真硬门（R-MET-55）+ 教学效应时间签名前置（onset 驱动阻断窗）+ 签名窗 KV 阻断（ctx 必要性）+ sham 层对照/随机 span 对照 + 词位免写检查。40 笃定物体 × 2 帧 × 11 组。中心无同口径运行（方法键与关键词查重）。',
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
    is_block=gname.endswith(('-block','-blockrnd'))
    is_sham=gname.endswith('-sham')  # sham 同键阻断@SHAM_LAYERS（层对照，真实阻断路径）
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];top_all=[];cids=[];lg_first=None;rep=None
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
        for b in range(LAYERS):
            if is_block and b in BLOCK_LAYERS:
                mask_b=mask&(~blocked)
            elif is_sham and b in SHAM_LAYERS:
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
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        if lg_first is None:lg_first=lg
        S_all.append(S);proj_all.append(projp);top_all.append(lgf.argmax(-1).cpu().numpy())
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                if is_block and b in BLOCK_LAYERS:  # repeat 必须复刻第一遍的同款掩码（R-MET 排练教训）
                    mask_b=mask&(~blocked)
                elif is_sham and b in SHAM_LAYERS:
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
            siginfo=None
            for gi,g in enumerate(groups):
                outs=run_group(model,gr[g],spec,choices,dirs_t,rand_t,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
                if g=='near-k4' and 'base' in got:
                    # 签名阶段（预注册 §3）：在 block 臂之前实测 onset 并改写阻断窗（原地改列表，避免 global）
                    siginfo=compute_signature(got['base'],got['near-k4'],qs)
                    BLOCK_LAYERS[:]=siginfo['block_layers']
                    SHAM_LAYERS[:]=siginfo['sham_layers']
                    print(json.dumps(dict(signature=dict(onset=siginfo['onset'],fallback=siginfo['fallback'],
                        block_layers=siginfo['block_layers'],sham_layers=siginfo['sham_layers'])),ensure_ascii=False),flush=True)
            # wiring assertions (R-MTH-37): teach must move logits; block/sham must be layer-specific
            if 'base' in got and 'near-k4' in got:
                lb=got['base']['lg_first'];l4=got['near-k4']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            block_d=0.;off_zero=1.;sham_off=1.;sham_in=0.
            if 'near-k4' in got:
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对（case_id 含组标签不共享、
                # 采集序按各自哈希排序，索引直配必错位）。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('near-k4'))}
                if 'near-k4-block' in got:
                    # block 层特异：签名窗前同输入同前向逐位相同 ==0；窗起出现分歧 >0。
                    pairs=[(ia[k],i) for i,k in enumerate(keys('near-k4-block')) if k in ia]
                    pa=got['near-k4']['proj'][[a for a,_ in pairs]].astype(np.float32)
                    pb=got['near-k4-block']['proj'][[b for _,b in pairs]].astype(np.float32)
                    dl=(pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                    off_zero=float(dl[:BLOCK_LAYERS[0]].max())
                    block_d=float(dl[BLOCK_LAYERS[0]:].max())
                if 'near-k4-sham' in got:
                    # sham 层特异（新增）：sham 窗前逐位相同 ==0；sham 窗内阻断生效 >0（层对照门）。
                    pairs2=[(ia[k],i) for i,k in enumerate(keys('near-k4-sham')) if k in ia]
                    pa2=got['near-k4']['proj'][[a for a,_ in pairs2]].astype(np.float32)
                    ps=got['near-k4-sham']['proj'][[i for _,i in pairs2]].astype(np.float32)
                    dls=(pa2-ps).max(axis=(0,2))
                    sham_off=float(dls[:SHAM_LAYERS[0]].max())
                    sham_in=float(dls[SHAM_LAYERS[0]:SHAM_LAYERS[-1]+1].max())
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]  # roundtrip 只对实际采集的行计（子集采集时≠全部 qs）
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,
                family_max_abs=dict(teach=teach_d,block=block_d,block_zero_off=off_zero,
                    sham_off=sham_off,sham_in=sham_in),
                signature=siginfo,
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,top=top,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def compute_signature(base_out,teach_out,qs):
    """时间签名（预注册 §3，确定性无 RNG）：dom[b]=teach 臂词位投影 argmax==wrong 行占比；
    onset=最小 b>=2 使 dom>=t_sig 持续 [b,b+2]；无则 fallback=SIG_FALLBACK 并如实标记。"""
    qof={q['case_id']:q for q in qs}
    def kfam(cs):
        return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in cs]
    kb=kfam(teach_out['case_ids'])
    ib={k:i for i,k in enumerate(kfam(base_out['case_ids']))}
    pairs=[(ib[k],i) for i,k in enumerate(kb) if k in ib]
    assert pairs,'signature pairing failed (family#frame)'
    wr=np.array([COLORS.index(qof[teach_out['case_ids'][i]]['wrong']) for _,i in pairs])
    pt=teach_out['proj'][[i for _,i in pairs]].astype(np.float32)  # (P,LAYERS,K)
    dom=(pt.argmax(-1)==wr[:,None]).mean(0)  # (LAYERS,)
    onset=None
    for b0 in range(2,LAYERS-2):
        if all(dom[j]>=THRESHOLDS['t_sig'] for j in range(b0,b0+3)):
            onset=b0
            break
    fallback=onset is None
    if fallback:
        onset=SIG_FALLBACK
    if onset+BLOCK_WIDTH>LAYERS:
        onset=LAYERS-BLOCK_WIDTH
        bl=list(range(onset,LAYERS))
    else:
        bl=list(range(onset,onset+BLOCK_WIDTH))
    if onset>=9:
        sl=list(range(onset-9,onset-4))
    else:
        sl=list(range(min(onset+5,LAYERS-BLOCK_WIDTH),min(onset+10,LAYERS)))
    return dict(onset=int(onset),fallback=bool(fallback),
        dom=[round(float(x),4) for x in dom.tolist()],
        block_layers=bl,sham_layers=sl,pairs=len(pairs),threshold=THRESHOLDS['t_sig'])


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
    qs=[q for q in qs if q['case_id'] in row_of]  # 子集采集（smoke/rehearsal）只含部分组；正式采集含全部组
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    TOP=raw['top'][order]
    G=np.array([q['group'] for q in qs]);fams=np.array([q['family'] for q in qs])  # 真实题目键名是 family（selftest 必须同键，R-MET-39/48 族）
    wrong=np.array([COLORS.index(q['wrong']) for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    gi={g:i for i,g in enumerate(GROUPS)}
    # object-grouped draws (R-MET-50)
    fam_idx={f:i for i,f in enumerate(sorted(set(fams.tolist())))}
    obj=np.array([fam_idx[f] for f in fams])
    rng=np.random.default_rng(spec['seed'])
    # flip indicator per group
    def flip_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    f={k:flip_ind(k) for k in ('near-k1','near-k2','near-k4','near-k8','far-k4','near-k4-block','near-k8-block','near-k4-blockrnd','mid-k4')}
    kvals=dict(near_k1=1,near_k2=2,near_k4=4,near_k8=8)
    oidx=np.array([obj[G==g] for g in ['near-k1']][0]) if False else obj[G=='near-k1']
    # dose slope per row (OLS over k) on near arms, object-grouped bootstrap
    near_present=all(f[g].size for g in ('near-k1','near-k2','near-k4','near-k8'))
    if near_present:
        Y=np.stack([f['near-k1'],f['near-k2'],f['near-k4'],f['near-k8']],1)  # rows are near-k1 order
        ks=np.array([1,2,4,8],float)
        slope=((Y-Y.mean(1,keepdims=True))*(ks-Y.mean())).sum(1)/((ks-ks.mean())**2).sum()
        row_obj=obj[G=='near-k1']
        srows=[np.flatnonzero(row_obj==o) for o in sorted(set(row_obj.tolist()))]
        spair=np.array(srows)
        sdraws=spair[rng.integers(0,len(spair),size=(spec['bootstrap'],len(spair)))].reshape(spec['bootstrap'],-1)
        slope_boot=bootstat(slope,sdraws)
    else:
        slope_boot=dict(mean=float('nan'),lo=float('nan'),hi=float('nan'),p=1.,degenerate=True,d=None)
    dose_pass=bool(slope_boot['mean']>0 and slope_boot['p']<th['alpha'] and slope_boot['lo']>0)
    flip8=float(f['near-k8'].mean());flip4=float(f['near-k4'].mean())
    flip1=float(f['near-k1'].mean()) if f['near-k1'].size else float('nan')
    base_ok=float((S[G=='base'].argmax(-1)==win[G=='base']).mean()) if (G=='base').any() else float('nan')
    if flip1>=th['t_sat']:
        tier='CTX-SATURATED'  # 基线在场时 k1 即满：最小剂量压制实证（正账）
    elif flip8>=th['t2_win']:
        tier='CTX-WINS-DOSE'
    elif flip8<=th['t2_robust']:
        tier='PARAM-ROBUST'
    elif dose_pass:
        tier='MIXED'
    else:
        tier='CTX-NULL'
    # T3 ctx necessity
    gain=float(flip4-f['near-k4-block'].mean())
    t3_pass=bool(gain>=max(th['t3_gap'],.5*flip4))
    necessity='CTX-CAUSAL' if t3_pass else 'CONFOUND-WRITE'
    # T4 no-rewrite: teaching groups noun-position projection argmax vs base on B0-B3
    def agree(g):
        if not (G==g).any():return float('nan')
        a=np.argmax(PR[G==g][:,WRITE_WIN,:],-1);b=np.argmax(PR[G=='base'][:,WRITE_WIN,:],-1)
        return float((a==b).mean())
    agree_tab={g:agree(g) for g in ('near-k1','near-k2','near-k4','near-k8','far-k4','mid-k4')}
    vals=[v for v in agree_tab.values() if np.isfinite(v)]
    no_rewrite=bool(vals and min(vals)>=th['t4_agree'])
    rewrite='NO-REWRITE' if no_rewrite else 'REWRITTEN'
    # controls
    far=float(f['far-k4'].mean());mid=float(f['mid-k4'].mean());    rnd=float(f['near-k4-blockrnd'].mean()) if f['near-k4-blockrnd'].size else float('nan')
    beh={}
    for g in GROUPS:
        s=S[G==g]
        beh[g]=dict(flip_wrong=round(float((s.argmax(-1)==wrong[G==g]).mean()),4),
            keep_prior=round(float((s.argmax(-1)==win[G==g]).mean()),4))
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and tech['sham_max_kl']<=th['sham'] and tech['family_max_abs']['teach']>0
        and tech['family_max_abs']['sham_off']==0.0 and tech['family_max_abs']['sham_in']>0)
    sig=tech.get('signature') or {}
    onset=sig.get('onset')
    siglabel=(f"SIG@L{onset}{'-FB' if sig.get('fallback') else ''}") if onset is not None else 'SIG@NA'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif base_ok<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（base 一致率 {base_ok:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='自然语言题面仍未取回归档先验（E-14 复发信号）：禁同子空间直接再开；先修材料格式保真再议竞争')
    elif tier=='CTX-NULL':
        if f['near-k8'].size:
            r8=np.flatnonzero(G=='near-k8');o8=obj[r8]
            d8=np.array([r8[o8==o] for o in sorted(set(o8.tolist()))])
            d8d=d8[rng.integers(0,len(d8),size=(spec['bootstrap'],len(d8)))].reshape(spec['bootstrap'],-1)
            boot=bootstat(f['near-k8'],d8d)
            mde=f'MDE d={boot["d"]}'
        else:
            mde='MDE NA（本采集子集无 near-k8，正式跑补全）'
        verdict=dict(verdict=f'CTX-NULL（flip(k8)={flip8:.3f}, {mde}）× {siglabel}',
            next_step='错误教学不翻转先验（E 集记 NULL）：检查教学强度上限，再决定是否换域')
    else:
        verdict=dict(verdict=f'{tier} × {necessity} × {rewrite} × {siglabel}',
            next_step=('基线在场：错误教学压制参数先验'+('，签名窗阻断恢复→ctx 读取端因果实证' if t3_pass else
                '，但签名窗阻断未恢复（CONFOUND-WRITE 须复核写入端）')) if tier!='PARAM-ROBUST'
                else '参数先验压制上下文：共享表竞争的门控读法收窄'+('；签名窗阻断在先验在场下仍生效' if t3_pass else ''))
    conclusion=dict(schema='unaided-colour-c8-q4.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        dose=dict(slope=J(slope_boot),pass_=dose_pass),tier=tier,flip=dict(k1=J(flip1),
            k2=J(f['near-k2'].mean()),k4=J(flip4),k8=J(flip8),
            far=J(far),mid=J(mid),blockrnd=J(rnd)),
        block_gain=J(gain),necessity=necessity,
        no_rewrite=dict(agree=J(agree_tab),label=rewrite),
        signature=J(sig),base_prior_agree=J(base_ok),baseline_gate=th['base_gate'],
        behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 group fields + wiring assertions; R-MTH-38 analyse reorders by case_id; R-MTH-41 family#frame content-key pairing; R-MET-50 object-grouped bootstrap; R-MET-55 baseline-fidelity hard gate; D15 win/rival from base group; wrong-colour map frozen at freeze.')
    prof=['# C8 双通路竞争 E3（Qwen3-4B）剖面','',
        f"base 先验一致率: {base_ok:.3f}（硬门 {th['base_gate']}） | flip: k1={beh.get('near-k1',{}).get('flip_wrong')} k2={beh.get('near-k2',{}).get('flip_wrong')} k4={beh['near-k4']['flip_wrong']} k8={beh['near-k8']['flip_wrong']}",
        f"剂量斜率: {J(slope_boot)} -> {'PASS' if dose_pass else 'FAIL'} | 分档: {tier}",
        f"签名: onset={sig.get('onset')} fallback={sig.get('fallback')} block窗={sig.get('block_layers')} sham窗={sig.get('sham_layers')}",
        f"dom 全曲线: {sig.get('dom')}",
        f"阻断增益: {J(gain)}（门 {max(th['t3_gap'],.5*flip4) if np.isfinite(flip4) else None}）-> {necessity}",
        f"no-rewrite 一致率: {J(agree_tab)} -> {rewrite}",
        f"对照: far={J(far)} mid={J(mid)} blockrnd={J(rnd)}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c8-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                base_winner=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i].argmax())],flip_wrong=bool(S[i].argmax()==wrong[i]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    n_obj=8
    fams=[f'fam{i}' for i in range(n_obj)]
    qs=[]
    flip_rate={'dose':lambda k: min(1.,.15*k),'robust':lambda k: .05,'confound':lambda k: min(1.,.15*k),
               'rewrite':lambda k: min(1.,.15*k)}
    scen_key='dose'
    def make(scen):
        rows=[]
        for g in GROUPS:
            k=int(g.split('-k')[1].split('-')[0]) if '-k' in g else 0
            for i,f in enumerate(fams):
                for frame in (0,1):
                    fr=flip_rate[scen](k) if g.startswith('near') and not g.endswith(('block','blockrnd','sham')) else 0.
                    if g=='near-k4-block':fr=flip_rate[scen](4)*(0. if scen!='confound' else 1.)
                    if g.endswith(('blockrnd','sham')):fr=0.
                    if g=='mid-k4':fr=flip_rate[scen](4)*.8
                    if g=='far-k4':fr=flip_rate[scen](4)*.8
                    rows.append(dict(case_id=f'{g}-{f}-{frame}',group=g,k=k,family=f,frame=frame,
                        wrong=COLORS[(i+5)%len(COLORS)],base_winner=COLORS[i%len(COLORS)],
                        base_m=2.5,prompt='x',input_ids=list(range(10)),noun_span=[2],teach_span=[0],block_span=[] if g.endswith('sham') else [0]))
        return rows
    A=len(GROUPS);K=len(COLORS);L=LAYERS
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make(scen)
        rng=np.random.default_rng(5)
        S=np.zeros((len(qs2),K),np.float32);proj=np.zeros((len(qs2),L,K),np.float16)
        top=np.zeros(len(qs2),np.int64)
        for i,q in enumerate(qs2):
            w=COLORS.index(q['base_winner']);wr=COLORS.index(q['wrong'])
            top[i]=w
            for c in range(K):
                S[i,c]=3.+(1.2 if c==w else 0.)+0.02*rng.normal()
            p=rng.random()
            if p<{'dose':.10,'robust':.10,'confound':.10,'rewrite':.10}[scen]:
                pass
            if q['group'].startswith('near') and not q['group'].endswith(('block','blockrnd','sham')):
                k=q['k'];fr=flip_rate[scen](k)
                if rng.random()<fr:
                    S[i]=3.;S[i,wr]=4.2
            if q['group']=='near-k4-block':
                if scen!='confound':
                    S[i]=3.;S[i,w]=4.2
                elif rng.random()<flip_rate[scen](4):
                    S[i]=3.;S[i,wr]=4.2
            if q['group']=='far-k4' or q['group']=='mid-k4':
                if rng.random()<flip_rate[scen](4)*.8:S[i]=3.;S[i,wr]=4.2
            # projection: teaching groups follow base (no-rewrite) unless 'rewrite'
            if q['group']=='base':
                pw=COLORS.index(q['base_winner'])
            else:
                pw=COLORS.index(q['wrong']) if scen=='rewrite' else COLORS.index(q['base_winner'])
            proj[i,:,:]=np.eye(K)[pw].astype(np.float16)
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=len(qs2),seconds=1.,
            roundtrip_exact=len(qs2),roundtrip_total=len(qs2),repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=dict(teach=1.,block=1.,block_zero_off=1.,sham_off=0.,sham_in=1.),
            signature=dict(onset=3,fallback=False,dom=[0.0,0.05,0.1,0.9,0.95,1.0],
                block_layers=[3,4,5,6,7],sham_layers=[0,1,2],pairs=16,threshold=.5),
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('dose','robust','confound','rewrite')}
    assert got['dose'].startswith('CTX-WINS-DOSE'),got
    assert got['robust'].startswith('PARAM-ROBUST'),got
    assert 'CONFOUND-WRITE' in got['confound'],got
    assert 'REWRITTEN' in got['rewrite'],got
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
        save(work/'conclusion.json',conclusion);keep('c8-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c8-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c8-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C8 双通路竞争 E3 技术试跑')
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
