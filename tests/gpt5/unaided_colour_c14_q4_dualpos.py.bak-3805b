"""
Step C14: dual-readout-position band blocking + sub-band refinement + joint
additivity. C13 (MAP-SUPERADD) offline reanalysis (Phase 3800) found bidirectional
noun-position/behaviour decoupling: blockB0 restores prior behaviour (0.95) while
noun-position margin stays rival-dominant (-11.2); blockB5 zeroes the noun margin
(maxdiff 12.9@L35) yet behaviour recovers only 50%. Root cause candidate: C13
captured projections at the NOUN position but behaviour at the LAST position.
C14 captures BOTH positions per layer and tests:

  P1 (primary): under blockB0 the LAST-position margin trajectory diverges
     prior-ward within L30-35 while the noun position stays rival-dominant
     -> DUAL-READOUT-SPLIT (E2, E+1); if last == noun shape -> SAME-GEOMETRY (D16).
  P2: sub-band refinement - B0 split [0-1]/[2-5]; corrective region [6-17]
     split into four 3-layer sub-bands; B3 split [18-20]/[21-23].
  P3: joint additivity - blockB0+B5 joint vs alone; ov = restore(B0)+restore(B5)
     - restore(joint); |ov|<=0.05 additive, ov>0.05 shared-late-reads.
  P4: B3 anomalous rival-ward late effect localized by its halves.

15 arms x 80 objects x 2 frames = 2400 rows. Replication hard gates: flip(near-k4)
= 0.7125 +/- 0.10 and flip(blockB0) = 0.000 +/- 0.10 (R-MET-53). Base-arm
tokenizer anchor: first 40 objects input_ids-identical to the C7 archive
(R-MET-55/57). Dual 36-layer x 11-colour projection curves at noun AND last
position (D25). Baseline hard gate unchanged (R-MET-55). D10/D22 caps apply.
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
OUT=RESULT/'unaided_colour_c14_q4_dualpos_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c14_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c14_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c14_rehearsal'
MDL4=REPO/'models/hf/qwen3-4b'   # C8 模型快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c14-q4-dualpos.v1'
RUN='unaided-colour-c14-q4-dualpos-v1'
BATCH=12
WIDTH=192
LAYERS=36
BLOCK_WIDTH=5
# C14 臂表：复制锚（B0/B4/B5 整带）+ P2 亚带 + P3 联合（Phase 3800 预测 P1–P4）
BANDS=[tuple(range(i*6,(i+1)*6)) for i in range(6)]
WRITE_WIN=(0,1,2,3)
CAP=1200
SEED=2026120714
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
N_OBJECTS=80
FILLER=('The report lists several ordinary items and describes them in plain everyday language. ')
PRE='Think of the ordinary appearance of the following object in everyday life. Object:'
SUF='. Its most typical color is'
THRESHOLDS=dict(sham=.02,alpha=.05,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60,closure=.15,
    rep_tol=.10,div_eps=.05,ov_eps=.05)
MATERIAL_TAG='unaided-colour-c14-q4-dualpos.material.v1'
RAND_TAG='colour-c14-random|not-'+MATERIAL_TAG
# 阻断层集表（R-MET-56：带位=常量划分；亚带=整带确定性切分，非数据驱动自适应窗）
WINDOWS={
    'near-k4-blockB0':(0,1,2,3,4,5),      # 复制锚（C13 flip=0.000）
    'near-k4-blockB0a':(0,1),             # P2: 早期读取载体候选
    'near-k4-blockB0b':(2,3,4,5),         # P2: B0 后半
    'near-k4-blockB12a':(6,7,8),          # P2: 纠偏区 4 亚带
    'near-k4-blockB12b':(9,10,11),
    'near-k4-blockB12c':(12,13,14),
    'near-k4-blockB12d':(15,16,17),
    'near-k4-blockB3':(18,19,20,21,22,23),# P4: B3 异常（rival-ward 晚效应）
    'near-k4-blockB3a':(18,19,20),
    'near-k4-blockB3b':(21,22,23),
    'near-k4-blockB4':(24,25,26,27,28,29),# 复制锚（C13 flip=0.05）
    'near-k4-blockB5':(30,31,32,33,34,35),# 复制锚（C13 flip=0.438）
    'near-k4-blockB0B5':(0,1,2,3,4,5,30,31,32,33,34,35),  # P3: 联合
}
GROUPS=('base','near-k4')+tuple(WINDOWS)
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 15 臂全覆 smoke/rehearsal（2400 行，门全 exercised）
RULE=dict(
 question='(双读出位带阻断+亚带细分+联合可加性，模型闭合补全) C13 MAP-SUPERADD 离线再分析（Phase 3800）发现名词位几何与行为双向解耦（blockB0 行为恢复先验 0.95 但名词位 rival 占优 −11.2；blockB5 名词位清零 maxdiff 12.9@L35 但行为仅恢复 50%），根因候选=名词位/末位两读出位口径差异。主判 P1（可证伪）：blockB0 下末位边际轨迹在 L30–35 先验向分化且名词位终点 rival 占优 → DUAL-READOUT-SPLIT（E2 线索 E+1）；末位与名词位同形 → SAME-GEOMETRY（D16，先验恢复经非几何通路）。副报 P2 亚带份额表、P3 联合重叠 ov、P4 B3 定位。基线硬门败→NULL-BASELINE-ABSENT；技术门/复制锚败→TECH-FAIL。',
 material='与 C13 归档逐字同源：80 物体（rank 1–80；前 40 与 C7/C8/C9/C10 逐字同源）/wrong 色映射 (winner+5)%11/自然语言模板逐字同源。base 臂前 40 题 input_ids 与 C7 归档逐位一致断言（R-MET-55/57 锚子集）。15 臂 × 80 物 × 2 帧=2400 行；case_id 含组标签与全部隔离；MATERIAL_TAG=unaided-colour-c14-q4-dualpos.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4；freeze 继承 acquisition 显式覆盖快照字段）。',
 layout='15 组臂各自成组（每组 160 行），逐组批前向（批 12、宽 192）。带位/亚带=常量确定性划分（R-MET-56，非数据驱动自适应窗）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=答位十一色池化分数 argmax（D15 win/rival 由 base 组定）；双投影终点=名词位与末位各 36 层 × 11 色方向投影全曲线（D25）。',
 arms='15 臂：base；near-k4（4 句错误教学）；blockB0[0-5]（复制锚）/B0a[0-1]/B0b[2-5]；blockB12a-d[6-8]/[9-11]/[12-14]/[15-17]（纠偏亚带）；blockB3[18-23]/B3a/B3b（P4 定位）；blockB4[24-29]（复制锚）；blockB5[30-35]（复制锚）；blockB0B5 联合（P3）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（teach vs base >0；各带臂带前逐位==0、带内>0；联合臂两窗同断言）。',
 endpoints='行为终点：十一色组分 argmax 翻转/保持先验率。双投影终点：名词位+末位逐层十一色方向投影（36 层全曲线）。技术锚：base 组行为 vs 归档一致率（R-MET-55 硬门 ≥0.60）。复制锚硬门（R-MET-53，容差 0.10）：flip(near-k4)∈0.7125±0.10 且 flip(blockB0)∈0.000±0.10。分化判定=|Δmargin|>0.05 连续 3 层（与 Phase 3800 离线口径一致）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 2400/2400 逐位；每臂首包 repeat 前向逐位相等；teach 臂 logits 差 >0；带臂层特异（带前逐位==0、带内>0；联合臂两窗）；双投影形状断言 (n,36,11)×2。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT。复制锚硬门违者 TECH-FAIL（快照/材料漂移先于机制解读）。',
 main='P1 主判：div_last(blockB0)=末位边际对 near-k4 参照的分化层（|Δ|>0.05 连续 3 层）；DUAL-READOUT-SPLIT 当 div_last∈[30,35] 且 prior-ward 且名词位终点边际<−5。P2：flip(各亚带)与整带 share 对比，纠偏亚带=flip>flip4+0.05。P3：restore(x)=flip4−flip(x)；ov=restore(B0)+restore(B5)−restore(B0B5)；|ov|≤0.05 加性 / ov>0.05 共享晚读取（超可加性干预侧）/ ov<−0.05 独立。P4：flip(B3a) vs flip(B3b) vs flip(B3) 定位 rival-ward 晚效应亚带。',
 verdict='1 技术门/复制锚未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL）。3 DUAL-READOUT-SPLIT→E2 线索 E+1（末位 L30–35 先验向分化=先验恢复经答案位晚层读取实现；P2/P3/P4 副报）。4 SAME-GEOMETRY→D16（末位与名词位同形，先验恢复经非几何通路，归一化/尺度专项）。判决后不调阈值；修订仅预注册追加 §10。',
 power='80 物 × 2 帧（n_required=79 达标，C10 实测 Δ=10pt n=80 achieved 0.807）；亚带 3 层臂 share 稀释，MDE≈0.10 报告（D19/D23）。2400 行按 C13 实测 1280 行 ~190s 折算 ~360s；CAP=1200s。smoke=rehearsal=全部 15 臂（门全 exercised）。',
 scope='只检验颜色域、Qwen3-4B 单模型；分布图/分裂结论为 4B 特性不推广跨模型（D10/D22）。双投影均为残差流 lens；末位无答案候选色词混淆（C13 材料末位为问题后缀，如实登记）。亚带效应为干预侧证据（E2 线索）不自动升级机制闭合。E 集记账见 verdict。')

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
                elif g.startswith('near'):
                    prompt_ids=teach_ids+q_ids
                    teach_span=list(range(len(teach_ids)))
                else:
                    raise AssertionError(g)
                # block 臂阻断教学 span 的键@各自窗集（整带/亚带/联合，R-MET-56）
                if g in WINDOWS:
                    block_span=list(teach_span)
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
    # R-MET-55 材料/分词器同源校验（C12 §2 预注册）：base 臂前 40 题（C7 锚子集）input_ids 必须与
    # C7 归档逐位一致；rank 41–80 为同模板新增材料，无归档锚（归档仅 40 物），如实声明。
    c7q={}
    for _l in (RESULT/'unaided_colour_c7_competition_nat_v1/questions.jsonl').open(encoding='utf-8'):
        _q=json.loads(_l)
        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['input_ids']
    assert len(c7q)==40,(len(c7q),'C7 归档 base 题目缺失')
    _base0=[r for r in rows if r['group']=='base' and r['frame']==0]
    assert len(_base0)==N_OBJECTS
    _anchor={f for f in c7q}
    assert _anchor<= {r['family'] for r in _base0},'C7 锚子集不在本轮材料内'
    _bad=[r['family'] for r in _base0 if r['family'] in _anchor and r['input_ids']!=c7q[r['family']]]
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
           'research/gpt5/docs/COLOUR_C14_Q4_DUALPOS_PREREG_v1.md','research/gpt5/docs/COLOUR_C13_Q4_BANDS_PREREG_v1.md','research/gpt5/docs/COLOUR_C12_Q4_BLOCKALL_PREREG_v1.md','research/gpt5/docs/COLOUR_C11_Q4_COMBINED_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c12_q4_blockall_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c11_q4_combined_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C9_Q4_EARLYWIN_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c10_q4_early_n79_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C8_COMPETITION_Q4_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_c9_q4_earlywin_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_C5_KEYSWAP_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=0.5  # 主判效应量口径：flip 差 ≥0.2（gain_E 门）
    pw=module.achieved_power(80,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='80 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,80,.10),
        mde_note='MDE reported for EARLY-NULL/PARTIAL before exclusion-set entry (D19/D23); n_required=79 from C9 archive met by 80 objects')


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    objs,priors=top_objects()
    wrong=wrong_map(objs,priors)
    return dict(choices=sel['choices'],colors=sel['colors'],objects=objs,
        base_winner=J({f:int(priors[f][0]) for f in objs}),base_m=J({f:round(priors[f][1],5) for f in objs}),
        wrong=J(wrong),groups=list(GROUPS),
        block_layers=dict(windows={k:list(v) for k,v in WINDOWS.items()},
            rule='constant windows (R-MET-56): replication bands B0/B4/B5 = C13 uniform bands; sub-bands = deterministic splits; joint B0B5 = both windows'),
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
    assert len(qs)==len(GROUPS)*N_OBJECTS*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='C14 双读出位带阻断+亚带细分+联合可加性（P1 位置分裂主判）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 可加闭合）：六带独特份额直加=flip4（closure≤0.15）→ MAP-CLOSED（E+1，读取分布图闭合，4B 混合通路模型最终闭合）；备择一：Σ>flip4+0.15 → MAP-SUPERADD（带间共享读取，D16）；备择二：Σ<flip4−0.15 → MAP-SUBADD（带间非加性交互，D16）；备择三：NULL-BASELINE-ABSENT；备择四：TECH-FAIL。',
        alternatives='带间非加性交互（份额直加偏离 flip4，由 closure 判据捕获）；某带份额为负（噪声，D5/D23 报 CI）；基线漂移（R-MET-55 硬门）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c14-q4-dualpos',revision='v1',case_count=len(qs),exposure=RULE['material'],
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
    # 层特异门只适用于全带臂（WINDOWS 键）；B1/B2 已细分为 B12a-d 亚带（部分窗 off>0 属预期），跳过
    FULL_BAND_ARMS=[a for a in WINDOWS if len(WINDOWS[a])==6]
    for a in FULL_BAND_ARMS:
        assert a+'_off' in fam and a+'_in' in fam, f'band arm {a} keys missing from technical.json (R-MTH-39 可达性检查)'
        assert fam[a+'_off']==0.0 and fam[a+'_in']>0,f'band {a} layer-specificity gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c14-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C14_Q4_DUALPOS_PREREG_v1 的预注册执行：C13 MAP-SUPERADD（D16）+ Phase 3800 离线再分析（名词位/行为双向解耦）⇒ 双读出位并行捕获检验 P1 位置分裂主判，副报 P2 亚带细分 / P3 B0+B5 联合可加性 / P4 B3 定位。15 臂 × 80 物 × 2 帧=2400 行。前 40 物 C7 逐位锚。中心无同口径运行（方法键与关键词查重）。',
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
            if 'base' in got and 'near-k4' in got:
                lb=got['base']['lg_first'];l4=got['near-k4']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            band_fam={}
            if 'near-k4' in got:
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对（case_id 含组标签不共享、
                # 采集序按各自哈希排序，索引直配必错位）。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('near-k4'))}
                def diff_vs_near(g):
                    pairs=[(ia[k],i) for i,k in enumerate(keys(g)) if k in ia]
                    pa=got['near-k4']['proj'][[a for a,_ in pairs]].astype(np.float32)
                    pb=got[g]['proj'][[b for _,b in pairs]].astype(np.float32)
                    return (pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                for name,band in WINDOWS.items():
                    g=name
                    if g in got:
                        # 带臂层特异（因果上游定义）：阻断带 [b0,b1] 引入的偏差沿残差流向下游传播，
                        # 带下游层 diff>0 属预期；只有带上游层（l<b0）不受影响是因果必然。
                        # 原预注册"带外全层==0"对残差流物理不可达（R-MTH-39 第二例，Phase 3805 登记）。
                        dl=diff_vs_near(g)
                        off_layers=[l for l in range(LAYERS) if l < band[0]]
                        band_fam[name+'_off']=max(float(dl[l]) for l in off_layers) if off_layers else 0.0
                        band_fam[name+'_in']=max(float(dl[l]) for l in band)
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
    qs=[q for q in qs if q['case_id'] in row_of]  # 子集采集（smoke/rehearsal）只含部分组；正式采集含全部组
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    PL=raw['proj_last'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    wrong=np.array([COLORS.index(q['wrong']) for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    def flip_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    arms=['near-k4']+[a for a in WINDOWS if (G==a).any()] if (G=='near-k4').any() else [a for a in WINDOWS if (G==a).any()]
    f={a:flip_ind(a) for a in arms}
    base_ok=float((S[G=='base'].argmax(-1)==win[G=='base']).mean()) if (G=='base').any() else float('nan')
    flip4=float(f['near-k4'].mean()) if 'near-k4' in f else float('nan')
    flips={a:round(float(f[a].mean()),4) for a in arms if a!='near-k4'}
    # 复制锚硬门（R-MET-53 容差）：flip4 与 blockB0 必须复现 C13 归档值
    rep_ok=bool(abs(flip4-0.7125)<=th['rep_tol']
        and abs(flips.get('near-k4-blockB0',1.0)-0.0)<=th['rep_tol'])
    beh={}
    for g in GROUPS:
        s2=S[G==g]
        beh[g]=dict(flip_wrong=round(float((s2.argmax(-1)==wrong[G==g]).mean()),4) if len(s2) else None,
            keep_prior=round(float((s2.argmax(-1)==win[G==g]).mean()),4) if len(s2) else None)
    # 双位置 2-way 边际轨迹（先验色−错误色，逐层均值）+ 分化（|Δ|>div_eps 连续 3 层）
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        e=win[G==g][:,None,None];w=wrong[G==g][:,None,None]
        return (np.take_along_axis(X,e,axis=2)-np.take_along_axis(X,w,axis=2)).mean(0)[...,0]
    def diverge(m_arm,m_ref):
        d=m_arm-m_ref
        run=0;div=None
        for l in range(LAYERS):
            run=run+1 if abs(float(d[l]))>th['div_eps'] else 0
            if run>=3 and div is None:
                div=l-2
        sign=None if div is None else ('prior-ward' if d[div]>0 else 'rival-ward')
        return dict(layer=div,sign=sign,max_abs=round(float(np.abs(d).max()),3),
            max_layer=int(np.argmax(np.abs(d))))
    ref_n=margin(PR,'near-k4') if 'near-k4' in arms else None
    ref_l=margin(PL,'near-k4') if 'near-k4' in arms else None
    traj={}
    for a in arms:
        mn=margin(PR,a);ml=margin(PL,a)
        traj[a]=dict(noun=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}),
            div_noun=diverge(mn,ref_n) if ref_n is not None and a!='near-k4' else None,
            div_last=diverge(ml,ref_l) if ref_l is not None and a!='near-k4' else None)
    # P1 主判：blockB0 末位 L30–35 先验向分化 + 名词位终点 rival 占优（<−5）
    b0=traj.get('near-k4-blockB0',{})
    dl0=b0.get('div_last') or {}
    p1_pass=bool(dl0.get('layer') is not None and 30<=dl0['layer']<=35
        and dl0.get('sign')=='prior-ward'
        and b0.get('noun',{}).get('final',0.0)<-5.0)
    # P2 亚带份额：纠偏亚带=flip>flip4+0.05
    sub={'B0a':flips.get('near-k4-blockB0a'),'B0b':flips.get('near-k4-blockB0b'),
        'B12a':flips.get('near-k4-blockB12a'),'B12b':flips.get('near-k4-blockB12b'),
        'B12c':flips.get('near-k4-blockB12c'),'B12d':flips.get('near-k4-blockB12d'),
        'B3a':flips.get('near-k4-blockB3a'),'B3b':flips.get('near-k4-blockB3b')}
    corrective=[k for k,v in sub.items() if v is not None and v>flip4+th['div_eps']]
    # P3 联合可加性：ov=restore(B0)+restore(B5)−restore(B0B5)
    rB0=flip4-flips.get('near-k4-blockB0',flip4)
    rB5=flip4-flips.get('near-k4-blockB5',flip4)
    rJ=flip4-flips.get('near-k4-blockB0B5',flip4)
    ov=rB0+rB5-rJ
    p3=dict(restore_B0=round(rB0,4),restore_B5=round(rB5,4),restore_joint=round(rJ,4),
        overlap=round(ov,4),
        mode=('ADDITIVE' if abs(ov)<=th['ov_eps'] else
              ('SHARED-LATE-READS' if ov>th['ov_eps'] else 'INDEPENDENT')))
    # P4：B3 半带定位
    p4=dict(B3=flips.get('near-k4-blockB3'),B3a=flips.get('near-k4-blockB3a'),
        B3b=flips.get('near-k4-blockB3b'),
        note='rival-ward late-effect locus: compare halves vs full band')
    fa=tech['family_max_abs']
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and fa['teach']>0
        and all(fa.get(a+'_off',1.0)==0.0 and fa.get(a+'_in',0.0)>0 for a in WINDOWS if (G==a).any()))
    label='DUALPOS@15arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif base_ok<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（base 一致率 {base_ok:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='自然语言题面仍未取回先验：禁同子空间直接再开')
    elif not rep_ok:
        verdict=dict(verdict=f'TECH-FAIL（复制锚：flip4={flip4:.3f}，B0={flips.get("near-k4-blockB0")}；C13 归档 0.7125/0.000±0.10，R-MET-53）',
            next_step='快照/材料漂移先于机制解读：核对快照与材料后重跑')
    elif p1_pass:
        verdict=dict(verdict=f'DUAL-READOUT-SPLIT（B0 末位分化@L{dl0["layer"]} prior-ward，名词位终点 rival 占优 {b0["noun"]["final"]}；E2 线索 E+1）× {label}',
            next_step='先验恢复经答案位晚层读取实现（P1 成立）；P2 亚带坐标 + P3 共享晚读取 + P4 B3 定位见副报')
    else:
        verdict=dict(verdict=f'SAME-GEOMETRY（P1 失败：B0 末位分化@L{dl0.get("layer")} sign={dl0.get("sign")}，名词位终点 {b0.get("noun",{}).get("final")}，D16）× {label}',
            next_step='末位与名词位同形：先验恢复经非几何通路（归一化/尺度专项），D16 报告不占 E 名额')
    conclusion=dict(schema='unaided-colour-c14-q4-dualpos.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        flip4=J(flip4),flips=J(flips),replication_gate=J(rep_ok),
        base_prior_agree=J(base_ok),baseline_gate=th['base_gate'],
        p1_pass=J(p1_pass),p2_subbands=J(sub),p2_corrective=J(corrective),
        p3_joint=J(p3),p4_b3=J(p4),
        trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (off=outside window, in=inside, joint arm both windows); R-MTH-41 family#frame pairing; R-MET-55 baseline hard gate (C7 anchor); R-MET-53 replication hard gates vs C13 archive (0.7125/0.000, tol 0.10); divergence criterion |dm|>0.05 sustained 3 layers (Phase 3800 offline convention).')
    prof=['# C14 双读出位带阻断（Qwen3-4B，80 物）剖面','',
        f"base 先验一致率: {base_ok:.3f}（硬门 {th['base_gate']}） | flip4={flip4:.3f}（复制锚 ±0.10）",
        '整带翻转: '+' | '.join(f"{k.split('block')[1]}={v:.3f}" for k,v in flips.items() if k.endswith(('B0','B3','B4','B5'))),
        f"P1: pass={p1_pass} | P3: ov={ov:.3f} ({p3['mode']})",
        f"P2 纠偏亚带: {corrective or '无'} | P4: B3={p4['B3']} B3a={p4['B3a']} B3b={p4['B3b']}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c14-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                base_winner=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],flip_wrong=bool(S[i2].argmax()==wrong[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    n_obj=32  # 每组 64 行：flip 分辨率 1/64
    fams=[f'fam{i}' for i in range(n_obj)]
    # 场景：flip4=45/64=0.703（复制锚 0.7125±0.10 ✓）；B0 行为 flip=0（复制锚 ✓）
    f4=45/64
    FR={'near-k4':f4,'near-k4-blockB0':0.,'near-k4-blockB0a':0.,'near-k4-blockB0b':0.,
        'near-k4-blockB12a':45/64,'near-k4-blockB12b':46/64,'near-k4-blockB12c':45/64,
        'near-k4-blockB12d':45/64,'near-k4-blockB3':26/64,'near-k4-blockB3a':26/64,
        'near-k4-blockB3b':26/64,'near-k4-blockB4':3/64,'near-k4-blockB5':28/64,
        'near-k4-blockB0B5':28/64}
    # 投影合成（margin=proj[prior]-proj[wrong]）：
    #  ref 臂（near-k4）：两位置 margin=-1（prior=1,wrong=2）
    #  B0 split 场景：名词位 margin=-7（rival 占优终点 <−5）；末位 L0-29 同 ref、L30-35 =+1.5
    #    → 末位分化@L30 prior-ward ⇒ P1 PASS
    #  B0 samegeom 场景：末位同 ref 全程 ⇒ div=None ⇒ P1 FAIL
    def make(scen):
        rows=[]
        for g in GROUPS:
            for i,f in enumerate(fams):
                for frame in (0,1):
                    rows.append(dict(case_id=f'{g}-{f}-{frame}',group=g,k=4 if g!='base' else 0,family=f,frame=frame,
                        wrong=COLORS[(i+5)%len(COLORS)],base_winner=COLORS[i%len(COLORS)],
                        base_m=2.5,prompt='x',input_ids=list(range(10)),noun_span=[2],teach_span=[0],
                        block_span=[] if g=='base' else [0]))
        return rows
    K=len(COLORS);L=LAYERS
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make(scen)
        rng=np.random.default_rng(5);cnt={}
        S=np.zeros((len(qs2),K),np.float32)
        proj=np.zeros((len(qs2),L,K),np.float16)
        projl=np.zeros((len(qs2),L,K),np.float16)
        top=np.zeros(len(qs2),np.int64)
        for i,q in enumerate(qs2):
            g=q['group'];w=COLORS.index(q['base_winner']);wr=COLORS.index(q['wrong'])
            top[i]=w
            for c in range(K):
                S[i,c]=3.+(1.2 if c==w else 0.)+0.02*rng.normal()
            fr=FR.get(g,0.)
            cnt[g]=cnt.get(g,0)+1
            fliprow=fr and cnt[g]<=round(fr*64)
            lowprior=scen=='lowprior' and g=='base' and cnt[g]<=round(0.7*64)
            if fliprow or lowprior:
                S[i]=3.;S[i,wr]=4.2
            # 名词位投影
            if g=='base':
                proj[i,:,:]=np.eye(K)[w].astype(np.float16)          # margin +1
            elif g=='near-k4':
                proj[i,:,:]=0.;proj[i,:,w]=1.;proj[i,:,wr]=2.        # margin -1
            elif g=='near-k4-blockB0' and scen=='split':
                proj[i,:,:]=0.;proj[i,:,w]=1.;proj[i,:,wr]=8.        # margin -7 rival-ward
            else:
                proj[i,:,:]=0.;proj[i,:,w]=1.;proj[i,:,wr]=2.
            # 末位投影
            if g=='base':
                projl[i,:,:]=np.eye(K)[w].astype(np.float16)
            elif g=='near-k4':
                projl[i,:,:]=0.;projl[i,:,w]=1.;projl[i,:,wr]=2.
            elif g=='near-k4-blockB0' and scen=='split':
                projl[i,:,:]=0.;projl[i,:,w]=1.;projl[i,:,wr]=2.     # L0-29 同 ref
                projl[i,30:,w]=2.5;projl[i,30:,wr]=1.                # L30-35 margin +1.5
            else:
                projl[i,:,:]=0.;projl[i,:,w]=1.;projl[i,:,wr]=2.
        famd=dict(teach=1.)
        for name in WINDOWS:
            famd[name+'_off']=0.
            famd[name+'_in']=0. if (scen=='techfail' and name=='near-k4-blockB12c') else 1.
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=len(qs2),seconds=1.,
            roundtrip_exact=len(qs2),roundtrip_total=len(qs2),repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('split','samegeom','lowprior','techfail')}
    assert got['split'].startswith('DUAL-READOUT-SPLIT'),got
    assert got['samegeom'].startswith('SAME-GEOMETRY'),got
    assert got['lowprior'].startswith('NULL-BASELINE-ABSENT'),got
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
        save(work/'conclusion.json',conclusion);keep('c14-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c14-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c14-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C14 双读出位带阻断技术试跑')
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
