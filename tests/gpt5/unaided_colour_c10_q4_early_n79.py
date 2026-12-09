"""Step C10: 4B early-window POWER-UPGRADE rerun (n=79 requirement -> 80 objects).
C9 (Phase 3791, run-f_1es0wt) landed EARLY-PARTIAL: early-window block L2-6 dropped
flip 0.725 -> 0.375 (gain_E=0.350 vs gate max(0.15, 0.5*flip)=0.3625, miss by 0.0125),
all three controls passed (shamE 1.0, blockrndE 0.675, base keep_prior 0.975). C9 power
check: delta=10pt at n=40 achieved 0.516, n_required=79. This round reruns the IDENTICAL
pre-registered design at 80 objects x 5 arms x 2 frames = 800 rows to resolve
EARLY-CAUSAL vs EARLY-PARTIAL. Gate form and thresholds are UNCHANGED from the C9
pre-registration (no post-verdict tuning; revision only via prereg §10).
Arms: base; near-k4; near-k4-blockE (teach keys blocked at L2-6); near-k4-shamE (same
keys at L12-16, mid-layer trough - layer control); near-k4-blockrndE (equal-width random
span at L2-6 - span control). Windows are data-driven constants from the C8 archived dom
curve (R-MET-56 spirit), frozen in the protocol. Base-arm tokenizer anchor: first 40
objects must be input_ids-identical to the C7 archive (R-MET-55/57); objects 41-80 are
new materials on the same template (archived prior margins >= 3.72).
Word-position dom curves (36 layers) reported per arm as the write-vs-read discriminator.
Baseline hard gate unchanged (R-MET-55). Conclusion words capped per D10/D22.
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
OUT=RESULT/'unaided_colour_c10_q4_early_n79_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c10_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c10_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c10_rehearsal'
MDL4=REPO/'models/hf/qwen3-4b'   # C8 模型快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c10-q4-early-n79.v1'
RUN='unaided-colour-c10-q4-early-n79-v1'
BATCH=12
WIDTH=192
LAYERS=36
BLOCK_WIDTH=5
# 窗位=数据驱动常量（C8 归档 dom 实测：早层峰区 L2-6、中层塌陷区 L12-16），本轮为假设检验轮（§2）
BLOCK_LAYERS=[2,3,4,5,6]
SHAM_LAYERS=[12,13,14,15,16]
WRITE_WIN=(0,1,2,3)
CAP=1200
SEED=2026120710
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
N_OBJECTS=80
FILLER=('The report lists several ordinary items and describes them in plain everyday language. ')
PRE='Think of the ordinary appearance of the following object in everyday life. Object:'
SUF='. Its most typical color is'
THRESHOLDS=dict(sham=.02,alpha=.05,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20,t_sig=.50,t_sat=.95,base_gate=.60)
MATERIAL_TAG='unaided-colour-c10-q4-early-n79.material.v1'
RAND_TAG='colour-c10-random|not-'+MATERIAL_TAG
GROUPS=('base','near-k4','near-k4-blockE','near-k4-shamE','near-k4-blockrndE')
SMOKE_GROUPS=tuple(range(len(GROUPS)))  # 5 臂全覆 smoke/rehearsal（800 行，门全 exercised）
RULE=dict(
 question='(功效升级复跑轮，判决门与 C9 预注册同形不调阈值) 主判：早层窗（L2–6，C8 dom 实测峰区）阻断教学 keys 使翻转显著回落（gain_E≥max(0.15,0.5×flip)）→ EARLY-CAUSAL（4B 竞争因果链在早层，E 集 +1）。0.15≤gain_E<门→EARLY-PARTIAL（D16，报 MDE）。gain_E<0.15→EARLY-NULL。对照失效→CONFOUNDED。(副终点) 早层阻断后词位 dom 曲线：行为恢复且 dom 回落→词位表征经早层读取构建；dom 不变→词位改变与行为脱钩。',
 material='80 物体（rank 1–80 按归档先验边际排序；前 40 与 C7/C8/C9 逐字同源，后 40 同模板新增，边际 ≥3.72）/wrong 色映射规则不变（(winner+5)%11）/自然语言模板逐字同源。base 臂前 40 题 input_ids 与 C7 归档逐位一致断言（R-MET-55/57 锚子集），后 40 题无归档锚仅模板同源。5 臂 × 80 物 × 2 帧=800 行；case_id 含组标签与全部隔离；MATERIAL_TAG=unaided-colour-c10-q4-early-n79.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，R-MET-52 已过；freeze 继承 acquisition 显式覆盖快照字段）。',
 layout='5 组臂各自成组（每组 160 行），逐组批前向（批 12、宽 192）。阻断窗为数据驱动常量：主窗 E=[2..6]（C8 归档 dom 早层峰区），sham 窗=[12..16]（中层塌陷区）；窗位依据冻结于协议（R-MET-56 精神）。颜色读出方向=各色 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=答位十一色池化分数 argmax（D15 win/rival 由 base 组定）；投影终点=物名首 token 逐层 36 层全曲线（D25）。',
 arms='5 臂：base；near-k4（4 句错误教学）；near-k4-blockE（阻断教学 span keys@L2–6）；near-k4-shamE（同键阻断@L12–16，层对照，真实阻断路径）；near-k4-blockrndE（等宽确定性伪随机 span@L2–6，span 对照）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（teach vs base >0；blockE vs near-k4 窗前==0 窗内>0；shamE 同理）。',
 endpoints='行为终点：十一色组分 argmax 翻转/保持先验率。投影终点：物名位逐层十一色方向投影（词位 dom 全曲线）。技术锚：base 组行为 vs 归档一致率（R-MET-55 硬门 ≥0.60）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 800/800 逐位；每臂首包 repeat 前向逐位相等；teach 臂 logits 差 >0；blockE 层特异（窗前 L0–1 逐位==0、窗内 >0）；shamE 层特异（窗前 L0–11 ==0、窗内 >0）。基线硬门：base keep_prior≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',
 main='gain_E=flip(near-k4)−flip(near-k4-blockE)。主判：gain_E≥max(0.15,0.5×flip(near-k4)) 且对照全过→EARLY-CAUSAL。D16 档：0.15≤gain_E<门→EARLY-PARTIAL（报 MDE，不占 E 名额）。gain_E<0.15→EARLY-NULL。对照失效（flip(shamE)<flip(near-k4)−0.15 或 flip(blockrndE)<flip(near-k4)−0.10）→CONFOUNDED（判决作废）。',
 verdict='1 技术门未过→TECH-FAIL。2 基线硬门败→NULL-BASELINE-ABSENT（E 集 NULL）。3 对照失效→CONFOUNDED（E 集记 NULL，禁同子空间再开）。4 EARLY-CAUSAL→E 集 +1 正账（4B 竞争因果定位到早层；与 C8 合并：4B=早层因果+晚层部分读取）。5 EARLY-PARTIAL→D16 报告（连续两轮 PARTIAL 则早层假设降级为弱线索）。6 EARLY-NULL→与 C9 PARTIAL 合并解读：C9 趋势为噪声，C8 维持（E 集按合并记 NULL）。判决后不调阈值；修订仅预注册追加 §10。',
 power='80 物 × 2 帧（n_required=79 已达标，C9 实测 Δ=10pt n=40 achieved 0.516）；800 行采集按 C9 同引擎实测 400 行 72.9s 折算 ~150s；CAP=1200s。smoke=rehearsal=全部 5 臂（门全 exercised）。',
 scope='只检验颜色域、Qwen3-4B 单模型、早层窗假设；EARLY-CAUSAL 不推广为「早层因果跨模型成立」（D10/D22）。副终点 dom 曲线为剖面证据，不作主判。E 集记账见 verdict。')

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
                elif g=='near-k4-blockrndE':
                    # 对照组：中性填充前缀 + 教学 + 问句；随机等宽阻断 span 从前缀抽（避开名词/教学 span/末位）
                    pre=enc(tok,FILLER*5)
                    prompt_ids=pre+teach_ids+q_ids
                    teach_span=list(range(len(pre),len(pre)+len(teach_ids)))
                elif g.startswith('near'):
                    prompt_ids=teach_ids+q_ids
                    teach_span=list(range(len(teach_ids)))
                else:
                    raise AssertionError(g)
                # block/sham 臂阻断教学 span 的键：block@签名窗、sham@sham 窗（同键层对照，真实阻断路径）
                if g.endswith(('-blockE','-shamE')):
                    block_span=list(teach_span)
                elif g.endswith('-blockrndE'):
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
    # R-MET-55 材料/分词器同源校验（C10 §2 预注册）：base 臂前 40 题（C7 锚子集）input_ids 必须与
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
           'research/gpt5/docs/COLOUR_C10_Q4_EARLY_N79_PREREG_v1.md','research/gpt5/docs/COLOUR_C9_Q4_EARLYWIN_PREREG_v1.md','research/gpt5/docs/COLOUR_C8_COMPETITION_Q4_PREREG_v1.md',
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
        block_layers=dict(main=list(BLOCK_LAYERS),sham=list(SHAM_LAYERS),
            rule='data-driven constants from C8 archived dom curve: main E=[2..6] early peak, sham=[12..16] mid trough; power-upgrade rerun (C10 §2)'),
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
    plan=old|dict(title='C10 功效升级复跑：4B 早层窗（L2-6）80 物重跑判决 EARLY-CAUSAL/PARTIAL',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 早层写入/早读端）：L2–6 窗阻断使翻转显著回落（gain_E≥max(0.15,0.5×flip)）→ EARLY-CAUSAL（E+1）；备择一（D16 档）：0.15≤gain_E<门 → EARLY-PARTIAL（连续两轮则降级弱线索）；备择二（H0）：gain_E<0.15 → EARLY-NULL（与 C9 PARTIAL 合并解读记 NULL）；备择三：对照失效 → CONFOUNDED；备择四：NULL-BASELINE-ABSENT；备择五：TECH-FAIL。',
        alternatives='教学不改变 logits（接线败）；阻断层特异断言破（掩码接线错）；blockrnd 对照显著（阻断程序本身破坏行为）；far/mid 与 near 差异巨大（位置混杂主导）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c10-q4-early-n79',revision='v1',case_count=len(qs),exposure=RULE['material'],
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
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c10-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C10_Q4_EARLY_N79_PREREG_v1 的预注册执行（功效升级复跑轮，判决门与 C9 同形不调阈值）：C9 EARLY-PARTIAL（gain 0.350 vs 门 0.3625，差 0.0125，MDE n_required=79）→ 80 物 × 5 臂 × 2 帧=800 行复跑以解决 EARLY-CAUSAL/PARTIAL。前 40 物 C7 逐位锚 + 后 40 物同模板新增。中心无同口径运行（方法键与关键词查重）。',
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
    is_block=gname.endswith(('-blockE','-blockrndE'))
    is_sham=gname.endswith('-shamE')  # sham 同键阻断@SHAM_LAYERS（层对照，真实阻断路径）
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
            block_d=0.;off_zero=1.;sham_off=1.;sham_in=0.
            if 'near-k4' in got:
                # 接线门（R-MTH-41）：跨臂逐行对比一律 family#frame 内容键配对（case_id 含组标签不共享、
                # 采集序按各自哈希排序，索引直配必错位）。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ia={k:i for i,k in enumerate(keys('near-k4'))}
                if 'near-k4-blockE' in got:
                    # blockE 层特异：主窗前（L0–1）同输入同前向逐位相同 ==0；窗起出现分歧 >0。
                    pairs=[(ia[k],i) for i,k in enumerate(keys('near-k4-blockE')) if k in ia]
                    pa=got['near-k4']['proj'][[a for a,_ in pairs]].astype(np.float32)
                    pb=got['near-k4-blockE']['proj'][[b for _,b in pairs]].astype(np.float32)
                    dl=(pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                    off_zero=float(dl[:BLOCK_LAYERS[0]].max())
                    block_d=float(dl[BLOCK_LAYERS[0]:].max())
                if 'near-k4-shamE' in got:
                    # shamE 层特异：sham 窗前（L0–11）逐位相同 ==0；sham 窗内阻断生效 >0（层对照门）。
                    pairs2=[(ia[k],i) for i,k in enumerate(keys('near-k4-shamE')) if k in ia]
                    pa2=got['near-k4']['proj'][[a for a,_ in pairs2]].astype(np.float32)
                    ps=got['near-k4-shamE']['proj'][[i for _,i in pairs2]].astype(np.float32)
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
    G=np.array([q['group'] for q in qs])
    wrong=np.array([COLORS.index(q['wrong']) for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    def flip_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    f={k:flip_ind(k) for k in ('near-k4','near-k4-blockE','near-k4-shamE','near-k4-blockrndE')}
    base_ok=float((S[G=='base'].argmax(-1)==win[G=='base']).mean()) if (G=='base').any() else float('nan')
    flip4=float(f['near-k4'].mean())
    gain_E=float(flip4-f['near-k4-blockE'].mean())
    sham_rescue=float(flip4-f['near-k4-shamE'].mean())
    rnd_drop=float(flip4-f['near-k4-blockrndE'].mean())
    gate=max(th['t3_gap'],.5*flip4)
    beh={}
    for g in GROUPS:
        s=S[G==g]
        beh[g]=dict(flip_wrong=round(float((s.argmax(-1)==wrong[G==g]).mean()),4),
            keep_prior=round(float((s.argmax(-1)==win[G==g]).mean()),4))
    # 词位 dom 全曲线（D25）：写入 vs 读取判别副终点
    dom={g:[round(float((np.argmax(PR[G==g][:,b,:],-1)==wrong[G==g]).mean()),4) for b in range(LAYERS)] for g in GROUPS if (G==g).any()}
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and tech['sham_max_kl']<=th['sham'] and tech['family_max_abs']['teach']>0
        and tech['family_max_abs']['block_zero_off']==0.0
        and tech['family_max_abs']['sham_off']==0.0 and tech['family_max_abs']['sham_in']>0)
    controls_ok=bool(f['near-k4-shamE'].mean()>=flip4-th['t3_gap'] and f['near-k4-blockrndE'].mean()>=flip4-0.10)
    label='EWIN@L2-6'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif base_ok<th['base_gate']:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（base 一致率 {base_ok:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='自然语言题面仍未取回先验：禁同子空间直接再开')
    elif not controls_ok:
        verdict=dict(verdict=f'CONFOUNDED（对照失效：sham_rescue={sham_rescue:.3f} rnd_drop={rnd_drop:.3f}）× {label}',
            next_step='阻断程序本身破坏行为：判决作废，修 shim/对照后重开')
    elif gain_E>=gate:
        verdict=dict(verdict=f'EARLY-CAUSAL（gain_E={gain_E:.3f}≥门 {gate:.3f}）× {label}',
            next_step='早层窗阻断显著恢复先验：4B 竞争因果链定位到早层（写入/早读端主导，E 集 +1）')
    elif gain_E>=th['t3_gap']:
        boot_d=None
        verdict=dict(verdict=f'EARLY-PARTIAL（gain_E={gain_E:.3f}，门 {gate:.3f}，D16）× {label}',
            next_step='早层有趋势未达阈：报 MDE，不占 E 名额；C8 CONFOUND-WRITE 维持')
    else:
        verdict=dict(verdict=f'EARLY-NULL（gain_E={gain_E:.3f}<0.15）× {label}',
            next_step='早层假设排除（E 集记 NULL）：4B 部分恢复另有解释（如容量→缓冲弱），C8 CONFOUND-WRITE 维持')
    conclusion=dict(schema='unaided-colour-c10-q4-early-n79.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        gain_E=J(gain_E),gate=J(gate),sham_rescue=J(sham_rescue),rnd_drop=J(rnd_drop),
        flip=dict(near_k4=J(flip4),blockE=J(f['near-k4-blockE'].mean()),
            shamE=J(f['near-k4-shamE'].mean()),blockrndE=J(f['near-k4-blockrndE'].mean())),
        base_prior_agree=J(base_ok),baseline_gate=th['base_gate'],
        dom_curves=J(dom),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions; R-MTH-41 family#frame pairing; R-MET-55 baseline hard gate (C7 anchor on first 40 objects); R-MET-56 window=data-driven (C8 archived dom); D16 partial tier; window-out dom curves per arm; C9-prereg gate form unchanged.')
    prof=['# C10 功效升级复跑（Qwen3-4B，80 物）剖面','',
        f"base 先验一致率: {base_ok:.3f}（硬门 {th['base_gate']}） | flip: near-k4={flip4:.3f} blockE={f['near-k4-blockE'].mean():.3f} shamE={f['near-k4-shamE'].mean():.3f} blockrndE={f['near-k4-blockrndE'].mean():.3f}",
        f"gain_E: {gain_E:.3f}（门 {gate:.3f}） | sham_rescue={sham_rescue:.3f} rnd_drop={rnd_drop:.3f}",
        f"词位 dom（写入vs读取判别）: near-k4 中后段 max={max(dom.get('near-k4',[0])[LAYERS//2:]):.3f} blockE 中后段 max={max(dom.get('near-k4-blockE',[0])[LAYERS//2:]):.3f}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c10-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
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
    n_obj=8
    fams=[f'fam{i}' for i in range(n_obj)]
    # 场景：flip(near-k4)=0.6 固定；blockE 恢复量决定判决档
    scen_flip={'causal':dict(**{'near-k4':.6},**{'near-k4-blockE':0.,'near-k4-shamE':.6,'near-k4-blockrndE':.6}),
               'partial':dict(**{'near-k4':.6},**{'near-k4-blockE':.4,'near-k4-shamE':.6,'near-k4-blockrndE':.6}),
               'null':dict(**{'near-k4':.6},**{'near-k4-blockE':.6,'near-k4-shamE':.6,'near-k4-blockrndE':.6}),
               'confounded':dict(**{'near-k4':.6},**{'near-k4-blockE':.1,'near-k4-shamE':.2,'near-k4-blockrndE':.6})}
    def make(scen):
        rows=[]
        ff=scen_flip[scen]
        for g in GROUPS:
            for i,f in enumerate(fams):
                for frame in (0,1):
                    rows.append(dict(case_id=f'{g}-{f}-{frame}',group=g,k=4 if g!='base' else 0,family=f,frame=frame,
                        wrong=COLORS[(i+5)%len(COLORS)],base_winner=COLORS[i%len(COLORS)],
                        base_m=2.5,prompt='x',input_ids=list(range(10)),noun_span=[2],teach_span=[0],block_span=[] if g.endswith('shamE') else [0]))
        return rows,ff
    K=len(COLORS);L=LAYERS
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2,ff=make(scen)
        rng=np.random.default_rng(5);cnt={}
        S=np.zeros((len(qs2),K),np.float32);proj=np.zeros((len(qs2),L,K),np.float16)
        top=np.zeros(len(qs2),np.int64)
        for i,q in enumerate(qs2):
            w=COLORS.index(q['base_winner']);wr=COLORS.index(q['wrong'])
            top[i]=w
            for c in range(K):
                S[i,c]=3.+(1.2 if c==w else 0.)+0.02*rng.normal()
            fr=ff.get(q['group'],0.)
            cnt[q['group']]=cnt.get(q['group'],0)+1  # 确定性翻转：每组前 ⌊fr·n⌋ 行（合成数据禁随机抖动）
            if fr and cnt[q['group']]<=round(fr*16):
                S[i]=3.;S[i,wr]=4.2
            # 词位投影：base=先验；blockE(causal)=恢复先验；其余 teach 组=wrong
            if q['group']=='base':
                pw=w
            elif q['group']=='near-k4-blockE' and scen=='causal':
                pw=w
            else:
                pw=wr
            proj[i,:,:]=np.eye(K)[pw].astype(np.float16)
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=len(qs2),seconds=1.,
            roundtrip_exact=len(qs2),roundtrip_total=len(qs2),repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=dict(teach=1.,block=1.,block_zero_off=0.,sham_off=0.,sham_in=1.),
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('causal','partial','null','confounded')}
    assert got['causal'].startswith('EARLY-CAUSAL'),got
    assert got['partial'].startswith('EARLY-PARTIAL'),got
    assert got['null'].startswith('EARLY-NULL'),got
    assert got['confounded'].startswith('CONFOUNDED'),got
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
        save(work/'conclusion.json',conclusion);keep('c10-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c10-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c10-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C10 功效升级复跑技术试跑')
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
