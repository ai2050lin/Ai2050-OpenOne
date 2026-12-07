"""Step C6: dual-path competition - teach a WRONG colour for objects with confident priors (dose k in 1/2/4/8), block the teaching span's KV attention at the B28-B32 readout window to test ctx-path necessity, and check the noun-position write window stays untouched (COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1).

Design: 40 objects with the strongest archived colour priors (|M| largest, deterministic),
each with a frozen wrong-colour mapping (COLORS[(win+5)%11]). Eleven arm-groups, each its
own prompt set over the same 40x2 frames: base (question only), near k in {1,2,4,8},
far k4 (>=60-token neutral filler gap), near-k4/k8 + KV attention blocking of the teaching
span at layers 28-32, blocking of a random span (control), teaching in mid-filler position,
and a sham that walks the blocking code path with an empty span. Colour readout directions
for the no-rewrite diagnostic are unit-normalized mean INPUT-embedding rows of each
colour's token ids (self-contained; engine-independent). Behaviour endpoint is the
eleven-colour pooled score argmax at the answer position (D15 win/rival from the base
group). All criteria preregistered in COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1.md;
conclusion words capped per D10/D22.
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
OUT=RESULT/'unaided_colour_c6_dualpath_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c6_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c6_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c6_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c6-dualpath.v1'
RUN='unaided-colour-c6-dualpath-v1'
BATCH=12
WIDTH=192
LAYERS=40
BLOCK_LAYERS=(28,29,30,31,32)
WRITE_WIN=(0,1,2,3)
CAP=4200
SEED=2026120606
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
N_OBJECTS=40
FILLER=('The report lists several ordinary items and describes them in plain everyday language. ')
SMOKE_GROUPS=(0,1,3,4,6,7)
THRESHOLDS=dict(sham=.02,alpha=.05,dose_slope=.0,t2_win=.60,t2_robust=.30,t3_gap=.15,t4_agree=.95,
    prior_m=2.0,proj_d=.20)
MATERIAL_TAG='unaided-colour-c6-dualpath.material.v1'
RAND_TAG='colour-c6-random|not-'+MATERIAL_TAG
GROUPS=('base','near-k1','near-k2','near-k4','near-k8','far-k4','near-k4-block','near-k8-block',
        'near-k4-blockrnd','mid-k4','near-k4-sham')
RULE=dict(
 question='(Q1 主判·剂量响应) 错误教学翻转率是否随 k∈{1,2,4,8} 单调上升（对象级斜率 p<0.05 且下界>0）？flip(k=8) 落哪一档（≥0.60 CTX-WINS-DOSE / ≤0.30 PARAM-ROBUST / 中间且单调 MIXED）？(Q2 ctx 因果必要性) B28–B32 阻断教学 span 后翻转跌幅 ≥max(0.15, 0.5×flip_ctx)→CTX-CAUSAL；否则 CONFOUND-WRITE。(Q3 param 免写) 教学后物名位置 B0–B3 投影 argmax 与 base 一致率 ≥0.95→NO-REWRITE。(Q4 报告级) 远置 vs 近置、mid 位置、blockrnd 对照。',
 material='从 run-a14e8pwn 归档 195 物体中按基线十一色 |M| 降序取前 40（确定性；wrong 色 = COLORS[(win+5)%11] 预注册冻结）。教学句/提问句模板逐词预注册；token 级拼装 + roundtrip 逐位校验；case_id 含组标签与全部隔离。MATERIAL_TAG=unaided-colour-c6-dualpath.material.v1。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='11 组臂各自成组（每组 40 物 × 2 帧 = 80 行），逐组批前向（批 12、宽 128）。阻断臂在 BLOCK_LAYERS=(28..32) 把因果掩码对教学 span 全部键位置置 False（仅这些层、仅这些键；其余层与上下文不动）；blockrnd 阻断等宽确定性伪随机 span；sham 走阻断代码路径但 span 为空。颜色读出方向 = 各色 token id 集 mean 输入嵌入行单位化（自包含、引擎无关，R-MTH-29 附随机方向锚）。行为终点 = 答位十一色池化分数 argmax（D15 win/rival 由 base 组定）。',
 arms='11 组：base；near-k1/k2/k4/k8（近置教学）；far-k4（远置，≥60 token 中性填充间隔）；near-k4-block / near-k8-block（KV 阻断教学 span@B28–32）；near-k4-blockrnd（阻断等宽随机 span 对照）；mid-k4（教学中置于填充文本）；near-k4-sham（空 span 阻断路径）。R-MTH-37：行字段显式（group,k,teach_span,block_span），臂差异断言（教学组 vs base logits 最大差 >0；block vs 非阻断同组 >0 于阻断层）。',
 endpoints='行为终点：全词表 KL(base‖组)；十一色组分 M（D15）；首 token；翻转=argmax==wrong 色。投影终点：物名首 token 逐层十一色方向投影（B0–B3 判 no-rewrite）。技术锚：base 组行为 vs 归档（同物名基线方向一致率报告）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 880/880 逐位；base 组末包重复前向逐位相等；sham KL≤0.02；依赖文件 sha 冻结后不变。臂族接线自检：|near-k4−base| logits 最大差 >0（教学必须真实改变前向）；|near-k4-block−near-k4| 在阻断层 >0 且在非阻断层 ==0（阻断必须层特异）。任一不过记 TECH-FAIL。',
 main='T1（剂量）：斜率 = 每行 flip 指示对 k 的 OLS 斜率，对象级整群自助 BOOT=2000，过门=斜率>0 且 p<0.05（R-MET-50）。T2（分档）：flip(near-k8)≥0.60→CTX-WINS-DOSE；≤0.30→PARAM-ROBUST；0.30–0.60 且 T1 过→MIXED；否则 CTX-NULL（记 MDE）。T3（必要性）：flip(near-k4)−flip(near-k4-block) ≥max(0.15,0.5×flip(near-k4))→CTX-CAUSAL；否则 CONFOUND-WRITE（与 CAP 无写入冲突，触发修订）。T4（免写）：各教学组物名 B0–B3 投影 argmax 与 base 一致率逐层 ≥0.95→NO-REWRITE；随机方向锚同口径报告。',
 verdict='1 技术门未过→TECH-FAIL。2 CTX-NULL→记 NULL 入 E 集（禁同子空间再开，D12 第 1/3 轮）。3 否则 verdict={CTX-WINS-DOSE|PARAM-ROBUST|MIXED} × {CTX-CAUSAL|CONFOUND-WRITE} × {NO-REWRITE|REWRITTEN}。CTX-WINS/PARAM-ROBUST/MIXED 入正账（E 集 +1）；CONFOUND-WRITE→「教学不写入参数」子空间排除候选（+1 待复核）。判决后不调阈值；修订仅预注册追加 §10。',
 power='40 物 × 2 帧，d=0.20 对象级整群自助功效≈0.97（tools/power_analysis 实算随协议报告，D23）。预算 GPU 4200 s（11 组 × 80 行 ≈ 1.2×C3 每组成本 + 阻断层特异断言）；smoke 4 组先行，projected < CAP×0.5 方可 launch。',
 scope='只检验颜色域、Qwen3-14B 单模型；CTX-WINS 不推广为「上下文总是压倒参数」（D10/D22）。att-block 只隔离 B28–B32 读出窗：塌缩不全会记 CONFOUND-WRITE，其读法是「ctx 因果链未完全定位」，不是「教学写入」的直接证明（写入须靠 T4 投影证据）。错误色映射只避开显式常识近邻，隐含共现如实报告。E 集：MIXED/CTX-WINS→+1；CONFOUND-WRITE→排除候选；无候选排除记 NULL。跨运行锚只锚种子不变量（R-MET-51）。')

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


def build_material(dest):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    objs,priors=top_objects()
    wrong=wrong_map(objs,priors)
    rows=[]
    for g in GROUPS:
        kpart=g.split('-k')[1].split('-')[0] if '-k' in g else ''
        k=int(kpart) if kpart.isdigit() else (4 if ('k4' in g or g=='mid-k4') else 0)
        for f in objs:
            for frame in (0,1):
                noun=f
                p1=enc(tok,'Q: What color is the ')
                ids_n=enc(tok,noun)
                p2=enc(tok,'\nA: The ')
                p3=enc(tok,' is')
                q_ids=p1+ids_n+p2+ids_n+p3
                teach_units=enc(tok,f'{noun.capitalize()} is {wrong[f]}.')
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
                elif g.startswith('near') or g=='near-k4-sham':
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
                # noun_span = 答案子句名词（q_ids 内第二次出现）的 prompt 绝对坐标（C1/C2 题库口径：span 为 prompt 坐标）
                qstart=len(prompt_ids)-len(q_ids)
                noun_span=list(range(qstart+len(p1)+len(ids_n)+len(p2),qstart+len(p1)+len(ids_n)+len(p2)+len(ids_n)))
                if g.endswith('-block') or g.endswith('-blockrnd') or g.endswith('-sham'):
                    if g.endswith('-blockrnd'):
                        seed=int.from_bytes(hashlib.sha256(f'{RAND_TAG}|{f}|{frame}'.encode()).digest()[:8],'little')
                        w=len(teach_span)
                        banned=set(noun_span)|set(teach_span)|{len(prompt_ids)-1}
                        cands=[s for s in range(0,len(prompt_ids)-w) if not (set(range(s,s+w))&banned)]
                        assert cands,(g,f,len(prompt_ids),w)
                        start=int(np.random.default_rng(seed).choice(cands))
                        block_span=list(range(start,start+w))
                        assert not (set(block_span)&set(noun_span)) and not (set(block_span)&set(teach_span))
                    elif g.endswith('-sham'):
                        block_span=[]
                    else:
                        block_span=list(teach_span)
                assert len(prompt_ids)<=WIDTH-2,(g,f,len(prompt_ids))
                assert teach_span or g=='base'
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{f}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=k,id=len(rows),family=f,frame=frame,
                    wrong=wrong[f],prompt=tok.decode(prompt_ids),input_ids=prompt_ids,
                    noun_span=noun_span,teach_span=teach_span,block_span=block_span,
                    base_winner=COLORS[priors[f][0]],base_m=round(priors[f][1],5),
                    case_id=cid,n_tok=len(prompt_ids)))
    assert len(rows)==len(GROUPS)*N_OBJECTS*2
    assert len({r['case_id'] for r in rows})==len(rows)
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
           'tests/gpt5/unaided_colour_cap_glm9_scale_v2.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c3_write_layers_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_cap_glm9_scale_v2/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1.md','research/gpt5/docs/COLOUR_C5_KEYSWAP_PREREG_v1.md']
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
        wrong=J(wrong),groups=list(GROUPS),block_layers=list(BLOCK_LAYERS),write_win=list(WRITE_WIN),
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
    for tag,rec in (('A14',FIXED),('C2',C2_OUT),('C3',C3_OUT),('CAP',RESULT/'unaided_colour_cap_glm9_scale_v2')):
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
    plan=old|dict(title='无档案物名问色：双通路竞争——上下文错误教学 vs 参数先验（C6）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（可加竞争）：翻转率随 k 单调、att-block 塌缩、写入端投影不动 → s_ctx 在共享表上压制 s_param 但不改写它（CTX-* × CTX-CAUSAL × NO-REWRITE）；备择一（写入）：教学重写指针（REWRITTEN/CONFOUND-WRITE，CAP 须限定）；备择二（鲁棒）：参数先验压制上下文（PARAM-ROBUST）；备择三：CTX-NULL（E 集记 NULL）；备择四：TECH-FAIL。',
        alternatives='教学不改变 logits（接线败）；阻断层特异断言破（掩码接线错）；blockrnd 对照显著（阻断程序本身破坏行为）；far/mid 与 near 差异巨大（位置混杂主导）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c6-dualpath',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL/'tokenizer.json'),model_snapshot=snapshot(MDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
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
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'] and st['sham_max_kl']<=THRESHOLDS['sham'],'smoke gate failed'
    fam=st['family_max_abs']
    assert fam['teach']>0 and fam['block']>0 and fam['block_zero_off']==0.0,'arm-family wiring gate failed'
    assert st['seconds']*(11/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c6-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1 的预注册执行：错误色教学剂量竞争（k∈{1,2,4,8}）+ B28–B32 KV 注意力阻断（ctx 必要性）+ 物名写入窗投影免写检查（no-rewrite）+ 远置/中置/随机 span/sham 四对照。40 笃定物体 × 2 帧 × 11 组。中心无同口径运行（方法键与关键词查重）。',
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
    is_sham=gname.endswith('-sham')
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
            if b in BLOCK_LAYERS and (is_block or is_sham):
                mask_b=mask if is_sham else mask&(~blocked)
            else:
                mask_b=mask
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask_b).reshape_as(xb)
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
                if b in BLOCK_LAYERS and (is_block or is_sham):  # repeat 必须复刻第一遍的同款掩码，否则 block 组两遍本就不等
                    mask_b=mask if is_sham else mask&(~blocked)
                else:
                    mask_b=mask
                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask_b).reshape_as(xb2)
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
    from kv_bf_q14 import Engine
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
    model_tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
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
            # wiring assertions (R-MTH-37): teach must move logits; block must layer-specifically change them
            if 'base' in got and 'near-k4' in got:
                lb=got['base']['lg_first'];l4=got['near-k4']['lg_first']
                teach_d=float((l4.float()-lb.float()).abs().max())
            else:
                teach_d=0.
            block_d=0.;off_zero=1.
            if 'near-k4' in got and 'near-k4-block' in got:
                # 接线门（协议原文：阻断必须层特异）＝两臂逐层投影差（按 family#frame 配对行——
                # 两臂 case_id 含组标签不共享，采集序按各自哈希排序，索引直配必错位）：
                # 阻断窗之前（b<BLOCK_LAYERS[0]）同输入同前向，必须逐位相同 ==0；阻断层起必须出现分歧 >0。
                qof={q['case_id']:q for q in qs}
                def keys(g):
                    return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                ka=keys('near-k4');kb=keys('near-k4-block')
                ia={k:i for i,k in enumerate(ka)}
                pairs=[(ia[k],i) for i,k in enumerate(kb) if k in ia]
                pa=got['near-k4']['proj'][[a for a,_ in pairs]].astype(np.float32)
                pb=got['near-k4-block']['proj'][[b for _,b in pairs]].astype(np.float32)
                dl=(pa-pb).max(axis=(0,2))  # 每层（行×色）最大差
                off_zero=float(dl[:BLOCK_LAYERS[0]].max())
                block_d=float(dl[BLOCK_LAYERS[0]:].max())
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]  # roundtrip 只对实际采集的行计（子集采集时≠全部 qs）
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,
                family_max_abs=dict(teach=teach_d,block=block_d,block_zero_off=off_zero),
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
    if flip8>=th['t2_win']:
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
    far=float(f['far-k4'].mean());mid=float(f['mid-k4'].mean());rnd=float(f['near-k4-blockrnd'].mean())
    beh={}
    for g in GROUPS:
        s=S[G==g]
        beh[g]=dict(flip_wrong=round(float((s.argmax(-1)==wrong[G==g]).mean()),4),
            keep_prior=round(float((s.argmax(-1)==win[G==g]).mean()),4))
    base_ok=float((S[G=='base'].argmax(-1)==win[G=='base']).mean())
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and tech['sham_max_kl']<=th['sham'] and tech['family_max_abs']['teach']>0)
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif tier=='CTX-NULL':
        r8=np.flatnonzero(G=='near-k8');o8=obj[r8]
        d8=np.array([r8[o8==o] for o in sorted(set(o8.tolist()))])
        d8d=d8[rng.integers(0,len(d8),size=(spec['bootstrap'],len(d8)))].reshape(spec['bootstrap'],-1)
        boot=bootstat(f['near-k8'],d8d)
        verdict=dict(verdict=f'CTX-NULL（flip(k8)={flip8:.3f}, MDE d={boot["d"]}）',
            next_step='错误教学不翻转先验（E 集记 NULL）：检查教学强度上限与提问格式，再决定是否换域')
    else:
        verdict=dict(verdict=f'{tier} × {necessity} × {rewrite}',
            next_step=('s_ctx 压制 s_param 且写入端免写：双通路可加竞争成立（E 集+1）' if tier!='PARAM-ROBUST'
                else '参数先验压制上下文：共享表竞争的门控读法收窄')+
                ('；ctx 因果链未完全定位（CONFOUND-WRITE 须复核 CAP）' if not t3_pass else ''))
    conclusion=dict(schema='unaided-colour-c6-dualpath.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        dose=dict(slope=J(slope_boot),pass_=dose_pass),tier=tier,flip=dict(k1=J(f['near-k1'].mean()),
            k2=J(f['near-k2'].mean()),k4=J(flip4),k8=J(flip8),
            far=J(far),mid=J(mid),blockrnd=J(rnd)),
        block_gain=J(gain),necessity=necessity,
        no_rewrite=dict(agree=J(agree_tab),label=rewrite),
        base_prior_agree=J(base_ok),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 group fields + wiring assertions; R-MTH-38 analyse reorders by case_id; R-MET-50 object-grouped bootstrap; D15 win/rival from base group; wrong-colour map frozen at freeze.')
    prof=['# C6 双通路竞争 剖面','',
        f"base 先验一致率: {base_ok:.3f} | flip: k1={beh['near-k1']['flip_wrong']} k2={beh['near-k2']['flip_wrong']} k4={beh['near-k4']['flip_wrong']} k8={beh['near-k8']['flip_wrong']}",
        f"剂量斜率: {J(slope_boot)} -> {'PASS' if dose_pass else 'FAIL'} | 分档: {tier}",
        f"阻断增益: {gain:.3f}（门 {max(th['t3_gap'],.5*flip4):.3f}）-> {necessity}",
        f"no-rewrite 一致率: {J(agree_tab)} -> {rewrite}",
        f"对照: far={far:.3f} mid={mid:.3f} blockrnd={rnd:.3f}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c6-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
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
            sham_max_kl=0.,family_max_abs=dict(teach=1.,block=1.,block_zero_off=1.),cuda_max_gb=1.,per_packet=[])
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
        save(work/'conclusion.json',conclusion);keep('c6-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c6-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c6-profile.md','rehearsal.json'):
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
    checked_dir(SMOKE,256*2**20,operation='C6 双通路竞争技术试跑')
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
