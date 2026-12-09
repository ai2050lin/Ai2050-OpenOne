"""
Step I2b: effective-dose transfer matrix (stage-1 close-out).
I2a calibrates per-family effective (dose k*, window W*) with a frozen
mechanical selection rule archived in its conclusion.json `selection`.
I2b injects each STEERABLE family's direction at its OWN effective arm and
scores ALL four question families, yielding T[A][B] under causally validated
dose — the first causal interference-law data point (T vs direction cosine
overlap Spearman). A repetition gate |T[A][A] - I2a_best_flip| <= 0.10 guards
cross-run drift (deterministic forward should match). rnd arm at k=64 with
the modal effective window gives the noise floor. Verdicts per
COLOUR_I2B_Q4_XFER_PREREG_v1: TECH-FAIL / NULL-BASELINE-ABSENT (R-MET-55) /
LOW-PRIOR-GLOBAL (D16) / INDEPENDENCE-CONFIRMED (E2 clue, E+1) /
CROSS-TALK-DETECTED (E2 clue, E+1). If I2a ended DOSE-CEILING this prereg is
NOT executed. Materials reuse the I2a generator; base colour frame-0 rows
stay C7-anchored (R-MET-55/57). Conclusion words capped per D10/D22.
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
import unaided_colour_i1_q4_atlas as i1
import unaided_colour_i2a_q4_dosewin as i2a
from unaided_colour_i1_q4_atlas import (QFAMS,COLORS,K,NP,BIN_POLES,answer_of,lines,J,enc,read,save,
    file_sha,digest,snapshot,validate_plan,top_objects,client,parent_receipt)
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,assert_closed,checked_dir
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine

RESULT=REPO/'tests/gpt5/result'
FIXED=i1.FIXED
C7_OUT=i1.C7_OUT
I2A_OUT=RESULT/'unaided_colour_i2a_q4_dosewin_v1'
OUT=RESULT/'unaided_colour_i2b_q4_xfer_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_i2b_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_i2b_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_i2b_rehearsal'
MDL4=i1.MDL4
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-i2b-q4-xfer.v1'
RUN='unaided-colour-i2b-q4-xfer-v1'
CAP=1800
SEED=2026120716
RND_DOSE=64.0
THRESHOLDS=dict(alpha=.05,base_gate=.60,offdiag=.10,noise_mult=2.0,rep_tol=.10)
MATERIAL_TAG='unaided-colour-i2b-q4-xfer.material.v1'
PREREG='research/gpt5/docs/COLOUR_I2B_Q4_XFER_PREREG_v1.md'
RULE=dict(
 question='(有效剂量迁移矩阵，阶段一收口) 每门内 STEERABLE 族按 I2a 归档机械选择规则的有效臂 (k*,W*) 注入本族方向，计分全部四题族，产出 T[A][B]=P(B 答案相对 base 改变|按有效剂量注入 A)。重复性门 |T[A][A]−I2a_best_flip|≤0.10。nf=max_B T[rnd][B]（rnd k=64@有效窗众数）。主判：门内族非对角全部 ≤ max(0.10, 2nf) → INDEPENDENCE-CONFIRMED（E2 线索 E+1）；任一超阈 → CROSS-TALK-DETECTED（E2 线索 E+1，串扰对入干扰律拟合）。副报告：T 全量、方向余弦重叠矩阵、T 与重叠度秩相关（干扰律第一数据点因果版）。',
 material='复用 I2a 材料生成器：同 80 物（C13 rank 1-80）、同先验、同题面模板。base=80 物×4 题族×2 帧=640 行（color frame0 与 C7 归档逐位锚，R-MET-55/57）；xfer 臂=每臂 80 物×4 题族×2 帧=640 行；xfer-rnd=640 行。总 640×(2+#steerable)。MATERIAL_TAG=unaided-colour-i2b-q4-xfer.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
 layout='逐组批前向（批 24、宽 64、36 层）。注入=物名 span 全位置 × 本臂窗逐层残差 bf16 加法（R-MET-54），参数逐字取自 I2a selection（冻结后不得改动）。',
 arms='base；xfer-{kind}（仅 I2a STEERABLE 族）；xfer-rnd。R-MTH-37：每臂本方向列词位投影在**本臂窗**层对 base 配对差 >0；臂间配对 family#qfam#frame（R-MTH-41）。',
 endpoints='行为终点：答位极性计分（色 argmax/二分 logit 比较），flip=答案相对 base 改变。投影终点：物名首位对五方向逐层投影。基线：逐族 base 一致率（R-MET-55 硬门 ≥0.60）。副报告：各臂注入方向词位投影逐层曲线（D25）。',
 gates='技术门：roundtrip 全部逐位；每臂首包 repeat 逐位相等；每臂本方向列投影本臂窗对 base 差 >0；重复性门 |T[A][A]−I2a_best_flip|≤0.10（A 为门内 xfer 族）。基线硬门：color <0.60 → NULL-BASELINE-ABSENT；其他族 <0.60 → LOW-PRIOR 剔除门内集。',
 main='T[A][B] 见 question。nf=max_B T[rnd][B]。非对角门：门内族对 (A≠B) 需 T[A][B]≤max(0.10, 2nf)。LOW-PRIOR 族行列剔除主判、如实报告。副报告：重叠度-迁移秩相关（Spearman，全部 (A,B) 对含对角，|cos|）。',
 verdict='1 技术门（含重复性门）未过→TECH-FAIL。2 color base<0.60→NULL-BASELINE-ABSENT（E 集 NULL）。3 门内族<2→LOW-PRIOR-GLOBAL（D16）。4 非对角全过→INDEPENDENCE-CONFIRMED（E2 线索，E+1 正账：四族功能独立在因果有效剂量下成立）。5 任一非对角超阈→CROSS-TALK-DETECTED（E2 线索，E+1 正账：串扰对入干扰律拟合）。判决后不调阈值；修订仅预注册 §10 追加。',
 power='每 (xfer 臂,题族) 160 行、(rnd 臂,题族) 160 行；二分 flip 分辨率 1/160=0.00625；非对角门 0.10（MDE 按 D19/D23）；3840 行级按 I1 折算 ≈300s；CAP=1800s。smoke=rehearsal=全部组（门全 exercised）。',
 scope='只检验 Qwen3-4B 单模型、方向级残差加法干预、I2a 标定的单点有效臂；结论不跨模型推广（D10/D22）；剂量-行为关系局部非单调不在本轮范围。')


def selection_from_i2a():
    """I2a archived mechanical selection (frozen; prereg §1)."""
    c=read(I2A_OUT/'conclusion.json')
    assert c['verdict']['verdict'].startswith('STEERABLE-MAPPED'),(
        'I2b prereg is NOT executed after DOSE-CEILING/other verdicts: '+c['verdict']['verdict'])
    sel=c['selection']
    arms={}
    for knd in QFAMS:
        s=sel[knd]
        if s.get('steerable'):
            arms[knd]=dict(dose=int(s['best_dose']),win_tag=s['best_win'],
                win_layers=[int(x) for x in s['win_layers']],best_flip=float(s['best_flip']))
    assert arms,'I2a selection has no steerable family'
    return arms


def build_groups(spec):
    return ['base']+[f'xfer-{knd}' for knd in QFAMS if knd in spec['xfer_arms']]+['xfer-rnd']


def rnd_window(spec):
    tags=[spec['xfer_arms'][k]['win_tag'] for k in spec['xfer_arms']]
    counts={t:tags.count(t) for t in set(tags)}
    best=max(counts.values())
    return min(t for t in i2a.WIN_TAGS if counts.get(t)==best)


def parse_arm(g,spec):
    if g=='base': return None,0.0,()
    parts=g.split('-')
    if parts[1]=='rnd':
        return 'rnd',float(spec.get('rnd_dose',RND_DOSE)),tuple(spec.get('rnd_win_layers') or [])
    arm=spec['xfer_arms'][parts[1]]
    return parts[1],float(arm['dose']),tuple(arm['win_layers'])


def build_material2(dest,spec):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    objs,color_priors=top_objects()
    nouns=i1.noun_map()
    p1c=enc(tok,i1.PRE_C)
    q5={}
    for r in lines(i1.C5_OUT/'questions.jsonl'):
        q5.setdefault(r['family_id'],r)
    for f in objs:
        n_ids=enc(tok,' '+nouns[f])
        assert list(range(len(p1c),len(p1c)+len(n_ids)))==q5[f]['span'],f'span mismatch {f}'
    pole_ids={}
    for idx,w in i1.POLE_WORDS.items():
        ids=enc(tok,w)
        assert len(ids)==1
        pole_ids[idx]=ids[0]
    groups=build_groups(spec)
    rows=[]
    for g in groups:
        kind,dose,win=parse_arm(g,spec)
        for f in objs:
            for qf in QFAMS:
                pre,suf=(i1.PRE_C,i1.SUF_C) if qf=='color' else (i1.PRE_G,i1.SUF_BY_QFAM[qf])
                p1=enc(tok,pre)
                ids_n=enc(tok,' '+nouns[f])
                q_ids=p1+ids_n+enc(tok,suf)
                noun_span=list(range(len(p1),len(p1)+len(ids_n)))
                exp=i1.expect_pole(qf,f,color_priors)
                anti=i1.anti_pole(qf,f,color_priors)
                if g=='base': sc=0.0
                elif kind in ('rnd',) or qf=='color': sc=1.0
                else: sc=i1.inj_scale(qf,f,color_priors)
                for frame in (0,1):
                    assert len(q_ids)<=64-2,(g,f,qf,len(q_ids))
                    cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{f}|{qf}|{frame}'.encode()).hexdigest()[:12]
                    rows.append(dict(source=MATERIAL_TAG,group=g,id=len(rows),family=f,noun=nouns[f],frame=frame,
                        qfam=qf,prompt=tok.decode(q_ids),input_ids=q_ids,noun_span=noun_span,
                        expected=exp,anti=anti,inj_scale=sc,dose=dose,win_id=-1,
                        base_winner=COLORS[color_priors[f][0]] if qf=='color' else '',
                        wrong=i1.wrong_map([f],color_priors)[f] if qf=='color' else '',
                        case_id=cid,n_tok=len(q_ids)))
    assert len(rows)==640*len(groups),len(rows)
    assert len({r['case_id'] for r in rows})==len(rows)
    c7q={}
    for _l in (C7_OUT/'questions.jsonl').open(encoding='utf-8'):
        _q=json.loads(_l)
        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['input_ids']
    assert len(c7q)==40
    _base0=[r for r in rows if r['group']=='base' and r['frame']==0 and r['qfam']=='color']
    _bad=[r['family'] for r in _base0 if r['family'] in c7q and r['input_ids']!=c7q[r['family']]]
    assert not _bad,('tokenizer drift vs C7 archive',_bad[:5])
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def run_group2(model,rows_,dirs_ctx,kind,dose,win,repeat,start,progress,index,total):
    return i2a.run_group2(model,rows_,dirs_ctx,kind,dose,win,repeat,start,progress,index,total)


def build_dirs2(model,spec,objs,color_priors):
    return i2a.build_dirs2(model,spec,objs,color_priors)


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    objs,_=top_objects()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    pole_ids={idx:int(enc(tok,w)[0]) for idx,w in i1.POLE_WORDS.items()}
    arms=selection_from_i2a()
    rtag=rnd_window(dict(xfer_arms=arms))
    return dict(choices=sel['choices'],colors=COLORS,objects=objs,
        priors={f:J(i1.PRIORS[i1.fam_noun(f)]) for f in objs},
        pole_ids=pole_ids,qfams=list(QFAMS),
        xfer_arms=arms,rnd_dose=RND_DOSE,rnd_win_tag=rtag,
        rnd_win_layers=list(i2a.WINS[i2a.WIN_TAGS.index(rtag)]),
        seed=SEED,thresholds=THRESHOLDS,power=power(),layers=36,batch=24,width=64,
        i2a_conclusion_sha256=file_sha(I2A_OUT/'conclusion.json'))


def dependencies():
    names=['tests/glm5/kv_bf_qwen4.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/green_source_shape_technical.py','tests/gpt5/real_object_color_atlas.py',
           'tests/gpt5/unaided_colour_i1_q4_atlas.py','tests/gpt5/unaided_colour_i2a_q4_dosewin.py',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_c5_keyswap_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_i2a_q4_dosewin_v1/conclusion.json',
           PREREG]
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=0.5
    pw=module.achieved_power(160,d,.05) if hasattr(module,'achieved_power') else None
    return dict(unit='160 rows per (arm, question family)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.05,.10),check=module.check_phase(.05,160,.10),
        mde_note='MDE for CROSS-TALK / INDEPENDENCE before entry (D19/D23)')


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','迁移'),('q','串扰'),('q','干扰'),('q','注入'),('q','有效剂量')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('I1',i1.RESULT/'unaided_colour_i1_q4_atlas_v1'),('I2a',I2A_OUT),('C7',C7_OUT)):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            parents[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception:  # noqa: BLE001
            parents[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only')
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},
        parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    spec=provisional_spec()
    rows=build_material2(OUT/'questions.jsonl',spec);sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    groups=build_groups(spec)
    assert len(qs)==640*len(groups) and max(len(q['input_ids']) for q in qs)<=62
    code=file_sha(SCRIPT)
    spec=spec|dict(rules=RULE,groups=groups,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(range(len(groups))))
    plan=old|dict(title='I2b 有效剂量迁移矩阵：I2a 标定臂参数下 4×4 行为串扰（阶段一收口）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 独立）：门内族非对角迁移全部 ≤ max(0.10, 2nf) → INDEPENDENCE-CONFIRMED（E2 线索，E+1）；备择一：存在非对角超阈 → CROSS-TALK-DETECTED（E+1，串扰对入干扰律拟合）；备择二：重复性门败 → TECH-FAIL；备择三：color 基线崩坏 → NULL-BASELINE-ABSENT；备择四：LOW-PRIOR-GLOBAL（D16）。',
        alternatives='非对角迁移为噪声（rnd 臂 2nf 经验底捕获）；I2a 有效臂跨运行漂移（重复性门捕获）；先验表个别条目错误（逐族 0.60 硬门降级 LOW-PRIOR）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-i2b-q4-xfer',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=24,width=64,greedy_steps=1),
            capture=dict(layers=list(range(36)),readouts=['answer_poles','noun_first_five_direction_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=len(qs),groups=groups,power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    groups=build_groups(spec)
    assert snapshot(MDL4)==acq['model_snapshot'] and file_sha(MDL4/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(I2A_OUT/'conclusion.json')==spec['i2a_conclusion_sha256'],'I2a conclusion changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    for g in groups[1:]:
        assert st['wiring'][g]['proj_win_max']>0,f'injection wiring gate failed: {g}'
    assert st['seconds']*(len(groups)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(groups) and (REH/'i2b-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_I2B_Q4_XFER_PREREG_v1 的预注册执行（阶段一收口：有效剂量迁移矩阵）：每 STEERABLE 族按 I2a 归档机械选择规则的有效臂 (k*,W*) 注入并交叉计分四题族，产出 T[A][B] 与重叠度秩相关（干扰律第一数据点因果版）；重复性门 |T[A][A]−I2a_best_flip|≤0.10；rnd k=64@众数有效窗噪声臂。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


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
    S=raw['S'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    qf=np.array([q['qfam'] for q in qs])
    exp=np.array([q['expected'] for q in qs])
    ans_all=np.array([answer_of(S[i],qf[i]) for i in range(len(qs))])
    base_ans={};agree={}
    for qfam in QFAMS:
        sel=np.where((G=='base')&(qf==qfam))[0]
        agree[qfam]=float((ans_all[sel]==exp[sel]).mean()) if len(sel) else float('nan')
        for i in sel:
            base_ans[f'{qs[i]["family"]}#{qfam}#{qs[i]["frame"]}']=int(ans_all[i])
    T={}
    for g in sorted(set(groups)-{'base'}):
        kind,dose,win=parse_arm(g,spec)
        row={}
        for qfam in QFAMS:
            sel=np.where((G==g)&(qf==qfam))[0]
            fl=[]
            for i in sel:
                b=base_ans.get(f'{qs[i]["family"]}#{qfam}#{qs[i]["frame"]}')
                if b is None: continue
                fl.append(0.0 if int(ans_all[i])==b else 1.0)
            row[qfam]=float(np.mean(fl)) if fl else float('nan')
        T[kind if kind!='rnd' else 'rnd']=row
    gated=[qfam for qfam in QFAMS if agree.get(qfam,0.0)>=th['base_gate']]
    lowprior=[qfam for qfam in QFAMS if qfam not in gated]
    nf=max([v for qfam in gated for v in [T.get('rnd',{}).get(qfam)] if v is not None and np.isfinite(v)] or [0.0])
    off_thresh=max(th['offdiag'],th['noise_mult']*nf)
    xfer_kinds=[k for k in QFAMS if k in T]
    # 重复性门：|T[A][A]−I2a best_flip|≤rep_tol（门内 xfer 族）
    rep={}
    for knd in xfer_kinds:
        if knd in gated and knd in spec['xfer_arms']:
            d0=abs(T[knd][knd]-spec['xfer_arms'][knd]['best_flip'])
            rep[knd]=round(float(d0),4)
    rep_ok=all(v<=th['rep_tol'] for v in rep.values())
    wiring=tech.get('wiring',{})
    groups_run=[g for g in build_groups(spec) if g in set(groups)]
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and all(wiring.get(g,{}).get('proj_win_max',0)>0 for g in groups_run[1:])
        and rep_ok)
    cross={}
    for a in xfer_kinds:
        if a not in gated: continue
        for b in gated:
            if a==b: continue
            if T[a][b]>off_thresh: cross[f'{a}->{b}']=T[a][b]
    label='XFER@effdose'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门'+('' if rep_ok else f'；重复性门败 {rep}')+'）',next_step='修门后按真实状态重跑')
    elif 'color' not in gated:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（color base 一致率 {agree["color"]:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='color 题面未取回先验：禁同子空间直接再开')
    elif len(gated)<2:
        verdict=dict(verdict=f'LOW-PRIOR-GLOBAL（门内族 {gated}，D16）',next_step='先验表或模板需修订后另立新预注册')
    elif cross:
        verdict=dict(verdict=f'CROSS-TALK-DETECTED（串扰对 {cross}，门 {off_thresh:.3f}，E2 线索 E+1）× {label}',
            next_step='串扰对进入干扰律拟合（与重叠度相关）；低串扰对独立成立')
    else:
        verdict=dict(verdict=f'INDEPENDENCE-CONFIRMED（非对角全 ≤{off_thresh:.3f}，nf={nf:.3f}，E2 线索 E+1）× {label}',
            next_step='四族功能独立在因果有效剂量下成立；干扰律拟合与跨族 E4 推进')
    if lowprior and not verdict['verdict'].startswith(('TECH-FAIL','NULL-BASELINE')):
        verdict['verdict']=verdict['verdict']+f' [LOW-PRIOR 剔除: {lowprior}]'
    corr=None
    try:
        cosm=tech['overlap']['matrix'];labels=tech['overlap']['labels']
        kind_ix={lab:i for i,lab in enumerate(labels)}
        xs=[];ys=[]
        for a in xfer_kinds:
            if a not in gated: continue
            for b in gated:
                xs.append(T[a][b]);ys.append(abs(cosm[kind_ix[a]][kind_ix[b]]))
        if len(xs)>=5:
            xr=np.argsort(np.argsort(xs));yr=np.argsort(np.argsort(ys))
            corr=round(float(np.corrcoef(xr,yr)[0,1]),4)
    except Exception:  # noqa: BLE001
        corr=None
    beh={}
    for g in sorted(set(groups)):
        sel=np.where(G==g)[0]
        beh[g]=dict(rows=len(sel),agree_exp=round(float((ans_all[sel]==exp[sel]).mean()),4) if len(sel) else None)
    proj_curve={g:[round(float(PR[G==g][:,b,KIND_IX9(parse_arm(g,spec)[0])].mean()),4) for b in range(36)]
        for g in sorted(set(groups)) if (G==g).any()}
    conclusion=dict(schema='unaided-colour-i2b-q4-xfer.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},
        technical_passed=tech_ok,
        base_agree=J(agree),low_prior=J(lowprior),noise_floor=J(nf),
        off_diag_threshold=J(off_thresh),T_matrix=J(T),
        repetition_gate=J(rep),rep_tol=th['rep_tol'],crosstalk=J(cross),
        overlap=J(tech.get('overlap')),overlap_transfer_spearman=J(corr),
        proj_curves=J(proj_curve),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (own-direction column, own window); R-MTH-41 family#qfam#frame pairing; R-MET-55 per-family baseline hard gate; repetition gate vs I2a archived best_flip; rnd noise arm at modal effective window; thresholds frozen in COLOUR_I2B_Q4_XFER_PREREG_v1.')
    prof=['# I2b 有效剂量迁移矩阵（Qwen3-4B，I2a 有效臂参数）','',
        'base 一致率: '+' | '.join(f'{qfam}={agree.get(qfam,float("nan")):.3f}' for qfam in QFAMS),
        f'噪声底 nf={nf:.3f} | 非对角门 {off_thresh:.3f} | 重复性容差 {th["rep_tol"]}',
        'T 矩阵（行=注入族@有效臂，列=被测族）:']
    for a,xr in T.items():
        prof.append(' | '.join([a]+[f'{xr[qfam]:.3f}' for qfam in QFAMS]))
    prof+=['重复性门: '+json.dumps(rep,ensure_ascii=False),
        '',f'重叠-迁移 Spearman: {corr}',
        f'门内族: {gated} | LOW-PRIOR: {lowprior}',
        '',f"判决：{verdict['verdict']}",'']
    (out/'i2b-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            key=f'{q["family"]}#{q["qfam"]}#{q["frame"]}'
            b=base_ans.get(key)
            stream.write(json.dumps(dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),
                frame=int(q['frame']),qfam=str(q['qfam']),expected=int(q['expected']),answer=int(ans_all[i2]),
                base_answer=b if b is not None else None,
                flipped=bool(b is not None and q['group']!='base' and int(ans_all[i2])!=b)),
                ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def KIND_IX9(kind):
    return {'color':0,'edible':1,'size':2,'weight':3,'rnd':4}[kind or 'color']


def selftest():
    spec=dict(thresholds=dict(THRESHOLDS),
        xfer_arms={'color':dict(dose=16,win_tag='w2',win_layers=[16,17,18,19,20,21,22],best_flip=0.375),
                   'edible':dict(dose=16,win_tag='w1',win_layers=[6,7,8,9,10,11,12],best_flip=0.3125)},
        rnd_dose=64.0,rnd_win_layers=[16,17,18,19,20,21,22])
    fams=[f'fam{i}' for i in range(16)]
    arms=('xfer-color','xfer-edible','xfer-rnd')
    def make():
        rows=[]
        for g in ('base',)+arms:
            for f in fams:
                for qf in QFAMS:
                    exp=(fams.index(f)%K) if qf=='color' else {'edible':11,'size':13,'weight':15}[qf]
                    anti=(exp+5)%K if qf=='color' else {11:12,12:11,13:14,14:13,15:16,16:15}[exp]
                    frames=(0,1) if g!='xfer-rnd' else (0,)
                    objs_=fams if g!='xfer-rnd' else fams[:8]
                    if f not in objs_: continue
                    for frame in frames:
                        rows.append(dict(case_id=f'{g}-{f}-{qf}-{frame}',group=g,id=len(rows),family=f,frame=frame,
                            qfam=qf,prompt='x',input_ids=list(range(10)),noun_span=[2],
                            expected=exp,anti=anti,inj_scale=1.0,dose=0.0,win_id=-1,base_winner='',wrong=''))
        return rows
    head_flips={'independent':{'xfer-color':{'color':10,'edible':0,'size':0,'weight':0},
                               'xfer-edible':{'color':0,'edible':8,'size':0,'weight':0},
                               'xfer-rnd':{'color':0,'edible':0,'size':0,'weight':0}},
                'crosstalk':{'xfer-color':{'color':10,'edible':8,'size':0,'weight':0},
                             'xfer-edible':{'color':0,'edible':8,'size':0,'weight':0},
                             'xfer-rnd':{'color':0,'edible':0,'size':0,'weight':0}},
                'repfail':{'xfer-color':{'color':2,'edible':0,'size':0,'weight':0},
                           'xfer-edible':{'color':0,'edible':8,'size':0,'weight':0},
                           'xfer-rnd':{'color':0,'edible':0,'size':0,'weight':0}},
                'lowprior':{'xfer-color':{'color':10,'edible':0,'size':0,'weight':0},
                            'xfer-edible':{'color':0,'edible':8,'size':0,'weight':0},
                            'xfer-rnd':{'color':0,'edible':0,'size':0,'weight':0}}}
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        rng=np.random.default_rng(7)
        S=np.zeros((len(qs2),NP),np.float32);M=np.zeros((len(qs2),NP),bool)
        proj=np.zeros((len(qs2),36,5),np.float32)
        cnt={};base_ans={}
        for i,q in enumerate(qs2):
            qf=q['qfam'];exp=q['expected'];anti=q['anti']
            if qf=='color':
                M[i,:K]=True;S[i,:K]=3.+rng.normal(0,.01,K);S[i,exp]=4.5
            else:
                pa,pb=BIN_POLES[qf];M[i,pa]=True;M[i,pb]=True;S[i,pa]=4.5;S[i,pb]=3.
            if q['group']=='base':
                cnt[(qf,)]=cnt.get((qf,),0)+1
                nwrong=18 if (scen=='lowprior' and qf=='size') else 1
                if cnt[(qf,)]>32-nwrong:
                    if qf=='color': S[i,:K]=3.;S[i,anti]=4.5
                    else:
                        pa,pb=BIN_POLES[qf];S[i,pa]=3.;S[i,pb]=4.5
                base_ans[f'{q["family"]}#{qf}#{q["frame"]}']=int(answer_of(S[i],qf))
        for g,cells in head_flips[scen].items():
            for qf,kk in cells.items():
                c2=0
                for i,q in enumerate(qs2):
                    if q['group']!=g or q['qfam']!=qf: continue
                    c2+=1
                    if c2<=kk:
                        if qf=='color': S[i,:K]=3.;S[i,q['anti']]=4.5
                        else:
                            pa,pb=BIN_POLES[qf];S[i,pa]=3.;S[i,pb]=4.5
            proj[[i for i,q in enumerate(qs2) if q['group']==g],:,:]=0.3
        wiring={g:dict(proj_win_max=1.,proj_pre_max=0.) for g in arms}
        tech=dict(layout=[24,64],smoke=False,groups=len(arms)+1,rows=len(qs2),seconds=1.,
            roundtrip_exact=len(qs2),roundtrip_total=len(qs2),
            repeat_equal=True,repeat_max_abs=0.,sham_max_kl=0.,wiring=wiring,
            overlap=dict(labels=list(QFAMS),matrix=[[1,.02,.03,.01],[.02,1,.05,.02],[.03,.05,1,.04],[.01,.02,.04,1]]),
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',S=S,M=M,proj=proj,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('independent','crosstalk','repfail','lowprior')}
    assert got['independent'].startswith('INDEPENDENCE-CONFIRMED'),got
    assert got['crosstalk'].startswith('CROSS-TALK-DETECTED'),got
    assert got['repfail'].startswith('TECH-FAIL') and '重复性门' in got['repfail'],got
    assert got['lowprior'].startswith('INDEPENDENCE-CONFIRMED') and 'LOW-PRIOR' in got['lowprior'],got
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
        save(work/'conclusion.json',conclusion);keep('i2b-profile.md','derived')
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
    i1.readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','i2b-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen4 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    gr={g:[q for q in qs if q['group']==g] for g in build_groups(spec)}
    groups=list(build_groups(spec))
    tech=[];start=monotonic()
    print(f'Loading BF16 Qwen3-4B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    from tokenizers import Tokenizer
    model_tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            objs=spec['objects']
            color_priors=top_objects()[1]
            spec['pole_ids']={int(k):int(v) for k,v in spec['pole_ids'].items()}  # R-MET-57
            dirs_ctx=build_dirs2(model,spec,objs,color_priors)
            dirs_ctx['choices']=spec['choices']
            dirs_ctx['pole_ids']=spec['pole_ids']
            got={}
            for gi,g in enumerate(groups):
                kind,dose,win=parse_arm(g,spec)
                outs=run_group2(model,gr[g],dirs_ctx,kind,dose,win,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
            wiring={}
            if 'base' in got:
                qof={q['case_id']:q for q in qs}
                ia={qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']):i
                    for i,c in enumerate(got['base']['case_ids'])}
                for g in groups[1:]:
                    if g not in got: continue
                    kind,dose,win=parse_arm(g,spec);col=KIND_IX9(kind)
                    keys=[qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                    pairs=[(ia[k],i) for i,k in enumerate(keys) if k in ia]
                    pa=got['base']['proj'][:, :, col][[a for a,_ in pairs]]
                    pb=got[g]['proj'][:, :, col][[b for _,b in pairs]]
                    dl=np.abs(pa-pb).max(axis=0)
                    wiring[g]=dict(proj_win_max=float(dl[list(win)].max()),
                        proj_pre_max=float(dl[:win[0]].max()) if win and win[0]>0 else 0.0)
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]
            summary=dict(layout=[24,64],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,wiring=J(wiring),
                overlap=J(dict(labels=list(QFAMS),matrix=dirs_ctx['cos']['matrix'],color_cross=dirs_ctx['cos_color_cross'])),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            M=np.concatenate([got[g]['M'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',S=S,M=M,proj=proj,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k not in ('per_packet','overlap')},ensure_ascii=False),flush=True)


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='I2b 有效剂量迁移矩阵技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    report_=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report_.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','i2b-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec();qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),cases=len(qs),
        groups=len(build_groups(spec)),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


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
