"""Step C3: decompose the B0-B3 write window - single-layer cuts, cut+restore recall, additivity, and an embedding-pinning sufficiency test (is the colour map already in the static entity code?)."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unicodedata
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
B5_OUT=RESULT/'unaided_colour_b5_confirm_v3'
C1_OUT=RESULT/'unaided_colour_c1_noun_path_v1'
C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'
OUT=RESULT/'unaided_colour_c3_write_layers_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c3_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c3_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c3_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c3-write-layers.v1'
RUN='unaided-colour-c3-write-layers-v1'
BATCH=12
WIDTH=64
LAYERS=40
WIN=(0,1,2,3)
BATCH_NO=12
CAP=5400
SEED=2026120701
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,drop_d=.20,spec_d=.20,alpha=.05,recall=.50,emb_full=.75,emb_part=.25)
MATERIAL_TAG='unaided-colour-c2-write-path.material.v1'
RULE=dict(
 question='(Q1) 写入窗口 B0–B3 内各层的单层因果贡献（mlp/att 两通道：单层切断与全切-单层恢复）？(Q2) 单层切断是否颜色特异？(Q3) 单层贡献之和与联合切断可加吗？(Q4) 物名位置残差全程钉死为 token 嵌入后行为保留多少——颜色映射是否已完全含于实体静态嵌入码？',
 material='复用 C1/C2 同一 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用题目文件、分块与行序；随机对照位置集沿用 C2 的 MATERIAL_TAG，rnd1/rnd2 与 C2 逐位相同。全部材料已开放。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末批另做一次同布局重复前向并要求全词表逐位相等。干预=物名（或对照随机）token 位置的残差加法项置零（mlp=中间激活 a，att=o_proj 输出）；freeze=每层前向后把目标位置残差整体替换为 token 嵌入 x0（保留静态码、移除全部上游写入；RoPE 只作用于注意力内部）。答前位置读出不直接干预。',
 arms='base；sham@0。mlp/att 各 9 臂：cutall（层 0–3 全切）；cut1@l（只切层 l，l∈{0,1,2,3}）；res@l（切层 0–3 但恢复层 l）。rnd1/rnd2 × mlp/att × cut1@l 共 16 对照臂。emb-noun（物名位置全程钉死嵌入）、emb-rnd1（随机位置对照）。共 38 臂。头级供体溯源不在本轮（C4）。', 
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分数的胜出色与竞争色由基线确定（D15），M=胜出色分数−竞争色分数；实际首 token 及类别；十一色胜出色是否改变；首 token 色词率（行为地板 0.3333，D4）。机制剖面（存档，不作硬门）：B34 层 MLP 答前位置 G⁺/G⁵ 64 单元激活 + B5 fold0 前 8 头答前输出切片范数。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：390/390 基线与归档逐值相等；末包重复前向逐位相等；sham 的 KL ≤0.02；依赖文件 sha 冻结后不变。臂族接线自检：|cutall−res@0| 与 |emb-noun−base| 的 logits 最大差均 >0（恢复/钉死必须真实改变前向）。任一不过记 TECH-FAIL，不作科学判定。',
 main='D_all（窗口联合必要性）：D_ch=Mb−M(ch-cutall)，整群自助 2000；过门=d≥0.20 且下界>0 且双侧 p<0.05（期望跌幅>0，R-MET-50）；零方差退化护栏（R-MET-49）。D1（单层必要性）：drop1=Mb−M(cut1@l)，BH 5%（族=8=2 通道×4 层）+方向门（d≥0.20 且下界>0）。Δspec（单层特异）：drop1−mean_r(drop_rnd)，BH 8+方向门；R-MTH-29 随机对象值。恢复：gain=M(res@l)−M(cutall)，recall=gain_mean/D_all_mean，≥0.5 记单层充分。可加性：A=Σ_l drop1_l−drop_all 逐行整群自助；lo>0→SUB-ADDITIVE，hi<0→SUPER-ADDITIVE，否则 ADDITIVE。EMB：retained=mean M(emb-noun)/mean Mb；≥0.75 EMB-SUFFICIENT / ≥0.25 EMB-PARTIAL / <0.25 EMB-INSUFFICIENT；对照 emb-rnd1 显著跌幅→PIN-NOT-SPECIFIC。两通道 cutall 均不过→NO-WRITE-SIGNAL（附 MDE，D19/D23）。',
 verdict='1 技术门未过→TECH-FAIL。2 两通道 cutall 均不过→NO-WRITE-SIGNAL 入排除集。3 否则 verdict={EMB-SUFFICIENT|EMB-PARTIAL|EMB-INSUFFICIENT} {PIN-SPECIFIC|PIN-NOT-SPECIFIC} {SUB-ADDITIVE|ADDITIVE|SUPER-ADDITIVE} {LAYER-UNRESOLVED|MLP:{…}/ATT:{…}} {COLOUR-SPECIFIC|NOT-COLOUR-SPECIFIC}。EMB-SUFFICIENT→「写入端需要上下文汇聚」子空间排除（E 集 +1）；本判决为 E2 干预证据，按 D10 只称线索，跨模型（E3）未做。判决后不调阈值（修订须预注册追加 §10）。',
 power='195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；n_required 与 MDE 在协议中报告（D23）。预算 GPU 5400 s；38 臂 ≈1.27×C2 每包成本；排练+smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='只干预层 0–3 的残差加法项与位置钉死；B4 及以后不在本轮（C2 已证窗口上界）；freeze 不区分 MLP 局部写入与注意力汇聚（C4 头级溯源）；恢复 recall 是窗口内相对量非全局充分性；单层分解在层间交互下只给一阶近似。跨运行锚只锚种子不变量（R-MET-51）；随机对照位置集与 C2 共用 MATERIAL_TAG（跨轮可比）。')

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
        return round(float(x),4)
    return x


def groups():
    nom=read(B5_OUT/'head-nomination.json')['0']
    by={}
    for h in nom['heads']:
        by.setdefault(h['layer'],[]).append(h['head'])
    u34=read(B5_OUT/'protocol.json')['analysis']['selection']['units']['0']['34']
    return dict(fold0=nom,head_layers=sorted(by),gp=[int(v) for v in u34['groups']['gp']],g5=[int(v) for v in u34['groups']['g5']])


def packets(qs):
    out=[]
    for split in ('train','validation','test'):
        rows=[q for q in qs if q['split']==split]
        assert rows
        out+=[dict(split=split,rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]
    return out


def arm_names(spec):
    names=['base']
    for ch in ('mlp','att'):
        names.append(f'{ch}-cutall')
        names+=[f'{ch}-cut1@{l}' for l in WIN]
        names+=[f'{ch}-res@{l}' for l in WIN]
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            names+=[f'{r}-{ch}-cut1@{l}' for l in WIN]
    names+=['emb-noun','emb-rnd1','sham@0']
    return names


def arm_specs():
    arms=[dict(name='base',mode='none',chan='none',layers=[],tgt='none')]
    for ch in ('mlp','att'):
        arms.append(dict(name=f'{ch}-cutall',mode='cut',chan=ch,layers=list(WIN),tgt='noun'))
        for l in WIN:
            arms.append(dict(name=f'{ch}-cut1@{l}',mode='cut',chan=ch,layers=[l],tgt='noun'))
        for l in WIN:
            arms.append(dict(name=f'{ch}-res@{l}',mode='cut',chan=ch,layers=[b for b in WIN if b!=l],tgt='noun'))
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            for l in WIN:
                arms.append(dict(name=f'{r}-{ch}-cut1@{l}',mode='cut',chan=ch,layers=[l],tgt=r))
    arms+=[dict(name='emb-noun',mode='freeze',chan='none',layers=[],tgt='noun'),
           dict(name='emb-rnd1',mode='freeze',chan='none',layers=[],tgt='rnd1'),
           dict(name='sham@0',mode='none',chan='none',layers=[],tgt='none')]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_c1_noun_path_localize.py','tests/gpt5/unaided_colour_b5_headline_confirm.py','tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/head-nomination.json','tests/gpt5/result/unaided_colour_b5_confirm_v3/protocol.json',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/conclusion.json',
           'tests/gpt5/result/unaided_colour_c1_noun_path_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C2_WRITE_PATH_PREREG_v1.md','research/gpt5/docs/COLOUR_C3_WRITE_LAYERS_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['drop_d']
    pw=module.achieved_power(195,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='195 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,195,.10),
        mde_note='MDE reported for any null channel before exclusion-set entry (D19/D23)')


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    return dict(units=groups(),arms=[a['name'] for a in arm_specs()],layers=list(WIN),
                choices_source_sha256=file_sha(RESULT/'real_object_color_atlas_v1/plan.json'),
                choices=sel['choices'],colors=sel['colors'],seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','写入层'),('q','单层切断'),('q','恢复'),('q','嵌入'),('q','钉死'),('q','B0')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    extras={}
    for tag,rec in (('B5',B5_OUT),('C1',C1_OUT),('C2',C2_OUT)):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            extras[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception as e:  # noqa: BLE001
            extras[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,extras=extras))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status'],
        extras={k:v['status'] for k,v in extras.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert sha==old['dataset']['questions_file_sha256'] and len(qs)==390 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(len(q['input_ids'])<=WIDTH for q in qs) and len({q['case_id'] for q in qs})==390
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：写入层单层分解与嵌入充分性——B0–B3 拆解 + 物名钉死嵌入（C3）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（首层查表）：写入集中于层 0–1，mlp-cut1@0 跌幅显著且恢复召回 ≥50%；备择一（分散协同）：写入分散于 0–3 且超可加（SUPER-ADDITIVE）；备择二（静态码）：emb-noun 钉死嵌入行为保留 ≥75%（EMB-SUFFICIENT，早层只是放大器）；备择三（交互主导）：无单层信号但 cutall 显著；备择四：cutall 亦无信号（NO-WRITE-SIGNAL）。',
        alternatives='cutall 跌幅不显著（窗口读法错误或效应经交互路径）；单层跌幅与随机位置对照无异（一般计算维持）；emb-rnd1 对照显著跌幅（钉死程序本身破坏行为，PIN-NOT-SPECIFIC）；或干预路径数值噪声超过 sham 门。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c3-write-layers',revision='v1',case_count=390,exposure=RULE['material']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,arms=len(arm_names(spec)),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    assert st['archive_exact']==st['archive_total'] and st['repeat_equal'] and st['sham_max_kl']<=THRESHOLDS['sham'],'smoke gate failed'
    fam=st['family_max_abs']
    assert fam['mlp']>0 and fam['att']>0 and fam['emb']>0,'arm-family wiring gate failed: restore/freeze must change the forward'
    assert st['seconds']*(390//BATCH_NO+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'c3-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C3_WRITE_LAYERS_PREREG_v1 的预注册执行：把 C2 确认的写入窗口（≤B3）拆为单层切断/全切-单层恢复/可加性分解（mlp 与 att 两通道），并以「物名位置残差全程钉死为 token 嵌入」臂检验颜色映射是否已含于实体静态嵌入码（EMB-SUFFICIENT 判）。行为终点（M/KL/首 token）作硬判据，机制剖面只作描述性存档。材料为 C1 同一已开放 OLD 390 题逐位复用；随机对照位置集与 C2 共用 MATERIAL_TAG（逐位相同，跨轮可比）。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span (token index list from the question file) plus two deterministic same-width random position sets; the MATERIAL_TAG is shared with C2 so the control positions match across rounds (R-MET-51)."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    span=np.zeros((len(rows),width),dtype=bool);rnd=[np.zeros((len(rows),width),dtype=bool) for _ in range(2)]
    for i,q in enumerate(rows):
        cols=[off[i]+s for s in q['span']]
        assert len(set(cols))==len(q['span']) and all(2<=c<=off[i]+len(q['input_ids'])-2 for c in cols)
        span[i,cols]=True
        w=len(cols);lo,hi=off[i]+2,off[i]+len(q['input_ids'])-3
        used=set(cols)
        for k,r in enumerate(rnd):
            placed=False
            for attempt in range(64):
                seed=int.from_bytes(hashlib.sha256(f'{MATERIAL_TAG}|{q["case_id"]}|rnd{k}|{attempt}'.encode()).digest()[:8],'little')
                start=int(np.random.default_rng(seed).integers(lo,hi-w+2))
                cand=set(range(start,start+w))
                taken=used|{j for rr in rnd[:k] for j in np.flatnonzero(rr[i])}
                if not (cand&taken):
                    r[i,list(cand)]=True;placed=True;break
            assert placed,f'no random span for {q["case_id"]} kind {k}'
    return dict(noun=span,rnd1=rnd[0],rnd2=rnd[1])


def setup(model,rows):
    t=model.t;ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
                spans=make_spans(rows+[rows[-1]]*(BATCH-len(rows))))


def run_packet(model,packet,spec,choices,repeat,index,total,start,archived,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    spans={k:t.as_tensor(v,device='cuda') for k,v in c['spans'].items()}
    units=spec['units'];heads=units['fold0']['heads'];head_by=units['head_layers'];U=units['gp']+units['g5']
    head_cols={};off=len(U)
    for lay in head_by:
        hid=[h['head'] for h in heads if h['layer']==lay]
        head_cols[lay]=(off,hid);off+=128*len(hid)
    assert off==len(U)+8*128
    mlen=off
    arm_list=arm_specs();names=[a['name'] for a in arm_list]
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    ang=c['ang'];mask=c['mask'];x0=c['x'].cuda()
    states=[x0 for _ in arm_list]
    mechs={a['name']:np.zeros((n,mlen),np.float16) for a in arm_list}
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arm_list):
                m=arm['mode']
                cut_here=m=='cut' and b in arm['layers']
                sp=spans[arm['tgt']] if (cut_here or m=='freeze') else None
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                att=layer.self_attn.o_proj(z)
                if cut_here and arm['chan']=='att':
                    att=att.masked_fill(sp[:,:,None],0.)
                p=x+att
                h=layer.post_attention_layernorm(p)
                a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                if cut_here and arm['chan']=='mlp':
                    a=a.masked_fill(sp[:,:,None],0.)
                x=p+layer.mlp.down_proj(a)
                if m=='freeze':
                    x=t.where(sp[:,:,None],x0,x)
                states[ai]=x
                nm=arm['name']
                if b==34:
                    mechs[nm][:,:len(U)]=a[:n,-1,U].float().cpu().numpy().astype(np.float16)
                if b in head_cols:
                    o,hid=head_cols[b]
                    mechs[nm][:,o:o+128*len(hid)]=z[:n,-1].view(n,40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    lg={}
    for arm,br in zip(arm_list,states):
        lg[arm['name']]=model.logits(br[:n,-1])
    assert set(names)==set(lg) and len(names)==len(lg)
    stack=[lg[nm] for nm in names]
    base=stack[0];bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    pooled=t.stack([logits_info(lg,choices) for lg in stack],0)
    S=pooled.cpu().numpy();TOP=[top.cpu().numpy()];PROB=[lp.gather(1,top[:,None])[:,0].exp().cpu().numpy()]
    KL=[np.zeros(n,np.float32)];DT=[np.zeros(n,np.float32)]
    for lgi in stack[1:]:
        lf=lgi.float();lq=lf.log_softmax(-1)
        KL.append(((lp.exp()*(lp-lq)).sum(-1)).cpu().numpy())
        PROB.append(lq.gather(1,top[:,None])[:,0].exp().cpu().numpy())
        DT.append((lf.gather(1,top[:,None])[:,0]-bt).cpu().numpy())
        TOP.append(lf.argmax(-1).cpu().numpy())
    KL=np.stack(KL);DT=np.stack(DT);TOP=np.stack(TOP)
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],
        archive_exact=int(sum(S[0,i].tolist()==archived[rows[i]['case_id']]['scores'][0] and int(TOP[0,i])==archived[rows[i]['case_id']]['top'][0] for i in range(n))),
        family_max_abs=dict(mlp=float((lg['mlp-cutall'].float()-lg['mlp-res@0'].float()).abs().max()),
                            att=float((lg['att-cutall'].float()-lg['att-res@0'].float()).abs().max()),
                            emb=float((lg['emb-noun'].float()-bf).abs().max())))
    info.update(sham_max_kl=float(KL[names.index('sham@0')].max()),sham_max_abs_dtop=float(np.abs(DT[names.index('sham@0')]).max()))
    if repeat:
        xb=x0.clone()
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(xb)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(a)
        again=model.logits(xb[:n,-1])
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,
        mechs={nm:mechs[nm] for nm in names})


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(FIXED/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    packs=packets(qs)
    if smoke or rehearsal:
        packs=[packs[i] for i in SMOKE_PACKETS]
    tech=[];coll={};mech={};names=None;start=monotonic()
    print(f'Loading BF16 engine; {len(packs)} packets x {LAYERS} layers; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_packet(model,packet,spec,choices,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,archived,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k not in ('names','case_ids')},ensure_ascii=False),flush=True)
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                for nm,arr in out['mechs'].items():
                    mech.setdefault(nm,[]).append(arr)
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech,
                family_max_abs={k:max(x['family_max_abs'][k] for x in tech) for k in ('mlp','att','emb')})
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def bootstat(X,draws):
    """Object-grouped bootstrap of the mean with a two-sided p (R-MET-50: p direction matches the criterion)."""
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()),lo=float(X.mean()),hi=float(X.mean()),p=0. if X.mean()>0 else 1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def bh_pass(tests,alpha):
    """Standard Benjamini-Hochberg step-up over the given (name, bootstat) pairs; returns {name: bool}."""
    items=sorted(tests.items(),key=lambda kv:kv[1]['p'])
    m=len(items)
    if m==0:
        return {}
    k=0
    for i,(nm,v) in enumerate(items,1):
        if v['p']<=alpha*i/m:
            k=i
    return {nm:(j<k) for j,(nm,v) in enumerate(items)}


def dir_ok(st,dmin):
    """Direction gate with the degenerate guard (R-MET-49/50): effect in the expected sign, d above floor, lower bound positive."""
    return bool((not st['degenerate'] and st['d'] is not None and st['d']>=dmin and st['lo']>0)
        or (st['degenerate'] and st['mean']>0))


def decide(res,tech_ok,th):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if not any(res['all'][ch]['pass'] for ch in ('mlp','att')):
        return dict(verdict='NO-WRITE-SIGNAL',
            next_step=f'「层 0–3 单层与联合切断均不承载答前颜色读出（MDE d≈{res["mde_d"]}）」入排除集；C 换靶')
    emb=res['emb']
    ew='EMB-SUFFICIENT' if emb['retained']>=th['emb_full'] else ('EMB-PARTIAL' if emb['retained']>=th['emb_part'] else 'EMB-INSUFFICIENT')
    pin='PIN-NOT-SPECIFIC' if res['pin']['fail'] else 'PIN-SPECIFIC'
    add=res['add']
    aw='SUB-ADDITIVE' if add['lo']>0 else ('SUPER-ADDITIVE' if add['hi']<0 else 'ADDITIVE')
    sig={ch:[l for l in WIN if res['single'][f'{ch}@{l}']['pass_bh']] for ch in ('mlp','att')}
    lw='LAYER-UNRESOLVED' if not any(sig.values()) else '+'.join(f'{ch.upper()}:{{{",".join(str(l) for l in ls)}}}' for ch,ls in sig.items() if ls)
    sw='COLOUR-SPECIFIC' if res['spec_any'] else 'NOT-COLOUR-SPECIFIC'
    nxt={'EMB-SUFFICIENT':'写入者=静态实体码；C4 转 B28–B32 读取端精细分解或直接进 E3 移植',
         'EMB-PARTIAL':'静态码为主、上下文汇聚为辅；C4 头级供体溯源定辅因',
         'EMB-INSUFFICIENT':'写入需要上下文汇聚；C4 对 B0–B3 注意力头做供体位置溯源'}[ew]
    return dict(verdict=f'{ew} {pin} {aw} {lw} {sw}',next_step=nxt)


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');th=spec['thresholds']
    assert names==arm_names(spec) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2);KL=raw['kl'].transpose(1,0).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
    PROB=raw['prob'].transpose(1,0)
    C,A=KL.shape;ar=np.arange(C)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1)
    Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    WC=S.argmax(-1)!=win[:,None]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));cids=set(sum(spec['choices'],[]));kind={}
    for key in np.unique(TOP):
        if key in cids:
            kind[int(key)]=1;continue
        text=tok.decode([int(key)]).strip()
        kind[int(key)]=2 if text and all(unicodedata.category(ch)[0]=='P' for ch in text) else 3
    CAT=np.array([[0 if TOP[i,a]==TOP[i,0] else kind[int(TOP[i,a])] for a in range(A)] for i in range(C)],np.int8)
    fam=np.array([q['family_id'] for q in qs]);members=[np.flatnonzero(fam==f) for f in sorted(set(fam))]
    assert all(len(m)==2 for m in members),'each object must contribute exactly two frames'
    rng=np.random.default_rng(spec['seed']);pair=np.array(members);F=len(members)
    draws=pair[rng.integers(0,F,size=(spec['bootstrap'],F))].reshape(spec['bootstrap'],-1)
    idx=lambda nm:names.index(nm)
    # window necessity (cutall per channel)
    alls={}
    for ch in ('mlp','att'):
        d=Mb-Ma[:,idx(f'{ch}-cutall')]
        st=bootstat(d,draws)
        st['pass']=bool(dir_ok(st,th['drop_d']) and st['p']<th['alpha'])
        alls[ch]=(d,st)
    # single-layer necessity with BH over 8 tests + direction gate
    drops1={(ch,l):Mb-Ma[:,idx(f'{ch}-cut1@{l}')] for ch in ('mlp','att') for l in WIN}
    sts1={k:bootstat(v,draws) for k,v in drops1.items()}
    bh1=bh_pass({f'{k[0]}@{k[1]}':v for k,v in sts1.items()},th['alpha'])
    singles={}
    for ch in ('mlp','att'):
        for l in WIN:
            st=sts1[(ch,l)]
            st['pass_bh']=bool(bh1.get(f'{ch}@{l}',False) and dir_ok(st,th['drop_d']))
            singles[(ch,l)]=st
    # single-layer colour specificity vs random-position same-layer cuts
    specs={}
    for ch in ('mlp','att'):
        for l in WIN:
            rnd_drop=(Mb-Ma[:,idx(f'rnd1-{ch}-cut1@{l}')]+Mb-Ma[:,idx(f'rnd2-{ch}-cut1@{l}')])/2
            specs[(ch,l)]=bootstat(drops1[(ch,l)]-rnd_drop,draws)
    bhs=bh_pass({f'{k[0]}@{k[1]}':v for k,v in specs.items()},th['alpha'])
    spec_any=False
    for ch in ('mlp','att'):
        for l in WIN:
            st=specs[(ch,l)]
            st['pass_bh']=bool(bhs.get(f'{ch}@{l}',False) and dir_ok(st,th['spec_d']))
            spec_any=spec_any or st['pass_bh']
    # cut+restore recall
    restore={}
    for ch in ('mlp','att'):
        dall=float(alls[ch][0].mean())
        for l in WIN:
            g=Ma[:,idx(f'{ch}-res@{l}')]-Ma[:,idx(f'{ch}-cutall')]
            st=bootstat(g,draws)
            st['recall']=round(float(g.mean()/dall),4) if dall>1e-9 else None
            restore[(ch,l)]=st
    # additivity: sum of single-layer drops minus the joint cut
    addrows=sum(drops1[(ch,l)] for ch in ('mlp','att') for l in WIN)-alls['mlp'][0]-alls['att'][0]
    add=bootstat(addrows,draws)
    # embedding pinning
    demb=Mb-Ma[:,idx('emb-noun')];stemb=bootstat(demb,draws)
    retained=float(Ma[:,idx('emb-noun')].mean()/Mb.mean()) if abs(float(Mb.mean()))>1e-9 else 0.
    dpin=Mb-Ma[:,idx('emb-rnd1')];stpin=bootstat(dpin,draws)
    pin_fail=bool(dir_ok(stpin,th['spec_d']) and stpin['p']<th['alpha'])
    import math
    mde_d=round((1.959964+0.841621)/math.sqrt(F),3)
    res=dict(all={ch:alls[ch][1] for ch in ('mlp','att')},single={f'{ch}@{l}':singles[(ch,l)] for ch in ('mlp','att') for l in WIN},
        spec={f'{ch}@{l}':specs[(ch,l)] for ch in ('mlp','att') for l in WIN},restore={f'{ch}@{l}':restore[(ch,l)] for ch in ('mlp','att') for l in WIN},
        add=add,emb=dict(retained=retained,**J(stemb)),pin=dict(fail=pin_fail,**J(stpin)),spec_any=spec_any,mde_d=mde_d,
        drop_mean=dict(mlp=float(alls['mlp'][0].mean()),att=float(alls['att'][0].mean())))
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(res,tech_ok,th)
    # layer matrix (D25: print everything)
    matrix=[]
    for ch in ('mlp','att'):
        for l in WIN:
            a1=idx(f'{ch}-cut1@{l}');ar2=idx(f'{ch}-res@{l}');ac=idx(f'{ch}-cutall')
            matrix.append(dict(ch=ch,l=l,m_cut1=float(Ma[:,a1].mean()),drop=float(drops1[(ch,l)].mean()),
                drop_d=singles[(ch,l)]['d'],drop_p=singles[(ch,l)]['p'],pass_bh=bool(singles[(ch,l)]['pass_bh']),
                spec_d=specs[(ch,l)]['d'],spec_p=specs[(ch,l)]['p'],spec_bh=bool(specs[(ch,l)]['pass_bh']),
                m_res=float(Ma[:,ar2].mean()),m_cutall=float(Ma[:,ac].mean()),gain=float(restore[(ch,l)]['mean']),
                recall=restore[(ch,l)]['recall']))
    rnd_curve=[]
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            for l in WIN:
                a=idx(f'{r}-{ch}-cut1@{l}')
                rnd_curve.append(dict(rnd=r,ch=ch,l=l,m_mean=float(Ma[:,a].mean()),kl_med=float(np.median(KL[:,a]))))
    # mechanism profile (norms, descriptive only)
    mech={}
    mech_path=work/'mech-raw.npz'
    if mech_path.exists():
        with np.load(mech_path,allow_pickle=False) as z:
            U=len(spec['units']['gp'])+len(spec['units']['g5'])
            for nm in z.files:
                arr=z[nm].astype(np.float32)
                mech[nm]=dict(unit_norm=float(np.linalg.norm(arr[:,:U],axis=1).mean()),head_norm=float(np.linalg.norm(arr[:,U:],axis=1).mean()))
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=float((CAT[:,0]==1).mean()),winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    dmlp=alls['mlp'][0]
    sub=dict(by_frame={str(f):dict(mean=float(dmlp[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(dmlp[splits==s].mean()) if (splits==s).any() else None,n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(dmlp[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c3-write-layers.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        all=dict(mlp=J(alls['mlp'][1]),att=J(alls['att'][1])),single=J(res['single']),specificity=J(res['spec']),
        restore=J(res['restore']),additivity=J(add),emb=J(res['emb']),pin=J(res['pin']),spec_any=spec_any,mde_d=mde_d,
        drop_mean=res['drop_mean'],layer_matrix=J(matrix),rnd_curve=J(rnd_curve),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants (random-position MATERIAL_TAG shared with C2); R-MTH-29 random-object controls.')
    profile=['# C3 写入层分解剖面（B0–B3 单层切断/恢复 + 嵌入钉死，OLD 390 题）','',
        '|通道|层|cut1 M|跌幅|d|p|BH|Δspec d|Δspec BH|res M|gain|recall|','','|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in matrix:
        profile.append(f"|{r['ch']}|{r['l']}|{r['m_cut1']:.3f}|{r['drop']:.3f}|{r['drop_d']}|{r['drop_p']:.4f}|{r['pass_bh']}|{r['spec_d']}|{r['spec_bh']}|{r['m_res']:.3f}|{r['gain']:.3f}|{r['recall']}|")
    profile+=['','随机位置单层切断对照（M 均值 / KL 中位）：','']
    for r in rnd_curve:
        profile.append(f"- {r['rnd']}-{r['ch']}@{r['l']}: M {r['m_mean']:.3f}，KL {r['kl_med']:.3f}")
    profile+=['','窗口与全局统计：','',
        f"D_mlp(cutall)={res['all']['mlp']['mean']:.3f} [{res['all']['mlp']['lo']:.3f}, {res['all']['mlp']['hi']:.3f}] d={res['all']['mlp']['d']} p={res['all']['mlp']['p']:.4f} pass={res['all']['mlp']['pass']}",
        f"D_att(cutall)={res['all']['att']['mean']:.3f} [{res['all']['att']['lo']:.3f}, {res['all']['att']['hi']:.3f}] d={res['all']['att']['d']} p={res['all']['att']['p']:.4f} pass={res['all']['att']['pass']}",
        f"可加性 A={add['mean']:.3f} [{add['lo']:.3f}, {add['hi']:.3f}] p={add['p']:.4f}",
        f"EMB retained={retained:.3f}（drop d={stemb['d']}）；PIN 对照 fail={pin_fail}",
        f"MDE d={mde_d}",'',f"判决：{verdict['verdict']}",'']
    (out/'c3-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(Mb[i]-Ma[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==38 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    for ch in ('mlp','att'):
        assert specs[f'{ch}-cutall']['chan']==ch and specs[f'{ch}-cutall']['layers']==[0,1,2,3] and specs[f'{ch}-cutall']['tgt']=='noun'
        for l in WIN:
            assert specs[f'{ch}-cut1@{l}']['layers']==[l]
            assert specs[f'{ch}-res@{l}']['layers']==[b for b in WIN if b!=l]
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            for l in WIN:
                assert specs[f'{r}-{ch}-cut1@{l}']['tgt']==r and specs[f'{r}-{ch}-cut1@{l}']['layers']==[l]
    assert specs['emb-noun']['mode']=='freeze' and specs['emb-noun']['tgt']=='noun'
    assert specs['emb-rnd1']['mode']=='freeze' and specs['emb-rnd1']['tgt']=='rnd1'
    assert specs['sham@0']['mode']=='none' and specs['base']['mode']=='none'
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    # make_spans: same random positions as C2 (shared MATERIAL_TAG)
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        cols=[s for s in q['span']];w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    # synthetic decision scenarios
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        rngS=np.random.default_rng(7)
        def setdrop(nm,scale,noise=0.15):
            scores[names.index(nm),:,0]=10-scale*(1+noise*rngS.random(C))
        if scenario!='degenerate':
            cutall=dict(layered=dict(mlp=0.6,att=0.),emb_fail=dict(mlp=2.2,att=0.2),nonspec=dict(mlp=1.4,att=0.2),
                        nosignal=dict(mlp=0.,att=0.),attdom=dict(mlp=0.,att=1.0))[scenario]
            for ch in ('mlp','att'):
                setdrop(f'{ch}-cutall',cutall[ch])
                for l in WIN:
                    setdrop(f'{ch}-res@{l}',cutall[ch]*0.95)
        if scenario=='layered':
            setdrop('mlp-cut1@0',0.8,0.05)
            setdrop('mlp-res@0',0.2,0.05)
            setdrop('emb-noun',0.05,0.02)
            for r in ('rnd1','rnd2'):
                for ch in ('mlp','att'):
                    for l in WIN: setdrop(f'{r}-{ch}-cut1@{l}',0.,0.)
        elif scenario=='emb_fail':
            for l in WIN:
                setdrop(f'mlp-cut1@{l}',0.2,0.05)
                setdrop(f'att-cut1@{l}',0.05,0.05)
            setdrop('emb-noun',9.0,0.05)
            for r in ('rnd1','rnd2'):
                for ch in ('mlp','att'):
                    for l in WIN: setdrop(f'{r}-{ch}-cut1@{l}',0.,0.)
        elif scenario=='nonspec':
            for l in WIN: setdrop(f'mlp-cut1@{l}',1.0,0.05)
            setdrop('emb-noun',0.3,0.05)
            for r in ('rnd1','rnd2'):
                for ch in ('mlp','att'):
                    for l in WIN: setdrop(f'{r}-{ch}-cut1@{l}',1.0,0.05)
        elif scenario=='attdom':
            setdrop('att-cut1@1',1.2,0.05)
            setdrop('emb-noun',0.1,0.02)
            for r in ('rnd1','rnd2'):
                for ch in ('mlp','att'):
                    for l in WIN: setdrop(f'{r}-{ch}-cut1@{l}',0.,0.)
        elif scenario=='nosignal':
            setdrop('emb-noun',0.01,0.0)
        else:
            a=names.index('mlp-cutall');scores[a,:,0]=9.0
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        KL=np.zeros((A,C),np.float32)
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=np.zeros((A,C),np.int64),
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('layered','emb_fail','nonspec','attdom','nosignal','degenerate')}
    assert got['layered']=='EMB-SUFFICIENT PIN-SPECIFIC SUB-ADDITIVE MLP:{0} COLOUR-SPECIFIC',got
    assert got['emb_fail'].startswith('EMB-INSUFFICIENT PIN-SPECIFIC SUPER-ADDITIVE'),got
    assert got['nonspec'].startswith('EMB-SUFFICIENT PIN-SPECIFIC') and 'NOT-COLOUR-SPECIFIC' in got['nonspec'],got
    assert got['attdom'].startswith('EMB-SUFFICIENT PIN-SPECIFIC SUB-ADDITIVE ATT:{1}') and 'COLOUR-SPECIFIC' in got['attdom'],got
    assert got['nosignal']=='NO-WRITE-SIGNAL',got
    # degenerate guard: constant non-zero cutall drop -> degenerate flag, mean>0 passes
    c3=build('degenerate')
    assert c3['all']['mlp']['degenerate'] and c3['all']['mlp']['mean']==1.0 and c3['all']['mlp']['pass'],c3['all']['mlp']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got),ensure_ascii=False),flush=True)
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
        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c3-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','c3-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, the full intervention path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c3-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=3600,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(FIXED/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'c3-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C3 写入层分解技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=3600,check=True)
    report=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv,'--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'smoke':smoke,'readback':read_back,'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
