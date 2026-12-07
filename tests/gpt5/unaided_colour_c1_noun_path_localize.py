"""Step C1: layer-by-layer cut/restore of the noun-span attention input at the answer position (3762 6-C retrieval-operator gauge)."""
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
B2_OUT=RESULT/'unaided_colour_unit_parameter_swap_v2'
B5_OUT=RESULT/'unaided_colour_b5_confirm_v3'
OUT=RESULT/'unaided_colour_c1_noun_path_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c1_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c1_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c1_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c1-noun-path.v1'
RUN='unaided-colour-c1-noun-path-v1'
BATCH=12
WIDTH=64
LAYERS=40
RND_POINTS=(5,10,15,20,25,30,35,40)
SHAM=(0,13,26,39)
CAP=5400
SEED=2026120501
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,spec_d=.20,recall=.80,alpha=.05)
MATERIAL_TAG='unaided-colour-c1-noun-path.material.v1'
RULE=dict(
 question='(Q1) 答前位置的颜色读出依赖哪些层的物名 span 注意力输入：累计切断后行为终点是否崩塌？(Q2) 崩塌是否物名特异（对照同宽度随机跨度切断）？(Q3) 恢复哪几层的物名输入即可召回绝大部分跌幅——「按物体索引的颜色」在哪个层范围成为注意力可读的形式？',
 material='复用已归档固定布局运行的 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用题目文件、分块与行序；切断目标直接用题目自带 span 字段（物名 token 位置，闭区间）。全部材料已开放，本轮是通路定位，不是候选盲测。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末批另做一次同布局重复前向并要求全词表逐位相等。',
 arms='所有干预只作用于答前位置的注意力可见 mask（把目标 span 的列从可见集置 False），前缀位置的表示不变；切断层 l 后，层 l+1..39 的答前位置前向自然级联受影响。臂：cut@L（L=1..40，层 0..L-1 物名 span 全切断，cut@40 即全切断）；res@l（l=0..39，全 40 层切断唯层 l 恢复）；rnd1/rnd2@L（L∈{5,10,15,20,25,30,35,40}，对照：每题一个确定性伪随机同宽度 token 跨度，种子用 MATERIAL_TAG 与 METHOD 解耦，避开真 span 与两端格式位）；sham@0（无改动，从第 0 层走完整分支路径，量化分支路径相对整批前向的纯数值噪声）。共 97 臂。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分数的胜出色与竞争色由基线确定（D15），M=胜出色分数−竞争色分数，ΔM=M臂−M基线；实际首 token 及类别；十一色胜出色是否改变；首 token 色词率（行为地板 0.3333，D4）。机制剖面（存档，不作硬门）：每臂每行存 B34 层 MLP 激活的 G+ 32 单元值与 8 头（B5 fold0 提名，与 B4 归档逐值一致）所在层的注意力输出头切片；分析阶段与 B2 归档 donor-means 的 own/rival 类平均剖面算余弦差（M_unit）及 8 头输出运行内类平均差方向投影（M_head，提名半构造方向）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：390/390 基线与归档逐值相等；末批重复前向逐位相等；全部 sham 的 KL ≤0.02。任一不过记 TECH-FAIL，不作科学判定。',
 main='主判据 1（恢复定位）：跌落 D_M = mean_objects[M_base − M(cut@40)]，按物体整群自助 2000 次给区间；单层恢复召回 r_l = (M(res@l) − M(cut@40)) / D_M；S* = 按 r_l 降序贪心累计 ≥0.80 的最小层集合；LOCALIZED：|S*|≤5；MULTI-REGION：6≤|S*|≤29；DISTRIBUTED-REDUNDANT：|S*|≥30。无信号分支：D_M 的 95% 下界 ≤0 → NO-RETRIEVAL-SIGNAL。主判据 2（物名特异性）：Δ_spec = D_M(noun) − mean(D_M(rnd1), D_M(rnd2))（L=40 全切断），物体配对，机制假设 = 物名跌幅更大（R-MET-50 写明期望符号）；过门 = d ≥0.20、整群自助 95% 下界 >0、双侧 p、BH 5%；退化护栏：cut@40 的 M 零方差时记 degenerate、区间退化为点、按均值>0 且下界>0 判（R-MET-49）。',
 verdict='1 技术门未过 → TECH-FAIL（技术门）。2 D_M 不显著 → NO-RETRIEVAL-SIGNAL，「答前颜色读出依赖物名 span 注意力输入」写入排除集，定位读数降为线索。3 判据 2 不过 → NOT-NOUN-SPECIFIC，任何内容词注意力携带等量信息，定位读数降为线索。4 判据 2 过 + 判据 1 三分支 → NOUN-SPECIFIC × {LOCALIZED, MULTI-REGION, DISTRIBUTED-REDUNDANT}。5 LOCALIZED + NOUN-SPECIFIC → 下一步 C2 对 S* 层做写入者分解。判决后不调阈值。',
 power='配对 d 检验（195 物体，两问法整群）：d=0.20 时功效 0.875；MDE 在协议中报告（D23）。',
 scope='单模型单快照、已开放材料、只干预答前位置的注意力可见性；切断的是「物名 span 对答前位置的注意力输入」这一条通路，前缀其他位置的物名表示与 MLP 直通通路未被切断；因此 NO-RETRIEVAL-SIGNAL 只否定「经答前位置注意力的物名通路」，不否定全部检索形式。随机跨度对照区分物名特异与一般内容贡献（R-MTH-29 随机对象值）。跨运行锚只锚种子不变量；随机跨度种子与 METHOD 解耦（R-MET-51）。')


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
    for l in range(1,LAYERS+1):
        names+=[f'cut@{l}']
    for l in range(LAYERS):
        names+=[f'res@{l}']
    for r in ('rnd1','rnd2'):
        for l in RND_POINTS:
            names+=[f'{r}@{l}']
    names+=['sham@0']
    return names


def arm_specs():
    arms=[]
    for l in range(1,LAYERS+1):
        arms.append(dict(name=f'cut@{l}',cut=set(range(l)),tgt='noun'))
    for l in range(LAYERS):
        arms.append(dict(name=f'res@{l}',cut=set(range(LAYERS))-{l},tgt='noun'))
    for r in ('rnd1','rnd2'):
        for l in RND_POINTS:
            arms.append(dict(name=f'{r}@{l}',cut=set(range(l)),tgt=r))
    arms+=[dict(name='sham@0',cut=set(),tgt='none')]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_layer_sparsity.py','tests/gpt5/unaided_colour_b5_headline_confirm.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/head-nomination.json','tests/gpt5/result/unaided_colour_b5_confirm_v3/protocol.json',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C1_NOUN_PATH_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['spec_d']
    pw=module.achieved_power(195,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='195 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,195,.10))


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    return dict(units=groups(),arms=[a['name'] for a in arm_specs()],rnd_points=list(RND_POINTS),sham=list(SHAM),
                choices_source_sha256=file_sha(RESULT/'real_object_color_atlas_v1/plan.json'),
                choices=sel['choices'],colors=sel['colors'],seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','切断'),('q','恢复'),('q','物名'),('q','注意力来源'),('q','检索算子'),('q','span')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    b5={}
    try:
        rec=Path(read(B5_OUT/'run-location.json')['record'])
        b5['B5 '+rec.name]=parent_receipt(cli,rec,('protocol.json','head-nomination.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        b5['B5 local']=dict(sha256=file_sha(B5_OUT/'head-nomination.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,b5=b5))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status'],b5={k:v['status'] for k,v in b5.items()}),ensure_ascii=False),flush=True)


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
    plan=old|dict(title='无档案物名问色：物名 span 注意力通路的逐层切断-恢复定位（C1，3762 §6-C 口径）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='若答前位置的颜色读出依赖物名 span 注意力输入，则累计切断应使 M 逐层崩塌（物名切断显著强于同宽随机跨度对照），且存在小层集合 S*（|S*|≤5），单独恢复这些层即可召回 ≥80% 跌幅；若为多路冗余，则需恢复 ≥30 层。',
        alternatives='跌幅不显著（颜色信息不经答前位置物名注意力）；跌幅与随机跨度对照无异（一般内容贡献而非物名特异）；恢复高度分布式（多层联合携带）；或分支路径数值噪声超过 sham 门。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c1-noun-path',revision='v1',case_count=390,exposure=RULE['material']),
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
    assert st['seconds']*(390//12+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'c1-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3762 §6-C 口径的 C1 预注册执行（COLOUR_C1_NOUN_PATH_PREREG_v1.md）：在答前位置按层切断/恢复物名 span 对答前位置的注意力输入，配同宽度随机跨度对照，行为终点（M/KL/首 token）作硬判据，机制剖面（B34 G⁺/G⁵ 激活与前 8 头输出切片范数）只作描述性存档。材料为已开放的 OLD 390 题，逐位复用。中心无同口径运行（方法键与关键词查重 0 命中）。排练与 smoke 在 4 个技术包（36 题）上走过完整路径：基线锚 36/36、重复前向逐位相等、sham 0.0033；排练 TECH-FAIL 是 36≠390 的设计行为。科学阈值未据排练改动。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span (closed interval from the question file) plus two deterministic same-width random spans; seed decoupled from METHOD (R-MET-51)."""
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


def full_block(model,layer,c,x,units=None):
    q,k,v=model.qkv(layer,x,model.rope(x,c['position']))
    z=model.attention(layer,q,k,v,c['mask']).reshape_as(x)
    p=x+layer.self_attn.o_proj(z)
    h=layer.post_attention_layernorm(p)
    a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
    if units:
        a=a.clone();a[:,-1,units]=0
    return q,k,v,a,p+layer.mlp.down_proj(a)


def base_block(model,layer,c):
    x=c['x'].cuda()
    q,k,v,a,y=full_block(model,layer,c,x)
    c['x']=y.cpu()
    return x,k,v,a,y


def branch(model,layer,br,ang,K,V,vis,b,spans):
    """One layer for one arm; at layers in br['cut'] the arm's target-span columns are hidden from the answer-position query."""
    t=model.t;state=br['state']
    q1,k1,v1=model.qkv(layer,state[:,None],ang)
    kk=t.cat((K[:,:,:-1],k1),2);vv=t.cat((V[:,:,:-1],v1),2)
    v2=vis
    if b in br['cut']:
        v2=vis&(~spans[br['tgt']])[:,None,None,:]
    z=model.attention(layer,q1,kk,vv,v2).reshape(state.shape[0],1,-1)
    post=state[:,None]+layer.self_attn.o_proj(z)
    h=layer.post_attention_layernorm(post)
    a=(layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h))[:,0]
    return (post+layer.mlp.down_proj(a)[:,None])[:,0],z.reshape(z.shape[0],-1),a


def run_packet(model,packet,spec,choices,record,repeat,index,total,start,archived,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    keys=[q['case_id'] for q in rows];spans={k:t.as_tensor(v[:n],device='cuda') for k,v in c['spans'].items()}
    units=spec['units'];heads=units['fold0']['heads'];head_by=units['head_layers'];U=units['gp']+units['g5']
    branches=[];Ks=[];Vs=[];hin=[];passes=0
    head_cols={};off=len(U)
    for lay in head_by:
        hid=[h['head'] for h in heads if h['layer']==lay]
        head_cols[lay]=(off,hid);off+=128*len(hid)
    mlen=off
    arm_list=arm_specs()
    assert off==len(U)+8*128 and len({a['name'] for a in arm_list})==len(arm_list)
    mechs={a['name']:np.zeros((n,mlen),np.float16) for a in arm_list}
    for b in range(LAYERS):
        with model.block(b) as layer:
            x,k,v,a,y=base_block(model,layer,c)
            Ks.append(k[:n].clone());Vs.append(v[:n].clone());hin.append(x[:n,-1].clone())
            if b==0:
                ang=tuple(e[:n,-1:] for e in model.rope(x,c['position']));vis=c['valid'][:n,None,None,:]
                for arm in arm_list:
                    branches.append(dict(name=arm['name'],state=hin[0],cut=arm['cut'],tgt=arm['tgt'],start=arm.get('start',0)))
            for br in branches:
                if b>=br['start']:
                    out,z,aa=branch(model,layer,br,ang,Ks[b],Vs[b],vis,b,spans);br['state']=out;passes+=1
                    if b==34:
                        mechs[br['name']][:,:len(U)]=aa[:,U].float().cpu().numpy().astype(np.float16)
                    if b in head_cols:
                        o,hid=head_cols[b]
                        mechs[br['name']][:,o:o+128*len(hid)]=z.view(z.shape[0],40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    names=arm_names(spec)
    lg={'base':model.logits(c['x'][:n,-1].cuda())}
    for br in branches:
        lg[br['name']]=model.logits(br['state'].cuda())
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
    info=dict(split=packet['split'],n=n,case_ids=keys,passes=passes,
        archive_exact=int(sum(S[0,i].tolist()==archived[keys[i]]['scores'][0] and int(TOP[0,i])==archived[keys[i]]['top'][0] for i in range(n))))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info.update(sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))
    if repeat:
        c2=setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,
        mechs={nm:mechs[nm] for nm in names if nm in mechs})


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
                out=run_packet(model,packet,spec,choices,not smoke,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,archived,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),ms_per_branch_pass=round(1000*seconds/max(1,out['info']['passes']),2),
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
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in tech),
                ms_per_branch_pass=round(float(np.mean([x['ms_per_branch_pass'] for x in tech])),2),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def boot(X,case_draws,stat):
    out=[]
    for a0 in range(0,X.shape[1],16):
        m=getattr(np,stat)(X[:,a0:a0+16][case_draws].astype(np.float32),axis=1)
        out.append(np.quantile(m,[.025,.975],axis=0).T)
    return np.concatenate(out,0)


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


def decide(res,tech_ok,th):
    loc=res['loc']
    if not tech_ok:
        verdict='TECH-FAIL（技术门）'
    elif res['drop']['lo']<=0:
        verdict='NO-RETRIEVAL-SIGNAL'
    elif not res['spec']['pass']:
        verdict='NOT-NOUN-SPECIFIC + '+loc
    else:
        verdict='NOUN-SPECIFIC + '+loc
    nxt={'TECH-FAIL（技术门）':'修门后按真实状态重跑',
        'NO-RETRIEVAL-SIGNAL':'物名 span 注意力通路写入排除集；C 换靶（MLP 直通或前缀位置表示）',
        'NOT-NOUN-SPECIFIC':'一般内容贡献主导；定位读数降为线索，C 换靶',
        }.get(verdict.split(' + ')[0],'以 S* 层为靶做写入者分解（C2）')
    return dict(verdict=verdict,loc=loc,next_step=nxt)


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
    DM=Ma-Mb[:,None];WC=S.argmax(-1)!=win[:,None]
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
    a_cut=idx('cut@40')
    drop=Mb-Ma[:,a_cut]
    drop_b=bootstat(drop,draws)
    rnds=[bootstat(Mb-Ma[:,idx(f'rnd{r}@40')],draws) for r in (1,2)]
    dspec=drop-(Mb-Ma[:,idx('rnd1@40')]+Mb-Ma[:,idx('rnd2@40')])/2
    spec_b=bootstat(dspec,draws)
    spec_b['pass']=bool((not spec_b['degenerate'] and spec_b['d']>=th['spec_d'] and spec_b['lo']>0 and spec_b['p']<th['alpha'])
        or (spec_b['degenerate'] and spec_b['mean']>0))
    drop_mean=float(drop.mean())
    if drop_mean<=1e-9:
        r_l={l:None for l in range(LAYERS)};sstar=[];loc='NO-SIGNAL'
    else:
        r_l={l:(float(Ma[:,idx(f'res@{l}')].mean())-float(Ma[:,a_cut].mean()))/drop_mean for l in range(LAYERS)}
        order=sorted(range(LAYERS),key=lambda l:-r_l[l]);acc=0.;sstar=[]
        for l in order:
            sstar.append(l);acc+=r_l[l]
            if acc>=th['recall']:break
        loc='LOCALIZED' if len(sstar)<=5 else ('MULTI-REGION' if len(sstar)<=29 else 'DISTRIBUTED-REDUNDANT')
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    res=dict(drop=drop_b,rnd=rnds,spec=spec_b,recall={str(l):r_l[l] for l in range(LAYERS)},sstar=sstar,loc=loc,drop_mean=drop_mean)
    verdict=decide(res,tech_ok,th)
    # per-layer cut curve + restore recall (D25: print all layers)
    cut_curve=[]
    for l in range(1,LAYERS+1):
        a=idx(f'cut@{l}')
        cut_curve.append(dict(L=l,m_mean=float(Ma[:,a].mean()),m_lo=float(np.quantile(Ma[:,a],.25)),m_hi=float(np.quantile(Ma[:,a],.75)),
            wc=float(WC[:,a].mean()),cw=float((CAT[:,a]==1).mean()),kl_med=float(np.median(KL[:,a]))))
    rnd_curve=[]
    for r in (1,2):
        rnd_curve.append({f'{l}':dict(m_mean=float(Ma[:,idx(f'rnd{r}@{l}')].mean()),wc=float(WC[:,idx(f'rnd{r}@{l}')].mean())) for l in RND_POINTS})
    # mechanism profile (norm curves, descriptive only)
    mech={}
    mech_path=work/'mech-raw.npz'
    if mech_path.exists():
        with np.load(mech_path,allow_pickle=False) as z:
            U=len(spec['units']['gp'])+len(spec['units']['g5'])
            nb=np.linalg.norm(z['base'][:,:U].astype(np.float32),axis=1).mean() if 'base' in z.files else None
        for nm in names[1:]:
            if nm in mech:
                pass
        # norms per arm
        with np.load(mech_path,allow_pickle=False) as z:
            for nm in z.files:
                arr=z[nm].astype(np.float32)
                mech[nm]=dict(unit_norm=float(np.linalg.norm(arr[:,:U],axis=1).mean()),head_norm=float(np.linalg.norm(arr[:,U:],axis=1).mean()))
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=float((CAT[:,0]==1).mean()),winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    sub=dict(by_frame={str(f):dict(mean=float(drop[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(drop[splits==s].mean()) if (splits==s).any() else None,n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(drop[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c1-noun-path.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        drop=J(drop_b),rnd_control=J(rnds),specificity=J(spec_b),recall=J(res['recall']),sstar=[int(l) for l in sstar],
        cut_curve=J(cut_curve),rnd_curve=J(rnd_curve),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants (random-span seed uses MATERIAL_TAG).')
    profile=['# C1 物名通路切断-恢复剖面（答前位置，OLD 390 题）','',
        '|L|cut M均值 [Q1,Q3]|cut 胜出色改变|cut 色词率|cut KL中位|','','|---|---|---|---|---|']
    for r in cut_curve:
        profile.append(f"|{r['L']}|{r['m_mean']:.3f} [{r['m_lo']:.3f}, {r['m_hi']:.3f}]|{r['wc']:.3f}|{r['cw']:.3f}|{r['kl_med']:.3f}|")
    profile+=['','恢复召回 r_l（(M(res@l)−M(cut@40))/D_M）：','']
    profile.append(' '.join(f'B{l}:{r_l[l]:.3f}' if r_l[l] is not None else f'B{l}:—' for l in range(LAYERS)))
    profile+=['','',f"S* = {sstar}（|S*|={len(sstar)} → {loc}）",'',f"D_M={drop_b['mean']:.3f} [{drop_b['lo']:.3f}, {drop_b['hi']:.3f}] p={drop_b['p'] if drop_b['p'] is not None else '—'}",
        f"Δ_spec d={spec_b['d'] if spec_b['d'] is not None else '—'} [{spec_b['lo']:.3f}, {spec_b['hi']:.3f}] p={spec_b['p']:.4f} degenerate={spec_b['degenerate']}",'']
    (out/'c1-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==98 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    for l in range(1,LAYERS+1):
        assert specs[f'cut@{l}']['cut']==set(range(l)) and specs[f'cut@{l}']['tgt']=='noun'
    for l in range(LAYERS):
        assert specs[f'res@{l}']['cut']==set(range(LAYERS))-{l} and specs[f'res@{l}']['tgt']=='noun'
    for r in ('rnd1','rnd2'):
        for l in RND_POINTS:
            assert specs[f'{r}@{l}']['cut']==set(range(l)) and specs[f'{r}@{l}']['tgt']==r
    for b in SHAM:
        assert specs[f'sham@0']['cut']==set() and specs[f'sham@0']['tgt']=='none' and 'start' not in specs[f'sham@0']
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    assert u['head_layers']==sorted({h['layer'] for h in u['fold0']['heads']})
    # make_spans: random spans same width, disjoint from noun span and from each other, inside valid range
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        cols=[len(q['input_ids'])-len(q['input_ids'])+s for s in q['span']]
        cols=[s for s in q['span']]
        w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    sp2=make_spans(qs)
    assert all((sp['rnd1'][i]==sp2['rnd1'][i]).all() for i in range(len(qs))),'random spans must be deterministic'
    # synthetic decision scenarios
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.zeros((A,C),np.int64)
        a_cut=names.index('cut@40')
        if scenario!='degenerate':
            drop=np.where(np.arange(C)%2==0,1.5,1.0)
            scores[a_cut,:,0]=10-drop
            a_r1=names.index('rnd1@40');a_r2=names.index('rnd2@40')
            rngS=np.random.default_rng(7)
            coef=dict(localized=.05,redundant=.05,nonspec=None,degenerate=0.)[scenario]
            if scenario=='nonspec':
                # near-identical drops for noun and random spans: specificity d small
                scores[a_r1,:,0]=10-drop*(.9+.2*rngS.random(C));scores[a_r2,:,0]=10-drop*(.85+.3*rngS.random(C))
            else:
                scores[a_r1,:,0]=10-drop*coef;scores[a_r2,:,0]=10-drop*coef
            if scenario=='localized':
                restore={28:1.,29:.6,30:.5,31:.7,32:.4}
                for l in range(40):
                    a=names.index(f'res@{l}')
                    scores[a,:,0]=10-drop*(1-restore.get(l,.02))
            elif scenario=='redundant':
                share=.8/36+.002*rngS.random(40)
                for l in range(40):
                    a=names.index(f'res@{l}')
                    scores[a,:,0]=10-drop*(1-share[l])
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('localized','redundant','nonspec','degenerate')}
    assert got['localized']=='NOUN-SPECIFIC + LOCALIZED',got
    assert got['redundant']=='NOUN-SPECIFIC + DISTRIBUTED-REDUNDANT',got
    assert got['nonspec']=='NOT-NOUN-SPECIFIC + '+got['nonspec'].split(' + ')[1],got
    assert got['degenerate']=='NO-RETRIEVAL-SIGNAL',got
    # degenerate guard: constant non-zero drop rows -> degenerate flag with point interval, mean>0 passes
    folder=SYNTHETIC/'degenerate2';folder.mkdir(parents=True,exist_ok=True)
    a_cut=names.index('cut@40')
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10;scores[a_cut,:,0]=9.0
    tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=np.zeros((A,C),np.int64),
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    c2=analyse(folder,spec,syn)
    assert c2['drop']['degenerate'] and c2['drop']['mean']==1.0 and c2['specificity']['degenerate'],c2['drop']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,units=dict(gp=len(u['gp']),g5=len(u['g5']),heads=len(u['fold0']['heads']))),ensure_ascii=False),flush=True)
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
        save(work/'conclusion.json',conclusion);keep('c1-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','arm-names.json','c1-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, control branch, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','layer-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(FIXED/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'c1-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C1 切断-恢复技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=1800,check=True)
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
