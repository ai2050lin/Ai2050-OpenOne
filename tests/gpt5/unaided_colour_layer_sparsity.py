"""Step A: fixed 12x64 layout, answer-position scan of per-layer MLP/attention necessity and MLP sparsity."""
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
GROUPS=RESULT/'colour_gradient_groups_v1'
OUT=RESULT/'unaided_colour_layer_sparsity_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_layer_sparsity_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_layer_sparsity_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_layer_sparsity_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-layer-sparsity.v1'
RUN='unaided-colour-layer-sparsity-v1'
BATCH=12
WIDTH=64
LAYERS=40
NEURONS=17408
LEVELS={'k1':175,'k2':349,'k5':871,'k78':1358,'k25':4352}
TOPK={'k1':175,'k2':349,'k5':871,'k78':1358,'k25':4352,'joint78':1358,'joint25':4352}
RAND={'r78','jointrand78'}
SCAN=('mlp0','attn0')+tuple(LEVELS)+('r78',)
JOINT=('joint78','jointrand78','joint25')
SHAM=(0,13,26,39)
CAP=5400
SEED=2026120201
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
ARCHIVED_ARMS=['native','physical','head','head_ctrl','b36','b36_ctrl','b39','b39_ctrl']
THRESHOLDS=dict(need=.7,sparse=.2,sham=.01,colour=.25)
OWN_COLOUR={'green':'green','gray':'gray'}
RULE=dict(
 question='在固定的 12×64 原生布局里，无档案物名问色时，答前位置各块 MLP 与注意力输出是否为输出所必需，必需的 MLP 计算能否由该层激活最强的少量单元承担？',
 material='复用已归档固定布局运行的 390 道无档案物名问色题（CoDa 单色物体 195 个，各两种原问法；train 230、validation 78、test 82），逐字节沿用其题目文件、分块、批内行序、12 行×64 宽左填充与末行重复补位。全部材料此前已开放，本轮是量具与稀疏性判定，不构成任何候选的盲测。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线前向的算子顺序与归档脚本一致。基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token。末批另做一次同布局重复前向并要求全词表逐位相等。',
 arms='所有干预只作用于答前位置（最后一列），前缀位置不变。逐层分支：从基线在该层的答前残差出发，之后各层只用基线的 K/V 与本分支的末位 Q/K/V 算到末层。每层八种：MLP 输出置零 mlp0、注意力输出置零 attn0、MLP 只保留按 |A| 最大的 k 个单元 k∈{175,349,871,1358,4352}（占 17408 的 1%、2%、5%、7.8%、25%）、MLP 只保留按题与层哈希抽取的 1358 个随机单元 r78。联合分支：全部 40 层同时只留 1358 个最强单元、随机 1358 个、最强 4352 个。数值对照：sham 分支在第 0、13、26、39 层起不做任何改动走同一分支路径。A1 组对照：B36 八单元与 B39 四单元（旧抄写名单）、B39 绿组与灰组各 32（旧回忆名单）在答前位置置零，各配等范数旋转对照。',
 endpoints='全词表 KL(基线‖分支)（nat）；十一色组分数的胜出色与竞争色由基线确定，M=胜出色分数−竞争色分数，ΔM=M分支−M基线；实际首 token 及其类别（同词/其他基本色/标点/其他）；十一色胜出色是否改变；基线各层答前位置按 |A| 排序前 k 个单元占激活质量的份额。',
 gates='技术门：390/390 基线与归档逐值相等；末批重复前向逐位相等；全部 sham 的 KL ≤0.01，否则记技术失败不作科学判定。必要性层 N：mlp0 的 KL 中位数（按 195 个物体整群自助 2000 次）95% 下界 ≥0.7。稀疏层 S：N 中 k78 的 KL 中位数 95% 上界 ≤0.2。最强单元特异性：S 中每层 r78−k78 的 KL 中位数之差 95% 区间下界 >0。',
 verdict='稀疏：S 非空且特异性全部成立，进入 B（B16–B38 神经元社区发现）。层内分布式：N 非空而 S 为空或特异性不成立，进入 C。答前非必要：N 为空，进入 C 并把注意力来源与上游位置列为首要对象。附加：若 N 非空但没有任何层 mlp0 使 ≥25% 的题十一色胜出色改变，则记「必要性来自通用计算而非选色」，此时无论前述判决如何 C 优先。判决后不调阈值。',
 power='配对二值口径（十一色胜出色是否改变）：195 个物体为独立单位；工具 tools/power_analysis.py 的三栏数字见 power 字段。',
 scope='单模型 Qwen3-14B 单快照、已开放材料、只干预答前位置；最强与随机单元对照只区分「输出是否取决于哪些单元」，不证明任何单元存储颜色。A1 三条旧结论中，绿组、灰组、B36 八单元、B39 四单元在本轮只做同名单、同固定布局的复核（材料为无档案 390 题）；抄写路径四单元 −1.25→+0.50 与八头预测需要各自的档案材料，列入 A1b，本轮未执行。')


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
    old=read(FIXED/'protocol.json')['analysis']['selection']['units']
    frozen=read(GROUPS/'frozen-groups.json')
    out=dict(b36=[36,old['36']],b39=[39,old['39']],green=[39,frozen['candidates']['green']],gray=[39,frozen['candidates']['gray']])
    assert len(out['green'][1])==len(out['gray'][1])==32 and len(out['b36'][1])==8 and len(out['b39'][1])==4
    return out


def packets(qs):
    out=[]
    for split in ('train','validation','test'):
        rows=[q for q in qs if q['split']==split]
        assert rows
        out+=[dict(split=split,rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]
    return out


def arm_names(spec):
    names=['base']+list(JOINT)
    for b in range(LAYERS):
        names+=[f'{arm}@{b}' for arm in SCAN]
        names+=[g for g,(blk,_) in spec['units'].items() if blk==b]
        names+=[f'sham@{b}'] if b in SHAM else []
        names+=[g+'_ctrl' for g,(blk,_) in spec['units'].items() if blk==b]
    return names


def dependencies():
    names=['tests/gpt5/unaided_colour_layer_sparsity.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/colour_gradient_groups_v1/frozen-groups.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    delta=.005
    while module.achieved_power(195,delta,.10)<.8:
        delta+=.0005
    return dict(unit='195 objects (two frames each, cases are paired)',expected_delta=.10,p_d=.10,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,195,.10),
        min_detectable_delta=round(delta,4),power_at_min=round(module.achieved_power(195,delta,.10),3))


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    return dict(units=groups(),levels=LEVELS,topk=TOPK,rand=sorted(RAND),scan=list(SCAN),joint=list(JOINT),sham=list(SHAM),
                choices_source_sha256=file_sha(RESULT/'real_object_color_atlas_v1/plan.json'),
                choices=sel['choices'],colors=sel['colors'],seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','整层置零'),('q','稀疏'),('q','逐层必要'),('q','答前位置'),('q','固定布局'),('q','只留单元')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    gs=parent_receipt(cli,GROUPS,('frozen-groups.json',)) if (GROUPS/'server-receipt.json').exists() else dict(sha256=file_sha(GROUPS/'frozen-groups.json'),status='local_sha_only')
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,groups=gs))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status'],groups=gs['status']),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert sha==old['dataset']['questions_file_sha256'] and len(qs)==390 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(len(q['input_ids'])<=WIDTH for q in qs) and len({q['case_id'] for q in qs})==390
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],groups_source=proof['groups'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：固定布局下答前位置逐层必要性与 MLP 稀疏性判定',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='答前位置的若干晚层 MLP 输出是必需的（整层置零 KL≥0.7），且其中至少一层的必需计算由激活最强的 7.8% 单元承担（只留这些单元 KL≤0.2，且优于同数随机单元）。',
        alternatives='MLP 必需但层内分布式（只留 7.8% 不能恢复）；或答前位置的 MLP 与注意力输出均非必需（信息由上游位置承担）；或 KL 变化来自通用语言计算而非选色；或末位分支路径与整形状前向的数值差异超过阈值。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-layer-sparsity',revision='v1',case_count=390,exposure=RULE['material']),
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
    assert sum(st['group_archive_eligible'].values())>0 and st['group_archive_exact']==st['group_archive_eligible'],'fork did not reproduce archived group arms'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'layer-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3762 预注册的 A 步：在归档的固定 12×64 布局上，对 390 道无档案问色题在答前位置做逐层 MLP/注意力置零与只留少数单元扫描，并复核四个旧单元组。中心无同口径运行。前一次登记 routine-run-9ql4s49n-1796277525892536600 在模型加载前因 protocol 路径错误失败（未产生任何观测），本运行只修正读取路径，判据与阈值未变。第二次登记 routine-run-uvge7clm-1796277713753124600 在 34 包全部采完后、落盘前因汇总行读取缺失字段崩溃，观测数据未保存，服务器定稿 missing_artifacts；其进度日志只显示基线逐值相等、sham KL≈0.003 与旧单元组逐值相等计数为 0（后查明是 [n,1,5120] 分支与归档 [12,64,5120] 几何不同所致，已改为整宽分叉并试跑逐值重现 22/22），未显示任何 KL、ΔM 或判决统计量。本次冻结与前两次的判据哈希相同。第三次登记 routine-run-tz_ime5b-1796279401966787100 在第 1 包第 36 层因整宽分叉对照分支的设备不一致崩溃，未保存任何观测。此后增加「排练模式」（同样 4 个技术包走完整正式路径），排练输出里打印了这 36 题的门控判决结构（按设计判为技术门未过）；这是对 36/390 题的部分预览，判据、阈值、臂与分析流程未因此改动，正式判决以 390 题为准。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def setup(model,rows):
    t=model.t;ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril())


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


def randmask(t,keys,layer,cache):
    if layer not in cache:
        keep=t.zeros((len(keys),1,NEURONS),dtype=t.bfloat16,device='cuda')
        for i,key in enumerate(keys):
            seed=int.from_bytes(hashlib.sha256(f'{METHOD}|{key}|{layer}|r78'.encode()).digest()[:8],'little')
            pick=np.random.default_rng(seed).choice(NEURONS,LEVELS['k78'],replace=False)
            keep[i,0,t.tensor(pick.tolist(),device='cuda')]=1
        cache[layer]=keep
    return cache[layer]


def branch(model,layer,br,ang,K,V,vis,b,keys,masks):
    t=model.t;state=br['state'];edit=br['edit']
    if edit=='attn0':
        post=state[:,None]
    else:
        q1,k1,v1=model.qkv(layer,state[:,None],ang)
        kk=t.cat((K[:,:,:-1],k1),2);vv=t.cat((V[:,:,:-1],v1),2)
        z=model.attention(layer,q1,kk,vv,vis).reshape(state.shape[0],1,-1)
        post=state[:,None]+layer.self_attn.o_proj(z)
    if edit=='mlp0':
        return post[:,0]
    h=layer.post_attention_layernorm(post)
    a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
    if edit=='units':
        a=a.clone();a[:,:,br['units']]=0
    elif edit in TOPK:
        mag=a[:,0].float().abs()
        keep=t.zeros_like(mag);keep.scatter_(1,mag.topk(TOPK[edit],dim=-1).indices,1.)
        a=a*keep[:,None,:].to(a.dtype)
    elif edit in RAND:
        a=a*randmask(t,keys,b,masks)
    return (post+layer.mlp.down_proj(a))[:,0]


def rotate(delta):
    out=delta.roll(173,dims=-1).clone()
    out[...,::2]*=-1
    return out


FORK_GROUPS=('b36','b39')


def run_packet(model,packet,spec,choices,record,repeat,index,total,start,archived,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    keys=[q['case_id'] for q in rows];masks={};branches=[];forks={};Ks=[];Vs=[];hin=[];yout=[]
    mass=np.zeros((n,LAYERS,len(LEVELS)),np.float32);passes=0
    def spawn(name,state,edit,units=None,start=0):
        branches.append(dict(name=name,state=state,edit=edit,units=units,start=start))
    for b in range(LAYERS):
        with model.block(b) as layer:
            x,k,v,a,y=base_block(model,layer,c)
            Ks.append(k[:n].clone());Vs.append(v[:n].clone());hin.append(x[:n,-1].clone());yout.append(y[:n,-1].clone())
            mag=a[:n,-1].float().abs();srt=mag.sort(-1,descending=True).values;tot=srt.sum(-1)+1e-9
            for li,kk in enumerate(LEVELS.values()):
                mass[:,b,li]=(srt[:,:kk].sum(-1)/tot).cpu().numpy()
            if b==0:
                ang=tuple(e[:n,-1:] for e in model.rope(x,c['position']));vis=c['valid'][:n,None,None,:]
                if record:
                    for j in JOINT:
                        spawn(j,hin[0],j)
            here={g:ids for g,(blk,ids) in spec['units'].items() if blk==b and (record or g in FORK_GROUPS)}
            if record:
                for arm in SCAN:
                    spawn(f'{arm}@{b}',hin[b],arm)
                for g,ids in here.items():
                    if g not in FORK_GROUPS:
                        spawn(g,hin[b],'units',ids)
            else:
                for arm in SCAN:
                    spawn(f't{arm}@{b}',hin[b],arm)
            if b in SHAM:
                spawn(f'sham@{b}',hin[b],None)
            for br in branches:
                if b>=br['start']:
                    br['state']=branch(model,layer,br,ang,Ks[b],Vs[b],vis,b,keys,masks);passes+=1
            for g,ids in here.items():
                if g in FORK_GROUPS:
                    # Archived geometry: the whole 12x64 batch runs on with the edit at the last position only,
                    # so the fork is bit-comparable with the archived arm ([12,64,5120] GEMMs, no pooled arm).
                    out=full_block(model,layer,c,x.clone(),ids)[4].cpu()
                    forks[g]=out
                    if record:
                        spawn(g+'_ctrl',(yout[b].float()+rotate(out[:n,-1].cuda().float()-yout[b].float())).to(yout[b].dtype),None,b+1)
                elif record:
                    arm=next(br for br in branches if br['name']==g)
                    spawn(g+'_ctrl',(yout[b].float()+rotate(arm['state'].float()-yout[b].float())).to(yout[b].dtype),None,b+1)
            for g in forks:
                if g not in here:
                    forks[g]=full_block(model,layer,c,forks[g].cuda())[4].cpu()
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    names=arm_names(spec) if record else ['base']+[br['name'] for br in branches]+sorted(forks)
    lg={'base':model.logits(c['x'][:n,-1].cuda())}
    for br in branches:
        lg[br['name']]=model.logits(br['state'].cuda())
    for g in forks:
        lg[g]=model.logits(forks[g][:n,-1].cuda())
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
    ok={};elig={}
    for g in sorted(forks):
        j=ARCHIVED_ARMS.index(g);a=names.index(g)
        elig[g]=int(sum(len(archived[keys[i]]['scores'])>j and len(archived[keys[i]]['top'])>j for i in range(n)))
        ok[g]=int(sum(S[a,i].tolist()==archived[keys[i]]['scores'][j] and int(TOP[a,i])==archived[keys[i]]['top'][j]
            for i in range(n) if len(archived[keys[i]]['scores'])>j and len(archived[keys[i]]['top'])>j))
    info.update(group_archive_exact=ok,group_archive_eligible=elig)
    if repeat:
        c2=setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S,top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,mass=mass)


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
    tech=[];coll={};mass=[];names=None;start=monotonic()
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
                if not smoke:
                    for key in ('scores','top','prob','kl','dtop'):
                        coll.setdefault(key,[]).append(out[key])
                    mass.append(out['mass'])
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},mass=np.concatenate(mass,0),
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                group_archive_exact={g:sum(x['group_archive_exact'][g] for x in tech) for g in FORK_GROUPS},
                group_archive_eligible={g:sum(x['group_archive_eligible'][g] for x in tech) for g in FORK_GROUPS},
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in tech),
                ms_per_branch_pass=round(float(np.mean([x['ms_per_branch_pass'] for x in tech])),2),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    mass=np.concatenate(mass,0),case_ids=np.array([c for x in tech for c in x['case_ids']]))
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


def decide(table,tech_ok,th):
    N=[r['layer'] for r in table if r['mlp0']['kl_lo']>=th['need']]
    S=[b for b in N if table[b]['k78']['kl_hi']<=th['sparse']]
    specific=[b for b in S if table[b]['specificity']['lo']>0]
    colour_layers=[r['layer'] for r in table if r['mlp0']['wc']>=th['colour']]
    if not tech_ok:
        verdict='技术门未过，不作科学判定'
    elif not N:
        verdict='答前非必要'
    elif S and len(specific)==len(S):
        verdict='稀疏'
    else:
        verdict='层内分布式'
    general=bool(N) and not colour_layers
    nxt='C' if (verdict!='稀疏' or general) else 'B'
    return dict(verdict=verdict,Necessary_layers=N,Sparse_layers=S,specific_layers=specific,colour_necessary_layers=colour_layers,
        necessary_only_for_general_computation=general,next_step=nxt)


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json')
    assert names==arm_names(spec) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2);KL=raw['kl'].transpose(1,0).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
    PROB=raw['prob'].transpose(1,0);MASS=raw['mass'];th=spec['thresholds']
    C,A=KL.shape;ar=np.arange(C)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1)
    Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None];WC=S.argmax(-1)!=win[:,None];TC=TOP!=TOP[:,[0]]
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
    klci=boot(KL,draws,'median');dmci=boot(DM,draws,'median');wcci=boot(WC.astype(np.float32),draws,'mean');tcci=boot(TC.astype(np.float32),draws,'mean')
    idx=lambda nm:names.index(nm);specificity={}
    for b in range(LAYERS):
        a=idx(f'k78@{b}');r=idx(f'r78@{b}')
        m=np.median(KL[:,r][draws],axis=1)-np.median(KL[:,a][draws],axis=1)
        specificity[b]=np.quantile(m,[.025,.975]).tolist()
    table=[]
    for b in range(LAYERS):
        row=dict(layer=b)
        for arm in ('mlp0','attn0'):
            a=idx(f'{arm}@{b}')
            row[arm]=dict(kl_med=float(np.median(KL[:,a])),kl_lo=float(klci[a,0]),kl_hi=float(klci[a,1]),wc=float(WC[:,a].mean()),wc_lo=float(wcci[a,0]),wc_hi=float(wcci[a,1]),
                tc=float(TC[:,a].mean()),tc_lo=float(tcci[a,0]),tc_hi=float(tcci[a,1]),dm_med=float(np.median(DM[:,a])),dm_lo=float(dmci[a,0]),dm_hi=float(dmci[a,1]),
                category={str(k):float((CAT[:,a]==k).mean()) for k in (0,1,2,3)},kl_under_005=float((KL[:,a]<.05).mean()),kl_over_07=float((KL[:,a]>=.7).mean()))
        for arm in list(LEVELS)+['r78']:
            a=idx(f'{arm}@{b}');row[arm]=dict(kl_med=float(np.median(KL[:,a])),kl_lo=float(klci[a,0]),kl_hi=float(klci[a,1]),wc=float(WC[:,a].mean()))
        row['specificity']=dict(diff_med=float(np.median(KL[:,idx(f'r78@{b}')])-np.median(KL[:,idx(f'k78@{b}')])),lo=specificity[b][0],hi=specificity[b][1])
        table.append(row)
    joint={j:dict(kl_med=float(np.median(KL[:,idx(j)])),kl_lo=float(klci[idx(j),0]),kl_hi=float(klci[idx(j),1]),wc=float(WC[:,idx(j)].mean()),tc=float(TC[:,idx(j)].mean())) for j in JOINT}
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(table,tech_ok,th)
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs]);subgroups={}
    cell=lambda m,a:[int(m.sum()),round(float(np.median(KL[m,a])),4),round(float(WC[m,a].mean()),4)] if m.any() else [0,None,None]
    for b in sorted(set(verdict['Necessary_layers'])|set(verdict['colour_necessary_layers'])):
        a=idx(f'mlp0@{b}')
        subgroups[str(b)]=dict(by_frame={str(f):cell(frames==f,a) for f in (0,1)},by_split={s:cell(splits==s,a) for s in ('train','validation','test')},
            by_winner={c:cell(win==j,a) for j,c in enumerate(spec['colors'])})
    report={};rng2=np.random.default_rng(spec['seed']+1)
    for g,(blk,units) in spec['units'].items():
        a=idx(g);k=idx(g+'_ctrl');own_colour=OWN_COLOUR.get(g)
        own=np.flatnonzero(win==spec['colors'].index(own_colour)) if own_colour else np.arange(C)
        eff=(DM[:,k]-DM[:,a])[own];d=rng2.integers(0,len(eff),size=(spec['bootstrap'],len(eff))) if len(eff) else None
        has=bool(len(eff))
        report[g]=dict(block=blk,units=len(units),own_colour=own_colour,n_own=int(len(own)),
            kl_arm_med=float(np.median(KL[:,a])),kl_ctrl_med=float(np.median(KL[:,k])),wc_arm=float(WC[:,a].mean()),wc_ctrl=float(WC[:,k].mean()),
            dm_arm_med_own=float(np.median(DM[own,a])) if has else None,dm_ctrl_med_own=float(np.median(DM[own,k])) if has else None,
            control_minus_arm_dm_med_own=float(np.median(eff)) if has else None,
            control_minus_arm_dm_ci_own=np.quantile(np.median(eff[d],axis=1),[.025,.975]).tolist() if has else None,
            control_minus_arm_dm_med_all=float(np.median(DM[:,k]-DM[:,a])),archive_exact=tech.get('group_archive_exact',{}).get(g),archive_eligible=tech.get('group_archive_eligible',{}).get(g))
    base_info=dict(top_ids={str(int(k)):int(v) for k,v in zip(*np.unique(TOP[:,0],return_counts=True))},
        category={str(k):float((CAT[:,0]==k).mean()) for k in (0,1,2,3)},winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),cases=C,objects=F)
    conclusion=dict(schema='unaided-colour-layer-sparsity.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        layer_table=J(table),joint=J(joint),groups=J(report),subgroups=J(subgroups),
        mass_profile=[[round(float(np.median(MASS[:,b,li])),4) for li in range(len(LEVELS))] for b in range(LAYERS)],mass_levels=list(LEVELS),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False)
    profile=['# 逐层剖面（固定 12×64，答前位置）','','|层|mlp0 KL中位 [95%区间]|mlp0 胜出色改变率|mlp0 ΔM中位|attn0 KL中位|k78 KL中位|r78 KL中位|k25|k5|k2|k1|最强−随机 差 [区间]|','|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in table:
        profile.append(f"|B{r['layer']}|{r['mlp0']['kl_med']:.3f} [{r['mlp0']['kl_lo']:.3f}, {r['mlp0']['kl_hi']:.3f}]|{r['mlp0']['wc']:.3f}|{r['mlp0']['dm_med']:.2f}|{r['attn0']['kl_med']:.3f}|{r['k78']['kl_med']:.3f}|{r['r78']['kl_med']:.3f}|{r['k25']['kl_med']:.3f}|{r['k5']['kl_med']:.3f}|{r['k2']['kl_med']:.3f}|{r['k1']['kl_med']:.3f}|{r['specificity']['diff_med']:.3f} [{r['specificity']['lo']:.3f}, {r['specificity']['hi']:.3f}]|")
    (out/'layer-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names);C=60
    qs=lines(FIXED/'questions.jsonl')[:C]
    assert len({q['family_id'] for q in qs})==C//2
    got={}
    for scenario in ('sparse','distributed','nonnecessary'):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.zeros((A,C),np.int64)
        for a,nm in enumerate(names):
            tag,_,layer=nm.partition('@');b=int(layer) if layer else -1
            if tag=='mlp0':
                late=b>=32
                level=({'sparse':1.,'distributed':1.,'nonnecessary':.3}[scenario] if late else .1)
                KL[a]=np.where(np.arange(C)%3==0,level/2,level)
                if late and scenario!='nonnecessary':
                    even=np.arange(C)%2==0;TOPS[a,even]=1;scores[a,even,1]=12
            else:
                KL[a]=dict(k78=.6 if scenario=='distributed' else .05,r78=.5,attn0=.3,joint78=.6,jointrand78=1.5,joint25=.1).get(tag,.2 if tag in LEVELS else 0.)
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),mass=np.zeros((C,LAYERS,len(LEVELS)),np.float32),case_ids=np.array([q['case_id'] for q in qs]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        got[scenario]=analyse(folder,spec,qs)['verdict']['verdict']
    expected=dict(sparse='稀疏',distributed='层内分布式',nonnecessary='答前非必要')
    assert got==expected,(got,expected)
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got),ensure_ascii=False),flush=True)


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
        keep('scan-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('layer-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','layer-profile.md','scan-raw.npz','case_results.jsonl'):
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
        groups=sorted(conclusion['groups']),layer_profile_lines=len((REH/'layer-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='稀疏性扫描技术试跑')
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
