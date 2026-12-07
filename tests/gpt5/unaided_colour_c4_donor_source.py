"""Step C4: donor tracing for the layer-0 attention write - source masking (self vs context) plus a full 40-head single-head cut census at layer 0 on the noun-span rows."""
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
C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'
OUT=RESULT/'unaided_colour_c4_donor_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c4_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c4_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c4_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c4-donor.v1'
RUN='unaided-colour-c4-donor-v1'
BATCH=12
WIDTH=64
LAYERS=40
NH=40
C3_ATT0=1.561
BATCH_NO=12
CAP=5400
SEED=2026120702
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,drop_d=.20,spec_d=.20,alpha=.05,recall=.50,emb_full=.75,emb_part=.25)
MATERIAL_TAG='unaided-colour-c2-write-path.material.v1'
RULE=dict(
 question='(Q1) 层 0 注意力写入（C3 单层跌 1.561、恢复召回 0.83）的原料从哪来：物名→自己（self 掩码）vs 物名→上下文（nonself 掩码）？(Q2) 层 0 哪些头显著承载（40 头单切普查）？(Q3) 掩码效应是否物名特异？',
 material='复用 C1/C2/C3 同一 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用题目文件、分块与行序；随机对照位置集沿用共享 MATERIAL_TAG（与 C2/C3 逐位相同）。提示不含任何色词。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末批另做一次同布局重复前向并要求全词表逐位相等。源掩码=只作用层 0，query 行为目标位置（物名 span 或 rnd1），把该行允许的 key 列限制为自身 span（self）或禁止自身 span（nonself），其余 query 行不受影响；att0-none=层 0 物名位置注意力 o_proj 输出置零（C3 att-cut1@0 同口径参照）；单头切断=层 0 头 h 的 z 切片在物名 query 行置零后过 o_proj。',
 arms='base；sham@0；att0-self / att0-nonself / att0-self-rnd1 / att0-nonself-rnd1（源掩码 4 臂）；att0-none（参照 1 臂）；att0-h{0..39}（层 0 单头切断 40 臂）。共 47 臂。MLP 通道与 B1+ 层不在本轮（C3 已覆盖）。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分 M（基线定胜出/竞争色，D15）；实际首 token 及类别；胜出色改变。机制剖面（存档不作硬门）：层 0 base 臂物名行逐头 o_proj 输入切片范数（40 维）+ B34 G⁺/G⁵ 与前 8 头范数。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：390/390 基线与归档逐值相等；末包重复前向逐位相等；sham 的 KL ≤0.02；依赖文件 sha 冻结后不变。臂族接线自检：|att0-self−att0-none| 与 |att0-h0−base| 的 logits 最大差均 >0。任一不过记 TECH-FAIL，不作科学判定。',
 main='D_self/D_nonself/D_none=Mb−M(臂)，整群自助 2000；过门=d≥0.20 且下界>0 且 p<0.05（R-MET-50）；零方差退化护栏（R-MET-49）。掩码可加性 A_mask=D_self+D_nonself−D_none（lo>0→MASK-SUB，hi<0→MASK-SUPER，否则 MASK-ADD）。头级：drop_h=Bb−M(att0-h{h})，BH 5%（族=40）+方向门（d≥0.20）；显著头≤8→HEADS:{列表}，≥10→HEADS-SPREAD。掩码特异性：D_self−D_self-rnd1 与 D_nonself−D_nonself-rnd1 各自 bootstat，BH 2 族+方向门。参照锚：D_none 均值与 C3 att-cut1@0（1.561）差 >0.5 → CROSS-ROUND-DRIFT 警示（报告级，非硬门）。D_none 不过 → NO-LAYER0-ATT-SIGNAL。',
 verdict='1 技术门未过→TECH-FAIL。2 D_none 不过→NO-LAYER0-ATT-SIGNAL（排除集条款）。3 否则 verdict={SELF-WRITE|CONTEXT-WRITE|MIXED-DONOR} {HEADS:{…}|HEADS-SPREAD|HEAD-UNRESOLVED} {MASK-SUB|MASK-ADD|MASK-SUPER} {COLOUR-SPECIFIC|NOT-COLOUR-SPECIFIC}。SELF-WRITE→排除「层 0 原料来自上下文汇聚」；CONTEXT-WRITE→反向排除；均不成立记 NULL。判决后不调阈值（修订须预注册追加 §10）。',
 power='195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；MDE 随协议报告（D23）。预算 GPU 5400 s；47 臂 ≈1.24×C3 每包成本；排练+smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='源掩码只作用层 0 的物名/rnd1 query 行，不改 MLP 与 B1+ 层；单头切断只作用层 0 物名 query 行。SELF-WRITE 不等于「映射在权重里」的充分证明（MLP 仍需配合）；头间交互使单头跌幅低估联合贡献（C3 超可加教训），HEAD-UNRESOLVED 不入排除集。跨运行锚只锚种子不变量（R-MET-51）；D_none 复现 C3 数值是跨轮锚（报告级）。')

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
    names+=['att0-self','att0-nonself','att0-self-rnd1','att0-nonself-rnd1','att0-none']
    names+=[f'att0-h{h}' for h in range(NH)]
    names+=['sham@0']
    return names


def arm_specs():
    arms=[dict(name='base',mode='none',chan='none',layers=[],tgt='none',kind='',head=None)]
    for nm,kind,tgt in (('att0-self','self','noun'),('att0-nonself','nonself','noun'),
                        ('att0-self-rnd1','self','rnd1'),('att0-nonself-rnd1','nonself','rnd1')):
        arms.append(dict(name=nm,mode='mask',chan='att',layers=[0],tgt=tgt,kind=kind,head=None))
    arms.append(dict(name='att0-none',mode='cut',chan='att',layers=[0],tgt='noun',kind='',head=None))
    for h in range(NH):
        arms.append(dict(name=f'att0-h{h}',mode='headcut',chan='att',layers=[0],tgt='noun',kind='',head=h))
    arms+=[dict(name='sham@0',mode='none',chan='none',layers=[],tgt='none',kind='',head=None)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_c1_noun_path_localize.py','tests/gpt5/unaided_colour_b5_headline_confirm.py','tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/unaided_colour_c3_write_layers.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/head-nomination.json','tests/gpt5/result/unaided_colour_b5_confirm_v3/protocol.json',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/conclusion.json',
           'tests/gpt5/result/unaided_colour_c1_noun_path_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c3_write_layers_v1/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C3_WRITE_LAYERS_PREREG_v1.md','research/gpt5/docs/COLOUR_C4_DONOR_PREREG_v1.md']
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
    return dict(units=groups(),arms=[a['name'] for a in arm_specs()],layers=[0],nh=NH,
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
    plan=old|dict(title='无档案物名问色：层 0 注意力供体溯源——源掩码 self/nonself + 40 头单切普查（C4）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（自聚合）：SELF-WRITE——att0 让物名读自己的嵌入交给 MLP，att0-self 跌幅显著、att0-nonself 不显著；备择一（上下文）：CONTEXT-WRITE——att0-nonself 显著、att0-self 不显著；备择二：MIXED-DONOR（两者均显著）；备择三：头级弥散（≥10 头显著）；备择四：D_none 亦不显著（NO-LAYER0-ATT-SIGNAL，须修 C3 读法）。',
        alternatives='cutall 跌幅不显著（窗口读法错误或效应经交互路径）；单层跌幅与随机位置对照无异（一般计算维持）；emb-rnd1 对照显著跌幅（钉死程序本身破坏行为，PIN-NOT-SPECIFIC）；或干预路径数值噪声超过 sham 门。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c4-donor',revision='v1',case_count=390,exposure=RULE['material']),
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
    assert fam['mask']>0 and fam['head']>0,'arm-family wiring gate failed: mask/headcut must change the forward'
    assert st['seconds']*(390//BATCH_NO+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'c4-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C4_DONOR_PREREG_v1 的预注册执行：拆解 C3 证实的层 0 注意力写入者——源掩码臂（物名 query 行只看自己/禁止自己，+rnd1 对照）分解原料来源（self vs 上下文），40 个单头切断臂普查层 0 头级承载（BH 40 族），att0-none 作跨轮参照（须复现 C3 att-cut1@0 ≈1.561）。行为终点作硬判据，层 0 逐头贡献范数只作描述性存档。材料为 C1 同一已开放 OLD 390 题逐位复用。中心无同口径运行（方法键与关键词查重）。',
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
    head0=None
    # per-arm layer-0 source masks (only for mode='mask' arms)
    masks={}
    for arm in arm_list:
        if arm['mode']=='mask':
            sp=spans[arm['tgt']]
            base_m=mask[:,0]
            kallow=sp[:,None,:] if arm['kind']=='self' else (~sp)[:,None,:]
            m=t.where(sp[:,:,None],base_m&kallow,base_m)
            masks[arm['name']]=m[:,None]
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arm_list):
                m=arm['mode']
                cut_here=m=='cut' and b in arm['layers']
                arm_mask=masks.get(arm['name']) if b==0 else None
                sp=spans[arm['tgt']] if (cut_here or m=='headcut') else None
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,masks[arm['name']] if b==0 and arm['mode']=='mask' else mask).reshape_as(x)
                if m=='headcut' and b==0:
                    keep=t.ones(NH,1,device='cuda',dtype=z.dtype);keep[arm['head']]=0
                    z2=(z.view(z.shape[0],z.shape[1],NH,128)*keep).view_as(z)
                    z=t.where(sp[:,:,None],z2,z)
                att=layer.self_attn.o_proj(z)
                if cut_here and arm['chan']=='att':
                    att=att.masked_fill(sp[:,:,None],0.)
                p=x+att
                h=layer.post_attention_layernorm(p)
                a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                if cut_here and arm['chan']=='mlp':
                    a=a.masked_fill(sp[:,:,None],0.)
                x=p+layer.mlp.down_proj(a)
                states[ai]=x
                nm=arm['name']
                if b==34:
                    mechs[nm][:,:len(U)]=a[:n,-1,U].float().cpu().numpy().astype(np.float16)
                if b in head_cols:
                    o,hid=head_cols[b]
                    mechs[nm][:,o:o+128*len(hid)]=z[:n,-1].view(n,40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
                if b==0 and nm=='base':
                    zn=z[:n].view(n,z.shape[1],NH,128).norm(dim=-1).float().cpu().numpy().astype(np.float32)
                    spn=spans['noun'][:n].float().cpu().numpy()[:,:,None]
                    cnt=np.maximum(spn.sum(1),1)
                    head0_noun=(zn*spn).sum(1)/cnt
                    head0=zn[:,-1]
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    assert head0 is not None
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
        family_max_abs=dict(mask=float((lg['att0-self'].float()-lg['att0-none'].float()).abs().max()),
                            head=float((lg['att0-h0'].float()-bf).abs().max())))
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
        mechs={nm:mechs[nm] for nm in names},head0=head0,head0_noun=head0_noun)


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
    tech=[];coll={};mech={};head0=[];hn0=[];names=None;start=monotonic()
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
                head0.append(out['head0']);hn0.append(out['head0_noun'])
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech,
                family_max_abs={k:max(x['family_max_abs'][k] for x in tech) for k in ('mask','head')})
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
                np.savez_compressed(dest/'head0-raw.npz',head0=np.concatenate(head0,0),head0_noun=np.concatenate(hn0,0))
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
    if not res['all']['none']['pass']:
        return dict(verdict='NO-LAYER0-ATT-SIGNAL',
            next_step=f'「层 0 注意力不承载物名位置写入（MDE d≈{res["mde_d"]}）」——C3 att-cut1@0 读法须修，att0 跌幅或属路径噪声')
    sp_=res['all']['self']['pass'];np_=res['all']['nonself']['pass']
    if sp_ and not np_:
        dw='SELF-WRITE';nxt='排除「层 0 颜色原料来自上下文汇聚」；写入端收口，转 C1/B28–B32 读取端精细分解或 E3 移植'
    elif np_ and not sp_:
        dw='CONTEXT-WRITE';nxt='上下文 token 嵌入供原料；下一步按掩码残差定位供体位置类型'
    elif sp_ and np_:
        dw='MIXED-DONOR';nxt='原料混合；用掩码可加性分解两条通路的份额'
    else:
        dw='DONOR-UNRESOLVED';nxt='两个掩码单独均不显著但 none 显著——交互完全主导；头级与掩码联合臂留待预注册'
    hw=res['heads_note']
    add=res['add']
    aw='MASK-SUB' if add['lo']>0 else ('MASK-SUPER' if add['hi']<0 else 'MASK-ADD')
    sw='COLOUR-SPECIFIC' if res['spec_any'] else 'NOT-COLOUR-SPECIFIC'
    if dw in ('SELF-WRITE',):
        pass
    return dict(verdict=f'{dw} {hw} {aw} {sw}',next_step=nxt)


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
    # layer-0 donor decomposition
    def dd(nm):
        return Mb-Ma[:,idx(nm)]
    defs={}
    for k,nm in (('none','att0-none'),('self','att0-self'),('nonself','att0-nonself'),
                 ('self_r','att0-self-rnd1'),('nonself_r','att0-nonself-rnd1')):
        st=bootstat(dd(nm),draws)
        st['pass']=bool(dir_ok(st,th['drop_d']) and st['p']<th['alpha'])
        defs[k]=st
    add=bootstat(dd('att0-self')+dd('att0-nonself')-dd('att0-none'),draws)
    s1=bootstat(dd('att0-self')-dd('att0-self-rnd1'),draws)
    s2=bootstat(dd('att0-nonself')-dd('att0-nonself-rnd1'),draws)
    bhm=bh_pass({'self':s1,'nonself':s2},th['alpha'])
    for k,st in (('self',s1),('nonself',s2)):
        st['pass_bh']=bool(bhm.get(k,False) and dir_ok(st,th['spec_d']))
    spec_any=bool(s1['pass_bh'] or s2['pass_bh'])
    # head census (40 single-head cuts, BH over 40 + direction gate)
    sth={}
    for hh in range(NH):
        st=bootstat(dd(f'att0-h{hh}'),draws)
        st['pass_bh']=False
        sth[hh]=st
    bhh=bh_pass({f'h{hh}':sth[hh] for hh in range(NH)},th['alpha'])
    for hh in range(NH):
        sth[hh]['pass_bh']=bool(bhh.get(f'h{hh}',False) and dir_ok(sth[hh],th['drop_d']))
    sig_heads=[hh for hh in range(NH) if sth[hh]['pass_bh']]
    heads_note=f'HEADS:{{{",".join(map(str,sig_heads))}}}' if 0<len(sig_heads)<=8 else (f'HEADS-SPREAD(n={len(sig_heads)})' if len(sig_heads)>=10 else 'HEAD-UNRESOLVED')
    drift=bool(abs(float(defs['none']['mean'])-C3_ATT0)>0.5)
    import math
    mde_d=round((1.959964+0.841621)/math.sqrt(F),3)
    res=dict(all={k:J(v) for k,v in defs.items()},add=J(add),spec_mask=dict(self=J(s1),nonself=J(s2)),spec_any=spec_any,
        heads={str(hh):J(sth[hh]) for hh in range(NH)},sig_heads=sig_heads,heads_note=heads_note,
        cross_round_drift=drift,mde_d=mde_d,drop_mean_none=float(defs['none']['mean']))
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(res,tech_ok,th)
    # head table with descriptive layer-0 contribution norms
    hn=None
    if (work/'head0-raw.npz').exists():
        with np.load(work/'head0-raw.npz',allow_pickle=False) as z:
            hn=z['head0_noun'].astype(np.float32)
    matrix=[]
    for hh in range(NH):
        matrix.append(dict(head=hh,drop=float(sth[hh]['mean']),d=sth[hh]['d'],p=sth[hh]['p'],pass_bh=bool(sth[hh]['pass_bh']),
            contrib=float(hn[:,hh].mean()) if hn is not None else None))
    res=dict(all={k:J(v) for k,v in defs.items()},add=J(add),spec_mask=dict(self=J(s1),nonself=J(s2)),spec_any=spec_any,
        heads={str(hh):J(sth[hh]) for hh in range(NH)},sig_heads=sig_heads,heads_note=heads_note,
        cross_round_drift=drift,mde_d=mde_d,drop_mean_none=float(defs['none']['mean']),
        donor=dict(self=float(defs['self']['mean']),nonself=float(defs['nonself']['mean']),none=float(defs['none']['mean'])))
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
    dnone=dd('att0-none')
    sub=dict(by_frame={str(f):dict(mean=float(dnone[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={sp2:dict(mean=float(dnone[splits==sp2].mean()) if (splits==sp2).any() else None,n=int((splits==sp2).sum())) for sp2 in ('train','validation','test')},
        by_winner={c:dict(mean=float(dnone[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c4-donor.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        donor=res['all'],additivity=J(add),spec_mask=J(res['spec_mask']),spec_any=spec_any,
        heads=J(res['heads']),sig_heads=sig_heads,heads_note=heads_note,cross_round_drift=drift,mde_d=mde_d,
        head_table=J(matrix),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants; R-MTH-29 random-object controls; C3 att-cut1@0 as cross-round anchor (report-level).')
    profile=['# C4 层 0 供体溯源剖面（源掩码 + 40 头单切，OLD 390 题）','',
        '|头|单头跌幅|d|p|BH|层0物名行贡献范数|','','|---|---|---|---|---|---|']
    for r in matrix:
        profile.append(f"|{r['head']}|{r['drop']:.3f}|{r['d']}|{r['p']:.4f}|{r['pass_bh']}|{r['contrib']}|")
    profile+=['','掩码与全局统计：','',
        f"D_none={defs['none']['mean']:.3f} [{defs['none']['lo']:.3f}, {defs['none']['hi']:.3f}] d={defs['none']['d']} p={defs['none']['p']:.4f} pass={defs['none']['pass']}（C3 锚 {C3_ATT0}，drift={drift}）",
        f"D_self={defs['self']['mean']:.3f} d={defs['self']['d']} pass={defs['self']['pass']}；D_nonself={defs['nonself']['mean']:.3f} d={defs['nonself']['d']} pass={defs['nonself']['pass']}",
        f"rnd 对照：self_r {defs['self_r']['mean']:.3f} / nonself_r {defs['nonself_r']['mean']:.3f}",
        f"Δspec self d={s1['d']} BH={s1['pass_bh']}；Δspec nonself d={s2['d']} BH={s2['pass_bh']}",
        f"A_mask={add['mean']:.3f} [{add['lo']:.3f}, {add['hi']:.3f}] p={add['p']:.4f}",
        f"显著头 {heads_note}；MDE d={mde_d}",'',f"判决：{verdict['verdict']}",'']
    (out/'c4-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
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
    assert A==47 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    assert specs['att0-self']['mode']=='mask' and specs['att0-self']['kind']=='self' and specs['att0-self']['tgt']=='noun'
    assert specs['att0-nonself']['kind']=='nonself' and specs['att0-nonself']['tgt']=='noun'
    assert specs['att0-self-rnd1']['tgt']=='rnd1' and specs['att0-nonself-rnd1']['tgt']=='rnd1'
    assert specs['att0-none']['mode']=='cut' and specs['att0-none']['layers']==[0]
    for hh in range(NH):
        assert specs[f'att0-h{hh}']['mode']=='headcut' and specs[f'att0-h{hh}']['head']==hh
    assert specs['sham@0']['mode']=='none' and specs['base']['mode']=='none'
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        cols=[x for x in q['span']];w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        rngS=np.random.default_rng(7)
        def setdrop(nm,scale,noise=0.15):
            scores[names.index(nm),:,0]=10-scale*(1+noise*rngS.random(C))
        if scenario=='selfwrite':
            setdrop('att0-self',0.8,0.05);setdrop('att0-none',1.6,0.05)
            setdrop('att0-h3',1.2,0.05);setdrop('att0-h17',0.9,0.05)
        elif scenario=='contextwrite':
            setdrop('att0-nonself',1.5,0.05);setdrop('att0-none',1.6,0.05)
            setdrop('att0-h5',1.0,0.05)
        elif scenario=='spread':
            setdrop('att0-self',0.9,0.05);setdrop('att0-nonself',0.7,0.05);setdrop('att0-none',1.5,0.05)
            for hh in range(NH): setdrop(f'att0-h{hh}',0.15,0.05)
        elif scenario=='nosignal':
            pass
        else:
            a=names.index('att0-none');scores[a,:,0]=9.0
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        KL=np.zeros((A,C),np.float32)
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=np.zeros((A,C),np.int64),
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={x:build(x)['verdict']['verdict'] for x in ('selfwrite','contextwrite','spread','nosignal','degenerate')}
    assert got['selfwrite']=='SELF-WRITE HEADS:{3,17} MASK-SUPER COLOUR-SPECIFIC',got
    assert got['contextwrite'].startswith('CONTEXT-WRITE HEADS:{5} MASK-SUPER COLOUR-SPECIFIC'),got
    assert got['spread'].startswith('MIXED-DONOR HEADS-SPREAD(n=40) MASK-SUB COLOUR-SPECIFIC'),got
    assert got['nosignal']=='NO-LAYER0-ATT-SIGNAL',got
    c4=build('degenerate')
    assert c4['donor']['none']['degenerate'] and c4['donor']['none']['mean']==1.0 and c4['donor']['none']['pass'],c4['donor']['none']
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
        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('head0-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c4-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('head0-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','c4-profile.md','scan-raw.npz','mech-raw.npz','head0-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, the full intervention path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c4-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=3600,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(FIXED/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'c4-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C4 供体溯源技术试跑')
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
