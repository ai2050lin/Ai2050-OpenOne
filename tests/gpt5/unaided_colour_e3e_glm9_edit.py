"""Step E3-E: directional colour rewrite at the GLM4-9B early-layer write window (L5 controllability test).

Injects k*(E_rival-E_expected) into the noun-span residual after layer-0 MLP writes, per object;
checks directional flip of the first token against random-pair-direction and random-position controls.
"""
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
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,GpuLease,assert_closed,bounded_engine,
    read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine

RESULT=REPO/'tests/gpt5/result'
E3W_OUT=RESULT/'unaided_colour_e3w_glm9_write_v1'
GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
OUT=RESULT/'unaided_colour_e3e_glm9_edit_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3e_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3e_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_e3e_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-e3e-glm9-edit.v1'
RUN='unaided-colour-e3e-glm9-edit-v1'
BATCH=12
WIDTH=28
LAYERS=40
SMOKE_PACKETS=(0,19,20,33)
CAP=5400
SEED=2026120705
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
THRESHOLDS=dict(sham=.02,zero_kl=.01,drop_d=.20,alpha=.05,flip=.50,kl_med=5.0,baseline_rate=.50)
MATERIAL_TAG='unaided-colour-e3e.material.v1'
RULE=dict(
 question='(E3-E/Q1) 在 E3-W 确认的早层写入窗（层 0 MLP 写入后、物名 span 残差）注入 k·(E_rival−E_expected)，模型首 token 颜色是否从 expected 定向翻转为 rival？(Q2) 翻转是否方向特异（随机色对不翻转）与位置特异（随机位置不翻转）？(Q3) 剂量是否单调（k=0.5/1/2）？——写入端可操控性（L5）检验；系数层边的方向级轻量检验。',
 material='复用 E3-W 同一 GLM 重分词 390 题（逐字节一致，冻结时新鲜重生成比对）。色方向 Δ=E_rival−E_expected：E 为 GLM 词表该色单 token 的 embed_tokens 行（每色取最小 token id，decode strip 后等于色名），各自 L2 归一化后取差。rival=基线十一色组分第二高分色（D15 口径，逐物体）。随机方向对照=expected 之外按 case_id 哈希确定性选一色（种子与 METHOD 解耦，R-MET-47/51）。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='与 E3-W 相同：整宽并行臂流、批 12、宽 28。两阶段：先整宽基线前向确定每行 win/rival 与 Δ；再 8 臂并行推进，注入点=层 0 的 MLP 写入完成之后（进入层 1 之前），在物名 span（或 rnd1 对照位置）残差上加 k·Δ。跨模型无逐值基线锚：技术门按 E3-R/W 口径。',
 arms='base；sham@0；steer-k05/k1/k2（物名位置，k∈{0.5,1,2}，方向 expected→rival）；steer-rnddir-k1（物名位置，随机色对方向，k=1）；steer-rndpos-k1（随机位置，expected→rival 方向，k=1）；zero-k1（物名位置加零向量，数值护栏须 ≈sham）。共 8 臂。',
 endpoints='行为终点（硬判据）：首 token 是否属于 rival 色词集（定向翻转）；全词表 KL(基线‖臂)；非色词首 token 率；十一色组分与实际首 token。行为地板 0.3333（D4）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：roundtrip 390/390；末批重复前向逐位相等；sham KL ≤0.02；zero-k1 与 base 首 token 一致率 =1 且 KL ≤0.01；可用性门基线色词率 ≥0.50。任一不过记 TECH-FAIL，不作科学判定。',
 main='主判据（定向翻转）：flip_k=mean[首token∈rival色集 ∧ 基线首token∈expected色集]（分母=基线答 expected 的行），按物体整群自助 2000 次；过门 = d≥0.20 且下界>0 且 p<0.05（期望符号正，R-MET-50）且 flip_k1≥0.50；零方差退化护栏（R-MET-49）。方向特异：Δdir=flip(k1)−flip(rnddir-k1) 配对自助；位置特异：Δpos=flip(k1)−flip(rndpos-k1)；两门 BH 5% + 方向门。剂量单调 flip_k05≤flip_k1≤flip_k2（报告级，反转须报告）。行为保持：steer 臂 KL 中位 ≤5.0 且非色词首 token 率 ≤基线+0.10，否则翻转降级「高扰动翻转」线索。MDE（D19/D23）null 分支必报。',
 verdict='1 技术门未过 → TECH-FAIL。2 基线色词率 <0.50 → BASELINE-WEAK。3 flip_k1 不过 → NOT-STEERABLE（「早层单方向注入不足以定向改写物→色输出」入排除集，附 MDE）。4 flip_k1 过但方向/位置特异均不过 → NOT-DIRECTION-SPECIFIC（线索）。5 flip_k1 过 + ≥1 特异门过：flip≥0.50 且剂量不反转 → STEERABLE（L5 控得住成立，系数层方向级承载成立）；否则 PARTIAL-STEERABLE。判决后不调阈值（修订须预注册追加 §10）。',
 power='基线答 expected 的行预计 ~330；配对 d=0.20 功效 >0.99；MDE 随协议报告。预算 GPU 5400 s；8 臂 ≈ E3-W 成本 0.3×。',
 scope='单模型单快照、已开放材料、单层单点注入、首 token 判据（续写不在本轮）。NOT-STEERABLE 只否定「单方向早层注入」这一最简形态；方向取词嵌入差是「最简方向」，失败不代表颜色方向不存在，只代表该方向不在该注入点承载。')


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


def glm_choices():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    vocab=tok.get_vocab()
    out=[]
    for c in COLORS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==c)
        assert ids,f'no single-token id for colour {c}'
        out.append(ids)
    return out


def prepare_material():
    """Use the E3-W tokenized material as canonical; verify a fresh regeneration is byte-identical."""
    import unaided_colour_e3w_glm9_write as e3w
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(E3W_OUT/'questions.jsonl',OUT/'questions.jsonl')
    rows=e3w.build_material(OUT/'questions.jsonl.check')
    canon=lines(OUT/'questions.jsonl')
    assert rows==canon,'fresh regeneration differs from the canonical E3-W material'
    (OUT/'questions.jsonl.check').unlink()
    return canon


def packets(qs):
    out=[]
    for split in ('train','validation','test'):
        rows=[q for q in qs if q['split']==split]
        assert rows
        out+=[dict(split=split,rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]
    return out


def arm_names(spec):
    return ['base','sham@0','steer-k05','steer-k1','steer-k2','steer-rnddir-k1','steer-rndpos-k1','zero-k1']


def arm_specs():
    arms=[dict(name='base',kind='none',k=0.,tgt='none',rnd=False),
          dict(name='sham@0',kind='none',k=0.,tgt='none',rnd=False),
          dict(name='steer-k05',kind='steer',k=.5,tgt='noun',rnd=False),
          dict(name='steer-k1',kind='steer',k=1.,tgt='noun',rnd=False),
          dict(name='steer-k2',kind='steer',k=2.,tgt='noun',rnd=False),
          dict(name='steer-rnddir-k1',kind='steer',k=1.,tgt='noun',rnd=True),
          dict(name='steer-rndpos-k1',kind='steer',k=1.,tgt='rnd1',rnd=False),
          dict(name='zero-k1',kind='zero',k=1.,tgt='noun',rnd=False)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_e3w_glm9_write.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_glm9.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/conclusion.json',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_E3E_GLM9_EDIT_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['drop_d']
    pw=module.achieved_power(330,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='objects whose baseline first token is the expected colour (grouped bootstrap)',d=d,
        power=round(pw,3) if pw is not None else None,n_required=module.n_required(.10,.10),check=module.check_phase(.10,330,.10),
        mde_note='MDE reported before exclusion-set entry (D19/D23)')


def provisional_spec():
    return dict(arms=[a['name'] for a in arm_specs()],choices=glm_choices(),colors=COLORS,seed=SEED,bootstrap=BOOT,
                thresholds=THRESHOLDS,power=power(),
                material_source=dict(parent_run='run-ugo5k9uq',tokenization='glm4-9b-chat-hf bare encoding (canonical: E3-W questions.jsonl, byte-verified at freeze)',
                    direction='unit-normalized embed_tokens rows, per-colour min token id; rival = baseline second-highest colour',
                    model='GLM4-9B',model_snapshot=snapshot(GLMDL)))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','改写'),('q','定向'),('q','注入'),('q','操控'),('q','GLM'),('q','颜色方向')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    try:
        rec=Path(read(E3W_OUT/'run-location.json')['record'])
        parents['E3W '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3W local']=dict(sha256=file_sha(E3W_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def snapshot_files(folder):
    from shared.dist_protocol.natural_register_runner import PATTERNS
    return {p.name:file_sha(p) for pat in PATTERNS for p in Path(folder).glob(pat) if p.is_file()}


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(E3W_OUT/'protocol.json');acq=old['acquisition']
    qs=prepare_material();sha=file_sha(OUT/'questions.jsonl')
    assert len(qs)==390 and len({q['case_id'] for q in qs})==390
    assert all(len(q['input_ids'])<=WIDTH for q in qs)
    assert all(file_sha(GLMDL/n)==v for n,v in snapshot_files(GLMDL).items())
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：颜色方向定向改写——GLM4-9B 早层写入窗单方向注入（E3-E，L5 检验）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（STEERABLE）：早层单方向注入使 ≥50% 物体首 token 定向翻转为 rival，方向/位置特异且剂量单调 → 「物→色映射可被写入端单方向操控」（L5 控得住）；备择一：PARTIAL-STEERABLE（显著但 <50%）；备择二：NOT-DIRECTION-SPECIFIC（随机方向也翻转，扰动敏感）；备择三：NOT-STEERABLE（单方向不足，入排除集）；备择四：基线色词率 <0.50（BASELINE-WEAK）。',
        alternatives='翻转不显著；方向/位置特异不足；剂量反转；高扰动翻转（KL 超 5.0）；数值护栏失败。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-e3e-glm9-edit',revision='v1',case_count=390,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(GLMDL),tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=[0],readouts=['answer'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,width=WIDTH,arms=len(arm_names(spec)),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(GLMDL)==acq['model_snapshot'] and file_sha(GLMDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'] and st['sham_max_kl']<=THRESHOLDS['sham'],'smoke gate failed'
    assert st['zero_exact']==st['zero_total'] and st['zero_max_kl']<=THRESHOLDS['zero_kl'],'zero-vector numerical guard failed'
    assert st['seconds']*(390//BATCH+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'e3e-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_E3E_GLM9_EDIT_PREREG_v1 的预注册执行：在 E3-W 确认的早层写入窗（层 0 MLP 写入后、物名 span 残差）注入 k·(E_rival−E_expected) 定向向量（每物体 rival=基线第二高分色，单位归一化词嵌入差），检验首 token 颜色的定向翻转与方向/位置特异性（L5 控得住）。8 臂含 zero-k1 数值护栏与两路对照。材料与 E3-W 逐字节一致（冻结时新鲜重生成比对）。跨模型无逐值基线锚，技术门按 E3-R/W 口径改换。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span plus deterministic same-width random positions; seed decoupled from METHOD (R-MET-47/51)."""
    import unaided_colour_e3w_glm9_write as e3w
    e3w.MATERIAL_TAG=MATERIAL_TAG
    sp=e3w.make_spans(rows,width=width)
    return sp


def setup(model,rows):
    t=model.t;ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
                spans=make_spans(rows+[rows[-1]]*(BATCH-len(rows))))


def run_packet(model,packet,spec,choices,repeat,index,total,start,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    spans={k:t.as_tensor(v,device='cuda') for k,v in c['spans'].items()}
    E=model.decoder.embed_tokens.weight
    cids=spec['choices']
    # per-colour unit embedding rows (min token id per colour, decode-verified)
    import torch as th
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    col_row=[]
    for ids in cids:
        pick=min(ids,key=lambda i:(len(tok.decode([i]).strip()),i))
        assert tok.decode([pick]).strip().lower() in COLORS,pick
        col_row.append(pick)
    rows_t=th.tensor(col_row,device='cuda')
    Ecol=E[rows_t].float();Ecol=Ecol/Ecol.norm(dim=-1,keepdim=True)
    # phase 1: baseline forward to determine win/rival and directions
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    xb=c['x'].cuda();ang=c['ang'];mask=c['mask']
    for b in range(LAYERS):
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask).reshape_as(xb)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            xb=p+layer.mlp.down_proj(a)
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} base ({packet["split"]}, {n} rows)',index*2*LAYERS+b+1,total*2*LAYERS,start,model)
    base=model.logits(xb[:n,-1])
    bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    pooled=logits_info(base,choices)
    Sb=pooled.cpu().numpy()[0]
    win=int(Sb.argmax());tmp=Sb.copy();tmp[win]=-np.inf;rival=int(tmp.argmax())
    top_in_expected=np.isin(top[:n].cpu().numpy(),cids[win])
    Mb=float(Sb[win]-Sb[rival])
    # per-row direction vectors: expected -> rival (steer), expected -> random colour (rnddir)
    rng=np.random.default_rng(SEED)
    rnd_col=[]
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        placed=False
        for attempt in range(64):
            seed=int.from_bytes(hashlib.sha256(f'{MATERIAL_TAG}|{q["case_id"]}|rnddir|{attempt}'.encode()).digest()[:8],'little')
            rndc=int(np.random.default_rng(seed).integers(0,len(COLORS)))
            if rndc!=win and rndc!=rival:
                rnd_col.append(rndc);placed=True;break
        assert placed,f'no random colour for {q["case_id"]}'
    assert len(rnd_col)==BATCH
    rnd_col=np.array(rnd_col)
    delta=(Ecol[rival]-Ecol[win])[None,None,:]                       # (1,1,H) unit-normalized colour difference
    delta_rnd=(th.tensor([Ecol[int(c)].tolist() for c in rnd_col],device='cuda')-Ecol[win]).float()[:,None,:] if False else (Ecol[th.tensor(rnd_col,device='cuda')]-Ecol[win])[:,None,:]
    arm_list=arm_specs();names=[a['name'] for a in arm_list]
    states=[c['x'].cuda() for _ in arm_list]
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arm_list):
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                p=x+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                y=p+layer.mlp.down_proj(a)
                if arm['kind']=='steer' and b==0:
                    dv=(delta_rnd if arm['rnd'] else delta).to(y.dtype)
                    sp=spans[arm['tgt']]
                    y=y+arm['k']*dv*sp[:,:,None].to(y.dtype)
                elif arm['kind']=='zero' and b==0:
                    dv=delta.to(y.dtype)
                    sp=spans[arm['tgt']]
                    y=y+0.*dv*sp[:,:,None].to(y.dtype)
                states[ai]=y
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} arms ({packet["split"]}, {n} rows)',(index*2+1)*LAYERS+b+1,total*2*LAYERS,start,model)
    lg={}
    for arm,br in zip(arm_list,states):
        lg[arm['name']]=model.logits(br[:n,-1])
    assert set(names)==set(lg) and len(names)==len(lg)
    stack=[lg[nm] for nm in names]
    KL=[np.zeros(n,np.float32)];DT=[np.zeros(n,np.float32)]
    for lgi in stack[1:]:
        lf=lgi.float();lq=lf.log_softmax(-1)
        KL.append(((lp.exp()*(lp-lq)).sum(-1)).cpu().numpy())
        DT.append((lf.gather(1,top[:,None])[:,0]-bt).cpu().numpy())
    KL=np.stack(KL);DT=np.stack(DT)
    TOPS=np.stack([lgi.float().argmax(-1).cpu().numpy() for lgi in stack])
    SC=np.stack([logits_info(lgi,choices).cpu().numpy() for lgi in stack])  # (A,n,11)
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n))
    zero_ix=names.index('zero-k1')
    zero_exact=int(sum(int(TOPS[zero_ix,i])==int(top[i]) for i in range(n)))
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip),
        win=win,rival=rival,top_in_expected=int(top_in_expected.sum()),baseline_margin=Mb,
        zero_exact=zero_exact,zero_max_kl=float(KL[zero_ix].max()),
        sham_max_kl=float(KL[names.index('sham@0')].max()),sham_max_abs_dtop=float(np.abs(DT[names.index('sham@0')]).max()))
    if repeat:
        c2=setup(model,rows)
        c2['ang']=model.rope(c2['x'].cuda(),c2['position'])
        xb2=c2['x'].cuda()
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb2,c2['ang'])
                z=model.attention(layer,q,k,v,c2['mask']).reshape_as(xb2)
                p=xb2+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                xb2=p+layer.mlp.down_proj(a)
        again=model.logits(xb2[:n,-1])
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=SC.astype(np.float32),top=TOPS,kl=KL,dtop=DT,prob=lp.exp().gather(1,top[:,None])[:,0].cpu().numpy()[None,:])


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_glm9 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    choices=spec['choices']
    packs=packets(qs)
    if smoke or rehearsal:
        packs=[packs[i] for i in SMOKE_PACKETS]
    tech=[];coll={};names=None;start=monotonic()
    print(f'Loading BF16 GLM4-9B engine; {len(packs)} packets x 2 phases; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_packet(model,packet,spec,choices,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k not in ('names','case_ids')},ensure_ascii=False),flush=True)
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(x['roundtrip_exact'] for x in tech),roundtrip_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                zero_exact=sum(x['zero_exact'] for x in tech),zero_total=sum(x['n'] for x in tech),zero_max_kl=max(x['zero_max_kl'] for x in tech),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def bootstat(X,draws):
    """Object-grouped bootstrap of the mean with a two-sided p (R-MET-50)."""
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()),lo=float(X.mean()),hi=float(X.mean()),p=0. if X.mean()>0 else 1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def bh_pass(tests,alpha):
    items=sorted(tests.items(),key=lambda kv:kv[1]['p'])
    m=len(items)
    if m==0:
        return {}
    k=0
    for i,(nm,v) in enumerate(items,1):
        if v['p']<=alpha*i/m:
            k=i
    return {nm:(j<k) for j,(nm,v) in enumerate(items)}


def decide(res,tech_ok,th):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if res['base_rate']<th['baseline_rate']:
        return dict(verdict='BASELINE-WEAK（可用性门）',next_step='基线不可用；换更易题面后重测')
    if res['high_perturb']:
        return dict(verdict='HIGH-PERTURSION-FLIP（行为保持门）',next_step='KL 超限：翻转不能归因定向改写；换更低剂量或更强方向后重测')
    if not res['flip']['pass']:
        return dict(verdict='NOT-STEERABLE',
            next_step=f'「早层单方向注入不足以定向改写物→色输出（MDE flip≈{res["mde"]}）」入排除集；系数层信息高于单方向')
    if not (res['spec']['dir_bh'] or res['spec']['pos_bh']):
        return dict(verdict='NOT-DIRECTION-SPECIFIC（线索）',next_step='扰动敏感而非定向改写；换更强方向对比后重测')
    mono=res['dose_mono']
    core='STEERABLE' if (res['flip']['mean']>=th['flip'] and mono) else 'PARTIAL-STEERABLE'
    return dict(verdict=core,next_step='L5 控得住成立：物→色映射可被写入端单方向定向改写；E3-C 完整单元提名可选')


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');th=spec['thresholds']
    assert names==arm_names(spec) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    SC=raw['scores'].transpose(1,0,2);KL=raw['kl'].transpose(1,0).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
    PROB=raw['prob'].transpose(1,0)
    C,A=KL.shape
    assert SC.shape[:2]==(C,A)
    cids=np.empty(len(spec['choices']),dtype=object)
    for _j,_ids in enumerate(spec['choices']):
        cids[_j]=np.array(_ids,dtype=np.int64)
    # per-row win/rival were fixed by the run's baseline; recover them from stored per-packet info
    # (stored in technical.json per-packet: win, rival). Rebuild rowwise arrays.
    wins=[];rivals=[]
    for pkt in tech['per_packet']:
        wins+=[pkt['win']]*pkt['n'];rivals+=[pkt['rival']]*pkt['n']
    wins=np.array(wins);rivals=np.array(rivals)
    assert len(wins)==C
    allc=set(sum((list(x) for x in cids),[]))
    ar=np.arange(C)
    Mb=SC[ar,0,wins]-SC[ar,0,rivals]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'));kind={}
    for key in np.unique(TOP):
        if key in allc:
            kind[int(key)]=1;continue
        text=tok.decode([int(key)]).strip()
        kind[int(key)]=2 if text and all(unicodedata.category(ch)[0]=='P' for ch in text) else 3
    CAT=np.array([[0 if TOP[i,a]==TOP[i,0] else kind[int(TOP[i,a])] for a in range(A)] for i in range(C)],np.int8)
    base_exp=np.array([TOP[i,0] in cids[wins[i]] for i in range(C)])
    fam=np.array([q['family_id'] for q in qs]);members=[np.flatnonzero(fam==f) for f in sorted(set(fam))]
    assert all(len(m)==2 for m in members),'each object must contribute exactly two frames'
    rng=np.random.default_rng(spec['seed']);pair=np.array(members);F=len(members)
    draws=pair[rng.integers(0,F,size=(spec['bootstrap'],F))].reshape(spec['bootstrap'],-1)
    idx=lambda nm:names.index(nm)
    ix_exp=np.flatnonzero(base_exp)
    assert len(ix_exp)>0,'no baseline-expected rows'
    # object-level bootstrap restricted to expected-answer rows: value per object = mean flip over its expected frames
    obj_exp=[np.intersect1d(m,ix_exp) for m in members]
    valid=[k for k,r in enumerate(obj_exp) if len(r)>0]
    assert valid,'no object with expected-answer rows'
    def obj_vals(arm):
        return np.array([np.mean([1.0 if TOP[i,idx(arm)] in cids[rivals[i]] else 0.0 for i in obj_exp[k]]) for k in valid])
    rng2=np.random.default_rng(spec['seed'])
    odraws=rng2.integers(0,len(valid),size=(spec['bootstrap'],len(valid)))
    def oboot(vals):
        return bootstat(vals,odraws)
    v1=obj_vals('steer-k1');v05=obj_vals('steer-k05');v2=obj_vals('steer-k2')
    vdir=obj_vals('steer-rnddir-k1');vpos=obj_vals('steer-rndpos-k1')
    flip=oboot(v1)
    ddir=oboot(v1-vdir);dpos=oboot(v1-vpos)
    th_dir=bool((not ddir['degenerate'] and ddir['d'] is not None and ddir['d']>=th['drop_d'] and ddir['lo']>0 and ddir['p']<th['alpha']) or (ddir['degenerate'] and ddir['mean']>0))
    th_pos=bool((not dpos['degenerate'] and dpos['d'] is not None and dpos['d']>=th['drop_d'] and dpos['lo']>0 and dpos['p']<th['alpha']) or (dpos['degenerate'] and dpos['mean']>0))
    bh=bh_pass(dict(dir=ddir,pos=dpos),th['alpha'])
    import math
    mde=round((1.959964+0.841621)/math.sqrt(len(valid)),3)
    kl_med=float(np.median(KL[:,idx('steer-k1')]))
    noncol_base=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[:,0]]))
    noncol_steer=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[:,idx('steer-k1')]]))
    flip['pass']=bool((not flip['degenerate'] and flip['d'] is not None and flip['d']>=th['drop_d'] and flip['lo']>0 and flip['p']<th['alpha'])
        or (flip['degenerate'] and flip['mean']>0))
    dose_mono=bool(float(v05.mean())<=float(v1.mean())<=float(v2.mean()))
    res=dict(flip=flip,spec=dict(dir=ddir,pos=dpos,dir_bh=bool(bh.get('dir',False) and th_dir),pos_bh=bool(bh.get('pos',False) and th_pos)),
        dose_mono=dose_mono,base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]])),mde=mde,
        high_perturb=bool(kl_med>th['kl_med'] or noncol_steer>noncol_base+0.10),
        kl_med=kl_med,noncol_base=noncol_base,noncol_steer=noncol_steer)
    tech_ok=(tech['roundtrip_exact']==tech['roundtrip_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham']
        and tech['zero_exact']==tech['zero_total'] and tech['zero_max_kl']<=th['zero_kl'])
    verdict=decide(res,tech_ok,th)
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=res['base_rate'],expected_rows=int(len(ix_exp)),noncolour_rate=noncol_base,
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    flip_rates=dict(k05=float(v05.mean()),k1=float(v1.mean()),k2=float(v2.mean()),rnddir=float(vdir.mean()),rndpos=float(vpos.mean()))
    kl_arms={nm:dict(median=float(np.median(KL[:,idx(nm)])),p90=float(np.quantile(KL[:,idx(nm)],.9))) for nm in names if idx(nm)}
    frames=np.array([q['frame'] for q in qs])
    byf={}
    for f in (0,1):
        ks=[pos for pos,k in enumerate(valid) if frames[int(obj_exp[k][0])]==f]
        byf[str(f)]=dict(flip=(float(v1[np.array(ks)].mean()) if ks else None),n=len(ks))
    sub=dict(by_frame=byf)
    conclusion=dict(schema='unaided-colour-e3e-glm9-edit.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        flip=J(flip),flip_rates=J(flip_rates),specificity=J(res['spec']),dose_mono=dose_mono,
        kl_arms=J(kl_arms),noncol=dict(base=noncol_base,steer=noncol_steer),high_perturb=res['high_perturb'],
        mde=mde,subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-47/51 anchors only seed-invariants; zero-k1 numerical guard; cross-model run has no per-value baseline anchor (gates swapped per prereg).')
    profile=['# E3-E GLM4-9B 定向改写剖面（早层写入窗单方向注入，OLD 390 题）','',f"基线答 expected 行数：{len(ix_exp)} / {C}",'',
        f"flip 率：k05={flip_rates['k05']:.3f} k1={flip_rates['k1']:.3f} k2={flip_rates['k2']:.3f} rnddir={flip_rates['rnddir']:.3f} rndpos={flip_rates['rndpos']:.3f}",
        f"flip_k1={flip['mean']:.3f} [{flip['lo']:.3f}, {flip['hi']:.3f}] d={flip['d']} p={flip['p']:.4f} pass={flip['pass']}",
        f"Δdir={ddir['mean']:.3f} (BH={res['spec']['dir_bh']})  Δpos={dpos['mean']:.3f} (BH={res['spec']['pos_bh']})",
        f"KL(k1) 中位={kl_med:.3f}；非色词率 基线={noncol_base:.3f} → steer={noncol_steer:.3f}",
        f"剂量单调={dose_mono}；MDE flip≈{mde}",'',f"判决：{verdict['verdict']}",'']
    (out/'e3e-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                win=int(wins[i]),rival=int(rivals[i]),
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in SC[i,0]]),
                arms={nm:[round(float(KL[i,a]),4),int(TOP[i,a]),int(TOP[i,a] in cids[rivals[i]])] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==8 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    assert specs['zero-k1']['kind']=='zero' and specs['steer-k1']['k']==1. and specs['steer-rnddir-k1']['rnd']
    ch=spec['choices'];assert len(ch)==11 and all(ids for ids in ch)
    assert len({i for ids in ch for i in ids})==sum(len(ids) for ids in ch),'colour token sets must be disjoint'
    qs=prepare_material()
    assert len(qs)==390 and max(len(q['input_ids']) for q in qs)<=WIDTH
    sp=make_spans(qs[:12])
    for i,q in enumerate(qs[:12]):
        off=WIDTH-len(q['input_ids']);cols=[off+s for s in q['span']];w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i])
        assert len(n1)==w and not (set(n1.tolist())&set(cols))
    # synthetic decision scenarios
    C=60
    syn=qs[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.full((A,C),spec['choices'][0][0],np.int64)
        # packet-level win/rival: rows 0..C//2-1 -> colour 0 vs 1, rows C//2.. -> colour 1 vs 0
        win=np.concatenate([np.zeros(C//2,dtype=int),np.ones(C-C//2,dtype=int)]);rival=1-win
        tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,
            zero_exact=390,zero_total=390,zero_max_kl=0.,seconds=0.,
            per_packet=[dict(win=0,rival=1,n=C//2,roundtrip_exact=C//2),dict(win=1,rival=0,n=C-C//2,roundtrip_exact=C-C//2)])
        top=TOPS[0].copy()
        if scenario!='degenerate':
            p_flip=dict(stoppable=.8,partial=.3,nonspec=.8,flat=0.0)[scenario]
            for a_nm,p in (('steer-k05',p_flip*.6),('steer-k1',p_flip),('steer-k2',p_flip),('steer-rnddir-k1',0.0 if scenario!='nonspec' else .8),('steer-rndpos-k1',.0)):
                a=names.index(a_nm)
                for i in range(C):
                    if np.random.default_rng(11+i).random()<p:
                        TOPS[a,i]=spec['choices'][int(rival[i])][0]
            if scenario=='flat':
                a=names.index('steer-k1')
                for i in range(C):
                    TOPS[a,i]=int(top[i])  # identical to baseline top: no flip
            if scenario=='nonspec':
                a=names.index('steer-rndpos-k1')
                for i in range(C):
                    if np.random.default_rng(23+i).random()<.8:
                        TOPS[a,i]=spec['choices'][int(rival[i])][0]
        else:
            a=names.index('steer-k1')
            for i in range(C):
                TOPS[a,i]=spec['choices'][int(rival[i])][0]
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('stoppable','partial','nonspec','flat','degenerate')}
    assert got['stoppable']=='STEERABLE',got
    assert got['partial']=='PARTIAL-STEERABLE',got
    assert got['nonspec']=='NOT-DIRECTION-SPECIFIC（线索）',got
    assert got['flat']=='NOT-STEERABLE',got
    # degenerate: constant flip=1
    folder=SYNTHETIC/'deg2';folder.mkdir(parents=True,exist_ok=True)
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
    TOPS=np.full((A,C),spec['choices'][0][0],np.int64)
    for i in range(C):
        TOPS[names.index('steer-k1'),i]=spec['choices'][1][0]
    tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,
        zero_exact=390,zero_total=390,zero_max_kl=0.,seconds=0.,
        per_packet=[dict(win=0,rival=1,n=C//2,roundtrip_exact=C//2),dict(win=1,rival=0,n=C-C//2,roundtrip_exact=C-C//2)])
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=TOPS,
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    c2=analyse(folder,spec,syn)
    assert c2['flip']['degenerate'] and c2['flip']['mean']==1.0,c2['flip']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,width=WIDTH),ensure_ascii=False),flush=True)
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
        keep('scan-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('e3e-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','arm-names.json','e3e-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, the full injection path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','e3e-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(OUT/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'e3e-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='E3-E GLM4-9B 定向改写技术试跑')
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
