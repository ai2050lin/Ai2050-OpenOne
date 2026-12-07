"""Step E3-R: cross-model port of the C1 readout-window localization (cut/restore noun-span attention) to GLM4-9B native BF16."""
import argparse
import hashlib
import importlib.util
import json
import os
from functools import lru_cache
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
C1_OUT=RESULT/'unaided_colour_c1_noun_path_v1'
GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
OUT=RESULT/'unaided_colour_e3r_glm9_readout_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3r_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3r_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_e3r_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-e3r-glm9-readout.v1'
RUN='unaided-colour-e3r-glm9-readout-v1'
BATCH=12
WIDTH=28
LAYERS=40
RND_POINTS=(5,10,15,20,25,30,35,40)
SHAM=(0,13,26,39)
CAP=5400
SEED=2026120703
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,spec_d=.20,recall=.80,alpha=.05,baseline_rate=.50)
MATERIAL_TAG='unaided-colour-e3r.material.v1'
RULE=dict(
 question='(E3-R/Q1) GLM4-9B 上答前位置的颜色读出是否依赖物名 span 注意力输入（累计切断崩塌）？(Q2) 崩塌是否物名特异？(Q3) 恢复哪几层召回绝大部分跌幅（S*）；S* 是否落在晚层（≥24），与 Qwen3-14B S*={B28,B29,B32} 的相对位置是否一致——读出边跨模型迁移吗？',
 material='复用已归档固定布局运行的同一批 390 道无档案物名问色题（195 物体 × 2 问法，CoDa），逐字节沿用题面文本（prompt/noun/expected/split/case_id/分块与行序）。分词按模型重做：GLM4-9B tokenizer 裸编码（无 chat 模板），物名 span 用字符锚（frame-0 "Object: "，frame-1 "named here: "）+ piece 覆盖重建，冻结时 390/390 验证。十一色 choices 用 GLM 词表扫描（strip 后等于色词的单 token）。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 28、与归档 C1 运行相同的分块与行序；前向为标准 pre-norm 层循环（GLM4：q/k/v 分离投影带 bias、GQA 16 组、部分旋转 0.5、合并 gate_up MLP）。分支路径：基线整宽前向逐层缓存 K/V，98 臂各自携带末位状态推进；末批另做一次同布局重复前向并要求全词表逐位相等。',
 arms='所有干预只作用于答前位置的注意力可见 mask（把目标 span 的列从可见集置 False），前缀位置的表示不变。臂：cut@L（L=1..40，层 0..L-1 物名 span 全切断，cut@40 即全切断）；res@l（l=0..39，全 40 层切断唯层 l 恢复）；rnd1/rnd2@L（L∈{5,10,15,20,25,30,35,40}，确定性伪随机同宽跨度，种子与 METHOD 解耦）；sham@0（无改动走完整分支路径，量化分支数值噪声）。共 98 臂。机制剖面本轮不采集（B34 单元/头提名是 Qwen 专属）。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分数的胜出色与竞争色由基线确定（D15），M=胜出色分数−竞争色分数，ΔM=M臂−M基线；实际首 token 及类别；十一色胜出色是否改变；首 token 色词率（行为地板 0.3333，D4）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门（跨模型基线锚不可用，改换）：tokenizer roundtrip 390/390（decode(input_ids)==题面文本）；末包重复前向逐位相等；全部 sham KL ≤0.02。可用性门：基线色词率 ≥0.50，低于判 BASELINE-WEAK（M 判据降级线索，不入排除集）。任一技术门不过记 TECH-FAIL，不作科学判定。',
 main='主判据 1（恢复定位）：D_M = mean_objects[M_base − M(cut@40)]，按物体整群自助 2000 次；过门 = 95% 下界 >0。主判据 2（物名特异性）：Δ_spec = D_M(noun) − mean(D_M(rnd1@40), D_M(rnd2@40))，机制假设 = 物名跌幅更大（R-MET-50）；过门 = d≥0.20、下界>0、双侧 p、BH 5%；退化护栏（R-MET-49）。主判据 3（S* 定位）：r_l=(M(res@l)−M(cut@40))/D_M，贪心累计 ≥0.80；LOCALIZED |S*|≤5 / MULTI-REGION / DISTRIBUTED-REDUNDANT。',
 verdict='1 技术门未过 → TECH-FAIL。2 基线色词率 <0.50 → BASELINE-WEAK（线索级）。3 D_M 不显著 → NO-RETRIEVAL-SIGNAL（读出边跨模型不成立，入排除集）。4 Δ_spec 不过 → NOT-NOUN-SPECIFIC（线索级）。5 NOUN-SPECIFIC × {LOCALIZED, MULTI-REGION, DISTRIBUTED-REDUNDANT}；LOCALIZED + NOUN-SPECIFIC + min(S*)≥24 → READOUT-EDGE-TRANSFERS（读出边升级 E3）；S* 在早/中层 → READOUT-EDGE-DIFFERENT（线索级，不入排除集）。判决后不调阈值。',
 power='配对 d 检验（195 物体，两问法整群）：d=0.20 时功效 0.875；MDE 在协议中报告（D23）。',
 scope='单模型单快照（GLM4-9B bf16）、已开放材料、只干预答前位置的注意力可见性；NO-RETRIEVAL-SIGNAL 只否定「经答前位置注意力的物名通路」在 GLM4-9B 上成立。LOCALIZED 判决只支持「GLM4-9B 读出窗局部化」，不主张两模型层位逐层对应（深度/宽度不同，只比较相对位置）。系数层边与机制剖面留待 E3-C。随机跨度种子与 METHOD 解耦（R-MET-51）；跨模型无逐值基线锚，技术门改换已在预注册声明。')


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


@lru_cache(maxsize=1)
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
    """Re-tokenize the fixed 390 questions for GLM4-9B; spans via char anchor + piece coverage."""
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'questions.jsonl').exists():
        return lines(OUT/'questions.jsonl')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(GLMDL),local_files_only=True,trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    keep=('source','id','noun','label','group','split','case_id','family_id','frame','prompt','expected','lexical')
    rows=[]
    for q in lines(FIXED/'questions.jsonl'):
        p=q['prompt'];ids=tok.encode(p,add_special_tokens=False)
        pieces=[tok.decode([t]) for t in ids]
        assert ''.join(pieces)==p,f'piece reconstruction mismatch for {q["case_id"]}'
        anchor='Object: ' if 'Object: ' in p else 'named here: '
        assert p.count(anchor)==1,f'anchor not unique for {q["case_id"]}'
        s=p.index(anchor)+len(anchor);e=s+len(q['noun'])
        pos=0;hit=[]
        for j,pc in enumerate(pieces):
            st,en=pos,pos+len(pc);pos=en
            if st<e and en>s:
                hit.append(j)
        noun_from_pieces=''.join(pc[max(0,s-st):len(pc)-max(0,en-e)]
            for j,pc in enumerate(pieces) for st,en in [(sum(len(x) for x in pieces[:j]),sum(len(x) for x in pieces[:j+1]))]
            if st<e and en>s)
        assert noun_from_pieces==q['noun'],f'span coverage mismatch for {q["case_id"]}: {noun_from_pieces!r}'
        rows.append({k:q[k] for k in keep}|dict(input_ids=ids,span=hit))
    assert len(rows)==390 and len({r['case_id'] for r in rows})==390
    assert max(len(r['input_ids']) for r in rows)<=WIDTH
    with (OUT/'questions.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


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
    names=['tests/gpt5/unaided_colour_c1_noun_path_localize.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_glm9.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py','tests/glm5/run_routine_test.py',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl',
           'tests/gpt5/result/unaided_colour_c1_noun_path_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_E3R_GLM9_READOUT_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['spec_d']
    pw=module.achieved_power(195,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='195 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,195,.10))


def provisional_spec():
    return dict(arms=[a['name'] for a in arm_specs()],rnd_points=list(RND_POINTS),sham=list(SHAM),
                choices=glm_choices(),colors=COLORS,seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
                material_source=dict(parent_run='run-a14e8pwn',parent_questions_sha256=file_sha(FIXED/'questions.jsonl'),
                    tokenization='glm4-9b-chat-hf bare encoding; noun span by char anchor + piece coverage',
                    model='GLM4-9B',model_snapshot=snapshot(GLMDL)))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','跨模型'),('q','切断'),('q','恢复'),('q','物名'),('q','GLM'),('q','读出')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    c1={}
    try:
        rec=Path(read(C1_OUT/'run-location.json')['record'])
        c1['C1 '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        c1['C1 local']=dict(sha256=file_sha(C1_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,c1=c1))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status'],c1={k:v['status'] for k,v in c1.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    qs=prepare_material();sha=file_sha(OUT/'questions.jsonl')
    assert len(qs)==390 and len({q['case_id'] for q in qs})==390
    assert all(len(q['input_ids'])<=WIDTH for q in qs)
    assert all(file_sha(GLMDL/n)==v for n,v in snapshot_files(GLMDL).items())
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：读出窗跨模型移植——GLM4-9B 物名 span 注意力切断-恢复定位（E3-R，C1 口径）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（读出边迁移）：GLM4-9B 上物名切断使 M 逐层崩塌且显著强于随机跨度对照，S* 局部化于晚层（min(S*)≥24）→ READOUT-EDGE-TRANSFERS；备择一：S* 在早/中层（READOUT-EDGE-DIFFERENT，线索）；备择二：跌幅与随机对照无异（NOT-NOUN-SPECIFIC）；备择三：跌幅不显著（NO-RETRIEVAL-SIGNAL，入排除集）；备择四：基线色词率 <0.50（BASELINE-WEAK，判据降级）。',
        alternatives='跌幅不显著；特异性不足；S* 层位结构性不同；分支噪声超 sham 门；基线可用性不足。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-e3r-glm9-readout',revision='v1',case_count=390,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(GLMDL),tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,width=WIDTH,arms=len(arm_names(spec)),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def snapshot_files(folder):
    from shared.dist_protocol.natural_register_runner import PATTERNS
    return {p.name:file_sha(p) for pat in PATTERNS for p in Path(folder).glob(pat) if p.is_file()}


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
    assert st['seconds']*(390//12+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'e3r-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_E3R_GLM9_READOUT_PREREG_v1 的预注册执行：把 C1 的读出窗切断-恢复定位移植到 GLM4-9B（原生 BF16）。材料为已开放 OLD 390 题的题面文本，按 GLM tokenizer 重分词、span 字符锚重建（冻结时 390/390 验证）。跨模型无逐值基线锚，技术门按预注册改换为 roundtrip+重复前向+sham；基线色词率 ≥0.50 为可用性门。中心无同口径运行（方法键与关键词查重）。排练与 smoke 在 4 个技术包上走过完整路径；科学阈值未据排练改动。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span (GLM token indices from the question file) plus two deterministic same-width random spans; seed decoupled from METHOD (R-MET-51)."""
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


def full_block(model,layer,c,x):
    q,k,v=model.qkv(layer,x,model.rope(x,c['position']))
    z=model.attention(layer,q,k,v,c['mask']).reshape_as(x)
    p=x+layer.self_attn.o_proj(z)
    h=layer.post_attention_layernorm(p)
    a=model.mlp_hidden(layer,h)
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
    a=model.mlp_hidden(layer,h)[:,0]
    return (post+layer.mlp.down_proj(a)[:,None])[:,0],z.reshape(z.shape[0],-1),a


def run_packet(model,packet,spec,choices,record,repeat,index,total,start,rows_all,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    keys=[q['case_id'] for q in rows];spans={k:t.as_tensor(v[:n],device='cuda') for k,v in c['spans'].items()}
    branches=[];Ks=[];Vs=[];hin=[];passes=0
    arm_list=arm_specs()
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
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n)) if (tok:=model.tok) else 0
    info=dict(split=packet['split'],n=n,case_ids=keys,passes=passes,roundtrip_exact=int(roundtrip))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info.update(sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))
    if repeat:
        c2=setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT)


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
    print(f'Loading BF16 GLM4-9B engine; {len(packs)} packets x {LAYERS} layers; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_packet(model,packet,spec,choices,not smoke,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,qs,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),ms_per_branch_pass=round(1000*seconds/max(1,out['info']['passes']),2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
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
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in tech),
                ms_per_branch_pass=round(float(np.mean([x['ms_per_branch_pass'] for x in tech])),2),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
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


def decide(res,tech_ok,th,base_rate):
    loc=res['loc']
    if not tech_ok:
        verdict='TECH-FAIL（技术门）'
    elif base_rate<th['baseline_rate']:
        verdict='BASELINE-WEAK（可用性门）'
    elif res['drop']['lo']<=0:
        verdict='NO-RETRIEVAL-SIGNAL'
    elif not res['spec']['pass']:
        verdict='NOT-NOUN-SPECIFIC + '+loc
    else:
        verdict='NOUN-SPECIFIC + '+loc
        if loc=='LOCALIZED':
            verdict+=' READOUT-EDGE-TRANSFERS' if min(res['sstar'])>=24 else ' READOUT-EDGE-DIFFERENT'
    nxt={'TECH-FAIL（技术门）':'修门后按真实状态重跑',
        'BASELINE-WEAK（可用性门）':'基线不可用；换更易题面或更高色词率材料后重测',
        'NO-RETRIEVAL-SIGNAL':'读出边跨模型不成立入排除集；E3-C 换系数层边',
        'NOT-NOUN-SPECIFIC':'特异性不足降线索；读出边不入排除集',
        }.get(verdict.split(' + ')[0],'读出边升级 E3；下一边 E3-C 系数层或 E3-W 写入窗')
    return dict(verdict=verdict,next_step=nxt)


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
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'));cids=set(sum(spec['choices'],[]));kind={}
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
    tech_ok=(tech['roundtrip_exact']==tech['roundtrip_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    res=dict(drop=drop_b,rnd=rnds,spec=spec_b,recall={str(l):r_l[l] for l in range(LAYERS)},sstar=sstar,loc=loc,drop_mean=drop_mean)
    base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]]))
    verdict=decide(res,tech_ok,th,base_rate)
    cut_curve=[]
    for l in range(1,LAYERS+1):
        a=idx(f'cut@{l}')
        cut_curve.append(dict(L=l,m_mean=float(Ma[:,a].mean()),m_lo=float(np.quantile(Ma[:,a],.25)),m_hi=float(np.quantile(Ma[:,a],.75)),
            wc=float(WC[:,a].mean()),cw=float((CAT[:,a]==1).mean()),kl_med=float(np.median(KL[:,a]))))
    rnd_curve=[]
    for r in (1,2):
        rnd_curve.append({f'{l}':dict(m_mean=float(Ma[:,idx(f'rnd{r}@{l}')].mean()),wc=float(WC[:,idx(f'rnd{r}@{l}')].mean())) for l in RND_POINTS})
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=base_rate,winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    sub=dict(by_frame={str(f):dict(mean=float(drop[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(drop[splits==s].mean()) if (splits==s).any() else None,n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(drop[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-e3r-glm9-readout.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        drop=J(drop_b),rnd_control=J(rnds),specificity=J(spec_b),recall=J(res['recall']),sstar=[int(l) for l in sstar],
        cut_curve=J(cut_curve),rnd_curve=J(rnd_curve),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants; cross-model run has no per-value baseline anchor (gates swapped per prereg).')
    profile=['# E3-R GLM4-9B 读出窗切断-恢复剖面（答前位置，OLD 390 题）','',
        '|L|cut M均值 [Q1,Q3]|cut 胜出色改变|cut 色词率|cut KL中位|','','|---|---|---|---|---|']
    for r in cut_curve:
        profile.append(f"|{r['L']}|{r['m_mean']:.3f} [{r['m_lo']:.3f}, {r['m_hi']:.3f}]|{r['wc']:.3f}|{r['cw']:.3f}|{r['kl_med']:.3f}|")
    profile+=['','恢复召回 r_l（(M(res@l)−M(cut@40))/D_M）：','']
    profile.append(' '.join(f'L{l}:{r_l[l]:.3f}' if r_l[l] is not None else f'L{l}:—' for l in range(LAYERS)))
    profile+=['','',f"S* = {sstar}（|S*|={len(sstar)} → {loc}）",'',f"D_M={drop_b['mean']:.3f} [{drop_b['lo']:.3f}, {drop_b['hi']:.3f}] p={drop_b['p'] if drop_b['p'] is not None else '—'}",
        f"Δ_spec d={spec_b['d'] if spec_b['d'] is not None else '—'} [{spec_b['lo']:.3f}, {spec_b['hi']:.3f}] p={spec_b['p']:.4f} degenerate={spec_b['degenerate']}",'']
    (out/'e3r-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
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
    assert specs['sham@0']['cut']==set() and specs['sham@0']['tgt']=='none' and 'start' not in specs['sham@0']
    ch=spec['choices'];assert len(ch)==11 and all(ids for ids in ch)
    assert len({i for ids in ch for i in ids})==sum(len(ids) for ids in ch),'colour token sets must be disjoint'
    qs=prepare_material()
    assert len(qs)==390 and max(len(q['input_ids']) for q in qs)<=WIDTH
    assert all(isinstance(q['span'],list) and q['span'] and q['span']==sorted(q['span']) for q in qs)
    sp=make_spans(qs[:12])
    for i,q in enumerate(qs[:12]):
        off=WIDTH-len(q['input_ids']);cols=[off+s for s in q['span']];w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    sp2=make_spans(qs[:12])
    assert all((sp['rnd1'][i]==sp2['rnd1'][i]).all() for i in range(12)),'random spans must be deterministic'
    # synthetic decision scenarios
    C=60
    syn=qs[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.full((A,C),spec['choices'][0][0],np.int64)
        a_cut=names.index('cut@40')
        if scenario!='degenerate':
            drop=np.where(np.arange(C)%2==0,1.5,1.0)
            scores[a_cut,:,0]=10-drop
            a_r1=names.index('rnd1@40');a_r2=names.index('rnd2@40')
            rngS=np.random.default_rng(7)
            coef=dict(localized=.05,redundant=.05,nonspec=None,degenerate=0.)[scenario]
            if scenario=='nonspec':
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
        tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('localized','redundant','nonspec','degenerate')}
    assert got['localized'].startswith('NOUN-SPECIFIC + LOCALIZED') and 'READOUT-EDGE-TRANSFERS' in got['localized'],got
    assert got['redundant']=='NOUN-SPECIFIC + DISTRIBUTED-REDUNDANT',got
    assert got['nonspec'].startswith('NOT-NOUN-SPECIFIC + '),got
    assert got['degenerate']=='NO-RETRIEVAL-SIGNAL',got
    folder=SYNTHETIC/'degenerate2';folder.mkdir(parents=True,exist_ok=True)
    a_cut=names.index('cut@40')
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10;scores[a_cut,:,0]=9.0
    tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=np.full((A,C),spec['choices'][0][0],np.int64),
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    c2=analyse(folder,spec,syn)
    assert c2['drop']['degenerate'] and c2['drop']['mean']==1.0 and c2['specificity']['degenerate'],c2['drop']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,width=WIDTH,choices={c:len(ids) for c,ids in zip(COLORS,ch)}),ensure_ascii=False),flush=True)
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
        save(work/'conclusion.json',conclusion);keep('e3r-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','arm-names.json','e3r-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, control branch, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','e3r-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(OUT/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'e3r-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='E3-R GLM4-9B 读出窗技术试跑')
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
