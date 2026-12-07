"""Step E3-C2: GLM4-9B dose-amplified unit swap (R-MET-49 retest of the E3-C NULL).

Trip 1 (nominate): identical cross-fit min-half eta^2 machinery; G+ = per-layer top-256 units.
Frozen 7-layer set: top-5 nominated layers (excluding the readout window) + forced L23/L24 (E3-R readout window).
Trip 2 (confirm): 52-arm full-width parallel stream; swap the nominated units' down-proj contribution
between case i and a donor case j (same frame, win(j)==rival(i)) at the noun span after layer-l MLP,
scaled by dose k in {1,5,20,64,256}; random top-256 control at k in {1,256}.
Primary: flip(swapG-k256) - flip(swapR-k256), BH over 7 layers. Dose-effectiveness gate (R-MET-49):
median KL(swapG-k256) >= 0.05. Verdicts: UNIT-STEERABLE-SUPRA / READOUT-UNIT-EDGE / PERTURBATION-DRIVEN /
UNIT-LEVEL-EXCLUDED / DOSE-CEILING.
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
OUT=RESULT/'unaided_colour_e3c2_glm9_dose_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3c2_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3c2_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_e3c2_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-e3c2-glm9-dose.v1'
RUN='unaided-colour-e3c2-glm9-dose-v1'
BATCH=12
WIDTH=28
LAYERS=40
TOPK=256
NLAYER=7
READOUT_LAYERS=(23,24)
SMOKE_PACKETS=(0,19,20,33)
CAP=5400
SEED=2026120707
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
THRESHOLDS=dict(sham=.02,zero_kl=.01,drop_d=.20,alpha=.05,flip=.10,kl_med=5.0,baseline_rate=.50,cross=.02,dose_eff=.05)
MATERIAL_TAG='unaided-colour-e3c.material.v1'
RULE=dict(
 question='(Q1) 把 E3-C 提名口径升级到 top-256 集合、k∈{1,5,20,64,256} 倍位移放大后，物名位置 MLP 单元交换能否定向改写 GLM4-9B 物→色首 token？剂量响应是否单调？(Q2) 放大剂量的翻转是否单元集特异（同规模随机 top-256、同剂量对照不翻转）？(Q3) 读出窗层 L23/L24（E3-R 定位）的单元交换在放大剂量下是否翻转？——R-MET-49 再检验：E3-C NULL（KL 0.001 vs 方向注入 0.364）的剂量-集合升级裁决。',
 material='复用 E3-W/E3-E/E3-C 同一 GLM 重分词 390 题（逐字节一致，冻结时新鲜重生成比对）。十一色 token 集、基线 win/rival（D15）、供体规则与 E3-C 完全一致。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='两趟。趟 1（提名）：与 E3-C 同管线，G⁺(l)=score top-256；层集固定 7 层：提名 score 总分 top-5（排除 {23,24}）+ 强制 L23、L24（读出窗），秩 r0..r6。趟 2（确认）：整宽并行 52 臂，注入=层 l MLP down_proj 输出后残差、物名 span，dv=k·down[:,G⁺]·(a_j−a_i)（bf16 截断），k=1 与 E3-C 生理剂量等价。',
 arms='base；sham@0；zero@peak（数值护栏）；每层 7 臂：swapG-k1/k5/k20/k64/k256（G⁺ top-256 交换，剂量倍率）+ swapR-k1/k256（随机 top-256 对照，层级固定种子排除 G⁺）。共 3+7×7=52 臂。',
 endpoints='行为终点（硬判据）：首 token 是否 ∈ 供体 win 色集（flip）；全词表 KL(基线‖臂)；交叉率（首 token ∈ 十一色第三色集）；非色词首 token 率。剂量终点：各层各 k 的 KL 中位。行为地板 0.3333（D4）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：roundtrip 390/390；末批重复前向位级；跨趟基线 top 一致 390/390；sham KL ≤0.02；zero@peak 与 base 首 token 一致率 =1 且 KL ≤0.01；基线色词率 ≥0.50。任一不过记 TECH-FAIL，不作科学判定。',
 main='主判：d256(r)=flip(swapG-k256,r)−flip(swapR-k256,r) 配对自助（分母=基线答 expected 且有供体的行），BH 5% 跨 7 层（R-MET-50 双侧）；过门=flipG-k256 mean≥0.10 且 d256 过 BH。剂量有效性门（R-MET-49 操作化）：dose_eff=max_r median KL(swapG-k256)≥0.05（E3-E 有效注入 0.364 的 ~1/7）。副判：flip vs log2 k 剂量单调性（Spearman，逐层）；k=1 生理剂量对照必报。',
 verdict='1 技术门 → TECH-FAIL。2 基线色词率<0.50 → BASELINE-WEAK。3 存在层 flipG-k256≥0.10 且 d256 过 BH：峰层∈r0..r4 → UNIT-STEERABLE-SUPRA（放大剂量下单元级定向成立，双剂量对照必报）；仅 r5/r6 → READOUT-UNIT-EDGE（E2 线索，D10）；KL(swapG-k256) 中位>5.0 → 降级 AMPLIFIED-PERTURBATION。4 flipG-k256≥0.10 但 d256 不过 → PERTURBATION-DRIVEN（线索）。5 flip 全<0.10 且 dose_eff≥0.05 → UNIT-LEVEL-EXCLUDED（排除集 E-11 升级单元级）。6 flip 全<0.10 且 dose_eff<0.05 → DOSE-CEILING（维持形态级排除，记录天花板）。判决后不调阈值（修订须预注册追加）。',
 power='对象级 n≈195（family 配对），组内自助 d=0.20 功效>0.99；MDE（D19/D23）随协议报告。预算 GPU 5400 s；52 臂 ≈ E3-C 23 臂（569 s）的 2.5 倍量级。',
 scope='单模型单快照、已开放材料、物名位置单点交换、首 token 判据（续写不在本轮）。本判据只裁决「top-256 集合、k≤256 倍位移、物名位置 MLP 单元交换」形态；无论结果均以 k=1 vs k=256 双剂量报告（R-MET-49）。',
 donors='供体 j 规则（预注册，同 E3-C）：候选=同 frame 且 win(j)==rival(i) 且 j≠i；多个取 case_id SHA256 哈希最小者；无候选→同 frame win(j)≠win(i) 哈希最小者（终点=供体 win 色集）；两者皆无→donor_none，该行退出 flip 分母并报告数量。')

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
    return ['base','sham@0','zero@peak']+[f'swapG-k{k}-r{r}' for r in range(spec['nlayers']) for k in (1,5,20,64,256)]+[f'swapR-k{k}-r{r}' for r in range(spec['nlayers']) for k in (1,256)]


def arm_specs():
    arms=[dict(name='base',kind='none'),dict(name='sham@0',kind='none'),dict(name='zero@peak',kind='zero')]
    arms+=[dict(name=f'swapG-k{k}-r{r}',kind='swapG',rank=r,k=float(k)) for r in range(NLAYER) for k in (1,5,20,64,256)]
    arms+=[dict(name=f'swapR-k{k}-r{r}',kind='swapR',rank=r,k=float(k)) for r in range(NLAYER) for k in (1,256)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_e3w_glm9_write.py','tests/gpt5/unaided_colour_e3e_glm9_edit.py',
           'tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_glm9.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/conclusion.json',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_E3C2_GLM9_DOSE_PREREG_v1.md',
           'tests/gpt5/result/unaided_colour_e3c_glm9_units_v1/conclusion.json']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['drop_d']
    pw=module.achieved_power(300,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='objects with expected-answer rows and a donor (grouped bootstrap)',d=d,
        power=round(pw,3) if pw is not None else None,n_required=module.n_required(.10,.10),check=module.check_phase(.10,300,.10),
        mde_note='MDE reported before exclusion-set entry (D19/D23)')


def provisional_spec():
    return dict(arms=[a['name'] for a in arm_specs()],choices=glm_choices(),colors=COLORS,seed=SEED,bootstrap=BOOT,
                topk=TOPK,nlayers=NLAYER,thresholds=THRESHOLDS,power=power(),
                nomination=dict(stat='one-way ANOVA eta^2 of unit activation across expected-colour groups, restricted to baseline-expected rows, group n>=2',
                    score='min(eta2_halfA, eta2_halfB) cross-fit; object halves by family_id sort parity',topk=TOPK,
                    layers='fixed 7-layer set: top-5 nominated layers (excluding readout window) + forced L23/L24 (E3-R readout window), rank r0..r6'),dose=(1,5,20,64,256),
                donor=dict(rule='same frame, win(j)==rival(i), j!=i; ties by case_id sha256 min; fallback same-frame win(j)!=win(i); else donor_none',
                    tag=MATERIAL_TAG),
                material_source=dict(parent_run='run-ugo5k9uq',tokenization='glm4-9b-chat-hf bare encoding (canonical: E3-W questions.jsonl, byte-verified at freeze)',
                    model='GLM4-9B',model_snapshot=snapshot(GLMDL)))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','单元提名'),('q','交换'),('q','eta'),('q','GLM'),('q','系数层'),('q','颜色单元'),('q','剂量')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    try:
        rec=Path(read(E3W_OUT/'run-location.json')['record'])
        parents['E3W '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3W local']=dict(sha256=file_sha(E3W_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    try:
        rec=Path(read(RESULT/'unaided_colour_e3e_glm9_edit_v1'/'run-location.json')['record'])
        parents['E3E '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3E local']=dict(sha256=file_sha(RESULT/'unaided_colour_e3e_glm9_edit_v1'/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    try:
        rec=Path(read(RESULT/'unaided_colour_e3c_glm9_units_v1'/'run-location.json')['record'])
        parents['E3C '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3C local']=dict(sha256=file_sha(RESULT/'unaided_colour_e3c_glm9_units_v1'/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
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
    plan=old|dict(title='无档案物名问色：GLM4-9B 剂量放大单元交换（top-256+k 倍位移+读出窗，R-MET-49 再检验）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（UNIT-STEERABLE-SUPRA）：峰层 swapG-k256 flip≥0.10 且 d256 过 BH、特异于随机 top-256 同剂量对照、dose_eff≥0.05 → 「物名位置 MLP 单元级集合在放大剂量下携色且可定向」（生理剂量不足为既证事实，双剂量对照必报）；备择一：READOUT-UNIT-EDGE（仅读出窗 L23/L24 过门，E2 线索）；备择二：PERTURBATION-DRIVEN（随机同剂量同翻转）；备择三：UNIT-LEVEL-EXCLUDED（dose_eff 达标而 flip 全零 → 排除集 E-11 升级单元级，R-MET-49 闭环）；备择四：DOSE-CEILING（k=256 位移仍被稀释，维持形态级排除）；备择五：BASELINE-WEAK。',
        alternatives='翻转不显著；随机单元同翻转；交叉率高（单元集携带非颜色信息）；高扰动翻转（KL 超 5.0）；数值护栏失败。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-e3c2-glm9-dose',revision='v1',case_count=390,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(GLMDL),tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers='fixed 7-layer set: top-5 nominated + forced L23/L24',readouts=['answer','unit_activations'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,width=WIDTH,arms=len(arm_names(spec)),topk=TOPK,nlayers=NLAYER,power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    assert st['crosstrip_exact']==st['crosstrip_total'],'cross-trip baseline identity failed'
    # smoke already includes engine load + full trip1/trip2 per packet; project row-linearly (load once)
    projected=(max(0.,st['seconds']-20.))*(390//BATCH)/len(SMOKE_PACKETS)+20.
    assert projected<CAP*0.6,f'projected run time {projected:.0f}s exceeds budget'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'e3c2-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_E3C2_GLM9_DOSE_PREREG_v1 的预注册执行（R-MET-49 再检验）：趟 1 与 E3-C 同提名管线但 G⁺=每层 top-256、层集=提名 top-5 ∪ 强制 L23/L24；趟 2 剂量放大 52 臂（k∈{1,5,20,64,256} 位移倍率 + 随机 top-256 同剂量对照），主判 d256 过 BH、剂量有效性门 KL(swapG-k256)≥0.05；判决树 SUPRA/READOUT-EDGE/PERTURBATION/UNIT-EXCLUDED/DOSE-CEILING。材料与 E3-W/E3-E/E3-C 逐字节一致。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    import unaided_colour_e3w_glm9_write as e3w
    e3w.MATERIAL_TAG=MATERIAL_TAG
    return e3w.make_spans(rows,width=width)


def setup(model,rows):
    t=model.t;ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
                spans=make_spans(rows+[rows[-1]]*(BATCH-len(rows))))


def forward_collect(model,c,collect,progress=None,label=''):
    """Baseline forward; collect noun-span pooled MLP unit activations per layer if collect is a list."""
    t=model.t
    spans={k:t.as_tensor(v,device='cuda') for k,v in c['spans'].items()}
    nm=spans['noun'].float()[:,:,None]
    denom=nm.sum(1).clamp(min=1.)
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    xb=c['x'].cuda();ang=c['ang'];mask=c['mask']
    for b in range(LAYERS):
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask).reshape_as(xb)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            if collect is not None:
                collect.append((a*nm).sum(1)/denom)
            xb=p+layer.mlp.down_proj(a)
        if progress is not None and (b==0 or b%10==9):
            progress(label,b+1,LAYERS,monotonic(),model)
    return model.logits(xb[:,-1]),spans


def eta2_cols(X,labels):
    """Per-column one-way ANOVA effect size; X (n,U) float32, labels (n,) ints."""
    U=X.shape[1]
    uniq=[]
    for g in np.unique(labels):
        m=labels==g
        if m.sum()>=2:
            uniq.append((g,m))
    if len(uniq)<2:
        return np.zeros(U,np.float32)
    mu=X.mean(0)
    sst=((X-mu)**2).sum(0)
    ssb=np.zeros(U,np.float32)
    for _,m in uniq:
        ssb+=m.sum()*(X[m].mean(0)-mu)**2
    out=np.where(sst>0,ssb/np.maximum(sst,1e-12),0.).astype(np.float32)
    return np.clip(out,0.,1.)


def nominate(acts,wins,base_exp,half):
    """acts (C,LAYERS,U) f16 -> score min-half (LAYERS,U), Gidx (LAYERS,TOPK), layer_rank (NLAYER,)."""
    C,L,U=acts.shape
    assert L==LAYERS
    sc=np.zeros((L,U),np.float32);sa=np.zeros((L,U),np.float32);sb=np.zeros((L,U),np.float32)
    mA=base_exp&(half==0);mB=base_exp&(half==1)
    assert mA.sum()>0 and mB.sum()>0,'both halves need expected-answer rows'
    for l in range(L):
        X=np.asarray(acts[:,l],dtype=np.float32)
        la=wins[mA];lb=wins[mB]
        sa[l]=eta2_cols(X[mA],la);sb[l]=eta2_cols(X[mB],lb)
        sc[l]=np.minimum(sa[l],sb[l])
    Gidx=np.stack([np.argsort(-sc[l],kind='stable')[:TOPK] for l in range(L)]).astype(np.int32)
    total=sc.sum(1)
    # frozen layer set: top-5 nominated layers (excluding readout window) + forced L23/L24 (E3-R readout window)
    cand=[int(l) for l in np.argsort(-total,kind='stable') if int(l) not in READOUT_LAYERS][:NLAYER-2]
    layer_rank=np.concatenate([np.array(cand,np.int32),np.array(READOUT_LAYERS,np.int32)]).astype(np.int32)
    return dict(score_min=sc,eta2_A=sa,eta2_B=sb,Gidx=Gidx,layer_rank=layer_rank)


def choose_donors(qs,wins,rivals):
    """Pre-registered donor rule; returns donor (C,), mode (C,) 0 none/1 primary/2 fallback, doncol (C,) colour index."""
    C=len(qs);frames=[q['frame'] for q in qs]
    cids=[q['case_id'] for q in qs]
    by_frame={}
    for i,f in enumerate(frames):
        by_frame.setdefault(f,[]).append(i)
    def hk(i):
        return hashlib.sha256(f'{MATERIAL_TAG}|{cids[i]}|donor'.encode()).digest()
    donor=np.full(C,-1,np.int32);mode=np.zeros(C,np.int32);doncol=np.full(C,-1,np.int32)
    for i in range(C):
        cands=[j for j in by_frame[frames[i]] if j!=i and wins[j]==rivals[i]]
        if cands:
            j=min(cands,key=hk);donor[i]=j;mode[i]=1;doncol[i]=int(wins[j]);continue
        cands=[j for j in by_frame[frames[i]] if j!=i and wins[j]!=wins[i]]
        if cands:
            j=min(cands,key=hk);donor[i]=j;mode[i]=2;doncol[i]=int(wins[j])
    return donor,mode,doncol


def random_units(Gidx,seed):
    rng=np.random.default_rng(seed)
    U=None
    rnd=[]
    for l in range(LAYERS):
        u=Gidx.shape[1]
        pool=[k for k in range(13696) if k not in set(Gidx[l].tolist())]
        pick=rng.choice(pool,size=TOPK,replace=False)
        rnd.append(np.sort(pick))
    return np.stack(rnd).astype(np.int32)


def run_nominate_packet(model,packet,spec,choices,repeat,index,total,start,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];cids=spec['choices']
    c=setup(model,rows)
    collect=[]
    base,spans=forward_collect(model,c,collect,progress=progress,label=f'nominate {index+1}/{total}')
    acts=t.stack(collect,1).half().cpu().numpy()[:n]  # (n,LAYERS,U)
    bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    pooled=logits_info(base,choices)
    Sb=pooled.cpu().numpy()[0]
    win=int(Sb.argmax());tmp=Sb.copy();tmp[win]=-np.inf;rival=int(tmp.argmax())
    top_in_expected=int(np.isin(top[:n].cpu().numpy(),cids[win]).sum())
    Mb=float(Sb[win]-Sb[rival])
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n))
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip),
        win=win,rival=rival,top_in_expected=top_in_expected,baseline_margin=Mb)
    if repeat:
        c2=setup(model,rows);collect2=[]
        again,_=forward_collect(model,c2,collect2)
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,acts=acts,top=top[:n].cpu().numpy(),prob=lp.exp().gather(1,top[:,None])[:,0].cpu().numpy(),
        scores=Sb[None,:].astype(np.float32))


def run_confirm_packet(model,packet,spec,choices,sel,repeat,index,total,start,progress):
    """sel: dict(Gidx,L,rnd,L,layer_rank,AG (C,NLAYER,TOPK) f32 gpu,AR, donor row idx per case id map, wins,rivals,base_top)."""
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows']
    c=setup(model,rows)
    spans={k:t.as_tensor(v,device='cuda') for k,v in c['spans'].items()}
    cids=spec['choices']
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    ang=c['ang'];mask=c['mask']
    base,_=forward_collect(model,c,None)
    base=base[:n]
    bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    base_top=top[:n].cpu().numpy()
    cross_equal=int(sum(int(base_top[i])==int(sel['base_top'][sel['row_of'][i]]) for i in range(n)))
    arm_list=arm_specs();names=[a['name'] for a in arm_list]
    rank_of={int(l):r for r,l in enumerate(sel['layer_rank'])}
    # per-row diff matrices for the selected layers, on GPU
    rows_ix=sel['row_of']  # global case row indices for this packet
    don=sel['donor'][rows_ix]
    valid_d=don>=0
    don_safe=np.where(valid_d,don,rows_ix)
    ix=t.as_tensor(rows_ix,device='cuda');ds=t.as_tensor(don_safe,device='cuda')
    dG=sel['AG'][ix]-sel['AG'][ds]
    dR=sel['AR'][ix]-sel['AR'][ds]
    keep=t.as_tensor(valid_d[:,None,None],device='cuda')
    dG=(dG*keep.float()).float()  # rows without a donor get zero diff (excluded from flip denominator)
    dR=dR.float()  # random-unit swap does not depend on donor validity
    # pad to BATCH rows (R-MET-48: synthetic/padded rows get zero diff)
    dGp=t.zeros(BATCH,*dG.shape[1:],dtype=dG.dtype,device=dG.device);dGp[:dG.shape[0]]=dG;dG=dGp
    dRp=t.zeros(BATCH,*dR.shape[1:],dtype=dR.dtype,device=dR.device);dRp[:dR.shape[0]]=dR;dR=dRp
    noun=spans['noun'][:,:,None].to(t.bfloat16)
    states=[c['x'].cuda() for _ in arm_list]
    for b in range(LAYERS):
        with model.block(b) as layer:
            r=rank_of.get(b)
            Wg=None
            if r is not None:
                Wf=layer.mlp.down_proj.weight.float()
                Wg_G=Wf[:,t.as_tensor(sel['Gidx'][b],device='cuda')]
                Wg_R=Wf[:,t.as_tensor(sel['rnd'][b],device='cuda')]
            for ai,arm in enumerate(arm_list):
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                p=x+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                y=p+layer.mlp.down_proj(a)
                if r is not None:
                    if arm['kind']=='swapG':
                        dv=(arm['k']*dG[:,r,:]@Wg_G.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun
                    elif arm['kind']=='swapR':
                        dv=(arm['k']*dR[:,r,:]@Wg_R.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun
                    elif arm['kind']=='zero':
                        y=y+0.*noun
                states[ai]=y
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} arms ({packet["split"]}, {n} rows)',(index*LAYERS*2)+LAYERS+b+1,total*LAYERS*3,start,model)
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
    SC=np.stack([logits_info(lgi,choices).cpu().numpy() for lgi in stack])
    roundtrip=0  # nominated in trip 1
    zero_ix=names.index('zero@peak')
    zero_exact=int(sum(int(TOPS[zero_ix,i])==int(top[i]) for i in range(n)))
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip),
        win=int(sel['wins'][rows_ix[0]]),rival=int(sel['rivals'][rows_ix[0]]),top_in_expected=0,baseline_margin=0.,
        zero_exact=zero_exact,zero_max_kl=float(KL[zero_ix].max()),
        sham_max_kl=float(KL[names.index('sham@0')].max()),sham_max_abs_dtop=float(np.abs(DT[names.index('sham@0')]).max()),
        crosstrip_exact=cross_equal,crosstrip_total=n)
    if repeat:
        c2=setup(model,rows);collect2=[]
        again,_=forward_collect(model,c2,collect2)
        again=again[:n]
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=SC.astype(np.float32),top=TOPS,kl=KL,dtop=DT,
        prob=lp.exp().gather(1,top[:,None])[:,0].cpu().numpy()[None,:])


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
    tech=[];acts_all=[];tops=[];start=monotonic()
    print(f'Loading BF16 GLM4-9B engine; trip1 nominate + trip2 confirm; {len(packs)} packets; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # ---- trip 1: nomination ----
            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_nominate_packet(model,packet,spec,choices,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,progress)
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                acts_all.append(out['acts']);tops.append(out['top'])
            acts=np.concatenate(acts_all,0);base_top=np.concatenate(tops,0)
            rows_all=[q for pkt in packs for q in pkt['rows']]
            wins=[];rivals=[]
            for pkt in tech:
                wins+=[pkt['win']]*pkt['n'];rivals+=[pkt['rival']]*pkt['n']
            wins=np.array(wins,np.int32);rivals=np.array(rivals,np.int32)
            assert len(wins)==acts.shape[0]
            C=acts.shape[0]
            fam=np.array([q['family_id'] for q in rows_all]);order=np.argsort(fam,kind='stable')
            half=np.zeros(C,np.int32);half[order[::2]]=0;half[order[1::2]]=1
            base_exp=np.zeros(C,bool)
            for j in range(C):
                base_exp[j]=base_top[j] in choices[wins[j]]
            nom=nominate(acts,wins,base_exp,half)
            donor,mode,doncol=choose_donors(rows_all,wins,rivals)
            rnd=random_units(nom['Gidx'],SEED)
            sel=dict(Gidx=nom['Gidx'],rnd=rnd,layer_rank=nom['layer_rank'],wins=wins,rivals=rivals,
                base_top=base_top,donor=donor,don_mode=mode,doncol=doncol)
            row_index={q['case_id']:i for i,q in enumerate(rows_all)}
            # gather nominated & random unit activations at selected layers: (C,NLAYER,TOPK)
            lr=nom['layer_rank']
            act_sel=acts[:,lr,:]  # (C,NLAYER,13696)
            Gsel=nom['Gidx']
            AG=np.stack([act_sel[:,l,Gsel[lr[l]]] for l in range(NLAYER)],axis=1).astype(np.float32)
            AR=np.stack([act_sel[:,l,rnd[lr[l]]] for l in range(NLAYER)],axis=1).astype(np.float32)
            np.savez_compressed(dest/'attr.npz',score_min=nom['score_min'],eta2_A=nom['eta2_A'],eta2_B=nom['eta2_B'],
                Gidx=nom['Gidx'],rnd=rnd,layer_rank=lr,acts_G=AG.astype(np.float16),acts_R=AR.astype(np.float16),
                donor=donor,don_mode=mode,doncol=doncol,wins=wins,rivals=rivals,base_top=base_top,base_exp=base_exp,half=half,
                case_ids=np.array([q['case_id'] for q in rows_all]))
            print(json.dumps(dict(trip1='done',score_top=float(nom['score_min'].max()),
                layer_rank=nom['layer_rank'].tolist(),donor_primary=int((mode==1).sum()),donor_fallback=int((mode==2).sum()),
                donor_none=int((mode==0).sum())),ensure_ascii=False),flush=True)
            # ---- trip 2: confirmation ----
            sel['AG']=t.as_tensor(AG,device='cuda');sel['AR']=t.as_tensor(AR,device='cuda')
            coll={};names=None;start2=monotonic()
            for index,packet in enumerate(packs):
                tick=monotonic()
                rows_ix=np.array([row_index[q['case_id']] for q in packet['rows']],np.int64)
                sel_packet=dict(sel);sel_packet['row_of']=rows_ix
                out=run_confirm_packet(model,packet,spec,choices,sel_packet,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start2,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k not in ('names','case_ids')},ensure_ascii=False),flush=True)
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not smoke:
                    np.savez_compressed(dest/'confirm-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([q['case_id'] for q in rows_all]))
            reps=[x for x in tech if 'repeat_equal' in x]
            t1=[x for x in tech if 'crosstrip_exact' not in x];t2=[x for x in tech if 'crosstrip_exact' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(packs),rows=C,seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(x['roundtrip_exact'] for x in t1+t2 if x['roundtrip_exact']),roundtrip_total=C,
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in t2),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in t2),
                zero_exact=sum(x['zero_exact'] for x in t2),zero_total=sum(x['n'] for x in t2),zero_max_kl=max(x['zero_max_kl'] for x in t2),
                crosstrip_exact=sum(x['crosstrip_exact'] for x in t2),crosstrip_total=sum(x['crosstrip_total'] for x in t2),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([q['case_id'] for q in rows_all]))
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
    if res['pass_layers']:
        if res['high_perturb']:
            return dict(verdict='AMPLIFIED-PERTURBATION（降级）',
                next_step=f"放大剂量下 flip 过门但 KL(swapG-k256) 中位={res['kl_med']:.3f} 超限：扰动不可分，不作单元级成立结论")
        if res['peak_layer'] in (23,24):
            return dict(verdict='READOUT-UNIT-EDGE',
                next_step=f"读出窗层 L{res['peak_layer']} 在放大剂量下过 BH 门（E2 线索，D10）；k=1 生理剂量对照见 flip_k1_layers")
        return dict(verdict='UNIT-STEERABLE-SUPRA',
            next_step=f"层 r{res['peak']}(L{res['peak_layer']}) 在放大剂量下单元级定向成立；生理剂量 k=1 flip 对照见 flip_k1_layers（双剂量必报）")
    if res['flip']['mean']>=th['flip']:
        return dict(verdict='PERTURBATION-DRIVEN（线索）',
            next_step='flipG-k256 达标但 d256 不过 BH（或 flipR-k256 同量级）：扰动驱动非单元特异；加严对照后重测')
    if res['dose_eff']>=th['dose_eff']:
        return dict(verdict='UNIT-LEVEL-EXCLUDED（R-MET-49 升级）',
            next_step=f"top-256 集合 + k=256 位移下全层 flip<0.10 且 KL 达有效量级（{res['dose_eff']:.3f}）：排除集 E-11 升级为单元级")
    return dict(verdict='DOSE-CEILING（剂量天花板）',
        next_step=f"k=256 位移仍被稀释（KL 中位峰 {res['dose_eff']:.4f} < {th['dose_eff']}）：维持 E-11 形态级排除，记录剂量天花板")


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    with np.load(work/'attr.npz',allow_pickle=False) as z:
        attr={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');th=spec['thresholds']
    assert names==arm_names(spec) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    SC=raw['scores'].transpose(1,0,2);KL=raw['kl'].transpose(1,0).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
    PROB=raw['prob'].transpose(1,0)
    C,A=KL.shape
    assert SC.shape[:2]==(C,A)
    cids=np.empty(len(spec['choices']),dtype=object)
    for _j,_ids in enumerate(spec['choices']):
        cids[_j]=np.array(_ids,dtype=np.int64)
    wins=attr['wins'];rivals=attr['rivals'];donor=attr['donor'];mode=attr['don_mode'];doncol=attr['doncol']
    base_top=attr['base_top'];base_exp=attr['base_exp']
    assert len(wins)==C
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'));kind={}
    for key in np.unique(TOP):
        if key in set(sum((list(x) for x in cids),[])):
            kind[int(key)]=1;continue
        text=tok.decode([int(key)]).strip()
        kind[int(key)]=2 if text and all(unicodedata.category(ch)[0]=='P' for ch in text) else 3
    CAT=np.array([[0 if TOP[i,a]==TOP[i,0] else kind[int(TOP[i,a])] for a in range(A)] for i in range(C)],np.int8)
    fam=np.array([q['family_id'] for q in qs]);members=[np.flatnonzero(fam==f) for f in sorted(set(fam))]
    assert all(len(m)==2 for m in members),'each object must contribute exactly two frames'
    valid=base_exp&(donor>=0)&(mode>0)
    ix_valid=np.flatnonzero(valid)
    assert len(ix_valid)>0,'no valid donor rows'
    obj_valid=[np.intersect1d(m,ix_valid) for m in members]
    vkeep=[k for k,r in enumerate(obj_valid) if len(r)>0]
    assert vkeep,'no object with valid donor rows'
    rng2=np.random.default_rng(spec['seed'])
    odraws=rng2.integers(0,len(vkeep),size=(spec['bootstrap'],len(vkeep)))
    idx=lambda nm:names.index(nm)
    def isflip(i,a):
        if doncol[i]<0:
            return False
        return bool(TOP[i,a] in cids[int(doncol[i])])
    def iscross(i,a):
        if doncol[i]<0 or wins[i]<0:
            return False
        third=[k for k in range(len(COLORS)) if k!=int(doncol[i]) and k!=int(wins[i])]
        thirdids=set(sum((list(cids[k]) for k in third),[]))
        return bool(TOP[i,a] in thirdids)
    def obj_vals(arm,fn):
        a=idx(arm)
        return np.array([np.mean([float(fn(int(i),a)) for i in obj_valid[k]]) for k in vkeep])
    DOSES=(1,5,20,64,256)
    flips={};flipsR={};kls={}
    for r in range(spec['nlayers']):
        for k in DOSES:
            flips[(r,k)]=bootstat(obj_vals(f'swapG-k{k}-r{r}',isflip),odraws)
        for k in (1,256):
            flipsR[(r,k)]=bootstat(obj_vals(f'swapR-k{k}-r{r}',isflip),odraws)
        for k in DOSES:
            kls[(r,k)]=float(np.median(KL[ix_valid,idx(f'swapG-k{k}-r{r}')]))
    deltas={r:bootstat(obj_vals(f'swapG-k256-r{r}',isflip)-obj_vals(f'swapR-k256-r{r}',isflip),odraws) for r in range(spec['nlayers'])}
    def gate(v):
        return bool(not v['degenerate'] and v['d'] is not None and v['d']>=th['drop_d'] and v['lo']>0 and v['p']<th['alpha'])
    spec_tests={f'r{r}':deltas[r] for r in range(spec['nlayers'])}
    bh=bh_pass(spec_tests,th['alpha'])
    spec_pass={r:bool(bh.get(f'r{r}',False) and gate(deltas[r])) for r in range(spec['nlayers'])}
    pass_layers=[r for r in range(spec['nlayers']) if spec_pass[r] and flips[(r,256)]['mean']>=th['flip']]
    peak=pass_layers[0] if pass_layers else int(max(range(spec['nlayers']),key=lambda r:flips[(r,256)]['mean']))
    flip=flips[(peak,256)]
    layers_pass=int(sum(spec_pass.values()))
    layer_ids=[int(x) for x in attr['layer_rank']]
    dose_eff=max(kls[(r,256)] for r in range(spec['nlayers']))
    peak_arm=f'swapG-k256-r{peak}'
    cross_rate=float(np.mean([iscross(i,idx(peak_arm)) for i in ix_valid]))
    kl_med=kls[(peak,256)]
    noncol_base=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,0]]))
    noncol_steer=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,idx(peak_arm)]]))
    import math
    mde=round((1.959964+0.841621)/math.sqrt(len(vkeep)),3)
    res=dict(flip=flip,peak=peak,peak_layer=int(layer_ids[peak]),pass_layers=pass_layers,
        flip_layers={f'r{r}':J(flips[(r,256)]) for r in range(spec['nlayers'])},
        flip_k1_layers={f'r{r}':J(flips[(r,1)]) for r in range(spec['nlayers'])},
        rand_layers={f'r{r}':J(flipsR[(r,256)]) for r in range(spec['nlayers'])},
        rand_k1_layers={f'r{r}':J(flipsR[(r,1)]) for r in range(spec['nlayers'])},
        delta_layers={f'r{r}':J(deltas[r]) for r in range(spec['nlayers'])},
        spec_pass=bool(spec_pass[peak]),spec_pass_layers=spec_pass,layers_pass=layers_pass,
        dose_table={f'r{r}':{str(k):round(kls[(r,k)],4) for k in DOSES} for r in range(spec['nlayers'])},
        dose_eff=dose_eff,peak_arm=peak_arm,
        cross_rate=cross_rate,base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]])),mde=mde,
        high_perturb=bool(kl_med>th['kl_med'] or noncol_steer>noncol_base+0.10),
        kl_med=kl_med,noncol_base=noncol_base,noncol_steer=noncol_steer,
        donor=dict(primary=int((mode==1).sum()),fallback=int((mode==2).sum()),none=int((mode==0).sum())))
    tech_ok=(tech['roundtrip_exact']==tech['roundtrip_total']==C and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham']
        and tech['zero_exact']==tech['zero_total'] and tech['zero_max_kl']<=th['zero_kl']
        and tech['crosstrip_exact']==tech['crosstrip_total'])
    verdict=decide(res,tech_ok,th)
    base_info=dict(median_top_prob=float(np.median(PROB[ix_valid,0])),colour_rate=res['base_rate'],
        valid_rows=int(len(ix_valid)),noncolour_rate=noncol_base,
        cases=C,objects=len(members),baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    kl_arms={nm:dict(median=float(np.median(KL[:,idx(nm)])),p90=float(np.quantile(KL[:,idx(nm)],.9))) for nm in names if idx(nm)}
    conclusion=dict(schema='unaided-colour-e3c2-glm9-dose.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        flip=J(flip),peak=peak,peak_layer=int(layer_ids[peak]),pass_layers=pass_layers,
        flip_layers=J(res['flip_layers']),flip_k1_layers=J(res['flip_k1_layers']),
        rand_layers=J(res['rand_layers']),rand_k1_layers=J(res['rand_k1_layers']),delta_layers=J(res['delta_layers']),
        spec_pass=res['spec_pass'],layers_pass=layers_pass,dose_table=res['dose_table'],dose_eff=dose_eff,
        cross_rate=cross_rate,kl_arms=J(kl_arms),noncol=dict(base=noncol_base,swap=noncol_steer),high_perturb=res['high_perturb'],
        donor=res['donor'],mde=mde,nomination=dict(layer_rank=layer_ids,
            score_top=float(attr['score_min'].max()),score_peak_layer=int(layer_ids[0])),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 dose-scale retest (k up to 256, top-256 set, dual-dose report); R-MET-50 two-sided p; zero@peak numerical guard; cross-trip baseline identity; donor rule pre-registered (same as E3-C).')
    profile=['# E3-C2 GLM4-9B 剂量放大单元交换（top-256 集合 + k 倍位移 + 读出窗 L23/L24）','',
        f"层集 r→层：{layer_ids}；score 峰值={float(attr['score_min'].max()):.4f}",
        f"供体：primary={res['donor']['primary']} fallback={res['donor']['fallback']} none={res['donor']['none']}",
        f"有效行（基线 expected ∧ 有供体）：{len(ix_valid)} / {C}",'',
        '层剖面（flipG-k1 / flipG-k256 / flipR-k256 / Δ256 / KL256 / BH）：']+[f"  r{r}(L{layer_ids[r]}): k1={flips[(r,1)]['mean']:.3f} k256={flips[(r,256)]['mean']:.3f} rand256={flipsR[(r,256)]['mean']:.3f} Δ={deltas[r]['mean']:.3f} KL256={kls[(r,256)]:.3f} (BH={spec_pass[r]})" for r in range(spec['nlayers'])]+['',
        f"峰层 r{peak}(L{layer_ids[peak]}) flip k256={flip['mean']:.3f} [{flip['lo']:.3f}, {flip['hi']:.3f}] d={flip['d']} p={flip['p']:.4f}",
        f"dose_eff={dose_eff:.4f}（门 0.05）；交叉率={cross_rate:.4f}；非色词率 基线={noncol_base:.3f} → swap={noncol_steer:.3f}",
        f"MDE flip≈{mde}",'',f"判决：{verdict['verdict']}",'']
    (out/'e3c2-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                win=int(wins[i]),rival=int(rivals[i]),donor=(int(donor[i]) if donor[i]>=0 else None),
                donor_mode=int(mode[i]),donor_col=(int(doncol[i]) if doncol[i]>=0 else None),
                base=dict(top=int(base_top[i]),prob=round(float(PROB[i,0]),5)),
                arms={nm:[round(float(KL[i,a]),4),int(TOP[i,a]),
                    (1 if doncol[i]>=0 and TOP[i,a] in cids[int(doncol[i])] else 0)] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==3+7*spec['nlayers'] and len(names)==len(set(names))
    ch=spec['choices'];assert len(ch)==11 and all(ids for ids in ch)
    qs=prepare_material()
    C=60
    syn=qs[:C]
    L=LAYERS;U=13696
    layer_rank=np.array([0,9,8,12,13,23,24],np.int32)
    Gidx=np.zeros((L,TOPK),np.int32);rnd=np.zeros((L,TOPK),np.int32)
    for l in range(L):
        Gidx[l]=np.arange(TOPK);rnd[l]=TOPK+np.arange(TOPK)
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        wins=np.concatenate([np.zeros(C//2,dtype=np.int32),np.ones(C-C//2,dtype=np.int32)]);rivals=1-wins
        donor=np.arange(C,dtype=np.int32);mode=np.ones(C,np.int32);doncol=rivals.copy()
        frames=np.arange(C)//2
        qs2=[dict(q,frame=int(frames[i])) for i,q in enumerate(syn)]
        base_exp=np.ones(C,bool)
        tech=dict(roundtrip_exact=C,roundtrip_total=C,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,
            zero_exact=C,zero_total=C,zero_max_kl=0.,crosstrip_exact=C,crosstrip_total=C,seconds=0.,
            per_packet=[dict(win=0,rival=1,n=C//2,roundtrip_exact=0,crosstrip_exact=0,crosstrip_total=0),
                        dict(win=1,rival=0,n=C-C//2,roundtrip_exact=0,crosstrip_exact=0,crosstrip_total=0)])
        if scenario=='baseweak':
            from tokenizers import Tokenizer as _Tok
            _tk=_Tok.from_file(str(GLMDL/'tokenizer.json'));_v=_tk.get_vocab()
            allc=set(sum((list(x) for x in ch),[]))
            noncol_id=sorted(i for k2,i in _v.items() if i not in allc and not k2.lstrip('Ġ▁ ').lower() in COLORS)[0]
            base_top=np.full(C,noncol_id,np.int64)
        else:
            base_top=np.array([ch[int(wins[i])][0] for i in range(C)],np.int64)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32)
        TOPS=np.tile(base_top[None,:],(A,1))
        cfg=dict(confirmed=dict(g={1:.02,5:.15,20:.45,64:.6,256:.8},r=0.,kl256=.3,rs=(0,1,2)),
                readout=dict(g={1:.02,5:.1,20:.3,64:.5,256:.7},r=0.,kl256=.3,rs=(5,)),
                nonspec=dict(g={256:.7},r={256:.7},kl256=.3,rs=tuple(range(7)),same=True),
                flat=dict(g={256:0.},r=0.,kl256=.3,rs=tuple(range(7))),
                lowdose=dict(g={256:0.},r=0.,kl256=.001,rs=tuple(range(7))),
                degenerate=dict(g={256:1.},r=0.,kl256=.3,rs=(0,)),
                baseweak=dict(g={256:.8},r=0.,kl256=.3,rs=(0,)))[scenario]
        for r in cfg['rs']:
            for k in (1,5,20,64,256):
                pf=cfg['g'].get(k,0.)
                g=names.index(f'swapG-k{k}-r{r}')
                for i in range(C):
                    if np.random.default_rng(101+i).random()<pf:
                        TOPS[g,i]=int(ch[int(doncol[i])][0]);scores[g,i,int(doncol[i])]=10
            for k in (1,256):
                pr=cfg['r'].get(k,0.) if isinstance(cfg['r'],dict) else cfg['r']
                rr=names.index(f'swapR-k{k}-r{r}')
                for i in range(C):
                    if np.random.default_rng(101+i if cfg.get('same') else 211+i).random()<pr:
                        TOPS[rr,i]=int(ch[int(doncol[i])][0]);scores[rr,i,int(doncol[i])]=10
        for r in range(spec['nlayers']):
            g=names.index(f'swapG-k256-r{r}');KL[g]=cfg['kl256']
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        np.savez_compressed(folder/'attr.npz',score_min=np.abs(np.random.default_rng(1).normal(0,.01,(L,U))).astype(np.float32),
            eta2_A=np.zeros((L,U),np.float32),eta2_B=np.zeros((L,U),np.float32),
            Gidx=Gidx,rnd=rnd,layer_rank=layer_rank,
            acts_G=np.zeros((C,spec['nlayers'],TOPK),np.float16),acts_R=np.zeros((C,spec['nlayers'],TOPK),np.float16),
            donor=donor,don_mode=mode,doncol=doncol,wins=wins,rivals=rivals,base_top=base_top,base_exp=base_exp,
            half=np.zeros(C,np.int32),case_ids=np.array([q['case_id'] for q in qs2]))
        return analyse(folder,spec,qs2)
    got={s2:build(s2)['verdict']['verdict'] for s2 in ('confirmed','readout','nonspec','flat','lowdose','baseweak')}
    assert got['confirmed']=='UNIT-STEERABLE-SUPRA',got
    assert got['readout']=='READOUT-UNIT-EDGE',got
    assert got['nonspec']=='PERTURBATION-DRIVEN（线索）',got
    assert got['flat']=='UNIT-LEVEL-EXCLUDED（R-MET-49 升级）',got
    assert got['lowdose']=='DOSE-CEILING（剂量天花板）',got
    assert got['baseweak']=='BASELINE-WEAK（可用性门）',got
    c1=build('degenerate')
    assert c1['flip_layers']['r0']['degenerate'] and c1['flip_layers']['r0']['mean']>=1.0-1e-9,c1['flip_layers']['r0']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,topk=TOPK,nlayers=NLAYER),ensure_ascii=False),flush=True)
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
        keep('scan-raw.npz','native_field');keep('attr.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('e3c2-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('attr.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','e3c2-profile.md','scan-raw.npz','case_results.jsonl','attr.npz'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: both trips, the full swap path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','e3c2-profile.md','rehearsal.json','attr.npz'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(OUT/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'e3c2-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,512*2**20,operation='E3-C2 GLM4-9B 剂量放大单元交换技术试跑')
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
