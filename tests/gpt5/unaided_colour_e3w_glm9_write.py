"""Step E3-W: cross-model port of the C2 write-path localization (cumulative MLP vs attention residual cuts at the noun span) to GLM4-9B native BF16."""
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
E3R_OUT=RESULT/'unaided_colour_e3r_glm9_readout_v1'
GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
OUT=RESULT/'unaided_colour_e3w_glm9_write_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3w_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3w_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_e3w_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-e3w-glm9-write.v1'
RUN='unaided-colour-e3w-glm9-write-v1'
BATCH=12
WIDTH=28
LAYERS=40
POINTS=(1,4,8,12,16,20,24,27,30,33,36,40)
SMOKE_PACKETS=(0,19,20,33)
CAP=5400
SEED=2026120704
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
THRESHOLDS=dict(sham=.02,drop_d=.20,spec_d=.20,alpha=.05,recall=.50,baseline_rate=.50,onset_transfer=10)
MATERIAL_TAG='unaided-colour-e3w.material.v1'
RULE=dict(
 question='(E3-W/Q1) GLM4-9B 上「按物体索引的颜色」是否由物名 token 位置的 MLP 写入与注意力写入（残差加法项）承载——逐层累计切断是否使行为崩塌？(Q2) 崩塌是否物名特异（对照同宽度随机位置）？(Q3) 写入窗口是否在最早层段完成（与 Qwen C2 的 WINDOW≤B3/onset=1 对照）——写入边跨模型迁移吗？',
 material='复用 E3-R 已落盘的 GLM 重分词材料（390 道无档案物名问色题，195 物体 × 2 问法；GLM4-9B 裸编码，物名 span 字符锚 + piece 覆盖）。冻结时用同一代码重新生成并与 E3-R 落盘文件逐字节比对一致方可冻结（防双份漂移）。十一色 choices 用 GLM 词表扫描（Ġ 前缀 piece）。随机位置对照种子用 MATERIAL_TAG 与 METHOD 解耦（R-MET-47/51）。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 28、与 E3-R 相同的分块与行序。前向为整宽并行臂流（C2 v2 结构）：层循环一次、30 臂状态在层内并行推进；每臂在层 b<cut 时把目标位置（物名 span 或随机对照）的通道写入置零：mlp 通道置零该位置该层的 MLP 中间激活（gate_up 输出，等价移除 down_proj 写入），att 通道置零该位置该层的注意力 o_proj 输出。GLM4-9B 层内结构：input_layernorm → q/k/v 分离投影（bias）→ 部分旋转 0.5 → SDPA（GQA 16）→ o_proj → 残差 → post_attention_layernorm → gate_up MLP → down_proj → 残差。跨模型无逐值基线锚，技术门按 E3-R 口径改换。',
 arms='base；mlp-cut@L 与 att-cut@L，L∈{1,4,8,12,16,20,24,27,30,33,36,40}（累计切断，层 0..L-1）；rnd1/rnd2-mlp@40 与 rnd1/rnd2-att@40（确定性伪随机同宽位置集对照，避开真 span 与两端格式位）；sham@0（无改动走完整干预代码路径）。共 30 臂。机制剖面本轮不采集（B34 单元/头提名是 Qwen 专属；GLM 系数层边留待 E3-C 先做单元提名）。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分数的胜出色与竞争色由基线确定（D15），M=胜出色分数−竞争色分数，ΔM=M臂−M基线；实际首 token 及类别；十一色胜出色是否改变；首 token 色词率（行为地板 0.3333，D4）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门（跨模型基线锚不可用，改换）：tokenizer roundtrip 390/390；末批同布局重复前向全词表逐位相等；全部 sham KL ≤0.02；臂族接线自检门（R-MTH-35）：mlp-cut@1 与 att-cut@1 各自与 cut@40 的全词表 logits 最大差 >0（防 cut 条件失效全臂等值缺陷复发）；可用性门：基线色词率 ≥0.50。任一技术门不过记 TECH-FAIL，不作科学判定。',
 main='主判据 1（通道必要性）：D_ch=mean_objects[M_base−M(ch-cut@40)]，ch∈{mlp,att}，按物体整群自助 2000 次；过门 = d≥0.20 且自助 95% 下界>0 且双侧 p<0.05（期望符号跌幅>0，R-MET-50）；零方差退化护栏（R-MET-49）。主判据 2（通道主导）：dom=D_mlp−D_att 物体配对自助；下界>0 → MLP-WRITE-DOMINANT，上界<0 → ATT-WRITE-DOMINANT，否则 MIXED-WRITE。主判据 3（颜色特异性）：Δspec_ch=D_ch−mean(D_rnd1-ch@40,D_rnd2-ch@40)，机制假设=物名位置跌幅更大（R-MET-50）；显著通道内 BH 5% + 方向门（d≥0.20 且下界>0）；R-MTH-29 随机对象值对照。窗口：onset_ch=min{L∈点集: mean跌幅_ch(L)≥0.5×mean跌幅_ch(40)}，读法=最后关键写入层 ≤L{onset−1}。两通道 D 均下界≤0 → NO-WRITE-SIGNAL（排除集记录须附各自 MDE，D19/D23）。',
 verdict='1 技术门未过 → TECH-FAIL。2 基线色词率 <0.50 → BASELINE-WEAK（可用性门，M 判据降级线索）。3 两通道均不过 → NO-WRITE-SIGNAL：「GLM4-9B 物名位置 MLP 写入与注意力写入均不承载答前颜色读出」入排除集（带 MDE）。4 否则 {MLP-WRITE | ATT-WRITE | MLP-WRITE-DOMINANT | ATT-WRITE-DOMINANT | MIXED-WRITE} × {COLOUR-SPECIFIC | NOT-COLOUR-SPECIFIC} + WINDOW≤L{onset−1}。5 COLOUR-SPECIFIC 且 onset≤10（相对深度 ≤25%）→ WRITE-EDGE-TRANSFERS（写入边升级 E3，与 Qwen C2 WINDOW≤B3/onset=1 形态级一致）；onset>10 → WRITE-EDGE-DIFFERENT（线索级）。6 NOT-COLOUR-SPECIFIC → 一般计算维持（线索级）。7 E3 收官判据（E3-R 预登记）：三边中 ≥2 条形态级迁移即成立。判决后不调阈值（修订须预注册追加 §10）。',
 power='195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；n_required 与 MDE 在协议中报告（D23）。预算 GPU 5400 s；排练+smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='只干预物名/随机 token 位置的 MLP 与注意力残差加法项；嵌入与 LayerNorm 直通未干预；NO-WRITE-SIGNAL 只否定这两条写入通道在 GLM4-9B 上成立。跨模型比较只到形态级（通道结构/特异性/窗口相对深度），不主张层位逐层对应。随机对照覆盖一般内容词扰动（R-MTH-29）；跨运行锚只锚种子不变量（R-MET-47/51）。')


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


def build_material(folder):
    """Re-tokenize the fixed 390 questions for GLM4-9B; spans via char anchor + piece coverage (E3-R logic)."""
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
        noun_from_pieces=''.join(pc[max(0,s-st):len(pc)-max(0,en-e)]
            for j,pc in enumerate(pieces) for st,en in [(sum(len(x) for x in pieces[:j]),sum(len(x) for x in pieces[:j+1]))]
            if st<e and en>s)
        assert noun_from_pieces==q['noun'],f'span coverage mismatch for {q["case_id"]}: {noun_from_pieces!r}'
        pos=0;hit=[]
        for j,pc in enumerate(pieces):
            st,en=pos,pos+len(pc);pos=en
            if st<e and en>s:
                hit.append(j)
        rows.append({k:q[k] for k in keep}|dict(input_ids=ids,span=hit))
    assert len(rows)==390 and len({r['case_id'] for r in rows})==390
    assert max(len(r['input_ids']) for r in rows)<=WIDTH
    with Path(folder).open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def prepare_material():
    """Use the E3-R tokenized material as canonical; verify a fresh regeneration is byte-identical (no dual-source drift)."""
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(E3R_OUT/'questions.jsonl',OUT/'questions.jsonl')
    rows=build_material(OUT/'questions.jsonl.check')
    canon=lines(OUT/'questions.jsonl')
    assert rows==canon,'fresh regeneration differs from the canonical E3-R material'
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
    names=['base']
    for chan in ('mlp','att'):
        for l in POINTS:
            names.append(f'{chan}-cut@{l}')
    for r in ('rnd1','rnd2'):
        for chan in ('mlp','att'):
            names.append(f'{r}-{chan}@40')
    names+=['sham@0']
    return names


def arm_specs():
    arms=[dict(name='base',chan='none',cut=0,tgt='none')]
    for chan in ('mlp','att'):
        for l in POINTS:
            arms.append(dict(name=f'{chan}-cut@{l}',chan=chan,cut=l,tgt='noun'))
    for r in ('rnd1','rnd2'):
        for chan in ('mlp','att'):
            arms.append(dict(name=f'{r}-{chan}@40',chan=chan,cut=40,tgt=r))
    arms+=[dict(name='sham@0',chan='none',cut=0,tgt='none')]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def dependencies():
    names=['tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/unaided_colour_e3r_glm9_readout.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_glm9.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py','tests/glm5/run_routine_test.py',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_e3r_glm9_readout_v1/conclusion.json',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_E3W_GLM9_WRITE_PREREG_v1.md']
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
    return dict(arms=[a['name'] for a in arm_specs()],points=list(POINTS),
                choices=glm_choices(),colors=COLORS,seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
                material_source=dict(parent_run='run-a14e8pwn',parent_questions_sha256=file_sha(FIXED/'questions.jsonl'),
                    tokenization='glm4-9b-chat-hf bare encoding; noun span by char anchor + piece coverage (canonical: E3-R questions.jsonl, byte-verified at freeze)',
                    model='GLM4-9B',model_snapshot=snapshot(GLMDL)))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','写入'),('q','切断'),('q','跨模型'),('q','GLM'),('q','写入窗'),('q','MLP 写入')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    extras={}
    for tag,rec in (('C2',RESULT/'unaided_colour_c2_write_path_v2'),('E3R',E3R_OUT)):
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


def snapshot_files(folder):
    from shared.dist_protocol.natural_register_runner import PATTERNS
    return {p.name:file_sha(p) for pat in PATTERNS for p in Path(folder).glob(pat) if p.is_file()}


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
    plan=old|dict(title='无档案物名问色：写入窗跨模型移植——GLM4-9B 物名位置 MLP/注意力累计切断（E3-W，C2 口径）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（写入边迁移）：GLM4-9B 上物名位置两通道累计切断均显著崩塌且效应物名特异，写入窗口在最早层段（onset≤10，相对深度 ≤25%）→ WRITE-EDGE-TRANSFERS；备择一：窗口在中/晚层（WRITE-EDGE-DIFFERENT，线索）；备择二：跌幅与随机位置对照无异（NOT-COLOUR-SPECIFIC，线索）；备择三：两通道均无信号（NO-WRITE-SIGNAL，入排除集）；备择四：基线色词率 <0.50（BASELINE-WEAK，判据降级）。',
        alternatives='跌幅不显著；特异性不足；窗口层位结构性不同；干预路径噪声超 sham 门；基线可用性不足。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-e3w-glm9-write',revision='v1',case_count=390,exposure=RULE['material'],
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
    assert st['family_max_abs']['mlp']>0 and st['family_max_abs']['att']>0,'arm-family wiring gate failed: cut@1 must differ from cut@40'
    assert st['seconds']*(390//BATCH+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'e3w-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_E3W_GLM9_WRITE_PREREG_v1 的预注册执行：把 C2 的写入窗定位移植到 GLM4-9B（原生 BF16，整宽并行臂流）。材料为 E3-R 已落盘的 GLM 重分词 390 题（冻结时新鲜重生成逐字节比对一致）。干预=物名（或随机对照）token 位置的 MLP 中间激活/注意力 o_proj 输出按层累计置零；行为终点作硬判据；机制剖面不采集（GLM 单元提名留待 E3-C）。跨模型无逐值基线锚，技术门按预注册改换为 roundtrip+重复前向+sham+臂族接线门；基线色词率 ≥0.50 为可用性门。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span (GLM token indices from the question file) plus two deterministic same-width random position sets; seed decoupled from METHOD (R-MET-47/51)."""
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


def run_packet(model,packet,spec,choices,repeat,index,total,start,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    spans={k:t.as_tensor(v,device='cuda') for k,v in c['spans'].items()}
    arm_list=arm_specs();names=[a['name'] for a in arm_list]
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    ang=c['ang'];mask=c['mask'];x0=c['x'].cuda()
    states=[x0 for _ in arm_list]
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arm_list):
                act=arm['chan']!='none' and 0<arm['cut'] and b<arm['cut']
                sp=spans[arm['tgt']] if act else None
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                att=layer.self_attn.o_proj(z)
                if act and arm['chan']=='att':
                    att=att.masked_fill(sp[:,:,None],0.)
                p=x+att
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                if act and arm['chan']=='mlp':
                    a=a.masked_fill(sp[:,:,None],0.)
                states[ai]=p+layer.mlp.down_proj(a)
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
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n)) if (tok:=model.tok) else 0
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip),
        family_max_abs=dict(mlp=float((lg['mlp-cut@1'].float()-lg['mlp-cut@40'].float()).abs().max()),
                            att=float((lg['att-cut@1'].float()-lg['att-cut@40'].float()).abs().max())))
    info.update(sham_max_kl=float(KL[names.index('sham@0')].max()),sham_max_abs_dtop=float(np.abs(DT[names.index('sham@0')]).max()))
    if repeat:
        c2=setup(model,rows)
        c2['ang']=model.rope(c2['x'].cuda(),c2['position'])
        xb=c2['x'].cuda()
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,c2['ang'])
                z=model.attention(layer,q,k,v,c2['mask']).reshape_as(xb)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                xb=p+layer.mlp.down_proj(a)
        again=model.logits(xb[:n,-1])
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
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech,
                family_max_abs=dict(mlp=max(x['family_max_abs']['mlp'] for x in tech),att=max(x['family_max_abs']['att'] for x in tech)))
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


def decide(res,tech_ok,th,base_rate):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if base_rate<th['baseline_rate']:
        return dict(verdict='BASELINE-WEAK（可用性门）',next_step='基线不可用；换更易题面或更高色词率材料后重测')
    mlp_sig=res['mlp']['pass'];att_sig=res['att']['pass']
    if not mlp_sig and not att_sig:
        return dict(verdict='NO-WRITE-SIGNAL',
            next_step=f'「GLM4-9B 物名位置 MLP 写入与注意力写入均不承载答前颜色读出（MDE d≈{res["mde_d"]}）」入排除集；写入边跨模型不成立')
    spec_ok=res['spec_any']
    if mlp_sig and att_sig:
        d=res['dom']
        if d['lo']>0:
            core='MLP-WRITE-DOMINANT'
        elif d['hi']<0:
            core='ATT-WRITE-DOMINANT'
        else:
            core='MIXED-WRITE'
    elif mlp_sig:
        core='MLP-WRITE'
    else:
        core='ATT-WRITE'
    tail='COLOUR-SPECIFIC' if spec_ok else 'NOT-COLOUR-SPECIFIC'
    onsets=[res['windows'][ch] for ch in ('mlp','att') if (ch=='mlp' and mlp_sig) or (ch=='att' and att_sig)]
    onsets=[o for o in onsets if o is not None]
    win=f'WINDOW≤L{min(onsets)-1}' if onsets else 'WINDOW-UNRESOLVED'
    edge=''
    if spec_ok and onsets:
        edge=' WRITE-EDGE-TRANSFERS' if min(onsets)<=th['onset_transfer'] else ' WRITE-EDGE-DIFFERENT'
    nxt='E3-C 系数层边（收官第三边）' if 'TRANSFERS' in edge else ('窗口层位结构性不同（线索级）；E3-C 仍可做' if 'DIFFERENT' in edge else '特异性不足降线索')
    return dict(verdict=f'{core} + {tail} + {win}{edge}',next_step=nxt)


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
    drops={}
    for ch in ('mlp','att'):
        d=Mb-Ma[:,idx(f'{ch}-cut@40')]
        st=bootstat(d,draws)
        st['pass']=bool((not st['degenerate'] and st['d'] is not None and st['d']>=th['drop_d'] and st['lo']>0 and st['p']<th['alpha'])
            or (st['degenerate'] and st['mean']>0))
        drops[ch]=(d,st)
    dom=bootstat(drops['mlp'][0]-drops['att'][0],draws)
    specs={}
    for ch in ('mlp','att'):
        rnd_drop=(Mb-Ma[:,idx(f'rnd1-{ch}@40')]+Mb-Ma[:,idx(f'rnd2-{ch}@40')])/2
        specs[ch]=bootstat(drops[ch][0]-rnd_drop,draws)
    sig_channels=[ch for ch in ('mlp','att') if drops[ch][1]['pass']]
    bh=bh_pass({ch:specs[ch] for ch in sig_channels},th['alpha'])
    for ch in ('mlp','att'):
        st=specs[ch]
        dir_pass=bool((not st['degenerate'] and st['d'] is not None and st['d']>=th['spec_d'] and st['lo']>0)
            or (st['degenerate'] and st['mean']>0))
        st['dir_pass']=dir_pass
        st['pass_bh']=bool(bh.get(ch,False) and dir_pass)
    spec_any=bool(any(specs[ch]['pass_bh'] for ch in sig_channels))
    windows={}
    for ch in ('mlp','att'):
        dm=float(drops[ch][0].mean())
        windows[ch]=None
        if dm>1e-9:
            onset=[l for l in POINTS if float((Mb-Ma[:,idx(f'{ch}-cut@{l}')]).mean())>=th['recall']*dm]
            windows[ch]=min(onset) if onset else None
    import math
    mde_d=round((1.959964+0.841621)/math.sqrt(F),3)
    res=dict(mlp=drops['mlp'][1],att=drops['att'][1],dom=dom,specs=specs,spec_any=spec_any,windows=windows,mde_d=mde_d)
    base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]]))
    tech_ok=(tech['roundtrip_exact']==tech['roundtrip_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(res,tech_ok,th,base_rate)
    cut_curve=[]
    for ch in ('mlp','att'):
        for l in POINTS:
            a=idx(f'{ch}-cut@{l}')
            cut_curve.append(dict(ch=ch,L=l,m_mean=float(Ma[:,a].mean()),m_lo=float(np.quantile(Ma[:,a],.25)),m_hi=float(np.quantile(Ma[:,a],.75)),
                wc=float(WC[:,a].mean()),cw=float((CAT[:,a]==1).mean()),kl_med=float(np.median(KL[:,a]))))
    rnd_curve=[]
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            a=idx(f'{r}-{ch}@40')
            rnd_curve.append(dict(rnd=r,ch=ch,m_mean=float(Ma[:,a].mean()),wc=float(WC[:,a].mean()),kl_med=float(np.median(KL[:,a]))))
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=base_rate,winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    dmlp=drops['mlp'][0]
    sub=dict(by_frame={str(f):dict(mean=float(dmlp[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(dmlp[splits==s].mean()) if (splits==s).any() else None,n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(dmlp[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-e3w-glm9-write.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        mlp=J(drops['mlp'][1]),att=J(drops['att'][1]),dominance=J(dom),specificity=J(specs),spec_any=spec_any,
        windows={k:(None if v is None else int(v)) for k,v in windows.items()},mde_d=mde_d,
        drop_mean=dict(mlp=float(drops['mlp'][0].mean()),att=float(drops['att'][0].mean())),
        cut_curve=J(cut_curve),rnd_curve=J(rnd_curve),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-47/51 anchors only seed-invariants (random-position seed uses MATERIAL_TAG); R-MTH-35 arm-family wiring gate; cross-model run has no per-value baseline anchor (gates swapped per prereg).')
    profile=['# E3-W GLM4-9B 写入窗剖面（物名位置 MLP/注意力累计切断，OLD 390 题）','',
        '|通道|L|cut M均值 [Q1,Q3]|胜出色改变|色词率|KL中位|','','|---|---|---|---|---|---|']
    for r in cut_curve:
        profile.append(f"|{r['ch']}|{r['L']}|{r['m_mean']:.3f} [{r['m_lo']:.3f}, {r['m_hi']:.3f}]|{r['wc']:.3f}|{r['cw']:.3f}|{r['kl_med']:.3f}|")
    profile+=['','随机位置对照（@40）：','']
    for r in rnd_curve:
        profile.append(f"- {r['rnd']}-{r['ch']}: M均值 {r['m_mean']:.3f}，KL中位 {r['kl_med']:.3f}")
    profile+=['','通道统计：','',
        f"D_mlp={res['mlp']['mean']:.3f} [{res['mlp']['lo']:.3f}, {res['mlp']['hi']:.3f}] d={res['mlp']['d']} p={res['mlp']['p']:.4f} pass={res['mlp']['pass']}",
        f"D_att={res['att']['mean']:.3f} [{res['att']['lo']:.3f}, {res['att']['hi']:.3f}] d={res['att']['d']} p={res['att']['p']:.4f} pass={res['att']['pass']}",
        f"dom(MLP−ATT)={dom['mean']:.3f} [{dom['lo']:.3f}, {dom['hi']:.3f}] p={dom['p']:.4f}",
        f"Δspec_mlp={specs['mlp']['mean']:.3f} [{specs['mlp']['lo']:.3f}, {specs['mlp']['hi']:.3f}] d={specs['mlp']['d']} p={specs['mlp']['p']:.4f} BH={specs['mlp']['pass_bh']}",
        f"Δspec_att={specs['att']['mean']:.3f} [{specs['att']['lo']:.3f}, {specs['att']['hi']:.3f}] d={specs['att']['d']} p={specs['att']['p']:.4f} BH={specs['att']['pass_bh']}",
        f"窗口 onset: mlp={windows['mlp']} att={windows['att']}；MDE d={mde_d}",'',
        f"判决：{verdict['verdict']}",'']
    (out/'e3w-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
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
    assert A==30 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    for ch in ('mlp','att'):
        for l in POINTS:
            assert specs[f'{ch}-cut@{l}']['chan']==ch and specs[f'{ch}-cut@{l}']['cut']==l and specs[f'{ch}-cut@{l}']['tgt']=='noun'
    for r in ('rnd1','rnd2'):
        for ch in ('mlp','att'):
            assert specs[f'{r}-{ch}@40']['chan']==ch and specs[f'{r}-{ch}@40']['cut']==40 and specs[f'{r}-{ch}@40']['tgt']==r
    assert specs['sham@0']['chan']=='none' and specs['sham@0']['cut']==0 and specs['base']['chan']=='none'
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
    assert all((sp['rnd1'][i]==sp2['rnd1'][i]).all() for i in range(12)),'random positions must be deterministic'
    # synthetic decision scenarios
    C=60
    syn=qs[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.full((A,C),spec['choices'][0][0],np.int64)
        rngS=np.random.default_rng(7)
        def setdrop(nm,scale,noise=0.05):
            a=names.index(nm)
            scores[a,:,0]=10-scale*(1+noise*rngS.random(C))
        if scenario!='degenerate':
            full=dict(mlpdom=1.5,attdom=1.5,mixed=1.5,nonspec=1.5,nosignal=0.0)[scenario]
            frac={1:.2,4:.4,8:.6,12:.8,16:.9,20:1.,24:1.,27:1.,30:1.,33:1.,36:1.,40:1.}
            for chn in ('mlp','att'):
                for l in POINTS:
                    if scenario=='mlpdom':
                        setdrop(f'{chn}-cut@{l}',full*frac[l] if chn=='mlp' else .12*full*frac[l])
                    elif scenario=='attdom':
                        setdrop(f'{chn}-cut@{l}',full*frac[l] if chn=='att' else .12*full*frac[l])
                    else:
                        setdrop(f'{chn}-cut@{l}',full*frac[l])
            for r in ('rnd1','rnd2'):
                for chn in ('mlp','att'):
                    setdrop(f'{r}-{chn}@40',.1 if scenario!='nonspec' else full*1.1)
        else:
            setdrop('mlp-cut@40',1.0)
        tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('mlpdom','attdom','mixed','nonspec','nosignal','degenerate')}
    assert got['mlpdom'].startswith('MLP-WRITE-DOMINANT + COLOUR-SPECIFIC + WINDOW') and 'WRITE-EDGE-TRANSFERS' in got['mlpdom'],got
    assert got['attdom'].startswith('ATT-WRITE-DOMINANT + COLOUR-SPECIFIC'),got
    assert got['mixed'].startswith('MIXED-WRITE + COLOUR-SPECIFIC'),got
    assert 'NOT-COLOUR-SPECIFIC' in got['nonspec'],got
    assert got['nosignal'].startswith('NO-WRITE-SIGNAL') or got['nosignal'].startswith('MLP') is False and 'NO-WRITE' in got['nosignal'] or got['nosignal'].startswith('NO-WRITE'),got
    # late-window scenario: onset must not transfer
    folder=SYNTHETIC/'late';folder.mkdir(parents=True,exist_ok=True)
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
    for chn in ('mlp','att'):
        for l in POINTS:
            a=names.index(f'{chn}-cut@{l}')
            scores[a,:,0]=10-(1.4 if l>=24 else (.4 if l>=12 else .05))
    for r in ('rnd1','rnd2'):
        for chn in ('mlp','att'):
            a=names.index(f'{r}-{chn}@40');scores[a,:,0]=10-.1
    tech=dict(roundtrip_exact=390,roundtrip_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=np.full((A,C),spec['choices'][0][0],np.int64),
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    got_late=analyse(folder,spec,syn)['verdict']['verdict']
    assert 'WRITE-EDGE-DIFFERENT' in got_late,got_late
    # degenerate guard
    folder=SYNTHETIC/'degenerate2';folder.mkdir(parents=True,exist_ok=True)
    a=names.index('mlp-cut@40')
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10;scores[a,:,0]=9.0
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=np.full((A,C),spec['choices'][0][0],np.int64),
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    c2=analyse(folder,spec,syn)
    assert c2['mlp']['degenerate'] and c2['mlp']['mean']==1.0,c2['mlp']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts={**got,'late':got_late},width=WIDTH,choices={c:len(ids) for c,ids in zip(COLORS,ch)}),ensure_ascii=False),flush=True)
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
        save(work/'conclusion.json',conclusion);keep('e3w-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','arm-names.json','e3w-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, the full intervention path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','e3w-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(OUT/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'e3w-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='E3-W GLM4-9B 写入窗技术试跑')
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
