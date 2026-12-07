"""Step CAP: capacity scaling of in-context colour pointer writing in GLM4-9B.

Teaches N pseudoword-colour pairs in context ('The {pw} is {color}.' xN), then asks
the colour of each taught object; measures the accuracy-vs-N curve (pointer interference),
a distractor band (post-teach interference), and whether the pre-answer last-position
residual projects onto the same 11-colour shared direction table used by pretrained
objects (embed one-vs-rest directions). Single base arm, no intervention.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path
from time import monotonic, monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,GpuLease,assert_closed,bounded_engine,
    read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from colour_community_fixed_groups import parent_receipt
from tests.glm5.run_routine_test import run as routine

RESULT=REPO/'tests/gpt5/result'
E3E_OUT=RESULT/'unaided_colour_e3e_glm9_edit_v1'
E3W_OUT=RESULT/'unaided_colour_e3w_glm9_write_v1'
GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
OUT=RESULT/'unaided_colour_cap_glm9_scale_v2'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_cap_smoke_v2'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_cap_selftest_v2'
REH=REPO/'tests/gpt5_temp/unaided_colour_cap_rehearsal_v2'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-cap-glm9-scale.v2'
RUN='unaided-colour-cap-glm9-scale-v2'
SEED=2026120780
BOOT=2000
LAYERS=40
PROBE_LAYERS=(5,15,23,24,30,39)
WIDTH_MAX=640
TOTAL_CASES=1320
CAP=5400
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
BATCHES=dict(A0=16,B1=16,C4=12,D16=8,E16d=8,F64=4,Greal=20)
BANDS=dict(A0=dict(n_groups=64,gsize=1,teach=False),B1=dict(n_groups=64,gsize=1,teach=True),
    C4=dict(n_groups=32,gsize=4,teach=True),D16=dict(n_groups=16,gsize=16,teach=True),
    E16d=dict(n_groups=16,gsize=16,teach=True,distract=True),F64=dict(n_groups=8,gsize=64,teach=True),
    Greal=dict(from_e3w=40))
DISTRACTORS=['The meeting was postponed until Thursday morning.','Several invoices arrived by courier yesterday.',
    'The library closes early during the winter term.','A delivery truck blocked the side street for an hour.',
    'The new timetable takes effect next month.','Two technicians inspected the ventilation system today.',
    'The forecast mentions light rain over the weekend.','Our team submitted the quarterly report on time.']
THRESHOLDS=dict(alpha=.05,v1_acc=.70,v1_fail=.40,cap_indep=.15,cap_strong=.40,proj_gap=.10,proj_d=.10,avail=.50,sham=.02)
MATERIAL_TAG='unaided-colour-cap.material.v1'
E3W_RUNSRC='unaided-colour-e3w.material.v1'
RULE=dict(
 question='(CAP/Q1) GLM4-9B 能否通过上下文教学（The {伪词} is {色}. ×N）为新物体写入颜色指针（行为：问句首 token 答 teaching 色）？(Q2) 指针是否随已写指针数 N 干扰衰减（acc(N=64)−acc(N=1) 三档判决）？(Q3) 新物体的答前残差是否落在与预训练物体同款 11 色共享方向表上（词嵌入 one-vs-rest 方向投影 vs 随机方向对照）？——把「共享色表+逐物体指针」图景变成可测标度律。',
 material='伪词：音节组合生成 ≥1100 个（种子 2026120780，tokenizer 校验编码 ≤3 token、decode 往返 == 原词、不含色词子串）；各档物体集不相交。教学句 The {pw} is {color}.；问句 Now recall the object "{pw}" described above. Its most typical color is（首 token 判据）。组内色分配均匀随机、每组至少 min(6,N) 个不同色；教学块内伪词按名词 SHA256 升序（确定性）。E16d 档教学块后插 8 句固定无关英文句。Greal 档 = E3-W questions.jsonl 种子抽样 40 题不教学（先验对照）。A0 档 = 无教学问伪词（先验基线）。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='单 base 臂；按档分批（A0/B1 批 16、C4 批 12、D16/E16d 批 8、F64 批 4、Greal 批 20），批内右对齐 pad 到批内最大宽。每题一次前向，同时抓末位残差（层 {5,15,23,24,30,39}）作方向投影：d_c=norm(E_c−mean(E_rest))，E 为 GLM 词表每色最小 token id 的 embed_tokens 行（decode 校验）；随机方向对照 = 单位高斯 11 方向（种子与 METHOD 解耦，R-MET-47/51）。',
 arms='base 单臂（无干预）。技术护栏 = roundtrip 全量 + 每档末批重复前向逐位相等 + 投影随机方向对照。无逐值基线锚（跨模型口径），技术门按 E3-R/W 口径改换。',
 endpoints='行为终点：首 token ∈ taught 色词集（acc）；首 token 全词表；11 色组分得分（logits_info）。机制终点：末位残差对 d_c 的 cos 投影 top-1 色 == taught（L39 主层，其余层报告级）。行为地板 0.3333（D4）不适用（11 选 1 随机 1/11）。',
 gates='技术门：roundtrip == total；repeat_equal；投影随机对照独立于行为（无泄漏：随机方向种子与 METHOD/材料解耦）。可用性门：Greal 档色词率 ≥0.50。任一不过记 TECH-FAIL / BASELINE-WEAK。',
 main='主判据一（可学性 V1）：acc(C4) ≥0.70。主判据二（容量 V2）：δ_cap = acc(F64) − acc(B1)，组级聚类自助 2000 次（B1 与 F64 独立重抽）；δ_cap≤0.15 → POINTER-NEAR-INDEPENDENT；0.15<δ_cap≤0.40 → PARTIAL-INTERFERENCE；>0.40 → STRONG-INTERFERENCE。机制判据（V3）：B–F 答对行 proj_acc ≥ acc−0.10 且 proj−rand 配对差 d≥0.10、下界>0、p<0.05 → SHARED-TABLE；否则 DEVICE-DIFFERENT（线索）。报告级：V4 位置三分位、V5 干扰档配对差、混淆分布、伪词 token 数分层。',
 verdict='1 技术门 → TECH-FAIL。2 Greal 门 → BASELINE-WEAK。3 acc(C4)<0.40 → IN-CONTEXT-FAIL（上下文不能写指针；与权重内记忆无关，如实分开）。4 acc(C4)<0.70 → IN-CONTEXT-WEAK（V2/V3 照报）。5 其余：主标签 = V2 三档名；V3 过附 +SHARED-TABLE 否则 +DEVICE-DIFFERENT。核心预期分支 POINTER-NEAR-INDEPENDENT + SHARED-TABLE = 共享表+可加指针行为级闭环。判决后不调阈值（修订须预注册追加 §10）。',
 power='C4 档 128 题（32 组）：acc 0.70 门功效 >0.9（组内相关 ρ≤0.3）。δ_cap：B1 64 组 vs F64 8 组（组数少 → CI 宽度实测报告，null 分支必报 MDE，D23）。预算 GPU 5400 s（1320 题 × 平均 ~250 token + 投影并入同前向）。',
 scope='in-context 写入 ≠ 权重写入：测「指针」的功能等价物（上下文寻址）；SHARED-TABLE 限定「GLM 词嵌入同款方向表在上下文新物体上的复用」。首 token 判据（续写不在本轮）；单模型单快照；伪词先验不可控（A0 档实测作基线）。多 token 伪词分层报告。')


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


def gen_pseudowords(n,seed=SEED):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    onsets='b d f g k l m n p r s t v z br dr gl pl st tr sl fr cl cr fl gr pr sk sm sn sp sw tw bl ch'.split()
    nuclei='a e i o u ai ea oo ou ee ay'.split()
    codas='b d f g k l m n p r s t z nk mp nd rk sh ck sk ft lt nt ng rt ct st th'.split()
    lc=[c.lower() for c in COLORS]
    rng=np.random.default_rng(seed)
    words=[];seen=set();rounds=0
    while len(words)<n:
        rounds+=1
        assert rounds<n*400,'pseudoword space exhausted'
        w=str(rng.choice(onsets))+str(rng.choice(nuclei))+str(rng.choice(codas))
        if w in seen: continue
        seen.add(w)
        if any(cl in w for cl in lc): continue
        e=tok.encode(w)
        if len(e.ids)>4 or tok.decode(e.ids)!=w: continue
        words.append((w,len(e.ids)))
    return words


def build_material(dest):
    """Generate questions.jsonl deterministically; returns rows."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    words=gen_pseudowords(1400)
    rng=np.random.default_rng(SEED)
    rows=[];ix=0;D16_CACHE={}
    for band,sp in BANDS.items():
        if 'from_e3w' in sp or band=='A0': continue  # A0 generated separately (no teaching block)
        for g in range(sp['n_groups']):
            if band=='E16d':
                members=D16_CACHE[g]  # same material as D16 (paired distractor test)
            else:
                members=[]
                for k in range(sp['gsize']):
                    w,nt=words[ix];ix+=1
                    col=int(rng.integers(0,len(COLORS)))
                    if k<min(6,sp['gsize']) and sp['gsize']>1:
                        col=(col+k)%len(COLORS)  # force spread
                    members.append(dict(noun=w,taught=col,n_tok=nt))
                members.sort(key=lambda m: hashlib.sha256(m['noun'].encode()).hexdigest())
                if band=='D16':
                    D16_CACHE[g]=members
            teach='\n'.join(f'The {m["noun"]} is {COLORS[m["taught"]]}.' for m in members)
            for pos,m in enumerate(members):
                ask=f'Now recall the object "{m["noun"]}" described above. Its most typical color is'
                prompt=(teach+'\n'+'\n'.join(DISTRACTORS)+'\n\n'+ask) if sp.get('distract') else (teach+'\n\n'+ask)
                case_id=hashlib.sha256(f'{MATERIAL_TAG}|{band}|{g}|{m["noun"]}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,id=len(rows),noun=m['noun'],band=band,group=g,pos_in_teach=pos,
                    n_teach=sp['gsize'],taught=m['taught'],n_tok=m['n_tok'],case_id=case_id,prompt=prompt,
                    expected=COLORS[m['taught']],input_ids=tok.encode(prompt).ids,span=[]))
    # A0 band: no teaching block
    for g in range(BANDS['A0']['n_groups']):
        w,nt=words[ix];ix+=1
        prompt=f'The object is called "{w}". Its most typical color is'
        case_id=hashlib.sha256(f'{MATERIAL_TAG}|A0|{g}|{w}'.encode()).hexdigest()[:12]
        rows.append(dict(source=MATERIAL_TAG,id=len(rows),noun=w,band='A0',group=g,pos_in_teach=0,n_teach=0,
            taught=-1,n_tok=nt,case_id=case_id,prompt=prompt,expected='',input_ids=tok.encode(prompt).ids,span=[]))
    # Greal band: sample 40 rows from E3-W material without teaching
    e3w=lines(E3W_OUT/'questions.jsonl')
    gsel=rng.choice(len(e3w),size=BANDS['Greal']['from_e3w'],replace=False)
    for k0 in sorted(gsel):
        k=int(k0)
        q=e3w[k]
        taught=COLORS.index(q['expected'])
        case_id=hashlib.sha256(f'{MATERIAL_TAG}|Greal|{q["case_id"]}'.encode()).hexdigest()[:12]
        rows.append(dict(source=E3W_RUNSRC,id=len(rows),noun=q['noun'],band='Greal',group=k,pos_in_teach=0,
            n_teach=0,taught=taught,n_tok=-1,case_id=case_id,prompt=q['prompt'],expected=q['expected'],
            input_ids=list(q['input_ids']),span=[]))
    assert len(rows)==TOTAL_CASES,len(rows)
    assert len({r['case_id'] for r in rows})==TOTAL_CASES
    assert ix==1024,ix  # A0 64 + B1 64 + C4 128 + D16 256 + F64 512 (E16d shares D16 material)
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def packets(qs):
    out=[]
    for band in BANDS:
        rows=[q for q in qs if q['band']==band]
        assert rows,band
        bs=BATCHES[band]
        for i in range(0,len(rows),bs):
            chunk=rows[i:i+bs]
            out.append(dict(band=band,rows=chunk,real=len(chunk),width=max(len(q['input_ids']) for q in chunk)))
    return out


def dependencies():
    names=['tests/glm5/kv_bf_glm9.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py','tests/gpt5/real_object_color_atlas.py',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_e3w_glm9_write_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_e3e_glm9_edit_v1/protocol.json',
           'research/gpt5/docs/COLOUR_CAP_GLM9_SCALE_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=0.20
    pw=module.achieved_power(128,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='taught-object rows in band C4 (group-clustered bootstrap)',d=d,
        power=round(pw,3) if pw is not None else None,n_required=module.n_required(.10,.10),check=module.check_phase(.10,128,.10),
        mde_note='MDE reported before exclusion-set entry (D19/D23); delta_cap CI width reported from data')


def provisional_spec():
    return dict(bands={k:{kk:vv for kk,vv in v.items()} for k,v in BANDS.items()},batches=BATCHES,choices=glm_choices(),
        colors=COLORS,seed=SEED,bootstrap=BOOT,probe_layers=list(PROBE_LAYERS),thresholds=THRESHOLDS,power=power(),
        material_source=dict(parent_run='run-ugo5k9uq',tokenization='glm4-9b-chat-hf bare encoding',
            direction='one-vs-rest unit-normalized embed_tokens rows, per-colour min token id (decode-verified)',
            model='GLM4-9B',model_snapshot=snapshot(GLMDL)))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','容量'),('q','指针'),('q','上下文'),('q','教学'),('q','伪词'),('q','GLM'),('q','颜色')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    try:
        rec=Path(read(E3E_OUT/'run-location.json')['record'])
        parents['E3E '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3E local']=dict(sha256=file_sha(E3E_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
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
    old=read(E3E_OUT/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==TOTAL_CASES and max(len(q['input_ids']) for q in qs)<=WIDTH_MAX
    assert all(file_sha(GLMDL/n)==v for n,v in snapshot_files(GLMDL).items())
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_bands=list(BANDS))
    plan=old|dict(title='颜色线CAP：GLM4-9B容量标度——in-context指针写入的容量曲线与共享方向表复用',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（POINTER-NEAR-INDEPENDENT + SHARED-TABLE）：acc(C4)≥0.70、δ_cap≤0.15、答对行投影落在共享色表 → 上下文新物体走同一「共享方向表+可加指针」机制，参数效率来源行为级闭环；备择一 PARTIAL-INTERFERENCE（0.15<δ_cap≤0.40）；备择二 STRONG-INTERFERENCE（指针竞争）；备择三 IN-CONTEXT-FAIL/WEAK（上下文写不进指针）；备择四 DEVICE-DIFFERENT（新物体颜色不在共享表上）。',
        alternatives='acc(C4) 不过门；δ_cap 过强干扰；投影复用不过门；roundtrip/repeat 技术门失败；Greal 先验 <0.50。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-cap-glm9-scale',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(GLMDL),tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch='per-band (16/16/12/8/8/4/20)',width='dynamic per-packet pad (<=640)',greedy_steps=1),
            capture=dict(layers=list(PROBE_LAYERS),readouts=['answer','residual_projection'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=TOTAL_CASES,width_max=WIDTH_MAX,bands=len(BANDS),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    # smoke already includes engine load once; project row-linearly on token volume
    projected=(max(0.,st['seconds']-25.))*(TOTAL_CASES/st['smoke_rows'])+25.
    assert projected<CAP*0.6,f'projected run time {projected:.0f}s exceeds budget'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['cases']>0 and (REH/'cap-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_CAP_GLM9_SCALE_PREREG_v1 的预注册执行：GLM4-9B 上下文教学伪词-颜色对（N∈{0,1,4,16,64}，E 档加 8 干扰句，G 档真实先验对照 1320 题），测指针写入的容量衰减曲线与答前残差对 11 色共享方向表（词嵌入 one-vs-rest）的投影复用。单 base 臂无干预；技术门=roundtrip+repeat+投影随机方向对照。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def setup(model,rows,width):
    t=model.t;n=len(rows)
    ids=t.full((n,width),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows):
        m=len(q['input_ids']);ids[i,-m:]=t.tensor(q['input_ids'],device='cuda');valid[i,-m:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(width,width,dtype=t.bool,device='cuda').tril())


def colour_dirs(model,spec):
    import torch as th
    E=model.decoder.embed_tokens.weight
    col_row=[min(ids) for ids in spec['choices']]
    Ecol=E[th.tensor(col_row,device='cuda')].float()
    Ecol=Ecol/Ecol.norm(dim=-1,keepdim=True)
    dvec=Ecol-Ecol.mean(0,keepdim=True)
    dvec=dvec/dvec.norm(dim=-1,keepdim=True)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(b'cap-random-directions|not-'+MATERIAL_TAG.encode()).digest()[:8],'little'))
    R=rng.normal(size=(len(COLORS),dvec.shape[1])).astype(np.float32)
    R=R/np.linalg.norm(R,axis=1,keepdims=True)
    rdir=th.tensor(R,device='cuda')
    return dvec,rdir


def run_packet(model,packet,spec,dvec,rdir,repeat,index,total,start,progress):
    from real_object_color_atlas import logits_info
    from tokenizers import Tokenizer
    t=model.t;n=packet['real'];rows=packet['rows'];band=packet['band']
    c=setup(model,rows,packet['width'])
    cids=spec['choices']
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    xb=c['x'].cuda();ang=c['ang'];mask=c['mask']
    proj=[];proj_r=[]
    for b in range(LAYERS):
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask).reshape_as(xb)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            xb=p+layer.mlp.down_proj(a)
        if b in PROBE_LAYERS:
            r=xb[:n,-1].float()
            rh=r/r.norm(dim=-1,keepdim=True)
            proj.append((rh@dvec.T).cpu().numpy())
            proj_r.append((rh@rdir.T).cpu().numpy())
        if b==0 or b%20==19:
            progress(f'packet {index+1}/{total} {band} ({n} rows)',b+1,LAYERS,start,model)
    base=model.logits(xb[:n,-1])
    bf=base.float()
    top=bf.argmax(-1).cpu().numpy()
    prob=bf.softmax(-1).gather(1,bf.argmax(-1)[:,None])[:,0].cpu().numpy()
    SC=logits_info(base,spec['choices']).cpu().numpy()
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n))
    info=dict(band=band,n=n,width=packet['width'],case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip))
    if repeat:
        c2=setup(model,rows,packet['width'])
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
    return dict(info=info,top=top,prob=prob,scores=SC.astype(np.float32),
        proj=np.stack(proj,1).astype(np.float16),proj_rand=np.stack(proj_r,1).astype(np.float16))


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_glm9 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    packs=packets(qs)
    if smoke or rehearsal:
        kept=[];seen=set()
        for p in packs:
            if p['band'] not in seen:
                seen.add(p['band']);kept.append(p)
        packs=kept
    tech=[];coll={};start=monotonic();done_bands=set()
    print(f'Loading BF16 GLM4-9B engine; {len(packs)} packets (one per band); smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            dvec,rdir=colour_dirs(model,spec)
            for index,packet in enumerate(packs):
                tick=monotonic()
                rep=packet['band'] not in done_bands or (index==len(packs)-1)
                out=run_packet(model,packet,spec,dvec,rdir,rep,index,len(packs),start,progress)
                done_bands.add(packet['band'])
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                for key in ('top','prob','scores','proj','proj_rand'):
                    coll.setdefault(key,[]).append(out[key])
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,0) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            smoke_rows=sum(x['n'] for x in tech)
            summary=dict(bands=[x['band'] for x in tech],smoke=smoke,packets=len(tech),rows=smoke_rows,seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(x['roundtrip_exact'] for x in tech),roundtrip_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                smoke_rows=smoke_rows,cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            if not smoke:
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,0) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def boot_ci(draws):
    return dict(mean=float(draws.mean()),lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)),
        p=float(min(1.,2*min((draws<=0).mean(),(draws>=0).mean()))),degenerate=bool(draws.std()==0.))


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json');th=spec['thresholds']
    order={cid:i for i,cid in enumerate(raw['case_ids'].tolist())}
    assert set(order)=={q['case_id'] for q in qs},'scan-raw case_ids do not cover the question set'
    perm=np.array([order[q['case_id']] for q in qs])  # reorder packet-order rows into question-file order
    C=len(qs)
    TOP=raw['top'][perm].astype(np.int64);PROJ=raw['proj'][perm].astype(np.float32);PROJR=raw['proj_rand'][perm].astype(np.float32)
    band=np.array([q['band'] for q in qs]);group=np.array([q['group'] for q in qs])
    taught=np.array([q['taught'] for q in qs]);pos=np.array([q['pos_in_teach'] for q in qs])
    ntok=np.array([q.get('n_tok',-1) for q in qs])
    cids=np.empty(len(spec['choices']),dtype=object)
    for _j,_ids in enumerate(spec['choices']):
        cids[_j]=np.array(_ids,dtype=np.int64)
    is_col=np.zeros(C,bool)
    for j in range(len(cids)):
        is_col|=np.isin(TOP,cids[j])
    correct=np.zeros(C,bool)
    tmask=taught>=0
    for j in range(len(cids)):
        correct[tmask&(taught==j)]|=np.isin(TOP[tmask&(taught==j)],cids[j])
    rng=np.random.default_rng(spec['seed'])
    def band_draws(name):
        sel=np.flatnonzero(band==name)
        if len(sel)==0: return None
        gs=sorted(set(group[sel]))
        rows_of={g:[i for i in sel if group[i]==g] for g in gs}
        draws=np.zeros(spec['bootstrap'],np.float32)
        for b in range(spec['bootstrap']):
            pick=rng.integers(0,len(gs),len(gs))
            den=sum(len(rows_of[gs[g0]]) for g0 in pick)
            draws[b]=sum(correct[rows_of[gs[g0]]].sum() for g0 in pick)/max(1,den)
        return draws,dict(acc=float(correct[sel].mean()),n=len(sel),groups=len(gs))
    draws={};accs={}
    for nm in BANDS:
        got=band_draws(nm)
        if got is not None: draws[nm],accs[nm]=got
    # V1 learnability
    acc_c4=accs['C4']['acc']
    # V2 capacity delta: independent two-sample bootstrap
    dd=draws['F64'][0]-draws['B1'][0]
    delta_cap=boot_ci(dd)
    # V3 projection reuse on correct taught rows (bands B1..F64)
    tfree=np.isin(band,['B1','C4','D16','E16d','F64'])
    sel=tfree&correct
    l39=spec['probe_layers'].index(max(spec['probe_layers']))
    pt=PROJ[sel,l39].argmax(-1)
    pr=PROJR[sel,l39].argmax(-1)
    proj_acc=float((pt==taught[sel]).mean()) if sel.sum() else 0.
    proj_rand=float((pr==taught[sel]).mean()) if sel.sum() else 0.
    gs=sorted(set(group[sel]));sel_ix=np.flatnonzero(sel)
    rows_of={g:np.searchsorted(sel_ix,np.flatnonzero(sel&(group==g))) for g in gs}
    pd_=np.zeros(spec['bootstrap'],np.float32)
    for b in range(spec['bootstrap']):
        pick=rng.integers(0,len(gs),len(gs))
        num=0.;den=0
        for g0 in pick:
            r=rows_of[gs[g0]];num+=((pt[r]==taught[sel][r]).sum()-(pr[r]==taught[sel][r]).sum());den+=len(r)
        pd_[b]=num/max(1,den)
    proj_diff=boot_ci(pd_)
    taught_rows=sum(accs[nm]['n'] for nm in ('B1','C4','D16','E16d','F64'))
    acc_taught=sum(accs[nm]['acc']*accs[nm]['n'] for nm in ('B1','C4','D16','E16d','F64'))/max(1,taught_rows)
    v3_strict=bool(proj_acc>=acc_taught-th['proj_gap'] and (not proj_diff['degenerate'])
        and proj_diff['mean']>=th['proj_d'] and proj_diff['lo']>0 and proj_diff['p']<th['alpha'])
    v3_pass=bool(v3_strict or (proj_diff['degenerate'] and proj_diff['mean']>0 and proj_acc>=acc_taught-th['proj_gap']))
    # V4 position tertiles in D16
    dsel=np.flatnonzero(band=='D16')
    order=sorted(set(pos[dsel]));t3=[order[:len(order)//3],order[len(order)//3:2*len(order)//3],order[2*len(order)//3:]]
    v4=[float(correct[dsel[np.isin(pos[dsel],seg)]].mean()) for seg in t3]
    # V5 distractor pairing (same noun in D16 vs E16d)
    dmap={q['noun']:i for i,q in enumerate(qs) if q['band']=='D16'}
    emap={q['noun']:i for i,q in enumerate(qs) if q['band']=='E16d'}
    shared=sorted(set(dmap)&set(emap))
    v5=None
    if shared:
        vd=np.array([1.0 if correct[dmap[w]] else 0. for w in shared]);ve=np.array([1.0 if correct[emap[w]] else 0. for w in shared])
        bs=np.zeros(spec['bootstrap'],np.float32)
        for b in range(spec['bootstrap']):
            pick=rng.integers(0,len(shared),len(shared))
            bs[b]=(vd[pick]-ve[pick]).mean()
        v5=dict(n=len(shared),d_minus_e=boot_ci(bs))
    # confusion structure on wrong taught rows
    wrong=tfree&(~correct)
    def col_of(x):
        for j in range(len(cids)):
            if int(x) in cids[j]: return j
        return -1
    conf=np.zeros(len(COLORS)+1,np.int64)
    for x in TOP[wrong]:
        conf[col_of(int(x))]+=1
    # token-count strata (report only)
    strata={}
    for nt in (1,2,3,4):
        s=tfree&correct&(ntok==nt)
        st_=tfree&(ntok==nt)
        if st_.sum()>10:
            strata[f'{nt}tok']=dict(acc=float(correct[st_].mean()),n=int(st_.sum()))
    # availability gate
    gsel=np.flatnonzero(band=='Greal')
    avail=float(correct[gsel].mean()) if len(gsel) else 0.
    a0=float(correct[np.flatnonzero(band=='A0')].mean())
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==C and tech['repeat_equal'])
    # verdict tree
    import math
    mde=round((1.959964+0.841621)/math.sqrt(max(1,accs['C4']['groups'])),3)
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif avail<th['avail']:
        verdict=dict(verdict='BASELINE-WEAK（可用性门）',next_step='真实物体先验不可用；查读出口径')
    elif acc_c4<th['v1_fail']:
        verdict=dict(verdict='IN-CONTEXT-FAIL',next_step='上下文教学不能写入颜色指针；与权重内记忆无关，如实分开报告')
    else:
        decay=-float(delta_cap['mean'])  # accuracy drop from B1 to F64
        lab=('POINTER-NEAR-INDEPENDENT' if decay<=th['cap_indep'] else
             'PARTIAL-INTERFERENCE' if decay<=th['cap_strong'] else 'STRONG-INTERFERENCE')
        v3tag='SHARED-TABLE' if v3_pass else 'DEVICE-DIFFERENT（线索）'
        head='IN-CONTEXT-WEAK：' if acc_c4<th['v1_acc'] else ''
        verdict=dict(verdict=f'{head}{lab} + {v3tag}',
            next_step=('共享表+可加指针行为级闭环：指针近独立寻址且新物体颜色落在预训练同款共享方向表' if (lab=='POINTER-NEAR-INDEPENDENT' and v3_pass and not head)
                else '按 δ_cap 与 V3 附注解读；STRONG-INTERFERENCE 指针竞争需容量模型'))
    conclusion=dict(schema='unaided-colour-cap-glm9-scale.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        bands=J({nm:dict(**accs[nm],ci=dict(lo=float(np.quantile(draws[nm][0],.025)),hi=float(np.quantile(draws[nm][0],.975)))) for nm in accs}),
        acc_c4=acc_c4,v1_pass=bool(acc_c4>=th['v1_acc']),delta_cap=J(delta_cap),v2_label=lab if tech_ok and avail>=th['avail'] and acc_c4>=th['v1_fail'] else None,
        proj=dict(acc=proj_acc,rand=proj_rand,diff=J(proj_diff),pass_=bool(v3_pass),probe_layer=max(spec['probe_layers'])),
        v4_position=dict(first=v4[0],mid=v4[1],last=v4[2],spread=round(max(v4)-min(v4),4)) if dsel.size else None,
        v5_distractor=J(v5),confusion=J(conf.tolist()),token_strata=J(strata),
        a0_rate=a0,greal_rate=avail,mde_delta_cap=mde,verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-47/51 random-direction anchor seed-decoupled; R-MET-49 degenerate guard via boot_ci; group-clustered bootstrap (D7/D14). ANALYSIS-PATCH: 原冻结 analyse 的行序断言（packet-order==question-order）与 build_material 的档位生成顺序不一致（A0 后置）而中止；本 conclusion 由修正版 analyse 生成（按 case_id 重排 scan-raw 行序，唯一行为差异），修正代码留档 test-analysis-patch.py（role reproducibility）。')
    prof=['# CAP GLM4-9B 容量标度剖面','',f"各档 acc："+
        ' '.join(f"{nm}={accs[nm]['acc']:.3f}(n={accs[nm]['n']})" for nm in accs),
        f"A0 伪词先验色词率={a0:.3f}  Greal 真实先验={avail:.3f}",
        f"δ_cap(acc F64−B1)={delta_cap['mean']:.3f} [{delta_cap['lo']:.3f},{delta_cap['hi']:.3f}] p={delta_cap['p']:.4f}",
        f"投影复用(答对行): proj={proj_acc:.3f} rand={proj_rand:.3f} diff={proj_diff['mean']:.3f} (p={proj_diff['p']:.4f}) pass={v3_pass}",
        f"V4 位置三分位 D16: {v4}",
        f"V5 干扰档 D→E: {v5}",
        f"混淆分布(答错行各色计数): {conf.tolist()}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'cap-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),noun=str(q['noun']),band=str(q['band']),group=int(q['group']),pos_in_teach=int(q['pos_in_teach']),
                taught=int(taught[i]),top=int(TOP[i]),top_is_taught=bool(correct[i]),top_is_colour=bool(is_col[i]),
                prob=round(float(raw['prob'][i]),5),
                proj_top_l39=int(PROJ[i,l39].argmax()),proj_rand_top_l39=int(PROJR[i,l39].argmax()))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def synth_meta(sizes):
    """Synthetic question metadata aligned with BANDS; sizes = {band:(groups,gsize)}."""
    rows=[];gid=0
    rng=np.random.default_rng(99)
    for band,(ng,gz) in sizes.items():
        if band=='Greal':
            for g in range(ng):
                rows.append(dict(case_id=f'S{gid}',noun=f'w{gid}',band=band,group=g,pos_in_teach=0,taught=int(rng.integers(0,11)),n_tok=1));gid+=1
            continue
        for g in range(ng):
            for k in range(gz):
                rows.append(dict(case_id=f'S{gid}',noun=f'w{gid}',band=band,group=g,pos_in_teach=k,
                    taught=(int(rng.integers(0,11)) if gz==1 else k%11),n_tok=1));gid+=1
    return rows


def selftest():
    spec=provisional_spec()
    ch=spec['choices'];assert len(ch)==11 and all(ids for ids in ch)
    assert len({i for ids in ch for i in ids})==sum(len(ids) for ids in ch),'colour token sets must be disjoint'
    rows=build_material(OUT/'questions.jsonl.selftest')
    assert len(rows)==TOTAL_CASES
    bands={}
    for r in rows: bands[r['band']]=bands.get(r['band'],0)+1
    assert bands==dict(A0=64,B1=64,C4=128,D16=256,E16d=256,F64=512,Greal=40),bands
    assert max(len(r['input_ids']) for r in rows)<=WIDTH_MAX
    pw=[r['noun'] for r in rows if r['band'] in ('A0','B1','C4','D16','F64')]
    assert len(set(pw))==len(pw),'pseudowords must be disjoint across bands'
    (OUT/'questions.jsonl.selftest').unlink()
    # synthetic decision scenarios (small band sizes; analyse must not hardcode counts)
    sizes=dict(A0=(4,1),B1=(8,1),C4=(8,4),D16=(4,16),E16d=(4,16),F64=(4,8),Greal=(8,1))
    n=sum(ng*z for ng,z in sizes.values())
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        qs=synth_meta(sizes)
        top=np.zeros(n,np.int64);proj=np.zeros((n,len(PROBE_LAYERS),11),np.float32);projr=np.zeros_like(proj);prob=np.full(n,.9,np.float32)
        rng=np.random.default_rng(7)
        p_acc=dict(scalable=dict(A0=.10,B1=.90,C4=.85,D16=.82,E16d=.80,F64=.80,Greal=.85),
                   interfere=dict(A0=.10,B1=.90,C4=.85,D16=.55,E16d=.50,F64=.30,Greal=.85),
                   incontext=dict(A0=.10,B1=.30,C4=.30,D16=.25,E16d=.25,F64=.20,Greal=.85),
                   device=dict(A0=.10,B1=.85,C4=.85,D16=.82,E16d=.80,F64=.80,Greal=.85),
                   degenerate=dict(A0=.10,B1=1.,C4=1.,D16=1.,E16d=1.,F64=1.,Greal=.85))[scenario]
        proj_ok=scenario not in ('device',)
        proj_teach=proj_ok  # only the device scenario breaks projection reuse
        for i,q in enumerate(qs):
            p=p_acc[q['band']]
            hit=(i%10)<int(round(p*10))  # deterministic per-row hit pattern (exact band accuracy)
            if q['taught']>=0:
                top[i]=int(ch[int(q['taught'])][0]) if hit else int(ch[(int(q['taught'])+3)%11][0])
                if proj_ok:
                    fav=ch[int(q['taught'])][0] if proj_teach else ch[(int(q['taught'])+5)%11][0]
                    proj[i]=0.1*np.ones(11,np.float32)
                    j=[c[0] for c in ch].index(fav);proj[i,:,j]=0.9
                    projr[i]=0.1*np.ones(11,np.float32)
                    jr=[c[0] for c in ch].index(ch[(int(q['taught'])+7)%11][0]);projr[i,:,jr]=0.35
            else:
                top[i]=int(ch[i%11][0])
        tech=dict(bands=[b for b in BANDS],smoke=False,packets=len(BANDS),rows=n,seconds=1.,roundtrip_exact=n,roundtrip_total=n,
            repeat_equal=True,repeat_max_abs=0.,smoke_rows=n,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',top=top,prob=prob,scores=np.zeros((n,11),np.float32),
            proj=proj.astype(np.float16),proj_rand=projr.astype(np.float16),case_ids=np.array([q['case_id'] for q in qs]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs)
    got={s:build(s)['verdict']['verdict'] for s in ('scalable','interfere','incontext','device','degenerate')}
    assert got['scalable']=='POINTER-NEAR-INDEPENDENT + SHARED-TABLE',got
    assert got['interfere']=='STRONG-INTERFERENCE + SHARED-TABLE',got
    assert got['incontext']=='IN-CONTEXT-FAIL',got
    assert 'DEVICE-DIFFERENT' in got['device'] and 'POINTER-NEAR-INDEPENDENT' in got['device'],got
    assert 'POINTER-NEAR-INDEPENDENT' in got['degenerate'],got
    print(json.dumps(dict(selftest='ok',bands=bands,verdicts=got,probe_layers=list(PROBE_LAYERS)),ensure_ascii=False),flush=True)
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
        save(work/'conclusion.json',conclusion);keep('cap-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','cap-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','cap-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=2400,check=True)
    spec=provisional_spec()
    first={}
    for p in packets(lines(OUT/'questions.jsonl')):
        if p['band'] not in first: first[p['band']]=p
    qs=[q for b in BANDS for q in first[b]['rows']]  # same subset acquire ran (one packet per band)
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),bands=len(BANDS),cases=conclusion['base'] if False else sum(1 for q in qs),
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(bands=len(BANDS),cases=sum(1 for q in qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='CAP GLM4-9B 容量标度技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=2400,check=True)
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
