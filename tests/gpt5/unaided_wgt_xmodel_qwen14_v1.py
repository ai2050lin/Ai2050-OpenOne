"""Step W4: magnitude-axis cross-model E3 on Qwen3-14B, third model point (W-line follow-up).

W1 (AXIS-MONOTONE both attrs) + W2/W2b (PARTIAL-STEERABLE) held on GLM4-9B; W3
(CROSS-MODEL-TRANSFERRED) held on Qwen3-4B. This run tests the mechanism family on the
third model point Qwen3-14B (40L/5120/GQA 40-8/full rotary/UNTIED head, 3.5x params):
E1 = held-out rank axis (W1 gates verbatim) plus E2 = injection steerability at
preregistered primaries (size L20 / weight L24, same layer numbers as GLM since both are
40 layers; dose 6 + rand 16 each) and probe at L28. Directions rebuilt in-run from band-B
residuals (W1 recipe verbatim, never transported across models). Both conditions jointly
required for CROSS-MODEL-TRANSFERRED (E3, third point). Conclusion words capped per
D10/D22.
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
PARENT=RESULT/'unaided_wgt_peakinject_glm9_v1'
QWENDL=REPO/'models/hf/Qwen3-14B'
OUT=RESULT/'unaided_wgt_xmodel_qwen14_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_wgt_xmodel14_smoke_v1'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_wgt_xmodel14_selftest_v1'
REH=REPO/'tests/gpt5_temp/unaided_wgt_xmodel14_rehearsal_v1'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-wgt-xmodel-qwen14.v1'
RUN='unaided-wgt-xmodel-qwen14-v1'
SEED=2026120614
BOOT=2000
LAYERS=40
WIDTH_MAX=96
TOTAL_CASES=240
CAP=12000
BATCH=16
NOUNS=('ant','bee','moth','fly','spider','snail','sparrow','mouse','frog','squirrel',
       'rabbit','pigeon','owl','hedgehog','cat','dog','goat','sheep','fox','wolf',
       'leopard','pig','deer','lion','tiger','horse','cow','donkey','camel','bison',
       'moose','bear','shark','dolphin','rhino','hippo','giraffe','elephant','walrus','whale')
WGT_SWAP={'dolphin':31,'moose':32,'bear':33,'shark':34,'giraffe':36,'hippo':37}
WORDS=('big','small','heavy','light')
PAIR=dict(size=('big','small'),weight=('heavy','light'))
ATTRS=('size','weight')
DOSE_ALPHAS=(-4,-2,-1,1,2,4)
ALPHA_GRID=(-4,-2,-1,0,1,2,4)
N_RAND=8
RAND_ALPHAS=(-2,2)
DOSE_LAYERS=dict(weight=(20,24),size=(20,24))
RAND_LAYERS=dict(weight=(20,24),size=(20,24))
PRIMARY=dict(weight=24,size=20)
PROBE_LAYERS=dict(weight=(28,),size=(28,))
PROBE_ALPHAS=(-2,2)
THRESHOLDS=dict(alpha=.05,avail=.75,base_fail=.60,t1_rho=.80,t2_abs=.30,t2_rand_mult=3.0,
    t3_flip=.30,deg_sigma=1e-8,axis_strong=.40,axis_partial=.25,sign_strong=.70,sign_partial=.65)
MATERIAL_TAG='unaided-wgt-xmodel-qwen14.material.v1'
RAND_SEED_TAG='wgt-peakinject-random|not-'+MATERIAL_TAG
RULE=dict(
 question='(Q1 主判) 「连续量属性=幅度轴+每物体一标量」机制族已获 E3 级跨模型证据（GLM4-9B + Qwen3-4B，W3）。W4 检验第三模型点 Qwen3-14B（40 层/hidden 5120/GQA 40-8/全旋转/untied head，参数 3.5x 于 4B）上是否同样成立：E1=held-out 排序幅度轴存在（W1 门逐字：rho_ho>=max(0.40,null_q95)、p_perm<0.05、sign>=0.70、D15 扣共同分量）；E2=主判层位（size L20/weight L24）注入可操纵（T1/T2/T3，W2b 门逐字）。两条件同时成立→CROSS-MODEL-TRANSFERRED（E3 第三点）。(Q2 次级) 深度换算检验：14B 与 GLM 同为 40 层，换算退化为主判同层号（GLM L20=50%/L24=60%）；probe L28(70%) 探测级。',
 material='与 W 线同源生成器（40 常识名词/预注册序位/同模板，MATERIAL_TAG=unaided-wgt-xmodel-qwen14.material.v1 区分 case_id）。模型快照 models/hf/Qwen3-14B（BF16/40 层/hidden 5120/intermediate 17408/GQA 40-8/全旋转/tie_word_embeddings=false 不 tied）；新引擎 tests/glm5/kv_bf_qwen14.py（镜像 W3 引擎同一实现路径，仅换快照配置与 untied 差异，embed/norm/lm_head 三者独立 assign-load + untied 断言）。R-MET-52 官方对照门：RTX 5080 16GB 不能整载 27.5GB bf16，官方参考改分块逐层驱动（官方 meta 模型逐层 assign 官方权重+官方层 forward，CPU bf16，RAM 峰值约 5GB），门=单 prompt top-token 一致+逐层 hidden 等价（累积 bf16 容差 <0.5）+pad/无 pad 双配置。B 档（方向重算，80 题）抓末位残差全 40 层 fp16；方向在 Qwen3-14B 残差上按 W1 配方重建，不跨模型搬运向量。A 档（注入靶，160 题）模板同 W1/W2b/W3；held-out=偶数序位（D17/D24）。tokenizer roundtrip 实测校验（40/40+四词变体+词集无交）。',
 layout='批 16 右对齐 pad（宽<=96）。先跑 B 档算方向/sigma，再按属性跑 A 档。注入=末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。臂/属性：dose 6@L20 + dose 6@L24 + rand 8x{±2}@L20 + rand 8x{±2}@L24 + probe 2@L28 = 46 臂；两属性 92 臂 + base。无 sweep（峰层位已由 W2/W2b/W3 测得，主判同 GLM 层号）。',
 arms='R-MTH-37：每臂显式记录 (attr,layer,alpha,kind,di) 字段；analyse 断言 dose 层位集合==DOSE_LAYERS、rand 层位∈RAND_LAYERS 且含 di、probe 层位==PROBE_LAYERS、每层 dose alpha 集完整；臂差异断言（dose/rand/probe 臂 max|Delta|>1e-6）。技术门=roundtrip 全量逐位 + base 批与 dose(+2) 批 repeat 逐位相等。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。',
 endpoints='gap(row,arm)=max_logit(高档词 id 集)-max_logit(低档词 id 集)（W1 强制二选一口径，R-MET-50）；Delta gap=gap(arm)-gap(base)。flip(+2→高档)=held-out 低档物体中 winner 变高档词比例；flip(-2→低档) 对称。退化守卫（R-MET-49）：sigma_l<1e-8 → 该层位强制 NOT-STEERABLE 并标 degenerate。',
 gates='E1（每属性，W1 门逐字）：L*=|rho_der| 最大层（仅用 derivation 选层）；rho_ho(L*)>=max(0.40,null_q95) 且 p_perm<0.05 且 sign acc>=0.70 → AXIS-MONOTONE；rho>=0.25 门为 AXIS-PARTIAL；否则 NO-AXIS。E2（每 dose 层位）：T1 rho>=0.80；T2 Delta gap(+2)>=max(0.30,3x rand@同层位 |alpha|=2 中位)；T3 flip(+2)>=0.30 且 flip(-2)>=0.30；层位级判决只用该层位自身 rand 对照。probe L28 仅报告 Delta gap(±2)，不入主判。',
 main='E3 合并规则（预注册固定，同 W3）：CROSS-MODEL-TRANSFERRED=两属性 AXIS-MONOTONE ∧ 两属性主判层位（size L20/weight L24）∈{DIRECTION-,PARTIAL-STEERABLE}；PARTIAL-TRANSFER=恰一属性 AXIS-MONOTONE ∧ 该属性主判层位可操纵；NOT-TRANSFERRED=其余（W 线 E 集+1）。次级层位（size L24/weight L20）同规格判据作对冲，不入主判但如实报告。',
 verdict='1 技术门败→TECH-FAIL。2 可用性门：base 强制二选一 acc<0.60/属性→BASELINE-WEAK（注入结果只作线索附注）。3 退化→该属性 NOT-STEERABLE（R-MET-49）。4 主判按 E3 合并规则；NOT-TRANSFERRED→定位断裂级（E1 轴不存在 vs E2 不可操纵）。V3 混杂 rho(Delta gap,rank)@主判层位+2；V4 base acc 报告（描述性，跨模型不设等值假设）；V5 rho_der 全层曲线（D25）。引擎对照门败→引擎诊断（R-MET-52），修复重走 freeze。',
 power='held-out n=20/属性（低档 10）：T3 flip 0.30↔二项单侧 p≈0.18，靠 T1/T2 联合门补（同 W2/W2b/W3）；E1 置换检验 BOOT=2000。预算：初版估算 2400 s 被首排练否证（臂单价实测 ~90 s/臂 vs 估算 ~24 s，超 3.8×；14B 每层 0.85 GB 动态加载主导臂成本），按实测重估总时长 ≈ 92×90 + B/base ≈ 9100 s，CAP 12000 s（R-MTH-40 重冻结）。',
 scope='单模型单快照（Qwen3-14B BF16）；英文材料；E3 结论词上限：「幅度轴机制族在 GLM4-9B、Qwen3-4B、Qwen3-14B 三模型间成立/不成立」，禁推广到一切 LLM 或一切连续量属性（D10/D22）。Q6-B 边界同 W1/W2/W2b/W3。')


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


def ranks_table():
    size={n:i+1 for i,n in enumerate(NOUNS)}
    weight=dict(size)
    for n,r in WGT_SWAP.items():
        weight[n]=r
    assert sorted(weight.values())==list(range(1,41))
    return size,weight


def art(noun):
    return 'an' if noun[0] in 'aeiou' else 'a'


def word_choices():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(QWENDL/'tokenizer.json'))
    vocab=tok.get_vocab()
    out={}
    for w in WORDS:
        ids=sorted(v for k2,v in vocab.items() if k2.lstrip('Ġ▁ ').lower()==w)
        assert ids,f'no token id for word {w}'
        out[w]=ids
    allsets=[set(v) for v in out.values()]
    for i in range(len(allsets)):
        for j in range(i+1,len(allsets)):
            assert not (allsets[i]&allsets[j]),f'word token sets overlap: {WORDS[i]}/{WORDS[j]}'
    return out


def build_material(dest):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(QWENDL/'tokenizer.json'))
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    szr,wr=ranks_table()
    rows=[]
    for noun in NOUNS:
        assert tok.decode(tok.encode(noun).ids)==noun,f'tokenizer roundtrip failed: {noun}'
        assert len(tok.encode(noun).ids)<=6
    for noun in NOUNS:
        for a in ATTRS:
            for o in (0,1):
                pair=PAIR[a];w1,w2=(pair if o==0 else (pair[1],pair[0]))
                pole=pair[0] if ((szr if a=='size' else wr)[noun]>=21) else pair[1]
                prompt=f'Q: Is {art(noun)} {noun} {w1} or {w2}?\nA: {art(noun).capitalize()} {noun} is'
                case_id=hashlib.sha256(f'{MATERIAL_TAG}|A|{noun}|{a}|{o}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,id=len(rows),noun=noun,band='A',attr=a,order=o,
                    expected=pole,size_rank=szr[noun],weight_rank=wr[noun],n_tok=len(tok.encode(prompt).ids),
                    case_id=case_id,prompt=prompt,input_ids=tok.encode(prompt).ids))
            prompt=f'The {a} of {art(noun)} {noun} is'
            case_id=hashlib.sha256(f'{MATERIAL_TAG}|B|{noun}|{a}'.encode()).hexdigest()[:12]
            rows.append(dict(source=MATERIAL_TAG,id=len(rows),noun=noun,band='B',attr=a,order=0,
                expected='',size_rank=szr[noun],weight_rank=wr[noun],n_tok=len(tok.encode(prompt).ids),
                case_id=case_id,prompt=prompt,input_ids=tok.encode(prompt).ids))
    assert len(rows)==TOTAL_CASES,rows
    assert len({r['case_id'] for r in rows})==TOTAL_CASES
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def arm_list():
    """Global arm table (R-MTH-37). Layers preregistered (W3 depth conversion); no sweep (W2/W2b measured peaks)."""
    arms=[]
    for a in ATTRS:
        for l in DOSE_LAYERS[a]:
            for al in DOSE_ALPHAS:
                arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='dose',di=-1))
        for l in RAND_LAYERS[a]:
            for j in range(N_RAND):
                for al in RAND_ALPHAS:
                    arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='rand',di=j))
        for l in PROBE_LAYERS[a]:
            for al in PROBE_ALPHAS:
                arms.append(dict(attr=a,layer=int(l),alpha=float(al),kind='probe',di=-1))
    assert len(arms)==sum(len(DOSE_LAYERS[a])*len(DOSE_ALPHAS)+len(RAND_LAYERS[a])*N_RAND*len(RAND_ALPHAS)+len(PROBE_LAYERS[a])*len(PROBE_ALPHAS) for a in ATTRS)
    return arms


def packets(qs):
    out=[]
    for band in ('B','A'):  # B first: directions must exist before A injections
        rows=[q for q in qs if q['band']==band]
        assert rows,band
        for i in range(0,len(rows),BATCH):
            chunk=rows[i:i+BATCH]
            out.append(dict(band=band,rows=chunk,real=len(chunk),width=max(len(q['input_ids']) for q in chunk)))
    return out


def dependencies():
    names=['tests/glm5/kv_bf_qwen14.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py',
           'research/gpt5/docs/WGT_XMODEL_QWEN14_E3_PREREG_v1.md',
           'research/gpt5/docs/WGT_PEAKINJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_INJECT_GLM9_E2_PREREG_v1.md',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    pw=module.achieved_power(80,.20,.25) if hasattr(module,'achieved_power') else None
    return dict(behavior=dict(unit='band-A rows per attribute (n=80)',p0=.50,gate=.60,
        power=round(pw,3) if pw is not None else None),
        injection=dict(unit='held-out rows per attribute (n=20)',stat='T1 rho / T2 delta-gap / T3 flip',
        note='T3 flip 0.30 with n=10 low-pole rows: binomial one-tailed p~0.18; joint T1+T2 gate carries the decision'),
        check=module.check_phase(.25,80,.25) if hasattr(module,'check_phase') else None)


def provisional_spec():
    szr,wr=ranks_table()
    return dict(nouns=list(NOUNS),ranks={n:dict(size=szr[n],weight=wr[n]) for n in NOUNS},
        attrs=list(ATTRS),pairs={k:list(v) for k,v in PAIR.items()},batch=BATCH,seed=SEED,
        alphas=list(DOSE_ALPHAS),alpha_grid=list(ALPHA_GRID),n_rand=N_RAND,layers=LAYERS,
        dose_layers=J(DOSE_LAYERS),rand_layers=J(RAND_LAYERS),primary=J(PRIMARY),
        thresholds=THRESHOLDS,choices=word_choices(),power=power(),
        material_source=dict(model='Qwen3-14B',model_snapshot=snapshot(QWENDL),
            tokenizer_sha256=file_sha(QWENDL/'tokenizer.json'),
            direction='W1 recipe verbatim: per-attribute per-layer derivation-half high-vs-low residual difference, unit-normalized; sigma = derivation projection std'))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','注入'),('q','幅度'),('q','重量'),('q','steering'),('q','Qwen')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    try:
        rec=Path(read(PARENT/'run-location.json')['record'])
        parents['CAP '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['CAP local']=dict(sha256=file_sha(PARENT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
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
    old=read(PARENT/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==TOTAL_CASES and max(len(q['input_ids']) for q in qs)<=WIDTH_MAX
    assert all(file_sha(QWENDL/n)==v for n,v in snapshot_files(QWENDL).items())
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_bands=['A','B'])
    plan=old|dict(title='W线W4：幅度轴跨模型Qwen3-14B E3——第三模型点复测',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设 CROSS-MODEL-TRANSFERRED（第三模型点）：Qwen3-14B 上两属性 AXIS-MONOTONE（E1）∧ 主判层位（size L20/weight L24，同 GLM 层号）可操纵（E2）。备择一 仅一属性成立→PARTIAL-TRANSFER；备择两 均不成立→NOT-TRANSFERRED（E 集+1）；备择三 TECH-FAIL/退化/BASELINE-WEAK。',
        alternatives='roundtrip/repeat 技术门失败；base 行为不过 0.60 门；sigma 退化；held-out 轴不超置换零分布；注入效应不超随机方向零分布；符号不对称。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-wgt-xmodel-qwen14',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(QWENDL/'tokenizer.json'),model_snapshot=snapshot(QWENDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(QWENDL),tokenizer_sha256=file_sha(QWENDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch='per-band 16',width='dynamic per-packet pad (<=96)',greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','residual_all_layers','injected_forwards'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=TOTAL_CASES,width_max=WIDTH_MAX,bands=2,power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(QWENDL)==acq['model_snapshot'] and file_sha(QWENDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    assert st['seconds']<CAP*0.8,f'smoke wall {st["seconds"]}s leaves no budget headroom'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['cases']>0 and (REH/'wgt-xmodel-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='WGT_XMODEL_QWEN14_E3_PREREG_v1 的预注册执行：幅度轴跨模型 E3 第三模型点（Qwen3-14B 表征扫描 + 主判层位注入；dose 6@L20/L24 + rand 16@L20/L24 + probe 2@L28 ×两属性 = 92 臂；主判层位 size L20/weight L24 跑完整 T1/T2/T3 + E1 轴判据）。中心无同口径运行（方法键与关键词查重）。',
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


def forward(model,c,n,lay=None,delta=None):
    t=model.t
    xb=c['x'].cuda();ang=model.rope(c['x'].cuda(),c['position']);mask=c['mask']
    for b in range(LAYERS):
        if b==lay and delta is not None:
            xb[:n,-1:]= (xb[:n,-1:].float()+delta[None,None,:]).to(xb.dtype)
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask)  # engine returns merged (n,seq,q_dim); q_dim 5120 == hidden 5120 for 14B (keep generic merge)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            xb=p+layer.mlp.down_proj(a)
    return xb


def choice_scores(model,xb,n,spec):
    ch=spec['choices']
    bf=model.logits(xb[:n,-1]).float()
    sc=np.stack([bf[:,ch[w]].max(-1).values.cpu().numpy() for w in WORDS],1)
    top=bf.argmax(-1).cpu().numpy()
    return sc.astype(np.float32),top


def build_dirs(RES,rank_a):
    """W1 recipe verbatim. RES (nB,L,D); rank_a (nB,). Returns dirs (L,D) unit, sigmas (L,), rho_der (L,), lstar."""
    nB,L,D=RES.shape
    der=np.flatnonzero(rank_a%2==1)
    med=float(np.median(rank_a[der]))
    hi=der[rank_a[der]>med];lo=der[rank_a[der]<med]
    dirs=np.zeros((L,D),np.float32);sigmas=np.zeros(L);rho_der=np.zeros(L);zero=np.zeros(L,bool)
    for l in range(L):
        d=RES[hi,l].mean(0)-RES[lo,l].mean(0)
        nrm=float(np.linalg.norm(d))
        if nrm<1e-8:
            zero[l]=True;continue
        dirs[l]=d/nrm
        proj=RES[der,l]@dirs[l]
        sigmas[l]=float(proj.std())
        rho_der[l],_=spearman(proj,rank_a[der])
    lstar=int(np.argmax(np.abs(rho_der)))
    return dirs,sigmas,rho_der,lstar,zero


def run_b_packet(model,packet,spec,repeat,index,total,start,progress):
    n=packet['real'];rows=packet['rows']
    c=setup(model,rows,packet['width'])
    xb=c['x'].cuda();ang=model.rope(xb,c['position']);mask=c['mask']
    resl=[]
    for b in range(LAYERS):
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask)  # engine returns merged (n,seq,q_dim); q_dim 5120 == hidden 5120 for 14B (keep generic merge)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            xb=p+layer.mlp.down_proj(a)
        resl.append(xb[:n,-1].float().cpu().numpy().astype(np.float16))
        if b==0 or b%10==9:
            progress(f'B packet {index+1}/{total} ({n} rows)',b+1,LAYERS,start,model)
    sc,top=choice_scores(model,xb,n,spec)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(QWENDL/'tokenizer.json'))
    rt=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n))
    out=dict(info=dict(band='B',n=n,width=packet['width'],case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(rt)),
        top=top,res=np.stack(resl,1),scores=sc)
    if repeat:
        c2=setup(model,rows,packet['width'])
        xb2=forward(model,c2,n)
        sc2,_=choice_scores(model,xb2,n,spec)
        out['info']=out['info']|dict(repeat_equal=bool(np.array_equal(sc2,sc)),repeat_max_abs=float(np.abs(sc2-sc).max()))
    return out


def run_a_group(model,rows,spec,arms,delta_of,repeat,start,progress,tag):
    """rows: band-A rows of one attribute. arms: arm dicts for this attribute (global indices)."""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(QWENDL/'tokenizer.json'))
    n=len(rows)
    base_scores=np.zeros((n,len(WORDS)),np.float32);base_top=np.zeros(n,np.int64)
    rt=0;base_rep=None
    for i in range(0,n,BATCH):
        chunk=rows[i:i+BATCH]
        c=setup(model,chunk,max(len(q['input_ids']) for q in chunk))
        xb=forward(model,c,len(chunk))
        sc,top=choice_scores(model,xb,len(chunk),spec)
        base_scores[i:i+len(chunk)]=sc;base_top[i:i+len(chunk)]=top
        rt+=sum(tok.decode(chunk[j]['input_ids'])==chunk[j]['prompt'] for j in range(len(chunk)))
        if repeat and i==0:
            c3=setup(model,chunk,max(len(q['input_ids']) for q in chunk))
            xb3=forward(model,c3,len(chunk))
            sc3,_=choice_scores(model,xb3,len(chunk),spec)
            base_rep=dict(base_repeat_equal=bool(np.array_equal(sc3,sc)),base_repeat_max_abs=float(np.abs(sc3-sc).max()))
        progress(f'{tag} base {i+len(chunk)}/{n}',LAYERS,LAYERS,start,model)
    n_arms=len(arms)
    arm_scores=np.zeros((n_arms,n,len(WORDS)),np.float32)
    arm_valid=np.zeros((n_arms,n),bool)
    arm_rep=None
    for ai,arm in enumerate(arms):
        delta=delta_of(arm)
        assert delta is not None,f'arm {ai} has no delta'
        lay=int(arm['layer']);al=float(arm['alpha'])
        for i in range(0,n,BATCH):
            chunk=rows[i:i+BATCH]
            c=setup(model,chunk,max(len(q['input_ids']) for q in chunk))
            xb=forward(model,c,len(chunk),lay=lay,delta=delta)
            sc,_=choice_scores(model,xb,len(chunk),spec)
            arm_scores[ai,i:i+len(chunk)]=sc;arm_valid[ai,i:i+len(chunk)]=True
            if ai==0 and i==0 and repeat:
                c3=setup(model,chunk,max(len(q['input_ids']) for q in chunk))
                xb3=forward(model,c3,len(chunk),lay=lay,delta=delta)
                sc3,_=choice_scores(model,xb3,len(chunk),spec)
                arm_rep=dict(arm_repeat_equal=bool(np.array_equal(sc3,sc)),arm_repeat_max_abs=float(np.abs(sc3-sc).max()))
        progress(f'{tag} arm {ai+1}/{n_arms} ({arm["kind"]} L{lay} a{al})',LAYERS,LAYERS,start,model)
    rep_info=dict(repeat_equal=bool(base_rep and arm_rep and base_rep['base_repeat_equal'] and arm_rep['arm_repeat_equal']),
        repeat_max_abs=max(base_rep['base_repeat_max_abs'] if base_rep else 0.,arm_rep['arm_repeat_max_abs'] if arm_rep else 0.))
    if base_rep: rep_info=rep_info|base_rep
    if arm_rep: rep_info=rep_info|arm_rep
    return dict(base_scores=base_scores,base_top=base_top,arm_scores=arm_scores,arm_valid=arm_valid,
        rows=rows,rep_info=rep_info,roundtrip_exact=rt)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen14 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    packs=packets(qs)
    tech=[];start=monotonic()
    b_res={};a_groups={};arm_meta=[]
    print(f'Loading BF16 Qwen3-14B engine; {len(packs)} packets; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # ---- band B: residuals -> directions (W1 recipe) ----
            b_packs=[p for p in packs if p['band']=='B']
            for index,packet in enumerate(b_packs):
                tick=monotonic()
                out=run_b_packet(model,packet,spec,repeat=(index==0),index=index,total=len(packs),start=start,progress=progress)
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                for i,q in enumerate(packet['rows']):
                    b_res[q['case_id']]=(q['attr'],q['size_rank'],q['weight_rank'],out['res'][i])
            # direction construction
            cids=sorted(b_res);attr_b=np.array([b_res[c][0] for c in cids])
            dirs={};sigmas={};rho_der={};lstar={};zero={}
            D=int(b_res[cids[0]][3].shape[-1])  # hidden width (5120); shape[0] is the layer count (R-MET-48 rehearsal catch)
            for a in ATTRS:
                sel=[i for i,c in enumerate(cids) if attr_b[i]==a]
                RES=np.stack([b_res[cids[i]][3] for i in sel]).astype(np.float32)
                rank=np.array([b_res[cids[i]][1] if a=='size' else b_res[cids[i]][2] for i in sel],float)
                dirs[a],sigmas[a],rho_der[a],lstar[a],zero[a]=build_dirs(RES,rank)
                assert not zero[a][lstar[a]],f'{a} L* direction degenerate (R-MET-49)'
            arms=arm_list()
            rand_rng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_SEED_TAG.encode()).digest()[:8],'little'))
            rand_dirs={a:rand_rng.normal(size=(N_RAND,D)).astype(np.float32) for a in ATTRS}
            for a in ATTRS:
                rand_dirs[a]/=np.linalg.norm(rand_dirs[a],axis=1,keepdims=True)
            def delta_of(arm):
                a=arm['attr'];l=int(arm['layer']);al=float(arm['alpha'])
                if arm['kind']=='rand':
                    d=rand_dirs[a][int(arm['di'])]
                else:
                    d=dirs[a][l]
                    assert np.linalg.norm(d)>0,f'{a} L{l} zero direction'
                sig=float(sigmas[a][l])
                assert sig>=THRESHOLDS['deg_sigma'],f'{a} L{l} sigma degenerate (R-MET-49)'
                return t.tensor((al*sig*d).astype(np.float32),device='cuda')
            arm_meta=[J(x) for x in arms]
            # ---- band A: base + injected arms per attribute ----
            qs_a=[q for q in qs if q['band']=='A']
            aidx={a:[q for q in qs_a if q['attr']==a] for a in ATTRS}
            for a in ATTRS:
                tick=monotonic()
                arms_a=[(gi,arm) for gi,arm in enumerate(arms) if arm['attr']==a]
                got=run_a_group(model,aidx[a],spec,[arm for _,arm in arms_a],
                    delta_of,repeat=True,start=start,progress=progress,tag=a)
                seconds=monotonic()-tick
                info=dict(band='A',attr=a,n=len(aidx[a]),arms=len(arms_a),
                    case_ids=[q['case_id'] for q in aidx[a]],
                    global_arm_indices=[gi for gi,_ in arms_a],
                    roundtrip_exact=int(got['roundtrip_exact']),
                    seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))|got['rep_info']
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                a_groups[a]=got
            # ---- persist ----
            nA=len(qs_a);a_order=[q['case_id'] for q in qs_a]
            scores=np.zeros((nA,len(WORDS)),np.float32);srow={c:i for i,c in enumerate(a_order)}
            am_sc=np.zeros((len(arms),nA,len(WORDS)),np.float32);am_val=np.zeros((len(arms),nA),bool)
            top=np.zeros(nA,np.int64)
            for a in ATTRS:
                got=a_groups[a]
                arms_gi=[gi for gi,arm in enumerate(arms) if arm['attr']==a]
                for i,q in enumerate(got['rows']):
                    r=srow[q['case_id']];scores[r]=got['base_scores'][i];top[r]=got['base_top'][i]
                for ai,gi in enumerate(arms_gi):
                    for i,q in enumerate(got['rows']):
                        r=srow[q['case_id']]
                        am_sc[gi,r]=got['arm_scores'][ai,i];am_val[gi,r]=got['arm_valid'][ai,i]
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(bands=['A','B'],smoke=smoke,packets=len(tech),rows=TOTAL_CASES,seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(x.get('roundtrip_exact',0) for x in tech),roundtrip_total=TOTAL_CASES,
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x.get('repeat_max_abs',0.) for x in reps] or [0.]),
                arms=len(arms),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),
                lstar=J({a:int(lstar[a]) for a in ATTRS}),sigma_lstar=J({a:round(float(sigmas[a][lstar[a]]),4) for a in ATTRS}),
                per_packet=tech)
            np.savez_compressed(dest/'scan-raw.npz',scores=scores,scores_case_ids=np.array(a_order),top=top,
                arm_scores=am_sc,arm_valid=am_val,
                arm_meta=np.array([json.dumps(x,ensure_ascii=False) for x in arm_meta]),
                res=np.stack([b_res[c][3] for c in cids]).astype(np.float16),res_case_ids=np.array(cids))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def rankdata(x):
    x=np.asarray(x,float);n=len(x)
    order=np.argsort(x,kind='mergesort');ranks=np.empty(n)
    sx=x[order];i=0
    while i<n:
        j=i
        while j+1<n and sx[j+1]==sx[i]: j+=1
        ranks[order[i:j+1]]=(i+j)/2.+1
        i=j+1
    return ranks


def spearman(a,b):
    ra,rb=rankdata(a),rankdata(b)
    if ra.std()<1e-12 or rb.std()<1e-12: return 0.,True
    return float(np.corrcoef(ra,rb)[0,1]),False


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json');th=spec['thresholds'];ch=spec['choices']
    a_order=[str(c) for c in raw['scores_case_ids'].tolist()]
    srow={c:i for i,c in enumerate(a_order)}
    qs_a=[q for q in qs if q['band']=='A']
    assert set(srow)=={q['case_id'] for q in qs_a},'A rows do not cover the question set'
    perm=np.array([srow[q['case_id']] for q in qs_a])  # R-MTH-38: reorder into question-file order
    SCS=raw['scores'].astype(np.float32)[perm]
    AMSC=raw['arm_scores'].astype(np.float32)[:,perm,:]
    AMVAL=raw['arm_valid'][:,perm]
    arms=[json.loads(s) for s in raw['arm_meta'].tolist()]
    assert len(arms)==AMSC.shape[0]==AMVAL.shape[0]
    for arm in arms:  # R-MTH-37: every arm must carry explicit fields
        assert set(arm)>= {'attr','layer','alpha','kind','di'},arm
    # band B residuals -> directions (W1 recipe verbatim, recomputed for analysis)
    res_order={cid:i for i,cid in enumerate(raw['res_case_ids'].tolist())}
    qs_b=[q for q in qs if q['band']=='B']
    assert len(qs_b)==len(raw['res_case_ids']),'res rows do not match band-B questions'
    RES=np.stack([raw['res'][res_order[q['case_id']]] for q in qs_b]).astype(np.float32)
    dirs={};sigmas={};rho_der={};lstar={};zero={}
    for a in ATTRS:
        sel=[i for i,q in enumerate(qs_b) if q['attr']==a]
        rank=np.array([qs_b[i]['size_rank'] if a=='size' else qs_b[i]['weight_rank'] for i in sel],float)
        dirs[a],sigmas[a],rho_der[a],lstar[a],zero[a]=build_dirs(RES[sel],rank)
    # gap per row: high-pole word minus low-pole word (PAIR[a][0] is the high pole)
    attrA=np.array([q['attr'] for q in qs_a]);expA=np.array([q['expected'] for q in qs_a])
    rankA=np.array([q['size_rank'] if q['attr']=='size' else q['weight_rank'] for q in qs_a],float)
    GAP=np.zeros(len(qs_a),np.float32)
    for i,q in enumerate(qs_a):
        i0=WORDS.index(PAIR[q['attr']][0]);i1=WORDS.index(PAIR[q['attr']][1])
        GAP[i]=SCS[i,i0]-SCS[i,i1]
    ho=np.flatnonzero(rankA%2==0)
    # arm grouping + assertions (R-MTH-37)
    def arms_of(a,kind=None):
        return [i for i,arm in enumerate(arms) if arm['attr']==a and (kind is None or arm['kind']==kind)]
    for a in ATTRS:
        dose=arms_of(a,'dose');rnd=arms_of(a,'rand')
        assert len(dose)==len(DOSE_ALPHAS)*len(DOSE_LAYERS[a]),'dose arm count'
        assert sorted(arms[i]['layer'] for i in dose)==sorted([l for l in DOSE_LAYERS[a] for _ in DOSE_ALPHAS]),'dose layers != preregistered (R-MTH-37)'
        assert sorted(arms[i]['alpha'] for i in dose)==sorted(DOSE_ALPHAS*len(DOSE_LAYERS[a]))
        assert len(rnd)==N_RAND*len(RAND_ALPHAS)*len(RAND_LAYERS[a]),'rand arm count'
        assert all(arms[i]['layer'] in RAND_LAYERS[a] for i in rnd),'rand layer not preregistered (R-MTH-37)'
        assert all(arms[i]['di']>=0 for i in rnd),'rand arms missing di field'
        prb=arms_of(a,'probe')
        assert len(prb)==len(PROBE_ALPHAS)*len(PROBE_LAYERS[a]) and all(arms[i]['layer'] in PROBE_LAYERS[a] for i in prb),'probe arm count (R-MTH-37)'
        # arm-difference assertion: injected arms must move logits (R-MTH-37)
        for i in dose+rnd+prb:
            d=np.abs(AMSC[i,AMVAL[i]]-np.where(AMVAL[i][:,None],SCS,0.)[AMVAL[i]]).max()
            assert d>1e-6,f'arm {i} produced no change'
    # E1 axis criteria (W1 gates verbatim; D15 centering; BOOT permutation)
    def axis_block(RES,rank,pole,rng,th):
        nB,L,D=RES.shape
        der=np.flatnonzero(rank%2==1);ho2=np.flatnonzero(rank%2==0)
        med=float(np.median(rank[der]))
        hi=der[rank[der]>med];lo=der[rank[der]<med]
        rho_der2=np.zeros(L);dmat=np.zeros((L,D),np.float32);zero_dir=np.zeros(L,bool)
        for l in range(L):
            d=RES[hi,l].mean(0)-RES[lo,l].mean(0)
            nrm=float(np.linalg.norm(d))
            if nrm<1e-8:
                zero_dir[l]=True;continue
            dmat[l]=d/nrm
            rho_der2[l],_=spearman(RES[der,l]@dmat[l],rank[der])
        lst=int(np.argmax(np.abs(rho_der2)))
        dL=dmat[lst]
        deg_dir=bool(zero_dir[lst])
        proj=RES[ho2,lst]@dL
        mu=float((RES[der,lst]@dL).mean())
        proj_c=proj-mu
        deg_std=bool(proj_c.std()<1e-12)
        rho_ho,deg_rho=spearman(proj_c,rank[ho2])
        degenerate=bool(deg_dir or deg_std or deg_rho)
        null=np.zeros(BOOT,np.float32)
        for b in range(BOOT):
            p=rng.permutation(rank[ho2])
            null[b],_=spearman(proj_c,p)
        null_q95=float(np.quantile(np.abs(null),.95));null_med=float(np.median(np.abs(null)))
        p_perm=float((1+int((np.abs(null)>=rho_ho).sum()))/(1+BOOT))
        s=1. if rho_der2[lst]>=0 else -1.
        pred=np.where(s*proj_c>0,1,-1)
        sign_acc=float((pred==pole[ho2]).mean()) if len(ho2) else 0.
        rr=np.random.default_rng(int.from_bytes(hashlib.sha256(('wgt-random-directions|'+MATERIAL_TAG).encode()).digest()[:8],'little'))
        R=rr.normal(size=(16,D)).astype(np.float32)
        R=R/np.linalg.norm(R,axis=1,keepdims=True)
        rand_rho=[abs(spearman(RES[ho2,lst]@R[j],rank[ho2])[0]) for j in range(len(R))]
        gate_strong=rho_ho>=max(th['axis_strong'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_strong'] and not degenerate
        gate_partial=(not gate_strong) and rho_ho>=max(th['axis_partial'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_partial'] and not degenerate
        lab='AXIS-MONOTONE' if gate_strong else ('AXIS-PARTIAL' if gate_partial else 'NO-AXIS')
        return dict(layer=lst,rho_der=round(float(rho_der2[lst]),4),rho_ho=round(float(rho_ho),4),p_perm=round(float(p_perm),5),
            null_q95=round(float(null_q95),4),null_med=round(float(null_med),4),sign_acc=round(float(sign_acc),4),label=lab,
            degenerate=degenerate,rand_anchor_med=round(float(np.median(rand_rho)),4),
            rand_anchor_max=round(float(np.max(rand_rho)),4),n_der=int(len(der)),n_ho=int(len(ho2)),
            rho_der_curve=[round(float(x),4) for x in rho_der2])
    axes_e1={}
    rng_e1=np.random.default_rng(SEED)
    for a in ATTRS:
        sel=[i for i,q in enumerate(qs_b) if q['attr']==a]
        rank=np.array([qs_b[i]['size_rank'] if a=='size' else qs_b[i]['weight_rank'] for i in sel],float)
        pole=np.where(rank>np.median(rank),1,-1)
        axes_e1[a]=axis_block(RES[sel],rank,pole,rng_e1,th)
    # per-attribute decision (primary layer: full criteria; secondary layers: T1 shape / exploratory)
    axes={};layer_tab={}
    for a in ATTRS:
        sel=np.flatnonzero(attrA==a);sel_ho=[i for i in sel if rankA[i]%2==0]
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dg=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]-(SCS[:,i0]-SCS[:,i1])
        gap_of=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]
        low_ho=[i for i in sel_ho if expA[i]==PAIR[a][1]]
        high_ho=[i for i in sel_ho if expA[i]==PAIR[a][0]]
        dose=arms_of(a,'dose');rnd_all=arms_of(a,'rand')
        layer_tab[a]={}
        for l in DOSE_LAYERS[a]:
            di=[i for i in dose if arms[i]['layer']==l]
            assert len(di)==len(DOSE_ALPHAS)
            by_alpha={round(arms[i]['alpha'],2):i for i in di}
            cur=np.array([float(dg(by_alpha[al])[sel_ho].mean()) if al!=0 else 0. for al in ALPHA_GRID])
            rho_t1,deg_t1=spearman(ALPHA_GRID,cur)
            blk=dict(t1_rho=round(float(rho_t1),4),dose_curve=J(cur),n_ho=int(len(sel_ho)))
            if l in RAND_LAYERS[a]:
                rnd=[i for i in rnd_all if arms[i]['layer']==l]
                assert len(rnd)==N_RAND*len(RAND_ALPHAS) and all(arms[i]['di']>=0 for i in rnd)
                rand_abs=np.concatenate([np.abs(dg(i)[sel_ho]) for i in rnd if abs(arms[i]['alpha'])==2.])
                rand_med=float(np.median(rand_abs)) if len(rand_abs) else 0.
                dgp=float(dg(by_alpha[2.0])[sel_ho].mean())
                t2_pass=dgp>=max(th['t2_abs'],th['t2_rand_mult']*rand_med)
                flip_p=float((gap_of(by_alpha[2.0])[low_ho]>0).mean()) if low_ho else 0.
                flip_m=float((gap_of(by_alpha[-2.0])[high_ho]<0).mean()) if high_ho else 0.
                t3_pass=flip_p>=th['t3_flip'] and flip_m>=th['t3_flip']
                sigma_l=float(sigmas[a][l]);deg_l=bool(zero[a][l] or sigma_l<th['deg_sigma'] or deg_t1)
                if deg_l: lab='NOT-STEERABLE'
                elif rho_t1>=th['t1_rho'] and t2_pass and t3_pass: lab='DIRECTION-STEERABLE'
                elif rho_t1>=th['t1_rho'] and (t2_pass or t3_pass): lab='PARTIAL-STEERABLE'
                else: lab='NOT-STEERABLE'
                blk|=dict(t2_delta_gap=round(dgp,4),rand_med_abs=round(rand_med,4),t2_pass=bool(t2_pass),
                    t3_flip_plus=round(flip_p,4),t3_flip_minus=round(flip_m,4),t3_pass=bool(t3_pass),
                    sigma=round(sigma_l,4),degenerate=bool(deg_l),label=lab)
            else:
                blk|=dict(label='T1-SHAPE-ONLY',degenerate=bool(deg_t1))
            layer_tab[a][str(l)]=blk
        prim=layer_tab[a][str(PRIMARY[a])]
        axes[a]=dict(primary_layer=int(PRIMARY[a]),lstar=int(lstar[a]),
            sigma_primary=round(float(sigmas[a][PRIMARY[a]]),4),rho_der_lstar=round(float(rho_der[a][lstar[a]]),4),
            t1_rho=prim['t1_rho'],dose_curve=prim['dose_curve'],t2_delta_gap=prim['t2_delta_gap'],
            rand_med_abs=prim['rand_med_abs'],t2_pass=bool(prim['t2_pass']),
            t3_flip_plus=prim['t3_flip_plus'],t3_flip_minus=prim['t3_flip_minus'],t3_pass=bool(prim['t3_pass']),
            label=prim['label'],degenerate=bool(prim['degenerate']),n_ho=int(prim['n_ho']),axis=axes_e1[a])
    # probe L28 report (exploratory, no gates)
    probe_tab={}
    for a in ATTRS:
        sel_ho=[i for i in np.flatnonzero(attrA==a) if rankA[i]%2==0]
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dgp2=lambda i:AMSC[i,:,i0]-AMSC[i,:,i1]-(SCS[:,i0]-SCS[:,i1])
        probe_tab[a]={}
        for l in PROBE_LAYERS[a]:
            di={arms[i]['alpha']:i for i in arms_of(a,'probe') if arms[i]['layer']==l}
            if di:
                probe_tab[a][str(l)]=dict(dgap_plus2=round(float(dgp2(di[2.0])[sel_ho].mean()),4),
                    dgap_minus2=round(float(dgp2(di[-2.0])[sel_ho].mean()),4))
    # base behavior (availability gate, all A rows)
    beh={}
    for a in ATTRS:
        sel=np.flatnonzero(attrA==a);i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        win=np.where(GAP[sel]>=0,PAIR[a][0],PAIR[a][1])
        beh[a]=dict(acc=float((win==expA[sel]).mean()),n=int(len(sel)))
    # V4 consistency vs W1 formal values
    w1_ref=dict(size=0.9125,weight=0.8375)
    v4_flag={a:abs(beh[a]['acc']-w1_ref[a])>0.02 for a in ATTRS}
    # V3 confound: injection delta vs rank
    conf={}
    for a in ATTRS:
        i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
        dose=[i for i in arms_of(a,'dose') if arms[i]['layer']==PRIMARY[a] and arms[i]['alpha']==2.][0]
        d=(AMSC[dose,:,i0]-AMSC[dose,:,i1])-(SCS[:,i0]-SCS[:,i1])
        conf[a]=round(spearman(d[ho],rankA[ho])[0],4)
    stlabs=[axes[a]['label'] for a in ATTRS]
    axlabs=[axes[a]['axis']['label'] for a in ATTRS]
    steerable={'DIRECTION-STEERABLE','PARTIAL-STEERABLE'}
    mono=[l=='AXIS-MONOTONE' for l in axlabs]
    steer=[l in steerable for l in stlabs]
    if all(mono) and all(steer): main='CROSS-MODEL-TRANSFERRED（两属性）'
    elif any(mono) and any(steer):
        main='PARTIAL-TRANSFER（'+';'.join(f"{ATTRS[i]}:{axlabs[i]}/{stlabs[i]}" for i in range(len(ATTRS)) if mono[i] or steer[i])+'）'
    else: main='NOT-TRANSFERRED'

    avail_min=min(beh[a]['acc'] for a in ATTRS)
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal'])
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif avail_min<th['base_fail']:
        verdict=dict(verdict=f'BASELINE-WEAK（可用性门）+ {main}（线索）',next_step='行为地板不可用；注入结果只作线索附注')
    elif main=='NOT-TRANSFERRED':
        verdict=dict(verdict='NOT-TRANSFERRED（E3 跨模型）',
            next_step='幅度轴机制族未在 Qwen3-14B 复现（W 线 E 集+1）：定位断裂级（E1 轴不存在 vs E2 不可操纵），区分规模不稳定与架构族特异，决定深度细化扫描或换机制假设')
    else:
        verdict=dict(verdict=f'{main}（E3 跨模型判决）',
            next_step='幅度轴机制族三模型点成立（GLM4-9B+Qwen3-4B+Qwen3-14B）：细化换算深度扫描（probe 端杠杆），再上任务级推广（训练态写入成本）')
    conclusion=dict(schema='unaided-wgt-xmodel-qwen14.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        behavior=J(beh),axes=J(axes),verdict=J(verdict),dose_layers=J(layer_tab),probe=J(probe_tab),
        depth_conversion=dict(same_layer_count_as_glm=True,glm_L20_50pct_to='L20',glm_L24_60pct_to='L24',primary=J(PRIMARY)),
        v3_confound_delta_rank=J(conf),v4_base_vs_w1_flag=J(v4_flag),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 arm fields explicit + arm-difference assertions; R-MTH-38 analyse reorders by case_id; R-MET-47/51 decoupled random directions; R-MET-49 degenerate guards; held-out main criterion (D17/D24); E1 axis gates ported from W1 verbatim (D15 centering).')
    prof=['# W4 Qwen3-14B 幅度轴跨模型 E3 剖面','',
        ' '.join(f"{a}: base acc={beh[a]['acc']:.3f} P=L{axes[a]['primary_layer']} L*={axes[a]['lstar']}" for a in ATTRS),
        ' '.join(f"{a}@P: T1 rho={axes[a]['t1_rho']:.3f} T2 dgap={axes[a]['t2_delta_gap']:.3f}(rand {axes[a]['rand_med_abs']:.3f}) T3 flip +{axes[a]['t3_flip_plus']:.2f}/-{axes[a]['t3_flip_minus']:.2f} -> {axes[a]['label']}" for a in ATTRS),
        ' '.join(f"{a} E1: rho_ho={axes[a]['axis']['rho_ho']:.3f}@L{axes[a]['axis']['layer']} p={axes[a]['axis']['p_perm']} sign={axes[a]['axis']['sign_acc']:.2f} rand锚={axes[a]['axis']['rand_anchor_med']:.3f} -> {axes[a]['axis']['label']}" for a in ATTRS),
        f"probe L28: {J(probe_tab)}",
        f"V3 混杂 ρ(Δgap,rank): {conf}   V4 base(Qwen) vs W1(GLM 0.9125/0.8375) flag: {v4_flag}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'wgt-xmodel-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs_a):
            row=dict(case_id=str(q['case_id']),noun=str(q['noun']),band='A',attr=str(q['attr']),
                order=int(q['order']),expected=str(q['expected']),size_rank=int(q['size_rank']),weight_rank=int(q['weight_rank']),
                base_gap=round(float(GAP[i]),5),base_winner=PAIR[q['attr']][0] if GAP[i]>=0 else PAIR[q['attr']][1])
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def synth_meta(nouns=16):
    rows=[];cid=0
    for noun_ix in range(nouns):
        noun=f'w{noun_ix}';sr=noun_ix+1
        for a in ATTRS:
            for o in (0,1):
                pair=PAIR[a];pole=pair[0] if sr>nouns//2 else pair[1]
                rows.append(dict(case_id=f'S{cid}',noun=noun,band='A',attr=a,order=o,expected=pole,
                    size_rank=sr,weight_rank=sr,n_tok=3,prompt='x'));cid+=1
            rows.append(dict(case_id=f'S{cid}',noun=noun,band='B',attr=a,order=0,expected='',
                size_rank=sr,weight_rank=sr,n_tok=3,prompt='x'));cid+=1
    return rows


def selftest():
    spec=provisional_spec()
    ch=spec['choices']
    assert set(ch)==set(WORDS) and all(ch[w] for w in WORDS)
    rows=build_material(OUT/'questions.jsonl.selftest')
    assert len(rows)==TOTAL_CASES
    bands={}
    for r in rows: bands[r['band']]=bands.get(r['band'],0)+1
    assert bands==dict(A=160,B=80),bands
    assert max(len(r['input_ids']) for r in rows)<=WIDTH_MAX
    szr,wr=ranks_table()
    assert wr['dolphin']<wr['moose']<wr['bear']<wr['shark'] and wr['giraffe']<wr['hippo']
    (OUT/'questions.jsonl.selftest').unlink()
    # synthetic decision scenarios (R-MET-48/49: degenerate cases included)
    L=LAYERS;D=8;nouns=16
    qs=synth_meta(nouns)
    qs_a=[q for q in qs if q['band']=='A'];qs_b=[q for q in qs if q['band']=='B']
    nA=len(qs_a);nB=len(qs_b)
    aidx={a:[q for q in qs_a if q['attr']==a] for a in ATTRS}
    bidx={a:[q for q in qs_b if q['attr']==a] for a in ATTRS}
    # synthetic B residuals: rank axis on dim0 (derivation/held-out parity split intact)
    dirs={};sigmas={};lstar={};RES_all={}
    for a in ATTRS:
        rank=np.array([q['size_rank'] for q in bidx[a]],float)
        rng=np.random.default_rng(23)
        RES=np.zeros((len(bidx[a]),L,D),np.float32)
        for i,r in enumerate(rank):
            RES[i]=r*0.02+0.01*rng.normal(size=(L,D)).astype(np.float32)
        RES_all[a]=RES
        der=np.flatnonzero(rank%2==1);med=float(np.median(rank[der]))
        hi=der[rank[der]>med];lo=der[rank[der]<med]
        d=np.zeros((L,D),np.float32);sg=np.zeros(L);rd=np.zeros(L)
        for l in range(L):
            dv=RES[hi,l].mean(0)-RES[lo,l].mean(0)
            d[l]=dv/(np.linalg.norm(dv)+1e-12)
            pr=RES[der,l]@d[l];sg[l]=float(pr.std());rd[l],_=spearman(pr,rank[der])
        dirs[a]=d;sigmas[a]=sg;lstar[a]=int(np.argmax(np.abs(rd)))
    arms=arm_list()
    def run_scenario(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        k_real,k_rand=dict(steer=(0.8,0.05),partial=(0.8,0.35),flat=(0.,0.),nonspec=(0.,0.5),
            signflip=(-0.8,0.05),degenerate=(0.,0.))[scenario]
        jitter_rng=np.random.default_rng(97)  # arms always perturb logits (arm-difference assertion, R-MTH-37)
        scores=np.zeros((nA,4),np.float32);scrow={q['case_id']:i for i,q in enumerate(qs_a)}
        for i,q in enumerate(qs_a):
            gap=1.0 if q['expected']==PAIR[q['attr']][0] else -1.0
            scores[i,WORDS.index(PAIR[q['attr']][0])]=gap/2+3.;scores[i,WORDS.index(PAIR[q['attr']][1])]=-gap/2+3.
        am_sc=np.zeros((len(arms),nA,4),np.float32);am_val=np.zeros((len(arms),nA),bool)
        for gi,arm in enumerate(arms):
            a=arm['attr'];kk=k_rand if arm['kind']=='rand' else (k_real if (scenario!='partial' or a=='size') else 0.)
            if kk==0.: kk=1e-3  # arm-difference assertion (R-MTH-37): every injected arm must move logits
            for q in aidx[a]:
                i=scrow[q['case_id']];al=float(arm['alpha'])
                i0=WORDS.index(PAIR[a][0]);i1=WORDS.index(PAIR[a][1])
                g=(scores[i,i0]-scores[i,i1])+kk*al
                s=am_sc[gi,i];s[i0]=g/2+3.+1e-4*jitter_rng.normal();s[i1]=-g/2+3.+1e-4*jitter_rng.normal()
                am_val[gi,i]=True
        tech=dict(bands=['A','B'],smoke=False,packets=3,rows=len(qs),seconds=1.,roundtrip_exact=len(qs),roundtrip_total=len(qs),
            repeat_equal=True,repeat_max_abs=0.,arms=len(arms),cuda_max_gb=1.,
            lstar=J({a:int(lstar[a]) for a in ATTRS}),sigma_lstar=J({a:round(float(sigmas[a][lstar[a]]),4) for a in ATTRS}),per_packet=[])
        # res stored per case order sorted by case_id
        cids=sorted(q['case_id'] for q in qs_b)
        res_stack=np.zeros((len(qs_b),L,D),np.float32)
        bpos={q['case_id']:i for i,q in enumerate(bidx['size'])}
        for a in ATTRS:
            for i,q in enumerate(bidx[a]):
                res_stack[cids.index(q['case_id'])]=RES_all[a][i] if scenario!='degenerate' else np.zeros((L,D),np.float32)
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,scores_case_ids=np.array([q['case_id'] for q in qs_a]),
            top=np.zeros(nA,np.int64),arm_scores=am_sc,arm_valid=am_val,
            arm_meta=np.array([json.dumps(x) for x in arm_list()]),
            res=res_stack.astype(np.float16),res_case_ids=np.array(cids))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs)
    got={s:run_scenario(s)['verdict']['verdict'] for s in ('steer','partial','flat','nonspec','signflip','degenerate')}
    assert got['steer'].startswith('CROSS-MODEL-TRANSFERRED'),got
    assert got['partial'].startswith('PARTIAL-TRANSFER'),got
    assert got['flat'].startswith('NOT-TRANSFERRED'),got
    assert got['nonspec'].startswith('NOT-TRANSFERRED'),got
    assert got['signflip'].startswith('NOT-TRANSFERRED'),got
    assert got['degenerate'].startswith('NOT-TRANSFERRED'),got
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
        save(work/'conclusion.json',conclusion);keep('wgt-xmodel-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','wgt-xmodel-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','wgt-xmodel-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=20000,check=True)
    spec=provisional_spec()
    qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),bands=2,cases=len(qs),
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(bands=2,cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='W4 Qwen3-14B 幅度轴跨模型 E3 技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=20000,check=True)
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
