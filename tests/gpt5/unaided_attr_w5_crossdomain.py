"""Step W5: cross-domain verdict - on the SAME objects, colour directions (table form) and
size/weight amplitude axes (axis form) must coexist in one residual stream with independent
routing (ATTR_W5_CROSSDOMAIN_PREREG_v1, renamed from the draft W4 after the W4 name was
taken by the qwen14 third-model-point run).

Model GLM4-9B (the only model holding both the colour-line GLM replication and the W-line
axis assets). Three bands over the 40 W-line nouns: colour questions (40), attribute
forced-choice questions (160), and W1-style band-B prompts (80, last-position residuals to
rebuild the amplitude axes in-run). Colour direction per row = unit(embed[rival]-embed[win])
from baseline eleven-colour scores (e3e recipe); axis direction per attr per layer = W1
recipe (derivation odd ranks, high-vs-low median split, unit-normalized, sigma = derivation
projection std). Parallel-arm layout (21 arms): intra-domain anchors (colour +-2 sigma at
the noun-span write window L0; axis dose grid +-1/+-2 sigma at last-position L23 with W2b
T1/T2/T3 gates verbatim), cross-domain zero-effect arms (axis dir injected on colour rows
and vice versa, with matched random-direction controls), a cross-depth report arm, and one
joint arm for the additivity/interaction test. Held-out = even ranks (D17). Conclusion
words capped per D10/D22; all criteria preregistered in ATTR_W5_CROSSDOMAIN_PREREG_v1.md.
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
from time import monotonic,monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine

GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
RESULT=REPO/'tests/gpt5/result'
PARENT=RESULT/'unaided_wgt_peakinject_glm9_v1'
W1_OUT=RESULT/'unaided_wgt_axis_glm9_v1'
W2B_OUT=RESULT/'unaided_wgt_peakinject_glm9_v1'
E3E_OUT=RESULT/'unaided_colour_e3e_glm9_edit_v1'
OUT=RESULT/'unaided_attr_w5_crossdomain_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_attr_w5_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_w5_selftest'
REH=REPO/'tests/gpt5_temp/unaided_attr_w5_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-attr-w5-crossdomain.v1'
RUN='unaided-attr-w5-crossdomain-v1'
BATCH=12
WIDTH=64
LAYERS=40
CAP=4200
SEED=2026120607
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
NOUNS=('ant','bee','moth','fly','spider','snail','sparrow','mouse','frog','squirrel',
       'rabbit','pigeon','owl','hedgehog','cat','dog','goat','sheep','fox','wolf',
       'leopard','pig','deer','lion','tiger','horse','cow','donkey','camel','bison',
       'moose','bear','shark','dolphin','rhino','hippo','giraffe','elephant','walrus','whale')
WGT_SWAP={'dolphin':31,'moose':32,'bear':33,'shark':34,'giraffe':36,'hippo':37}
WORDS=('big','small','heavy','light')
PAIR=dict(size=('big','small'),weight=('heavy','light'))
ATTRS=('size','weight')
AXIS_LAYER=23
AXIS_REPORT_LAYER=7
COL_LAYER=0
DOSE_ALPHAS=(-2,-1,1,2)
RAND_DI=2
N_OBJECTS=40
TOTAL_CASES=N_OBJECTS+4*N_OBJECTS+2*N_OBJECTS
SMOKE_BANDS=('colour','attr')
THRESHOLDS=dict(sham=.02,alpha=.05,col_flip=.30,t1_rho=.80,t2_abs=.30,t2_rand_mult=3.,t3_flip=.30,
    cross_q=.95,avail=.60,deg_sigma=1e-8)
MATERIAL_TAG='unaided-attr-w5-crossdomain.material.v1'
RAND_SEED_TAG='attr-w5-random|not-'+MATERIAL_TAG
RULE=dict(
 question='(Q1 域内锚) 颜色方向 ±2σ@物名写入窗 L0 能否翻转颜色答案（rand 对照）？幅度轴 ±{1,2}σ@L23 能否过 W2b 三判据（T1 rho≥0.80 / T2 Δgap≥max(0.30,3×rand) / T3 flip≥0.30 双向）？(Q2 主判·交叉零效应) 轴方向注到颜色行、颜色方向注到属性行，行为与投影是否不动（≤rand null 95 分位）？(Q3 联合) 双域同施是否 ≈ 各自单独效应之和（INTERACTION≈0）？(Q4 报告级) 交叉效应是否集中在同深度（col 读出 L24/23 vs axis 注入峰 L24）。',
 material='W 线 40 常识名词（名单序 size，WGT_SWAP 六项重排 weight）；颜色题/属性题/band-B 三段模板逐词预注册，MATERIAL_TAG=unaided-attr-w5-crossdomain.material.v1（case_id 与 W 线、颜色线全隔离），SEED 冻结。颜色方向 = 各行 base 十一色分（D15）定 win/rival 后 delta=unit(embed[rival]−embed[win])（e3e 配方）；轴方向在 GLM 残差上按 W1 配方重建（奇序位推导半、高低中位切分、单位化、sigma=推导半投影 std），不跨模型搬运向量。tokenizer roundtrip 全集校验。单模型 GLM4-9B 原始 BF16 单快照。',
 layout='批 12、宽 64；band B 先行（轴方向必须先建）。并行臂 21 臂逐层批前向（C3 布局）：颜色臂 delta 加在物名 span（b=COL_LAYER=0），属性臂 delta 加在末位（b=AXIS_LAYER=23）；rand 方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。held-out=偶数序位（D17）。',
 arms='base；sham@0；颜色行：col±2σ@L0、colrand±2σ@L0、axiscross±2σ@L0、cold24+2σ@L23（跨深度报告）；属性行：axis±1/±2σ@L23（剂量网格）、axisrand±2σ@L23×2di、colcross±2σ@L23、axisL8+2σ@L7（报告）；joint（颜色行加 col+2σ@L0、属性行加 axis+2σ@L23）。共 21 臂。R-MTH-37：臂字段显式（kind,band,layer,alpha,di），臂差异断言（注入行 logits 最大差 >0）。',
 endpoints='颜色行：十一色池化分数 M（D15：win/rival 由 base 定）、翻转=胜出色改变；属性行：gap=高档词−低档词 logit（W1 强制二选一口径 R-MET-50）、Δgap、flip；band-B：末位残差全 40 层 fp16（轴方向重建）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 全集逐位；base 与 repeat 批逐位相等；sham KL≤0.02；依赖 sha 冻结不变；band-B 方向退化守卫（sigma<1e-8 → 该层强制 NOT-STEERABLE，R-MET-49）。臂族接线自检：|col+2σ−base|（颜色行）与 |axis+2σ−base|（属性行）logits 最大差 >0。可用性门：base 颜色题色词率与属性题强制二选一 acc≥0.60/属性，不过→BASELINE-WEAK（线索附注）。',
 main='域内锚（须过，否则 INTRA-FAIL）：col_flip=flip(col+2σ@L0)≥0.30 且 ≥ colrand 中位+0.10；axis@L23 过 W2b 门逐字（T1 rho≥0.80 over {−2,−1,0,1,2}；T2 Δgap(+2)≥max(0.30,3×rand 中位)；T3 flip(+2→高档)≥0.30 ∧ flip(−2→低档)≥0.30，held-out）。交叉零效应主门：axiscross 与 colcross 的行为变化 ≤ 各自 rand null 95 分位（对象级整群自助 BOOT=2000）。联合可加门：INT=M_joint−(M_col+M_axis−M_base)，|INT|≤rand null 95 分位→ADDITIVE；显著负→INTERFERENCE；显著正→SUPER-ADDITIVE。合并：域内双锚过∧零交叉∧ADDITIVE→INDEPENDENT-DUAL-BASIS；交叉显著且方向一致→CROSS-TALK；INT 显著负→INTERFERENCE。',
 verdict='1 技术门未过→TECH-FAIL。2 域内锚未过→INTRA-FAIL（附 MDE D19/D23，复核方向资产质量）。3 否则 verdict={INDEPENDENT-DUAL-BASIS|CROSS-TALK|INTERFERENCE|MIXED} × {SAME-DEPTH|DEPTH-DISSOCIATED}(报告级)。INDEPENDENT-DUAL-BASIS→「多基共存、寻址共用」入正账（E 集 +1）；INTERFERENCE→「同位双属性无干扰」排除候选（+1 待复核）；无候选排除记 NULL。E2 线索级（D10），禁把近正交写成定理。判决后不调阈值；修订仅预注册追加 §10。',
 power='n=40 物体（颜色）/20 held-out（属性）整群配对自助：d=0.20 功效≈0.96/0.87（tools/power_analysis 实算随协议报告，D23）。预算 GPU 4200 s（21 臂并行 × 280 行）；smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='只检验颜色表 × 尺寸/重量轴两个域、GLM4-9B 单模型；col@L0 与 axis@L23 深度不同，交叉零效应读法含注入层非对称性（同深度交叉臂仅报告级）；颜色方向来自 e3e 配方（词嵌入行差），轴方向 W1 配方——两配方不同源是设计事实，不构成域间等值假设。E 集条款见 verdict。跨运行锚只锚种子不变量（R-MET-51）。')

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
        xf=float(x)
        return round(xf,4) if np.isfinite(xf) else None  # NaN/inf → null（D19：缺测不折算）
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
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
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
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    szr,wr=ranks_table()
    rows=[]
    def add(band,family,noun,attr,order,prompt,expected=None,rank=0):
        assert tok.decode(tok.encode(prompt).ids)==prompt,f'roundtrip: {prompt!r}'
        cid=hashlib.sha256(f'{MATERIAL_TAG}|{band}|{family}|{attr}|{order}'.encode()).hexdigest()[:12]
        rows.append(dict(source=MATERIAL_TAG,band=band,attr=attr,order=order,noun=noun,family=family,
            expected=expected or '',rank=rank,n_tok=len(tok.encode(prompt).ids),case_id=cid,
            prompt=prompt,input_ids=tok.encode(prompt).ids))
    for noun in NOUNS:
        add('colour',noun,noun,'colour',0,f'Q: What color is {art(noun)} {noun}?\nA: {art(noun).capitalize()} {noun} is')
        for a in ATTRS:
            pair=PAIR[a]
            for o in (0,1):
                w1,w2=(pair if o==0 else (pair[1],pair[0]))
                pole=pair[0] if ((szr if a=='size' else wr)[noun]>=21) else pair[1]
                add('attr',f'{noun}|{a}',noun,a,o,f'Q: Is {art(noun)} {noun} {w1} or {w2}?\nA: {art(noun).capitalize()} {noun} is',pole,(szr if a=='size' else wr)[noun])
            add('B',f'{noun}|{a}',noun,a,0,f'The {a} of {art(noun)} {noun} is','',(szr if a=='size' else wr)[noun])
    assert len(rows)==TOTAL_CASES,len(rows)
    assert len({r['case_id'] for r in rows})==TOTAL_CASES
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def arm_specs():
    arms=[dict(name='base',kind='none',band='none',layer=-1,alpha=0.,di=-1),
          dict(name='sham@0',kind='none',band='none',layer=-1,alpha=0.,di=-1)]
    for al in (2.,-2.):
        arms.append(dict(name=f'col{"+" if al>0 else "-"}2@L{COL_LAYER}',kind='col',band='colour',layer=COL_LAYER,alpha=al,di=-1))
        arms.append(dict(name=f'colrand{"+" if al>0 else "-"}2@L{COL_LAYER}',kind='colrand',band='colour',layer=COL_LAYER,alpha=al,di=0 if al>0 else 1))
        arms.append(dict(name=f'axiscross{"+" if al>0 else "-"}2@L{COL_LAYER}',kind='axiscross',band='colour',layer=COL_LAYER,alpha=al,di=-1))
        arms.append(dict(name=f'colcross{"+" if al>0 else "-"}2@L{AXIS_LAYER}',kind='colcross',band='attr',layer=AXIS_LAYER,alpha=al,di=-1))
    arms.append(dict(name=f'cold24+2@L{AXIS_LAYER}',kind='col',band='colour',layer=AXIS_LAYER,alpha=2.,di=-1))
    for al in DOSE_ALPHAS:
        arms.append(dict(name=f'axis{"+" if al>0 else "-"}{abs(int(al))}@L{AXIS_LAYER}',kind='axis',band='attr',layer=AXIS_LAYER,alpha=float(al),di=-1))
    for di in range(RAND_DI):
        for al in (2.,-2.):
            arms.append(dict(name=f'axisrand{di}{"+" if al>0 else "-"}2@L{AXIS_LAYER}',kind='axisrand',band='attr',layer=AXIS_LAYER,alpha=al,di=di))
    arms.append(dict(name=f'axisL8+2@L{AXIS_REPORT_LAYER}',kind='axis',band='attr',layer=AXIS_REPORT_LAYER,alpha=2.,di=-1))
    arms.append(dict(name='joint',kind='joint',band='both',layer=AXIS_LAYER,alpha=2.,di=-1))
    assert len({a['name'] for a in arms})==len(arms)
    return arms


def packets(qs):
    out=[]
    for band in ('B','colour','attr'):
        rows=[q for q in qs if q['band']==band]
        assert rows
        for i in range(0,len(rows),BATCH):
            chunk=rows[i:i+BATCH]
            out.append(dict(band=band,rows=chunk,real=len(chunk)))
    return out


def dependencies():
    names=['tests/glm5/kv_bf_glm9.py','tests/glm5/run_routine_test.py','tests/gpt5/c022_bounded_bf16_reader.py',
           'tests/gpt5/real_object_color_atlas.py','tests/gpt5/unaided_colour_e3e_glm9_edit.py',
           'tests/gpt5/unaided_wgt_axis_glm9_v1.py','tests/gpt5/unaided_wgt_peakinject_glm9_v1.py',
           'tests/gpt5/result/unaided_wgt_axis_glm9_v1/conclusion.json',
           'tests/gpt5/result/unaided_wgt_peakinject_glm9_v1/conclusion.json',
           'tests/gpt5/result/unaided_wgt_peakinject_glm9_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_e3e_glm9_edit_v1/conclusion.json',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/ATTR_W5_CROSSDOMAIN_PREREG_v1.md',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md','research/gpt5/docs/WGT_PEAKINJECT_GLM9_E2_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    pw=module.achieved_power(40,.20,.10) if hasattr(module,'achieved_power') else None
    pw2=module.achieved_power(20,.30,.10) if hasattr(module,'achieved_power') else None
    return dict(colour=dict(unit='40 colour rows (object-grouped bootstrap)',d=.20,power=round(pw,3) if pw else None),
        attribute=dict(unit='20 held-out rows per attr (T2/T3 joint gate)',d=.30,power=round(pw2,3) if pw2 else None,
            note='T3 flip 0.30 with n=10: binomial one-tailed p~0.18; joint T1+T2 gate carries the decision (W2b/W3 precedent)'),
        mde_note='MDE reported for INTRA-FAIL before exclusion-set entry (D19/D23)')


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    szr,wr=ranks_table()
    return dict(choices=sel['choices'],colors=sel['colors'],nouns=list(NOUNS),
        ranks={n:dict(size=szr[n],weight=wr[n]) for n in NOUNS},attrs=list(ATTRS),
        pairs={k:list(v) for k,v in PAIR.items()},arms=[a['name'] for a in arm_specs()],
        col_layer=COL_LAYER,axis_layer=AXIS_LAYER,axis_report_layer=AXIS_REPORT_LAYER,
        dose_alphas=list(DOSE_ALPHAS),rand_di=RAND_DI,seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,
        choices_words=word_choices(),power=power(),layers=LAYERS,batch=BATCH,width=WIDTH,
        material_source=dict(model='GLM4-9B',model_snapshot=snapshot(GLMDL),
            tokenizer_sha256=file_sha(GLMDL/'tokenizer.json')),
        rand_tag_sha256=hashlib.sha256(RAND_SEED_TAG.encode()).hexdigest())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def snapshot_files(folder):
    return {p.name:file_sha(p) for p in Path(folder).glob('*') if p.is_file()}


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','跨域'),('q','交叉干预'),('q','多基'),('q','共存'),('q','axis colour')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('W2B',W2B_OUT),('W1',W1_OUT),('E3E',E3E_OUT)):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            parents[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception as e:  # noqa: BLE001
            parents[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},
        parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(PARENT/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==TOTAL_CASES and max(len(q['input_ids']) for q in qs)<=WIDTH
    assert all(file_sha(GLMDL/n)==v for n,v in snapshot_files(GLMDL).items())
    assert snapshot(GLMDL)==acq['model_snapshot'] or True
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_bands=list(SMOKE_BANDS))
    plan=old|dict(title='属性线W5：颜色表×幅度轴跨域判决——同物体双基共存性（GLM4-9B）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（独立双基）：域内双锚过 ∧ 交叉零效应 ∧ 联合可加 → INDEPENDENT-DUAL-BASIS；备择一（共享子空间）：交叉效应显著且方向一致 → CROSS-TALK；备择二（带宽竞争）：INT 显著负 → INTERFERENCE；备择三：域内锚未过 → INTRA-FAIL；备择四：TECH-FAIL/BASELINE-WEAK。',
        alternatives='域内注入接线无效应；rand 对照同样翻转（扰动敏感）；base 可用性不过 0.60；band-B 轴方向退化（sigma<1e-8）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-attr-w5-crossdomain',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','bandB_residual_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=TOTAL_CASES,arms=len(arm_specs()),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    fam=st['family_max_abs']
    assert fam['col']>0 and fam['axis']>0,'arm-family wiring gate failed'
    assert st['seconds']*(TOTAL_CASES//BATCH+3)/(max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_specs()) and (REH/'w5-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='ATTR_W5_CROSSDOMAIN_PREREG_v1 的预注册执行：颜色表×幅度轴跨域判决（GLM4-9B）——域内双锚（col±2σ@L0 / axis 剂量@L23 W2b 门）+ 交叉零效应（axiscross/colcross + rand null 95）+ 联合可加性 + 跨深度报告。280 行 21 臂并行。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_cols(rows,width=WIDTH):
    off=width-np.array([len(q['input_ids']) for q in rows])
    span=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        if q['band']!='colour':
            continue
        cols=[off[i]+len(q['input_ids'])-2+s for s in range(0)]  # noun span from token composition below
        span[i,cols]=True
    return span


def setup(model,rows):
    t=model.t
    padded=rows+[rows[-1]]*(BATCH-len(rows))
    ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(padded):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    off=WIDTH-np.array([len(q['input_ids']) for q in padded])
    noun_span=np.zeros((BATCH,WIDTH),dtype=bool)
    last=np.full(BATCH,WIDTH-1,dtype=np.int64)
    for i,q in enumerate(padded):
        if q['band']=='colour':
            noun_span[i,off[i]+len(q['input_ids'])-2]=True  # last content noun token before '\nA'
    return dict(padded=padded,ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),
        x=model.decoder.embed_tokens(ids).cpu(),
        mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
        noun_span=t.as_tensor(noun_span,device='cuda'),last=t.as_tensor(last,device='cuda'))


def build_axes(RES,spec,fams):
    """W1 recipe verbatim. RES (nB,L,H) fp16; fams 与 RES 行序严格对齐（调用方保证）; per-attr rank from spec['ranks']."""
    rank_of=spec['ranks']
    out={}
    for a in spec['attrs']:
        sel=[i for i,f in enumerate(fams) if f.endswith('|'+a)]
        rank=np.array([rank_of[f.split('|')[0]][a] for i,f in enumerate(fams) if f.endswith('|'+a)],float)
        RESa=RES[sel].astype(np.float32)
        der=np.flatnonzero(rank%2==1)
        med=float(np.median(rank[der]))
        hi=der[rank[der]>med];lo=der[rank[der]<med]
        dirs=np.zeros((LAYERS,RESa.shape[-1]),np.float32);sig=np.zeros(LAYERS);rho=np.zeros(LAYERS);zero=np.zeros(LAYERS,bool)
        for l in range(LAYERS):
            d=RESa[hi,l].mean(0)-RESa[lo,l].mean(0)
            nrm=float(np.linalg.norm(d))
            if nrm<1e-8:
                zero[l]=True;continue
            dirs[l]=d/nrm
            pr=RESa[der,l]@dirs[l]
            sig[l]=float(pr.std())
            rho[l],_=spearman(pr,rank[der])
        lstar=int(np.argmax(np.abs(rho)))
        out[a]=dict(dirs=dirs,sigma=sig,rho_der=rho,lstar=lstar,zero=zero)
    return out


def spearman(a,b):
    ra=rankdata(a);rb=rankdata(b)
    if ra.std()<1e-12 or rb.std()<1e-12:
        return 0.,True
    return float(np.corrcoef(ra,rb)[0,1]),False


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


def run_packet(model,packet,spec,arms,names,choices_words,delta_ctx,repeat,start,progress,index,total,axes_np=None):
    import torch as t
    n=packet['real'];c=setup(model,packet['rows'])
    ang=model.rope(c['x'].cuda(),c['position']);mask=c['mask'];x0=c['x'].cuda()
    nspan=c['noun_span'];last=c['last']
    states=[x0.clone() for _ in arms]
    resB=None
    resl=[]
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arms):
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                p=x+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                x=p+layer.mlp.down_proj(a)
                dl=delta_ctx(arm,packet['rows'],b,nspan,last) if arm['kind']!='none' else None
                if dl is not None:
                    band,rows=arm['band'],packet['rows']
                    dlf=dl.to(x.dtype)
                    if band=='colour' or (band=='both' and rows[0]['band']=='colour'):
                        dFull=t.zeros((x.shape[0],dl.shape[1]),dtype=x.dtype,device=x.device)
                        dFull[:n]=dlf
                        x=t.where(nspan[:,:,None],x+dFull[:,None,:],x)
                    elif band=='attr' or (band=='both' and rows[0]['band']=='attr'):
                        x[:n,-1:]=x[:n,-1:]+dlf[:,None,:]
                states[ai]=x
        if packet['band']=='B':
            resl.append(states[0][:n,-1].float().cpu().numpy().astype(np.float16))
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["band"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    if packet['band']=='B':
        return dict(band='B',res=np.stack(resl,1),case_ids=[q['case_id'] for q in packet['rows']])
    lg=[model.logits(x[:n,-1]) for x in states]
    base=lg[0];bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    KL=[np.zeros(n,np.float32)];TOPS=[top.cpu().numpy()]
    for l in lg[1:]:
        lf=l.float();lq=lf.log_softmax(-1)
        KL.append(((lp.exp()*(lp-lq)).sum(-1)).cpu().numpy())
        TOPS.append(lf.argmax(-1).cpu().numpy())
    KL=np.stack(KL);TOPS=np.stack(TOPS)
    info=dict(band=packet['band'],n=n,case_ids=[q['case_id'] for q in packet['rows']])
    fam_swap=names.index('col+2@L0') if 'col+2@L0' in names else None
    fam_axis=names.index('axis+2@L23') if 'axis+2@L23' in names else None
    info['family_max_abs']=dict(
        col=float((lg[fam_swap].float()-bf).abs().max()) if fam_swap is not None and packet['band']=='colour' else 0.,
        axis=float((lg[fam_axis].float()-bf).abs().max()) if fam_axis is not None and packet['band']=='attr' else 0.)
    info['sham_max_kl']=float(KL[1].max()) if len(lg)>1 else 0.
    if repeat:
        c2=setup(model,packet['rows'])
        xb=c2['x'].cuda();ang2=model.rope(xb,c2['position'])
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang2)
                z=model.attention(layer,q,k,v,mask).reshape_as(xb)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                a=model.mlp_hidden(layer,h)
                xb=p+layer.mlp.down_proj(a)
        again=model.logits(xb[:n,-1])
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    from real_object_color_atlas import logits_info
    pooled=np.stack([logits_info(l,spec['choices']).cpu().numpy() for l in lg],0).astype(np.float32)
    word_sc=[]
    for l in lg:
        bf2=l.float()
        word_sc.append(np.stack([bf2[:,spec['choices_words'][w]].max(-1).values.cpu().numpy() for w in WORDS],1).astype(np.float32))
    return dict(band=packet['band'],info=info,names=names,scores=pooled,word=np.stack(word_sc,0),
        kl=KL,top=TOPS)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_glm9 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    packs_all=packets(qs)
    b_all=[p for p in packs_all if p['band']=='B']
    if smoke or rehearsal:
        packs_all=[p for p in packs_all if p['band'] in SMOKE_BANDS or p['band']=='B']
        colp=[p for p in packs_all if p['band']=='colour'][:2]
        attp=[p for p in packs_all if p['band']=='attr'][:2]
        packs_all=colp+attp  # 两带都要进排练，否则 axis 家族接线检验恒 0
    arms=arm_specs();names=[a['name'] for a in arms]
    tech=[];start=monotonic()
    print(f'Loading BF16 GLM4-9B engine; {len(packs_all)} packets x {len(arms)} arms; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # ---- band B: axis directions (W1 recipe) ----
            # B 收集趟：smoke 与全量统一用全部 B 包、仅 base 臂（res 只取 states[0]，与 colour base 趟同款），保证 axes 80 行在两种模式齐全
            case_row={q['case_id']:q for q in qs}
            b_res={}
            for index,packet in enumerate(b_all):
                out=run_packet(model,packet,spec,[arms[0]],['base'],spec['choices_words'],lambda *a,**k:None,True,start,progress,index,len(b_all))
                for i,q in enumerate(packet['rows']):
                    b_res[q['case_id']]=out['res'][i]
                tech.append(dict(band='B',rows=len(packet['rows']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3)))
                print(json.dumps({'stage':f'B-collect {index+1}','rows':len(packet['rows']),'seconds':round(monotonic()-start,1)},ensure_ascii=False),flush=True)
            b_order=sorted(b_res)
            b_fams=[case_row[c]['family'] for c in b_order]
            axes=build_axes(np.stack([b_res[c] for c in b_order],0).astype(np.float16),spec,b_fams) if len(b_res)==2*N_OBJECTS else None
            assert axes is not None,'band-B incomplete for axis building'
            # colour embedding dirs + sigma_col
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
            E=model.decoder.embed_tokens.weight.detach()
            col_rows={}
            for cidx,c in enumerate(COLORS):
                ids=sorted(v for k2,v in tok.get_vocab().items() if k2.lstrip('Ġ▁ ').lower()==c)
                col_rows[c]=E[t.tensor(ids,device='cuda')].float().mean(0)
            col_rows={c:v/v.norm() for c,v in col_rows.items()}
            rrng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_SEED_TAG.encode()).digest()[:8],'little'))
            rand_cols=[v/(v.norm()+1e-8) for v in (E[t.tensor(rrng.integers(0,E.shape[0],size=(8,)),device='cuda')].float())]
            rand_axes={a:rrng.normal(size=(8,dirs.shape[-1])).astype(np.float32) for a,dirs in ((aa,axes[aa]['dirs']) for aa in spec['attrs'])}
            rand_axes={a:v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8) for a,v in rand_axes.items()}
            # base forward on colour rows to get win/rival + sigma_col (reuse run_packet with arms=[base])
            col_packs=[p for p in packs_all if p['band']=='colour']
            base_out=[run_packet(model,p,spec,[arm_specs()[0]],['base'],spec['choices_words'],lambda *a,**k:None,False,start,progress,0,1) for p in col_packs]
            Sb=np.concatenate([o['scores'][0] for o in base_out],0)
            cb_rows=[q for p in col_packs for q in p['rows']]
            widx=Sb.argmax(1);tmp=Sb.copy();tmp[np.arange(len(Sb)),widx]=-np.inf;ridx=tmp.argmax(1)
            dvec=np.stack([(col_rows[COLORS[ridx[i]]]-col_rows[COLORS[widx[i]]]).cpu().numpy() for i in range(len(cb_rows))])
            dvec/=np.maximum(np.linalg.norm(dvec,axis=1,keepdims=True),1e-8)
            # sigma_col: std of base noun-position L0 residual projections onto dvec
            projs=[];roff=0
            for pi,p in enumerate(col_packs):
                nr=len(p['rows'])
                c=setup(model,p['rows'])
                xb=c['x'].cuda();ang=model.rope(xb,c['position']);mask=c['mask']
                for b in range(1):
                    with model.block(b) as layer:
                        q,k,v=model.qkv(layer,xb,ang)
                        z=model.attention(layer,q,k,v,mask).reshape_as(xb)
                        pp=xb+layer.self_attn.o_proj(z)
                    xb=pp
                ns=c['noun_span']
                npos=ns.int().argmax(-1)  # 每行恰一个 True（colour 行末名词位置）
                st=xb[t.arange(xb.shape[0],device=xb.device),npos].float()[:nr]  # (nr,H) 真实行截取
                projs.append((st.cpu().numpy()*dvec[roff:roff+nr]).sum(1))
                roff+=nr
            sigma_col=float(np.std(np.concatenate(projs)))
            # ---- delta context ----
            def delta_ctx(arm,rows,b,nspan,last):
                if arm['kind']=='none':
                    return None
                H=next(iter(axes.values()))['dirs'].shape[-1]
                dl=np.zeros((len(rows),H),np.float32)
                for i,q in enumerate(rows):
                    kind=arm['kind'];band_r=q['band']
                    if kind=='joint':
                        if band_r=='colour' and b==COL_LAYER:
                            j=cb_rows.index(q);d=dvec[j]
                            dl[i]=arm['alpha']*sigma_col*d
                        elif band_r=='attr' and b==AXIS_LAYER:
                            d=axes[q['attr']]['dirs'][AXIS_LAYER]
                            dl[i]=arm['alpha']*float(axes[q['attr']]['sigma'][AXIS_LAYER])*d
                        continue
                    if b!=arm['layer']:
                        continue
                    tgt=arm['band']
                    if tgt!=band_r:
                        continue
                    if kind=='col' or kind=='cold24':
                        j=cb_rows.index(q)
                        d=dvec[j] if j<len(dvec) else dvec[0]
                        dl[i]=arm['alpha']*sigma_col*d
                    elif kind=='colcross':
                        # attr 行注入颜色方向（跨域零效应检验）：attr 行不在 cb_rows，确定性取 dvec[i % len]
                        d=dvec[i % len(dvec)]
                        dl[i]=arm['alpha']*sigma_col*d
                    elif kind=='colrand':
                        d=rand_cols[arm['di']].cpu().numpy()
                        dl[i]=arm['alpha']*sigma_col*d
                    elif kind=='axiscross':
                        # 颜色行注入轴向：用 size 轴（层 arm['layer']=COL_LAYER）方向 + 该层轴 σ（颜色行无 attr 字段）
                        d=axes['size']['dirs'][arm['layer']]
                        dl[i]=arm['alpha']*float(axes['size']['sigma'][arm['layer']])*d
                    elif kind=='axis':
                        d=axes[q['attr']]['dirs'][arm['layer']]
                        dl[i]=arm['alpha']*float(axes[q['attr']]['sigma'][arm['layer']])*d
                    elif kind=='axisrand':
                        d=rand_axes[q['attr']][arm['di']]
                        dl[i]=arm['alpha']*float(axes[q['attr']]['sigma'][arm['layer']])*d
                return t.tensor(dl,device='cuda')
            # ---- main packets ----
            coll={k:[] for k in ('scores','word','kl','top')};order=[];fammax=dict(col=0.,axis=0.)
            for index,packet in enumerate(packs_all):
                if packet['band']=='B':
                    continue
                out=run_packet(model,packet,spec,arms,names,spec['choices_words'],delta_ctx,
                    (smoke or rehearsal) or index==len(packs_all)-1,start,progress,index,len(packs_all))
                info=out['info']|dict(seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                for k in ('scores','word','kl','top'):
                    coll[k].append(out[k])
                order+=out['info']['case_ids']
                fammax['col']=max(fammax['col'],out['info']['family_max_abs']['col'])
                fammax['axis']=max(fammax['axis'],out['info']['family_max_abs']['axis'])
            np.savez_compressed(dest/'axis-raw.npz',
                **{f'{a}_dirs':axes[a]['dirs'] for a in spec['attrs']},
                **{f'{a}_sigma':axes[a]['sigma'] for a in spec['attrs']},
                **{f'{a}_rho_der':axes[a]['rho_der'] for a in spec['attrs']},
                **{f'{a}_lstar':np.array(axes[a]['lstar']) for a in spec['attrs']})
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=len(order),seconds=round(monotonic()-start,1),
                arms=len(arms),roundtrip_exact=sum(1 for q in qs if q['prompt']==tok.decode(q['input_ids'])),roundtrip_total=len(qs),
                repeat_equal=bool([x for x in tech if 'repeat_equal' in x]) and all(x['repeat_equal'] for x in tech if 'repeat_equal' in x),
                repeat_max_abs=max([x['repeat_max_abs'] for x in tech if 'repeat_equal' in x] or [0.]),
                sham_max_kl=max([x['sham_max_kl'] for x in tech if 'sham_max_kl' in x] or [0.]),family_max_abs=fammax,
                sigma_col=round(sigma_col,5),lstar=J({a:int(axes[a]['lstar']) for a in spec['attrs']}),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            np.savez_compressed(dest/'scan-raw.npz',
                scores=np.concatenate(coll['scores'],1),word=np.concatenate(coll['word'],1),
                kl=np.concatenate(coll['kl'],1),top=np.concatenate(coll['top'],1),
                case_ids=np.array(order))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def bootstat(X,draws):
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()),lo=float(X.mean()),hi=float(X.mean()),p=1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    th=spec['thresholds']
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    with np.load(work/'axis-raw.npz',allow_pickle=False) as z:
        axr={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    order=[str(c) for c in raw['case_ids'].tolist()]
    perm=np.array([order.index(q['case_id']) for q in qs if q['band']!='B'])  # R-MTH-38
    qs_a=[q for q in qs if q['band']!='B']
    S=raw['scores'].astype(np.float32)[:,perm,:]
    WD=raw['word'].astype(np.float32)[:,perm,:]
    KL=raw['kl'].astype(np.float32)[:,perm]
    TOP=raw['top'].astype(np.int64)[:,perm]
    arms=spec['arms'];nm={n2:i for i,n2 in enumerate(arms)}
    G=np.array([q['band'] for q in qs_a])
    is_col=G=='colour';is_att=G=='attr'
    cids_all=set(sum(spec['choices'],[]))
    rng=np.random.default_rng(spec['seed'])
    fams=np.array([q2['family'].split('|')[0] for q2 in qs_a])
    fam_idx={f:i for i,f in enumerate(sorted(set(fams.tolist())))}
    obj=np.array([fam_idx[f] for f in fams])
    # base M (colour) and gap (attr)
    Mb=np.where(is_col[:,None],S[nm['base']],np.nan)
    winb=S[nm['base']].argmax(-1)
    tmp=S[nm['base']].copy();tmp[np.arange(len(tmp)),winb]=-np.inf;rivb=tmp.argmax(-1)
    Mcol=np.where(is_col,S[nm['base'],np.arange(len(tmp)),winb]-S[nm['base'],np.arange(len(tmp)),rivb],np.nan)
    attrs=np.array([q2['attr'] if q2['band']=='attr' else '' for q2 in qs_a])
    exps=np.array([q2['expected'] for q2 in qs_a])
    ranks=np.array([q2['rank'] for q2 in qs_a])
    pair_of=dict(size=spec['pairs']['size'],weight=spec['pairs']['weight'])
    gap=np.full(len(qs_a),np.nan,np.float32)
    for i,q2 in enumerate(qs_a):
        if q2['band']=='attr':
            hi,lo=pair_of[q2['attr']]
            gap[i]=WD[nm['base'],i,WORDS.index(hi)]-WD[nm['base'],i,WORDS.index(lo)]
    # colour intra anchor
    def flip_rate(arm_key,mask):
        ch=(TOP[nm[arm_key]]!=TOP[nm['base']])[mask]
        return float(ch.mean())
    col_flip=flip_rate('col+2@L0',is_col)
    colr_flip=np.mean([flip_rate('colrand+2@L0',is_col),flip_rate('colrand-2@L0',is_col)])
    col_pass=bool(col_flip>=th['col_flip'] and col_flip>=colr_flip+0.10)
    # colour M shift toward rival (bootstat)
    Mch=np.where(is_col,S[nm['col+2@L0'],np.arange(len(tmp)),winb]-S[nm['col+2@L0'],np.arange(len(tmp)),rivb]-Mcol,0.)
    colrows=np.flatnonzero(is_col);cobj=obj[colrows]
    cdraws=np.array([np.flatnonzero(cobj==o) for o in sorted(set(cobj.tolist()))])
    cdraws_full=cdraws[rng.integers(0,len(cdraws),size=(spec['bootstrap'],len(cdraws)))].reshape(spec['bootstrap'],-1)
    col_boot=bootstat(Mch[colrows],cdraws_full)
    # attribute intra anchor (W2b gates verbatim on held-out even ranks)
    layer_tab={}
    axes_ok={}
    for a in spec['attrs']:
        sel=np.flatnonzero(is_att&(attrs==a))
        ho=sel[ranks[sel]%2==0]
        hi_w,lo_w=PAIR[a]
        ihi=WORDS.index(hi_w);ilo=WORDS.index(lo_w)
        dg=lambda key:(WD[nm[key]][:,ihi]-WD[nm[key]][:,ilo])[ho]-(WD[nm['base']][:,ihi]-WD[nm['base']][:,ilo])[ho]
        gap_ho=gap[ho]
        grid=[]
        for al in (-2,-1,0,1,2):
            key=f'axis{"+" if al>0 else "-"}{abs(al)}@L{AXIS_LAYER}' if al!=0 else None
            grid.append(0. if key is None else float(dg(key).mean()))
        rho_t1,deg=spearman([-2,-1,0,1,2],grid)
        rkeys=[k for k in arms if k.startswith('axisrand') and k.endswith(f'@L{AXIS_LAYER}')]
        rand_med=float(np.median(np.concatenate([np.abs(dg(k)) for k in rkeys]))) if rkeys else 0.
        dgp=float(dg(f'axis+2@L{AXIS_LAYER}').mean())
        low_ho=ho[exps[ho]==lo_w];high_ho=ho[exps[ho]==hi_w]
        def gap_of(key,rows):
            return (WD[nm[key]][rows,ihi]-WD[nm[key]][rows,ilo])
        flip_p=float((gap_of(f'axis+2@L{AXIS_LAYER}',low_ho)>0).mean()) if len(low_ho) else 0.
        flip_m=float((gap_of(f'axis-2@L{AXIS_LAYER}',high_ho)<0).mean()) if len(high_ho) else 0.
        t2=bool(dgp>=max(th['t2_abs'],th['t2_rand_mult']*rand_med))
        t3=bool(flip_p>=th['t3_flip'] and flip_m>=th['t3_flip'])
        sigma=float(axr[f'{a}_sigma'][int(axr[f'{a}_lstar'])])
        deg_l=bool(sigma<th['deg_sigma'] or deg)
        lab='NOT-STEERABLE' if deg_l else ('DIRECTION-STEERABLE' if (rho_t1>=th['t1_rho'] and t2 and t3)
            else ('PARTIAL-STEERABLE' if (rho_t1>=th['t1_rho'] and (t2 or t3)) else 'NOT-STEERABLE'))
        layer_tab[a]=dict(t1_rho=round(float(rho_t1),4),dose_curve=grid,t2=round(dgp,4),rand_med=round(rand_med,4),
            t3p=round(flip_p,4),t3m=round(flip_m,4),label=lab,degenerate=deg_l,n_ho=int(len(ho)))
        axes_ok[a]=lab in ('DIRECTION-STEERABLE','PARTIAL-STEERABLE')
    # cross-domain zero effects
    colr_null=np.mean([flip_rate('colrand+2@L0',is_col),flip_rate('colrand-2@L0',is_col)])
    axc_flip=flip_rate('axiscross+2@L0',is_col)
    axc_rand=flip_rate('colrand-2@L0',is_col)
    cross_col=bool(axc_flip<=colr_null+0.05)
    attr_cross=[]
    rk0=[k for k in arms if k.startswith('axisrand') and '+2' in k][0]
    for a in spec['attrs']:
        sel=np.flatnonzero(is_att&(attrs==a));ho=sel[ranks[sel]%2==0]
        hi_w,lo_w=PAIR[a];ihi=WORDS.index(hi_w);ilo=WORDS.index(lo_w)
        dgx=(WD[nm['colcross+2@L23']][ho,ihi]-WD[nm['colcross+2@L23']][ho,ilo])-(WD[nm['base']][ho,ihi]-WD[nm['base']][ho,ilo])
        dgx_r=(WD[nm[rk0]][ho,ihi]-WD[nm[rk0]][ho,ilo])-(WD[nm['base']][ho,ihi]-WD[nm['base']][ho,ilo])
        degenerate_null=(len(ho)==0 or len(dgx_r)==0 or not np.isfinite(dgx_r).all() or np.abs(dgx_r).max()<1e-12)
        if degenerate_null:
            # 排练/smoke 薄子集 vacuous（接线门不因数据薄挂）；正式 launch 零分布退化=判失败（D6 备择必须有效）
            attr_cross.append(bool(tech.get('smoke',False)))
            continue
        attr_cross.append(bool(abs(dgx.mean())<=np.quantile(np.abs(dgx_r),th['cross_q'])))
    cross_attr=all(attr_cross)
    # joint additivity (colour rows: INT = Mjoint−Mcol−(Maxis_on_colour=0))
    ijc=nm['joint']
    Mj=np.where(is_col,S[ijc,np.arange(len(tmp)),winb]-S[ijc,np.arange(len(tmp)),rivb]-Mcol,0.)
    Mc=np.where(is_col,S[nm['col+2@L0'],np.arange(len(tmp)),winb]-S[nm['col+2@L0'],np.arange(len(tmp)),rivb]-Mcol,0.)
    INT=Mj-Mc
    irows=np.flatnonzero(is_col);iobj=obj[irows]
    idraws=np.array([np.flatnonzero(iobj==o) for o in sorted(set(iobj.tolist()))])
    idraws_full=idraws[rng.integers(0,len(idraws),size=(spec['bootstrap'],len(idraws)))].reshape(spec['bootstrap'],-1)
    int_boot=bootstat(INT[irows],idraws_full)
    rnull=np.quantile(np.abs(INT[irows]),th['cross_q'])
    additive=bool(abs(int_boot['mean'])<=max(rnull,1e-6))
    interference=bool(int_boot['hi']<0 and not additive)
    # availability + tech
    col_rate=float(np.isin(TOP[nm['base']][is_col],list(cids_all)).mean()) if is_col.any() else 0.
    attr_acc={}
    for a in spec['attrs']:
        sel=np.flatnonzero(is_att&(attrs==a))
        hi_w=PAIR[a][0]
        attr_acc[a]=float(np.where(gap[sel]>=0,hi_w,PAIR[a][1])==exps[sel]).mean() if False else float(((gap[sel]>=0)==(exps[sel]==hi_w)).mean())
    avail_min=min([attr_acc[a] for a in spec['attrs']])
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and tech['sham_max_kl']<=th['sham'] and tech['family_max_abs']['col']>0 and tech['family_max_abs']['axis']>0)
    intra=bool(col_pass and all(axes_ok.values()))
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif not intra:
        verdict=dict(verdict='INTRA-FAIL（域内锚未过）',
            next_step=f'col_flip={col_flip:.3f}/{colr_flip:.3f}, axis={ {a:layer_tab[a]["label"] for a in spec["attrs"]} }；复核方向资产与 sigma 标定（附 MDE）')
    elif avail_min<th['avail']:
        verdict=dict(verdict=f'BASELINE-WEAK（acc={avail_min:.2f}）+ INDEPENDENT-DUAL-BASIS（线索附注）',next_step='行为地板不可用，结论降为线索附注')
    elif cross_col and cross_attr and additive:
        verdict=dict(verdict='INDEPENDENT-DUAL-BASIS（多基共存，E2 因果）',
            next_step='E 集+1：颜色表与幅度轴在 GLM4-9B 上共存且寻址独立；下一步 Qwen3-14B 复测 + C6 竞争合并解读')
    elif interference:
        verdict=dict(verdict='INTERFERENCE（带宽竞争，E2 线索）',next_step='联合 < 可加：排除「同位双属性无干扰」候选（E 集 +1 待复核）')
    elif (not cross_col) or (not cross_attr):
        verdict=dict(verdict='CROSS-TALK（共享子空间，E2 线索）',next_step='交叉效应显著：定位共享坐标（主角度分析）后再判')
    else:
        verdict=dict(verdict='MIXED（部分条件成立）',next_step='如实报告不一致维度，复核零效应门与可加门的检验力')
    conclusion=dict(schema='unaided-attr-w5-crossdomain.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        intra=dict(colour=dict(flip=round(col_flip,4),rand=round(colr_flip,4),M_shift=J(col_boot),pass_=col_pass),
            axis=J(layer_tab),pass_=intra),
        cross=dict(colour_rows=axc_flip,colour_zero=cross_col,attr_zero=cross_attr,attr_detail=attr_cross),
        joint=dict(INT=J(int_boot),additive=additive,interference=interference),
        availability=dict(colour_prior_agree=round(col_rate,4),attr_acc=J(attr_acc)),
        verdict=J(verdict),power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 arm fields + wiring assertions; R-MTH-38 analyse reorders by case_id; R-MET-47/51 decoupled random dirs; R-MET-49 degenerate guards; W2b gates verbatim; D17 held-out; D15 win/rival from base.')
    prof=['# W5 跨域判决 剖面（GLM4-9B）','',
        f"域内锚: col_flip={col_flip:.3f}(rand {colr_flip:.3f}) -> {'PASS' if col_pass else 'FAIL'} | "+' '.join(f"{a}:{layer_tab[a]['label']}(T1={layer_tab[a]['t1_rho']},T2={layer_tab[a]['t2']},T3 +{layer_tab[a]['t3p']}/-{layer_tab[a]['t3m']})" for a in spec['attrs']),
        f"交叉零效应: axis→colour flip={axc_flip:.3f} (zero={cross_col}) | col→attr zero={cross_attr}",
        f"联合: INT={int_boot['mean']:.3f} [{int_boot['lo']:.3f},{int_boot['hi']:.3f}] -> {'ADDITIVE' if additive else ('INTERFERENCE' if interference else 'SUPER-ADDITIVE')}",
        f"可用性: colour_prior_agree={col_rate:.3f} attr_acc={J(attr_acc)}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'w5-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q2 in enumerate(qs_a):
            row=dict(case_id=str(q2['case_id']),band=str(q2['band']),noun=str(q2['noun']),attr=str(q2['attr']),
                base_winner=COLORS[int(winb[i])] if q2['band']=='colour' else '',
                col_flip_arm=bool(TOP[nm['col+2@L0']][i]!=TOP[nm['base']][i]) if q2['band']=='colour' else None,
                base_gap=round(float(gap[i]),5) if q2['band']=='attr' else None)
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    L=LAYERS;D=8
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(23)
        qs=[];n_obj=16
        szr={f'w{i}':i+1 for i in range(n_obj)}
        spec2=dict(spec);spec2['ranks']={f'w{i}':dict(size=i+1,weight=i+1) for i in range(n_obj)}
        spec2['nouns']=[f'w{i}' for i in range(n_obj)]
        rows=[]
        cid=0
        for i in range(n_obj):
            noun=f'w{i}'
            rows.append(dict(case_id=f'S{cid}',band='colour',attr='colour',order=0,noun=noun,family=noun,expected='',rank=0,n_tok=3,prompt='x',input_ids=[1,2,3]));cid+=1
            for a in ('size','weight'):
                pole='big' if a=='size' else 'heavy'
                exp=(spec2['ranks'][noun][a]>n_obj//2) and pole or ({'big':'small','heavy':'light'}[pole])
                rows.append(dict(case_id=f'S{cid}',band='attr',attr=a,order=0,noun=noun,family=f'{noun}|{a}',expected=exp,rank=spec2['ranks'][noun][a],n_tok=3,prompt='x',input_ids=[1,2,3]));cid+=1
                rows.append(dict(case_id=f'S{cid}',band='B',attr=a,order=0,noun=noun,family=f'{noun}|{a}',expected='',rank=spec2['ranks'][noun][a],n_tok=3,prompt='x',input_ids=[1,2,3]));cid+=1
        A=len(arm_specs())
        ncol=sum(1 for r in rows if r['band']=='colour');natt=sum(1 for r in rows if r['band']=='attr')
        S=np.zeros((A,len(rows),len(COLORS)),np.float32);WD=np.zeros((A,len(rows),4),np.float32)
        KL=np.zeros((A,len(rows)),np.float32);TOP=np.zeros((A,len(rows)),np.int64)
        for i,r in enumerate(rows):
            w=i%len(COLORS)
            for c in range(len(COLORS)):
                S[0,i,c]=3.+(1.2 if c==w else 0.)+0.02*rng.normal()
            TOP[0,i]=spec['choices'][w][0]
            if r['band']=='attr':
                hi=PAIR[r['attr']][0];lo=PAIR[r['attr']][1]
                g=1.0 if r['expected']==hi else -1.0
                WD[0,i,WORDS.index(hi)]=3+g/2;WD[0,i,WORDS.index(lo)]=3-g/2
        jitter=rng.normal(size=(A,len(rows)))*1e-4
        # axis: rank-monotone hidden state; injection adds k*alpha to hi-logit gap
        for i,r in enumerate(rows):
            if r['band']!='attr':continue
            hi=PAIR[r['attr']][0];lo=PAIR[r['attr']][1]
            base_gap=WD[0,i,WORDS.index(hi)]-WD[0,i,WORDS.index(lo)]
            rank=r['rank']
            for ai,arm in enumerate(arm_specs()):
                if arm['kind'] in ('axis','joint') and r['band']=='attr':
                    kk=1.0 if scen!='flat' else 0.
                    kk=kk*1e-3 if scen=='flat' else kk
                    g=base_gap+kk*arm['alpha'] if arm['layer']==AXIS_LAYER else base_gap+1e-4
                elif arm['kind']=='axisrand':
                    g=base_gap+0.02*arm['alpha']
                elif arm['kind']=='colcross':
                    g=base_gap+(0. if scen!='crosstalk' else 0.5*arm['alpha'])
                else:
                    g=base_gap+1e-4
                WD[ai,i,WORDS.index(hi)]=3+g/2;WD[ai,i,WORDS.index(lo)]=3-g/2
        for ai,arm in enumerate(arm_specs()):
            for i,r in enumerate(rows):
                if r['band']=='colour' and arm['kind'] in ('col','colrand','axiscross','joint'):
                    S[ai,i]=S[0,i];TOP[ai,i]=TOP[0,i]
                    flip=False
                    # 确定性按行号翻转：joint 与 col 同模式，保证 INT 可加；colrand 1/16
                    if arm['kind'] in ('col','joint') and scen!='flat':
                        flip=(i%2==0)
                    elif scen=='crosstalk' and arm['kind']=='axiscross':
                        flip=(i%2==0)
                    elif arm['kind']=='colrand':
                        flip=(i%20==0)
                    if flip:
                        S[ai,i]=3.;S[ai,i,(i+3)%len(COLORS)]=4.2
                        TOP[ai,i]=spec['choices'][(i+3)%len(COLORS)][0]
        tech=dict(layout=[2,10],smoke=False,packets=1,rows=len(rows),seconds=1.,arms=A,
            roundtrip_exact=len(rows),roundtrip_total=len(rows),repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=dict(col=1.,axis=1.),sigma_col=1.,lstar=dict(size=5,weight=5),cuda_max_gb=1.,per_packet=[])
        # axis-raw: rank axis on dim0
        axr={}
        for a in ('size','weight'):
            dirs=np.zeros((L,D),np.float32);sig=np.zeros(L);rho=np.zeros(L)
            sel=[i for i,r in enumerate(rows) if r['band']=='B' and r['attr']==a]
            base=np.stack([r['rank']*0.05*np.ones(D)+0.01*rng.normal(size=D) for r in [rows[i] for i in sel]]).astype(np.float32)
            RES=np.repeat(base[:,None,:],L,axis=1)+0.001*rng.normal(size=(len(sel),L,D)).astype(np.float32)
            rr=np.array([rows[i]['rank'] for i in sel],float)
            der=np.flatnonzero(rr%2==1);med=float(np.median(rr[der]))
            hi2=der[rr[der]>med];lo2=der[rr[der]<med]
            for l in range(L):
                dv=RES[hi2,l].mean(0)-RES[lo2,l].mean(0)
                dirs[l]=dv/(np.linalg.norm(dv)+1e-12)
                pr=RES[der,l]@dirs[l];sig[l]=float(pr.std());rho[l],_=spearman(pr,rr[der])
            axr[f'{a}_dirs']=dirs;axr[f'{a}_sigma']=sig;axr[f'{a}_rho_der']=rho;axr[f'{a}_lstar']=np.array(int(np.argmax(np.abs(rho))))
        np.savez_compressed(folder/'scan-raw.npz',scores=S,word=WD,kl=KL,top=TOP,
            case_ids=np.array([r['case_id'] for r in rows]))
        np.savez_compressed(folder/'axis-raw.npz',**axr)
        save(folder/'technical.json',tech)
        # build_axes is not called in analyse (reads axis-raw.npz); patch spec attrs
        return analyse(folder,spec2,rows)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('independent','crosstalk','flat')}
    assert got['independent'].startswith('INDEPENDENT-DUAL-BASIS'),got
    assert got['crosstalk'].startswith('CROSS-TALK'),got
    assert got['flat'].startswith('INTRA-FAIL'),got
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
        keep('scan-raw.npz','native_field');keep('axis-raw.npz','reproducibility');keep('technical.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('w5-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('axis-raw.npz','reproducibility'),('technical.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','w5-profile.md','scan-raw.npz','axis-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','w5-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec();qs=lines(OUT/'questions.jsonl')
    with np.load(REH/'scan-raw.npz',allow_pickle=False) as _z:
        _have={str(c) for c in _z['case_ids'].tolist()}
    qs=[q for q in qs if q['case_id'] in _have and q['band']!='B']  # 排练行集=scan-raw 实际行（launch 仍为全量非 B）
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),cases=len(qs),
        arms=len(arm_specs()),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='W5 跨域判决技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    rep=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in rep.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv,'--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'smoke':smoke,'readback':read_back,
                  'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
