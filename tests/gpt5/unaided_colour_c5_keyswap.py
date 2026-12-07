"""Step C5: embedding key-value swap - replace ONLY the input-embedding row of the noun's first token with the paired object's row (lm_head untouched) and ask whether the early-layer colour pointer follows the key (COLOUR_C5_KEYSWAP_PREREG_v1).

Design: 195-object 390-question file reused byte-for-byte from C1/C2/C3 (run-a14e8pwn).
Deterministic pair table built at freeze from archived winner colours: same-colour pairs
first (up to 2 per colour), then greedy different-colour pairs on the remainder; a single
leftover object stays unpaired (identity in swap arms). Parallel-arm layout (C3 style):
7 arms share every layer forward; swap arms replace x0 at the noun-first column only for
their rows; cutwrite additionally zeroes mlp+att at the noun span for layers 0-3;
lmhead-only arm is a scoring-time exchange of the two partner noun-token logits rows.
Two passes: pass A runs base only and collects noun-first residuals at all 40 layers to
build 11 colour readout directions (residual space, grouped by archived winner colour,
>=3 objects per colour, global mean subtracted, unit-normalized); pass B runs all arms and
projects each arm's noun-first state onto the directions per layer. Behaviour endpoints
reuse the C3 eleven-colour pooled scores (D15 win/rival from base). All criteria are
preregistered in COLOUR_C5_KEYSWAP_PREREG_v1.md; conclusion words capped per D10/D22.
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
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)


def snapshot_files(folder):
    return {p.name:file_sha(p) for p in Path(folder).glob('*') if p.is_file()}
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_batch_layout as previous

RESULT=REPO/'tests/gpt5/result'
FIXED=previous.FIXED
C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'
C3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'
C4_OUT=RESULT/'unaided_colour_c4_donor_v1'
OUT=RESULT/'unaided_colour_c5_keyswap_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c5_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c5_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_c5_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c5-keyswap.v1'
RUN='unaided-colour-c5-keyswap-v1'
BATCH=12
WIDTH=64
LAYERS=40
WIN=(0,1,2,3)
CAP=3600
SEED=2026120605
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,t1_flip=.60,t2_flip=.40,t3_gap=.30,t3_onset=3,same_flip=.20,cut_flip=.15,
    proj_d=.20,alpha=.05,min_group=3,anchor=.60)
MATERIAL_TAG='unaided-colour-c2-write-path.material.v1'
RAND_TAG='colour-c5-random|not-'+MATERIAL_TAG
RULE=dict(
 question='(Q1 主判) 仅换输入嵌入行（lm_head 不动）后，物名位置 B3 的十一色方向投影 argmax 是否翻转为配对物体颜色（T1）？(Q2) 行为端十一色胜出色是否向配对颜色移动（T2）？(Q3) 时间签名：投影翻转 onset 是否 ≤B3（T3）？(Q4) 换键+切断 B0–B3 写入后转移是否消失（计算性）？同色/随机/lmhead 对照是否干净？',
 material='复用 C1/C2/C3 同一 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用 run-a14e8pwn 题目文件、分块与行序。配对表在 freeze 时从归档 case_results 的十一色胜出色确定性构建：同色对优先（每色至多 2 对），余量贪心跳配异色对，落单物体不换。全部材料已开放，本轮是键值因果检验，不是候选盲测。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64，与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末包重复前向逐位相等。两遍前向：pass A 仅 base，采集物名首 token 残差全 40 层，按归档胜出色分组（组≥3 物）构建十一色读出方向（残差空间、扣全局均值、单位化，R-MET-29 附随机方向锚）；pass B 并行臂逐层前向，逐层把各臂物名首 token 状态投影到方向上。干预=嵌入查找钩子：物名首 token 的 x0 行替换为配对物体首 token 行（仅输入嵌入；lm_head 行不动）。',
 arms='base；sham@0；swap-diff（diff 对行换键）；swap-same（same 对行换键）；swap-rnd（全行换确定性伪随机物体键，种子 sha256(RAND_TAG) 与材料解耦 R-MET-47/51）；swapdiff-cutwrite（换键 + B0–B3 mlp+att 双通道物名 span 置零）；swap-diff-lmhead（前向同 base，计分时交换配对两物体首 token 的 logits 行）。共 7 臂。R-MTH-37：臂字段显式（kind,tgt），臂差异断言（换键行 logits 最大差 >0；cutwrite vs swap-diff >0）。',
 endpoints='行为终点：全词表 KL(基线‖臂)；十一色组分 M（D15：胜出/竞争色由 base 定）；实际首 token；十一色胜出色是否变为配对色。投影终点：物名首 token 逐层十一色方向投影 argmax。技术锚：base 与 run-a14e8pwn 归档逐值相等。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：390/390 base 与归档逐值相等；末包重复前向逐位相等；sham KL≤0.02；依赖文件 sha 冻结后不变；方向表有效性锚：base 投影 argmax@B3 与归档胜出色一致率 ≥0.60（过不了记 DIR-ANCHOR-FAIL）。臂族接线自检：|swap-diff−base|（换键行）与 |cutwrite−swap-diff| 的 logits 最大差均 >0。lmhead-only 对照 KL≤0.02。任一不过记 TECH-FAIL。',
 main='T1（写入端）：swap-diff 在 B3 投影 argmax==配对色 的对象级占比 ≥0.60，置换检验（BOOT 次对象级配对色置换）p<0.05。T2（行为端）：swap-diff 行为胜出色==配对色 占比 ≥0.40；same 对照翻转率 ≤0.20。T3（时间签名）：逐层投影翻转净增量曲线（swap-diff − base）首过 0.30 的层号 onset，onset≤3 为写入窗签名。计算性：swapdiff-cutwrite 行为翻转 ≤0.15 → COMPUTED-PTR；否则 EMB-DIRECT。合并：T1∧T2∧(T3 onset≤3)→KEY-FOLLOWS-SWAP；T2 过∧T1 不过→KEY-LATE；其余→KEY-STATIC。',
 verdict='1 技术门未过→TECH-FAIL。2 T1∧T2 均不过→KEY-STATIC（键=嵌入行形态否定，附 MDE D19/D23；只否定该键形态，不否定双通路）。3 T2 过∧T1 不过→KEY-LATE（键在晚层读出端）。4 T1∧T2∧T3→KEY-FOLLOWS-SWAP（E 集 +1：路由键=嵌入行）。5 计算性副门独立记 COMPUTED-PTR|EMB-DIRECT。6 SPECIFIC：same/lmhead/sham 全净→SPECIFIC，任一破→CONFOUNDED。判决后不调阈值；修订仅预注册追加 §10。',
 power='195 物体整群配对自助（同 C3 口径）：d=0.20 功效≈0.99（tools/power_analysis 实算随协议报告，D23）。预算 GPU 3600 s（两遍前向 ≈1.6×C3 每包成本）；smoke 4 包先行，projected < CAP×0.5 方可 launch。',
 scope='只检验「键=输入嵌入行」形态：换键同时改变词义身份全部下游，行为端是整键效应，写入端 T1+T3 定位键作用层；物名 span 首 token 为主判、全 span 报告。KEY-STATIC 不否定双通路寻址（键可能在门控输入其他坐标或晚层供体）。E 集：KEY-FOLLOWS-SWAP→+1；KEY-STATIC→记 NULL 禁同子空间再开（D12 家族第 1/3 轮）。跨运行锚只锚种子不变量（R-MET-51）。')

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


def archived_winners():
    """family -> winner colour index, from the archived eleven-colour scores (D15 label source)."""
    agg={}
    for r in lines(FIXED/'case_results.jsonl'):
        agg.setdefault(r['family_id'],[]).append(r['scores'][0])
    return {fam:int(np.argmax(np.mean(ss,0))) for fam,ss in agg.items()}


def pair_table():
    """Deterministic pairs: same-colour pairs first (<=2 per colour), then greedy diff pairs; leftovers unpaired."""
    win=archived_winners()
    objs=sorted(win)
    pairs=[];used=set()
    by_col={}
    for o in objs:
        by_col.setdefault(win[o],[]).append(o)
    for c in sorted(by_col):
        grp=[o for o in by_col[c] if o not in used]
        for k in range(0,min(2,len(grp)//2)*2,2):
            pairs.append(dict(a=grp[k],b=grp[k+1],kind='same'));used.add(grp[k]);used.add(grp[k+1])
    rest=[o for o in objs if o not in used]
    while len(rest)>=2:
        a=rest[0]
        j=next((k for k in range(1,len(rest)) if win[rest[k]]!=win[a]),None)
        if j is None:
            pairs.append(dict(a=a,b=rest[1],kind='same'));rest=rest[2:]
        else:
            pairs.append(dict(a=a,b=rest[j],kind='diff'));rest.pop(j);rest.remove(a)
    pmap={};kind={}
    for p in pairs:
        pmap[p['a']]=p['b'];pmap[p['b']]=p['a'];kind[p['a']]=p['kind'];kind[p['b']]=p['kind']
    return pairs,{o:kind.get(o,'none') for o in objs},list(rest),win


def noun_first_token():
    out={}
    for q in lines(FIXED/'questions.jsonl'):
        out.setdefault(q['family_id'],int(q['input_ids'][q['span'][0]]))
    return out


def arm_specs():
    return [dict(name='base',kind='none',tgt='none'),
            dict(name='sham@0',kind='none',tgt='none'),
            dict(name='swap-diff',kind='swap',tgt='diff'),
            dict(name='swap-same',kind='swap',tgt='same'),
            dict(name='swap-rnd',kind='swap',tgt='rnd'),
            dict(name='swapdiff-cutwrite',kind='swapcut',tgt='diff'),
            dict(name='swap-diff-lmhead',kind='lmhead',tgt='diff')]


def packets(qs):
    out=[]
    for split in ('train','validation','test'):
        rows=[q for q in qs if q['split']==split]
        assert rows
        out+=[dict(split=split,rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]
    return out


def dependencies():
    names=['tests/gpt5/unaided_colour_c1_noun_path_localize.py','tests/gpt5/unaided_colour_c2_write_path_localize.py',
           'tests/gpt5/unaided_colour_c3_write_layers.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_c3_write_layers_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c4_donor_v1/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C5_KEYSWAP_PREREG_v1.md','research/gpt5/docs/COLOUR_C3_WRITE_LAYERS_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=THRESHOLDS['proj_d']
    pw=module.achieved_power(195,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='195 objects (two frames each, grouped bootstrap)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,195,.10),
        mde_note='MDE reported for KEY-STATIC before exclusion-set entry (D19/D23)')


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    pairs,kind,unpaired,win=pair_table()
    nft=noun_first_token()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_TAG.encode()).digest()[:8],'little'))
    objs=sorted(win)
    rnd={o:objs[int(rng.integers(0,len(objs)))] for o in objs}
    return dict(choices=sel['choices'],colors=sel['colors'],
        pairs=[dict(a=p['a'],b=p['b'],kind=p['kind'],tok_a=nft[p['a']],tok_b=nft[p['b']]) for p in pairs],
        pair_kind=J(kind),unpaired=list(unpaired),winner=J({k:int(v) for k,v in win.items()}),
        rnd_partner=J(rnd),noun_first=J(nft),arms=[a['name'] for a in arm_specs()],
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest(),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),layers=LAYERS,batch=BATCH,width=WIDTH)


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','键值'),('q','嵌入行'),('q','交换'),('q','keyswap'),('q','路由键')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('A14',FIXED),('C2',C2_OUT),('C3',C3_OUT),('C4',C4_OUT)):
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
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert sha==old['dataset']['questions_file_sha256'] and len(qs)==390 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(len(q['input_ids'])<=WIDTH for q in qs) and len({q['case_id'] for q in qs})==390
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：嵌入键值交换——路由键=嵌入行的因果检验（C5）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（键值）：仅换输入嵌入行使 B3 投影 argmax 翻转为配对色（T1≥0.60）、行为翻转 ≥0.40、onset≤B3 → KEY-FOLLOWS-SWAP；备择一（晚层键）：行为动、写入端投影不动 → KEY-LATE；备择二（静态键）：换键与 sham 不可区分 → KEY-STATIC（E 集记 NULL）；备择三：TECH-FAIL。',
        alternatives='换键行 logits 无变化（接线败）；same/lmhead 对照显著变化（混杂 CONFOUNDED）；cutwrite 不塌缩（EMB-DIRECT，与 C3 嵌入钉死 4.7% 冲突须修订）；方向表有效性锚不过（DIR-ANCHOR-FAIL）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c5-keyswap',revision='v1',case_count=390,exposure=RULE['material']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_first_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,arms=len(arm_specs()),pairs=len(spec['pairs']),
        same=sum(1 for p in spec['pairs'] if p['kind']=='same'),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    assert fam['swap']>0 and fam['cut']>0,'arm-family wiring gate failed: swap/cutwrite must change the forward'
    _cum=[x['seconds'] for x in (st.get('per_packet') or [])]
    _d=[_cum[0]-st.get('load_seconds',0.)]+[b-a for a,b in zip(_cum,_cum[1:])] if len(_cum)>1 else []
    _pace=float(np.median(_d)) if _d else float(st.get('pace_seconds',st['seconds']))
    assert _pace*(390//BATCH+3)+st.get('load_seconds',0.)<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_specs()) and (REH/'c5-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C5_KEYSWAP_PREREG_v1 的预注册执行：仅换输入嵌入行（lm_head 不动）的键值交换——T1 写入端投影翻转 / T2 行为翻转 / T3 时间签名 / 计算性 cutwrite 副门 + 同色/随机/lmhead 三对照。材料为 C1 同一已开放 390 题逐位复用。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_cols(rows,width=WIDTH):
    """Right-aligned layout; returns noun span mask (BATCH,W) and noun-first column (BATCH,)."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    span=np.zeros((len(rows),width),dtype=bool)
    first=np.zeros(len(rows),dtype=np.int64)
    for i,q in enumerate(rows):
        cols=[off[i]+s for s in q['span']]
        assert len(set(cols))==len(q['span']) and all(2<=c<=off[i]+len(q['input_ids'])-2 for c in cols)
        span[i,cols]=True
        first[i]=off[i]+q['span'][0]
    return span,first


def setup(model,rows):
    t=model.t
    padded=rows+[rows[-1]]*(BATCH-len(rows))
    ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(padded):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    span,first=make_cols(padded)
    return dict(padded=padded,ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),
                x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
                span=t.as_tensor(span,device='cuda'),first=t.as_tensor(first,device='cuda'))


def swap_tokens(spec,padded,arm):
    """Per-row partner noun-first token id for the given arm; identity rows keep their own token."""
    nft=spec['noun_first'];pmap={p['a']:p for p in spec['pairs']};pmap.update({p['b']:p for p in spec['pairs']})
    kind=spec['pair_kind'];rndp=spec['rnd_partner'];vals=[]
    for q in padded:
        fam=q['family_id'];own=int(nft[fam]);p=pmap.get(fam)
        if arm['kind']=='swap' and arm['tgt']=='diff':
            vals.append(int(p['tok_b']) if p and p['kind']=='diff' else own)
        elif arm['kind']=='swap' and arm['tgt']=='same':
            vals.append(int(p['tok_b']) if p and p['kind']=='same' else own)
        elif arm['kind']=='swap' and arm['tgt']=='rnd':
            vals.append(int(nft[rndp[fam]]))
        elif arm['kind']=='swapcut':
            vals.append(int(p['tok_b']) if p and p['kind']=='diff' else own)
        else:
            vals.append(own)
    return vals


def partner_colour(spec,rows,arm):
    """Per-row partner colour index (for flip endpoints); identity rows keep their own winner."""
    win=spec['winner'];pmap={p['a']:p for p in spec['pairs']};pmap.update({p['b']:p for p in spec['pairs']})
    rndp=spec['rnd_partner'];vals=[]
    for q in rows:
        fam=q['family_id'];p=pmap.get(fam)
        if arm['tgt']=='diff' and p and p['kind']=='diff':
            vals.append(int(win[p['b'] if p['a']==fam else p['a']]))
        elif arm['tgt']=='same' and p and p['kind']=='same':
            vals.append(int(win[p['b'] if p['a']==fam else p['a']]))
        elif arm['tgt']=='rnd':
            vals.append(int(win[rndp[fam]]))
        else:
            vals.append(int(win[fam]))
    return np.array(vals,np.int64)


def build_dirs(res,spec,rows):
    """res (rows,40,H) fp16 base noun-first residuals; rows=pass A 实际行（与 res 行序一致）; dirs (40,11,H) fp32."""
    win=spec['winner']
    fams=[q['family_id'] for q in rows]
    R=res.astype(np.float32)
    glob=R.mean(0)  # (40,H)
    dirs=np.zeros((LAYERS,len(COLORS),R.shape[-1]),np.float32)
    zero=np.zeros((LAYERS,len(COLORS)),bool)
    counts={}
    for c in range(len(COLORS)):
        rows=[i for i,f in enumerate(fams) if win[f]==c]
        counts[c]=len(rows)
        if len(rows)<THRESHOLDS['min_group']:
            zero[:,c]=True;continue
        dirs[:,c,:]=R[rows].mean(0)-glob
        nrm=np.linalg.norm(dirs[:,c,:],axis=1,keepdims=True)
        dirs[:,c,:]/=np.maximum(nrm,1e-8)
        zero[:,c]=nrm[:,0]<1e-6
    return dirs,zero,counts


def run_packet(model,packet,spec,choices,arms,names,dirs_t,repeat,start,progress,index,total,archived=None):
    import torch as t
    from real_object_color_atlas import logits_info
    n=packet['real'];c=setup(model,packet['rows'])
    ang=model.rope(c['x'].cuda(),c['position']);mask=c['mask'];x0=c['x'].cuda()
    first=c['first'];span=c['span'];padded=c['padded']
    K=len(COLORS)
    proj=np.zeros((len(arms),n,LAYERS,K),np.float16)
    states=[]
    for a in arms:
        x=x0.clone()
        if a['kind'] in ('swap','swapcut'):
            tok=t.tensor(swap_tokens(spec,padded,a),dtype=t.long,device='cuda')
            new=model.decoder.embed_tokens(tok)
            x[t.arange(BATCH,device='cuda'),first,:]=new
        states.append(x)
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,a in enumerate(arms):
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,mask).reshape_as(x)
                att=layer.self_attn.o_proj(z)
                if a['kind']=='swapcut' and b in WIN:
                    att=att.masked_fill(span[:,:,None],0.)
                p=x+att
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                if a['kind']=='swapcut' and b in WIN:
                    hh=hh.masked_fill(span[:,:,None],0.)
                states[ai]=p+layer.mlp.down_proj(hh)
        if dirs_t is not None:
            for ai in range(len(arms)):
                st=states[ai][t.arange(n,device=states[ai].device),first[:n]].float()
                proj[ai,:,b,:]=(st@dirs_t[b].T).cpu().numpy().astype(np.float16)
        if b==0 or b%10==9:
            progress(f'passB packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    lg=[model.logits(x[:n,-1]) for x in states]
    for ai,a in enumerate(arms):
        if a['kind']=='lmhead':
            lx=lg[ai]
            for i,q in enumerate(padded[:n]):
                fam=q['family_id'];p={**{pp['a']:pp for pp in spec['pairs']},**{pp['b']:pp for pp in spec['pairs']}}.get(fam)
                if p and p['kind']=='diff':
                    ta,tb=int(p['tok_a']),int(p['tok_b'])
                    tmp=lx[i,ta].clone();lx[i,ta]=lx[i,tb];lx[i,tb]=tmp
    base=lg[0];bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    pooled=t.stack([logits_info(l,choices) for l in lg],0)
    S=pooled.cpu().numpy()
    KL=[np.zeros(n,np.float32)];PROB=[lp.gather(1,top[:,None])[:,0].exp().cpu().numpy()]
    for l in lg[1:]:
        lf=l.float();lq=lf.log_softmax(-1)
        KL.append(((lp.exp()*(lp-lq)).sum(-1)).cpu().numpy())
        PROB.append(lq.gather(1,top[:,None])[:,0].exp().cpu().numpy())
    KL=np.stack(KL)
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in packet['rows']])
    if archived is not None:
        info['archive_exact']=int(sum(S[0,i].tolist()==archived[packet['rows'][i]['case_id']]['scores'][0]
            and int(top[i].cpu())==archived[packet['rows'][i]['case_id']]['top'][0] for i in range(n)))
    info['family_max_abs']=dict(
        swap=float((lg[2].float()-bf).abs().max()),
        cut=float((lg[5].float()-lg[2].float()).abs().max()),
        lmhead=float((lg[6].float()-bf).abs().max()))
    info['sham_max_kl']=float(KL[1].max())
    if repeat:
        c2=setup(model,packet['rows'])
        ang2=model.rope(c2['x'].cuda(),c2['position'])
        xb=c2['x'].cuda()
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang2)
                z=model.attention(layer,q,k,v,mask).reshape_as(xb)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(hh)
        again=model.logits(xb[:n,-1])
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),kl=KL,top=top.cpu().numpy(),
        proj=proj)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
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
    arms=arm_specs();names=[a['name'] for a in arms]
    tech=[];start=monotonic()
    print(f'Loading BF16 Qwen3-14B engine; {len(packs)} packets x {len(arms)} arms x2 passes; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        t0_load=monotonic();model=bounded_engine(Engine)();load_seconds=round(monotonic()-t0_load,1)
        try:
            archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
            # ---- pass A: base noun-first residuals for direction building ----
            resl=[];tot=len(packs)*2
            done=0
            for index,packet in enumerate(packs):
                c=setup(model,packet['rows'])
                n=packet['real']
                ang=model.rope(c['x'].cuda(),c['position']);mask=c['mask']
                xb=c['x'].cuda();first=c['first']
                rl=[]
                for b in range(LAYERS):
                    with model.block(b) as layer:
                        q,k,v=model.qkv(layer,xb,ang)
                        z=model.attention(layer,q,k,v,mask).reshape_as(xb)
                        p=xb+layer.self_attn.o_proj(z)
                        h=layer.post_attention_layernorm(p)
                        hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                        xb=p+layer.mlp.down_proj(hh)
                    rl.append(xb[t.arange(n,device=xb.device),first[:n]].float().cpu().numpy().astype(np.float16))
                resl.append(np.stack(rl,1))
                done+=1
                progress(f'passA packet {done}/{tot}',done,tot,start,model)
            RES=np.concatenate(resl,0)  # (rows,40,H) fp16
            dirs_np,zero,counts=build_dirs(RES,spec,[r for p in packs for r in p['rows']])
            dirs_t=t.as_tensor(dirs_np,device='cuda',dtype=t.float32)
            # random direction anchor (R-MTH-29/D6): 11 random unit dirs per layer
            rrng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_TAG.encode()).digest()[:8],'little'))
            rand_dirs=rrng.normal(size=(LAYERS,len(COLORS),dirs_np.shape[-1])).astype(np.float32)
            rand_dirs/=np.linalg.norm(rand_dirs,axis=2,keepdims=True)+1e-8
            rand_t=t.as_tensor(rand_dirs,device='cuda',dtype=t.float32)
            # ---- pass B: all arms ----
            coll={k:[] for k in ('scores','kl','proj')};tops=[]
            for index,packet in enumerate(packs):
                out=run_packet(model,packet,spec,choices,arms,names,dirs_t,(smoke or rehearsal) or index==len(packs)-1,
                    start,progress,index,len(packs),archived)
                tech.append(J(out['info'])|dict(seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3)))
                print(json.dumps({k:v for k,v in J(out['info']).items() if k!='case_ids'},ensure_ascii=False),flush=True)
                for k in ('scores','kl','proj'):
                    coll[k].append(out[k])
                tops.append(out['top'])
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),
                seconds=round(monotonic()-start,1),load_seconds=load_seconds,
                pace_seconds=round((monotonic()-start-load_seconds)/max(1,len(tech)),1),arms=len(arms),
                archive_exact=sum(x.get('archive_exact',0) for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool([x for x in tech if 'repeat_equal' in x]) and all(x['repeat_equal'] for x in tech if 'repeat_equal' in x),
                repeat_max_abs=max([x['repeat_max_abs'] for x in tech if 'repeat_equal' in x] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),
                family_max_abs={k:max(x['family_max_abs'][k] for x in tech) for k in ('swap','cut','lmhead')},
                dir_group_counts=J(counts),dir_zero_layers=int(zero.sum()),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[c for x in tech for c in x['case_ids']]
            np.savez_compressed(dest/'scan-raw.npz',
                scores=np.concatenate(coll['scores'],1),kl=np.concatenate(coll['kl'],1),
                proj=np.concatenate(coll['proj'],1),top=np.concatenate(tops,0),
                case_ids=np.array(order))
            del RES
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def bootstat(X,draws):
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()),lo=float(X.mean()),hi=float(X.mean()),p=0. if X.mean()>0 else 1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def analyse(work,spec,qs,out=None,archive_gate=True):
    work=Path(work);out=work if out is None else Path(out)
    th=spec['thresholds']
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    order=[str(c) for c in raw['case_ids'].tolist()]
    perm=np.array([order.index(q['case_id']) for q in qs])  # R-MTH-38: question-file order
    S=raw['scores'].astype(np.float32)[:,perm,:]
    KL=raw['kl'].astype(np.float32)[:,perm]
    PR=raw['proj'].astype(np.float32)[:,perm,:,:]
    TOP=raw['top'][perm]
    arms=spec['arms'];nm={n:i for i,n in enumerate(arms)}
    win=spec['winner'];kind=spec['pair_kind']
    fams=[q['family_id'] for q in qs]
    fam_idx={f:i for i,f in enumerate(sorted(set(fams)))}
    obj=np.array([fam_idx[f] for f in fams])
    b3=3
    # row subsets
    diff_mask=np.array([kind[f]=='diff' for f in fams])
    same_mask=np.array([kind[f]=='same' for f in fams])
    pmap={p['a']:p for p in spec['pairs']};pmap.update({p['b']:p for p in spec['pairs']})
    rndp=spec['rnd_partner']
    part_col=np.full(len(qs),-1,np.int64)
    for i,q in enumerate(qs):
        f=q['family_id'];p=pmap.get(f)
        if kind[f]=='diff':part_col[i]=int(win[p['b'] if p['a']==f else p['a']])
        elif kind[f]=='same':part_col[i]=int(win[p['b'] if p['a']==f else p['a']])
        else:part_col[i]=int(win[f])
    rnd_col=np.array([int(win[rndp[f]]) for f in fams])
    base_col=np.array([int(win[f]) for f in fams])
    # direction anchor: base arm projection argmax@B3 vs archived winner
    anchor=float((PR[nm['base'],:,b3,:].argmax(-1)==base_col).mean())
    # T1: diff rows, swap-diff arm, projection argmax == partner colour
    def proj_flip(arm_key,mask):
        pr=PR[nm[arm_key]][mask]
        pc=part_col[mask]
        return (pr[:,b3,:].argmax(-1)==pc).astype(np.float64),pr
    f1,_=proj_flip('swap-diff',diff_mask)
    # object-level permutation over partner colours (T1)
    pr1=PR[nm['swap-diff']][diff_mask][:,b3,:].argmax(-1)
    dpos=np.flatnonzero(diff_mask);dobj=obj[dpos]
    objs_diff=sorted(set(dobj.tolist()))
    comp=np.arange(len(dpos))
    rows_by_obj=[comp[dobj==o] for o in objs_diff]
    col_pool=[int(part_col[dpos[r[0]]]) for r in rows_by_obj]
    rng=np.random.default_rng(spec['seed'])
    null=np.zeros(spec['bootstrap'],np.float64)
    for bb in range(spec['bootstrap']):
        pc=rng.permutation(col_pool)
        null[bb]=float(np.mean([(pr1[r]==pc[k]).mean() for k,r in enumerate(rows_by_obj)]))
    t1_obs=float(np.mean([(pr1[r]==c).mean() for r,c in zip(rows_by_obj,col_pool)]))
    t1_p=float((1+int((null>=t1_obs).sum()))/(1+spec['bootstrap']))
    t1_pass=bool(t1_obs>=th['t1_flip'] and t1_p<th['alpha'])
    # T3 onset: per-layer net flip (swap-diff − base) on diff rows
    curve=[]
    for l in range(LAYERS):
        a1=(PR[nm['swap-diff']][diff_mask][:,l,:].argmax(-1)==part_col[diff_mask]).mean()
        a0=(PR[nm['base']][diff_mask][:,l,:].argmax(-1)==part_col[diff_mask]).mean()
        curve.append(float(a1-a0))
    onset=next((l for l,v in enumerate(curve) if v>=th['t3_gap'] and all(x>=th['t3_gap']*0.5 for x in curve[l:l+4])),LAYERS)
    t3_pass=bool(onset<=th['t3_onset'])
    # T2 behaviour（D15：same 对照「翻转率」按 base 竞争色口径——配对色=自身色平凡恒 1.0，竞争色才是行为改变）
    K=S.shape[-1]
    baseS=S[nm['base']];bwin=baseS.argmax(-1)
    btmp=baseS.copy();btmp[np.arange(len(btmp),dtype=np.int64),bwin]=-np.inf
    rival_col=btmp.argmax(-1)
    def beh_flip(arm_key,mask,pc):
        sel=np.flatnonzero(mask)
        if len(sel)==0:
            return 0.
        return float((S[nm[arm_key]][sel].argmax(-1)==pc).mean())
    t2_obs=beh_flip('swap-diff',diff_mask,part_col[diff_mask])
    same_flip=beh_flip('swap-same',same_mask,rival_col[same_mask])
    rnd_flip=beh_flip('swap-rnd',np.ones(len(qs),bool),rnd_col)
    t2_pass=bool(t2_obs>=th['t2_flip'] and same_flip<=th['same_flip'])
    # same-control M shift (paired, object-grouped)
    K=S.shape[-1]
    def M_of(arm_key,mask):
        s=S[nm[arm_key]][mask];bs=S[nm['base']][mask]
        w=bs.argmax(-1)
        rival=np.array([np.argsort(bs[i])[-2] for i in range(len(bs))],dtype=np.int64)
        return s[np.arange(len(s),dtype=np.int64),w]-s[np.arange(len(s),dtype=np.int64),rival]-(bs[np.arange(len(bs),dtype=np.int64),w]-bs[np.arange(len(bs),dtype=np.int64),rival])
    m_same=M_of('swap-same',same_mask)
    # canonical object-grouped draws (R-MET-50): each object contributes exactly two frames
    members=[np.flatnonzero(obj==o) for o in sorted(set(obj.tolist()))]
    assert all(len(m)==2 for m in members),'each object must contribute exactly two frames'
    pair=np.array(members);F=len(pair)
    draws=pair[rng.integers(0,F,size=(spec['bootstrap'],F))].reshape(spec['bootstrap'],-1)
    spos=np.flatnonzero(same_mask);sobj=obj[spos]
    smembers=[np.arange(len(spos))[sobj==o] for o in sorted(set(sobj.tolist()))]
    spair=np.array(smembers);F2=len(spair)
    sdraws=spair[rng.integers(0,max(1,F2),size=(spec['bootstrap'],max(1,F2)))].reshape(spec['bootstrap'],-1) if F2 else np.zeros((spec['bootstrap'],0),np.int64)
    same_boot=bootstat(m_same,sdraws) if F2 else dict(mean=0.,lo=0.,hi=0.,p=1.,degenerate=True,d=None)
    # static-branch MDE on behaviour flip (object-grouped)
    beh_ind=(S[nm['swap-diff']][dpos].argmax(-1)==part_col[dpos]).astype(np.float64)
    dpair=np.array([comp[dobj==o] for o in objs_diff])
    ddraws=dpair[rng.integers(0,len(dpair),size=(spec['bootstrap'],len(dpair)))].reshape(spec['bootstrap'],-1)
    mde_boot=bootstat(beh_ind,ddraws)
    # computed pointer
    cut_flip=beh_flip('swapdiff-cutwrite',diff_mask,part_col[diff_mask])
    computed='COMPUTED-PTR' if cut_flip<=th['cut_flip'] else 'EMB-DIRECT'
    # controls
    lmhead_kl=float(KL[nm['swap-diff-lmhead']].max())
    specific=bool(same_flip<=th['same_flip'] and lmhead_kl<=th['sham'] and tech['sham_max_kl']<=th['sham'])
    tech_ok=bool((not archive_gate or (tech['archive_exact']==tech['archive_total']==len(qs))) and tech['repeat_equal']
        and tech['sham_max_kl']<=th['sham'] and tech['family_max_abs']['swap']>0 and tech['family_max_abs']['cut']>0
        and anchor>=th['anchor'])
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门/方向锚）',next_step='按失败门定位（DIR-ANCHOR-FAIL 则重审方向构建）')
    elif t1_pass and t2_pass and t3_pass:
        verdict=dict(verdict=f'KEY-FOLLOWS-SWAP × {computed} × {"SPECIFIC" if specific else "CONFOUNDED"}（E2 因果）',
            next_step='路由键=嵌入行成立（E 集+1）：下一步 P3b 参数级（剂量/方向细扫）与 W5 跨域、C6 竞争合并解读')
    elif t2_pass and not t1_pass:
        verdict=dict(verdict=f'KEY-LATE × {computed} × {"SPECIFIC" if specific else "CONFOUNDED"}',
            next_step='键在晚层读出端：C4 供体溯源结果合并解读，B0–B3 写入端改查门控输入坐标')
    else:
        verdict=dict(verdict=f'KEY-STATIC × {computed} × {"SPECIFIC" if specific else "CONFOUNDED"}（MDE d={mde_boot["d"]}）',
            next_step='键=嵌入行形态否定（E 集记 NULL）：写入端改查门控输入 z 的其他坐标或晚层供体重推导')
    conclusion=dict(schema='unaided-colour-c5-keyswap.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        dir_anchor=round(anchor,4),t1=dict(obs=round(t1_obs,4),p_perm=round(t1_p,5),pass_=t1_pass),
        t2=dict(obs=round(t2_obs,4),same_flip=round(same_flip,4),rnd_flip=round(rnd_flip,4),pass_=t2_pass),
        t3=dict(onset=int(onset),curve=[round(v,4) for v in curve],pass_=t3_pass),
        computed=computed,cut_flip=round(cut_flip,4),lmhead_kl=round(lmhead_kl,5),
        same_control=J(same_boot),verdict=J(verdict),power=spec.get('power'),
        gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 arm fields + wiring assertions; R-MTH-38 analyse reorders by case_id; R-MET-47/51 decoupled rnd keys; R-MET-29 random direction anchor; D15 win/rival from base; object-grouped bootstrap (R-MET-50).')
    prof=['# C5 嵌入键值交换 剖面','',
        f"方向锚 base argmax@B3 一致率: {anchor:.3f}（门 ≥{th['anchor']}）",
        f"T1 投影翻转(diff 行, B3): {t1_obs:.3f} (perm p={t1_p}) -> {'PASS' if t1_pass else 'FAIL'}",
        f"T2 行为翻转: {t2_obs:.3f} | same 对照: {same_flip:.3f} | rnd: {rnd_flip:.3f} -> {'PASS' if t2_pass else 'FAIL'}",
        f"T3 onset=L{onset}（净翻转曲线首过 {th['t3_gap']}）-> {'PASS' if t3_pass else 'FAIL'}",
        f"计算性: cutwrite 翻转 {cut_flip:.3f} -> {computed} | lmhead KL={lmhead_kl:.4f}",
        f"same 对照 M 配对差: {J(same_boot)}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c5-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),family=str(q['family_id']),frame=int(q['frame']),
                base_winner=COLORS[base_col[i]],partner_kind=str(kind[q['family_id']]),
                partner_colour=COLORS[part_col[i]] if part_col[i]>=0 else None,
                base_m=round(float(S[nm['base']][i,base_col[i]]-np.sort(S[nm['base']][i])[-2]),5),
                swapdiff_winner=COLORS[int(S[nm['swap-diff']][i].argmax())],
                proj_b3_base=int(PR[nm['base']][i,b3,:].argmax()),proj_b3_swap=int(PR[nm['swap-diff']][i,b3,:].argmax()))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def synth_rows(n_obj=24):
    qs=[]
    for i in range(n_obj):
        for frame in (0,1):
            qs.append(dict(case_id=f'S{i}-{frame}',family_id=f'fam{i}',frame=frame,split='train',
                prompt='x',input_ids=list(range(10)),span=[2,3],expected='red'))
    return qs


def selftest():
    spec=dict(provisional_spec())
    n_obj=24
    fams=[f'fam{i}' for i in range(n_obj)]
    win_syn={f:i%len(COLORS) for i,f in enumerate(fams)}
    pairs=[dict(a=fams[i],b=fams[i+1],kind='diff',tok_a=100+i,tok_b=100+i+1) for i in range(0,n_obj,2)]
    spec['winner']=J(win_syn)
    spec['pairs']=pairs
    spec['pair_kind']=J({f:'diff' for f in fams})
    spec['rnd_partner']=J({f:fams[(i+1)%n_obj] for i,f in enumerate(fams)})
    spec['noun_first']=J({f:100+i for i,f in enumerate(fams)})
    A=len(arm_specs());n=2*n_obj;L=LAYERS;K=len(COLORS)
    qs=synth_rows(n_obj)
    pmap={p['a']:p for p in pairs};pmap.update({p['b']:p for p in pairs})
    def scen(kind_key):
        folder=SYNTHETIC/kind_key;folder.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(11)
        follow={'keyswap':1.0,'late':0.0,'static':0.0,'cutleak':1.0}[kind_key]
        beh={'keyswap':1.0,'late':1.0,'static':0.0,'cutleak':1.0}[kind_key]
        cut={'keyswap':0.0,'late':0.0,'static':0.0,'cutleak':1.0}[kind_key]
        scores=np.zeros((A,n,K),np.float32);kl=np.zeros((A,n),np.float32)
        proj=np.zeros((A,n,L,K),np.float16);top=np.zeros(n,np.int64)
        for i,q in enumerate(qs):
            f=q['family_id'];w=win_syn[f]
            p=pmap[f];pw=win_syn[p['b'] if p['a']==f else p['a']]
            top[i]=w
            for c in range(K):
                scores[0,i,c]=3.+(1.2 if c==w else 0.)+0.02*rng.normal()
            scores[1,i]=scores[0,i]  # sham
            scores[6,i]=scores[0,i]  # lmhead: identity forward
            for arm_idx,flip_beh in ((2,beh),(3,0.),(4,beh),(5,cut)):
                s=np.full(K,3.);s[pw]=3.+flip_beh;s[w]=3.+(0.2 if flip_beh>0.5 else 1.2)
                scores[arm_idx,i]=s
            src=np.eye(K)[pw] if follow>0.5 else np.eye(K)[w]
            proj[2,i,:,:]=src.astype(np.float16)
            proj[0,i,:,:]=np.eye(K)[w].astype(np.float16)
        tech=dict(layout=[2,10],smoke=False,packets=1,rows=n,seconds=1.,arms=A,
            archive_exact=n,archive_total=n,repeat_equal=True,repeat_max_abs=0.,sham_max_kl=0.,
            family_max_abs=dict(swap=1.,cut=1.,lmhead=0.),dir_group_counts={c:4 for c in range(K)},dir_zero_layers=0,
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=kl,proj=proj,top=top,
            case_ids=np.array([q['case_id'] for q in qs]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs)['verdict']['verdict']
    got={s2:scen(s2) for s2 in ('keyswap','late','static','cutleak')}
    assert got['keyswap'].startswith('KEY-FOLLOWS-SWAP'),got
    assert got['late'].startswith('KEY-LATE'),got
    assert got['static'].startswith('KEY-STATIC'),got
    assert 'EMB-DIRECT' in got['cutleak'],got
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
        save(work/'conclusion.json',conclusion);keep('c5-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','c5-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c5-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec()
    qs=lines(OUT/'questions.jsonl')
    with np.load(REH/'scan-raw.npz',allow_pickle=False) as z:
        have={str(c) for c in z['case_ids'].tolist()}
    qs=[q for q in qs if q['case_id'] in have]  # 排练只分析实际运行的行（R-MTH-38 顺序不变）
    conclusion=analyse(REH,spec,qs,archive_gate=False)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),bands=1,cases=len(qs),
        arms=len(arm_specs()),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C5 嵌入键值交换技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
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
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'smoke':smoke,'readback':read_back,
                  'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
