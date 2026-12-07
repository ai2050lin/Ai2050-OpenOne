"""Step C2: who writes the colour into the noun-span representation - cumulative cut of MLP vs attention residual writes at the span tokens themselves."""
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
OUT=RESULT/'unaided_colour_c2_write_path_v2'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_c2_smoke_v2'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_c2_selftest_v2'
REH=REPO/'tests/gpt5_temp/unaided_colour_c2_rehearsal_v2'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-c2-write-path.v2'
RUN='unaided-colour-c2-write-path-v2'
BATCH=12
WIDTH=64
LAYERS=40
POINTS=(1,4,8,12,16,20,24,27,30,33,36,40)
BATCH_NO=12
CAP=5400
SEED=2026120601
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
SMOKE_PACKETS=(0,19,20,33)
THRESHOLDS=dict(sham=.02,drop_d=.20,spec_d=.20,alpha=.05,recall=.50)
MATERIAL_TAG='unaided-colour-c2-write-path.material.v1'
RULE=dict(
 question='(Q1) 「按物体索引的颜色」是谁写进物名 span 表示的：逐层累计切断物名位置的 MLP 写入或注意力写入（残差加法项置零），行为终点在哪个层窗口崩塌？(Q2) 崩塌是否颜色特异（对照同宽度随机 token 位置的同类切断）？(Q3) MLP 与注意力两条通道哪条主导——写入窗口是否在 B28 读出窗口（C1 S*）之前完成？',
 material='复用 C1 同一 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用题目文件、分块与行序；干预目标直接用题目自带 span 字段（物名 token 位置）。全部材料已开放，本轮是写入端通路定位，不是候选盲测。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末批另做一次同布局重复前向并要求全词表逐位相等。所有干预只作用于物名（或对照随机）token 位置自身的残差加法项：mlp 通道置零该位置该层的 MLP 中间激活（等价移除 down_proj 输出），att 通道置零该位置该层的注意力 o_proj 输出；切断层 0..L-1，其后层自然级联。答前位置读出不直接干预。',
 arms='base；mlp-cut@L 与 att-cut@L，L∈{1,4,8,12,16,20,24,27,30,33,36,40}（累计切断）；rnd1/rnd2-mlp@40 与 rnd1/rnd2-att@40（对照：每题一个确定性伪随机同宽度 token 位置集，种子用 MATERIAL_TAG 与 METHOD 解耦，避开真 span 与两端格式位）；sham@0（无改动，走完整干预代码路径，量化路径相对整批前向的纯数值噪声）。共 30 臂。恢复/充分性臂（res@l）不在本轮，留待窗口确立后预注册。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分数的胜出色与竞争色由基线确定（D15），M=胜出色分数−竞争色分数，ΔM=M臂−M基线；实际首 token 及类别；十一色胜出色是否改变；首 token 色词率（行为地板 0.3333，D4）。机制剖面（存档，不作硬门）：B34 层 MLP 答前位置 G⁺/G⁵ 64 单元激活 + B5 fold0 前 8 头（B28–B32）答前位置输出切片，只作描述性范数剖面；方向性读数仍受 donor-means 语义限制，留待后续轮。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：390/390 基线与归档逐值相等；末包重复前向逐位相等；sham 的 KL ≤0.02；依赖文件 sha 冻结后不变。任一不过记 TECH-FAIL，不作科学判定。',
 main='主判据 1（通道必要性）：D_ch=mean_objects[M_base−M(ch-cut@40)]，ch∈{mlp,att}，按物体整群自助 2000 次；过门 = d≥0.20 且自助 95% 下界>0 且双侧 p<0.05（期望符号：跌幅>0，R-MET-50）；退化护栏：零方差记 degenerate、区间退化为点、按均值>0 且下界>0 判（R-MET-49）。主判据 2（通道主导）：dom=D_mlp−D_att 物体配对自助；下界>0 → MLP 主导，上界<0 → ATT 主导，否则 MIXED。主判据 3（颜色特异性）：Δspec_ch=D_ch−mean(D_rnd1-ch@40,D_rnd2-ch@40)，物体配对，机制假设=物名位置跌幅更大（R-MET-50）；BH 5%（显著通道数 m 为族大小）；R-MTH-29 随机对象值对照。窗口：onset_ch=min{L∈点集: mean跌幅_ch(L)≥0.5×mean跌幅_ch(40)}，读法=最后关键写入层 ≤B{onset−1}。两通道 D 均下界≤0 → NO-WRITE-SIGNAL（排除集记录须附各自 MDE，D19/D23）。',
 verdict='1 技术门未过 → TECH-FAIL（技术门）。2 两通道均不过 → NO-WRITE-SIGNAL：「物名位置 MLP 写入与注意力写入（B0–B39 累计切断）均不承载答前颜色读出」入排除集（带 MDE），颜色写入需换靶（嵌入直通或答前直读）。3 否则 {MLP-WRITE | ATT-WRITE | MLP-WRITE-DOMINANT | ATT-WRITE-DOMINANT | MIXED-WRITE} × {COLOUR-SPECIFIC | NOT-COLOUR-SPECIFIC} + WINDOW≤B{onset−1}。4 COLOUR-SPECIFIC 且窗口 ≤B27 → 与 C1 读出窗口（B28–B32）衔接成立；本判决为 E2 干预证据，按 D10 只称线索，跨模型（E3）未做。5 NOT-COLOUR-SPECIFIC → 切断效应属一般计算维持，颜色写入端需换靶。判决后不调阈值（修订须预注册追加 §9）。',
 power='195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；n_required 与 MDE 在协议中报告（D23）。预算 GPU 5400 s；排练+smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='只干预物名/随机 token 位置的 MLP 与注意力残差加法项；嵌入与 LayerNorm 直通未干预；NO-WRITE-SIGNAL 只否定经物名位置这两条写入通道，不否定嵌入直通或答前位置直接读出。累计切断的边际归因受层间交互限制，窗口读法是「最后关键写入层」的上界。跨运行锚只锚种子不变量（R-MET-51）；随机对照覆盖一般内容词扰动（R-MTH-29 随机对象值）。')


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
    names=['tests/gpt5/unaided_colour_c1_noun_path_localize.py','tests/gpt5/unaided_colour_b5_headline_confirm.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/head-nomination.json','tests/gpt5/result/unaided_colour_b5_confirm_v3/protocol.json',
           'tests/gpt5/result/unaided_colour_b5_confirm_v3/conclusion.json',
           'tests/gpt5/result/unaided_colour_c1_noun_path_v1/conclusion.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'research/gpt5/docs/COLOUR_C2_WRITE_PATH_PREREG_v1.md']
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
    return dict(units=groups(),arms=[a['name'] for a in arm_specs()],points=list(POINTS),
                choices_source_sha256=file_sha(RESULT/'real_object_color_atlas_v1/plan.json'),
                choices=sel['choices'],colors=sel['colors'],seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power())


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','写入'),('q','切断'),('q','MLP 写入'),('q','注意力写入'),('q','物名表示'),('q','写入者')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    extras={}
    for tag,rec in (('B5',B5_OUT),('C1',C1_OUT)):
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
    plan=old|dict(title='无档案物名问色：物名 span 表示的写入者分解——MLP vs 注意力通道逐层累计切断（C2）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（前馈事实回忆）：颜色映射主要由物名位置的 MLP 逐层写入，mlp-cut 累计切断使行为跌幅显著大于 att-cut 与随机位置对照，写入窗口在 B27 之前完成（B28 读出窗口之前）；备择一（上下文聚合）：注意力通道主导；备择二（混合/分布式）：两通道均显著且无显著主导差；备择三：两通道均无信号（颜色不经物名位置写入）。',
        alternatives='跌幅不显著（写入不经物名位置残差加法项）；跌幅与随机位置对照无异（一般计算维持而非颜色写入）；两通道无显著主导差（混合写入）；或干预路径数值噪声超过 sham 门。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c2-write-path',revision='v1',case_count=390,exposure=RULE['material']),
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
    assert st['family_max_abs']['mlp']>0 and st['family_max_abs']['att']>0,'arm-family wiring gate failed: cut@1 must differ from cut@40'
    assert st['seconds']*(390//BATCH_NO+3)/(len(SMOKE_PACKETS))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'c2-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C2_WRITE_PATH_PREREG_v1 §9 修订后的 v2 预注册执行：在物名（或随机对照）token 位置按层累计切断 MLP 写入与注意力写入（残差加法项置零，层 0..L-1），行为终点（M/KL/首 token）作硬判据，机制剖面只作描述性存档。v1（run-7hwoahnz）实现缺陷：act 条件漏掉 b<arm[cut]，全部 cut@L 臂实际为全层切断——通道级统计（cut@40/特异性/主导）仍有效，窗口判据无效，按真实状态落账后修复重跑。新增臂族接线自检门（smoke 中 cut@1 与 cut@40 前向必须不同）。材料为 C1 同一已开放 OLD 390 题，逐位复用。中心无同口径运行（方法键 v2 与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def make_spans(rows,width=WIDTH):
    """Noun span (closed interval from the question file) plus two deterministic same-width random position sets; seed decoupled from METHOD (R-MET-51)."""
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
                a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                if act and arm['chan']=='mlp':
                    a=a.masked_fill(sp[:,:,None],0.)
                states[ai]=p+layer.mlp.down_proj(a)
                nm=arm['name']
                if b==34:
                    mechs[nm][:,:len(U)]=a[:n,-1,U].float().cpu().numpy().astype(np.float16)
                if b in head_cols:
                    o,hid=head_cols[b]
                    mechs[nm][:,o:o+128*len(hid)]=z[:n,-1].view(n,40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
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
    info=dict(split=packet['split'],n=n,case_ids=[q['case_id'] for q in rows],
        archive_exact=int(sum(S[0,i].tolist()==archived[rows[i]['case_id']]['scores'][0] and int(TOP[0,i])==archived[rows[i]['case_id']]['top'][0] for i in range(n))),
        family_max_abs=dict(mlp=float((lg['mlp-cut@1'].float()-lg['mlp-cut@40'].float()).abs().max()),
                            att=float((lg['att-cut@1'].float()-lg['att-cut@40'].float()).abs().max())))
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
        mechs={nm:mechs[nm] for nm in names})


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
    tech=[];coll={};mech={};names=None;start=monotonic()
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
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech,
                family_max_abs=dict(mlp=max(x['family_max_abs']['mlp'] for x in tech),att=max(x['family_max_abs']['att'] for x in tech)))
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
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


def decide(res,tech_ok,th):
    if not tech_ok:
        verdict='TECH-FAIL（技术门）'
        nxt='修门后按真实状态重跑'
        return dict(verdict=verdict,next_step=nxt)
    mlp_sig=res['mlp']['pass'];att_sig=res['att']['pass']
    if not mlp_sig and not att_sig:
        mde=res['mde_d']
        return dict(verdict='NO-WRITE-SIGNAL',
            next_step=f'「物名位置 MLP 写入与注意力写入均不承载答前颜色读出（MDE d≈{mde}）」入排除集；C 换靶（嵌入直通或答前直读）')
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
    win=f'WINDOW≤B{min(onsets)-1}' if onsets else 'WINDOW-UNRESOLVED'
    nxt='写入者精细分解/恢复充分性臂；与 C1 读出窗口衔接（线索级，E2）' if spec_ok else '切断效应属一般计算维持；颜色写入端换靶'
    return dict(verdict=f'{core} + {tail} + {win}',next_step=nxt)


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
    # channel necessity at cut@40
    drops={}
    for ch in ('mlp','att'):
        d=Mb-Ma[:,idx(f'{ch}-cut@40')]
        st=bootstat(d,draws)
        st['pass']=bool((not st['degenerate'] and st['d'] is not None and st['d']>=th['drop_d'] and st['lo']>0 and st['p']<th['alpha'])
            or (st['degenerate'] and st['mean']>0))
        drops[ch]=(d,st)
    # channel dominance
    dom=bootstat(drops['mlp'][0]-drops['att'][0],draws)
    # colour specificity per channel vs same-channel random-position controls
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
    # write windows (onset = first point whose cumulative drop reaches 50% of the cut@40 drop)
    windows={}
    for ch in ('mlp','att'):
        dm=float(drops[ch][0].mean())
        windows[ch]=None
        if dm>1e-9:
            onset=[l for l in POINTS if float((Mb-Ma[:,idx(f'{ch}-cut@{l}')]).mean())>=th['recall']*dm]
            windows[ch]=min(onset) if onset else None
    # MDE for the null-channel exclusion entry (D19/D23): paired d MDE at 80% power, n=195 objects
    import math
    mde_d=round((1.959964+0.841621)/math.sqrt(F),3)
    res=dict(mlp=drops['mlp'][1],att=drops['att'][1],dom=dom,spec=specs,spec_any=spec_any,windows=windows,mde_d=mde_d,
        drop_mean_mlp=float(drops['mlp'][0].mean()),drop_mean_att=float(drops['att'][0].mean()))
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(res,tech_ok,th)
    # cumulative cut curves for both channels (D25: print all points)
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
    dmlp=drops['mlp'][0]
    sub=dict(by_frame={str(f):dict(mean=float(dmlp[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(dmlp[splits==s].mean()) if (splits==s).any() else None,n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(dmlp[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c2-write-path.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        mlp=J(drops['mlp'][1]),att=J(drops['att'][1]),dominance=J(dom),specificity=J(specs),spec_any=spec_any,
        windows={k:(None if v is None else int(v)) for k,v in windows.items()},mde_d=mde_d,
        drop_mean=dict(mlp=res['drop_mean_mlp'],att=res['drop_mean_att']),
        cut_curve=J(cut_curve),rnd_curve=J(rnd_curve),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants (random-position seed uses MATERIAL_TAG); R-MTH-29 random-object controls.')
    profile=['# C2 写入者分解剖面（物名位置 MLP/注意力累计切断，OLD 390 题）','',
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
    (out/'c2-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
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
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    assert u['head_layers']==sorted({h['layer'] for h in u['fold0']['heads']})
    # make_spans: random position sets same width, disjoint from noun span and from each other, inside valid range
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        cols=[s for s in q['span']]
        w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    sp2=make_spans(qs)
    assert all((sp['rnd1'][i]==sp2['rnd1'][i]).all() for i in range(len(qs))),'random positions must be deterministic'
    # synthetic decision scenarios
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.zeros((A,C),np.int64)
        rngS=np.random.default_rng(7)
        def setdrop(ch,l,scale,noise=0.15):
            a=names.index(f'{ch}-cut@{l}')
            scores[a,:,0]=10-scale*(1+noise*rngS.random(C))
        def setrnd(r,ch,scale):
            a=names.index(f'{r}-{ch}@40')
            scores[a,:,0]=10-scale*(1+0.15*rngS.random(C))
        if scenario!='degenerate':
            full=dict(mlpdom=1.5,attdom=1.5,mixed=1.5,nonspec=1.5,nosignal=0.0)[scenario]
            for ch in ('mlp','att'):
                for l in POINTS:
                    frac={1:.2,4:.4,8:.6,12:.8,16:.9,20:1.,24:1.,27:1.,30:1.,33:1.,36:1.,40:1.}[l]
                    if scenario=='mlpdom':
                        setdrop(ch,l,full if ch=='mlp' else .12*frac,0.05)
                    elif scenario=='attdom':
                        setdrop(ch,l,full if ch=='att' else .12*frac,0.05)
                    elif scenario=='mixed':
                        setdrop(ch,l,full*frac,0.05)
                    elif scenario=='nonspec':
                        setdrop(ch,l,full*frac,0.05)
                    else:
                        setdrop(ch,l,0.0)
            if scenario=='mlpdom':
                for l in POINTS:
                    setdrop('att',l,.12*full,0.05)
                setrnd('rnd1','mlp',.1);setrnd('rnd2','mlp',.1);setrnd('rnd1','att',.05);setrnd('rnd2','att',.05)
            elif scenario=='attdom':
                for l in POINTS:
                    setdrop('mlp',l,.12*full,0.05)
                setrnd('rnd1','att',.1);setrnd('rnd2','att',.1);setrnd('rnd1','mlp',.05);setrnd('rnd2','mlp',.05)
            elif scenario=='mixed':
                setrnd('rnd1','mlp',.1);setrnd('rnd2','mlp',.1);setrnd('rnd1','att',.1);setrnd('rnd2','att',.1)
            elif scenario=='nonspec':
                setrnd('rnd1','mlp',full*1.1);setrnd('rnd2','mlp',full*1.1);setrnd('rnd1','att',full*1.1);setrnd('rnd2','att',full*1.1)
            else:
                setrnd('rnd1','mlp',0.);setrnd('rnd2','mlp',0.);setrnd('rnd1','att',0.);setrnd('rnd2','att',0.)
        else:
            a=names.index('mlp-cut@40');scores[a,:,0]=9.0
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('mlpdom','attdom','mixed','nonspec','nosignal','degenerate')}
    assert got['mlpdom'].startswith('MLP-WRITE-DOMINANT + COLOUR-SPECIFIC'),got
    assert got['attdom'].startswith('ATT-WRITE-DOMINANT + COLOUR-SPECIFIC'),got
    assert got['mixed'].startswith('MIXED-WRITE + COLOUR-SPECIFIC'),got
    assert got['nonspec'].startswith('MLP-WRITE-DOMINANT + NOT-COLOUR-SPECIFIC') or got['nonspec'].startswith('MIXED-WRITE + NOT-COLOUR-SPECIFIC'),got
    assert got['nosignal']=='NO-WRITE-SIGNAL',got
    # degenerate guard: constant non-zero drop rows -> degenerate flag with point interval, mean>0 passes
    folder=SYNTHETIC/'degenerate2';folder.mkdir(parents=True,exist_ok=True)
    a=names.index('mlp-cut@40')
    scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10;scores[a,:,0]=9.0
    tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
    np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=np.zeros((A,C),np.float32),top=np.zeros((A,C),np.int64),
        prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
    save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
    c2=analyse(folder,spec,syn)
    assert c2['mlp']['degenerate'] and c2['mlp']['mean']==1.0,c2['mlp']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,units=dict(gp=len(u['gp']),g5=len(u['g5']),heads=len(u['fold0']['heads']))),ensure_ascii=False),flush=True)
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
        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c2-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','c2-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    """Record-mode path on the four smoke packets: every arm, the full intervention path, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c2-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=3600,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(FIXED/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'c2-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C2 写入者分解技术试跑')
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
