"""Step W1: weight/size magnitude-axis E1 profile in GLM4-9B (colour-pipeline transplant).

40 common nouns with preregistered typical size/weight ranks; band A = forced two-choice
behavior ('Q: Is a/an {noun} big or small?\\nA:'), band B = statement probe
('The {attr} of a/an {noun} is') with last-position residual captured at all 40 layers.
Per attribute: axis direction d_l from derivation half (odd ranks, high-vs-low split);
held-out half (even ranks) never touches direction or layer selection. Main criterion
(prediction type, D24): held-out Spearman rho(rank, projection) + polarity sign prediction.
Null: rank permutation (2000) + decoupled random-direction anchor (R-MET-47/51).
Single base arm, no intervention -> conclusion words capped at E1 (D10).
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
CAP_OUT=RESULT/'unaided_colour_cap_glm9_scale_v2'
GLMDL=REPO/'models/hf/glm4-9b-chat-hf'
OUT=RESULT/'unaided_wgt_axis_glm9_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_wgt_axis_smoke_v1'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_wgt_axis_selftest_v1'
REH=REPO/'tests/gpt5_temp/unaided_wgt_axis_rehearsal_v1'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-wgt-axis-glm9.v1'
RUN='unaided-wgt-axis-glm9-v1'
SEED=2026120901
BOOT=2000
LAYERS=40
WIDTH_MAX=96
TOTAL_CASES=240
CAP=1500
BATCH=16
NOUNS=('ant','bee','moth','fly','spider','snail','sparrow','mouse','frog','squirrel',
       'rabbit','pigeon','owl','hedgehog','cat','dog','goat','sheep','fox','wolf',
       'leopard','pig','deer','lion','tiger','horse','cow','donkey','camel','bison',
       'moose','bear','shark','dolphin','rhino','hippo','giraffe','elephant','walrus','whale')
WGT_SWAP={'dolphin':31,'moose':32,'bear':33,'shark':34,'giraffe':36,'hippo':37}
WORDS=('big','small','heavy','light')
PAIR=dict(size=('big','small'),weight=('heavy','light'))
ATTRS=('size','weight')
THRESHOLDS=dict(alpha=.05,avail=.75,base_fail=.60,axis_strong=.40,axis_partial=.25,
    sign_strong=.70,sign_partial=.65,rand_anchor=.15)
MATERIAL_TAG='unaided-wgt-axis.material.v1'
RULE=dict(
 question='(Q1 主判) GLM4-9B 残差流中物体典型重量/尺寸排序能否由「幅度方向」投影在 held-out 物体上预测（Spearman ρ + 极性符号预测）？即重量/尺寸是否沿共享量级轴编码（幅度形态），区别于颜色的 11 方向平表（类别形态）。(Q2 报告级) 写入/读取窗口层位（全层剖面 D25）；尺寸轴与重量轴方向夹角（同轴还是两轴）。',
 material='40 常识名词，预注册典型尺寸序（1 最小）与重量序（1 最轻；重量序=尺寸序去掉 {dolphin,moose,bear,shark,giraffe,hippo} 重排：dolphin→31/moose→32/bear→33/shark→34/giraffe→36/hippo→37，其余同名次）；tokenizer roundtrip 校验 ≤4 token。A 档（行为，160 题）：Q: Is a/an {noun} {w1} or {w2}?\\nA:，size∈(big,small)、weight∈(heavy,light)，形容词顺序两两各半；判据=两词 id 集（Ġword 与裸词变体并集）内最大 logit 定预测词。B 档（机制，80 题）：The {size|weight} of a/an {noun} is——抓末位残差全部 40 层 fp16 + 首 token 补全报告。极性真值=序位 ≥21。',
 layout='单 base 臂，批 16 右对齐 pad（宽 ≤96）。方向构造（每属性每层独立）：derivation 半=属性序奇数序位（20 物体），high/low=序位大于/小于 derivation 中位数（各 10）；d_l=normalize(mean(res_high)−mean(res_low))。held-out 半=偶数序位（20 物体），不参与方向构造与选层。L* =|ρ_der| 最大层（仅用 derivation 选层）。',
 arms='base 单臂无干预。技术门=roundtrip 全量逐位 + 每档 repeat 前向逐位相等。零分布：①held-out 秩置换 2000 次→null_ρ，p=(1+#≥obs)/(1+2000)；②随机方向锚 16 条单位高斯（种子 sha256("wgt-random-directions|not-"+MATERIAL_TAG) 与材料解耦，R-MET-47/51）→报告级。',
 endpoints='行为终点：A 档首 token 极性正确（每属性 80 题，地板 0.50）。机制终点（held-out）：Spearman ρ(rank,proj) 与极性符号预测准确率（地板 0.50）。排序ρ经平均秩处理并列（连续投影无并列预期）。',
 gates='可用性门：每属性 A 档 acc ≥0.75；任一属性 <0.60 → BASELINE-WEAK（轴结果只作线索附注）。判据按零分布校准写：AXIS-MONOTONE 要求 ρ_ho ≥ max(0.40, null_|ρ| 的 95 分位)。',
 main='AXIS-MONOTONE（每属性）：ρ_ho(L*) ≥0.40 且 ≥null_p95 且 p_perm<0.05 且 sign acc ≥0.70 且非退化。AXIS-PARTIAL：ρ_ho ≥0.25 且 ≥null_p95 且 p<0.05 且 sign ≥0.65。合并：两属性 MONOTONE→AXIS-MONOTONE（两属性）；恰一→AXIS-MONOTONE（单属性）；无 MONOTONE 有 PARTIAL→AXIS-PARTIAL；否则 NO-AXIS。',
 verdict='1 技术门败→TECH-FAIL。2 可用性门败→BASELINE-WEAK（axis 标签作线索附注）。3 其余按合并规则出 AXIS-* / NO-AXIS；NO-AXIS=W 线 E 集+1（幅度轴形态在该属性域被排除，如实记录）。退化守卫（R-MET-49）：held-out 投影零方差或方向零范数→该属性强制 NO-AXIS 并标 degenerate。报告级：V3 cos(d_size,d_weight)+序相关世界基线；V4 全层 ρ_der/ρ_ho 曲线（D25）；混杂 ρ(rank,prompt token 数)；随机方向锚 ρ。',
 power='held-out n=20/属性：Spearman 单侧 α=.05 临界 ρ≈0.38 ⇒ MDE≈0.40（与 AXIS-MONOTONE 阈边缘一致，D19/D23 如实报告）；sign acc 0.75↔二项 p≈0.021。A 档每属性 n=80：acc 0.75 门功效 >0.99。预算 GPU 1500 s（240 题×≤96 token×40 层残差抓取）。',
 scope='单模型单快照（GLM4-9B BF16）；英文材料；E1 only——结论词上限「剖面规律/可预测规律」，禁写「机制是 M」（D10/D22）。Q6-B 边界全文引用：本轮不重测行为矩阵补全，只测残差几何（预注册 §0）。跨属性同轴判断=报告级线索。升格路径：AXIS-MONOTONE→W2 方向注入（E2）+ 跨模型（E3）。')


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


def gen_pseudowords(n,seed=SEED):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    onsets='b d f g k l m n p r s t v z br dr gl pl st tr sl fr cl cr fl gr pr sk sm sn sp sw tw bl ch'.split()
    nuclei='a e i o u ai ea oo ou ee ay'.split()
    codas='b d f g k l m n p r s t z nk mp nd rk sh ck sk ft lt nt ng rt ct st th'.split()
    lc=[c.lower() for c in WORDS]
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
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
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


def packets(qs):
    out=[]
    for band in ('A','B'):
        rows=[q for q in qs if q['band']==band]
        assert rows,band
        for i in range(0,len(rows),BATCH):
            chunk=rows[i:i+BATCH]
            out.append(dict(band=band,rows=chunk,real=len(chunk),width=max(len(q['input_ids']) for q in chunk)))
    return out


def dependencies():
    names=['tests/glm5/kv_bf_glm9.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/glm5/run_routine_test.py',
           'tests/glm5/long_color_binding.py',
           'research/gpt5/docs/WGT_AXIS_GLM9_E1_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    pw=module.achieved_power(80,.20,.25) if hasattr(module,'achieved_power') else None
    return dict(behavior=dict(unit='band-A rows per attribute (n=80)',p0=.50,gate=.75,
        power=round(pw,3) if pw is not None else None),
        axis=dict(unit='held-out ranks per attribute (n=20)',stat='Spearman rho',
        critical_rho_one_tailed_05=.378,mde_note='MDE ~0.40 at alpha=.05 one-tailed (D19/D23)'),
        check=module.check_phase(.25,80,.25) if hasattr(module,'check_phase') else None)


def provisional_spec():
    szr,wr=ranks_table()
    return dict(nouns=list(NOUNS),ranks={n:dict(size=szr[n],weight=wr[n]) for n in NOUNS},
        attrs=list(ATTRS),pairs={k:list(v) for k,v in PAIR.items()},batch=BATCH,seed=SEED,
        bootstrap=BOOT,layers=LAYERS,thresholds=THRESHOLDS,choices=word_choices(),
        power=power(),
        material_source=dict(model='GLM4-9B',model_snapshot=snapshot(GLMDL),
            tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            direction='per-attribute per-layer high-vs-low derivation-half residual difference, unit-normalized'))


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','重量'),('q','尺寸'),('q','幅度'),('q','量级轴'),('q','GLM'),('q','大小')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    try:
        rec=Path(read(CAP_OUT/'run-location.json')['record'])
        parents['CAP '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['CAP local']=dict(sha256=file_sha(CAP_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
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
    old=read(CAP_OUT/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==TOTAL_CASES and max(len(q['input_ids']) for q in qs)<=WIDTH_MAX
    assert all(file_sha(GLMDL/n)==v for n,v in snapshot_files(GLMDL).items())
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_bands=['A','B'])
    plan=old|dict(title='W线W1：GLM4-9B重量尺寸幅度轴E1——残差流幅度单调性与held-out极性预测',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（AXIS-MONOTONE 两属性）：重量与尺寸都沿共享量级轴编码——held-out 排序 ρ≥0.40（≥null_p95，p<0.05）且极性符号预测 ≥0.70，形态区别于颜色的方向平表；备择一 AXIS-MONOTONE（单属性）；备择二 AXIS-PARTIAL（弱单调）；备择三 NO-AXIS（幅度轴形态排除，W 线 E 集+1）；备择四 BASELINE-WEAK（行为地板不可用）。',
        alternatives='roundtrip/repeat 技术门失败；行为 acc 不过 0.75 门；held-out ρ 不过零分布校准门；退化输入（零方差/零范数）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-wgt-axis-glm9',revision='v1',case_count=TOTAL_CASES,exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),model_snapshot=snapshot(GLMDL)),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,model_snapshot=snapshot(GLMDL),tokenizer_sha256=file_sha(GLMDL/'tokenizer.json'),
            generation=dict(script_args=['worker'],batch='per-band 16',width='dynamic per-packet pad (<=96)',greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','residual_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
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
    assert snapshot(GLMDL)==acq['model_snapshot'] and file_sha(GLMDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    assert st['seconds']<CAP*0.8,f'smoke wall {st["seconds"]}s leaves no budget headroom'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['cases']>0 and (REH/'wgt-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='WGT_AXIS_GLM9_E1_PREREG_v1 的预注册执行：GLM4-9B 重量/尺寸幅度轴 E1（40 名词预注册序位；A 档行为二选 160 题 + B 档机制探针 80 题全层残差）。derivation=奇序位、held-out=偶序位；主判据=held-out Spearman ρ+极性符号预测（零分布校准：秩置换 2000 + 解耦随机方向锚）。单 base 臂无干预；中心无同口径运行（方法键与关键词查重）。',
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


def run_packet(model,packet,spec,repeat,index,total,start,progress):
    t=model.t;n=packet['real'];rows=packet['rows'];band=packet['band']
    c=setup(model,rows,packet['width'])
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    xb=c['x'].cuda();ang=c['ang'];mask=c['mask']
    resl=[] if band=='B' else None
    for b in range(LAYERS):
        with model.block(b) as layer:
            q,k,v=model.qkv(layer,xb,ang)
            z=model.attention(layer,q,k,v,mask).reshape_as(xb)
            p=xb+layer.self_attn.o_proj(z)
            h=layer.post_attention_layernorm(p)
            a=model.mlp_hidden(layer,h)
            xb=p+layer.mlp.down_proj(a)
        if band=='B':
            resl.append(xb[:n,-1].float().cpu().numpy().astype(np.float16))
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} {band} ({n} rows)',b+1,LAYERS,start,model)
    base=model.logits(xb[:n,-1])
    bf=base.float()
    top=bf.argmax(-1).cpu().numpy()
    prob=bf.softmax(-1).gather(1,bf.argmax(-1)[:,None])[:,0].cpu().numpy()
    roundtrip=0
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(GLMDL/'tokenizer.json'))
    roundtrip=sum(tok.decode(rows[i]['input_ids'])==rows[i]['prompt'] for i in range(n))
    info=dict(band=band,n=n,width=packet['width'],case_ids=[q['case_id'] for q in rows],roundtrip_exact=int(roundtrip))
    if band=='A':
        ch=spec['choices']
        sc=np.stack([bf[:,ch[w]].max(-1).values.cpu().numpy() for w in WORDS],1)
        info['choice_ids']=[[int(x) for x in ch[w]] for w in WORDS]
        out=dict(info=info,top=top,prob=prob,scores=sc.astype(np.float32))
    else:
        out=dict(info=info,top=top,prob=prob,res=np.stack(resl,1))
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
        out['info']=out['info']|dict(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return out


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_glm9 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    packs=packets(qs)  # all packets even in smoke/rehearsal (R-MTH-38: non-first packets must be exercised)
    tech=[];coll={};start=monotonic();done_bands=set()
    print(f'Loading BF16 GLM4-9B engine; {len(packs)} packets (all); smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for index,packet in enumerate(packs):
                tick=monotonic()
                rep=packet['band'] not in done_bands or (index==len(packs)-1)
                out=run_packet(model,packet,spec,rep,index,len(packs),start,progress)
                done_bands.add(packet['band'])
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k!='case_ids' and k!='choice_ids'},ensure_ascii=False),flush=True)
                for key in ('top','prob','scores','res'):
                    if key in out: coll.setdefault(key,[]).append(out[key])
                if not smoke:
                    part={k:np.concatenate(v,0) for k,v in coll.items()}
                    part['case_ids']=np.array([c for x in tech for c in x['case_ids']])
                    if 'res' in part:
                        part['res_case_ids']=np.array([c for x in tech if x['band']=='B' for c in x['case_ids']])
                    if 'scores' in part:
                        part['scores_case_ids']=np.array([c for x in tech if x['band']=='A' for c in x['case_ids']])
                    np.savez_compressed(dest/'scan-partial.npz',**part)
            reps=[x for x in tech if 'repeat_equal' in x]
            smoke_rows=sum(x['n'] for x in tech)
            summary=dict(bands=sorted({x['band'] for x in tech}),smoke=smoke,packets=len(tech),rows=smoke_rows,seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(x['roundtrip_exact'] for x in tech),roundtrip_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                smoke_rows=smoke_rows,cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            if not smoke:
                part={k:np.concatenate(v,0) for k,v in coll.items()}
                part['case_ids']=np.array([c for x in tech for c in x['case_ids']])
                if 'res' in part:
                    part['res_case_ids']=np.array([c for x in tech if x['band']=='B' for c in x['case_ids']])
                if 'scores' in part:
                    part['scores_case_ids']=np.array([c for x in tech if x['band']=='A' for c in x['case_ids']])
                np.savez_compressed(dest/'scan-raw.npz',**part)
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


def axis_block(RES,rank,pole,rng,th):
    """RES (nB,L,D); rank (nB,); pole (+1 high). Returns per-attribute decision dict."""
    nB,L,D=RES.shape
    der=np.flatnonzero(rank%2==1);ho=np.flatnonzero(rank%2==0)
    med=float(np.median(rank[der]))
    hi=der[rank[der]>med];lo=der[rank[der]<med]
    rho_der=np.zeros(L);dmat=np.zeros((L,D),np.float32);zero_dir=np.zeros(L,bool)
    for l in range(L):
        d=RES[hi,l].mean(0)-RES[lo,l].mean(0)
        nrm=float(np.linalg.norm(d))
        if nrm<1e-8:
            zero_dir[l]=True;continue
        dmat[l]=d/nrm
        rho_der[l],_=spearman(RES[der,l]@dmat[l],rank[der])
    lst=int(np.argmax(np.abs(rho_der)))
    dL=dmat[lst]
    deg_dir=bool(zero_dir[lst])
    proj=RES[ho,lst]@dL
    mu=float((RES[der,lst]@dL).mean())  # common-mode removed via derivation-half mean (D15)
    proj_c=proj-mu
    deg_std=bool(proj_c.std()<1e-12)
    rho_ho,deg_rho=spearman(proj_c,rank[ho])
    degenerate=bool(deg_dir or deg_std or deg_rho)
    null=np.zeros(BOOT,np.float32)
    for b in range(BOOT):
        p=rng.permutation(rank[ho])
        null[b],_=spearman(proj_c,p)
    null_q95=float(np.quantile(np.abs(null),.95));null_med=float(np.median(np.abs(null)))
    p_perm=float((1+int((np.abs(null)>=rho_ho).sum()))/(1+BOOT))
    s=1. if rho_der[lst]>=0 else -1.
    pred=np.where(s*proj_c>0,1,-1)
    sign_acc=float((pred==pole[ho]).mean()) if len(ho) else 0.
    rr=np.random.default_rng(int.from_bytes(hashlib.sha256(b'wgt-random-directions|not-'+MATERIAL_TAG.encode()).digest()[:8],'little'))
    R=rr.normal(size=(16,D)).astype(np.float32)
    R=R/np.linalg.norm(R,axis=1,keepdims=True)
    rand_rho=[abs(spearman(RES[ho,lst]@R[j],rank[ho])[0]) for j in range(len(R))]
    gate_strong=rho_ho>=max(th['axis_strong'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_strong'] and not degenerate
    gate_partial=(not gate_strong) and rho_ho>=max(th['axis_partial'],null_q95) and p_perm<th['alpha'] and sign_acc>=th['sign_partial'] and not degenerate
    lab='AXIS-MONOTONE' if gate_strong else ('AXIS-PARTIAL' if gate_partial else 'NO-AXIS')
    return dict(layer=lst,rho_der=round(rho_der[lst],4),rho_ho=round(rho_ho,4),p_perm=round(p_perm,5),
        null_q95=round(null_q95,4),null_med=round(null_med,4),sign_acc=round(sign_acc,4),label=lab,
        degenerate=degenerate,rand_anchor_med=round(float(np.median(rand_rho)),4),
        rand_anchor_max=round(float(np.max(rand_rho)),4),n_der=int(len(der)),n_ho=int(len(ho)),
        rho_der_curve=[round(float(x),4) for x in rho_der])


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json');th=spec['thresholds']
    order={cid:i for i,cid in enumerate(raw['case_ids'].tolist())}
    assert set(order)=={q['case_id'] for q in qs},'scan-raw case_ids do not cover the question set'
    perm=np.array([order[q['case_id']] for q in qs])  # reorder packet-order rows into question-file order (R-MTH-38)
    TOP=raw['top'][perm].astype(np.int64);PROB=raw['prob'][perm].astype(np.float32)
    band=np.array([q['band'] for q in qs]);attr=np.array([q['attr'] for q in qs])
    odr=np.array([q['order'] for q in qs]);exp=np.array([q['expected'] for q in qs])
    ntok=np.array([q.get('n_tok',0) for q in qs])
    res_order={cid:i for i,cid in enumerate(raw['res_case_ids'].tolist())}
    qs_b=[q for q in qs if q['band']=='B']
    assert len(qs_b)==len(raw['res_case_ids']),'res rows do not match band-B questions'
    RES=np.stack([raw['res'][res_order[q['case_id']]] for q in qs_b]).astype(np.float32)
    b_attr=np.array([q['attr'] for q in qs_b]);b_sr=np.array([q['size_rank'] for q in qs_b],float)
    b_wr=np.array([q['weight_rank'] for q in qs_b],float)
    rng=np.random.default_rng(spec['seed'])
    # behavior: preregistered forced two-choice scoring (max logit within each word's id set)
    s_order={cid:i for i,cid in enumerate(raw['scores_case_ids'].tolist())}
    assert set(s_order)=={q['case_id'] for q in qs if q['band']=='A'},'scores rows do not cover band-A questions'
    SCS=raw['scores'].astype(np.float32)
    beh={}
    for ai,a in enumerate(ATTRS):
        sel=np.flatnonzero((band=='A')&(attr==a))
        w1,w2=PAIR[a];i1,i2=WORDS.index(w1),WORDS.index(w2)
        accs=[];top_accs=[]
        for rowix in sel:
            s=SCS[s_order[qs[rowix]['case_id']]]
            got=w1 if s[i1]>=s[i2] else w2
            accs.append(1. if got==exp[rowix] else 0.)
            top_accs.append(1. if TOP[rowix] in set(spec['choices'][exp[rowix]]) else 0.)
        beh[a]=dict(acc=float(np.mean(accs)),n=int(len(sel)),
            by_order=[float(np.mean([accs[i] for i in range(len(sel)) if odr[sel[i]]==o])) for o in (0,1)],
            top_token_acc=float(np.mean(top_accs)))
    # axis per attribute
    axes={}
    for a in ATTRS:
        sel=np.flatnonzero(b_attr==a)
        rank=b_sr[sel] if a=='size' else b_wr[sel]
        pole=np.where(rank>np.median(rank),1,-1)
        axes[a]=axis_block(RES[sel],rank,pole,rng,th)
    labs=[axes[a]['label'] for a in ATTRS]
    deg_any=any(axes[a]['degenerate'] for a in ATTRS)
    if labs.count('AXIS-MONOTONE')==2: main='AXIS-MONOTONE（两属性）'
    elif labs.count('AXIS-MONOTONE')==1: main='AXIS-MONOTONE（单属性：'+','.join(a for a in ATTRS if axes[a]['label']=='AXIS-MONOTONE')+'）'
    elif 'AXIS-PARTIAL' in labs: main='AXIS-PARTIAL'
    else: main='NO-AXIS'
    # V3 cross-attribute + world baseline
    sel_s=np.flatnonzero(b_attr=='size');sel_w=np.flatnonzero(b_attr=='weight')
    d_s=RES[sel_s,axes['size']['layer']];d_w=RES[sel_w,axes['weight']['layer']]
    med_s=float(np.median(b_sr[sel_s][b_sr[sel_s]%2==1]));med_w=float(np.median(b_wr[sel_w][b_wr[sel_w]%2==1]))
    hi_s=d_s[b_sr[sel_s]>med_s].mean(0)-d_s[b_sr[sel_s]<=med_s].mean(0)
    hi_w=d_w[b_wr[sel_w]>med_w].mean(0)-d_w[b_wr[sel_w]<=med_w].mean(0)
    cos_sw=float(np.dot(hi_s,hi_w)/(np.linalg.norm(hi_s)*np.linalg.norm(hi_w)+1e-12))
    rho_world,deg_w=spearman(b_sr,b_wr)
    # confound: rank vs prompt token count (band B rows)
    b_ntok=np.array([q['n_tok'] for q in qs_b],float)
    conf={}
    for a in ATTRS:
        sel=np.flatnonzero(b_attr==a)
        rank=b_sr[sel] if a=='size' else b_wr[sel]
        conf[a]=round(spearman(rank,b_ntok[sel])[0],4)
    avail_min=min(beh[a]['acc'] for a in ATTRS)
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal'])
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif avail_min<th['base_fail']:
        verdict=dict(verdict=f'BASELINE-WEAK（可用性门）+ {main}（线索）',
            next_step='行为地板不可用；轴标签只作线索附注，不得进排除集')
    elif deg_any:
        verdict=dict(verdict=f'{main}（含退化属性，R-MET-49 守卫）',next_step='检查材料与残差方差；退化属性强制 NO-AXIS')
    else:
        nxt=('幅度轴形态成立（E1 剖面规律）：下一步 W2 方向注入（E2）+ 跨模型（E3）升格' if 'AXIS-MONOTONE' in main
             else '幅度轴弱成立/不成立：NO-AXIS 记 W 线 E 集+1；AXIS-PARTIAL 报 MDE 后决定是否关闭')
        verdict=dict(verdict=f'{main}（E1 剖面规律级，D10）',next_step=nxt)
    conclusion=dict(schema='unaided-wgt-axis-glm9.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        behavior=J(beh),axes=J(axes),verdict=J(verdict),
        v3_cross=dict(cos_size_weight=round(cos_sw,4),rho_size_weight_world=round(rho_world,4),degenerate=deg_w),
        confound_ntok_rho=J(conf),greal=None,power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-47/51 random-anchor seed-decoupled; R-MET-49 degenerate guards in axis_block; R-MTH-38 analyse reorders scan-raw by case_id; derivation/held-out parity split (D17); layer selection on derivation only (D7).')
    prof=['# W1 GLM4-9B 重量/尺寸幅度轴 E1 剖面','',
        ' '.join(f"{a}: acc={beh[a]['acc']:.3f}(n={beh[a]['n']}) by_order={beh[a]['by_order']}" for a in ATTRS),
        ' '.join(f"{a}: L*={axes[a]['layer']} rho_der={axes[a]['rho_der']:.3f} rho_ho={axes[a]['rho_ho']:.3f} p={axes[a]['p_perm']:.4f} null_q95={axes[a]['null_q95']:.3f} sign={axes[a]['sign_acc']:.3f} -> {axes[a]['label']}" for a in ATTRS),
        f"V3 cos(d_size,d_weight)={cos_sw:.3f}  world rho(size_rank,weight_rank)={rho_world:.3f}",
        f"混杂 ρ(rank,n_tok): {conf}",
        f"随机方向锚(中位/最大|ρ|): {axes['size']['rand_anchor_med']}/{axes['size']['rand_anchor_max']}",
        '',f"判决：{verdict['verdict']}",'']
    (out/'wgt-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),noun=str(q['noun']),band=str(q['band']),attr=str(q['attr']),
                order=int(q['order']),expected=str(q['expected']),size_rank=int(q['size_rank']),weight_rank=int(q['weight_rank']),
                top=int(TOP[i]),prob=round(float(PROB[i]),5))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def synth_meta(nouns=8):
    rows=[];cid=0
    for noun_ix in range(nouns):
        noun=f'w{noun_ix}';sr=noun_ix+1
        for a in ATTRS:
            for o in (0,1):
                pair=PAIR[a];w1,w2=(pair if o==0 else (pair[1],pair[0]))
                pole=pair[0] if sr>nouns//2 else pair[1]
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
    assert len(set(szr.values()))==40 and len(set(wr.values()))==40
    assert wr['dolphin']<wr['moose']<wr['bear']<wr['shark']
    assert wr['giraffe']<wr['hippo']
    (OUT/'questions.jsonl.selftest').unlink()
    # synthetic decision scenarios (16 nouns so held-out n=8 allows p_perm<0.05)
    L=LAYERS;D=8;nouns=16
    qs=synth_meta(nouns)
    nA=sum(1 for q in qs if q['band']=='A');nB=len(qs)-nA
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(11)
        res=np.zeros((nB,L,D),np.float32)
        bqs=[q for q in qs if q['band']=='B']
        amp=dict(axis=1.0,partial=1.0,flat=0.,degenerate=0.,baseweak=1.0)[scenario]
        for i,q in enumerate(bqs):
            rank=q['size_rank'] if q['attr']=='size' else q['weight_rank']
            if scenario=='partial' and q['attr']=='weight': amp_here=0.
            else: amp_here=amp
            v=np.zeros(D,np.float32);v[0]=amp_here*rank
            if scenario=='degenerate':
                res[i]=np.zeros((L,D),np.float32)
            else:
                res[i]=v[None,:]+0.05*rng.normal(size=(L,D)).astype(np.float32)
        top=np.zeros(len(qs),np.int64);prob=np.full(len(qs),.9,np.float32)
        p_acc=.5 if scenario=='baseweak' else .95
        nA=sum(1 for q in qs if q['band']=='A')
        sc=np.zeros((nA,4),np.float32);k=0
        for i,q in enumerate(qs):
            if q['band']=='A':
                pair=PAIR[q['attr']]
                wrong=pair[1] if q['expected']==pair[0] else pair[0]
                hit=(i%10)<int(round(p_acc*10))
                wi=WORDS.index(q['expected']);wo=WORDS.index(wrong)
                hi_,lo_=(wi,wo) if hit else (wo,wi)
                sc[k,hi_]=.9;sc[k,lo_]=.1;k+=1
                top[i]=int(ch[q['expected']][0]) if hit else int(ch[wrong][0])
        tech=dict(bands=['A','B'],smoke=False,packets=2,rows=len(qs),seconds=1.,roundtrip_exact=len(qs),roundtrip_total=len(qs),
            repeat_equal=True,repeat_max_abs=0.,smoke_rows=len(qs),cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',top=top,prob=prob,res=res.astype(np.float16),
            scores=sc,scores_case_ids=np.array([q['case_id'] for q in qs if q['band']=='A']),
            case_ids=np.array([q['case_id'] for q in qs]),res_case_ids=np.array([q['case_id'] for q in qs if q['band']=='B']))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs)
    got={s:build(s)['verdict']['verdict'] for s in ('axis','partial','flat','degenerate','baseweak')}
    assert 'AXIS-MONOTONE（两属性）' in got['axis'],got
    assert 'AXIS-MONOTONE（单属性' in got['partial'],got
    assert got['flat'].startswith('NO-AXIS') or 'NO-AXIS' in got['flat'],got
    assert 'NO-AXIS' in got['degenerate'] and '退化' in got['degenerate'],got
    assert 'BASELINE-WEAK' in got['baseweak'],got
    print(json.dumps(dict(selftest='ok',bands=bands,verdicts=got),ensure_ascii=False),flush=True)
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
        save(work/'conclusion.json',conclusion);keep('wgt-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','wgt-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','wgt-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=2400,check=True)
    spec=provisional_spec()
    qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),bands=2,cases=len(qs),
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(bands=2,cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='W1 GLM4-9B 重量尺寸幅度轴技术试跑')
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
