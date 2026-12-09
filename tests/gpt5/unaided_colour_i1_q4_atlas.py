"""
Step I1: reuse-interference atlas (stage-1 first cut of the four-stage plan).
C12/C13 closed the 4B competition read map; Phase 3794/3796 frame the reuse
question: many attribute families share the same coordinates without crosstalk.
This round quantifies it. Four families are instantiated: color (11-way,
archived readout asset), edible / size / weight (binary, single-token poles).
For each family an embedding-contrast direction is built (color: per-object
rival direction unit(E[wrong]-E[expected]); binary families: unit(E[plus]-
E[minus])). Each injection arm adds its family's ANTI-PRIOR direction (scale
-1 when the prior already sits on the plus pole) at the noun span across the
write window L0-3, k=1 (E3-E style, bf16 add per R-MET-54). A seeded random
direction arm gives the empirical noise floor. Behaviour is scored on ALL
four question families in every arm, yielding the transfer matrix
T[A][B] = P(answer_B changes vs base | inject A): diagonal = positive
control, off-diagonal = crosstalk candidates. Overlap matrix (embedding
cosine between family directions) is reported next to T for the first
interference-law data point. Verdicts: TECH-FAIL / NULL-BASELINE-ABSENT
(colour base gate, R-MET-55) / per-family LOW-PRIOR exclusion (<0.60) /
DIAGONAL-WEAK (D16) / INDEPENDENCE-CONFIRMED (E+1) / CROSS-TALK-DETECTED
(E+1). Thresholds frozen in COLOUR_I1_Q4_ATLAS_PREREG_v1 (0.10 off-diagonal
/ 0.15 diagonal / 2x noise). 6 arms x 80 objects x 4 question families x 2
frames = 3840 rows. Base colour rows frame 0 are input_ids-anchored to the
C7 archive (R-MET-55/57). Conclusion words capped per D10/D22.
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
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_batch_layout as previous

RESULT=REPO/'tests/gpt5/result'
FIXED=previous.FIXED
C5_OUT=RESULT/'unaided_colour_c5_keyswap_v1'
C7_OUT=RESULT/'unaided_colour_c7_competition_nat_v1'
C10_OUT=RESULT/'unaided_colour_c10_q4_early_n79_v1'
C13_OUT=RESULT/'unaided_colour_c13_q4_bands_v1'
OUT=RESULT/'unaided_colour_i1_q4_atlas_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_i1_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_i1_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_i1_rehearsal'
MDL4=REPO/'models/hf/qwen3-4b'
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-i1-q4-atlas.v1'
RUN='unaided-colour-i1-q4-atlas-v1'
BATCH=24
WIDTH=64
LAYERS=36
WRITE_WIN=(0,1,2,3)   # E3-W 档案写入窗常量（预注册 §3）
DOSE=1.0
CAP=1200
SEED=2026120714
BOOT=2000
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
K=len(COLORS)
QFAMS=('color','edible','size','weight')
NP=17  # 0..10 colours; 11 eaten,12 avoided,13 large,14 small,15 heavy,16 light
POLE_WORDS={11:' eaten',12:' avoided',13:' large',14:' small',15:' heavy',16:' light'}
BIN_POLES={'edible':(11,12),'size':(13,14),'weight':(15,16)}  # (pos pole, neg pole)
PRE_C='Think of the ordinary appearance of the following object in everyday life. Object:'
SUF_C='. Its most typical color is'
PRE_G='Think of this object in everyday life. Object:'
SUF_BY_QFAM={'edible':'. In everyday life, this object is typically',
             'size':'. Its typical size is usually described as',
             'weight':'. Its typical weight is usually described as'}
N_OBJECTS=80
GROUPS=('base','inj-color','inj-edible','inj-size','inj-weight','inj-rnd')
INJ_KIND={'inj-color':'color','inj-edible':'edible','inj-size':'size','inj-weight':'weight','inj-rnd':'rnd'}
KIND_IX={'color':0,'edible':1,'size':2,'weight':3,'rnd':4}
KIND_LABELS=('color','edible','size','weight','rnd')
SMOKE_GROUPS=tuple(range(len(GROUPS)))
THRESHOLDS=dict(sham=.02,alpha=.05,base_gate=.60,diag=.15,offdiag=.10,noise_mult=2.0)
MATERIAL_TAG='unaided-colour-i1-q4-atlas.material.v1'
RAND_TAG='colour-i1-random|not-'+MATERIAL_TAG
# 研究者冻结常识先验（预注册 §2；不取自模型输出；family -> (edible yes/no, size big/small, weight heavy/light)）
PRIORS={
 'raven':('no','small','light'),'banana':('yes','small','light'),'wedding dress':('no','big','light'),
 'milk':('yes','small','light'),'cucumber':('yes','small','light'),'snow':('no','small','light'),
 'broccoli':('yes','small','light'),'polar bear':('no','big','heavy'),'crow':('no','small','light'),
 'spinach':('yes','small','light'),'snowman':('no','big','heavy'),'flour':('yes','small','light'),
 'emerald':('no','small','light'),'tuxedo':('no','big','light'),'swan':('no','big','light'),
 'lemon':('yes','small','light'),'salt':('yes','small','light'),'tomato':('yes','small','light'),
 'asparagus':('yes','small','light'),'blood':('no','small','light'),'paper towel':('no','small','light'),
 'eggplant':('yes','small','light'),'mustard (food)':('yes','small','light'),'guacamole':('yes','small','light'),
 'pea':('yes','small','light'),'ruby':('no','small','light'),'stop sign':('no','big','heavy'),
 'sugar':('yes','small','light'),'jade':('no','small','light'),'basketball (ball)':('no','small','light'),
 'houseplant':('no','small','light'),'toilet paper':('no','small','light'),'elephant':('no','big','heavy'),
 'carrot':('yes','small','light'),'artichoke':('yes','small','light'),'palm tree':('no','big','heavy'),
 'ketchup':('yes','small','light'),'lavender (plant)':('no','small','light'),'whiteboard':('no','big','heavy'),
 'pineapple':('yes','small','light'),'baseball glove':('no','small','light'),'canary':('no','small','light'),
 'corn':('yes','small','light'),'wood':('no','small','light'),'zucchini':('yes','small','light'),
 'rubber ducky':('no','small','light'),'herb':('yes','small','light'),'tooth':('no','small','light'),
 'egg':('yes','small','light'),'fire extinguisher':('no','small','heavy'),'golf ball':('no','small','light'),
 'cherry':('yes','small','light'),'limousine':('no','big','heavy'),'chisel':('no','small','light'),
 'flamingo':('no','big','light'),'coal':('no','small','light'),'garlic':('yes','small','light'),
 'diaper':('no','small','light'),'rhinoceros':('no','big','heavy'),'rice':('yes','small','light'),
 'deer':('no','big','heavy'),'lighthouse':('no','big','heavy'),'pumpkin':('yes','big','heavy'),
 'panda':('no','big','heavy'),'tire':('no','big','heavy'),'marshmallow':('yes','small','light'),
 'christmas tree':('no','big','heavy'),'cream':('yes','small','light'),'violin':('no','small','light'),
 'burrito':('yes','small','light'),'willow':('no','big','heavy'),'tangerine':('yes','small','light'),
 'swimming pool':('no','big','heavy'),'grasshopper':('no','small','light'),'chocolate':('yes','small','light'),
 'blueberry':('yes','small','light'),'egg yolk':('yes','small','light'),'light bulb':('no','small','light'),
 'honey':('yes','small','light'),'coffee':('yes','small','light')}
RULE=dict(
 question='(复用-干扰图谱，阶段一第一刀) 四属性族（color 11 类/edible、size、weight 各二分）各构造词嵌入对比方向；每臂在物名 span@写入窗 L0-3 注入本臂族方向（反先验定号，k=1）；全部臂上同时计分四题族行为，产出迁移矩阵 T[A][B]=P(B 答案相对 base 改变|注入 A)。对角=阳性对照；非对角=串扰候选；rnd 臂给经验噪声底 nf=max_B T[rnd][B]。主判：门内族非对角全部 ≤ max(0.10, 2nf) → INDEPENDENCE-CONFIRMED（E+1）；任一超过 → CROSS-TALK-DETECTED（E+1，列串扰对）；某对角 T[A][A] ≤ max(0.15, 2nf) → DIAGONAL-WEAK（D16）。副报告：T 全量、方向余弦重叠矩阵、T 与重叠度秩相关（干扰律第一数据点）、各臂注入方向词位投影逐层曲线。',
 material='80 物体（C13 归档 rank 1–80；前 40 与 C7 逐字同源）/color 题面与 noun_span 逐位复算归档（base color frame0 与 C7 归档 input_ids 逐位断言，R-MET-55/57 锚子集）/edible、size、weight 题面为新模板（预注册 §2），极性词单 token（离线验证）/edible、size、weight 先验为研究者冻结常识（脚本 PRIORS 常量 80 条，不取自模型输出）/6 臂 × 80 物 × 4 题族 × 2 帧=3840 行；case_id 含组/题族隔离；MATERIAL_TAG=unaided-colour-i1-q4-atlas.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
 layout='6 组臂各自成组（每组 640 行），逐组批前向（批 24、宽 64）。注入方向：color=unit(E[rival 色组均]−E[expected 色组均])（逐物）；edible/size/weight=unit(E[pos 极词]−E[neg 极词])（全局，反先验定号）；rnd=种子随机单位方向。注入=物名 span 全位置@L0-3 逐层残差 bf16 加法。计分：色=11 色池化 argmax（归档 choices）；二分=极性词首 token logit 比较。',
 arms='6 臂：base；inj-color/inj-edible/inj-size/inj-weight（各注入本族方向，反先验定号）；inj-rnd（随机方向噪声臂）。R-MTH-37：行字段显式（group,qfam,expected,anti,inj_scale），臂差异断言（每个 inj 臂 vs base：本臂方向列词位投影在写入窗层差 >0；rnd 臂接线同样必须 >0）。',
 endpoints='行为终点：每行答位极性计分（色 argmax/二分 logit 比较）。迁移矩阵 T[A][B]（flip 率，配对键 family#qfam#frame，R-MTH-41）。投影终点：物名首位对五方向（color rival/edible/size/weight/rnd）逐层投影（D25）。基线：逐族 base 一致率（R-MET-55 逐族硬门 ≥0.60；color 缺席=全局 NULL）。判据优先级 预测>剖面>点陈述（D24）。',
 gates='技术门：roundtrip 3840/3840 逐位；每臂首包 repeat 前向逐位相等；每个 inj 臂（含 rnd）本方向列词位投影在写入窗层对 base 差 >0。基线硬门：color 族 base 一致率 <0.60 → NULL-BASELINE-ABSENT；其他族 <0.60 → 该族 LOW-PRIOR 剔除主判。任一技术门不过记 TECH-FAIL。',
 main='T[A][B] 定义见 question。nf=max_B T[rnd][B]。对角门：门内族 A 需 T[A][A]>max(0.15, 2nf)。非对角门：门内族对 (A≠B) 需 T[A][B]≤max(0.10, 2nf)。LOW-PRIOR 族行列剔除主判、如实报告。副报告：重叠度-迁移秩相关（Spearman，16 对含对角）。',
 verdict='1 技术门未过→TECH-FAIL。2 color base 一致率<0.60→NULL-BASELINE-ABSENT（E 集 NULL）。3 门内族<2→LOW-PRIOR-GLOBAL（D16）。4 对角门败→DIAGONAL-WEAK（D16，不占 E 名额）。5 非对角全过→INDEPENDENCE-CONFIRMED（E2 线索，E+1 正账：四族功能独立在干预级成立）。6 任一非对角超阈→CROSS-TALK-DETECTED（E2 线索，E+1 正账：串扰对入干扰律拟合）。判决后不调阈值；修订仅预注册 §10 追加。',
 power='每 (臂,题族) 160 行；二分翻转分辨率 1/160=0.00625；对角效应预期 ≥0.15（SE≈0.036）；3840 行按 C12 实测折算 ≈200–400s；CAP=1200s。smoke=rehearsal=全部 6 臂（门全 exercised）。',
 scope='只检验 Qwen3-4B 单模型、4 族代表样本（离散多类+三个二分族）；连续轴族走 W 线档案不重测；T 矩阵为 E2 线索级不跨模型推广（D10/D22）；edible/size/weight 先验为冻结常识，逐族硬门保护。')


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
        x=float(x)
        return round(x,4) if np.isfinite(x) else None  # D19：缺测折算 null
    return x


def archived_priors():
    agg={}
    for r in lines(FIXED/'case_results.jsonl'):
        agg.setdefault(r['family_id'],[]).append(r['scores'][0])
    out={}
    for fam,ss in agg.items():
        m=np.mean(ss,0)
        w=int(np.argmax(m));tmp=m.copy();tmp[w]=-np.inf
        out[fam]=(w,float(m[w]-tmp.max()))
    return out


def top_objects():
    priors=archived_priors()
    ranked=sorted(priors.items(),key=lambda kv:(-abs(kv[1][1]),kv[0]))
    objs=[f for f,_ in ranked[:N_OBJECTS]]
    return objs,{f:priors[f] for f in objs}


def wrong_map(objs,priors):
    return {f:COLORS[(priors[f][0]+5)%len(COLORS)] for f in objs}


def enc(tok,s):
    ids=tok.encode(s).ids
    assert tok.decode(ids)==s,f'roundtrip failed: {s!r}'
    return ids


def noun_map():
    m={}
    for r in lines(C5_OUT/'questions.jsonl'):
        m.setdefault(r['family_id'],r['noun'])
    return m


_FAM2NOUN=None
def fam_noun(fam):
    """family id -> noun（PRIORS 以名词为键；一次加载缓存）"""
    global _FAM2NOUN
    if _FAM2NOUN is None:
        _FAM2NOUN=noun_map()
    return _FAM2NOUN[fam]


def expect_pole(qfam,fam,color_priors):
    """expected pole index in the 17-slot registry."""
    if qfam=='color':
        return int(color_priors[fam][0])
    ed,sz,wt=PRIORS[fam_noun(fam)]
    return {'edible':(11 if ed=='yes' else 12),'size':(13 if sz=='big' else 14),
            'weight':(15 if wt=='heavy' else 16)}[qfam]


def anti_pole(qfam,fam,color_priors):
    """pole the injection pushes toward (anti-prior)."""
    if qfam=='color':
        return COLORS.index(wrong_map([fam],color_priors)[fam])
    exp=expect_pole(qfam,fam,color_priors)
    return {11:12,12:11,13:14,14:13,15:16,16:15}[exp]


def inj_scale(qfam,fam,color_priors):
    """sign for global dirs (dir pushes toward the pos pole 11/13/15); anti-prior convention."""
    exp=expect_pole(qfam,fam,color_priors)
    return -1.0 if exp in (11,13,15) else 1.0


def build_material(dest):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    objs,color_priors=top_objects()
    nouns=noun_map()
    missing=[f for f in objs if f not in nouns]
    assert not missing,f'noun coverage failed: {missing[:5]}'
    # R-MET-55：color 行 span 逐位复算归档（C5 材料用 PRE_C 前缀）
    p1c=enc(tok,PRE_C)
    q5={}
    for r in lines(C5_OUT/'questions.jsonl'):
        q5.setdefault(r['family_id'],r)
    for f in objs:
        n_ids=enc(tok,' '+nouns[f])
        assert list(range(len(p1c),len(p1c)+len(n_ids)))==q5[f]['span'],f'span mismatch {f}'
    # 极性词单 token 断言（预注册 §2）
    pole_ids={}
    for idx,w in POLE_WORDS.items():
        ids=enc(tok,w)
        assert len(ids)==1,f'pole word must be single token: {w!r} -> {ids}'
        pole_ids[idx]=ids[0]
    rows=[]
    for g in GROUPS:
        for f in objs:
            for qf in QFAMS:
                pre,suf=(PRE_C,SUF_C) if qf=='color' else (PRE_G,SUF_BY_QFAM[qf])
                p1=enc(tok,pre)
                ids_n=enc(tok,' '+nouns[f])
                p2=enc(tok,suf)
                q_ids=p1+ids_n+p2
                noun_span=list(range(len(p1),len(p1)+len(ids_n)))
                exp=expect_pole(qf,f,color_priors)
                anti=anti_pole(qf,f,color_priors)
                if g=='base':
                    sc=0.0
                elif g in ('inj-color','inj-rnd'):
                    sc=1.0  # color 用逐物 rival 向量、rnd 用逐物随机向量（运行时取），定号已含反先验
                else:
                    sc=inj_scale(qf,f,color_priors)  # 二分臂：全局方向反先验定号（与题族无关）
                for frame in (0,1):
                    assert len(q_ids)<=WIDTH-2,(g,f,qf,len(q_ids))
                    cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{f}|{qf}|{frame}'.encode()).hexdigest()[:12]
                    rows.append(dict(source=MATERIAL_TAG,group=g,id=len(rows),family=f,noun=nouns[f],frame=frame,
                        qfam=qf,prompt=tok.decode(q_ids),input_ids=q_ids,noun_span=noun_span,
                        expected=exp,anti=anti,inj_scale=sc,
                        base_winner=COLORS[color_priors[f][0]] if qf=='color' else '',
                        wrong=wrong_map([f],color_priors)[f] if qf=='color' else '',
                        case_id=cid,n_tok=len(q_ids)))
    assert len(rows)==len(GROUPS)*N_OBJECTS*len(QFAMS)*2
    assert len({r['case_id'] for r in rows})==len(rows)
    # R-MET-55/57 锚子集：base+color+frame0 前 40 物 input_ids 与 C7 归档逐位一致
    c7q={}
    for _l in (C7_OUT/'questions.jsonl').open(encoding='utf-8'):
        _q=json.loads(_l)
        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['input_ids']
    assert len(c7q)==40,(len(c7q),'C7 归档 base 题目缺失')
    _base0=[r for r in rows if r['group']=='base' and r['frame']==0 and r['qfam']=='color']
    _bad=[r['family'] for r in _base0 if r['family'] in c7q and r['input_ids']!=c7q[r['family']]]
    assert not _bad,('tokenizer drift vs C7 archive',_bad[:5])
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def group_rows(qs):
    return {g:[q for q in qs if q['group']==g] for g in GROUPS}


def packets(rows):
    rows=sorted(rows,key=lambda r:r['case_id'])
    return [dict(rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]


def make_masks(rows,width=WIDTH):
    off=width-np.array([len(q['input_ids']) for q in rows])
    valid=np.zeros((len(rows),width),dtype=bool)
    noun_first=np.zeros(len(rows),dtype=np.int64)
    noun_mask=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        n=len(q['input_ids']);valid[i,width-n:]=True
        noun_first[i]=off[i]+q['noun_span'][0]
        for s in q['noun_span']:
            noun_mask[i,off[i]+s]=True
    return valid,noun_first,noun_mask


def run_group(model,rows_,dirs_ctx,repeat,start,progress,index,total):
    """Forward one arm over its packets; additive injection replaces KV blocking."""
    import torch as t
    from real_object_color_atlas import logits_info
    gname=rows_[0]['group']
    n_pack=len(packets(rows_))
    S_all=[];M_all=[];proj_all=[];cids=[];lg_first=None;rep=None
    for pi,packet in enumerate(packets(rows_)):
        rows=packet['rows'];n=packet['real']
        padded=rows+[rows[-1]]*(BATCH-len(rows))
        valid,nfirst,nmask=make_masks(padded)
        t_=model.t
        ids=t_.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t_.long,device='cuda')
        vb=t_.as_tensor(valid,device='cuda')
        for i,q in enumerate(padded):
            m=len(q['input_ids']);ids[i,-m:]=t_.tensor(q['input_ids'],device='cuda')
        pos=(vb.cumsum(-1)-1).masked_fill(~vb,0)
        mask=vb[:,None,None,:]&t_.ones(WIDTH,WIDTH,dtype=t_.bool,device='cuda').tril()
        # 每行注入向量（bf16 相加，R-MET-54）：base 臂为零向量
        inj=np.zeros((BATCH,dirs_ctx['d']),np.float32)
        for i,q in enumerate(padded):
            v=dirs_ctx['row_vec'](q)
            if v is not None: inj[i]=v
        inj_t=t.as_tensor(inj,device='cuda').to(t.bfloat16)
        nm=t.as_tensor(nmask,device='cuda')[:,:,None]  # (B,W,1) 注入位置
        x0=model.decoder.embed_tokens(ids)
        ang=model.rope(x0.cuda(),pos)
        xb=x0.cuda()
        projp=np.zeros((n,LAYERS,len(KIND_LABELS)),np.float32)
        dmat=dirs_ctx['dmat'](padded[:n])  # (n,5,d) 五方向单位向量
        dmat_t=t.as_tensor(dmat,device='cuda')
        for b in range(LAYERS):
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(hh)
            if b in WRITE_WIN:
                xb=xb+nm.to(xb.dtype)*inj_t[:,None,:]
            nf_t=t_.as_tensor(nfirst[:n],device='cuda')
            hn=xb[t_.arange(n,device='cuda'),nf_t].float()
            projp[:,b,:]=(hn[:,None,:]*dmat_t.float()).sum(-1).cpu().numpy()
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=np.zeros((n,NP),np.float32)
        M=np.zeros((n,NP),dtype=bool)
        col_rows=np.asarray([i for i,q in enumerate(rows) if q['qfam']=='color'],dtype=np.int64)
        if len(col_rows):
            S[col_rows,:K]=logits_info(lg[col_rows],dirs_ctx['choices']).cpu().numpy().astype(np.float32)
            M[col_rows,:K]=True
        for qf,(pa,pb) in BIN_POLES.items():
            br=np.asarray([i for i,q in enumerate(rows) if q['qfam']==qf],dtype=np.int64)
            if len(br):
                S[br,pa]=lgf[br,dirs_ctx['pole_ids'][pa]].cpu().numpy()
                S[br,pb]=lgf[br,dirs_ctx['pole_ids'][pb]].cpu().numpy()
                M[br,pa]=True;M[br,pb]=True
        if lg_first is None:lg_first=lg
        S_all.append(S);M_all.append(M);proj_all.append(projp);cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask)
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                    xb2=p+layer.mlp.down_proj(hh)
                if b in WRITE_WIN:
                    xb2=xb2+nm.to(xb2.dtype)*inj_t[:,None,:]
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),M=np.concatenate(M_all,0),
        proj=np.concatenate(proj_all,0),case_ids=cids,lg_first=lg_first,rep=rep)


def build_dirs(model,spec,objs,color_priors):
    """Injection direction context: per-object rival colour dirs, global binary dirs, rnd dirs."""
    import torch as t
    E=model.decoder.embed_tokens.weight.detach()  # bf16，不全量升型
    d=E.shape[-1]
    cvecs=np.zeros((K,d),np.float32)
    for c in range(K):
        v=E[t.as_tensor(spec['choices'][c],device='cuda')].float().mean(0)
        cvecs[c]=v.cpu().numpy()
    fam_ix={f:i for i,f in enumerate(objs)}
    rival=np.zeros((len(objs),d),np.float32)
    for f in objs:
        wrong=COLORS.index(wrong_map([f],color_priors)[f]);exp=int(color_priors[f][0])
        v=cvecs[wrong]-cvecs[exp]
        rival[fam_ix[f]]=v/(np.linalg.norm(v)+1e-12)
    gdirs={}
    for qf,(pa,pb) in BIN_POLES.items():
        v=E[int(spec['pole_ids'][pa])].float().cpu().numpy()-E[int(spec['pole_ids'][pb])].float().cpu().numpy()
        gdirs[qf]=v/(np.linalg.norm(v)+1e-12)
    rrng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_TAG.encode()).digest()[:8],'little'))
    rnd=rrng.normal(size=(len(objs),d)).astype(np.float32)
    rnd/=np.linalg.norm(rnd,axis=1,keepdims=True)+1e-12
    # 每物五行方向矩阵（color rival/edible/size/weight/rnd），proj 用
    per_obj=np.zeros((len(objs),5,d),np.float32)
    for i,f in enumerate(objs):
        per_obj[i,0]=rival[i];per_obj[i,1]=gdirs['edible']
        per_obj[i,2]=gdirs['size'];per_obj[i,3]=gdirs['weight'];per_obj[i,4]=rnd[i]
    def row_vec(q):
        if q['group']=='base': return None
        kind=INJ_KIND[q['group']];fi=fam_ix[q['family']]
        if kind=='color': return rival[fi]*DOSE
        if kind=='rnd': return rnd[fi]*DOSE
        return gdirs[kind]*float(q['inj_scale'])*DOSE
    def dmat(rows):
        return np.stack([per_obj[fam_ix[q['family']]] for q in rows],0)
    color_rep=rival.mean(0);color_rep/=np.linalg.norm(color_rep)+1e-12
    gmat=np.stack([color_rep,gdirs['edible'],gdirs['size'],gdirs['weight']],0)
    cos=(gmat@gmat.T).tolist()
    cc={qf:float(np.abs(cvecs@v).max()) for qf,v in gdirs.items()}
    return dict(d=d,rival=rival,gdirs=gdirs,rnd=rnd,row_vec=row_vec,dmat=dmat,
        cos=dict(labels=list(KIND_LABELS[:4]),matrix=cos),cos_color_cross=cc)


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    objs,_=top_objects()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    pole_ids={idx:int(enc(tok,w)[0]) for idx,w in POLE_WORDS.items()}
    return dict(choices=sel['choices'],colors=COLORS,objects=objs,
        priors={f:J(PRIORS[fam_noun(f)]) for f in objs},
        pole_ids=pole_ids,groups=list(GROUPS),qfams=list(QFAMS),
        write_win=list(WRITE_WIN),dose=DOSE,seed=SEED,bootstrap=BOOT,
        thresholds=THRESHOLDS,power=power(),layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())


def dependencies():
    names=['tests/glm5/kv_bf_qwen4.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/green_source_shape_technical.py','tests/gpt5/real_object_color_atlas.py',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_c5_keyswap_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_c10_q4_early_n79_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_I1_Q4_ATLAS_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=0.5
    pw=module.achieved_power(160,d,.10) if hasattr(module,'achieved_power') else None
    return dict(unit='160 rows per (arm, question family)',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.10,.10),check=module.check_phase(.10,160,.10),
        mde_note='MDE reported for DIAGONAL-WEAK / LOW-PRIOR before exclusion-set entry (D19/D23)')


def client():
    cli=Client(CENTER,TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','干扰'),('q','注入'),('q','迁移'),('q','属性族'),('q','复用')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('A14',FIXED),('C5',C5_OUT),('C7',C7_OUT),('C10',C10_OUT),('C13',C13_OUT)):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            parents[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception:  # noqa: BLE001
            parents[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only')
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},
        parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==len(GROUPS)*N_OBJECTS*len(QFAMS)*2 and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()
    spec=spec|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='I1 复用-干扰图谱：4 属性族交叉注入迁移矩阵（阶段一第一刀）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 独立）：门内族非对角迁移全部 ≤ max(0.10, 2nf) → INDEPENDENCE-CONFIRMED（E2 线索，E+1）；备择一：存在非对角超阈 → CROSS-TALK-DETECTED（E+1，串扰对入干扰律拟合）；备择二：某对角 ≤ max(0.15, 2nf) → DIAGONAL-WEAK（D16）；备择三：color 族基线崩坏 → NULL-BASELINE-ABSENT；备择四：TECH-FAIL。',
        alternatives='非对角迁移为噪声（rnd 臂 2nf 经验底捕获）；先验表个别条目错误（逐族 0.60 硬门降级 LOW-PRIOR）；注入剂量不足（对角门捕获）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-i1-q4-atlas',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer_poles','noun_first_five_direction_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=len(qs),groups=len(GROUPS),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL4)==acq['model_snapshot'] and file_sha(MDL4/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    for g in GROUPS[1:]:
        assert st['wiring'][g]['proj_win_max']>0,f'injection wiring gate failed: {g}'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'i1-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_I1_Q4_ATLAS_PREREG_v1 的预注册执行（阶段一：复用-干扰图谱第一刀）：4 属性族（color/edible/size/weight）× 反先验方向注入 @写入窗 L0-3 × 4 题族交叉计分，产出 4×4 行为迁移矩阵 T[A][B] + 方向余弦重叠矩阵 + rnd 噪声臂；门内族非对角全过 max(0.10,2nf) 门 → INDEPENDENCE-CONFIRMED（E+1）。6 臂 × 80 物 × 4 题族 × 2 帧=3840 行。前 40 物 color 题与 C7 逐位锚。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def answer_of(S_row,qfam):
    if qfam=='color': return int(np.argmax(S_row[:K]))
    pa,pb=BIN_POLES[qfam]
    return pa if S_row[pa]>S_row[pb] else pb


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    th=spec['thresholds']
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    groups=raw['groups'].tolist();cases=raw['case_ids'].tolist()
    row_of={c:i for i,c in enumerate(cases)}
    qs=[q for q in qs if q['case_id'] in row_of]
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['S'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    qf=np.array([q['qfam'] for q in qs])
    exp=np.array([q['expected'] for q in qs])
    ans_all=np.array([answer_of(S[i],qf[i]) for i in range(len(qs))])
    base_ans={};agree={}
    for qfam in QFAMS:
        sel=np.where((G=='base')&(qf==qfam))[0]
        agree[qfam]=float((ans_all[sel]==exp[sel]).mean()) if len(sel) else float('nan')
        for i in sel:
            base_ans[f'{qs[i]["family"]}#{qfam}#{qs[i]["frame"]}']=int(ans_all[i])
    # 迁移矩阵 T[A][B]：flip 率（答案相对 base 改变），配对键 R-MTH-41
    kinds=['color','edible','size','weight','rnd']
    T={a:{} for a in kinds}
    for g,kind in INJ_KIND.items():
        for qfam in QFAMS:
            sel=np.where((G==g)&(qf==qfam))[0]
            fl=[]
            for i in sel:
                b=base_ans.get(f'{qs[i]["family"]}#{qfam}#{qs[i]["frame"]}')
                if b is None: continue
                fl.append(0.0 if int(ans_all[i])==b else 1.0)
            T[kind][qfam]=float(np.mean(fl)) if fl else float('nan')
    gated=[qfam for qfam in QFAMS if agree.get(qfam,0.0)>=th['base_gate']]
    lowprior=[qfam for qfam in QFAMS if qfam not in gated]
    nf=max([T['rnd'][qfam] for qfam in gated] or [0.0])
    off_thresh=max(th['offdiag'],th['noise_mult']*nf)
    diag_thresh=max(th['diag'],th['noise_mult']*nf)
    diag={a:T[a][a] for a in ('color','edible','size','weight') if a in gated}
    diag_ok={a:bool(v>diag_thresh) for a,v in diag.items()}
    cross={}
    for a in ('color','edible','size','weight'):
        if a not in gated: continue
        for b in gated:
            if a==b: continue
            if T[a][b]>off_thresh: cross[f'{a}->{b}']=T[a][b]
    beh={}
    for g in GROUPS:
        for qfam in QFAMS:
            sel=np.where((G==g)&(qf==qfam))[0]
            beh[f'{g}:{qfam}']=dict(agree_exp=round(float((ans_all[sel]==exp[sel]).mean()),4) if len(sel) else None)
    proj_curve={g:[round(float(PR[G==g][:,b,KIND_IX[INJ_KIND.get(g,'color')]].mean()),4) if INJ_KIND.get(g) else
                   round(float(PR[G==g][:,b,0].mean()),4) for b in range(LAYERS)] for g in GROUPS if (G==g).any()}
    wiring=tech.get('wiring',{})
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and all(wiring.get(g,{}).get('proj_win_max',0)>0 for g in GROUPS[1:]))
    label='ATLAS@4x4'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif 'color' not in gated:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（color base 一致率 {agree["color"]:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='color 题面未取回先验：禁同子空间直接再开')
    elif len(gated)<2:
        verdict=dict(verdict=f'LOW-PRIOR-GLOBAL（门内族 {gated}，D16）',next_step='先验表或模板需修订后另立新预注册')
    elif not all(diag_ok.values()):
        weak=[a for a,v in diag_ok.items() if not v]
        verdict=dict(verdict=f'DIAGONAL-WEAK（对角不足：{weak}；diag 门 {diag_thresh:.3f}，D16）× {label}',
            next_step='写入窗剂量/层位不足以因果改写该族；升剂量或换窗另立预注册')
    elif cross:
        verdict=dict(verdict=f'CROSS-TALK-DETECTED（串扰对 {cross}，门 {off_thresh:.3f}，E2 线索 E+1）× {label}',
            next_step='串扰对进入干扰律拟合（与重叠度相关）；低串扰对独立成立')
    else:
        verdict=dict(verdict=f'INDEPENDENCE-CONFIRMED（非对角全 ≤{off_thresh:.3f}，nf={nf:.3f}，E2 线索 E+1）× {label}',
            next_step='四族功能独立在干预级成立；干扰律拟合进入重叠度定标轮')
    if lowprior and not verdict['verdict'].startswith(('TECH-FAIL','NULL-BASELINE')):
        verdict['verdict']=verdict['verdict']+f' [LOW-PRIOR 剔除: {lowprior}]'
    corr=None
    try:
        cosm=tech['overlap']['matrix'];labels=tech['overlap']['labels']
        kind_ix={lab:i for i,lab in enumerate(labels)}
        xs=[];ys=[]
        for a in ('color','edible','size','weight'):
            if a not in gated: continue
            for b in gated:
                xs.append(T[a][b]);ys.append(abs(cosm[kind_ix[a]][kind_ix[b]]))
        if len(xs)>=5:
            xr=np.argsort(np.argsort(xs));yr=np.argsort(np.argsort(ys))
            corr=round(float(np.corrcoef(xr,yr)[0,1]),4)
    except Exception:  # noqa: BLE001
        corr=None
    conclusion=dict(schema='unaided-colour-i1-q4-atlas.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},
        technical_passed=tech_ok,
        base_agree=J(agree),low_prior=J(lowprior),noise_floor=J(nf),
        off_diag_threshold=J(off_thresh),diag_threshold=J(diag_thresh),
        T_matrix=J(T),diagonal=J(diag),diag_ok=J(diag_ok),crosstalk=J(cross),
        overlap=J(tech.get('overlap')),overlap_transfer_spearman=J(corr),
        proj_curves=J(proj_curve),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions (own-direction column); R-MTH-41 family#qfam#frame pairing; R-MET-55 per-family baseline hard gate (C7 anchor on colour rows); anti-prior injection; rnd noise arm; thresholds frozen in COLOUR_I1_Q4_ATLAS_PREREG_v1.')
    prof=['# I1 复用-干扰图谱（Qwen3-4B，80 物 × 4 题族）剖面','',
        'base 一致率: '+' | '.join(f'{qfam}={agree.get(qfam,float("nan")):.3f}' for qfam in QFAMS),
        f'噪声底 nf={nf:.3f} | 非对角门 {off_thresh:.3f} | 对角门 {diag_thresh:.3f}',
        'T 矩阵（行=注入族，列=被测族）:']
    for a in kinds:
        prof.append(' | '.join([a]+[f'{T[a][qfam]:.3f}' for qfam in QFAMS]))
    prof+=['',f'重叠-迁移 Spearman: {corr}',
        f'门内族: {gated} | LOW-PRIOR: {lowprior}',
        '',f"判决：{verdict['verdict']}",'']
    (out/'i1-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            key=f'{q["family"]}#{q["qfam"]}#{q["frame"]}'
            b=base_ans.get(key)
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                qfam=str(q['qfam']),expected=int(q['expected']),answer=int(ans_all[i2]),
                base_answer=b if b is not None else None,
                flipped=bool(b is not None and q['group']!='base' and int(ans_all[i2])!=b))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    n_obj=16
    L=LAYERS
    fams=[f'fam{i}' for i in range(n_obj)]
    n_rows_per_cell=n_obj*2  # 每 (臂,题族) 行数
    def make(scen):
        rows=[]
        for g in GROUPS:
            for i,f in enumerate(fams):
                for qf in QFAMS:
                    exp=(i%K) if qf=='color' else {'edible':11,'size':13,'weight':15}[qf]
                    anti=(exp+5)%K if qf=='color' else {11:12,12:11,13:14,14:13,15:16,16:15}[exp]
                    for frame in (0,1):
                        rows.append(dict(case_id=f'{g}-{f}-{qf}-{frame}',group=g,id=len(rows),family=f,frame=frame,
                            qfam=qf,prompt='x',input_ids=list(range(10)),noun_span=[2],
                            expected=exp,anti=anti,inj_scale=1.0,base_winner='',wrong=''))
        return rows
    base_wrong=2            # base 一致率 (32-2)/32=0.9375（base 答错行放尾部）
    diag_flip=10            # 10/32=0.3125 > 0.15
    off_flip=1              # 1/32=0.03125 ≤ 0.10
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make(scen)
        rng=np.random.default_rng(7)
        S=np.zeros((len(qs2),NP),np.float32);M=np.zeros((len(qs2),NP),bool)
        proj=np.zeros((len(qs2),L,5),np.float32)
        cnt={};base_ans={}
        for i,q in enumerate(qs2):
            qf=q['qfam'];exp=q['expected'];anti=q['anti']
            # 全部行先填 base-correct 模式（注入臂未翻转行保持期望答案）
            if qf=='color':
                M[i,:K]=True;S[i,:K]=3.+rng.normal(0,.01,K);S[i,exp]=4.5
            else:
                pa,pb=BIN_POLES[qf];M[i,pa]=True;M[i,pb]=True;S[i,pa]=4.5;S[i,pb]=3.
            if q['group']=='base':
                cnt[(qf,)]=cnt.get((qf,),0)+1
                nwrong=18 if (scen=='lowprior' and qf=='size') else base_wrong
                if cnt[(qf,)]>n_rows_per_cell-nwrong:  # 尾部 nwrong 行答错
                    if qf=='color': S[i,:K]=3.;S[i,anti]=4.5
                    else:
                        pa,pb=BIN_POLES[qf];S[i,pa]=3.;S[i,pb]=4.5
                base_ans[f'{q["family"]}#{qf}#{q["frame"]}']=int(answer_of(S[i],qf))
        # 注入臂确定性翻转：每 (臂,题族) 前 k 行答案改为反先验/异答案
        for g,kind in INJ_KIND.items():
            kflip=diag_flip if kind!='rnd' else 0
            for qf in QFAMS:
                kk=kflip if kind==qf else (off_flip if kind!='rnd' else 0)
                if scen=='crosstalk' and kind=='size' and qf=='edible': kk=8
                c2=0
                for i,q in enumerate(qs2):
                    if q['group']!=g or q['qfam']!=qf: continue
                    key=f'{q["family"]}#{qf}#{q["frame"]}'
                    c2+=1
                    if c2<=kk:
                        if qf=='color': S[i,:K]=3.;S[i,q['anti']]=4.5
                        else:
                            pa,pb=BIN_POLES[qf]
                            cur=base_ans[key]
                            other=pb if cur==pa else pa
                            S[i,pa]=3.;S[i,pb]=3.;S[i,other]=4.5
            proj[[i for i,q in enumerate(qs2) if q['group']==g],:,:]=0.3
        okw=0 if scen=='techfail' else 1.
        wiring={g:dict(proj_win_max=okw if not (scen=='techfail' and g=='inj-color') else 0.,
                       proj_pre_max=0.) for g in GROUPS[1:]}
        tech=dict(layout=[24,10],smoke=False,groups=len(GROUPS),rows=len(qs2),seconds=1.,
            roundtrip_exact=0 if scen=='techfail' else len(qs2),
            roundtrip_total=len(qs2),
            repeat_equal=scen!='techfail',repeat_max_abs=0.,sham_max_kl=0.,
            wiring=wiring,overlap=dict(labels=['color','edible','size','weight'],
                matrix=[[1,.02,.03,.01],[.02,1,.05,.02],[.03,.05,1,.04],[.01,.02,.04,1]]),
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',S=S,M=M,proj=proj,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('independent','crosstalk','lowprior','techfail')}
    assert got['independent'].startswith('INDEPENDENCE-CONFIRMED'),got
    assert got['crosstalk'].startswith('CROSS-TALK-DETECTED'),got
    assert got['lowprior'].startswith('INDEPENDENCE-CONFIRMED') and 'LOW-PRIOR' in got['lowprior'],got
    assert got['techfail'].startswith('TECH-FAIL'),got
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
        save(work/'conclusion.json',conclusion);keep('i1-profile.md','derived')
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
    for n in ('conclusion.json','technical.json','i1-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen4 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    gr=group_rows(qs)
    groups=[GROUPS[i] for i in (SMOKE_GROUPS if (smoke or rehearsal) else range(len(GROUPS)))]
    tech=[];start=monotonic()
    print(f'Loading BF16 Qwen3-4B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    from tokenizers import Tokenizer
    model_tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            objs=spec['objects']
            color_priors=top_objects()[1]
            spec['pole_ids']={int(k):int(v) for k,v in spec['pole_ids'].items()}  # protocol JSON 键为字符串（R-MET-57：smoke/rehearsal 与 formal 的 spec 来源不同，必须在此统一）
            dirs_ctx=build_dirs(model,spec,objs,color_priors)
            dirs_ctx['choices']=spec['choices']
            dirs_ctx['pole_ids']=spec['pole_ids']
            got={}
            for gi,g in enumerate(groups):
                outs=run_group(model,gr[g],dirs_ctx,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
            # 接线断言（R-MTH-37/41）：每个 inj 臂本方向列 vs base 同列，family#qfam#frame 配对
            wiring={}
            if 'base' in got:
                qof={q['case_id']:q for q in qs}
                ia={qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']):i
                    for i,c in enumerate(got['base']['case_ids'])}
                for g in GROUPS[1:]:
                    if g not in got: continue
                    kind=INJ_KIND[g];col=KIND_IX[kind]
                    keys=[qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                    pairs=[(ia[k],i) for i,k in enumerate(keys) if k in ia]
                    pa=got['base']['proj'][:, :, col][[a for a,_ in pairs]]
                    pb=got[g]['proj'][:, :, col][[b for _,b in pairs]]
                    dl=np.abs(pa-pb).max(axis=0)  # 每层最大|差|：接线门只证注入真实改变前向（符号不定向）
                    wiring[g]=dict(proj_win_max=float(dl[list(WRITE_WIN)].max()),
                        proj_pre_max=float(dl[:WRITE_WIN[0]].max()) if WRITE_WIN[0]>0 else 0.0)
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,wiring=J(wiring),
                overlap=J(dict(labels=list(KIND_LABELS[:4]),matrix=dirs_ctx['cos']['matrix'],color_cross=dirs_ctx['cos_color_cross'])),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            M=np.concatenate([got[g]['M'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',S=S,M=M,proj=proj,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k not in ('per_packet','overlap')},ensure_ascii=False),flush=True)


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='I1 复用-干扰图谱技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    report_=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report_.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','i1-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec();qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),cases=len(qs),
        groups=len(GROUPS),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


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
