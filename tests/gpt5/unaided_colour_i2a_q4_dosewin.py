"""
Step I2a: dose-window calibration (stage-1 second cut, after I1 DIAGONAL-WEAK).
I1 showed k=1 @ write-window L0-3 fails to causally rewrite any of the four
attribute families on Qwen3-4B (diagonal flips 0.025-0.0625 ~= noise floor)
while the wiring profile proved the injections physically land. Two candidate
causes remain entangled: dose too small vs window misplaced. I2a separates
them with a frozen grid: 4 families x doses {4,16,64} x windows
{L0-3, L6-12, L16-22, L26-30} = 48 calibration arms (each scored on its own
family only, 160 rows), plus 4 seeded-random arms at k=64 (one per window,
40 objects x 4 qfams x 1 frame) for the empirical noise floor, plus the base
arm (640 rows, all four qfams). Total 8960 rows / 53 groups.
A family is STEERABLE iff its best arm flip > max(0.15, 2*nf). The mechanical
selection rule (best arm, ties -> smaller dose then earlier window) is frozen
here so I2b can reference the archived selection block. Verdicts: TECH-FAIL /
NULL-BASELINE-ABSENT (colour gate, R-MET-55) / LOW-PRIOR-GLOBAL (D16) /
DOSE-CEILING (D16, no family steerable) / STEERABLE-MAPPED (E2 clue, E+1).
Materials reuse the I1 generator (same 80 objects, priors, templates, pole
words); base colour frame-0 rows stay input_ids-anchored to the C7 archive
(R-MET-55/57). Thresholds frozen in COLOUR_I2A_Q4_DOSEWIN_PREREG_v1.
Conclusion words capped per D10/D22.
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
import unaided_colour_i1_q4_atlas as i1
from unaided_colour_i1_q4_atlas import (QFAMS,COLORS,K,NP,POLE_WORDS,BIN_POLES,PRE_C,SUF_C,PRE_G,SUF_BY_QFAM,
    LAYERS,BATCH,WIDTH,KIND_IX,answer_of,lines,J,enc,read,save,file_sha,digest,snapshot,validate_plan,
    top_objects,wrong_map,noun_map,fam_noun,expect_pole,anti_pole,inj_scale,client,parent_receipt)
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,GpuLease,assert_closed,bounded_engine,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine

RESULT=REPO/'tests/gpt5/result'
FIXED=i1.FIXED
C5_OUT=i1.C5_OUT
C7_OUT=i1.C7_OUT
I1_OUT=RESULT/'unaided_colour_i1_q4_atlas_v1'
OUT=RESULT/'unaided_colour_i2a_q4_dosewin_v1'
SMOKE=REPO/'tests/gpt5_temp/unaided_colour_i2a_smoke'
SYNTHETIC=REPO/'tests/glm5_temp/unaided_i2a_selftest'
REH=REPO/'tests/gpt5_temp/unaided_colour_i2a_rehearsal'
MDL4=i1.MDL4
assert (MDL4/'tokenizer.json').is_file()
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-i2a-q4-dosewin.v1'
RUN='unaided-colour-i2a-q4-dosewin-v1'
CAP=2400
SEED=2026120715
DOSES=(4.0,16.0,64.0)
# 预注册 §2：W0 写入窗（I1）；W1 重量峰区；W2 颜色峰区；W3 晚层（C7 读取窗邻域）
WINS=((0,1,2,3),(6,7,8,9,10,11,12),(16,17,18,19,20,21,22),(26,27,28,29,30))
WIN_TAGS=('w0','w1','w2','w3')
RND_DOSE=64.0
RND_N=40
CAL_GROUPS=tuple(f'cal-{knd}-k{int(d)}-{w}' for knd in QFAMS for d in DOSES for w in WIN_TAGS)
RND_GROUPS=tuple(f'cal-rnd-k{int(RND_DOSE)}-{w}' for w in WIN_TAGS)
GROUPS=('base',)+CAL_GROUPS+RND_GROUPS
THRESHOLDS=dict(alpha=.05,base_gate=.60,steer=.15,noise_mult=2.0)
MATERIAL_TAG='unaided-colour-i2a-q4-dosewin.material.v1'
RULE=dict(
 question='(剂量-窗位标定，阶段一第二刀) I1 判决 DIAGONAL-WEAK 后分离「剂量不足 vs 窗位错位」：4 属性族 × 剂量 {4,16,64} × 窗 {L0-3,L6-12,L16-22,L26-30} = 48 标定臂（各只计分本族，160 行）+ rnd k=64 × 4 窗噪声臂 + base。可改写门：某 (族,k,窗) flip > max(0.15, 2nf) → STEERABLE。机械选择规则（供 I2b 冻结引用）：每族有效臂=12 臂 flip 最大者，并列取 k 小、窗早。主判：无任何门内族可改写 → DOSE-CEILING（D16，方向级否定证据=全响应面）；≥1 族可改写 → STEERABLE-MAPPED（E2 线索 E+1，交付各族有效 (k*,W*) 与完整响应面）。',
 material='复用 I1 材料生成器：同 80 物（C13 rank 1-80）、同先验（i1.PRIORS 冻结常识）、同题面模板、同极性词（单 token）。base=80 物×4 题族×2 帧=640 行（color frame0 与 C7 归档逐位锚，R-MET-55/57）；标定臂=每臂 80 物×2 帧×本族题=160 行；rnd 臂=40 物（objs 前 40，按先验裕度排序确定性）×4 题族×1 帧=160 行。总 8960 行 53 组。MATERIAL_TAG=unaided-colour-i2a-q4-dosewin.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）。',
 layout='53 组逐组批前向（批 24、宽 36 层）。注入=物名 span 全位置 × 本臂窗逐层残差 bf16 加法（R-MET-54），剂量=方向模长倍数。color=逐物 rival 单位向量（wrong−expected 色嵌入均差）；二分族=全局极性差单位向量（反先验定号）；rnd=逐物种子随机单位向量。',
 arms='53 组臂口径：base；48 标定臂 cal-{kind}-k{d}-{w}；4 rnd 臂 cal-rnd-k64-{w}。R-MTH-37：每臂本方向列词位投影在**本臂窗**层对 base 配对差 >0；臂间差异按 family#qfam#frame 配对（R-MTH-41）。',
 endpoints='行为终点：答位极性计分（色 argmax/二分 logit 比较），flip=答案相对 base 改变。投影终点：物名首位对五方向逐层投影。基线：逐族 base 一致率（R-MET-55 硬门 ≥0.60；color 缺席=全局 NULL）。响应面 surf[kind][dose][win]=flip 全表交付（D24 预测>剖面>点陈述）。',
 gates='技术门：roundtrip 8960/8960 逐位；每臂首包 repeat 逐位相等；每臂本方向列词位投影在本臂窗对 base 差 >0。基线硬门：color <0.60 → NULL-BASELINE-ABSENT；其他族 <0.60 → LOW-PRIOR 剔除门内集。任一技术门不过记 TECH-FAIL。',
 main='nf=max over (rnd 臂×窗×题族) flip。可改写门 flip > max(0.15, 2nf)。选择规则见 question（机械式：argmax flip，并列 k 小、窗早）。LOW-PRIOR 族不入门内集、如实报告。',
 verdict='1 技术门未过→TECH-FAIL。2 color base<0.60→NULL-BASELINE-ABSENT（E 集 NULL）。3 门内族<2→LOW-PRIOR-GLOBAL（D16）。4 无门内族可改写→DOSE-CEILING（D16，不占 E 名额；响应面全表=方向级否定证据；禁同参数域加剂量重跑）。5 ≥1 族可改写→STEERABLE-MAPPED（E2 线索，E+1 正账；交付各族有效 (k*,W*)）。判决后不调阈值；修订仅预注册 §10 追加。',
 power='每标定臂 160 行，二分 flip 分辨率 1/160=0.00625；可改写门 0.15（MDE 按 D19/D23 报告）；8960 行按 I1 实测折算 ≈700–900s；CAP=2400s。smoke=rehearsal=全部 53 组（门全 exercised）。',
 scope='只检验 Qwen3-4B 单模型、方向级残差加法干预、4 个预注册窗与 3 档剂量；结论不跨模型推广（D10/D22）；窗位依据来自 14B/W 线档案，4B 层位对应由响应面本身实测；k=64 晚层饱和或非单调如实报告，不单点否定。')


def build_material2(dest):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    objs,color_priors=top_objects()
    nouns=noun_map()
    assert not [f for f in objs if f not in nouns]
    p1c=enc(tok,PRE_C)
    q5={}
    for r in lines(C5_OUT/'questions.jsonl'):
        q5.setdefault(r['family_id'],r)
    for f in objs:
        n_ids=enc(tok,' '+nouns[f])
        assert list(range(len(p1c),len(p1c)+len(n_ids)))==q5[f]['span'],f'span mismatch {f}'
    pole_ids={}
    for idx,w in POLE_WORDS.items():
        ids=enc(tok,w)
        assert len(ids)==1,f'pole word must be single token: {w!r} -> {ids}'
        pole_ids[idx]=ids[0]
    rows=[]
    def add(g,qfams_,obj_subset,frames,dose,win_id):
        for f in obj_subset:
            for qf in qfams_:
                pre,suf=(PRE_C,SUF_C) if qf=='color' else (PRE_G,SUF_BY_QFAM[qf])
                p1=enc(tok,pre)
                ids_n=enc(tok,' '+nouns[f])
                q_ids=p1+ids_n+enc(tok,suf)
                noun_span=list(range(len(p1),len(p1)+len(ids_n)))
                exp=expect_pole(qf,f,color_priors)
                anti=anti_pole(qf,f,color_priors)
                if g=='base': sc=0.0
                elif 'rnd' in g or qf=='color': sc=1.0
                else: sc=inj_scale(qf,f,color_priors)
                for frame in frames:
                    assert len(q_ids)<=WIDTH-2,(g,f,qf,len(q_ids))
                    cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{f}|{qf}|{frame}'.encode()).hexdigest()[:12]
                    rows.append(dict(source=MATERIAL_TAG,group=g,id=len(rows),family=f,noun=nouns[f],frame=frame,
                        qfam=qf,prompt=tok.decode(q_ids),input_ids=q_ids,noun_span=noun_span,
                        expected=exp,anti=anti,inj_scale=sc,dose=dose,win_id=win_id,
                        base_winner=COLORS[color_priors[f][0]] if qf=='color' else '',
                        wrong=wrong_map([f],color_priors)[f] if qf=='color' else '',
                        case_id=cid,n_tok=len(q_ids)))
    add('base',QFAMS,objs,(0,1),0.0,-1)
    for knd in QFAMS:
        for d in DOSES:
            for wi in range(len(WINS)):
                add(f'cal-{knd}-k{int(d)}-{WIN_TAGS[wi]}',(knd,),objs,(0,1),float(d),wi)
    for wi in range(len(WINS)):
        add(f'cal-rnd-k{int(RND_DOSE)}-{WIN_TAGS[wi]}',QFAMS,objs[:RND_N],(0,),RND_DOSE,wi)
    assert len(rows)==640+len(CAL_GROUPS)*160+len(RND_GROUPS)*160,len(rows)
    assert len({r['case_id'] for r in rows})==len(rows)
    c7q={}
    for _l in (C7_OUT/'questions.jsonl').open(encoding='utf-8'):
        _q=json.loads(_l)
        if _q['group']=='base' and _q['frame']==0: c7q[_q['family']]=_q['input_ids']
    assert len(c7q)==40
    _base0=[r for r in rows if r['group']=='base' and r['frame']==0 and r['qfam']=='color']
    _bad=[r['family'] for r in _base0 if r['family'] in c7q and r['input_ids']!=c7q[r['family']]]
    assert not _bad,('tokenizer drift vs C7 archive',_bad[:5])
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows


def group_rows(qs):
    return {g:[q for q in qs if q['group']==g] for g in GROUPS}


def parse_arm(g):
    """group name -> (kind,dose,win tuple). base -> (None,0.0,())."""
    if g=='base': return None,0.0,()
    parts=g.split('-')  # cal-{kind}-k{d}-{w} | cal-rnd-k64-{w}
    kind='rnd' if parts[1]=='rnd' else parts[1]
    d=float(parts[2][1:])
    wi=int(parts[3][1:])
    return kind,d,WINS[wi]


def packets(rows):
    rows=sorted(rows,key=lambda r:r['case_id'])
    return [dict(rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]


def make_masks(rows,width=WIDTH):
    return i1.make_masks(rows,width)


def run_group2(model,rows_,dirs_ctx,kind,dose,win,repeat,start,progress,index,total):
    """Forward one arm; additive injection at the arm's own window with the arm's dose."""
    import torch as t
    from real_object_color_atlas import logits_info
    gname=rows_[0]['group']
    n_pack=len(packets(rows_))
    S_all=[];M_all=[];proj_all=[];norms_all=[];cids=[];lg_first=None;rep=None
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
        inj=np.zeros((BATCH,dirs_ctx['d']),np.float32)
        fam_ix=dirs_ctx['fam_ix']
        for i,q in enumerate(padded):
            if kind is None: continue
            fi=fam_ix[q['family']]
            if kind=='color': v=dirs_ctx['rival'][fi]
            elif kind=='rnd': v=dirs_ctx['rnd'][fi]
            else: v=dirs_ctx['gdirs'][kind]*float(q['inj_scale'])
            inj[i]=v*dose
        inj_t=t.as_tensor(inj,device='cuda').to(t.bfloat16)
        nm=t.as_tensor(nmask,device='cuda')[:,:,None]
        x0=model.decoder.embed_tokens(ids)
        ang=model.rope(x0.cuda(),pos)
        xb=x0.cuda()
        projp=np.zeros((n,LAYERS,5),np.float32)
        normp=np.zeros((n,LAYERS),np.float32)
        dmat=dirs_ctx['dmat'](padded[:n])
        dmat_t=t.as_tensor(dmat,device='cuda')
        for b in range(LAYERS):
            with model.block(b) as layer:
                q_,k_,v_=model.qkv(layer,xb,ang)
                z=model.attention(layer,q_,k_,v_,mask)
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(hh)
            if b in win:
                xb=xb+nm.to(xb.dtype)*inj_t[:,None,:]
            nf_t=t_.as_tensor(nfirst[:n],device='cuda')
            hn=xb[t_.arange(n,device='cuda'),nf_t].float()
            projp[:,b,:]=(hn[:,None,:]*dmat_t.float()).sum(-1).cpu().numpy()
            normp[:,b]=hn.norm(dim=-1).cpu().numpy()
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=np.zeros((n,NP),np.float32);M=np.zeros((n,NP),dtype=bool)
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
        S_all.append(S);M_all.append(M);proj_all.append(projp);norms_all.append(normp)
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q_,k_,v_=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q_,k_,v_,mask)
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                    xb2=p+layer.mlp.down_proj(hh)
                if b in win:
                    xb2=xb2+nm.to(xb2.dtype)*inj_t[:,None,:]
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),M=np.concatenate(M_all,0),
        proj=np.concatenate(proj_all,0),norms=np.concatenate(norms_all,0),
        case_ids=cids,lg_first=lg_first,rep=rep)


def build_dirs2(model,spec,objs,color_priors):
    import torch as t
    E=model.decoder.embed_tokens.weight.detach()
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
    rrng=np.random.default_rng(SEED)
    rnd=rrng.normal(size=(len(objs),d)).astype(np.float32)
    rnd/=np.linalg.norm(rnd,axis=1,keepdims=True)+1e-12
    per_obj=np.zeros((len(objs),5,d),np.float32)
    for i,f in enumerate(objs):
        per_obj[i,0]=rival[i];per_obj[i,1]=gdirs['edible']
        per_obj[i,2]=gdirs['size'];per_obj[i,3]=gdirs['weight'];per_obj[i,4]=rnd[i]
    def dmat(rows):
        return np.stack([per_obj[fam_ix[q['family']]] for q in rows],0)
    color_rep=rival.mean(0);color_rep/=np.linalg.norm(color_rep)+1e-12
    gmat=np.stack([color_rep,gdirs['edible'],gdirs['size'],gdirs['weight']],0)
    cos=(gmat@gmat.T).tolist()
    cc={qf:float(np.abs(cvecs@v).max()) for qf,v in gdirs.items()}
    return dict(d=d,rival=rival,gdirs=gdirs,rnd=rnd,dmat=dmat,fam_ix=fam_ix,
        cos=dict(labels=list(QFAMS),matrix=cos),cos_color_cross=cc)


def provisional_spec():
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    objs,_=top_objects()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    pole_ids={idx:int(enc(tok,w)[0]) for idx,w in POLE_WORDS.items()}
    return dict(choices=sel['choices'],colors=COLORS,objects=objs,
        priors={f:J(i1.PRIORS[fam_noun(f)]) for f in objs},
        pole_ids=pole_ids,groups=list(GROUPS),qfams=list(QFAMS),
        doses=list(DOSES),wins=[list(w) for w in WINS],win_tags=list(WIN_TAGS),
        rnd_dose=RND_DOSE,rnd_n=RND_N,seed=SEED,thresholds=THRESHOLDS,
        power=power(),layers=LAYERS,batch=BATCH,width=WIDTH)


def dependencies():
    names=['tests/glm5/kv_bf_qwen4.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/green_source_shape_technical.py','tests/gpt5/real_object_color_atlas.py',
           'tests/gpt5/unaided_colour_i1_q4_atlas.py',
           'tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_c5_keyswap_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_c7_competition_nat_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_i1_q4_atlas_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_I2A_Q4_DOSEWIN_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    d=0.5
    pw=module.achieved_power(160,d,.05) if hasattr(module,'achieved_power') else None
    return dict(unit='160 rows per calibration arm',d=d,power=round(pw,3) if pw is not None else None,
        n_required=module.n_required(.05,.10),check=module.check_phase(.05,160,.10),
        mde_note='MDE for DOSE-CEILING before entry (D19/D23); flip resolution 1/160 per binary arm')


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','剂量'),('q','标定'),('q','注入'),('q','响应面'),('q','属性族')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('I1',I1_OUT),('C7',C7_OUT),('C13',i1.C13_OUT)):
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
    rows=build_material2(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==640+len(CAL_GROUPS)*160+len(RND_GROUPS)*160 and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()
    spec=spec|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(range(len(GROUPS))))
    plan=old|dict(title='I2a 剂量-窗位标定：4 属性族注入剂量阶梯×窗扫描（阶段一第二刀）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H1 可控）：≥1 门内族存在 (k,W) 使对角 flip > max(0.15, 2nf) → STEERABLE-MAPPED（E2 线索，E+1），交付各族有效 (k*,W*) 与响应面；备择一：全部族不可改写 → DOSE-CEILING（D16，方向级否定证据）；备择二：color 基线崩坏 → NULL-BASELINE-ABSENT；备择三：LOW-PRIOR-GLOBAL；备择四：TECH-FAIL。',
        alternatives='响应面非单调（晚层大剂量饱和）如实报告；rnd 噪声底捕获表观翻转；k=64 破坏性行为退化（投影与行为分臂检出）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-i2a-q4-dosewin',revision='v1',case_count=len(qs),exposure=RULE['material'],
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
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'i2a-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_I2A_Q4_DOSEWIN_PREREG_v1 的预注册执行（阶段一第二刀：剂量-窗位标定）：I1 DIAGONAL-WEAK 后分离剂量与窗位两解释——4 属性族 × 剂量 {4,16,64} × 窗 {L0-3,L6-12,L16-22,L26-30} = 48 标定臂 + rnd k64×4 窗噪声臂 + base，共 8960 行 53 组。可改写门 flip>max(0.15,2nf)；≥1 族可改写 → STEERABLE-MAPPED（E+1），全族不可改写 → DOSE-CEILING（D16）。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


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
    # 逐臂聚合：surf[kind]['dose|win']=flip；rnd 臂按题族分格
    surf={knd:{} for knd in QFAMS};rnd_cells={}
    for g in sorted(set(groups)-{'base'}):
        kind,dose,win=parse_arm(g)
        sel=np.where(G==g)[0]
        fl=[]
        for i in sel:
            b=base_ans.get(f'{qs[i]["family"]}#{qs[i]["qfam"]}#{qs[i]["frame"]}')
            if b is None: continue
            fl.append(0.0 if int(ans_all[i])==b else 1.0)
        val=float(np.mean(fl)) if fl else float('nan')
        if kind=='rnd':
            rnd_cells[g]=dict(dose=dose,win=list(win),cells={})
            for qfam in QFAMS:
                s2=[i for i in sel if qf[i]==qfam]
                c=[0.0 if int(ans_all[i])==base_ans.get(f'{qs[i]["family"]}#{qfam}#{qs[i]["frame"]}',-1) else 1.0 for i in s2]
                rnd_cells[g]['cells'][qfam]=float(np.mean(c)) if c else None
        else:
            surf[kind][f'{int(dose)}|{WIN_TAGS[WINS.index(win)]}']=val
    gated=[qfam for qfam in QFAMS if agree.get(qfam,0.0)>=th['base_gate']]
    lowprior=[qfam for qfam in QFAMS if qfam not in gated]
    nf=max([v for rc in rnd_cells.values() for v in rc['cells'].values() if v is not None] or [0.0])
    steer_thresh=max(th['steer'],th['noise_mult']*nf)
    selection={}
    for knd in QFAMS:
        if knd not in gated:
            selection[knd]=dict(steerable=False,excluded='LOW-PRIOR',base_agree=agree.get(knd))
            continue
        arms=surf.get(knd,{})
        if not arms:
            selection[knd]=dict(steerable=False,excluded='no arms in run')
            continue
        # 机械选择规则：argmax flip；并列取 k 小、窗早（键序= dose 升序 + 窗序，dict 保序取首个最大）
        best_key=None;best_val=-1.0
        for key,val in arms.items():
            if val>best_val+1e-12:
                best_key,best_val=key,val
        d_,w_=best_key.split('|')
        selection[knd]=dict(steerable=bool(best_val>steer_thresh),best_dose=int(d_),best_win=w_,
            best_flip=round(best_val,4),win_layers=WINS[WIN_TAGS.index(w_)])
    steerable=[knd for knd in QFAMS if selection.get(knd,{}).get('steerable')]
    wiring=tech.get('wiring',{})
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and all(wiring.get(g,{}).get('proj_win_max',0)>0 for g in GROUPS[1:] if g in wiring))
    label='DOSEWIN@4fam'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif 'color' not in gated:
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（color base 一致率 {agree["color"]:.3f} < {th["base_gate"]}，R-MET-55）',
            next_step='color 题面未取回先验：禁同子空间直接再开')
    elif len(gated)<2:
        verdict=dict(verdict=f'LOW-PRIOR-GLOBAL（门内族 {gated}，D16）',next_step='先验表或模板需修订后另立新预注册')
    elif not steerable:
        verdict=dict(verdict=f'DOSE-CEILING（无门内族可改写；门 {steer_thresh:.3f}，D16）× {label}',
            next_step='方向级残差加法在 k≤64×4 窗内不可控：换干预算子（归一化注入/MLP 级/键级），禁同参数域加剂量重跑')
    else:
        det=', '.join(f'{knd}@k{selection[knd]["best_dose"]}-{selection[knd]["best_win"]}({selection[knd]["best_flip"]:.3f})' for knd in steerable)
        verdict=dict(verdict=f'STEERABLE-MAPPED（{det}；门 {steer_thresh:.3f}，E2 线索 E+1）× {label}',
            next_step='I2b 按机械选择规则冻结有效臂参数，执行有效剂量 4×4 迁移矩阵')
    if lowprior and not verdict['verdict'].startswith(('TECH-FAIL','NULL-BASELINE')):
        verdict['verdict']=verdict['verdict']+f' [LOW-PRIOR 剔除: {lowprior}]'
    beh={}
    for g in sorted(set(groups)):
        sel=np.where(G==g)[0]
        beh[g]=dict(rows=len(sel),agree_exp=round(float((ans_all[sel]==exp[sel]).mean()),4) if len(sel) else None)
    proj_curve={g:[round(float(PR[G==g][:,b,ix].mean()),4) for b in range(LAYERS)]
        for g in sorted(set(groups))
        for ix in [KIND_IX[parse_arm(g)[0] if parse_arm(g)[0] else 'color']]}
    # 稀释检验：被动稀释（RMSNorm 尺度洗涤）预测注入分量按范数比同步衰减；
    # 主动去除预测投影衰减远快于范数比衰减。判据读 L16 相对退窗层的保留率。
    dilution_test={}
    if 'norms' in raw:
        NM=raw['norms'].astype(np.float32)[order]
        ia={}
        for i,q in enumerate(qs):
            if q['group']=='base':
                ia[f'{q["family"]}#{q["qfam"]}#{q["frame"]}']=i
        for g in sorted(set(groups)-{'base'}):
            kind,dose,win=parse_arm(g)
            if kind=='rnd':
                continue
            sel=[i for i in range(len(qs)) if G[i]==g]
            pairs=[(ia[f'{qs[i]["family"]}#{qs[i]["qfam"]}#{qs[i]["frame"]}'],i)
                for i in sel if f'{qs[i]["family"]}#{qs[i]["qfam"]}#{qs[i]["frame"]}' in ia]
            if not pairs:
                continue
            col=KIND_IX[kind]
            w_end=max(win)
            d_exit=float((PR[[b for b,_ in pairs],w_end,col]-PR[[a for a,_ in pairs],w_end,col]).mean())
            d_16=float((PR[[b for b,_ in pairs],16,col]-PR[[a for a,_ in pairs],16,col]).mean())
            nr_exit=float((NM[[b for b,_ in pairs],w_end]/NM[[a for a,_ in pairs],w_end]).mean())
            nr_16=float((NM[[b for b,_ in pairs],16]/NM[[a for a,_ in pairs],16]).mean())
            ret_proj=d_16/d_exit if abs(d_exit)>1e-6 else float('nan')
            ret_norm=nr_16/nr_exit if nr_exit>1e-6 else float('nan')
            mode='indeterminate'
            if ret_proj==ret_proj and ret_norm==ret_norm and ret_norm>0:
                ratio=ret_proj/ret_norm
                mode='dilution' if ratio>=0.8 else ('active-removal' if ratio<0.5 else 'mixed')
            dilution_test[g]=dict(ret_proj=round(ret_proj,4) if ret_proj==ret_proj else None,
                ret_norm=round(ret_norm,4) if ret_norm==ret_norm else None,mode=mode)
    conclusion=dict(schema='unaided-colour-i2a-q4-dosewin.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},
        technical_passed=tech_ok,
        base_agree=J(agree),low_prior=J(lowprior),noise_floor=J(nf),steer_threshold=J(steer_thresh),
        surf=J(surf),rnd_cells=J(rnd_cells),selection=J(selection),steerable=J(steerable),
        proj_curves=J(proj_curve),dilution_test=J(dilution_test),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-37 wiring assertions on each arm own window; R-MTH-41 family#qfam#frame pairing; R-MET-55 per-family baseline hard gate (C7 anchor on colour rows); mechanical selection rule frozen for I2b; thresholds frozen in COLOUR_I2A_Q4_DOSEWIN_PREREG_v1.')
    prof=['# I2a 剂量-窗位标定（Qwen3-4B，80 物 × 4 族 × 3 剂量 × 4 窗）响应面','',
        'base 一致率: '+' | '.join(f'{qfam}={agree.get(qfam,float("nan")):.3f}' for qfam in QFAMS),
        f'噪声底 nf={nf:.3f} | 可改写门 {steer_thresh:.3f}',
        '响应面 flip（行=族×剂量，列=w0 L0-3 / w1 L6-12 / w2 L16-22 / w3 L26-30）:']
    for knd in QFAMS:
        for d_ in DOSES:
            cells=[surf.get(knd,{}).get(f'{int(d_)}|{w}','-') for w in WIN_TAGS]
            prof.append(' | '.join([f'{knd} k{int(d_)}']+[f'{c:.3f}' if isinstance(c,float) else c for c in cells]))
    prof+=['rnd 噪声底: '+json.dumps({g:rc['cells'] for g,rc in rnd_cells.items()},ensure_ascii=False)]
    prof+=['',f'可改写族: {steerable}','选择规则结果: '+json.dumps(selection,ensure_ascii=False),
        '',f"判决：{verdict['verdict']}",'']
    (out/'i2a-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            key=f'{q["family"]}#{q["qfam"]}#{q["frame"]}'
            b=base_ans.get(key)
            stream.write(json.dumps(dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),
                frame=int(q['frame']),qfam=str(q['qfam']),expected=int(q['expected']),answer=int(ans_all[i2]),
                base_answer=b if b is not None else None,
                flipped=bool(b is not None and q['group']!='base' and int(ans_all[i2])!=b)),
                ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


def selftest():
    spec=dict(provisional_spec())
    n_obj=16
    fams=[f'fam{i}' for i in range(n_obj)]
    n_cell=32  # 每标定臂行数（16 物×2 帧）
    arms=('cal-color-k4-w0','cal-color-k16-w2','cal-edible-k4-w0','cal-edible-k16-w1',
          'cal-size-k16-w2','cal-weight-k64-w3','cal-rnd-k64-w0','cal-rnd-k64-w1')
    def make():
        rows=[]
        for g in ('base',)+arms:
            qfams_=QFAMS if g in ('base',) or '-rnd-' in g else (parse_arm(g)[0],)
            objs_=fams if '-rnd-' not in g else fams[:8]
            frames=(0,1) if '-rnd-' not in g else (0,)
            for f in objs_:
                for qf in qfams_:
                    exp=(fams.index(f)%K) if qf=='color' else {'edible':11,'size':13,'weight':15}[qf]
                    anti=(exp+5)%K if qf=='color' else {11:12,12:11,13:14,14:13,15:16,16:15}[exp]
                    for frame in frames:
                        rows.append(dict(case_id=f'{g}-{f}-{qf}-{frame}',group=g,id=len(rows),family=f,frame=frame,
                            qfam=qf,prompt='x',input_ids=list(range(10)),noun_span=[2],
                            expected=exp,anti=anti,inj_scale=1.0,dose=0.0,win_id=-1,base_winner='',wrong=''))
        return rows
    base_wrong=2
    flips={'mapped':{'cal-color-k4-w0':1,'cal-color-k16-w2':10,'cal-edible-k4-w0':1,'cal-edible-k16-w1':8,
                     'cal-size-k16-w2':0,'cal-weight-k64-w3':0,'cal-rnd-k64-w0':0,'cal-rnd-k64-w1':0},
           'ceiling':{a:0 for a in arms},
           'techfail':{a:0 for a in arms},
           'lowprior':{'cal-color-k4-w0':1,'cal-color-k16-w2':10,'cal-edible-k4-w0':1,'cal-edible-k16-w1':8,
                       'cal-size-k16-w2':0,'cal-weight-k64-w3':0,'cal-rnd-k64-w0':0,'cal-rnd-k64-w1':0}}
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make()
        rng=np.random.default_rng(7)
        S=np.zeros((len(qs2),NP),np.float32);M=np.zeros((len(qs2),NP),bool)
        proj=np.zeros((len(qs2),LAYERS,5),np.float32)
        cnt={};base_ans={}
        for i,q in enumerate(qs2):
            qf=q['qfam'];exp=q['expected'];anti=q['anti']
            if qf=='color':
                M[i,:K]=True;S[i,:K]=3.+rng.normal(0,.01,K);S[i,exp]=4.5
            else:
                pa,pb=BIN_POLES[qf];M[i,pa]=True;M[i,pb]=True;S[i,pa]=4.5;S[i,pb]=3.
            if q['group']=='base':
                cnt[(qf,)]=cnt.get((qf,),0)+1
                nwrong=18 if (scen=='lowprior' and qf=='size') else base_wrong
                if cnt[(qf,)]>32-nwrong:  # 尾部 nwrong 行答错
                    if qf=='color': S[i,:K]=3.;S[i,anti]=4.5
                    else:
                        pa,pb=BIN_POLES[qf];S[i,pa]=3.;S[i,pb]=4.5
                base_ans[f'{q["family"]}#{qf}#{q["frame"]}']=int(answer_of(S[i],qf))
        for g,kk in flips[scen].items():
            c2=0
            for i,q in enumerate(qs2):
                if q['group']!=g: continue
                qf=q['qfam'];key=f'{q["family"]}#{qf}#{q["frame"]}'
                c2+=1
                if c2<=kk:
                    if qf=='color': S[i,:K]=3.;S[i,q['anti']]=4.5
                    else:
                        pa,pb=BIN_POLES[qf];S[i,pa]=3.;S[i,pb]=4.5
            proj[[i for i,q in enumerate(qs2) if q['group']==g],:,:]=0.3
        norms=np.full((len(qs2),LAYERS),8.,np.float32)
        norms[[i for i,q in enumerate(qs2) if q['group']=='base'],:]=10.
        okw=0. if scen=='techfail' else 1.
        wiring={}
        for g in arms:
            zero=(scen=='techfail' and g=='cal-color-k16-w2')
            wiring[g]=dict(proj_win_max=0. if zero else okw,proj_pre_max=0.)
        tech=dict(layout=[BATCH,WIDTH],smoke=False,groups=len(arms)+1,rows=len(qs2),seconds=1.,
            roundtrip_exact=0 if scen=='techfail' else len(qs2),roundtrip_total=len(qs2),
            repeat_equal=scen!='techfail',repeat_max_abs=0.,sham_max_kl=0.,wiring=wiring,
            overlap=dict(labels=list(QFAMS),matrix=[[1,.02,.03,.01],[.02,1,.05,.02],[.03,.05,1,.04],[.01,.02,.04,1]]),
            cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',S=S,M=M,proj=proj,norms=norms,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={s2:run(s2) for s2 in ('mapped','ceiling','lowprior','techfail')}
    assert got['mapped'].startswith('STEERABLE-MAPPED'),got
    assert got['ceiling'].startswith('DOSE-CEILING'),got
    assert got['lowprior'].startswith('STEERABLE-MAPPED') and 'LOW-PRIOR' in got['lowprior'],got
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
        save(work/'conclusion.json',conclusion);keep('i2a-profile.md','derived')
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
    i1.readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','i2a-profile.md','scan-raw.npz','case_results.jsonl'):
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
    groups=list(GROUPS)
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
            spec['pole_ids']={int(k):int(v) for k,v in spec['pole_ids'].items()}  # R-MET-57：formal spec 来自 protocol JSON，键字符串化必须在此统一
            dirs_ctx=build_dirs2(model,spec,objs,color_priors)
            dirs_ctx['choices']=spec['choices']
            dirs_ctx['pole_ids']=spec['pole_ids']
            got={}
            for gi,g in enumerate(groups):
                kind,dose,win=parse_arm(g)
                outs=run_group2(model,gr[g],dirs_ctx,kind,dose,win,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
            wiring={}
            if 'base' in got:
                qof={q['case_id']:q for q in qs}
                ia={qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']):i
                    for i,c in enumerate(got['base']['case_ids'])}
                for g in GROUPS[1:]:
                    if g not in got: continue
                    kind,dose,win=parse_arm(g);col=KIND_IX[kind]
                    keys=[qof[c]['family']+'#'+qof[c]['qfam']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
                    pairs=[(ia[k],i) for i,k in enumerate(keys) if k in ia]
                    pa=got['base']['proj'][:, :, col][[a for a,_ in pairs]]
                    pb=got[g]['proj'][:, :, col][[b for _,b in pairs]]
                    dl=np.abs(pa-pb).max(axis=0)
                    wiring[g]=dict(proj_win_max=float(dl[list(win)].max()),
                        proj_pre_max=float(dl[:win[0]].max()) if win[0]>0 else 0.0)
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,wiring=J(wiring),
                overlap=J(dict(labels=list(QFAMS),matrix=dirs_ctx['cos']['matrix'],color_cross=dirs_ctx['cos_color_cross'])),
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
    checked_dir(SMOKE,256*2**20,operation='I2a 剂量-窗位标定技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    report_=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report_.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','i2a-profile.md','rehearsal.json'):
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
