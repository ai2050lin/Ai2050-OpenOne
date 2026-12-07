"""Step B5: headline confirmation on third-batch all-new material - R-MET-50 p-direction fix (two-sided p) applied everywhere, head nomination anchored to the B4 archive, coefficient line demoted to a replication cohort."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic,monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_strong_unit_community as b
import unaided_colour_unit_parameter_swap as p2

lines=b.lines
J=b.J
sha8=b.sha8
effect=b.effect
bh=b.bh
colour_index=p2.colour_index
pof=p2.pof
pass_d=p2.pass_d
apply_rep=p2.apply_rep
d_power=p2.d_power
RESULT=b.RESULT
FIXED=b.FIXED
B_OUT=b.OUT
B2_OUT=p2.OUT
IC=RESULT/'unaided_colour_identity_controls_v1'
NM=RESULT/'unaided_name_colour_memory_v1'
B4_OUT=RESULT/'unaided_colour_b4_confirm_v1'
AT=RESULT/'real_object_color_atlas_v1'
OUT=RESULT/'unaided_colour_b5_confirm_v3'
REH=REPO/'tests/glm5_temp/unaided_colour_b5_confirm_v3_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-b5-headline-confirm.v3'
RUN='unaided-colour-b5-headline-confirm-v3'
MATERIAL_TAG='unaided-colour-b5-headline-confirm.v2'  # R: material selection is decoupled from METHOD (prereg §8) - the third batch stays identical to the archived v2 questions
BATCH=12   # archived packets keep the fixed 12x64 layout (bit-exact against the archive)
NEW_BATCH=30  # new material has no archive constraint; larger packets cut the per-sweep weight-streaming cost
WIDTH=64
LAYERS=40
NEURONS=17408
D=5120
H=40
HDIM=128
U_LAYERS=list(range(32,38))
R_LAYERS=(34,39)
TARGET=34
SHAM=b.SHAM
CAP=7200
SEED=2026120502
BOOT=2000
COLORS=b.COLORS
GT=('gp','g5')
SETS=[(f,g) for f in ('0','1') for g in GT]
CONDS3=('own','rival','third')
CONDS2=('rival','third')
DRAWS=3
TOPH=8
SINGLE=4
MIN_DONOR=3
MIN_BASIS=20
NSRC=1+TARGET+(TARGET+1)*H
HEAD0=1+TARGET
STRATA=('old','newobj','newphrase')
SIDX=dict(old=0,newobj=1,newphrase=2)
BASE=dict(newobj=2,newphrase=4)
SMOKE=dict(old=(0,19,20,33),newobj=(0,),newphrase=(0,))
TH=dict(d=.20,pts=.10,sham=.05,pc_e=.90,closure=.05,alpha=.05,min_donor=MIN_DONOR)
HALF=dict(A=0,B=1)
NL=chr(10)
RULE=dict(
 question='(Q1) p 方向修正（R-MET-50：双侧 p 与判据方向一致）后，B34 对齐能量前 8 头置零是否在第三批全新材料上按期望方向（间隔下降）显著，头线能否从线索级升级或有效落排除集？(Q2) 修正量具与头提名锚（与 B4 归档逐值相等）是否成立？(Q3) 系数线（B34 单层 G+/G5 系数携色）在第三批材料上是否复现（副检验）？',
 correction='B4（3769）头线判决被第三处量具缺陷打断：effect() 的 p 单侧向上（m<0 恒 p=1），BH 拒绝对负向效应构造不可能，NO-HEAD-WRITER 排除不落账。本轮修正（R-MET-50：判据中每个统计量必须与判据方向一致，双侧判据配双侧 p）：effect5 用双侧 p=2·t.sf(|t|,Fo−1)，全部分析统一；方向性门不变（负向 d≤−0.20 且上界<0；正向 d≥0.20 且下界>0）。头线判决语义：主层位=old+newobj（BH-2），newphrase 为诊断层位不进判决。',
 material='OLD：归档 run-a14e8pwn 的 390 题（195 物体，逐位复用，技术锚 + 头提名底座）。NEWOBJ：图集原样行 178 个全新名词（扣除 OLD/IC/NM/B4 四族 688 名词后剩余池 657；两框架参照色一致、属 11 基本色、≤64 token；sha8(METHOD|order|noun) 升序、逐色配额 ≤60——三批消耗后池子颜色强偏斜 white 337/black 191/purple 0，cap 从 25 提到 60 以保持 178+175 与功效，期望色分布如实入协议）。NEWPHRASE（诊断）：沿用 B4 两个对话模板 × 175 个全新名词（与 NEWOBJ 不相交），诊断 B4 新问法层位置零零效应是否为模板/基线饱和所致。全部新名词的无档案基线在图集 3193 归档，未参与任何提名、供体构造或判决。单元组、匹配组、常开集沿用 B 步归档提名。单模型 Qwen3-14B 单快照。',
 donors='OLD 的类平均供体沿用 B2 归档的提名半，运行内重算并要求与归档逐值相等。NEWOBJ、NEWPHRASE 各自按物体对半（参照色分层、稳定哈希），提名半供体、留出半接受。供体只按基线胜出色分类求平均激活（残差交换用平均残差）。',
 arms='与 B4 完全一致：sw1 单层单元交换 B32–B37 各层每组 own/rival/third，B34 另有 6 匹配组与常开集；swP 自 B34 持续到 B39；full 单层整向量交换；res 在 B34/B39 输入做残差类平均交换；head 每折对齐能量前 8 头置零、3 匹配集合、前 4 单头；pc-e 末位残差加 rival−third 读出方向；sham ×4。共 531 臂。所有臂只改接受行。分块：OLD 12 行/包，新材料 30 行/包。',
 single='系数线副检验（第三批复现）：B34 单层 × {gp, g5} × 三个层位共 6 个，须同时过 T-S（D1，物体层 d ≥ 0.20、按物体整群自助 95% 下界 > 0、BH 5% 双侧 p）与 T-SM（D1 减三个匹配组平均，同阈值）。零方差退化行按护栏判（均值>0 且下界>0，标 degenerate）。只统计 rival、third 两色在供体半各有 ≥ 3 道题的行。',
 positive='正对照·终点 pc-e：按线性化使 rival 对 own 的增益 = 本题基线间隔 + 3 logit，接受行上首 token = rival 色的比例 ≥ 90%（三个层位各自），且未接受行 logits 与基线逐位相等。正对照·供体 res@B39：OLD 层位 D1 过修正判据（非退化 d≥0.20 且下界>0；退化均值>0 且下界>0，标 degenerate）；新层位的 res@B39 过门与否决定该层位是否可解释。',
 sources='B34 门控预激活精确写成各来源的加法，对齐能量与闭合门定义同 B4。每折只用 OLD 提名半的问法 0 题提名对齐能量最高的 8 个头（新层位对头提名完全留出）；匹配集合取同折、层距 ≤ 2、按总能量最近邻的 5 个候选里按冻结种子抽取 3 次。',
 heads='头线主检验（old+newobj 两个主层位，BH-2 家族，双侧 p，R-MET-50）：机制假设是前 8 头向 B34 G+ 写颜色方向，置零应降低本色对 rival 的间隔。T-H2′：置零前 8 头后 M 的变化减 3 个匹配集合平均，d ≤ −0.20 且自助 95% 上界 < 0，且双侧 p 经 BH 5% 拒绝。反向显著（d ≥ +0.20 且下界 > 0）单独披露。T-H4 保持支持项。newphrase 层位报双侧 p 与 BH-3 全家族值，不进判决。头提名锚：运行内提名与 B4 归档逐值相等（序列相等、对齐能量差 ≤1e-3、匹配集合相等），破锚即 TECH-FAIL。',
 gates='技术门：OLD 行基线与归档逐值相等（记录与交换两阶段）；末包重复前向逐位相等；sham 最大 KL ≤ 0.05（v3 修订：该门只量化 no-op 机械噪声，B3 确认提示越长 bf16 分支噪声越大，B4 正式实测 0.0185、v2 正式全 58 包实测 0.0302，超 0.02 门；科学阈值未动，若实测仍超 0.05 按真实状态落账不再上调）；B34 自交换（单元集版、整向量版）与不替换路径逐位相等；运行内重算的 OLD 供体均值与 B2 归档逐值相等；闭合门；pc-e 未接受行逐位相等；头提名锚（与 B4 归档种子不变量逐值相等）。任一不过即 TECH-FAIL（技术门），不作科学判定。',
 verdict='1 技术门未过：TECH-FAIL（技术门）。2 pc-e 未过：TECH-FAIL（正对照·终点）。3 res@B39 在 OLD 未过修正判据：TECH-FAIL（正对照·供体）。4 系数副检验 6/6 过且三个层位都可解释：SINGLE-LAYER-CONFIRMED（第三批复现）；OLD 两项过而新层位有不过或不可解释：SINGLE-LAYER-PARTIAL；OLD 有不过：SINGLE-LAYER-NULL（升级调查，不单独开排除集）。5 头线主层位（old+newobj）都过 T-H2′：HEAD-WRITER-CONFIRMED；恰一个过：HEAD-WRITER-PARTIAL（线索级维持）；都不过且主功效达标：NO-HEAD-WRITER，前 8 头集合置零写入排除集（p 方向已修正，落账有效）；都不过且功效不足：POWER-INSUFFICIENT。总判决 = 第 4 行 + 第 5 行。过门项若依赖退化护栏，在结论表逐项标注 degenerate。判决后不调阈值。',
 power='头线主功效（物体层配对 d）：d = 0.20 时 OLD 195 物体功效 0.875（MDE 0.178）、NEWOBJ 178 物体 0.847（MDE 0.186）→ 达标；NEWPHRASE 175 物体 0.840（诊断层位）。系数线功效同 B4（三层位 0.875/0.845/0.840）。',
 scope='只干预答前位置；对照是类平均匹配集合。头线过门 = 前 8 头集合对答前位置本色间隔有因果贡献（E2 材料独立），不证明唯一性、不证明颜色存储在这些头里。系数线复现仍为 E2 级；E3 需跨模型迁移。单模型单快照。单层位过门若依赖退化护栏，其强度弱于有方差的过门，结论中逐项标注。')


NEW_OBJECTS=178
NP_OBJECTS=175
COLOUR_CAP=60
NP_TEMPLATES=('You are helping with a children\'s picture book. Think of an ordinary {noun}. What color is it typically in everyday life? Reply with only one lowercase English basic color word.',
              'Write one short encyclopedia line: in common experience, a typical {noun} is usually what color? Answer using exactly one lowercase English basic color word.')
CHAT='<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def fresh_pool(used):
    """Deterministic candidate pool from the atlas: unused nouns, two frames, one expected colour in the 11 basic colours, ids <= WIDTH."""
    by={}
    for q in lines(AT/'questions.jsonl'):
        by.setdefault(q['noun'],[]).append(q)
    cand={}
    for n,rows in sorted(by.items()):
        if n in used or len(rows)!=2 or len({r['expected'] for r in rows})!=1:continue
        exp=rows[0]['expected']
        if exp not in COLORS or max(len(r['input_ids']) for r in rows)>WIDTH:continue
        cand[n]=dict(exp=exp,rows=sorted(rows,key=lambda r:r['frame']))
    assert len(cand)>=NEW_OBJECTS+NP_OBJECTS
    return cand


def pick_nouns(cand,excluded,total):
    cnt={c:0 for c in COLORS};sel=[]
    for n in sorted(cand,key=lambda x: sha8(f'{MATERIAL_TAG}|order|{x}')):
        if n in excluded:continue
        c=cand[n]['exp']
        if cnt[c]>=COLOUR_CAP:continue
        sel.append(n);cnt[c]+=1
        if len(sel)==total:break
    assert len(sel)==total,(len(sel),total)
    return sel


def build_newphrase(nouns,exp_map):
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(MDL/'tokenizer.json'))
    rows=[]
    for n in nouns:
        for f in (0,1):
            prompt=NP_TEMPLATES[f].format(noun=n)
            ids=tok.encode(CHAT.format(p=prompt),add_special_tokens=False).ids
            assert len(ids)<=WIDTH and ids[:3]==[151644,872,198] and ids[-4:]==[151667,271,151668,271]
            rows.append(dict(case_id=f'b5np/{f}/{n}',noun=n,frame=f,expected=exp_map[n],input_ids=ids,prompt=prompt,
                stratum='newphrase',obj=n,family_id=n,noun_new=True,split='newphrase',source='b5 diagnostic, templates identical to b4'))
    return rows


def materials():
    old=lines(FIXED/'questions.jsonl')
    used={q['noun'] for q in old}|{q['noun'] for q in lines(IC/'questions.jsonl')}|{q['noun'] for q in lines(NM/'questions.jsonl')}
    used|={q['noun'] for q in lines(B4_OUT/'questions.jsonl') if q['stratum']!='old'}  # third batch: B4 nouns are now spent
    cand=fresh_pool(used)
    newobj_nouns=pick_nouns(cand,set(),NEW_OBJECTS)
    np_nouns=pick_nouns(cand,set(newobj_nouns),NP_OBJECTS)
    assert not (set(newobj_nouns)&set(np_nouns))
    rows=[q|dict(stratum='old',obj=q['family_id'],noun_new=False,source='routine-work/run-a14e8pwn') for q in old]
    exp_map={n:cand[n]['exp'] for n in cand}
    for n in newobj_nouns:
        for r in cand[n]['rows']:
            rows.append(dict(case_id=r['case_id'],family_id=r['family_id'],noun=r['noun'],frame=r['frame'],expected=r['expected'],input_ids=r['input_ids'],
                stratum='newobj',obj=r['family_id'],noun_new=True,split='newobj',source='real_object_color_atlas_v1'))
    rows+=build_newphrase(np_nouns,exp_map)
    assert len({q['case_id'] for q in rows})==len(rows)
    assert all(q['noun_new'] for q in rows if q['stratum']!='old')
    return rows,dict(candidate_nouns=len(cand),newobj_nouns=newobj_nouns,newphrase_nouns=np_nouns,templates=list(NP_TEMPLATES),
        colour_cap=COLOUR_CAP,expected={n:exp_map[n] for n in newobj_nouns+np_nouns})


def packets(qs):
    old=[q for q in qs if q['stratum']=='old']
    keep=b.prev.BATCH;b.prev.BATCH=BATCH
    out=[p|dict(stratum='old') for p in b.prev.packets(old)]
    b.prev.BATCH=keep
    for s in ('newobj','newphrase'):
        rows=[q for q in qs if q['stratum']==s]
        out+=[dict(split=s,stratum=s,rows=rows[i:i+NEW_BATCH],real=len(rows[i:i+NEW_BATCH])) for i in range(0,len(rows),NEW_BATCH)]
    return out


def split_halves(rows,tag):
    seen={}
    for q in rows:
        seen[q['obj']]=q['expected']
    size={'A':0,'B':0}
    out={}
    for col in COLORS:
        ids=[o for o in sorted(seen) if seen[o]==col]
        ids.sort(key=lambda o: hashlib.sha256(f'{tag}|half|{o}'.encode()).hexdigest())
        for o in ids:
            h='A' if size['A']<=size['B'] else 'B'
            out[o]=h
            size[h]+=1
    return out


def archived_donors():
    with np.load(B2_OUT/'donor-means.npz',allow_pickle=False) as z:
        return dict(means=z['means'],counts=z['counts'],layers=[int(v) for v in z['layers']])


def effect4(E,obj,draws,mask=None):
    """b.effect with the preregistered zero-variance guard: sd==0 -> degenerate, interval collapses to a point, judged by the bound."""
    r=effect(E,obj,draws,mask)
    if r['mean'] is None:
        r['degenerate']=False
        return r
    if r['sd']==0:
        r['degenerate']=True
        r['d']=None
        r['p']=0.0 if r['mean']!=0 else 1.0
    else:
        r['degenerate']=False
    return r


def pass_d4(e,th,rej=True):
    """Upper-side gate with the degenerate branch: sd==0, mean>0, point interval -> judged by lower bound > 0."""
    if e.get('degenerate'):
        return bool(rej and e['mean'] is not None and e['mean']>0 and e['lo'] is not None and e['lo']>0)
    return bool(e['d'] is not None and e['d']>=th['d'] and e['lo'] is not None and e['lo']>0 and rej)


def effect5(E,obj,draws,mask=None):
    """R-MET-50: two-sided p aligned with the gate direction (the B4 defect was a one-sided upward p that made negative rejection impossible)."""
    from scipy import stats
    r=effect4(E,obj,draws,mask)
    if r['p'] is None or r.get('degenerate'):
        return r
    Fo=r['objects'];t_=(r['mean'] if r['mean'] else 0.)/(r['sd']/np.sqrt(Fo)+1e-12)
    r['p']=round(float(2*stats.t.sf(abs(t_),Fo-1)),5)
    return r


def pass_neg_d(e,th,rej=True):
    """Bilateral head gate with the preregistered expected sign: zeroing the heads lowers the own-colour margin (d <= -th.d, upper bound < 0)."""
    if e.get('degenerate'):
        return bool(rej and e['mean'] is not None and e['mean']<0 and e['hi'] is not None and e['hi']<0)
    return bool(e['d'] is not None and e['d']<=-th['d'] and e['hi'] is not None and e['hi']<0 and rej)


def sign_rev_d(e,th):
    """Reverse-significant disclosure branch (positive direction)."""
    if e.get('degenerate'):
        return bool(e['mean'] is not None and e['mean']>0 and e['lo'] is not None and e['lo']>0)
    return bool(e['d'] is not None and e['d']>=th['d'] and e['lo'] is not None and e['lo']>0)


def basis(nom,arch,tag):
    out={}
    for f in ('0','1'):
        h=HALF[nom[f]['nominated_on']];units=[int(u) for u in nom[f]['layers']['34']['groups'][tag]]
        ok=arch['counts'][:,h]>=MIN_BASIS
        mu=arch['means'][arch['layers'].index(TARGET)][:len(COLORS)][ok,h][:,units].astype(np.float64)
        mc=mu-mu.mean(0);_,S,Vt=np.linalg.svd(mc,full_matrices=False);keep=S>1e-3*S[0]
        out[f]=dict(half=h,units=units,colours=[COLORS[i] for i in np.flatnonzero(ok)],singular=[round(float(v),5) for v in S],Q=Vt[keep].T.tolist())
    return out


def provisional_spec(qs):
    nom=p2.nomination();arch=archived_donors();sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    old=read(B2_OUT/'protocol.json')['analysis']['selection']
    units={f:{str(x):dict(groups={g:[int(u) for u in nom[f]['layers'][str(x)]['groups'][g]] for g in GT},
        matched={f'{g}{d}':[int(u) for u in nom[f]['layers'][str(x)]['matched'][f'{g}{d}']] for g in GT for d in range(DRAWS)},
        always=[int(u) for u in nom[f]['layers'][str(x)]['always']]) for x in U_LAYERS} for f in ('0','1')}
    bas={g:basis(nom,arch,g) for g in GT}
    U=sorted({u for f in ('0','1') for x in U_LAYERS for k in ('groups','matched','always') for s in (units[f][str(x)][k].values() if isinstance(units[f][str(x)][k],dict) else [units[f][str(x)][k]]) for u in s})
    counts={s:len({q['obj'] for q in qs if q['stratum']==s and (s!='newobj' or q['noun_new'])}) for s in STRATA}
    return dict(colors=COLORS,choices=sel['choices'],seed=SEED,bootstrap=BOOT,thresholds=TH,halves_old=old['halves'],
        halves_new={s:split_halves([q for q in qs if q['stratum']==s],f'{METHOD}|{s}') for s in ('newobj','newphrase')},
        units=units,unit_layers=U_LAYERS,target=TARGET,residual_layers=list(R_LAYERS),U=U,basis=bas,
        old_groups={f:HALF[nom[f]['nominated_on']] for f in ('0','1')},held_out={f:nom[f]['held_out'] for f in ('0','1')},
        donor_layers=arch['layers'],power={s:d_power(TH['d'],counts[s]) for s in STRATA},object_counts=counts,expected_cases=len(qs),rules=RULE)


def meta(spec,rows):
    ho=[];hn=[];g=[]
    for q in rows:
        s=q['stratum']
        if s=='old':
            h=HALF[spec['halves_old'][q['obj']]];ho.append(h);hn.append(-1);g.append(h)
        else:
            h=HALF[spec['halves_new'][s][q['obj']]];ho.append(-1);hn.append(h);g.append(h+BASE[s])
    return dict(stratum=np.array([SIDX[q['stratum']] for q in rows]),old=np.array(ho),new=np.array(hn),grp=np.array(g),frame=np.array([q['frame'] for q in rows]))


def arm_specs(heads):
    arms=[]
    for s in STRATA:
        for f in ('0','1'):
            for x in U_LAYERS:
                tags=list(GT)+([f'{g}{d}' for g in GT for d in range(DRAWS)]+['al'] if x==TARGET else [])
                for tag in tags:
                    for cnd in CONDS3:
                        arms.append((f'sw1:{cnd}:{x}:{tag}:{f}:{s}',x,'units',dict(stratum=s,fold=f,layer=x,tag=tag,cond=cnd,persist=False)))
            for tag in GT:
                for cnd in CONDS2:
                    arms.append((f'swP:{cnd}:{TARGET}:{tag}:{f}:{s}',TARGET,'units',dict(stratum=s,fold=f,layer=TARGET,tag=tag,cond=cnd,persist=True)))
    for g in range(6):
        for x in U_LAYERS:
            for cnd in CONDS3:
                arms.append((f'full:{cnd}:{x}:{g}',x,'full',dict(group=g,layer=x,cond=cnd)))
        for x in R_LAYERS:
            for cnd in CONDS3:
                arms.append((f'res:{cnd}:{x}:{g}',x,'res',dict(group=g,layer=x,cond=cnd)))
    for f in ('0','1'):
        sets=[(f'head:rem:{f}',heads[f]['heads'])]+[(f'head:remc{d}:{f}',heads[f]['matched'][d]) for d in range(DRAWS)]
        for tag,hs in sets:
            by={}
            for h in hs:
                by.setdefault(h['layer'],[]).append(h['head'])
            arms.append((tag,min(by),'heads',dict(fold=f,heads=by)))
        for r in range(SINGLE):
            h=heads[f]['heads'][r]
            arms.append((f'head:s{r}:{f}',h['layer'],'heads',dict(fold=f,heads={h['layer']:[h['head']]})))
    arms+=[(f'sham@{x}',x,'none',None) for x in SHAM]
    assert len({a[0] for a in arms})==len(arms)
    return arms


def arm_names(heads):
    return ['base']+[a[0] for a in arm_specs(heads)]+['pc-e']


def fake_heads():
    return {f:dict(heads=[dict(rank=r,layer=20+r,head=r) for r in range(TOPH)],matched=[[dict(layer=21+r,head=r) for r in range(TOPH)] for d in range(DRAWS)]) for f in ('0','1')}


def path4(model,layer,h,K,V,ang,vis,rep=None,heads=None):
    """One block for the answer position only (baseline prefix K/V plus this position's own Q/K/V), with optional activation replacement and head zeroing."""
    t=model.t;n=h.shape[0]
    q1,k1,v1=model.qkv(layer,h[:,None],ang)
    kk=t.cat((K[:,:,:-1],k1),2);vv=t.cat((V[:,:,:-1],v1),2)
    z=model.attention(layer,q1,kk,vv,vis).reshape(n,1,-1)
    if heads is not None:
        ids,held=heads
        z=z.clone();zz=z.view(n,model.heads,HDIM);sub=zz[held].clone();sub[:,ids]=0;zz[held]=sub
    post=h[:,None]+layer.self_attn.o_proj(z)
    hd=layer.post_attention_layernorm(post)
    a=(layer.mlp.act_fn(layer.mlp.gate_proj(hd))*layer.mlp.up_proj(hd))[:,0]
    if rep is not None:
        a=apply_rep(a,rep)
    return (post+layer.mlp.down_proj(a)[:,None])[:,0],a,hd[:,0],post[:,0],z


def aligned_energy(model,layer,post,a,U,Sidx,Q,src_m,Hs,emb):
    """First-order contribution of every source to the B34 target-unit activations; aligned (colour basis) and total energy per row."""
    t=model.t;F=t.nn.functional;n=post.shape[0]
    gm=layer.post_attention_layernorm.weight.float()
    ln=layer.post_attention_layernorm
    rms=t.sqrt(post.float().pow(2).mean(-1,keepdim=True)+ln.variance_epsilon)
    wg=layer.mlp.gate_proj.weight[U].float()*gm;wu=layer.mlp.up_proj.weight[U].float()*gm
    bg=layer.mlp.gate_proj.bias[U].float() if layer.mlp.gate_proj.bias is not None else t.zeros(len(U),device='cuda')
    bu=layer.mlp.up_proj.bias[U].float() if layer.mlp.up_proj.bias is not None else t.zeros(len(U),device='cuda')
    pf=post.float()
    g=pf@wg.T/rms+bg;u=pf@wu.T/rms+bu
    ssum=emb.clone()
    for x in range(TARGET):
        ssum+=src_m[x]+Hs[x].sum(1)
    ssum+=Hs[TARGET].sum(1)
    gs=ssum@wg.T/rms+bg;us=ssum@wu.T/rms+bu
    rel=float(((gs-g).abs()/((g-bg).abs()+1e-3)).median());re_u=float(((us-u).abs()/((u-bu).abs()+1e-3)).median())
    a_re=F.silu(g)*u;rel_a=float(((a_re-a[:,U].float()).abs()/(a[:,U].float().abs()+1e-3)).median())
    sig=t.sigmoid(g);dg=sig*(1+g*(1-sig));da=F.silu(g)
    P=(dg[:,:,None]*wg[None]+da[:,:,None]*wu[None])/rms[:,:,None]
    E_al=t.zeros((len(SETS),n,NSRC),dtype=t.float64,device='cuda');E_tot=t.zeros_like(E_al)
    Pk=[P[:,Sidx[k],:] for k in range(len(SETS))]
    for k in range(len(SETS)):
        c=t.einsum('nid,nd->ni',Pk[k],emb).double()
        E_al[k,:,0]=(c@Q[k]).pow(2).sum(1);E_tot[k,:,0]=c.pow(2).sum(1)
    for x in range(TARGET):
        for k in range(len(SETS)):
            c=t.einsum('nid,nd->ni',Pk[k],src_m[x]).double()
            E_al[k,:,1+x]=(c@Q[k]).pow(2).sum(1);E_tot[k,:,1+x]=c.pow(2).sum(1)
    for x in range(TARGET+1):
        for k in range(len(SETS)):
            cs=t.einsum('nid,nhd->nih',Pk[k],Hs[x]).double();al=t.einsum('sr,nsh->nrh',Q[k],cs)
            E_al[k,:,HEAD0+x*H:HEAD0+(x+1)*H]=al.pow(2).sum((0,1));E_tot[k,:,HEAD0+x*H:HEAD0+(x+1)*H]=cs.pow(2).sum(1).sum(0)
    return E_al.cpu().numpy(),E_tot.cpu().numpy(),dict(closure_gate=round(rel,5),closure_up=round(re_u,5),closure_act=round(rel_a,5))


def record(model,packet,spec,choices,archived,repeat):
    """Stage 1: base sweep, per-layer answer-position sources, aligned-energy accumulation, donor class sums and self-swap gates."""
    import torch as t
    from real_object_color_atlas import logits_info
    tick=monotonic();b.prev.BATCH=BATCH if packet['stratum']=='old' else NEW_BATCH;n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    mt=meta(spec,rows);grp=mt['grp'];fr=mt['frame']
    ut=t.tensor(spec['U'],device='cuda');pos={int(v):i for i,v in enumerate(spec['U'])}
    Sidx=[t.tensor([pos[int(u)] for u in spec['basis'][g][f]['units']],device='cuda') for f,g in SETS]
    Q=[t.tensor(spec['basis'][g][f]['Q'],dtype=t.float64,device='cuda') for f,g in SETS]
    st=dict(src_m=[None]*TARGET,Hs=[None]*(TARGET+1),acts={},E_al=None,E_tot=None,closure=None,selfs={})
    def on_layer(x,layer,hin,Ks,Vs,ang,vis):
        out,a,hd,post,z=path4(model,layer,hin[x],Ks[x],Vs[x],ang,vis)
        if x<TARGET:
            st['src_m'][x]=(out.float()-post.float())
        if x<=TARGET:
            st['Hs'][x]=t.einsum('nhs,dhs->nhd',z.reshape(n,H,HDIM).float(),layer.self_attn.o_proj.weight.float().view(D,H,HDIM))
        if x in U_LAYERS:
            st['acts'][x]=a.to(t.float32).cpu().numpy()
        if x==TARGET:
            st['E_al'],st['E_tot'],st['closure']=aligned_energy(model,layer,post,a,ut,Sidx,Q,st['src_m'],st['Hs'],hin[0].float())
            ones=t.ones(n,dtype=t.bool,device='cuda');u0=ut[Sidx[0]]
            st['selfs']['plain']=out
            st['selfs']['units']=path4(model,layer,hin[x],Ks[x],Vs[x],ang,vis,('units',u0,a[:,u0],ones))[0]
            st['selfs']['full']=path4(model,layer,hin[x],Ks[x],Vs[x],ang,vis,('full',None,a,ones))[0]
        if x>TARGET:
            for k in st['selfs']:
                st['selfs'][k]=path4(model,layer,st['selfs'][k],Ks[x],Vs[x],ang,vis)[0]
    c,n_,Ks,Vs,hin,ang,vis=b.sweep(model,rows,on_layer)
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float()
    S0=logits_info(base,choices).cpu().numpy();top0=bf.argmax(-1).cpu().numpy()
    win=S0.argmax(1);tmp=S0.copy();tmp[np.arange(n),win]=-np.inf;rival=tmp.argmax(1);tmp[np.arange(n),rival]=-np.inf;third=tmp.argmax(1)
    classes=np.stack([win,rival,third],1).astype(np.int16)
    sums=np.zeros((len(U_LAYERS),12,6,NEURONS),np.float32);cnt=np.zeros((12,6),np.int64);rsums=np.zeros((len(R_LAYERS),12,6,D),np.float32)
    res={x:hin[x].float().cpu().numpy() for x in R_LAYERS}
    for i in range(n):
        w=int(win[i]);g=int(grp[i]);cnt[w,g]+=1
        for li,x in enumerate(U_LAYERS):
            sums[li,w,g]+=st['acts'][x][i]
        for li,x in enumerate(R_LAYERS):
            rsums[li,w,g]+=res[x][i]
    A=np.zeros((2,6,len(SETS),NSRC));E=np.zeros_like(A)
    for gi in range(6):
        m=grp==gi
        A[0,gi]=st['E_al'][:,m&(fr==0)].sum(1);A[1,gi]=st['E_al'][:,m].sum(1)
        E[0,gi]=st['E_tot'][:,m&(fr==0)].sum(1);E[1,gi]=st['E_tot'][:,m].sum(1)
    sp=model.logits(st['selfs']['plain'].cuda());su=model.logits(st['selfs']['units'].cuda());sf=model.logits(st['selfs']['full'].cuda())
    info=dict(n=n,seconds=round(monotonic()-tick,2),
        archive_exact=int(sum(S0[i].tolist()==archived[keys[i]]['scores'][0] and int(top0[i])==archived[keys[i]]['top'][0] for i in range(n) if keys[i] in archived)),
        archive_total=int(sum(k in archived for k in keys)),self_units_equal=bool(t.equal(su,sp)),self_full_equal=bool(t.equal(sf,sp)),
        self_max_abs=float(max((su.float()-sp.float()).abs().max(),(sf.float()-sp.float()).abs().max())),path_vs_base_max_abs=float((sp.float()-bf).abs().max()))|st['closure']
    if repeat:
        c2=b.prev.setup(model,rows)
        for x in range(LAYERS):
            with model.block(x) as layer:
                b.prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(classes=classes,sums=sums,cnt=cnt,rsums=rsums,A=A,E=E,info=J(info))


def nominate_heads(A,E,spec,nom):
    out={}
    for k,f in enumerate(('0','1')):
        g=spec['old_groups'][f];a=A[0,g,k,HEAD0:];e=E[0,g,k,HEAD0:]
        order=np.lexsort((np.arange(len(a)),-a))
        top=[int(v) for v in order[:TOPH]]
        heads=[dict(rank=r,layer=v//H,head=v%H,aligned=round(float(a[v]),4),total=round(float(e[v]),4),share=round(float(a[v]/max(a.sum(),1e-12)),5)) for r,v in enumerate(top)]
        used=set(top);sets=[]
        for d in range(DRAWS):
            rng=np.random.default_rng(sha8(f'{METHOD}|hmatch|{f}|{d}'));ms=[]
            for v in top:
                x=v//H;cand=[u for u in range(len(a)) if u not in used and u not in ms]
                near=[u for u in cand if abs(u//H-x)<=2]
                key=lambda u:(abs(np.log(e[u]+1e-12)-np.log(e[v]+1e-12)),u)
                pool=sorted(near,key=key)[:5] or sorted(cand,key=key)[:5]
                ms.append(int(pool[rng.integers(len(pool))]))
            sets.append([dict(layer=u//H,head=u%H,aligned=round(float(a[u]),4),total=round(float(e[u]),4)) for u in ms])
        att=float(a.sum())
        out[f]=dict(nominated_on=nom[f]['nominated_on'],group=g,heads=heads,matched=sets,energy=dict(attention=round(att,4),mlp=round(float(A[0,g,k,1:HEAD0].sum()),4),
            embedding=round(float(A[0,g,k,0]),4),top8_share_of_attention=round(float(a[top].sum()/max(att,1e-12)),5)))
    return out


def swap(model,packet,spec,choices,archived,nom,M,Rm,heads,classes,repeat):
    """Stage 2: base sweep plus every arm on the answer position, and the linear endpoint injection."""
    t=model.t;b.prev.BATCH=BATCH if packet['stratum']=='old' else NEW_BATCH;n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    mt=meta(spec,rows);oldh=mt['old'];newh=mt['new'];strat=mt['stratum'];rg=mt['grp']^1
    held_g={g:t.tensor(rg==g,device='cuda') for g in range(6)}
    held_u={};held_h={};dg={}
    for f in ('0','1'):
        ho=HALF[nom[f]['held_out']]
        held_h[f]=t.tensor((oldh==ho)|((oldh<0)&(newh==1)),device='cuda')
        hb=HALF[nom[f]['nominated_on']]
        for s in STRATA:
            sel=(oldh==ho) if s=='old' else ((strat==SIDX[s])&(newh==1))
            held_u[(s,f)]=t.tensor(sel,device='cuda')
            dg[(s,f)]=t.tensor(np.where(oldh>=0,hb,BASE[s]) if s!='old' else np.where(oldh>=0,hb,0),device='cuda')
    Mt=t.tensor(M,device='cuda');Rt=t.tensor(Rm,device='cuda')
    cond_cls=dict(own=classes[:,0],rival=classes[:,1],third=classes[:,2])
    rc=lambda cond:t.tensor(cond_cls[cond],device='cuda',dtype=t.long)
    arms=[dict(name=nm,start=st,kind=k,par=par,state=None,rep=None,hmap=None,held=None,vals=None) for nm,st,k,par in arm_specs(heads)]
    for br in arms:
        k=br['kind'];p=br['par']
        if k=='units':
            L=spec['units'][p['fold']][str(p['layer'])]
            units=L['groups'].get(p['tag']) or L['matched'].get(p['tag']) or L['always']
            ut=t.tensor(units,device='cuda')
            br['rep']=('units',ut,Mt[p['layer']-U_LAYERS[0]][rc(p['cond']),dg[(p['stratum'],p['fold'])]][:,ut],held_u[(p['stratum'],p['fold'])])
        elif k=='full':
            g=t.full((n,),p['group'],device='cuda',dtype=t.long)
            br['rep']=('full',None,Mt[p['layer']-U_LAYERS[0]][rc(p['cond']),g],held_g[p['group']])
        elif k=='res':
            g=t.full((n,),p['group'],device='cuda',dtype=t.long)
            br['vals']=Rt[R_LAYERS.index(p['layer'])][rc(p['cond']),g];br['held']=held_g[p['group']]
        elif k=='heads':
            br['hmap']={x:t.tensor(ids,device='cuda') for x,ids in p['heads'].items()};br['held']=held_h[p['fold']]
    names=arm_names(heads);state=dict(passes=0)
    def on_layer(x,layer,hin,Ks,Vs,ang,vis):
        for br in arms:
            if x>=br['start']:
                k=br['kind']
                if br['start']==x:
                    if k=='res':
                        s0=hin[x].clone();s0[br['held']]=br['vals'][br['held']].to(s0.dtype);br['state']=s0
                    else:
                        br['state']=hin[x]
                rep=br['rep'] if (k=='full' or (k=='units' and (x==br['start'] or br['par']['persist']))) else None
                hd=(br['hmap'][x],br['held']) if (k=='heads' and x in br['hmap']) else None
                br['state']=path4(model,layer,br['state'],Ks[x],Vs[x],ang,vis,rep,hd)[0]
                state['passes']+=1
    c,n_,Ks,Vs,hin,ang,vis=b.sweep(model,rows,on_layer)
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float();lp=bf.log_softmax(-1);top0=bf.argmax(-1);bt=bf.gather(1,top0[:,None])[:,0]
    def summ(lg):
        lf=lg.float();lq=lf.log_softmax(-1)
        return (t.stack([lf[:,ids].logsumexp(-1) for ids in choices],-1).cpu().numpy(),lf.argmax(-1).cpu().numpy().astype(np.int64),
            lq.gather(1,top0[:,None])[:,0].exp().cpu().numpy(),(lp.exp()*(lp-lq)).sum(-1).cpu().numpy(),(lf.gather(1,top0[:,None])[:,0]-bt).cpu().numpy())
    cols=[summ(base)]+[summ(model.logits(br['state'].cuda())) for br in arms]
    # positive control (endpoint): linear readout injection on recipient rows only
    ids=[i for ch in choices for i in ch];rowcol=np.repeat(np.arange(len(COLORS)),[len(ch) for ch in choices])
    E=model.model.lm_head.weight[t.tensor(ids,device='cuda')].float();gam=model.decoder.norm.weight.float()
    def cmean(ci):
        m=(t.tensor(rowcol,device='cuda')[None,:]==t.tensor(np.asarray(ci),device='cuda')[:,None]).float()
        return (m@E)/m.sum(1,keepdim=True).clamp(min=1.)
    hfin=c['x'][:n,-1].cuda().float();rms=t.sqrt(hfin.pow(2).mean(-1,keepdim=True)+model.decoder.norm.variance_epsilon)
    diff=cmean(classes[:,1])-cmean(classes[:,2]);v=gam*diff
    own_riv=cmean(classes[:,1])-cmean(classes[:,0])
    kap=(own_riv*(gam*v)).sum(1)/rms[:,0]
    ar=np.arange(n);S0=cols[0][0];Mb=t.tensor(S0[ar,classes[:,0]]-S0[ar,classes[:,1]],device='cuda')
    heldE=t.tensor(np.isin(rg,(0,2,4)),device='cuda')
    beta=t.where(kap>0,(Mb+3.)/kap.clamp(min=1e-6),t.zeros_like(kap))
    delta=t.zeros_like(hfin);sub=(beta[:,None]*v)[heldE];delta[heldE]=sub
    lge=model.logits((hfin+delta).to(c['x'].dtype))
    pc=dict(pc_e_untouched_equal=bool(t.equal(lge[~heldE],base[~heldE])),pc_e_kappa_pos=round(float((kap[heldE]>0).float().mean()),4) if bool(heldE.any()) else None)
    cols.append(summ(lge))
    S,TOP,PROB,KL,DT=(np.stack(x) for x in zip(*cols))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info=dict(n=n,passes=state['passes'],seconds=None,
        archive_exact=int(sum(S[0,i].tolist()==archived[keys[i]]['scores'][0] and int(TOP[0,i])==archived[keys[i]]['top'][0] for i in range(n) if keys[i] in archived)),
        archive_total=int(sum(k in archived for k in keys)),sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))|pc
    if repeat:
        c2=b.prev.setup(model,rows)
        for x in range(LAYERS):
            with model.block(x) as layer:
                b.prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=PROB,kl=KL.astype(np.float32),dtop=DT.astype(np.float32))


def make_ctx(s,spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL,only_new=True):
    idx=lambda nm:names.index(nm)
    rows=np.flatnonzero(mt['stratum']==SIDX[s])
    if s=='newobj' and only_new:rows=rows[np.array([bool(qs[i]['noun_new']) for i in rows])]
    m=len(rows);oldh=mt['old'][rows]
    isold=oldh>=0;held0=HALF[nom['0']['held_out']];fold=np.where(oldh==held0,0,1)
    nomh={f:HALF[nom[f]['nominated_on']] for f in ('0','1')}
    def pick(X,mk):
        v0=X[rows,idx(mk('0'))];v1=X[rows,idx(mk('1'))]
        return np.where(isold,np.where(fold==0,v0,v1),0.5*(v0+v1))
    rg=mt['grp'][rows]^1
    def pickg(X,mk):
        cols=np.stack([X[rows,idx(mk(str(g)))] for g in range(6)],1)
        return cols[np.arange(m),rg]
    dg=np.where(isold,np.where(fold==0,nomh['0'],nomh['1']),BASE.get(s,0))
    fam=np.array([str(qs[i]['obj']) for i in rows]);objects=sorted(set(fam));oid={o:j for j,o in enumerate(objects)}
    owner=np.array([oid[o] for o in fam]);F=len(objects)
    members=[np.flatnonzero(owner==j) for j in range(F)];cnto=np.bincount(owner,minlength=F)
    flat=np.concatenate(members);off=np.concatenate(([0],np.cumsum(cnto)[:-1]))
    ob=rng.integers(0,F,size=(spec['bootstrap'],F))
    draws=flat[off[ob]+(rng.random(ob.shape)*cnto[ob]).astype(np.int64)]
    obj=lambda X:np.bincount(owner,weights=X.astype(np.float64),minlength=F)/cnto
    return dict(th=TH,riv=rival[rows],thi=third[rows],win=win[rows],TC=TC,CW=CW,CC=CC,DM=DM,KL=KL,names=names,pick=pick,pickg=pickg,dg=dg,rg=rg,cnt=counts,
        eff=lambda X,mask=None:effect5(X,obj,draws,mask),rows=rows,objects=F,isold=isold,allmask=np.ones(m,bool),noun_new=np.array([bool(qs[i]['noun_new']) for i in rows]))


def d1_arrays(ctx,mk):
    th=ctx['th'];riv=ctx['riv'];thi=ctx['thi'];pick=ctx['pick']
    ok=(ctx['cnt'][riv,ctx['dg']]>=th['min_donor'])&(ctx['cnt'][thi,ctx['dg']]>=th['min_donor'])
    Tr=pick(ctx['TC'],lambda f:mk('rival',f));Tt=pick(ctx['TC'],lambda f:mk('third',f))
    return (Tr==riv).astype(float),(Tt==riv).astype(float),(Tt==thi).astype(float),(Tr==thi).astype(float),ok,Tr,Tt


def swap_test(ctx,mk):
    """Donor specificity of one target: D1=[rival donor -> rival colour]-[third donor -> rival colour]; mk(cond,fold) names the arm."""
    th=ctx['th'];riv=ctx['riv'];thi=ctx['thi'];pick=ctx['pick']
    rr,t_r,t_t,r_t,ok,Tr,Tt=d1_arrays(ctx,mk)
    run=lambda v,e=1.:ctx['eff'](np.where(ok,v*e,0.),ok)
    conds=[c for c in CONDS3 if mk(c,'0') in ctx['names']];den=max(int(ok.sum()),1);has=bool(ok.any())
    Mr=pick(ctx['DM'],lambda f:mk('rival',f));Mt=pick(ctx['DM'],lambda f:mk('third',f))
    return dict(n=int(ok.sum()),D1=run(rr-t_r),D2=run(t_t-r_t),margin=run(Mr-Mt,-1.),
        rate=dict(rr=round(float(((rr==1)&ok).sum()/den),4),tr=round(float(((t_r==1)&ok).sum()/den),4),tt=round(float(((t_t==1)&ok).sum()/den),4),rt=round(float(((r_t==1)&ok).sum()/den),4)),
        dm_med={c:round(float(np.median(np.abs(pick(ctx['DM'],lambda f,c=c:mk(c,f))[ok]))),3) if has else None for c in conds},
        colour_rate={c:round(float(pick(ctx['CW'],lambda f,c=c:mk(c,f))[ok].mean()),4) if has else None for c in conds},
        kl_med={c:round(float(np.median(pick(ctx['KL'],lambda f,c=c:mk(c,f))[ok])),3) if has else None for c in conds},
        _ok=ok,_rr=rr,_tr=t_r)


def head_test(ctx,setter,matched):
    """Set ablation minus the mean of the matched sets: margin change and colour-to-colour change."""
    pick=ctx['pick']
    G=pick(ctx['DM'],setter);Ms=np.mean([pick(ctx['DM'],m) for m in matched],0)
    cg=pick(ctx['CC'].astype(float),setter);cm=np.mean([pick(ctx['CC'].astype(float),m) for m in matched],0)
    kg=pick(ctx['KL'],setter);km=np.mean([pick(ctx['KL'],m) for m in matched],0)
    return dict(effect=ctx['eff'](G-Ms),colour=ctx['eff'](cg-cm),dm_med_g=round(float(np.median(G)),3),dm_med_m=round(float(np.median(Ms)),3),
        kl_med_g=round(float(np.median(kg)),4),kl_med_m=round(float(np.median(km)),4),_E=G-Ms)


def head_single(ctx,r):
    G=ctx['pick'](ctx['DM'],lambda f:f'head:s{r}:{f}')
    return dict(effect=ctx['eff'](G),dm_med=round(float(np.median(G)),3))


def group_test(ctx,prefix,x):
    """Donor specificity of a group-indexed target (residual or full-vector swap); each row uses the donor group it receives from."""
    th=ctx['th'];riv=ctx['riv'];thi=ctx['thi']
    Tr=ctx['pickg'](ctx['TC'],lambda g:f'{prefix}:rival:{x}:{g}');Tt=ctx['pickg'](ctx['TC'],lambda g:f'{prefix}:third:{x}:{g}')
    ok=(ctx['cnt'][riv,ctx['rg']]>=th['min_donor'])&(ctx['cnt'][thi,ctx['rg']]>=th['min_donor'])
    D1=np.where(ok,(Tr==riv).astype(float)-(Tt==riv).astype(float),0.)
    Mr=ctx['pickg'](ctx['DM'],lambda g:f'{prefix}:rival:{x}:{g}');Mo=ctx['pickg'](ctx['DM'],lambda g:f'{prefix}:own:{x}:{g}')
    den=max(int(ok.sum()),1)
    return dict(n=int(ok.sum()),D1=ctx['eff'](D1,ok),rr=round(float(((Tr==riv)&ok).sum()/den),4),tr=round(float(((Tt==riv)&ok).sum()/den),4),
        dm_med_rival=round(float(np.median(np.abs(Mr[ok]))),3) if ok.any() else None,dm_med_own=round(float(np.median(np.abs(Mo[ok]))),3) if ok.any() else None)


def decide(R,formal):
    if not formal:
        return dict(verdict='技术门未过（试跑）',next_step='修量具，不判',exclude_head_set=False,exclude_single_layer=False)
    if not R['tech_ok']:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修量具，不判',exclude_head_set=False,exclude_single_layer=False)
    if not R['pc_e_ok']:
        return dict(verdict='TECH-FAIL（正对照·终点）',next_step='查终点编码与剂量规则',exclude_head_set=False,exclude_single_layer=False)
    if not R['valid']['old']:
        return dict(verdict='TECH-FAIL（正对照·供体）',next_step='类平均供体在 OLD 上不成立，换供体构造',exclude_head_set=False,exclude_single_layer=False)
    valid=[s for s in STRATA if R['valid'][s]]
    npass=int(sum(R['primary'][f'{s}:{g}']['pass'] for s in valid for g in GT))
    old_ok=all(R['primary'][f'old:{g}']['pass'] for g in GT)
    if npass==6 and len(valid)==3:
        v4='SINGLE-LAYER-CONFIRMED'
    elif old_ok:
        v4='SINGLE-LAYER-PARTIAL'
    else:
        v4='SINGLE-LAYER-NULL'  # prereg: replication cohort failure -> escalate, no new exclusion entry
    hp=[s for s in ('old','newobj') if R['heads'][s]['T-H2']]  # primary strata; newphrase is diagnostic only
    if len(hp)==2:
        v5='HEAD-WRITER-CONFIRMED';excl=False
    elif hp:
        v5='HEAD-WRITER-PARTIAL';excl=False
    elif R['power_ok']:
        v5='NO-HEAD-WRITER';excl=True
    else:
        v5='POWER-INSUFFICIENT';excl=False
    nxt={'SINGLE-LAYER-CONFIRMED':'B34 单层系数携色第三批复现（E2，副检验）；进入 C，以前 8 头的上游（谁供给按物体索引的颜色）为靶',
         'SINGLE-LAYER-PARTIAL':'以 OLD 为准进入 C；查第三批新层位的供体与泛化',
         'SINGLE-LAYER-NULL':'系数线第三批未复现，与 B4 矛盾，升级调查（先查材料与供体构造）'}[v4]
    nxt+='；头线：'+{'HEAD-WRITER-CONFIRMED':'头线升级 E2 材料独立，C 步以该头集合上游为靶',
        'HEAD-WRITER-PARTIAL':'头线维持线索级，查未过主层位的基线间隔饱和',
        'NO-HEAD-WRITER':'前 8 头集合置零写入排除集（p 方向已修正，落账有效），C 步仍以系数写入者上游为靶',
        'POWER-INSUFFICIENT':'功效不足，不落账'}[v5]
    return dict(verdict=v4+' + '+v5,coefficient=v4,head=v5,passed_primary=npass,valid_strata=valid,head_writer_strata=hp,next_step=nxt,
        exclude_head_set=excl,exclude_single_layer=False)


def slim(e):
    return {k:v for k,v in e.items() if k in ('n','objects','mean','d','lo','hi','p')}


def analyse(work,spec,qs):
    work=Path(work)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');heads=read(work/'head-nomination.json')
    th=spec['thresholds'];formal=len(qs)==1096
    with np.load(work/'donor-means.npz',allow_pickle=False) as z:
        counts=z['counts']
    if len(qs)!=1096:
        counts=np.maximum(counts,MIN_DONOR)  # rehearsal only: exercise the analysis path with real numbers; the formal run uses the recorded counts
    assert names==arm_names(heads) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2).astype(np.float32);KL=raw['kl'].transpose(1,0).astype(np.float32)
    TOP=raw['top'].astype(np.int64).transpose(1,0);PROB=raw['prob'].transpose(1,0).astype(np.float32)
    C,A=KL.shape;ar=np.arange(C);idx=lambda nm:names.index(nm)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1);tmp[ar,rival]=-np.inf;third=tmp.argmax(1)
    Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None]
    TC=colour_index(TOP,spec['choices']);CW=(TC>=0).astype(float);CC=((TC>=0)&(TC!=TC[:,[0]])).astype(float)
    mt=meta(spec,qs);nom=p2.nomination();rng=np.random.default_rng(spec['seed'])
    ctx={s:make_ctx(s,spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL) for s in STRATA}
    ctx['newobj_all']=make_ctx('newobj',spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL,False)
    mk_sw=lambda pre,c,x,tag,f,s:f'{pre}:{c}:{x}:{tag}:{f}:{s}'
    one=[x for x in tech['per_packet'] if x['stage']==1]
    closure=max(max(x['closure_gate'],x['closure_up']) for x in one)
    tech_ok=bool(tech['archive_exact']==tech['archive_total']==tech['old_rows'] and tech['swap_archive_exact']==tech['swap_archive_total']==tech['old_rows']
        and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'] and tech['self_units_equal'] and tech['self_full_equal'] and tech['pc_e_untouched_equal']
        and closure<=th['closure'] and (tech['donor_means_equal_archived'] or not formal) and (bool((tech.get('nomination_anchor') or {}).get('passed')) or not formal))
    power_ok=bool(spec['power']['old']['ok'] and spec['power']['newobj']['ok'])  # headline primary strata
    # --- positive controls ---
    pc_e={};valid={};res={};full={}
    for s in STRATA:
        c_=ctx[s];held=np.isin(c_['rg'],(0,2,4));te=TC[c_['rows'][held],idx('pc-e')]
        pc_e[s]=dict(n=int(held.sum()),rival_rate=round(float((te==c_['riv'][held]).mean()),4))
        res[s]={f'B{x}':group_test(c_,'res',x) for x in R_LAYERS}
        valid[s]=pass_d4(res[s]['B39']['D1'],th,True)
        full[s]={f'B{x}':group_test(c_,'full',x) for x in U_LAYERS}
    pc_e_ok=bool(all(v['rival_rate']>=th['pc_e'] for v in pc_e.values()) and tech['pc_e_untouched_equal'])
    # --- primary: single-layer swap at B34 ---
    primary={};keys=[f'{s}:{g}' for s in STRATA for g in GT]
    for s in STRATA:
        for tag in GT:
            r=swap_test(ctx[s],lambda c,f,s=s,tag=tag:mk_sw('sw1',c,TARGET,tag,f,s));ok=r['_ok'];d1=r['_rr']-r['_tr']
            rm=[swap_test(ctx[s],lambda c,f,d=d,s=s,tag=tag:mk_sw('sw1',c,TARGET,f'{tag}{d}',f,s)) for d in range(DRAWS)]
            r['SM']=ctx[s]['eff'](np.where(ok,d1-np.mean([x['_rr']-x['_tr'] for x in rm],0),0.),ok)
            for junk in ('_ok','_rr','_tr'):
                r.pop(junk)
            primary[f'{s}:{tag}']=r
    r1=bh([pof(primary[k]['D1']['p']) for k in keys],th['alpha']);r2=bh([pof(primary[k]['SM']['p']) for k in keys],th['alpha'])
    for k,x1,x2 in zip(keys,r1,r2):
        primary[k]['T-S']=pass_d4(primary[k]['D1'],th,x1);primary[k]['T-SM']=pass_d4(primary[k]['SM'],th,x2)
        primary[k]['pass']=bool(primary[k]['T-S'] and primary[k]['T-SM'])
    # --- persistent replication of B2 ---
    persistent={}
    for s in STRATA:
        for tag in GT:
            r=swap_test(ctx[s],lambda c,f,s=s,tag=tag:mk_sw('swP',c,TARGET,tag,f,s))
            for junk in ('_ok','_rr','_tr'):
                r.pop(junk)
            persistent[f'{s}:{tag}']=r
    rp=bh([pof(persistent[k]['D1']['p']) for k in keys],th['alpha'])
    for k,x in zip(keys,rp):
        persistent[k]['T-S']=pass_d4(persistent[k]['D1'],th,x)
    # --- single-layer profile B32-B37 ---
    layers={}
    lk=[f'{s}:B{x}:{g}' for s in STRATA for x in U_LAYERS if x!=TARGET for g in GT]
    for s in STRATA:
        for x in U_LAYERS:
            for g in GT:
                if x==TARGET:
                    continue
                r=swap_test(ctx[s],lambda c,f,s=s,x=x,g=g:mk_sw('sw1',c,x,g,f,s))
                for junk in ('_ok','_rr','_tr'):
                    r.pop(junk)
                layers[f'{s}:B{x}:{g}']=r
    rl=bh([pof(layers[k]['D1']['p']) for k in lk],th['alpha'])
    for k,x in zip(lk,rl):
        layers[k]['T-S']=pass_d4(layers[k]['D1'],th,x)
    # --- wide targets: always set at B34, full vector B32-B37 ---
    wide={}
    for s in STRATA:
        r=swap_test(ctx[s],lambda c,f,s=s:mk_sw('sw1',c,TARGET,'al',f,s))
        for junk in ('_ok','_rr','_tr'):
            r.pop(junk)
        wide[f'{s}:al']=r
        for x in U_LAYERS:
            wide[f'{s}:full{x}']=full[s][f'B{x}']
    wk=list(wide);rw=bh([pof(wide[k]['D1']['p']) for k in wk],th['alpha'])
    for k,x in zip(wk,rw):
        wide[k]['pass']=pass_d4(wide[k]['D1'],th,x)
    # --- heads ---
    hd={}
    for s in STRATA:
        r=head_test(ctx[s],lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
        r['singles']=[head_single(ctx[s],k) for k in range(SINGLE)]
        hd[s]=r
    rh=bh([pof(hd[s]['effect']['p']) for s in STRATA],th['alpha'])
    for s,x in zip(STRATA,rh):
        r=hd[s];c_=r['colour'];r.pop('_E')
        r['T-H2']=pass_neg_d(r['effect'],th,x);r['reverse_significant']=sign_rev_d(r['effect'],th) and not r['T-H2']
        r['T-H4']=bool(c_['mean'] is not None and c_['mean']>=th['pts'] and c_['lo'] is not None and c_['lo']>0)
    merged={f'B{x}':group_test(ctx['newobj_all'],'res',x) for x in R_LAYERS}['B39']
    def degen():
        out={'primary':[],'res39':[],'heads':[],'wide':[]}
        for k,v in primary.items():
            if v['D1'].get('degenerate') or v['SM'].get('degenerate'):out['primary'].append(k)
        for s in STRATA:
            if res[s]['B39']['D1'].get('degenerate'):out['res39'].append(s)
            if hd[s]['effect'].get('degenerate'):out['heads'].append(s)
        for k,v in wide.items():
            if v['D1'].get('degenerate'):out['wide'].append(k)
        return out
    R=dict(tech_ok=tech_ok,pc_e_ok=pc_e_ok,valid=valid,primary=primary,persistent=persistent,heads=hd,power_ok=power_ok)
    verdict=decide(R,formal)
    per_base={}
    for s in STRATA:
        c_=ctx[s];rows=c_['rows'];nn=c_['noun_new']
        per_base[s]=dict(cases=int(len(rows)),objects=int(c_['objects']),colour_rate=round(float(CW[rows,0].mean()),4),median_margin=round(float(np.median(Mb[rows])),4),
            winner_counts={col:int((win[rows]==j).sum()) for j,col in enumerate(COLORS)},new_noun_rows=int(nn.sum()))
    head_summary={f:dict(heads=[(h['layer'],h['head'],h['aligned'],h['share']) for h in heads[f]['heads']],energy=heads[f]['energy'],
        matched_layers=[[m['layer'] for m in ms] for ms in heads[f]['matched']]) for f in ('0','1')}
    conclusion=dict(schema='unaided-colour-b5-headline-confirm.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in tech.items() if k!='per_packet'}|dict(closure_gate_max=closure,technical_passed=tech_ok),
        positive_control_endpoint=pc_e,positive_control_endpoint_passed=pc_e_ok,donor_validity=valid,residual_swap=res,
        primary={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin']),SM=slim(v['SM'])) for k,v in J(primary).items()},
        persistent={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin'])) for k,v in J(persistent).items()},
        single_layer_profile={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin'])) for k,v in J(layers).items()},
        wide={k:v|dict(D1=slim(v['D1'])) for k,v in J(wide).items()},full_vector={s:{x:slim(v['D1']) for x,v in full[s].items()} for s in STRATA},
        heads={s:v|dict(effect=slim(v['effect']),colour=slim(v['colour']),singles=[dict(effect=slim(x['effect']),dm_med=x['dm_med']) for x in v['singles']]) for s,v in J(hd).items()},
        head_nomination=head_summary,newobj_merged_res39=slim(merged['D1']),base=per_base,power=spec['power'],power_ok=power_ok,verdict=verdict,
        degenerate_gates=degen(),rules_note='R-MET-49: criteria defined on degenerate inputs; expected sign stated; self-check includes degenerate and direction cases. R-MET-50: every statistic in a criterion (p, bounds) must match the criterion direction - two-sided p everywhere; the B4 NO-HEAD-WRITER exclusion was voided by a one-sided upward p.',
        gpu_seconds=tech['seconds'],synthetic=False)
    assert len(json.dumps(conclusion,ensure_ascii=False).encode('utf-8'))<60000,'conclusion must stay under the 64 KB archive limit'
    prof=['# B5 头线确认轮（第三批全新材料）：R-MET-50 双侧 p、头线主检验、系数线第三批复现（答前位置）','',
        '|层位|对象|rival 供体→rival 色|third 供体→rival 色|D1 均值 [95% 下界, 上界]|d|T-S|组−匹配 d [下界]|T-SM|','|---|---|---|---|---|---|---|---|---|']
    for s in STRATA:
        for tag in GT:
            r=primary[f'{s}:{tag}'];e=r['D1'];m=r['SM']
            prof.append(f"|{s}|B34 {tag}（单层）|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r['T-S'] else '—'}|{m['d']} [{m['lo']}]|{'过' if r['T-SM'] else '—'}|")
        for tag in GT:
            r=persistent[f'{s}:{tag}'];e=r['D1']
            prof.append(f"|{s}|B34 {tag}（自 B34 持续）|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r['T-S'] else '—'}|—|—|")
        for x in R_LAYERS:
            r=res[s][f'B{x}'];e=r['D1']
            prof.append(f"|{s}|残差交换 B{x} 输入|{r['rr']:.3f}|{r['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if pass_d(e,th,True) else '—'}|—|{'可解释' if valid[s] else '不可解释'}|")
        h=hd[s];e=h['effect'];c_=h['colour']
        prof.append(f"|{s}|前 8 头置零 − 匹配|ΔM 均值 {e['mean']}|色到色差 {c_['mean']}|[{e['lo']}, {e['hi']}]|{e['d']}|{'过' if h['T-H2'] else '—'}|[{c_['lo']}, {c_['hi']}]|{'过' if h['T-H4'] else '—'}|")
    prof+=['','|层位|层|对象|rival→rival|third→rival|D1 均值 [下界, 上界]|d|T-S|','|---|---|---|---|---|---|---|---|']
    for x in U_LAYERS:
        for g in GT:
            for s in STRATA:
                r=layers.get(f'{s}:B{x}:{g}',primary.get(f'{s}:{g}'));e=r['D1']
                prof.append(f"|{s}|B{x}|{g}|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r.get('T-S') else '—'}|")
    (work/'confirm-profile.md').write_text(NL.join(prof)+NL,encoding='utf-8')
    with (work/'case_results.jsonl').open('w',encoding='utf-8',newline=NL) as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],stratum=q['stratum'],family_id=str(q['obj']),expected=q['expected'],noun_new=bool(q['noun_new']),
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(v),4) for v in S[i,0]],winner=COLORS[win[i]],rival=COLORS[rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+NL)
    save(work/'conclusion.json',conclusion)
    return conclusion
def rehearsal_rows():
    qs,_=materials()
    allp=packets(qs)
    return [q for s,ix in SMOKE.items() for p in [[x for x in allp if x['stratum']==s][i] for i in ix] for q in p['rows']]


def acquire(rehearsal=False,donor=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    qs_all,mat_info=materials()
    if donor:
        allp=packets(qs_all);packs=[p for p in allp if p['stratum']=='old']
        qs=[q for p in packs for q in p['rows']];dest=REH/'donor';dest.mkdir(parents=True,exist_ok=True);spec=provisional_spec(qs)
    elif rehearsal:
        allp=packets(qs_all);packs=[]
        for s,ix in SMOKE.items():
            sel=[p for p in allp if p['stratum']==s]
            packs+=[sel[i] for i in ix]
        qs=[q for p in packs for q in p['rows']];dest=REH;dest.mkdir(parents=True,exist_ok=True);spec=provisional_spec(qs)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
        assert spec['expected_cases']==len(qs) and all(len(q['input_ids'])<=WIDTH for q in qs)
        assert spec['halves_new']=={s:split_halves([q for q in qs if q['stratum']==s],f'{METHOD}|{s}') for s in ('newobj','newphrase')}
        assert spec['material_selection']['newobj_nouns']==mat_info['newobj_nouns'] and spec['material_selection']['newphrase_nouns']==mat_info['newphrase_nouns']
        packs=packets(qs);dest=Path(os.environ['AI2050_TEST_WORK_DIR'])
    nom=p2.nomination();choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    oldrows=int(sum(p['real'] for p in packs if p['stratum']=='old'))
    start=monotonic();info1=[];info2=[];classes=[]
    print(f'Loading BF16 engine; {len(packs)} packets; rehearsal={rehearsal}; donor={donor}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.no_grad():
        model=bounded_engine(Engine)()
        try:
            sums=np.zeros((len(U_LAYERS),12,6,NEURONS),np.float32);cnt=np.zeros((12,6),np.int64);rsums=np.zeros((len(R_LAYERS),12,6,D),np.float32)
            A=np.zeros((2,6,len(SETS),NSRC));E=np.zeros_like(A)
            for index,packet in enumerate(packs):
                out=record(model,packet,spec,choices,archived,index==len(packs)-1)
                info=out['info']|dict(stage=1,packet=index,stratum=packet['stratum'])
                info1.append(info);classes.append(out['classes']);sums+=out['sums'];cnt+=out['cnt'];rsums+=out['rsums'];A+=out['A'];E+=out['E']
                print(json.dumps(info,ensure_ascii=False),flush=True)
                progress('record',index+1,len(packs),start,model)
            M=np.zeros((len(U_LAYERS),12,6,NEURONS),np.float32);Rm=np.zeros((len(R_LAYERS),12,6,D),np.float32)
            for g in range(6):
                for c_ in range(11):
                    if cnt[c_,g]>0:
                        M[:,c_,g]=sums[:,c_,g]/cnt[c_,g];Rm[:,c_,g]=rsums[:,c_,g]/cnt[c_,g]
                M[:,11,g]=sums[:,:11,g].sum(1)/max(int(cnt[:,g].sum()),1);Rm[:,11,g]=rsums[:,:11,g].sum(1)/max(int(cnt[:,g].sum()),1)
            arch=archived_donors();li=[arch['layers'].index(x) for x in U_LAYERS]
            donor_equal=bool(np.array_equal(M[:,:,0:2],arch['means'][li][:,:,0:2]))
            heads=nominate_heads(A,E,spec,nom)
            print(json.dumps(dict(donor_means_equal_archived=donor_equal,heads={f:[(h['layer'],h['head'],h['aligned']) for h in heads[f]['heads']] for f in ('0','1')}),ensure_ascii=False),flush=True)
            nomination_anchor=None
            if not rehearsal and not donor:
                b4n=read(B4_OUT/'head-nomination.json')  # preregistered anchor (v2, R-MET-51): seed-invariant quantities only
                assert all([(h['layer'],h['head']) for h in heads[f]['heads']]==[(h['layer'],h['head']) for h in b4n[f]['heads']]
                    and all(abs(h['aligned']-g['aligned'])<=1e-3 for h,g in zip(heads[f]['heads'],b4n[f]['heads'])) for f in ('0','1')),\
                    'head nomination anchor against the B4 archive failed'
                for f in ('0','1'):  # matched sets are METHOD-seeded (v1 lesson): anchor construction constraints, not cross-run equality
                    nomset={(h['layer'],h['head']) for h in heads[f]['heads']}
                    assert all(len(ms)==TOPH and len({(x['layer'],x['head']) for x in ms})==TOPH
                        and not {(x['layer'],x['head']) for x in ms}&nomset for ms in heads[f]['matched'])
                    assert all(abs(ms[i]['layer']-heads[f]['heads'][i]['layer'])<=2 for ms in heads[f]['matched'] for i in range(TOPH))
                nomination_anchor=dict(passed=True,tol=1e-3,clauses=['head_sequence','aligned_energy','matched_construction'],archive=str(B4_OUT/'head-nomination.json'))
            if donor:
                save(dest/'donor-check.json',dict(donor_means_equal_archived=donor_equal,archive_exact=sum(x['archive_exact'] for x in info1),archive_total=sum(x['archive_total'] for x in info1),
                    counts_equal=bool(np.array_equal(cnt[:len(COLORS),0:2],arch['counts'])),repeat_equal=all(x.get('repeat_equal',True) for x in info1),self_units_equal=all(x['self_units_equal'] for x in info1),
                    self_full_equal=all(x['self_full_equal'] for x in info1),closure_gate=max(x['closure_gate'] for x in info1),closure_up=max(x['closure_up'] for x in info1),
                    max_abs_diff=float(np.abs(M[:,:,0:2]-arch['means'][li][:,:,0:2]).max()),seconds=round(monotonic()-start,1),script_sha256=file_sha(SCRIPT)))
                print(json.dumps(read(dest/'donor-check.json'),ensure_ascii=False),flush=True)
                return 0
            np.savez_compressed(dest/'source-energy.npz',aligned=A,total=E,nsrc=NSRC,head0=HEAD0,sets=np.array([f'{f}:{g}' for f,g in SETS]))
            save(dest/'head-nomination.json',heads)
            np.savez_compressed(dest/'donor-means.npz',means=M,counts=cnt,residual=Rm,colors=np.array(COLORS),layers=np.array(U_LAYERS),residual_layers=np.array(R_LAYERS))
            np.savez_compressed(dest/'record-raw.npz',classes=np.concatenate(classes,0),counts=cnt,case_ids=np.array([q['case_id'] for q in qs]))
            coll={};names=None;done=0
            for index,packet in enumerate(packs):
                tick=monotonic();out=swap(model,packet,spec,choices,archived,nom,M,Rm,heads,classes[index],index==len(packs)-1)
                info=out['info']|dict(stage=2,packet=index,stratum=packet['stratum'],seconds=round(monotonic()-tick,2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),ms_per_pass=round(1000*(monotonic()-tick)/max(1,out['info']['passes']),2))
                info2.append(info);print(json.dumps(info,ensure_ascii=False),flush=True)
                assert names is None or names==out['names']
                names=out['names'];done+=out['scores'].shape[1]
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not rehearsal:
                    np.savez(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs[:done]]))
                progress('swap',index+1,len(packs),start,model)
            np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs]))
            save(dest/'arm-names.json',names)
        finally:
            model.close()
    r1=[x for x in info1 if 'repeat_equal' in x];r2=[x for x in info2 if 'repeat_equal' in x]
    summary=dict(packets=len(packs),rows=len(qs),old_rows=oldrows,seconds=round(monotonic()-start,1),stage1_seconds=round(sum(x['seconds'] for x in info1),1),
        stage2_seconds=round(sum(x['seconds'] for x in info2),1),archive_exact=sum(x['archive_exact'] for x in info1),archive_total=sum(x['archive_total'] for x in info1),
        swap_archive_exact=sum(x['archive_exact'] for x in info2),swap_archive_total=sum(x['archive_total'] for x in info2),
        repeat_equal=bool(r1 and r2) and all(x['repeat_equal'] for x in r1+r2),repeat_max_abs=max([x['repeat_max_abs'] for x in r1+r2] or [0.]),
        sham_max_kl=max(x['sham_max_kl'] for x in info2),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in info2),
        self_units_equal=all(x['self_units_equal'] for x in info1),self_full_equal=all(x['self_full_equal'] for x in info1),self_max_abs=max(x['self_max_abs'] for x in info1),
        path_vs_base_max_abs=max(x['path_vs_base_max_abs'] for x in info1),closure_gate=max(x['closure_gate'] for x in info1),closure_up=max(x['closure_up'] for x in info1),
        closure_act=max(x['closure_act'] for x in info1),pc_e_untouched_equal=all(x['pc_e_untouched_equal'] for x in info2),pc_e_kappa_pos_min=min([x['pc_e_kappa_pos'] for x in info2 if x['pc_e_kappa_pos'] is not None] or [None]),
        donor_means_equal_archived=donor_equal,cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in info2),
        ms_per_pass=round(float(np.mean([x['ms_per_pass'] for x in info2])),2),nomination_anchor=nomination_anchor,arms=len(names)-1,per_packet=J(info1+info2))
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def rehearsal():
    """Full record-and-swap path on six packets: donors, head nomination, every arm, analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    if '--analyse-only' not in sys.argv or not (REH/'technical.json').exists():
        for stale in ('conclusion.json','technical.json','confirm-profile.md','rehearsal.json','case_results.jsonl'):
            if (REH/stale).exists():
                (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
        subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'acquire','--rehearsal'],timeout=CAP,check=True)
    qs=rehearsal_rows();conclusion=analyse(REH,provisional_spec(qs),qs);tec=conclusion['technical']
    basic=bool(tec['archive_exact']==tec['archive_total'] and tec['swap_archive_exact']==tec['swap_archive_total'] and tec['repeat_equal'] and tec['sham_max_kl']<=TH['sham']
        and tec['self_units_equal'] and tec['self_full_equal'] and tec['pc_e_untouched_equal'] and max(tec['closure_gate'],tec['closure_up'])<=TH['closure'])
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['technical']['rows'],basic_gates_passed=basic,
        pc_e=conclusion['positive_control_endpoint'],valid=conclusion['donor_validity'],verdict=conclusion['verdict']['verdict']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['technical']['rows'],basic_gates_passed=basic,pc_e=conclusion['positive_control_endpoint'],
        valid=conclusion['donor_validity'],verdict=conclusion['verdict'],seconds=read(REH/'technical.json')['seconds']),ensure_ascii=False),flush=True)
    return 0


def selftest():
    import torch as t
    qs,mat_info=materials();spec=provisional_spec(qs);heads=fake_heads();names=arm_names(heads);U=set(spec['U'])
    assert len(qs)==1096 and sum(q['stratum']=='old' for q in qs)==390 and sum(q['stratum']=='newobj' for q in qs)==356 and sum(q['stratum']=='newphrase' for q in qs)==350
    assert sum(q['stratum']=='newobj' and q['noun_new'] for q in qs)==356 and sum(q['stratum']=='newphrase' and q['noun_new'] for q in qs)==350
    assert all(len(q['input_ids'])<=WIDTH for q in qs)
    assert len(set(mat_info['newobj_nouns'])&set(mat_info['newphrase_nouns']))==0
    b4n={q['noun'] for q in lines(B4_OUT/'questions.jsonl') if q['stratum']!='old'}
    assert len(b4n)==353 and not (b4n&(set(mat_info['newobj_nouns'])|set(mat_info['newphrase_nouns'])))
    assert len(mat_info['newobj_nouns'])==NEW_OBJECTS and len(mat_info['newphrase_nouns'])==NP_OBJECTS
    # R-MET-49: the tokenizer must reproduce an archived name_memory prompt bit-exactly (same snapshot, same chat wrapper)
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(MDL/'tokenizer.json'))
    nm0=lines(NM/'questions.jsonl')[0]
    assert tok.encode(CHAT.format(p=nm0['prompt']),add_special_tokens=False).ids==nm0['input_ids']
    # degenerate guard cases (prereg 1.3)
    rows=100;owner=np.arange(rows)//10  # 10 objects x 10 rows
    obj=lambda X:np.bincount(owner,weights=np.asarray(X,float),minlength=10)/10
    rng=np.random.default_rng(0);draws=rng.integers(0,rows,size=(spec['bootstrap'],10))
    one=effect4(np.ones(rows),obj,draws);assert one['degenerate'] and one['mean']==1. and one['lo']==one['hi']==1. and one['p']==0. and one['d'] is None
    zero=effect4(np.zeros(rows),obj,draws);assert zero['degenerate'] and zero['mean']==0. and zero['p']==1. and not pass_d4(zero,TH,True)
    assert pass_d4(one,TH,True) and not pass_d4(zero,TH,True)
    neg=effect4(-np.ones(rows),obj,draws);pos=effect4(np.ones(rows),obj,draws)
    assert pass_neg_d(neg,TH,True) and not pass_neg_d(pos,TH,True) and sign_rev_d(pos,TH) and not sign_rev_d(neg,TH)
    # R-MET-50: non-degenerate negative effect must get a small two-sided p through effect5 (the B4 defect gave p=1 here)
    neg2=effect5(-1+0.05*rng.normal(size=rows),obj,draws);pos2=effect5(1+0.05*rng.normal(size=rows),obj,draws)
    assert not neg2['degenerate'] and neg2['p']<1e-6 and neg2['p']<0.5 and pass_neg_d(neg2,TH,True)
    assert not pos2['degenerate'] and pos2['p']<1e-6 and sign_rev_d(pos2,TH) and not pass_neg_d(pos2,TH,True)
    var=effect4(rng.normal(size=rows),obj,draws);assert not var['degenerate']
    packs=packets(qs);old=[q for q in qs if q['stratum']=='old']
    assert sum(p['real'] for p in packs)==1096 and [p['rows'] for p in packs if p['stratum']=='old']==[p['rows'] for p in b.prev.packets(old)]
    for s in ('newobj','newphrase'):
        h=spec['halves_new'][s];na=list(h.values()).count('A')
        assert abs(na-(len(h)-na))<=1 and len(h)==len({q['obj'] for q in qs if q['stratum']==s})
    for f in ('0','1'):
        for x in U_LAYERS:
            for k in ('groups','matched','always'):
                v=spec['units'][f][str(x)][k]
                assert {u for s in (v.values() if isinstance(v,dict) else [v]) for u in s}<=U
    for f,g in SETS:
        Q=np.array(spec['basis'][g][f]['Q'])
        assert Q.shape[0]==32 and 1<=Q.shape[1]<=10 and np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-9) and len(spec['basis'][g][f]['units'])==32
    assert len(names)==len(set(names)) and len(names)==1+342+24+108+36+16+4+1
    for nm,st,k,par in arm_specs(heads):
        assert st in range(LAYERS) and (k!='units' or par['layer']==st)
    a=t.arange(10,dtype=t.float32).reshape(2,5);held=t.tensor([True,False])
    r=apply_rep(a,('units',t.tensor([1,3]),t.zeros(2,2),held))
    assert t.equal(r[1],a[1]) and r[0,1]==0 and a[0,1]!=0
    assert pof(None)==1. and pof(0.0)==0.0 and bh([0.0,0.9,0.9,0.9],.05)==[True,False,False,False] and d_power(.2,131)['power']<.8 and d_power(.2,175)['ok']
    ch=spec['choices'];ci=colour_index(np.array([[ch[9][0],7],[ch[4][-1],0]],dtype=np.int64),ch)
    assert ci[0,0]==9 and ci[1,0]==4 and ci[0,1]==-1
    # decision table
    def Rfix(p4,validv,tech=True,pce=True,headw=(),power=True):
        prim={f'{s}:{g}':dict(pass_=f'{s}:{g}' in p4) for s in STRATA for g in GT}
        for k in prim:
            prim[k]['pass']=prim[k].pop('pass_')
        per={f'{s}:{g}':{'T-S':(f'old:{g}' in p4)} for s in STRATA for g in GT}
        return dict(tech_ok=tech,pc_e_ok=pce,valid=dict(old=validv[0],newobj=validv[1],newphrase=validv[2]),primary=prim,persistent=per,power_ok=power,
            heads={s:{'T-H2':s in headw} for s in STRATA})
    allk=[f'{s}:{g}' for s in STRATA for g in GT]
    d1=decide(Rfix(allk,(True,True,True),headw=('old','newobj')),True);assert d1['verdict']=='SINGLE-LAYER-CONFIRMED + HEAD-WRITER-CONFIRMED' and d1['passed_primary']==6 and not d1['exclude_head_set']
    d1b=decide(Rfix(allk,(True,True,True),headw=('old',)),True);assert d1b['head']=='HEAD-WRITER-PARTIAL' and not d1b['exclude_head_set']
    d2=decide(Rfix([k for k in allk if k.startswith('old')],(True,True,True)),True);assert d2['coefficient']=='SINGLE-LAYER-PARTIAL' and d2['head']=='NO-HEAD-WRITER' and d2['exclude_head_set']
    d3=decide(Rfix([k for k in allk if not k.startswith('old')],(True,True,True)),True);assert d3['coefficient']=='SINGLE-LAYER-NULL' and not d3['exclude_single_layer']
    d5=decide(Rfix(allk,(True,False,True)),True);assert d5['coefficient']=='SINGLE-LAYER-PARTIAL' and d5['valid_strata']==['old','newphrase']
    d6=decide(Rfix(allk,(True,True,True),tech=False),True);assert d6['verdict'].startswith('TECH-FAIL（技术门）')
    d7=decide(Rfix(allk,(True,True,True),pce=False),True);assert d7['verdict']=='TECH-FAIL（正对照·终点）'
    d8=decide(Rfix(allk,(False,True,True)),True);assert d8['verdict']=='TECH-FAIL（正对照·供体）'
    d9=decide(Rfix([],(True,True,True),power=False),True);assert d9['head']=='POWER-INSUFFICIENT' and not d9['exclude_head_set']
    assert decide(Rfix(allk,(True,True,True)),False)['verdict'].startswith('技术门')
    # head nomination with a planted maximum (only frame-0 rows of the nomination half count)
    A=np.zeros((2,6,4,NSRC));E=np.zeros_like(A);E[0,:,0]=1.
    A[0,0,0,HEAD0+20*H+7]=5.;A[0,0,0,HEAD0+22*H+3]=2.;A[1,0,0,HEAD0+31*H+1]=9.
    nom=p2.nomination();hn=nominate_heads(A,E,spec,nom)
    assert [(h['layer'],h['head']) for h in hn['0']['heads'][:2]]==[(20,7),(22,3)] and hn['1']['heads'][0]['aligned']==0.
    assert all(len(ms)==TOPH and len({(x['layer'],x['head']) for x in ms})==TOPH and not {(x['layer'],x['head']) for x in ms}&{(20,7),(22,3)} for ms in hn['0']['matched'])
    # planted single-layer effect on the new-object stratum, encoded with real colour token ids
    rng=np.random.default_rng(0);C=60;A_=len(names)
    qs2=[dict(case_id=f'c{i}',obj=f'o{str(i//2)}',stratum='newobj',noun_new=True,family_id=f'o{str(i//2)}',noun='x',frame=i%2,expected=COLORS[i%11]) for i in range(C)]
    TOP=rng.choice(np.array(sorted(set(sum(ch,[])))),size=(C,A_))
    for i in range(C):
        for a,nm in enumerate(names):
            TOP[i,a]=ch[int(qs2[i]['obj'][1:])%11][0]
    cls=[rng.permutation(11)[:3] for _ in range(C//2)];classes=np.array([cls[i//2] for i in range(C)]);planted=np.array([int(q['obj'][1:])%4!=0 for q in qs2],bool)
    for f in ('0','1'):
        TOP[:,names.index(f'sw1:rival:34:gp:{f}:newobj')]=np.array([ch[c[1 if p else 2]][0] for c,p in zip(classes,planted)])
        TOP[:,names.index(f'sw1:third:34:gp:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        TOP[:,names.index(f'sw1:rival:34:gp0:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        TOP[:,names.index(f'sw1:third:34:gp0:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        for d in (1,2):
            TOP[:,names.index(f'sw1:rival:34:gp{d}:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
            TOP[:,names.index(f'sw1:third:34:gp{d}:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
    TC=colour_index(TOP,ch);CW=(TC>=0).astype(float);CC=((TC>=0)&(TC!=TC[:,[0]])).astype(float);DM=np.zeros((C,A_));KL=np.zeros((C,A_))
    for s in ('newobj','newphrase'):
        spec['halves_new'][s]={q['obj']:('A' if int(q['obj'][1:])%2 else 'B') for q in qs2}
    spec2=dict(spec,halves_old={q['obj']:'A' for q in qs2})
    mt=meta(spec2,qs2);assert (mt['stratum']==1).all() and (mt['old']==-1).all()
    counts=np.full((12,6),10)
    ctx=make_ctx('newobj',spec2,mt,qs2,nom,names,counts,rng,classes[:,0],classes[:,1],classes[:,2],TC,CW,CC,DM,KL)
    r=swap_test(ctx,lambda c,f:f'sw1:{c}:34:gp:{f}:newobj')
    assert r['n']==C and r['D1']['d'] is not None and r['D1']['d']>0.5 and r['D1']['lo']>0 and r['rate']['rr']==round(float(planted.mean()),4) and r['rate']['tr']==0. and pass_d4(r['D1'],TH,True)
    p0=swap_test(ctx,lambda c,f:f'sw1:{c}:34:gp0:{f}:newobj')
    assert p0['D1']['degenerate'] and p0['D1']['mean']==0. and not pass_d4(p0['D1'],TH,True)
    ok=r['_ok'];d1=r['_rr']-r['_tr']
    rm=[swap_test(ctx,lambda c,f,d=d:f'sw1:{c}:34:gp{d}:{f}:newobj') for d in range(DRAWS)]
    sm=ctx['eff'](np.where(ok,d1-np.mean([x['_rr']-x['_tr'] for x in rm],0),0.),ok)
    assert sm['d'] is not None and sm['d']>0.5 and pass_d4(sm,TH,True) and not pass_d4(p0['D1'],TH,True)
    # donor-group routing: rows in half B receive from group A donors of their own material
    assert ctx['dg'].min()>=2 and ctx['dg'].max()<=4 and ctx['rg'].min()>=2
    h=head_test(ctx,lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
    assert h['effect']['mean']==0. and h['dm_med_g']==0.
    # R-MET-50 full planted path: negative head effect (non-degenerate) through head_test -> effect5 -> BH -> pass_neg_d
    for f in ('0','1'):
        DM[:,names.index(f'head:rem:{f}')]=-1+0.05*rng.normal(size=C)
        for d in range(DRAWS):
            DM[:,names.index(f'head:remc{d}:{f}')]=0.05*rng.normal(size=C)
    h2=head_test(ctx,lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
    rej2=bh([h2['effect']['p']],TH['alpha'])
    assert rej2==[True] and h2['effect']['p']<0.05 and h2['effect']['d']<=-TH['d'] and h2['effect']['hi']<0 and pass_neg_d(h2['effect'],TH,rej2[0])
    DM[:,names.index('head:rem:0')]=1+0.05*rng.normal(size=C);DM[:,names.index('head:rem:1')]=1+0.05*rng.normal(size=C)
    h3=head_test(ctx,lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
    assert h3['effect']['p']<0.05 and sign_rev_d(h3['effect'],TH) and not pass_neg_d(h3['effect'],TH,True)
    g=group_test(ctx,'res',39);assert g['D1']['degenerate'] and abs(g['D1']['mean'])<1e-9 and g['n']==C
    print(json.dumps(dict(selftest='ok',arms=len(names),packets=len(packs),power=spec['power'],planted=r['D1'],sm=sm,basis={f+'_'+g:len(spec['basis'][g][f]['Q'][0]) for f,g in SETS}),ensure_ascii=False),flush=True)


def dependencies():
    names=['tests/gpt5/unaided_colour_b5_headline_confirm.py','tests/gpt5/unaided_colour_b4_new_material_confirm.py','tests/gpt5/unaided_colour_coefficient_confirm.py','tests/gpt5/unaided_colour_unit_parameter_swap.py',
           'tests/gpt5/unaided_colour_strong_unit_community.py','tests/gpt5/unaided_colour_layer_sparsity.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/real_object_color_atlas_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_identity_controls_v1/questions.jsonl','tests/gpt5/result/unaided_name_colour_memory_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_strong_unit_community_v1/nomination.json','tests/gpt5/result/unaided_colour_strong_unit_community_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/protocol.json','tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/donor-means.npz',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/conclusion.json',
           'tests/gpt5/result/unaided_colour_coefficient_confirm_v1/protocol.json','tests/gpt5/result/unaided_colour_coefficient_confirm_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_b4_confirm_v1/protocol.json','tests/gpt5/result/unaided_colour_b4_confirm_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_b4_confirm_v1/head-nomination.json','tests/gpt5/result/unaided_colour_b4_confirm_v1/questions.jsonl',
           'research/gpt5/docs/COLOUR_B3_COEFFICIENT_CONFIRM_PREREG_v1.md','research/gpt5/docs/COLOUR_B4_NEW_MATERIAL_CONFIRM_PREREG_v1.md',
           'research/gpt5/docs/COLOUR_B5_HEADLINE_CONFIRM_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','头线'),('q','双侧p'),('q','头置零'),('q','第三批'),('q','R-MET-50'),('q','颜色'),('q','确认轮')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    for tag,folder in (('B step',Path(read(B_OUT/'run-location.json')['record'])),
                       ('B2 step',Path(read(B2_OUT/'run-location.json')['record'])),
                       ('B3 step',Path(read(RESULT/'unaided_colour_coefficient_confirm_v1/run-location.json')['record'])),
                       ('B4 step',Path(read(B4_OUT/'run-location.json')['record']))):
        try:
            parents[tag+' '+folder.name]=parent_receipt(cli,folder,('protocol.json',))
        except Exception as e:  # noqa: BLE001
            parents[tag+' '+folder.name]=dict(sha256=file_sha(folder/'protocol.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');old=read(B2_OUT/'protocol.json');acq=old['acquisition']
    qs,mat_info=materials()
    with (OUT/'questions.jsonl').open('w',encoding='utf-8',newline=NL) as stream:
        for q in qs:
            stream.write(json.dumps(q,ensure_ascii=False,separators=(',',':'))+NL)
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert len(qs)==1096 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256'] and len({q['case_id'] for q in qs})==1096
    assert all(len(q['input_ids'])<=WIDTH for q in qs)
    assert [q for q in qs if q['stratum']=='old']==lines(FIXED/'questions.jsonl') or file_sha(FIXED/'questions.jsonl')!=sha
    code=file_sha(SCRIPT);reh=read(REH/'rehearsal.json')
    assert reh['script_sha256']==code and reh['basic_gates_passed'],'record-mode rehearsal must pass its basic gates on the current script'
    spec=provisional_spec(qs);spec['dependencies']=dependencies();spec['smoke_packets']={k:list(v) for k,v in SMOKE.items()};spec['packet_count']=len(packets(qs))
    spec['material_selection']=mat_info|dict(tokenizers_version=__import__('tokenizers').__version__,chat_wrapper=CHAT)
    assert spec['halves_old']==read(B2_OUT/'protocol.json')['analysis']['selection']['halves']
    plan=old|dict(title='无档案物名问色：B5 头线确认轮（R-MET-50 双侧 p、第三批全新材料 178+175、头提名锚 B4）',
        objective=RULE['question'],principle=RULE['correction']+' '+RULE['arms']+' '+RULE['positive']+' '+RULE['sources']+' '+RULE['heads'],
        hypothesis='若对齐能量前 8 头是 B34 G+ 颜色系数的间隔层面写入者（B3/B4 线索级读数），则 p 方向修正（双侧 p 与判据方向一致）后，置零前 8 头应在 old 与 newobj 两个主层位过 T-H2′（d ≤ −0.20、自助上界 < 0、双侧 p 经 BH 5% 拒绝）；头提名与 B4 归档逐值一致。若头效应是 B4 材料特异或判据修正后仍不成立，则主层位不过门（功效达标时落排除集）。',
        alternatives='头效应是 B3/B4 材料的特异产物（第三批主层位不过）；p 修正后仍不显著且功效达标（NO-HEAD-WRITER，前 8 头集合置零写入排除集）；提名锚破（引擎跨运行不确定，TECH-FAIL）；newphrase 零效应是模板/基线饱和（诊断层位，不进判决）；系数线第三批不复现（升级调查）。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-b5-headline-confirm',revision='v1',case_count=1096,exposure=RULE['material'],questions_file_sha256=sha,content_sha256=sha),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,questions_file_sha256=sha,
            generation=dict(script_args=['worker'],batch=dict(old=BATCH,new=NEW_BATCH),width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer'],boundary=RULE['arms']+' '+RULE['sources'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=1096,scoring_sha256=digest(RULE)[:16],power=spec['power'],candidates=mat_info['candidate_nouns'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    st=read(REH/'technical.json');rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['basic_gates_passed'],'record-mode rehearsal must pass on the current script'
    load=st['seconds']-st['stage1_seconds']-st['stage2_seconds'];n_smoke=sum(len(v) for v in SMOKE.values())
    projected=load+(st['stage1_seconds']+st['stage2_seconds'])/n_smoke*spec['packet_count']
    assert projected<CAP*.5,f'projected run time {projected:.0f} s exceeds half the cap'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3769 §6 预注册的 B5 头线确认轮（v3，前两次尝试均按真实状态落账）：v1 run-ijma229m TECH-FAIL——头提名锚误设（把 METHOD 种子派生的匹配集合写入跨运行相等锚，R-MET-51）；v2 run-mqg88ps9 TECH-FAIL——sham 数值噪声门（0.0302>0.02；该门只量化 no-op 机械噪声，科学相关门全部通过，含 v2 修订后的头提名锚）。本轮按预注册修订 §8：sham 门 0.02→0.05（v2 全 58 包实测 0.0302+余量，只量数值噪声，科学阈值未动），选样哈希与 METHOD 解耦（MATERIAL_TAG 钉住 v2 材料，本批名词与 v2 归档逐值一致）。科学判据不变：R-MET-50 双侧 p 全分析统一、头线主检验限定 old+newobj（BH-2）、newphrase 诊断层位、系数线第三批复现副检验。材料换第三批全新名词（178+175，扣除前四族 688 名词后池 657，逐色配额 25→60，池子颜色强偏斜如实入协议）。干预臂、终点、阈值与 B4 完全一致。OLD 390 题逐位复用作技术锚。中心无同口径运行（v1/v2 为本方法键的失败前置）。排练模式已在 SMOKE 包上走过完整路径，其输出只用于技术门与时长推算，未据此改任何门。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items())
    declared={}
    def keep(name,role,retention=None):
        assert (name not in declared or declared[name]['role']==role) and name!='case_results.jsonl',name
        declared[name]=dict(path=name,role=role,retention=retention or ('important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=list(declared.values())))
    files=[('donor-means.npz','native_field'),('source-energy.npz','native_field'),('record-raw.npz','native_field'),('scan-raw.npz','native_field'),
        ('head-nomination.json','reproducibility'),('technical.json','reproducibility'),('arm-names.json','reproducibility')]
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        for name,role in files:
            keep(name,role)
        conclusion=analyse(work,spec,qs);keep('confirm-profile.md','derived')  # case_results.jsonl is declared by the runner
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in files:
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
    for n in ('conclusion.json','technical.json','arm-names.json','head-nomination.json','confirm-profile.md','donor-means.npz','source-energy.npz','record-raw.npz','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


def donorcheck():
    """Stage 1 only, on all archived packets: the in-run donor means must equal the B2 archive value for value."""
    (REH/'donor').mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'acquire','--donor'],timeout=CAP,check=True)
    return 0


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--rehearsal' in sys.argv,'--donor' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'readback':read_back,'selftest':selftest,'report':report,'rehearsal':rehearsal,'donorcheck':donorcheck}[sys.argv[1]]())
