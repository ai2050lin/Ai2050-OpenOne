"""Step B2: parameter-level localisation of the T2 strong-unit groups at the answer position (write side, keys, coefficient swap)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import NormalDist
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
import unaided_colour_strong_unit_community as b

lines=b.lines
J=b.J
sha8=b.sha8
effect=b.effect
bh=b.bh
RESULT=b.RESULT
FIXED=b.FIXED
A_OUT=b.A_OUT
B_OUT=b.OUT
V1_OUT=RESULT/'unaided_colour_unit_parameter_swap_v1'
B_SCRIPT=b.SCRIPT
OUT=RESULT/'unaided_colour_unit_parameter_swap_v2'
REH=REPO/'tests/gpt5_temp/unaided_colour_unit_parameter_swap_rehearsal_v2'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-unit-parameter-swap.v2'
RUN='unaided-colour-unit-parameter-swap-v2'
G0=27
U_LAYERS=list(range(27,38))
F_LAYERS=list(range(27,40))
WIDTH=b.WIDTH
LAYERS=b.LAYERS
NEURONS=b.NEURONS
CAP=b.CAP
SEED=2026120302
BOOT=2000
COLORS=b.COLORS
GTYPES=b.GTYPES
POS=('green','gray')
COND4=('own','rival','third','mixed')
COND3=('own','rival','third')
COND2=('rival','third')
AL_COND=('rival','third','mixed')
SELF=33
SHAM=b.SHAM
SMOKE_PACKETS=b.SMOKE_PACKETS
MIN_DONOR=3
PERM=200
NULL_DRAWS=200
TH=dict(d=.20,pts=.10,sham=.01,traction=.25,alpha=.05,min_donor=MIN_DONOR)
HALF={'A':0,'B':1}
RULE=dict(
 question='B 步过 T2 的单元组里，颜色写在值向量（写入方向）、键（读出方向）还是激活系数上？把留出题的激活换成另一颜色的平均激活，胜出颜色是否跟着换？',
 material='与 A、B 步同一归档的 390 道无档案问色题（195 物体×2 问法，固定 12×64 布局）。单元组、匹配组、常开集、物体对半切分全部沿用 B 步归档提名，B2 不重新提名。全部材料已开放，不是盲测；单模型 Qwen3-14B 单快照。',
 write='值侧：单元集 S 的净写入 W=Σ A_i v_i（v_i 为 down_proj 第 i 列），投影到语言模型头中十一色词各行（逐色求和），预测色 = 投影最大的颜色，与本题基线胜出色逐行比较。对照一为同层同数量的三个匹配组，对照二为把激活行在全部题间打乱 200 次。',
 keys='键侧（只作描述）：门控行与值列单位归一化后组内两两余弦均值；扣除候选池平均方向后重算（D15）。零分布为候选池随机同数量单元 200 次，只报零分布标准差倍数。',
 swap='系数侧：供体剖面 = 提名半全部题在答前位置的完整 MLP 激活向量按基线胜出色分类的平均，另有无色平均。接受者为留出半的题；own、rival、third 分别为本题基线胜出色、第二名、第三名。只替换目标单元集在这些行上的激活，其余行原样通过。',
 endpoints='选择终点：首 token 所属色（供体特异性 D1、D2）与 ΔM；格式终点：色词率；分布终点：全词表 KL（只报告）。判决只用 D1。',
 gates='技术门：基线与归档逐值相等；末批重复前向逐位相等；sham 最大 KL ≤0.01；自交换（单元集版、整向量版，B33）logits 与基线逐位相等；有牵引（整向量交换臂在留出行上的 |ΔM| 中位数至少一层 ≥0.25）。v2 为端点映射修复后的重跑：首 token 须先映射到颜色序号（v1 把词表 id 与颜色序号直接比较，供体特异性恒为 0，其判决作废）；正式运行的扫描数据须与 v1 逐值相等。正对照：整向量交换在 B38 或 B39 过 D1。任一不过即判技术门未过，不作科学判定。',
 criteria='T-S：D1=[rival 供体下首 token=rival 色]−[third 供体下首 token=rival 色]，物体层 d=均值/标准差 ≥0.20、按物体整群自助 95% 下界 >0、28 个主检验内 BH 5%；只统计 rival、third 两色在提名半各有 ≥3 道题的行。T-SM：组的 D1 减三个匹配组 D1 的平均，d ≥0.20、下界 >0、BH 5%。常开集（11 层）、整向量（13 层）各成一家族。T-W：净写入预测色与基线胜出色的一致率比匹配组高 ≥10 个百分点且下界 >0，且比置换均值高 ≥10 个百分点，BH 5%。',
 verdict='COEFFICIENT-COLOUR：至少一个组同时过 T-S、T-SM，进入 C 并以这些组的系数写入为目标。BASE-COEFFICIENT：无组过门，但常开集或 B27–B37 整向量过 D1，进入 C 并改以宽目标。NOT-IN-COEFFICIENT：以上皆无而正对照过，转方向级并进入 C。POWER-INSUFFICIENT：以上皆无而功效不达标，进入 C 但子路线不进排除集。TECH-FAIL：技术门或正对照未过，修量具不判。判决后不调阈值。',
 scope='只干预答前位置；供体是类平均剖面，个体信息被平均掉，own 臂的损伤用来判断平均剖面的代表性。过门只说明系数随颜色变且被下游读取，不证明这些单元存储颜色。')

def d_power(d,n):
    pw=float(NormalDist().cdf(d*np.sqrt(n)-NormalDist().inv_cdf(.95)))
    return dict(d=d,n=int(n),power=round(pw,3),mde=round(float((NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.8))/np.sqrt(n)),4),ok=bool(pw>=.8))


def provisional_spec(qs):
    s=b.provisional_spec(qs)
    s.update(thresholds=TH,unit_layers=U_LAYERS,full_layers=F_LAYERS,seed=SEED,bootstrap=BOOT,permutations=PERM,null_draws=NULL_DRAWS,
        conds=dict(group=COND4,group_other=COND3,matched=COND2,always=AL_COND),pos_groups=POS,min_donor=MIN_DONOR,
        power_d=d_power(TH['d'],195),rules=RULE)
    return s


def nomination():
    return read(B_OUT/'nomination.json')


def unit_sets(nom):
    """Per layer: the sorted union of every unit set B2 touches (groups, matched sets, always sets, positive-control sets)."""
    out={}
    for x in F_LAYERS:
        out[str(x)]=sorted({int(u) for _,s,_ in eval_sets(nom,x) for u in s})
    return out


def eval_sets(nom,x):
    """(tag, units, fold) for every set evaluated at layer x."""
    sets=[]
    if x in U_LAYERS:
        for f in ('0','1'):
            L=nom[f]['layers'][str(x)]
            for g in GTYPES:
                sets.append((f'{f}:{g}',[int(u) for u in L['groups'][g]],f))
                for d in range(3):
                    sets.append((f'{f}:{g}{d}',[int(u) for u in L['matched'][f'{g}{d}']],f))
            sets.append((f'{f}:al',[int(u) for u in L['always']],f))
    else:
        for f in ('0','1'):
            for g in POS:
                sets.append((f'{f}:pos:{g}',[int(u) for u in nom[f]['pos'][g]['units']],f))
                for d,m in enumerate(nom[f]['pos'][g]['matched']):
                    sets.append((f'{f}:pos:{g}{d}',[int(u) for u in m],f))
    return sets


def candidates():
    """Candidate pool per layer: union over all archived questions of B's strongest 7.8%."""
    with np.load(B_OUT/'grad-raw.npz',allow_pickle=False) as z:
        pool=z['pool']
    return {str(x):np.unique(pool[:,x-G0]) for x in F_LAYERS}


def arm_specs(nom):
    """(name, start layer, kind, donor condition, units, fold). Rows outside the held-out half pass through unchanged."""
    arms=[]
    for f in ('0','1'):
        for x in U_LAYERS:
            L=nom[f]['layers'][str(x)]
            for g in GTYPES:
                for c in (COND4 if g=='gp' else COND3):
                    arms.append((f'sw:{c}:{x}:{g}:{f}',x,'units',c,L['groups'][g],f))
                for d in range(3):
                    for c in COND2:
                        arms.append((f'sw:{c}:{x}:{g}{d}:{f}',x,'units',c,L['matched'][f'{g}{d}'],f))
            for c in AL_COND:
                arms.append((f'sw:{c}:{x}:al:{f}',x,'units',c,L['always'],f))
        for x in F_LAYERS:
            for c in COND4:
                arms.append((f'sw:{c}:{x}:full:{f}',x,'full',c,None,f))
        for g in POS:
            for c in COND4:
                arms.append((f'pos:{g}:{c}:{f}',39,'units',c,nom[f]['pos'][g]['units'],f))
    arms+=[(f'sham@{x}',x,'none',None,None,None) for x in SHAM]
    assert len({a[0] for a in arms})==len(arms)
    return arms


def arm_names(nom):
    return ['base']+[a[0] for a in arm_specs(nom)]


def arm_name(cond,x,tag,f):
    return f'{tag}:{cond}:{f}' if tag.startswith('pos:') else f'sw:{cond}:{x}:{tag}:{f}'


def apply_rep(a,rep):
    """Replace activations on held-out rows only: rep=(kind, unit index tensor or None, values, held mask)."""
    kind,units,values,held=rep
    if not bool(held.any()):
        return a
    a=a.clone();idx=held.nonzero()[:,0]
    if kind=='full':
        a[idx]=values[idx].to(a.dtype)
    else:
        a[idx[:,None],units[None,:]]=values[idx].to(a.dtype)
    return a


def path3(model,layer,h,K,V,ang,vis,rep=None):
    """One block for the answer position only (baseline prefix K/V plus this position's own Q/K/V), with optional activation replacement."""
    t=model.t
    q1,k1,v1=model.qkv(layer,h[:,None],ang)
    kk=t.cat((K[:,:,:-1],k1),2);vv=t.cat((V[:,:,:-1],v1),2)
    post=h[:,None]+layer.self_attn.o_proj(model.attention(layer,q1,kk,vv,vis).reshape(h.shape[0],1,-1))
    hd=layer.post_attention_layernorm(post)
    a=(layer.mlp.act_fn(layer.mlp.gate_proj(hd))*layer.mlp.up_proj(hd))[:,0]
    if rep is not None:
        a=apply_rep(a,rep)
    return (post+layer.mlp.down_proj(a)[:,None])[:,0],a,hd


def coherence(Wn,sets,cand,rng):
    """Within-set mean pairwise cosine of unit-normalised rows, raw and after removing the pool's common direction; null = random same-size subsets."""
    import torch as t
    dev=Wn.device
    Kc=Wn[t.tensor(np.asarray(cand),device=dev)]
    m=Kc.mean(0);m=m/m.norm()
    def coh(x):
        return float(((x.sum(0).norm()**2-x.shape[0])/(x.shape[0]*(x.shape[0]-1))))
    def resid(x):
        return t.nn.functional.normalize(x-(x@m)[:,None]*m,dim=-1)
    null={}
    for s in sorted({len(u) for _,u,_ in sets}):
        v=[coh(resid(Kc[t.tensor(rng.choice(len(cand),size=s,replace=False),device=dev)])) for _ in range(NULL_DRAWS)]
        null[str(s)]=dict(mean=round(float(np.mean(v)),5),sd=round(float(np.std(v)),5))
    out={}
    for tag,u,f in sets:
        x=Wn[t.tensor(u,device=dev)];raw=coh(x);r=coh(resid(x));n=null[str(len(u))]
        out[tag]=dict(size=len(u),fold=f,raw=round(raw,5),resid=round(r,5),z=round((r-n['mean'])/max(n['sd'],1e-9),2))
    return dict(candidates=int(len(cand)),null=null,sets=out)


def record(model,packet,spec,choices,archived,repeat,nom,cand,coh_done):
    """Stage A: base sweep recording per-layer answer-position activations by winner colour (donor means), unit-set write projections and weight coherence."""
    import torch as t
    from real_object_color_atlas import logits_info
    tick=monotonic();n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    half=[spec['halves'][q['family_id']] for q in rows]
    U=spec['units_by_layer'];sets={x:eval_sets(nom,x) for x in F_LAYERS}
    ids=[i for c in choices for i in c]
    E=model.model.lm_head.weight[t.tensor(ids,device='cuda')].float()
    acts=[];P={};FULL=[];coh={};selfs={};timing=dict();rng=np.random.default_rng(spec['seed']+11)
    def on_layer(x,layer,hin,Ks,Vs,ang,vis):
        if x<G0:
            return
        out,a,hd=path3(model,layer,hin[x],Ks[x],Vs[x],ang,vis)
        acts.append(a.to(t.float32).cpu().numpy())
        u=t.tensor(U[str(x)],device='cuda');pos={int(v):i for i,v in enumerate(U[str(x)])}
        au=a[:,u].float();t0=monotonic()
        Q=E@layer.mlp.down_proj.weight[:,u].float()
        P[str(x)]=np.concatenate([(au[:,[pos[int(v)] for v in s]]@Q[:,[pos[int(v)] for v in s]].T).to(t.float16).cpu().numpy()[:,None,:] for _,s,_ in sets[x]],1)
        FULL.append(((a.float()@layer.mlp.down_proj.weight.float().T)@E.T).to(t.float16).cpu().numpy())
        timing['write']=timing.get('write',0.)+monotonic()-t0
        if not coh_done[0]:
            t0=monotonic();F=t.nn.functional
            coh[str(x)]=dict(keys=coherence(F.normalize(layer.mlp.gate_proj.weight.float(),dim=-1),sets[x],cand[str(x)],rng),
                values=coherence(F.normalize(layer.mlp.down_proj.weight.float().T,dim=-1),sets[x],cand[str(x)],rng))
            timing['coherence']=timing.get('coherence',0.)+monotonic()-t0
        if x==SELF:
            ones=t.ones(n,dtype=t.bool,device='cuda');su=t.tensor(U[str(SELF)],device='cuda')
            selfs['plain']=out
            selfs['units']=path3(model,layer,hin[x],Ks[x],Vs[x],ang,vis,('units',su,a[:,su],ones))[0]
            selfs['full']=path3(model,layer,hin[x],Ks[x],Vs[x],ang,vis,('full',None,a,ones))[0]
        elif x>SELF:
            for k in selfs:
                selfs[k]=path3(model,layer,selfs[k],Ks[x],Vs[x],ang,vis)[0]
    c,n_,Ks,Vs,hin,ang,vis=b.sweep(model,rows,on_layer)
    timing['sweep']=round(monotonic()-tick-timing.get('write',0.)-timing.get('coherence',0.),2)
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float();lp=bf.log_softmax(-1)
    S0=logits_info(base,choices).cpu().numpy();top0=bf.argmax(-1).cpu().numpy()
    win=S0.argmax(1);tmp=S0.copy();tmp[np.arange(n),win]=-np.inf;rival=tmp.argmax(1);tmp[np.arange(n),rival]=-np.inf;third=tmp.argmax(1)
    classes=np.stack([win,rival,third],1).astype(np.int16)
    sums=np.zeros((len(F_LAYERS),11,2,NEURONS),np.float32);cnt=np.zeros((11,2),np.int64)
    for i in range(n):
        w=int(win[i]);h=HALF[half[i]];cnt[w,h]+=1
        for li in range(len(F_LAYERS)):
            sums[li,w,h]+=acts[li][i]
    sp=model.logits(selfs['plain'].cuda());su=model.logits(selfs['units'].cuda());sf=model.logits(selfs['full'].cuda())
    info=dict(n=n,timing={k:round(v,2) for k,v in timing.items()},archive_exact=int(sum(S0[i].tolist()==archived[keys[i]]['scores'][0] and int(top0[i])==archived[keys[i]]['top'][0] for i in range(n))),
        self_units_equal=bool(t.equal(su,sp)),self_full_equal=bool(t.equal(sf,sp)),self_max_abs=float(max((su.float()-sp.float()).abs().max(),(sf.float()-sp.float()).abs().max())),
        path_vs_base_max_abs=float((sp.float()-bf).abs().max()))
    if repeat:
        c2=b.prev.setup(model,rows)
        for x in range(LAYERS):
            with model.block(x) as layer:
                b.prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(classes=classes,sums=sums,cnt=cnt,P=P,full=FULL,coh=coh,info=info,base_scores=S0,base_top=top0.astype(np.int64),
        base_prob=lp.gather(1,t.tensor(top0.astype(np.int64),device='cuda')[:,None])[:,0].exp().cpu().numpy())


def swap(model,packet,spec,choices,archived,nom,classes,repeat):
    """Stage C: base sweep plus every swap arm on the answer position."""
    t=model.t;n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    half=[spec['halves'][q['family_id']] for q in rows]
    held={f:t.tensor([half[i]==nom[f]['held_out'] for i in range(n)],device='cuda') for f in ('0','1')}
    M=spec['donor_means'];cond_cls={'own':0,'rival':1,'third':2,'mixed':11}
    arms=[dict(name=nm,start=st,kind=k,cond=c,units=u,fold=f,state=None,rep=None) for nm,st,k,c,u,f in arm_specs(nom)]
    state=dict(passes=0)
    def on_layer(x,layer,hin,Ks,Vs,ang,vis):
        for br in arms:
            if x>=br['start']:
                if br['start']==x:
                    br['state']=hin[x]
                    if br['fold'] is not None:
                        ci=cond_cls[br['cond']];rc=classes[:,ci] if ci<3 else np.full(n,11)
                        vals=M[x-G0][rc,HALF[nom[br['fold']]['nominated_on']]]
                        if br['units'] is not None:
                            vals=vals[:,br['units']]
                        br['rep']=(br['kind'],None if br['units'] is None else t.tensor(br['units'],device='cuda'),t.tensor(vals,device='cuda'),held[br['fold']])
                br['state']=path3(model,layer,br['state'],Ks[x],Vs[x],ang,vis,br['rep'])[0]
                state['passes']+=1
    c,n_,Ks,Vs,hin,ang,vis=b.sweep(model,rows,on_layer)
    names=arm_names(nom);assert names==['base']+[br['name'] for br in arms]
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float();lp=bf.log_softmax(-1);top0=bf.argmax(-1);bt=bf.gather(1,top0[:,None])[:,0]
    def summ(lg):
        lf=lg.float();lq=lf.log_softmax(-1)
        return (t.stack([lf[:,ids].logsumexp(-1) for ids in choices],-1).cpu().numpy(),lf.argmax(-1).cpu().numpy().astype(np.int64),
            lq.gather(1,top0[:,None])[:,0].exp().cpu().numpy(),(lp.exp()*(lp-lq)).sum(-1).cpu().numpy(),(lf.gather(1,top0[:,None])[:,0]-bt).cpu().numpy())
    cols=[summ(base)]+[summ(model.logits(br['state'].cuda())) for br in arms]
    S,TOP,PROB,KL,DT=(np.stack(x) for x in zip(*cols))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info=dict(n=n,passes=state['passes'],archive_exact=int(sum(S[0,i].tolist()==archived[keys[i]]['scores'][0] and int(TOP[0,i])==archived[keys[i]]['top'][0] for i in range(n))),
        sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))
    if repeat:
        c2=b.prev.setup(model,rows)
        for x in range(LAYERS):
            with model.block(x) as layer:
                b.prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=PROB,kl=KL.astype(np.float32),dtop=DT.astype(np.float32))

def colour_index(TOP,choices):
    """Colour index of the first token (-1 when it is not one of the eleven colour words). TOP stores vocabulary ids."""
    TC=np.full(TOP.shape,-1,np.int64)
    for ci,ids in enumerate(choices):
        TC[np.isin(TOP,np.asarray(ids,dtype=TOP.dtype))]=ci
    return TC


def swap_test(ctx,x,tag):
    """Donor specificity of one swap target at one layer: D1=[rival donor -> rival colour]-[third donor -> rival colour]."""
    th=ctx['th'];riv=ctx['classes'][:,1];thi=ctx['classes'][:,2]
    ok=(ctx['counts'][riv,ctx['nomh']]>=th['min_donor'])&(ctx['counts'][thi,ctx['nomh']]>=th['min_donor'])
    pick=ctx['pick'];Tr=pick(ctx['TC'],'rival',x,tag);Tt=pick(ctx['TC'],'third',x,tag)
    D1=(Tr==riv).astype(float)-(Tt==riv).astype(float);D2=(Tt==thi).astype(float)-(Tr==thi).astype(float)
    Mr=pick(ctx['DM'],'rival',x,tag);Mt=pick(ctx['DM'],'third',x,tag)
    run=lambda v,e=1.:effect(np.where(ok,v*e,0.),ctx['obj'],ctx['draws'],ok)
    conds=[c for c in COND4 if arm_name(c,x,tag,'0') in ctx['names']];den=max(int(ok.sum()),1)
    has=bool(ok.any())
    has=bool(ok.any())
    return dict(n=int(ok.sum()),D1=run(D1),D2=run(D2),margin=run(Mr-Mt,-1.),
        rate=dict(rr=round(float(((Tr==riv)&ok).sum()/den),4),tr=round(float(((Tt==riv)&ok).sum()/den),4),
            tt=round(float(((Tt==thi)&ok).sum()/den),4),rt=round(float(((Tr==thi)&ok).sum()/den),4)),
        dm_med={c:round(float(np.median(np.abs(pick(ctx['DM'],c,x,tag)[ok]))),3) if has else None for c in conds},
        kl_med={c:round(float(np.median(pick(ctx['KL'],c,x,tag)[ok])),4) if has else None for c in conds},
        colour_rate={c:round(float(pick(ctx['CW'],c,x,tag)[ok].mean()),4) if has else None for c in conds})


def pof(p):
    """p-value for BH: None -> 1; an exact 0.0 must stay 0.0 (0.0 is falsy in Python)."""
    return 1. if p is None else float(p)


def pass_d(e,th,rej=True):
    return bool(e['d'] is not None and e['d']>=th['d'] and e['lo'] is not None and e['lo']>0 and rej)


def decide(groups,always,full,tech_ok,pos_ok,power_ok,formal):
    both=[k for k,g in groups.items() if g['T-S'] and g['T-SM']]
    wide=[k for k,v in always.items() if v['pass']]+[f'B{x}:full' for x in U_LAYERS if full.get(f'B{x}:full',{}).get('pass')]
    if not formal:v='技术门未过（试跑）'
    elif not tech_ok:v='TECH-FAIL（技术门）'
    elif not pos_ok:v='TECH-FAIL（正对照）'
    elif both:v='COEFFICIENT-COLOUR'
    elif wide:v='BASE-COEFFICIENT'
    elif not power_ok:v='POWER-INSUFFICIENT'
    else:v='NOT-IN-COEFFICIENT'
    nxt={'COEFFICIENT-COLOUR':'C：定位给这些单元写系数的检索算子','BASE-COEFFICIENT':'C：改以宽目标（常开集或整向量剖面）做',
        'NOT-IN-COEFFICIENT':'转方向级并进入 C；答前位置 MLP 系数交换子路线写入排除集，禁止再开',
        'POWER-INSUFFICIENT':'进入 C；记功效不足，子路线不进排除集'}.get(v,'修量具，不判')
    return dict(verdict=v,coefficient_colour=both,write_only=[k for k,g in groups.items() if g['T-W'] and not (g['T-S'] and g['T-SM'])],wide=wide,
        exclude_subroute=v=='NOT-IN-COEFFICIENT',next_step=nxt)


def analyse(work,spec,qs):
    work=Path(work)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    with np.load(work/'record-raw.npz',allow_pickle=False) as z:
        rec={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');nom=read(work/'b-nomination.json');coh=read(work/'coherence.json');th=spec['thresholds']
    formal=len(qs)==390
    assert names==arm_names(nom) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]==rec['case_ids'].tolist()
    S=raw['scores'].transpose(1,0,2).astype(np.float32);KL=raw['kl'].transpose(1,0).astype(np.float32)
    TOP=raw['top'].astype(np.int64).transpose(1,0);PROB=raw['prob'].transpose(1,0).astype(np.float32)
    C,A=KL.shape;ar=np.arange(C);idx=lambda nm:names.index(nm)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1);Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None]
    cids=np.array(sorted(set(sum(spec['choices'],[]))));TC=colour_index(TOP,spec['choices']);CW=(TC>=0).astype(float)
    half=[spec['halves'][q['family_id']] for q in qs];fold=np.array([0 if nom['0']['held_out']==h else 1 for h in half])
    nomh=np.array([HALF[nom[str(f)]['nominated_on']] for f in fold])
    fam=np.array([q['family_id'] for q in qs]);objects=sorted(set(fam));members=[np.flatnonzero(fam==f) for f in objects];F=len(objects)
    flat=np.concatenate(members);owner=np.concatenate([np.full(len(m),j) for j,m in enumerate(members)]);cnt=np.bincount(owner,minlength=F)
    off=np.concatenate(([0],np.cumsum(cnt)[:-1]));rng=np.random.default_rng(spec['seed'])
    ob=rng.integers(0,F,size=(spec['bootstrap'],F))
    draws=flat[off[ob]+(rng.random(ob.shape)*cnt[ob]).astype(np.int64)]  # whole objects, one uniformly drawn frame each
    def obj(X):
        return np.bincount(owner,weights=X.astype(np.float64),minlength=F)/cnt
    pick=lambda X,c,x,tag:np.where(fold==0,X[:,idx(arm_name(c,x,tag,'0'))],X[:,idx(arm_name(c,x,tag,'1'))])
    ctx=dict(th=th,classes=rec['classes'].astype(np.int64),counts=rec['counts'],nomh=nomh,pick=pick,TC=TC,DM=DM,KL=KL,CW=CW,obj=obj,draws=draws,names=names)
    # --- coefficient swap ---
    groups={};bh1={};bhm={};always={};full={};pos={}
    for x in U_LAYERS:
        for g in GTYPES:
            r=swap_test(ctx,x,g);m=[swap_test(ctx,x,f'{g}{d}')['D1'] for d in range(3)]
            riv=ctx['classes'][:,1];thi=ctx['classes'][:,2];ok=(rec['counts'][riv,nomh]>=th['min_donor'])&(rec['counts'][thi,nomh]>=th['min_donor'])
            D1=(pick(TC,'rival',x,g)==riv).astype(float)-(pick(TC,'third',x,g)==riv).astype(float)
            MD=[(pick(TC,'rival',x,f'{g}{d}')==riv).astype(float)-(pick(TC,'third',x,f'{g}{d}')==riv).astype(float) for d in range(3)]
            em=effect(np.where(ok,D1-np.mean(MD,0),0.),obj,draws,ok)
            groups[f'B{x}:{g}']=dict(D1=r['D1'],D2_d=r['D2']['d'],D2_lo=r['D2']['lo'],margin_d=r['margin']['d'],margin_lo=r['margin']['lo'],SM=em,
                rate=r['rate'],dm_med=r['dm_med'],colour_rate=r['colour_rate'],kl_med=r['kl_med'])
            bh1[f'B{x}:{g}']=pof(r['D1']['p']);bhm[f'B{x}:{g}']=pof(em['p'])
        always[f'B{x}:al']=swap_test(ctx,x,'al')
    for x in F_LAYERS:
        full[f'B{x}:full']=swap_test(ctx,x,'full')
    for g in POS:
        pos[g]=swap_test(ctx,39,f'pos:{g}')
    r1=bh(list(bh1.values()),th['alpha']);rm=bh(list(bhm.values()),th['alpha'])
    for k,rej1,rejm in zip(groups,r1,rm):
        groups[k]['T-S']=pass_d(groups[k]['D1'],th,rej1);groups[k]['T-SM']=pass_d(groups[k]['SM'],th,rejm)
    ra=bh([pof(always[k]['D1']['p']) for k in always],th['alpha']);rf=bh([pof(full[k]['D1']['p']) for k in full],th['alpha'])
    for k,rej in zip(always,ra):
        always[k]['pass']=pass_d(always[k]['D1'],th,rej)
    for k,rej in zip(full,rf):
        full[k]['pass']=pass_d(full[k]['D1'],th,rej)
    pos_ok=any(full[f'B{x}:full']['D1']['d'] is not None and full[f'B{x}:full']['D1']['d']>=th['d'] and (full[f'B{x}:full']['D1']['lo'] or 0)>0 for x in (38,39))
    # --- write side ---
    ids=[i for c in spec['choices'] for i in c];col=np.repeat(np.arange(len(spec['colors'])),[len(c) for c in spec['choices']]);prng=np.random.default_rng(spec['seed']+7)
    perms=[prng.permutation(C) for _ in range(spec['permutations'])];write={};bhwa={}
    for x in F_LAYERS:
        Pw=rec[f'P{x}'].astype(np.float32);tags=coh['set_tags'][str(x)];assert tags==[s[0] for s in eval_sets(nom,x)]
        pred=np.stack([Pw[...,col==c].sum(-1) for c in range(len(spec['colors']))],-1).argmax(-1)
        pf=np.stack([rec[f'full{x}'].astype(np.float32)[:,col==c].sum(-1) for c in range(len(spec['colors']))],-1).argmax(-1)
        agree={t:(pred[:,i]==win).astype(float) for i,t in enumerate(tags)};perm={t:float(np.mean([(pred[pr,si]==win).mean() for pr in perms])) for si,t in enumerate(tags)}
        write[f'B{x}:full']=dict(agree=round(float(obj(pf==win).mean()),4))
        for si,t in enumerate(tags):
            write[f'B{x}:{t}']=dict(agree=effect(agree[t],obj,draws,fold==int(tags[si][0]))['mean'],perm=round(perm[t],4))
        row=lambda base_:np.where(fold==0,agree["0:"+base_],agree["1:"+base_])
        if x in U_LAYERS:
            for g in GTYPES:
                ag=row(g);am=np.mean([row(f'{g}{d}') for d in range(3)],0);e=effect(ag-am,obj,draws)
                groups[f'B{x}:{g}']['W']=dict(agree=round(float(obj(ag).mean()),4),matched=round(float(obj(am).mean()),4),perm=round(float(np.mean([perm[f'{f}:{g}'] for f in ('0','1')])),4),effect=e)
                bhwa[f'B{x}:{g}']=pof(e['p'])
    rw=bh(list(bhwa.values()),th['alpha'])
    for k,rej in zip([k for k in groups if 'W' in groups[k]],rw):
        w=groups[k]['W'];groups[k]['T-W']=bool(w['effect']['mean'] is not None and w['effect']['mean']>=th['pts'] and w['effect']['lo'] is not None and w['effect']['lo']>0 and w['agree']-w['perm']>=th['pts'] and rej)
    # --- gates ---
    trac=max(float(np.median(np.abs(pick(DM,c,x,'full')))) for x in F_LAYERS for c in COND4)
    tech_ok=bool(tech['archive_exact']==tech['archive_total'] and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'] and tech['self_units_equal'] and tech['self_full_equal'] and trac>=th['traction'] and (tech.get('reproduction_equal') is True or not formal))
    power_ok=bool(spec['power_d']['ok'])
    verdict=decide(groups,always,full,tech_ok,pos_ok,power_ok,formal)
    slim=lambda e:{k:v for k,v in e.items() if k in ('n','objects','mean','d','lo','hi','p')}
    conclusion=dict(schema='unaided-colour-unit-parameter-swap.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in tech.items() if k!='per_packet'}|dict(traction=round(trac,4)),technical_passed=tech_ok,positive_control_passed=bool(pos_ok),
        base=dict(cases=C,objects=F,colour_rate=round(float(CW[:,0].mean()),4),median_margin=round(float(np.median(Mb)),4),
            winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},donor_counts=rec['counts'].tolist()),
        power=dict(d=spec['power_d'],binary=spec['power'],power_ok=power_ok),verdict=verdict,
        groups={k:v|dict(D1=slim(v['D1']),SM=slim(v['SM']),W=v['W']|dict(effect=slim(v['W']['effect'])) if 'W' in v else None) for k,v in J(groups).items()},
        always={k:v|dict(D1=slim(v['D1'])) for k,v in J(always).items()},full={k:v|dict(D1=slim(v['D1'])) for k,v in J(full).items()},
        positive_control=J({g:dict(D1=slim(pos[g]['D1']),rate=pos[g]['rate'],dm_med=pos[g]['dm_med']) for g in POS}),
        write=J({k:v for k,v in write.items() if k.endswith('full') or k[-1] not in '0123456789' or k.endswith(':al')}),
        gpu_seconds=tech['seconds'],synthetic=False)
    assert len(json.dumps(conclusion,ensure_ascii=False).encode('utf-8'))<60000,'conclusion must stay under the 64 KB archive limit'
    profile=['# 参数级定位：值方向、键、系数交换（答前位置，单元组沿用 B 步提名，按物体交叉拟合）','',
        '|层|对象| rival 供体→rival 色 | third 供体→rival 色 | third 供体→third 色 | D1 均值 [95%]|d|T-S|组−匹配 d [下界]|T-SM|T-W 一致率/匹配/置换|T-W|','|---|---|---|---|---|---|---|---|---|---|---|']
    rows_=[(x,g) for x in U_LAYERS for g in GTYPES]+[(x,'al') for x in U_LAYERS]+[(x,'full') for x in F_LAYERS]
    for x,tag in rows_:
        r=groups[f'B{x}:{tag}'] if tag in GTYPES else (always[f'B{x}:al'] if tag=='al' else full[f'B{x}:full'])
        e=r['D1'];rt=r['rate'];ps='过' if r.get('T-S',r.get('pass')) else '—'
        if tag in GTYPES:
            sm=f"{r['SM']['d']} [{r['SM']['lo']}]";tsm='过' if r['T-SM'] else '—';w=r['W'];wf=f"{w['agree']:.3f}/{w['matched']:.3f}/{w['perm']:.3f}";tw='过' if r['T-W'] else '—'
        else:
            sm=tsm=wf=tw='—'
        profile.append(f"|B{x}|{tag}|{rt['rr']:.3f}|{rt['tr']:.3f}|{rt['tt']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{ps}|{sm}|{tsm}|{wf}|{tw}|")
    (work/'parameter-swap-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (work/'case_results.jsonl').open('w',encoding='utf-8',newline=chr(10)) as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(v),4) for v in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
    save(work/'conclusion.json',conclusion)
    return conclusion

def acquire(rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    if rehearsal:
        packs=[p for i,p in enumerate(b.prev.packets(lines(FIXED/'questions.jsonl'))) if i in SMOKE_PACKETS]
        qs=[q for p in packs for q in p['rows']];dest=REH;dest.mkdir(parents=True,exist_ok=True);spec=provisional_spec(qs)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
        assert spec['halves']==b.halves(qs) and spec['expected_cases']==len(qs)
        packs=b.prev.packets(qs);dest=Path(os.environ['AI2050_TEST_WORK_DIR'])
    nom=nomination();U=unit_sets(nom)
    if rehearsal:
        spec['units_by_layer']=U
    else:
        assert spec['units_by_layer']==U,'archived nomination changed after freeze'
    cand=candidates();choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    start=monotonic();info1=[];info2=[]
    print(f'Loading BF16 engine; {len(packs)} packets; rehearsal={rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.no_grad():
        model=bounded_engine(Engine)()
        rep=None
        try:
            coh_done=[False];recs=[];sums=np.zeros((len(F_LAYERS),11,2,NEURONS),np.float32);cnt=np.zeros((11,2),np.int64)
            for index,packet in enumerate(packs):
                tick=monotonic();out=record(model,packet,spec,choices,archived,index==len(packs)-1,nom,cand,coh_done);coh_done[0]=True
                info=out['info']|dict(stage=1,packet=index,split=packet['split'],seconds=round(monotonic()-tick,2))
                info1.append(J(info));sums+=out['sums'];cnt+=out['cnt'];recs.append({k:out[k] for k in ('classes','P','full','coh')})
                print(json.dumps(J(info),ensure_ascii=False),flush=True)
                progress('record',index+1,len(packs),start,model)
            M=np.zeros((len(F_LAYERS),12,2,NEURONS),np.float32)
            for h in range(2):
                for c_ in range(11):
                    if cnt[c_,h]>0:
                        M[:,c_,h]=sums[:,c_,h]/cnt[c_,h]
                M[:,11,h]=sums[:,:11,h].sum(1)/max(int(cnt[:,h].sum()),1)
            spec['donor_means']=M
            np.savez_compressed(dest/'donor-means.npz',means=M,counts=cnt,colors=np.array(spec['colors']),layers=np.array(F_LAYERS))
            save(dest/'coherence.json',dict(layers={str(x):recs[0]['coh'][str(x)] for x in F_LAYERS},set_tags={str(x):[s[0] for s in eval_sets(nom,x)] for x in F_LAYERS},units_by_layer=U))
            save(dest/'b-nomination.json',nom)
            np.savez_compressed(dest/'record-raw.npz',classes=np.concatenate([o['classes'] for o in recs],0),counts=cnt,case_ids=np.array([q['case_id'] for q in qs]),
                **{f'P{x}':np.concatenate([o['P'][str(x)] for o in recs],0) for x in F_LAYERS},**{f'full{x}':np.concatenate([o['full'][li] for o in recs],0) for li,x in enumerate(F_LAYERS)})
            print(json.dumps(dict(donor_counts=cnt.tolist()),ensure_ascii=False),flush=True)
            coll={};names=None;done=0
            for index,packet in enumerate(packs):
                tick=monotonic();out=swap(model,packet,spec,choices,archived,nom,recs[index]['classes'],index==len(packs)-1)
                info=out['info']|dict(stage=2,packet=index,split=packet['split'],seconds=round(monotonic()-tick,2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),ms_per_pass=round(1000*(monotonic()-tick)/max(1,out['info']['passes']),2))
                info2.append(J(info));print(json.dumps(J(info),ensure_ascii=False),flush=True)
                assert names is None or names==out['names'];names=out['names']
                done+=out['scores'].shape[1]
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not rehearsal:
                    np.savez(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs[:done]]))
                progress('swap',index+1,len(packs),start,model)
            np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs]))
            save(dest/'arm-names.json',names)
            if not rehearsal:
                with np.load(V1_OUT/'scan-raw.npz',allow_pickle=False) as z1:
                    rep=bool(all(np.array_equal(np.concatenate(v,1),z1[k]) for k,v in coll.items()))
                print(json.dumps(dict(reproduction_equal=rep),ensure_ascii=False),flush=True)
        finally:
            model.close()
    reps=[x for x in info2 if 'repeat_equal' in x]
    summary=dict(packets=len(packs),rows=len(qs),seconds=round(monotonic()-start,1),stage1_seconds=round(sum(x['seconds'] for x in info1),1),
        stage2_seconds=round(sum(x['seconds'] for x in info2),1),archive_exact=sum(x['archive_exact'] for x in info1),archive_total=sum(x['n'] for x in info1),
        swap_archive_exact=sum(x['archive_exact'] for x in info2),repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
        sham_max_kl=max(x['sham_max_kl'] for x in info2),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in info2),
        self_units_equal=all(x['self_units_equal'] for x in info1),self_full_equal=all(x['self_full_equal'] for x in info1),self_max_abs=max(x['self_max_abs'] for x in info1),path_vs_base_max_abs=max(x['path_vs_base_max_abs'] for x in info1),
        cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in info2),reproduction_equal=rep,
        ms_per_pass=round(float(np.mean([x['ms_per_pass'] for x in info2])),2),arms=len(names)-1,per_packet=info1+info2)
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def rehearsal():
    """Full record-and-swap path on four packets: donor means, every arm, analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','parameter-swap-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'acquire','--rehearsal'],timeout=3600,check=True)
    qs=b.rehearsal_questions()
    conclusion=analyse(REH,provisional_spec(qs),qs)
    tec=conclusion['technical']
    basic=bool(tec['archive_exact']==tec['archive_total'] and tec['repeat_equal'] and tec['sham_max_kl']<=TH['sham'] and tec['self_units_equal'] and tec['self_full_equal'])
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['base']['cases'],
        basic_gates_passed=basic,traction=conclusion['technical']['traction'],verdict=conclusion['verdict']['verdict']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['base']['cases'],basic_gates_passed=basic,traction=conclusion['technical']['traction'],
        verdict=conclusion['verdict'],seconds=read(REH/'technical.json')['seconds']),ensure_ascii=False),flush=True)
    return 0


def selftest():
    import torch as t
    qs=lines(FIXED/'questions.jsonl');nom=nomination();spec=provisional_spec(qs);U=unit_sets(nom)
    names=arm_names(nom)
    assert len(names)==len(set(names)) and len(names)==1+2*(11*35+2*4+2*4)+4
    for nm,st,k,c,u,f in arm_specs(nom):
        assert u is None or {int(v) for v in u}<=set(U[str(st)]),nm
    for x in F_LAYERS:
        assert {int(v) for _,s,_ in eval_sets(nom,x) for v in s}==set(U[str(x)])
    a=t.arange(10,dtype=t.float32).reshape(2,5);held=t.tensor([True,False]);values=t.zeros(2,2)
    r=apply_rep(a,('units',t.tensor([1,3]),values,held))
    assert t.equal(r[1],a[1]) and r[0,1]==0 and r[0,2]==a[0,2] and a[0,1]!=0
    r=apply_rep(a,('full',None,t.zeros_like(a),held));assert r[0].abs().sum()==0 and t.equal(r[1],a[1])
    assert t.equal(apply_rep(a,('full',None,a,t.tensor([True,True]))),a) and apply_rep(a,('full',None,a,t.tensor([False,False]))) is a
    g=t.Generator().manual_seed(0);W=t.nn.functional.normalize(t.randn(300,16,generator=g),dim=-1)
    W[10:20]=t.nn.functional.normalize(W[10]+0.01*t.randn(10,16,generator=g),dim=-1)
    c=coherence(W,[('a',list(range(10,20)),0),('b',list(range(100,110)),0)],np.arange(300),np.random.default_rng(1))
    assert c['sets']['a']['z']>8 and abs(c['sets']['b']['z'])<5
    one=dict(**{'T-S':True,'T-SM':True,'T-W':False});none=dict(**{'T-S':False,'T-SM':False,'T-W':False});F_={'pass':False};T_={'pass':True}
    assert decide({'B27:gp':one},{'B27:al':F_},{'B27:full':F_},True,True,True,True)['verdict']=='COEFFICIENT-COLOUR'
    assert decide({'B27:gp':none},{'B27:al':T_},{'B27:full':F_},True,True,True,True)['verdict']=='BASE-COEFFICIENT'
    assert decide({'B27:gp':none},{'B27:al':F_},{'B27:full':F_},True,True,True,True)['verdict']=='NOT-IN-COEFFICIENT'
    assert decide({'B27:gp':none},{'B27:al':F_},{'B27:full':F_},True,True,False,True)['verdict']=='POWER-INSUFFICIENT'
    assert decide({'B27:gp':one},{'B27:al':F_},{'B27:full':F_},False,True,True,True)['verdict']=='TECH-FAIL（技术门）'
    assert decide({'B27:gp':one},{'B27:al':F_},{'B27:full':F_},True,False,True,True)['verdict']=='TECH-FAIL（正对照）'
    assert decide({'B27:gp':one},{'B27:al':F_},{'B27:full':F_},True,True,True,False)['verdict']=='技术门未过（试跑）'
    assert d_power(.2,195)['ok'] and not d_power(.1,195)['ok']
    assert pof(None)==1. and pof(0.0)==0.0 and pof(0.003)==0.003 and bh([0.0,0.9,0.9,0.9],.05)==[True,False,False,False]
    ch=spec['choices'];ci=colour_index(np.array([[ch[9][0],7],[ch[4][-1],0]],dtype=np.int64),ch)
    assert ci[0,0]==9 and ci[1,0]==4 and ci[0,1]==-1 and ci[1,1]==-1
    rng=np.random.default_rng(0);C=60;A=len(names);fold=np.arange(C)%2
    classes=np.stack([rng.permutation(11)[:3] for _ in range(C)]).astype(np.int64);TOP=rng.integers(0,11,size=(C,A))
    i0=names.index(arm_name('rival',27,'gp','0'));TOP[fold==0,i0]=classes[fold==0,1];TOP[fold==1,i0]=np.where(TOP[fold==1,i0]==classes[fold==1,1],(TOP[fold==1,i0]+1)%11,TOP[fold==1,i0])
    i1=names.index(arm_name('third',27,'gp','0'));TOP[:,i1]=np.where(TOP[:,i1]==classes[:,1],(TOP[:,i1]+1)%11,TOP[:,i1])
    fam=np.arange(C)//2;members=[np.flatnonzero(fam==j) for j in range(30)];flat=np.concatenate(members);owner=np.concatenate([np.full(len(m),j) for j,m in enumerate(members)])
    cnto=np.bincount(owner,minlength=30);offo=np.concatenate(([0],np.cumsum(cnto)[:-1]));ob=rng.integers(0,30,size=(200,30))
    draws=flat[offo[ob]+(rng.random(ob.shape)*cnto[ob]).astype(np.int64)]
    pick=lambda X,cc,x,tag:np.where(fold==0,X[:,names.index(arm_name(cc,x,tag,'0'))],X[:,names.index(arm_name(cc,x,tag,'1'))])
    ctx=dict(th=TH,classes=classes,counts=np.full((11,2),10),nomh=np.zeros(C,int),pick=pick,TC=TOP,DM=rng.normal(size=(C,A)),KL=np.zeros((C,A)),CW=np.zeros((C,A)),
        obj=lambda X:np.bincount(owner,weights=X,minlength=30)/cnto,draws=draws,names=names)
    p0=swap_test(ctx,27,'gp');p1=swap_test(ctx,27,'gp0');p2=swap_test(ctx,39,'full');p3=swap_test(ctx,39,'pos:green')
    assert p0['D1']['d']>0.5 and p0['n']==C and p0['D1']['lo']>0 and abs(p1['D1']['d'])<0.5 and set(p2['dm_med'])==set(COND4) and p3['n']==C
    assert not pass_d(p1['D1'],TH,True) and pass_d(p0['D1'],TH,True)
    print(json.dumps(dict(selftest='ok',arms=len(names),units={x:len(U[str(x)]) for x in F_LAYERS},coh=c['sets'],planted=p0['D1'],power=d_power(.2,195)),ensure_ascii=False),flush=True)


def dependencies():
    names=['tests/gpt5/unaided_colour_unit_parameter_swap.py','tests/gpt5/unaided_colour_strong_unit_community.py','tests/gpt5/unaided_colour_layer_sparsity.py',
           'tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_strong_unit_community_v1/protocol.json','tests/gpt5/result/unaided_colour_strong_unit_community_v1/nomination.json',
           'tests/gpt5/result/unaided_colour_strong_unit_community_v1/conclusion.json','tests/gpt5/result/unaided_colour_strong_unit_community_v1/grad-raw.npz',
           'tests/gpt5/result/unaided_colour_layer_sparsity_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v1/protocol.json','tests/gpt5/result/unaided_colour_unit_parameter_swap_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v1/scan-raw.npz','tests/gpt5/result/unaided_colour_unit_parameter_swap_v1/record-raw.npz']
    return {n:file_sha(REPO/n) for n in names}


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','参数级'),('q','系数交换'),('q','值向量'),('q','交换检验'),('q','供体')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    rec=Path(read(B_OUT/'run-location.json')['record'])
    try:
        parents['B step '+rec.name]=parent_receipt(cli,rec,('protocol.json',))
    except Exception as e:  # noqa: BLE001
        parents['B step '+rec.name]=dict(sha256=file_sha(B_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');old=read(B_OUT/'protocol.json');acq=old['acquisition']
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert sha==old['dataset']['questions_file_sha256'] and len(qs)==390 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(len(q['input_ids'])<=WIDTH for q in qs) and len({q['case_id'] for q in qs})==390
    code=file_sha(SCRIPT);reh=read(REH/'rehearsal.json')
    assert reh['script_sha256']==code and reh['basic_gates_passed'],'record-mode rehearsal must pass its basic gates on the current script'
    spec=provisional_spec(qs);nom=nomination();spec['units_by_layer']=unit_sets(nom);spec['dependencies']=dependencies()
    assert spec['halves']==old['analysis']['selection']['halves']
    plan=old|dict(title='无档案物名问色：过 T2 强单元组的参数级定位（写方向、键、系数交换）',
        objective=RULE['question'],principle=RULE['write']+' '+RULE['keys']+' '+RULE['swap'],
        hypothesis='颜色写在稳定单元的激活系数上：把留出题的激活换成 rival 色的平均激活后，首 token 变成 rival 色的比例高于换成 third 色平均激活时（供体特异性），且高于同层同数量的匹配组。',
        alternatives='颜色不在 32 单元组的系数而在宽基（常开集或整向量剖面）；或只写在值向量方向上而系数不随颜色变；或答前位置 B27–B37 的 MLP 激活剖面根本不携带颜色（只有末层携带）。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-unit-parameter-swap',revision='v1',case_count=390,exposure=RULE['material']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,questions_file_sha256=sha,
            generation=dict(script_args=['worker'],batch=b.BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=F_LAYERS,readouts=['answer'],boundary=RULE['swap'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,scoring_sha256=digest(RULE)[:16],power=spec['power_d'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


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
    load=st['seconds']-st['stage1_seconds']-st['stage2_seconds']
    projected=load+(st['stage1_seconds']+st['stage2_seconds'])/len(SMOKE_PACKETS)*34
    assert projected<CAP*.5,f'projected run time {projected:.0f} s exceeds half the cap'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3767 预注册的 B2 步 v2（端点映射修复后的重跑；v1 run-6um983z0 的干预数据有效但供体特异性把词表 id 与颜色序号直接比较、恒为 0，判决作废）：在归档的固定 12×64 布局上，对 390 道无档案问色题在答前位置做参数级定位——净写入方向对色词行的投影（T-W）、门控与值向量的组内一致性（描述）、以及把留出半题的 MLP 激活换成提名半另一颜色平均激活的系数交换（T-S、T-SM，供体特异性），对象为 B 步过 T2 的 28 个单元组、其匹配组、常开集、整向量与 B39 绿灰组。干预、阈值、正对照、判决表与 v1 冻结协议完全一致；新增技术门：扫描数据须与 v1 逐值相等。排练模式已在 4 个技术包（36 题）上走过完整路径，其输出只用于技术门与时长推算，未据此改动任何阈值。',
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
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        for name,role in (('donor-means.npz','native_field'),('record-raw.npz','native_field'),('scan-raw.npz','native_field'),('b-nomination.json','reproducibility'),
                          ('coherence.json','derived'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
            keep(name,role)
        conclusion=analyse(work,spec,qs);keep('parameter-swap-profile.md','derived')  # case_results.jsonl is declared by the runner (duplicate manifest paths are rejected)
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('donor-means.npz','native_field'),('record-raw.npz','native_field'),('scan-raw.npz','native_field'),('b-nomination.json','reproducibility'),
                          ('coherence.json','derived'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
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
    for n in ('conclusion.json','technical.json','arm-names.json','b-nomination.json','coherence.json','parameter-swap-profile.md','donor-means.npz','record-raw.npz','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)



if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'readback':read_back,'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
