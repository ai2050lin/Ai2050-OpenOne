# -*- coding: utf-8 -*-
"""Derive unaided_colour_e3c2_glm9_units_dose.py from the frozen E3-C script (Phase 3779)."""
import re
from pathlib import Path

SRC=Path('tests/gpt5/unaided_colour_e3c_glm9_units.py')
DST=Path('tests/gpt5/unaided_colour_e3c2_glm9_units_dose.py')
s=SRC.read_text(encoding='utf-8')
n0=len(s)

def rep(old,new,count=1):
    global s
    assert s.count(old)>=1,'MISSING: '+old[:120].replace('\n','\\n')
    s=s.replace(old,new,count)

# ---- 1. docstring ----
rep('''"""Step E3-C: GLM4-9B coefficient-layer full unit nomination (cross-fit min-half eta^2) + cross-case swap confirmation (Qwen B34 protocol).

Trip 1 (nominate): baseline forward, cache noun-span pooled SwiGLU unit activations for all 40 layers,
compute per-layer per-unit eta^2 (activation ~ expected colour) on two object halves, score = min-half.
Trip 2 (confirm): 23-arm full-width parallel stream; swap the nominated units' down-proj contribution
between case i and a donor case j (same frame, win(j)==rival(i)) at the noun span after layer-l MLP;
endpoints = first-token donor-colour flip, KL, cross-rate. Random-32-unit swap arm is the specificity control.
"""''',
'''"""Step E3-C2: GLM4-9B dose-amplified unit swap (R-MET-49 retest of the E3-C NULL).

Trip 1 (nominate): identical cross-fit min-half eta^2 machinery; G+ = per-layer top-256 units.
Frozen 7-layer set: top-5 nominated layers (excluding the readout window) + forced L23/L24 (E3-R readout window).
Trip 2 (confirm): 52-arm full-width parallel stream; swap the nominated units' down-proj contribution
between case i and a donor case j (same frame, win(j)==rival(i)) at the noun span after layer-l MLP,
scaled by dose k in {1,5,20,64,256}; random top-256 control at k in {1,256}.
Primary: flip(swapG-k256) - flip(swapR-k256), BH over 7 layers. Dose-effectiveness gate (R-MET-49):
median KL(swapG-k256) >= 0.05. Verdicts: UNIT-STEERABLE-SUPRA / READOUT-UNIT-EDGE / PERTURBATION-DRIVEN /
UNIT-LEVEL-EXCLUDED / DOSE-CEILING.
"""''')

# ---- 2. constants ----
rep("TOPK=32\nNLAYER=10","TOPK=256\nNLAYER=7\nREADOUT_LAYERS=(23,24)")
rep("SEED=2026120706","SEED=2026120707")
rep("THRESHOLDS=dict(sham=.02,zero_kl=.01,drop_d=.20,alpha=.05,flip=.20,kl_med=5.0,baseline_rate=.50,cross=.02)",
    "THRESHOLDS=dict(sham=.02,zero_kl=.01,drop_d=.20,alpha=.05,flip=.10,kl_med=5.0,baseline_rate=.50,cross=.02,dose_eff=.05)")

# ---- 3. paths / identity ----
rep("OUT=RESULT/'unaided_colour_e3c_glm9_units_v1'","OUT=RESULT/'unaided_colour_e3c2_glm9_dose_v1'")
rep("SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3c_smoke'","SMOKE=REPO/'tests/gpt5_temp/unaided_colour_e3c2_smoke'")
rep("SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3c_selftest'","SYNTHETIC=REPO/'tests/glm5_temp/unaided_e3c2_selftest'")
rep("REH=REPO/'tests/gpt5_temp/unaided_colour_e3c_rehearsal'","REH=REPO/'tests/gpt5_temp/unaided_colour_e3c2_rehearsal'")
rep("METHOD='unaided-colour-e3c-glm9-units.v1'","METHOD='unaided-colour-e3c2-glm9-dose.v1'")
rep("RUN='unaided-colour-e3c-glm9-units-v1'","RUN='unaided-colour-e3c2-glm9-dose-v1'")

# ---- 4. RULE block ----
anchor='\n\ndef lines(path):'
ia=s.find('RULE=dict(');ib=s.find(anchor)
assert ia>=0 and ib>ia,'RULE block not found'
new_rule='''RULE=dict(
 question='(Q1) 把 E3-C 提名口径升级到 top-256 集合、k∈{1,5,20,64,256} 倍位移放大后，物名位置 MLP 单元交换能否定向改写 GLM4-9B 物→色首 token？剂量响应是否单调？(Q2) 放大剂量的翻转是否单元集特异（同规模随机 top-256、同剂量对照不翻转）？(Q3) 读出窗层 L23/L24（E3-R 定位）的单元交换在放大剂量下是否翻转？——R-MET-49 再检验：E3-C NULL（KL 0.001 vs 方向注入 0.364）的剂量-集合升级裁决。',
 material='复用 E3-W/E3-E/E3-C 同一 GLM 重分词 390 题（逐字节一致，冻结时新鲜重生成比对）。十一色 token 集、基线 win/rival（D15）、供体规则与 E3-C 完全一致。单模型 GLM4-9B 原生 BF16 单快照。',
 layout='两趟。趟 1（提名）：与 E3-C 同管线，G⁺(l)=score top-256；层集固定 7 层：提名 score 总分 top-5（排除 {23,24}）+ 强制 L23、L24（读出窗），秩 r0..r6。趟 2（确认）：整宽并行 52 臂，注入=层 l MLP down_proj 输出后残差、物名 span，dv=k·down[:,G⁺]·(a_j−a_i)（bf16 截断），k=1 与 E3-C 生理剂量等价。',
 arms='base；sham@0；zero@peak（数值护栏）；每层 7 臂：swapG-k1/k5/k20/k64/k256（G⁺ top-256 交换，剂量倍率）+ swapR-k1/k256（随机 top-256 对照，层级固定种子排除 G⁺）。共 3+7×7=52 臂。',
 endpoints='行为终点（硬判据）：首 token 是否 ∈ 供体 win 色集（flip）；全词表 KL(基线‖臂)；交叉率（首 token ∈ 十一色第三色集）；非色词首 token 率。剂量终点：各层各 k 的 KL 中位。行为地板 0.3333（D4）。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：roundtrip 390/390；末批重复前向位级；跨趟基线 top 一致 390/390；sham KL ≤0.02；zero@peak 与 base 首 token 一致率 =1 且 KL ≤0.01；基线色词率 ≥0.50。任一不过记 TECH-FAIL，不作科学判定。',
 main='主判：d256(r)=flip(swapG-k256,r)−flip(swapR-k256,r) 配对自助（分母=基线答 expected 且有供体的行），BH 5% 跨 7 层（R-MET-50 双侧）；过门=flipG-k256 mean≥0.10 且 d256 过 BH。剂量有效性门（R-MET-49 操作化）：dose_eff=max_r median KL(swapG-k256)≥0.05（E3-E 有效注入 0.364 的 ~1/7）。副判：flip vs log2 k 剂量单调性（Spearman，逐层）；k=1 生理剂量对照必报。',
 verdict='1 技术门 → TECH-FAIL。2 基线色词率<0.50 → BASELINE-WEAK。3 存在层 flipG-k256≥0.10 且 d256 过 BH：峰层∈r0..r4 → UNIT-STEERABLE-SUPRA（放大剂量下单元级定向成立，双剂量对照必报）；仅 r5/r6 → READOUT-UNIT-EDGE（E2 线索，D10）；KL(swapG-k256) 中位>5.0 → 降级 AMPLIFIED-PERTURBATION。4 flipG-k256≥0.10 但 d256 不过 → PERTURBATION-DRIVEN（线索）。5 flip 全<0.10 且 dose_eff≥0.05 → UNIT-LEVEL-EXCLUDED（排除集 E-11 升级单元级）。6 flip 全<0.10 且 dose_eff<0.05 → DOSE-CEILING（维持形态级排除，记录天花板）。判决后不调阈值（修订须预注册追加）。',
 power='对象级 n≈195（family 配对），组内自助 d=0.20 功效>0.99；MDE（D19/D23）随协议报告。预算 GPU 5400 s；52 臂 ≈ E3-C 23 臂（569 s）的 2.5 倍量级。',
 scope='单模型单快照、已开放材料、物名位置单点交换、首 token 判据（续写不在本轮）。本判据只裁决「top-256 集合、k≤256 倍位移、物名位置 MLP 单元交换」形态；无论结果均以 k=1 vs k=256 双剂量报告（R-MET-49）。',
 donors='供体 j 规则（预注册，同 E3-C）：候选=同 frame 且 win(j)==rival(i) 且 j≠i；多个取 case_id SHA256 哈希最小者；无候选→同 frame win(j)≠win(i) 哈希最小者（终点=供体 win 色集）；两者皆无→donor_none，该行退出 flip 分母并报告数量。')
'''
s=s[:ia]+new_rule.rstrip('\n')+s[ib:]

# ---- 5. arm names / specs ----
rep('''def arm_names(spec):
    return ['base','sham@0','zero@peak']+[f'swapG-r{r}' for r in range(NLAYER)]+[f'swapR-r{r}' for r in range(NLAYER)]


def arm_specs():
    arms=[dict(name='base',kind='none'),dict(name='sham@0',kind='none'),dict(name='zero@peak',kind='zero')]
    arms+=[dict(name=f'swapG-r{r}',kind='swapG',rank=r) for r in range(NLAYER)]
    arms+=[dict(name=f'swapR-r{r}',kind='swapR',rank=r) for r in range(NLAYER)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms''',
'''def arm_names(spec):
    return ['base','sham@0','zero@peak']+[f'swapG-k{k}-r{r}' for r in range(spec['nlayers']) for k in (1,5,20,64,256)]+[f'swapR-k{k}-r{r}' for r in range(spec['nlayers']) for k in (1,256)]


def arm_specs():
    arms=[dict(name='base',kind='none'),dict(name='sham@0',kind='none'),dict(name='zero@peak',kind='zero')]
    arms+=[dict(name=f'swapG-k{k}-r{r}',kind='swapG',rank=r,k=float(k)) for r in range(NLAYER) for k in (1,5,20,64,256)]
    arms+=[dict(name=f'swapR-k{k}-r{r}',kind='swapR',rank=r,k=float(k)) for r in range(NLAYER) for k in (1,256)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms''')

# ---- 6. dependencies ----
rep("           'research/gpt5/docs/COLOUR_E3C_GLM9_UNITS_PREREG_v1.md']",
    "           'research/gpt5/docs/COLOUR_E3C2_GLM9_DOSE_PREREG_v1.md',\n"
    "           'tests/gpt5/result/unaided_colour_e3c_glm9_units_v1/conclusion.json']")

# ---- 7. search keywords + E3-C parent ----
rep("('q','系数层'),('q','颜色单元')","('q','系数层'),('q','颜色单元'),('q','剂量')")
rep('''        parents['E3E local']=dict(sha256=file_sha(RESULT/'unaided_colour_e3e_glm9_edit_v1'/'conclusion.json'),status='local_sha_only',error=type(e).__name__)''',
'''        parents['E3E local']=dict(sha256=file_sha(RESULT/'unaided_colour_e3e_glm9_edit_v1'/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    try:
        rec=Path(read(RESULT/'unaided_colour_e3c_glm9_units_v1'/'run-location.json')['record'])
        parents['E3C '+rec.name]=parent_receipt(cli,rec,('protocol.json','conclusion.json'))
    except Exception as e:  # noqa: BLE001
        parents['E3C local']=dict(sha256=file_sha(RESULT/'unaided_colour_e3c_glm9_units_v1'/'conclusion.json'),status='local_sha_only',error=type(e).__name__)''')

# ---- 8. provisional_spec ----
rep("layers='top-10 layers by summed min-half score, rank r0..r9'),",
    "layers='fixed 7-layer set: top-5 nominated layers (excluding readout window) + forced L23/L24 (E3-R readout window), rank r0..r6'),dose=(1,5,20,64,256),")

# ---- 9. freeze / launch strings ----
rep("title='无档案物名问色：GLM4-9B 系数层逐单元归因提名与跨 case 交换确认（E3-C，收官第三边）'",
    "title='无档案物名问色：GLM4-9B 剂量放大单元交换（top-256+k 倍位移+读出窗，R-MET-49 再检验）'")
m=re.search(r"        hypothesis='[^']*',\n",s,re.S)
assert m,'hypothesis not found'
new_hyp=("        hypothesis='主假设（UNIT-STEERABLE-SUPRA）：峰层 swapG-k256 flip≥0.10 且 d256 过 BH、特异于随机 top-256 同剂量对照、"
 "dose_eff≥0.05 → 「物名位置 MLP 单元级集合在放大剂量下携色且可定向」（生理剂量不足为既证事实，双剂量对照必报）；"
 "备择一：READOUT-UNIT-EDGE（仅读出窗 L23/L24 过门，E2 线索）；备择二：PERTURBATION-DRIVEN（随机同剂量同翻转）；"
 "备择三：UNIT-LEVEL-EXCLUDED（dose_eff 达标而 flip 全零 → 排除集 E-11 升级单元级，R-MET-49 闭环）；"
 "备择四：DOSE-CEILING（k=256 位移仍被稀释，维持形态级排除）；备择五：BASELINE-WEAK。',\n")
s=s[:m.start()]+new_hyp+s[m.end():]
rep("id='unaided-colour-e3c-glm9-units',revision='v1'","id='unaided-colour-e3c2-glm9-dose',revision='v1'")
rep("layers='nomination top-10 (data-driven)'","layers='fixed 7-layer set: top-5 nominated + forced L23/L24'")
rep("assert st['seconds']*2.6*","assert st['seconds']*6.0*")
rep("(REH/'e3c-profile.md').exists()","(REH/'e3c2-profile.md').exists()")
m=re.search(r"        archive_reason='COLOUR_E3C_GLM9_UNITS_PREREG_v1[^']*',\n",s,re.S)
assert m,'archive_reason not found'
new_ar=("        archive_reason='COLOUR_E3C2_GLM9_DOSE_PREREG_v1 的预注册执行（R-MET-49 再检验）：趟 1 与 E3-C 同提名管线但 G⁺=每层 top-256、"
 "层集=提名 top-5 ∪ 强制 L23/L24；趟 2 剂量放大 52 臂（k∈{1,5,20,64,256} 位移倍率 + 随机 top-256 同剂量对照），"
 "主判 d256 过 BH、剂量有效性门 KL(swapG-k256)≥0.05；判决树 SUPRA/READOUT-EDGE/PERTURBATION/UNIT-EXCLUDED/DOSE-CEILING。"
 "材料与 E3-W/E3-E/E3-C 逐字节一致。中心无同口径运行（方法键与关键词查重）。',\n")
s=s[:m.start()]+new_ar+s[m.end():]

# ---- 10. nominate layer set ----
rep('''    Gidx=np.stack([np.argsort(-sc[l],kind='stable')[:TOPK] for l in range(L)]).astype(np.int32)
    total=sc.sum(1)
    layer_rank=np.argsort(-total,kind='stable')[:NLAYER].astype(np.int32)''',
'''    Gidx=np.stack([np.argsort(-sc[l],kind='stable')[:TOPK] for l in range(L)]).astype(np.int32)
    total=sc.sum(1)
    # frozen layer set: top-5 nominated layers (excluding readout window) + forced L23/L24 (E3-R readout window)
    cand=[int(l) for l in np.argsort(-total,kind='stable') if int(l) not in READOUT_LAYERS][:NLAYER-2]
    layer_rank=np.concatenate([np.array(cand,np.int32),np.array(READOUT_LAYERS,np.int32)]).astype(np.int32)''')

# ---- 11. injection dose multiplier ----
rep("""                    if arm['kind']=='swapG':
                        dv=(dG[:,r,:]@Wg_G.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun
                    elif arm['kind']=='swapR':
                        dv=(dR[:,r,:]@Wg_R.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun""",
"""                    if arm['kind']=='swapG':
                        dv=(arm['k']*dG[:,r,:]@Wg_G.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun
                    elif arm['kind']=='swapR':
                        dv=(arm['k']*dR[:,r,:]@Wg_R.T).to(y.dtype)[:,None,:]
                        y=y+dv*noun""")

# ---- 12. analyse: statistics block ----
rep('''    flips={};flipsR={}
    for r in range(spec['nlayers']):
        arm=f'swapG-r{r}';armR=f'swapR-r{r}'
        flips[r]=bootstat(obj_vals(arm,isflip),odraws)
        flipsR[r]=bootstat(obj_vals(armR,isflip),odraws)
    deltas={r:bootstat(obj_vals(f'swapG-r{r}',isflip)-obj_vals(f'swapR-r{r}',isflip),odraws) for r in range(spec['nlayers'])}
    def gate(v):
        return bool((not v['degenerate'] and v['d'] is not None and v['d']>=th['drop_d'] and v['lo']>0 and v['p']<th['alpha'])
            or (v['degenerate'] and v['mean']>0))
    peak=0
    flip=flips[peak]
    flip['pass']=bool(gate(flip) and flip['mean']>=th['flip'])
    spec_tests={f'r{r}':deltas[r] for r in range(spec['nlayers'])}
    bh=bh_pass(spec_tests,th['alpha'])
    spec_pass={r:bool(bh.get(f'r{r}',False) and gate(deltas[r])) for r in range(spec['nlayers'])}
    layers_pass=int(sum(spec_pass.values()))
    cross_rate=float(np.mean([iscross(i,idx('swapG-r0')) for i in ix_valid]))
    kl_med=float(np.median(KL[ix_valid,idx('swapG-r0')]))
    noncol_base=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,0]]))
    noncol_steer=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,idx('swapG-r0')]]))''',
'''    DOSES=(1,5,20,64,256)
    flips={};flipsR={};kls={}
    for r in range(spec['nlayers']):
        for k in DOSES:
            flips[(r,k)]=bootstat(obj_vals(f'swapG-k{k}-r{r}',isflip),odraws)
        for k in (1,256):
            flipsR[(r,k)]=bootstat(obj_vals(f'swapR-k{k}-r{r}',isflip),odraws)
        for k in DOSES:
            kls[(r,k)]=float(np.median(KL[ix_valid,idx(f'swapG-k{k}-r{r}')]))
    deltas={r:bootstat(obj_vals(f'swapG-k256-r{r}',isflip)-obj_vals(f'swapR-k256-r{r}',isflip),odraws) for r in range(spec['nlayers'])}
    def gate(v):
        return bool(not v['degenerate'] and v['d'] is not None and v['d']>=th['drop_d'] and v['lo']>0 and v['p']<th['alpha'])
    spec_tests={f'r{r}':deltas[r] for r in range(spec['nlayers'])}
    bh=bh_pass(spec_tests,th['alpha'])
    spec_pass={r:bool(bh.get(f'r{r}',False) and gate(deltas[r])) for r in range(spec['nlayers'])}
    pass_layers=[r for r in range(spec['nlayers']) if spec_pass[r] and flips[(r,256)]['mean']>=th['flip']]
    peak=pass_layers[0] if pass_layers else int(max(range(spec['nlayers']),key=lambda r:flips[(r,256)]['mean']))
    flip=flips[(peak,256)]
    layers_pass=int(sum(spec_pass.values()))
    layer_ids=[int(x) for x in attr['layer_rank']]
    dose_eff=max(kls[(r,256)] for r in range(spec['nlayers']))
    peak_arm=f'swapG-k256-r{peak}'
    cross_rate=float(np.mean([iscross(i,idx(peak_arm)) for i in ix_valid]))
    kl_med=kls[(peak,256)]
    noncol_base=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,0]]))
    noncol_steer=float(np.mean([kind.get(int(x),3)!=1 for x in TOP[ix_valid,idx(peak_arm)]]))''')

# ---- 13. analyse: res dict ----
rep('''    res=dict(flip=flip,flip_layers={f'r{r}':J(flips[r]) for r in range(spec['nlayers'])},
        rand_layers={f'r{r}':J(flipsR[r]) for r in range(spec['nlayers'])},
        delta_layers={f'r{r}':J(deltas[r]) for r in range(spec['nlayers'])},
        spec_pass=bool(spec_pass[peak]),spec_pass_layers=spec_pass,layers_pass=layers_pass,
        cross_rate=cross_rate,base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]])),mde=mde,
        high_perturb=bool(kl_med>th['kl_med'] or noncol_steer>noncol_base+0.10),
        kl_med=kl_med,noncol_base=noncol_base,noncol_steer=noncol_steer,
        donor=dict(primary=int((mode==1).sum()),fallback=int((mode==2).sum()),none=int((mode==0).sum())))''',
'''    res=dict(flip=flip,peak=peak,peak_layer=int(layer_ids[peak]),pass_layers=pass_layers,
        flip_layers={f'r{r}':J(flips[(r,256)]) for r in range(spec['nlayers'])},
        flip_k1_layers={f'r{r}':J(flips[(r,1)]) for r in range(spec['nlayers'])},
        rand_layers={f'r{r}':J(flipsR[(r,256)]) for r in range(spec['nlayers'])},
        rand_k1_layers={f'r{r}':J(flipsR[(r,1)]) for r in range(spec['nlayers'])},
        delta_layers={f'r{r}':J(deltas[r]) for r in range(spec['nlayers'])},
        spec_pass=bool(spec_pass[peak]),spec_pass_layers=spec_pass,layers_pass=layers_pass,
        dose_table={f'r{r}':{str(k):round(kls[(r,k)],4) for k in DOSES} for r in range(spec['nlayers'])},
        dose_eff=dose_eff,peak_arm=peak_arm,
        cross_rate=cross_rate,base_rate=float(np.mean([kind.get(int(x))==1 for x in TOP[:,0]])),mde=mde,
        high_perturb=bool(kl_med>th['kl_med'] or noncol_steer>noncol_base+0.10),
        kl_med=kl_med,noncol_base=noncol_base,noncol_steer=noncol_steer,
        donor=dict(primary=int((mode==1).sum()),fallback=int((mode==2).sum()),none=int((mode==0).sum())))''')

# ---- 14. decide ----
rep('''def decide(res,tech_ok,th):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if res['base_rate']<th['baseline_rate']:
        return dict(verdict='BASELINE-WEAK（可用性门）',next_step='基线不可用；换更易题面后重测')
    if res['high_perturb']:
        return dict(verdict='HIGH-PERTURSION-FLIP（行为保持门）',next_step='KL 超限：翻转不能归因单元交换；换更低剂量或更强提名后重测')
    if not res['flip']['pass']:
        return dict(verdict='NOT-UNIT-STEERABLE',
            next_step=f'「物名位置 MLP 单元激活交换不足以定向改写物→色输出（MDE flip≈{res["mde"]}）」入排除集；颜色可能以分布式或注意力通道携色')
    if not res['spec_pass']:
        return dict(verdict='NOT-UNIT-SPECIFIC（线索）',next_step='随机 32 单元同翻转：规模效应而非单元特异；加严提名（更小集合/更强 eta²）后重测')
    if res['cross_rate']>th['cross']:
        return dict(verdict='CROSS-CONTAMINATED（线索）',next_step='交叉率高：提名集携带非颜色信息；检查单元身份与共现结构后重测')
    core='UNIT-CONFIRMED' if res['layers_pass']>=3 else 'PARTIAL-UNIT'
    return dict(verdict=core,next_step='系数层边成立：物名位置 MLP 单元级集合携色且可定向交换；颜色破解三边（写入/读取/系数层）闭环')''',
'''def decide(res,tech_ok,th):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if res['base_rate']<th['baseline_rate']:
        return dict(verdict='BASELINE-WEAK（可用性门）',next_step='基线不可用；换更易题面后重测')
    if res['pass_layers']:
        if res['high_perturb']:
            return dict(verdict='AMPLIFIED-PERTURBATION（降级）',
                next_step=f"放大剂量下 flip 过门但 KL(swapG-k256) 中位={res['kl_med']:.3f} 超限：扰动不可分，不作单元级成立结论")
        if res['peak_layer'] in (23,24):
            return dict(verdict='READOUT-UNIT-EDGE',
                next_step=f"读出窗层 L{res['peak_layer']} 在放大剂量下过 BH 门（E2 线索，D10）；k=1 生理剂量对照见 flip_k1_layers")
        return dict(verdict='UNIT-STEERABLE-SUPRA',
            next_step=f"层 r{res['peak']}(L{res['peak_layer']}) 在放大剂量下单元级定向成立；生理剂量 k=1 flip 对照见 flip_k1_layers（双剂量必报）")
    if res['flip']['mean']>=th['flip']:
        return dict(verdict='PERTURBATION-DRIVEN（线索）',
            next_step='flipG-k256 达标但 d256 不过 BH（或 flipR-k256 同量级）：扰动驱动非单元特异；加严对照后重测')
    if res['dose_eff']>=th['dose_eff']:
        return dict(verdict='UNIT-LEVEL-EXCLUDED（R-MET-49 升级）',
            next_step=f"top-256 集合 + k=256 位移下全层 flip<0.10 且 KL 达有效量级（{res['dose_eff']:.3f}）：排除集 E-11 升级为单元级")
    return dict(verdict='DOSE-CEILING（剂量天花板）',
        next_step=f"k=256 位移仍被稀释（KL 中位峰 {res['dose_eff']:.4f} < {th['dose_eff']}）：维持 E-11 形态级排除，记录剂量天花板")''')

# ---- 15. conclusion dict ----
rep('''    conclusion=dict(schema='unaided-colour-e3c-glm9-units.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        flip=J(flip),flip_layers=J(res['flip_layers']),rand_layers=J(res['rand_layers']),delta_layers=J(res['delta_layers']),
        spec_pass=res['spec_pass'],layers_pass=layers_pass,cross_rate=cross_rate,
        kl_arms=J(kl_arms),noncol=dict(base=noncol_base,swap=noncol_steer),high_perturb=res['high_perturb'],
        donor=res['donor'],mde=mde,nomination=dict(layer_rank=attr['layer_rank'].tolist(),
            score_top=float(attr['score_min'].max()),score_peak_layer=int(attr['layer_rank'][0])),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; zero@peak numerical guard; cross-trip baseline identity; donor rule pre-registered.')''',
'''    conclusion=dict(schema='unaided-colour-e3c2-glm9-dose.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        flip=J(flip),peak=peak,peak_layer=int(layer_ids[peak]),pass_layers=pass_layers,
        flip_layers=J(res['flip_layers']),flip_k1_layers=J(res['flip_k1_layers']),
        rand_layers=J(res['rand_layers']),rand_k1_layers=J(res['rand_k1_layers']),delta_layers=J(res['delta_layers']),
        spec_pass=res['spec_pass'],layers_pass=layers_pass,dose_table=res['dose_table'],dose_eff=dose_eff,
        cross_rate=cross_rate,kl_arms=J(kl_arms),noncol=dict(base=noncol_base,swap=noncol_steer),high_perturb=res['high_perturb'],
        donor=res['donor'],mde=mde,nomination=dict(layer_rank=layer_ids,
            score_top=float(attr['score_min'].max()),score_peak_layer=int(layer_ids[0])),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 dose-scale retest (k up to 256, top-256 set, dual-dose report); R-MET-50 two-sided p; zero@peak numerical guard; cross-trip baseline identity; donor rule pre-registered (same as E3-C).')''')

# ---- 16. profile ----
rep('''    profile=['# E3-C GLM4-9B 系数层单元提名与交换确认（B34 口径）','',
        f"提名 TOP10 层（layer_rank）：{attr['layer_rank'].tolist()}；score 峰值={float(attr['score_min'].max()):.4f}",
        f"供体：primary={res['donor']['primary']} fallback={res['donor']['fallback']} none={res['donor']['none']}",
        f"有效行（基线 expected ∧ 有供体）：{len(ix_valid)} / {C}",'',
        '层剖面（flip / rand / Δ）：']+[f"  r{r}: flip={flips[r]['mean']:.3f} rand={flipsR[r]['mean']:.3f} Δ={deltas[r]['mean']:.3f} (BH={spec_pass[r]})" for r in range(spec['nlayers'])]+['',
        f"峰层 flip_r0={flip['mean']:.3f} [{flip['lo']:.3f}, {flip['hi']:.3f}] d={flip['d']} p={flip['p']:.4f} pass={flip['pass']}",
        f"交叉率={cross_rate:.4f}；KL(swapG-r0) 中位={kl_med:.3f}；非色词率 基线={noncol_base:.3f} → swap={noncol_steer:.3f}",
        f"MDE flip≈{mde}",'',f"判决：{verdict['verdict']}",'']''',
'''    profile=['# E3-C2 GLM4-9B 剂量放大单元交换（top-256 集合 + k 倍位移 + 读出窗 L23/L24）','',
        f"层集 r→层：{layer_ids}；score 峰值={float(attr['score_min'].max()):.4f}",
        f"供体：primary={res['donor']['primary']} fallback={res['donor']['fallback']} none={res['donor']['none']}",
        f"有效行（基线 expected ∧ 有供体）：{len(ix_valid)} / {C}",'',
        '层剖面（flipG-k1 / flipG-k256 / flipR-k256 / Δ256 / KL256 / BH）：']+[f"  r{r}(L{layer_ids[r]}): k1={flips[(r,1)]['mean']:.3f} k256={flips[(r,256)]['mean']:.3f} rand256={flipsR[(r,256)]['mean']:.3f} Δ={deltas[r]['mean']:.3f} KL256={kls[(r,256)]:.3f} (BH={spec_pass[r]})" for r in range(spec['nlayers'])]+['',
        f"峰层 r{peak}(L{layer_ids[peak]}) flip k256={flip['mean']:.3f} [{flip['lo']:.3f}, {flip['hi']:.3f}] d={flip['d']} p={flip['p']:.4f}",
        f"dose_eff={dose_eff:.4f}（门 0.05）；交叉率={cross_rate:.4f}；非色词率 基线={noncol_base:.3f} → swap={noncol_steer:.3f}",
        f"MDE flip≈{mde}",'',f"判决：{verdict['verdict']}",'']''')

# ---- 17. profile filename ----
rep("(out/'e3c-profile.md')","(out/'e3c2-profile.md')")
rep("keep('e3c-profile.md','derived')","keep('e3c2-profile.md','derived')")
rep("'e3c-profile.md','scan-raw.npz'","'e3c2-profile.md','scan-raw.npz'")
rep("for stale in ('conclusion.json','technical.json','e3c-profile.md','rehearsal.json','attr.npz'):",
    "for stale in ('conclusion.json','technical.json','e3c2-profile.md','rehearsal.json','attr.npz'):")
rep("(REH/'e3c-profile.md').read_text","(REH/'e3c2-profile.md').read_text")
rep("operation='E3-C GLM4-9B 单元提名与交换确认技术试跑'","operation='E3-C2 GLM4-9B 剂量放大单元交换技术试跑'")

DST.write_text(s,encoding='utf-8')
print('derived',DST,'chars',n0,'->',len(s))
