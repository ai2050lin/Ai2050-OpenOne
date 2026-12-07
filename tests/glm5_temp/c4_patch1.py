# -*- coding: utf-8 -*-
# One-shot patch: derive C4 script from the C3 copy.
p='tests/gpt5/unaided_colour_c4_donor_source.py'
s=open(p,encoding='utf-8').read()

s=s.replace('"""Step C3: decompose the B0-B3 write window - single-layer cuts, cut+restore recall, additivity, and an embedding-pinning sufficiency test (is the colour map already in the static entity code?)."""',
'"""Step C4: donor tracing for the layer-0 attention write - source masking (self vs context) plus a full 40-head single-head cut census at layer 0 on the noun-span rows."""')

s=s.replace("C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'\nOUT=RESULT/'unaided_colour_c3_write_layers_v1'\nSMOKE=REPO/'tests/gpt5_temp/unaided_colour_c3_smoke'\nSYNTHETIC=REPO/'tests/glm5_temp/unaided_c3_selftest'\nREH=REPO/'tests/gpt5_temp/unaided_colour_c3_rehearsal'",
"C2_OUT=RESULT/'unaided_colour_c2_write_path_v2'\nC3_OUT=RESULT/'unaided_colour_c3_write_layers_v1'\nOUT=RESULT/'unaided_colour_c4_donor_v1'\nSMOKE=REPO/'tests/gpt5_temp/unaided_colour_c4_smoke'\nSYNTHETIC=REPO/'tests/glm5_temp/unaided_c4_selftest'\nREH=REPO/'tests/gpt5_temp/unaided_colour_c4_rehearsal'")
s=s.replace("METHOD='unaided-colour-c3-write-layers.v1'\nRUN='unaided-colour-c3-write-layers-v1'","METHOD='unaided-colour-c4-donor.v1'\nRUN='unaided-colour-c4-donor-v1'")
s=s.replace("WIN=(0,1,2,3)\nBATCH_NO=12","NH=40\nC3_ATT0=1.561\nBATCH_NO=12")
s=s.replace("SEED=2026120701","SEED=2026120702")

i0=s.index('RULE=dict(')
i1=s.index('def lines(path):')
new_rule='''RULE=dict(
 question='(Q1) 层 0 注意力写入（C3 单层跌 1.561、恢复召回 0.83）的原料从哪来：物名→自己（self 掩码）vs 物名→上下文（nonself 掩码）？(Q2) 层 0 哪些头显著承载（40 头单切普查）？(Q3) 掩码效应是否物名特异？',
 material='复用 C1/C2/C3 同一 390 道无档案物名问色题（195 物体 × 2 问法），逐字节沿用题目文件、分块与行序；随机对照位置集沿用共享 MATERIAL_TAG（与 C2/C3 逐位相同）。提示不含任何色词。单模型 Qwen3-14B 原始 BF16 单快照。',
 layout='原生 BF16 CUDA，每批 12 行、宽 64、与归档运行相同的分块与行序；基线须对全部 390 道真实行逐值重现归档的十一色组分数与实际首 token；末批另做一次同布局重复前向并要求全词表逐位相等。源掩码=只作用层 0，query 行为目标位置（物名 span 或 rnd1），把该行允许的 key 列限制为自身 span（self）或禁止自身 span（nonself），其余 query 行不受影响；att0-none=层 0 物名位置注意力 o_proj 输出置零（C3 att-cut1@0 同口径参照）；单头切断=层 0 头 h 的 z 切片在物名 query 行置零后过 o_proj。',
 arms='base；sham@0；att0-self / att0-nonself / att0-self-rnd1 / att0-nonself-rnd1（源掩码 4 臂）；att0-none（参照 1 臂）；att0-h{0..39}（层 0 单头切断 40 臂）。共 47 臂。MLP 通道与 B1+ 层不在本轮（C3 已覆盖）。',
 endpoints='行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分 M（基线定胜出/竞争色，D15）；实际首 token 及类别；胜出色改变。机制剖面（存档不作硬门）：层 0 base 臂物名行逐头 o_proj 输入切片范数（40 维）+ B34 G⁺/G⁵ 与前 8 头范数。判据优先级：预测 > 剖面 > 点陈述（D24）。',
 gates='技术门：390/390 基线与归档逐值相等；末包重复前向逐位相等；sham 的 KL ≤0.02；依赖文件 sha 冻结后不变。臂族接线自检：|att0-self−att0-none| 与 |att0-h0−base| 的 logits 最大差均 >0。任一不过记 TECH-FAIL，不作科学判定。',
 main='D_self/D_nonself/D_none=Mb−M(臂)，整群自助 2000；过门=d≥0.20 且下界>0 且 p<0.05（R-MET-50）；零方差退化护栏（R-MET-49）。掩码可加性 A_mask=D_self+D_nonself−D_none（lo>0→MASK-SUB，hi<0→MASK-SUPER，否则 MASK-ADD）。头级：drop_h=Bb−M(att0-h{h})，BH 5%（族=40）+方向门（d≥0.20）；显著头≤8→HEADS:{列表}，≥10→HEADS-SPREAD。掩码特异性：D_self−D_self-rnd1 与 D_nonself−D_nonself-rnd1 各自 bootstat，BH 2 族+方向门。参照锚：D_none 均值与 C3 att-cut1@0（1.561）差 >0.5 → CROSS-ROUND-DRIFT 警示（报告级，非硬门）。D_none 不过 → NO-LAYER0-ATT-SIGNAL。',
 verdict='1 技术门未过→TECH-FAIL。2 D_none 不过→NO-LAYER0-ATT-SIGNAL（排除集条款）。3 否则 verdict={SELF-WRITE|CONTEXT-WRITE|MIXED-DONOR} {HEADS:{…}|HEADS-SPREAD|HEAD-UNRESOLVED} {MASK-SUB|MASK-ADD|MASK-SUPER} {COLOUR-SPECIFIC|NOT-COLOUR-SPECIFIC}。SELF-WRITE→排除「层 0 原料来自上下文汇聚」；CONTEXT-WRITE→反向排除；均不成立记 NULL。判决后不调阈值（修订须预注册追加 §10）。',
 power='195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；MDE 随协议报告（D23）。预算 GPU 5400 s；47 臂 ≈1.24×C3 每包成本；排练+smoke 先行，projected < CAP×0.5 方可 launch。',
 scope='源掩码只作用层 0 的物名/rnd1 query 行，不改 MLP 与 B1+ 层；单头切断只作用层 0 物名 query 行。SELF-WRITE 不等于「映射在权重里」的充分证明（MLP 仍需配合）；头间交互使单头跌幅低估联合贡献（C3 超可加教训），HEAD-UNRESOLVED 不入排除集。跨运行锚只锚种子不变量（R-MET-51）；D_none 复现 C3 数值是跨轮锚（报告级）。')

'''
s=s[:i0]+new_rule+s[i1:]

i0=s.index('def arm_names(spec):')
i1=s.index('def dependencies():')
new_names='''def arm_names(spec):
    names=['base']
    names+=['att0-self','att0-nonself','att0-self-rnd1','att0-nonself-rnd1','att0-none']
    names+=[f'att0-h{h}' for h in range(NH)]
    names+=['sham@0']
    return names


def arm_specs():
    arms=[dict(name='base',mode='none',chan='none',layers=[],tgt='none',kind='',head=None)]
    for nm,kind,tgt in (('att0-self','self','noun'),('att0-nonself','nonself','noun'),
                        ('att0-self-rnd1','self','rnd1'),('att0-nonself-rnd1','nonself','rnd1')):
        arms.append(dict(name=nm,mode='mask',chan='att',layers=[0],tgt=tgt,kind=kind,head=None))
    arms.append(dict(name='att0-none',mode='cut',chan='att',layers=[0],tgt='noun',kind='',head=None))
    for h in range(NH):
        arms.append(dict(name=f'att0-h{h}',mode='headcut',chan='att',layers=[0],tgt='noun',kind='',head=h))
    arms+=[dict(name='sham@0',mode='none',chan='none',layers=[],tgt='none',kind='',head=None)]
    assert len({a['name'] for a in arms})==len(arms)
    return arms


'''
s=s[:i0]+new_names+s[i1:]

s=s.replace("'tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/real_object_color_atlas.py'",
            "'tests/gpt5/unaided_colour_c2_write_path_localize.py','tests/gpt5/unaided_colour_c3_write_layers.py','tests/gpt5/real_object_color_atlas.py'")
s=s.replace("'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',",
            "'tests/gpt5/result/unaided_colour_c2_write_path_v2/conclusion.json',\n           'tests/gpt5/result/unaided_colour_c3_write_layers_v1/conclusion.json',")
s=s.replace("'research/gpt5/docs/COLOUR_C2_WRITE_PATH_PREREG_v1.md','research/gpt5/docs/COLOUR_C3_WRITE_LAYERS_PREREG_v1.md'",
            "'research/gpt5/docs/COLOUR_C3_WRITE_LAYERS_PREREG_v1.md','research/gpt5/docs/COLOUR_C4_DONOR_PREREG_v1.md'")

s=s.replace("title='无档案物名问色：写入层单层分解与嵌入充分性——B0–B3 拆解 + 物名钉死嵌入（C3）',",
            "title='无档案物名问色：层 0 注意力供体溯源——源掩码 self/nonself + 40 头单切普查（C4）',")
s=s.replace("hypothesis='主假设（首层查表）：写入集中于层 0–1，mlp-cut1@0 跌幅显著且恢复召回 ≥50%；备择一（分散协同）：写入分散于 0–3 且超可加（SUPER-ADDITIVE）；备择二（静态码）：emb-noun 钉死嵌入行为保留 ≥75%（EMB-SUFFICIENT，早层只是放大器）；备择三（交互主导）：无单层信号但 cutall 显著；备择四：cutall 亦无信号（NO-WRITE-SIGNAL）。',",
            "hypothesis='主假设（自聚合）：SELF-WRITE——att0 让物名读自己的嵌入交给 MLP，att0-self 跌幅显著、att0-nonself 不显著；备择一（上下文）：CONTEXT-WRITE——att0-nonself 显著、att0-self 不显著；备择二：MIXED-DONOR（两者均显著）；备择三：头级弥散（≥10 头显著）；备择四：D_none 亦不显著（NO-LAYER0-ATT-SIGNAL，须修 C3 读法）。',")
s=s.replace("dataset=old['dataset']|dict(id='unaided-colour-c3-write-layers',revision='v1',case_count=390,exposure=RULE['material']),",
            "dataset=old['dataset']|dict(id='unaided-colour-c4-donor',revision='v1',case_count=390,exposure=RULE['material']),")
s=s.replace("layers=list(WIN),","layers=[0],nh=NH,")
s=s.replace("assert A==38 and len(names)==len(set(names))","assert A==47 and len(names)==len(set(names))")
s=s.replace("archive_reason='COLOUR_C3_WRITE_LAYERS_PREREG_v1 的预注册执行：把 C2 确认的写入窗口（≤B3）拆为单层切断/全切-单层恢复/可加性分解（mlp 与 att 两通道），并以「物名位置残差全程钉死为 token 嵌入」臂检验颜色映射是否已含于实体静态嵌入码（EMB-SUFFICIENT 判）。行为终点（M/KL/首 token）作硬判据，机制剖面只作描述性存档。材料为 C1 同一已开放 OLD 390 题逐位复用；随机对照位置集与 C2 共用 MATERIAL_TAG（逐位相同，跨轮可比）。中心无同口径运行（方法键与关键词查重）。',",
            "archive_reason='COLOUR_C4_DONOR_PREREG_v1 的预注册执行：拆解 C3 证实的层 0 注意力写入者——源掩码臂（物名 query 行只看自己/禁止自己，+rnd1 对照）分解原料来源（self vs 上下文），40 个单头切断臂普查层 0 头级承载（BH 40 族），att0-none 作跨轮参照（须复现 C3 att-cut1@0 ≈1.561）。行为终点作硬判据，层 0 逐头贡献范数只作描述性存档。材料为 C1 同一已开放 OLD 390 题逐位复用。中心无同口径运行（方法键与关键词查重）。',")
s=s.replace("assert fam['mlp']>0 and fam['att']>0 and fam['emb']>0,'arm-family wiring gate failed: restore/freeze must change the forward'",
            "assert fam['mask']>0 and fam['head']>0,'arm-family wiring gate failed: mask/headcut must change the forward'")
s=s.replace("(REH/'c3-profile.md').exists()","(REH/'c4-profile.md').exists()")
s=s.replace("operation='C3 写入层分解技术试跑'","operation='C4 供体溯源技术试跑'")
s=s.replace("schema='unaided-colour-c3-write-layers.conclusion.v1'","schema='unaided-colour-c4-donor.conclusion.v1'")
s=s.replace("(out/'c3-profile.md')","(out/'c4-profile.md')")
s=s.replace("keep('c3-profile.md','derived')","keep('c4-profile.md','derived')")
s=s.replace("('conclusion.json','technical.json','arm-names.json','c3-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl')",
            "('conclusion.json','technical.json','arm-names.json','c4-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl')")
s=s.replace("profile=['# C3 写入层分解剖面","profile=['# C4 层 0 供体溯源剖面")
s=s.replace("profile+=['','窗口与全局统计：','',","profile+=['','掩码与头级统计：','',")
s=s.replace("f\"D_mlp(cutall)={res['all']['mlp']['mean']:.3f} [{res['all']['mlp']['lo']:.3f}, {res['all']['mlp']['hi']:.3f}] d={res['all']['mlp']['d']} p={res['all']['mlp']['p']:.4f} pass={res['all']['mlp']['pass']}\",\n        f\"D_att(cutall)={res['all']['att']['mean']:.3f} [{res['all']['att']['lo']:.3f}, {res['all']['att']['hi']:.3f}] d={res['all']['att']['d']} p={res['all']['att']['p']:.4f} pass={res['all']['att']['pass']}\",\n        f\"可加性 A={add['mean']:.3f} [{add['lo']:.3f}, {add['hi']:.3f}] p={add['p']:.4f}\",\n        f\"EMB retained={retained:.3f}（drop d={stemb['d']}）；PIN 对照 fail={pin_fail}\",",
            "f\"D_none={res['all']['none']['mean']:.3f} d={res['all']['none']['d']} p={res['all']['none']['p']:.4f} pass={res['all']['none']['pass']}（C3 锚 1.561）\",\n        f\"D_self={res['all']['self']['mean']:.3f} d={res['all']['self']['d']} pass={res['all']['self']['pass']}；D_nonself={res['all']['nonself']['mean']:.3f} d={res['all']['nonself']['d']} pass={res['all']['nonself']['pass']}\",\n        f\"A_mask={add['mean']:.3f} [{add['lo']:.3f}, {add['hi']:.3f}] p={add['p']:.4f}\",\n        f\"显著头 {res['heads_note']}；掩码 Δspec pass_bh={res['spec_any']}\",")
open(p,'w',encoding='utf-8').write(s)
print('PART1_OK',len(s))
