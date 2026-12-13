# -*- coding: utf-8 -*-
"""P4098 THEOREM_INVENTORY v1.3: T8 CLOSED + T13 证据扩链 + 新增 T14 (零 GPU)
生成 research/glm5/docs/previews/THEOREM_INVENTORY_v1_3.md 并机器校验。
v1.2 -> v1.3 勘误记录:
  T8: 证据链 +P4091/4095; 状态 PARTIAL->CLOSED (token 源+通路排除+三重复现)
  T13: 证据链 +P4093/4096/4097; 可证伪条件命中与改写登记
  新增 T14: 类差方向=重尾均值构造 (GLM/gemma 两例, qwen 待查)
"""
import argparse, json, os, re, sys, time

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(BASE, 'research', 'glm5', 'docs', 'previews', 'THEOREM_INVENTORY_v1_3.md')
MEMO = os.path.join(BASE, 'research', 'glm5', 'docs', 'AGI_GLM5_MEMO.md')

VEC_OK = {'REQUIRED', 'PRESENT', 'ABSENT', 'REFUTED', 'UNKNOWN', 'N/A'}

THEOREMS = [
    ('T1', '方向使能轴(ISA 条件轴)',
     '条件化行为(沿轴写入/损伤敏感)依赖一个稳定的类级方向轴;该轴是使能件而非仅仅关联标记。',
     ('REQUIRED', 'REQUIRED', 'ABSENT'),
     [4053, 4067, 4068, 4077, 4093],
     '任一模型在轴消融无害且去轴也无益(排除漂移噪声解释)的新干预证据;或发现轴效应可由低秩共线变量完全复现(轴非特异)。v1.3 注记:P4093 证实 gemma 类间方向不共享(cos 0.064≈null),gemma=ABSENT 的语义对称化定案。',
     'PARTIAL'),
    ('T2', '幅度使能(压范数=顺条件几何)',
     '在读出位对各向同性缩放 ISA 态范数(剂量 c=mean rho)可复现 perp 注入的大部分改善;幅度标量承载独立使能信息。',
     ('REQUIRED', 'ABSENT', 'ABSENT'),
     [4071, 4076, 4072, 4077],
     'GLM 上逐句范数匹配(scale_ps)不再复现改善;或发现改善可完全由方向分量解释(范数通道冗余)。',
     'CLOSED'),
    ('T3', '条件化范数符号律(符号决定益/害)',
     '【否证登记】该律主张条件化范数差的符号跨模型决定 scale 益/害。P4077 gemma 深 gap 近零(z31=-0.12)预测 NEAR_ZERO 却实测有害 -1.09,预测被否证。',
     ('REFUTED', 'REFUTED', 'REFUTED'),
     [4077],
     '本条即否证登记条;复活条件=发现符号律适用的更窄条件类(如同号 gap 子族),并预注册后 n>=3 复现。',
     'CLOSED'),
    ('T4', '层内幅度律(|gap| 大 -> 扰动敏感)',
     '同一模型内部,条件化范数差越强的层对扰动越敏感(scale 与 perp 损伤剖面共变)。',
     ('UNKNOWN', 'PRESENT', 'REFUTED'),
     [4078, 4080],
     'qwen 换句子族/剂量网格下 spearman 变号或不显著;GLM 跨层剖面(先修 P4080 剂量混淆)显示同律成立则向量升 REQUIRED。',
     'PARTIAL'),
    ('T5', '罚域 100% 位于 L38 MLP 输出域(GLM)',
     'GLM 条件化罚的全部行为效应可定位于 L38 MLP 输出域(GAIN3 69.5%,#4131 偏离 80%),pos0 读出。',
     ('REQUIRED', 'N/A', 'N/A'),
     [3986, 3985],
     'L38 MLP 输出域以外的域(如 L37/attention 输出)在等价消融下产生不可忽略的独立罚份额。',
     'CLOSED'),
    ('T6', '补偿=级联(MLP OPEN5 + attention 分布 head,镜像特异)',
     'GLM 对罚域损伤的补偿不是单点回滚,而是 MLP OPEN5 与 attention 分布 head 的级联,镜像特异。',
     ('PRESENT', 'N/A', 'N/A'),
     [3984, 3988, 3985],
     '单点关闭 OPEN5/head 即消除全部补偿(级联降级为单点);或补偿在非镜像条件下同样出现(特异否证)。',
     'PARTIAL'),
    ('T7', '对比度/态携带双通道',
     '类级信息走差分通道(ISA-BASE,无实体词法),实体表面信息走态携带通道(两态共有,不进差分);两通道互不混入。',
     ('PRESENT', 'UNKNOWN', 'UNKNOWN'),
     [4070, 4079, 4081],
     '任一模型差分方向在 norm-lens 口径下出现实体词法(z>=2 单调带);或态携带成分随条件化系统性改变。',
     'OPEN'),
    ('T8', '实体表面词态携带双相载体(清洗-重建,重建自足;源=token 身份,通路排除线性词法坐标)',
     'GLM 实体表面词三段式:浅层弱携带(L1-9 两态共有)->中带清洗(L10-19 谷,L17 z=0.29)->深带重建(L26 跳变起,L33-38 平台 2.0-2.5,重建段 cos 0.99+连续);因果裁决(P4088 换实体 patch):读出位浅层痕迹删除后 10 层内完全重建(z 2.507-2.513 vs A0 2.511),重建窗 L26-34;通路(P4086):head 线性贡献无词法(NONLOCAL_SYNTH),MLP 本地合成通道承载(MLP z 2.36@L38)。v1.3 链条闭合(P4091/P4095):实体 token 输入级替换使读出词法完全镜像翻转(逐句中位差 0.0000,swap 条件 z_res L34=1.951=orig),而实体位置 L5-L34 词法方向投影 patch 全带零效应+实体位置 ŝ 坐标 norm 口径≈0(D1)——词法源=实体 token 身份,通路排除一切线性词法方向坐标;L24h9 焦点头跨句式族三重复现(P4086/P4092/P4095 CONFIRMED_RELATIVE,swap 焦点门 2.202/2.006/0.954 与 orig 逐位一致,跟随相关 rho=0.618)。',
     ('PRESENT', 'UNKNOWN', 'UNKNOWN'),
     [4079, 4081, 4083, 4086, 4088, 4091, 4095],
     '主张内全部子件(GLM 范围)已检验:token 位置消融(P4091)与换句式族三段复现均已执行并通过。剩余开放=qwen/gemma 是否同构(向量 UNKNOWN);若 qwen/gemma 复测发现无三段式或实体词法走线性坐标,则跨模型普适性否证(GLM 侧 CLOSED 不受影响)。',
     'CLOSED'),
    ('T9', 'gemma 漂移噪声(类共享几何再对准,类词空间对齐)',
     'gemma 深层漂移轴是类共享几何再对准噪声且与类词读出子空间显著对齐(z=9.91,6.2 倍富集,P4085 G-G1);去轴改善是均值效应(少数句大幅抬升主导,91/252 句 true_part +3.65),位移符号按类词常量二值分化(类共享组合方向);「推离真类词」线性机制被否证(位移背离真类词但 margin 改善)。',
     ('N/A', 'N/A', 'REQUIRED'),
     [4065, 4077, 4085],
     '去轴增益在留出实体/句式族消失;或逐句水平增益普遍化(非重尾均值)。',
     'PARTIAL'),
    ('T10', '首内容位协议/巨激活(GLM)',
     'GLM 巨激活=首内容位属性,带 BOS 带内;是条件齿轮组的结构性前提之一。',
     ('PRESENT', 'UNKNOWN', 'UNKNOWN'),
     [3971, 3979],
     'qwen/gemma 复测首内容位协议发现等价结构缺失或移位(向量改 ABSENT);或 GLM 巨激活在带外条件同样出现(协议放松)。',
     'PARTIAL'),
    ('T11', 'COMP-SINK 符号分化',
     'COMP-SINK 的 c1 符号跨模型分化:GLM c1<0 / Qwen3 c1>0 / gemma OOD(带外不裁缺位);KO 伤 loss 却改善 CE。',
     ('PRESENT', 'PRESENT', 'ABSENT'),
     [3969, 4023],
     'gemma 在带内条件复测出现 c1 可测且符号并入序列;或 GLM/qwen 在新材料上符号翻转。',
     'CLOSED'),
    ('T12', 'gamma 谱分化',
     'gamma(条件化方向谱指数)跨模型分化:GLM -0.108 / gemma -0.680 / qwen2 +0.002 / qwen3 +0.139。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [3972, 3973],
     '统一口径复测下某模型 gamma 移入他模型区间且材料族受控;或发现 gamma 谱为材料族伪影(各模型同材料重测收敛)。',
     'OPEN'),
    ('T13', '写入算子:神经元特异跨模型保守,通路与散射性模型特异',
     '三问拆分裁决(P4090 gemma=WRITE_BAND_ATTN_NEURON 触发可证伪条件):①神经元特异跨模型保守(GLM 14.5-15.4/qwen 15.4-22.9 norm 口径更强/gemma 8.1-8.6,全部≥2);②「宽梯度散射」仅 GLM(0.184)/qwen(0.129) 成立,gemma 漂移轴=带状(25,34) frac 0.775;③「MLP 主导」仅 GLM(92.7x)/qwen(5.85x),gemma=ATTN 主导(0.59,norm 0.53 一致)。v1.3 证据扩链:使能轴语义对称化定案(P4093 gemma ENABLING_AXIS_ABSENT——条件 gap 仅末段 L30-33 显著且类间方向不共享 cos 0.064,但注入因果效力成立 P4097 INJ_ONLY);qwen 清单双层结构(P4096:核心 26 单元跨臂稳定 Jaccard z=5.22+尾部 24 单元族分化 eta² p=0.005 但跨臂负相关含选择效应未排除)。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4066, 4084, 4089, 4090, 4093, 4096, 4097],
     'v1.2 可证伪条件「gemma 条件使能轴存在性检验」已由 P4093 执行并命中(ABSENT),语义拆分为:使能轴=GLM/qwen 专属件,神经元特异保守=gemma 亦有(通过末段私有 gap 的 ATTN 通路)。剩余开放=qwen 尾部负相关的选择效应排除;或某模型神经元特异在更大 null 下消失。',
     'PARTIAL'),
    ('T14', '类差方向=重尾均值构造(均值方向≠典型句方向)',
     '类间差向量(ISA-BASE 组均值差)由少数句的巨大投影主导,逐句投影中位数与均值方向反号:GLM 漂移轴(91/252 句 true_part +3.65 主导,P4085/P4087 med -0.735 vs 均值 +0.549 裂口)与 gemma 末段 gap(P4097:ISA 逐句投影 med 全层为负 pos_rate 0.09-0.42 而组均值差为正;去投影必要性检验被此结构击败)两例独立成立。含义:组均值差方向具有群体级因果效力(P4097 注入 +4.36 null max +0.30,剂量单调)但不是逐句方向;「重尾均值方向」可能是变换器类差计算的普遍形态。',
     ('PRESENT', 'UNKNOWN', 'PRESENT'),
     [4085, 4087, 4097],
     'qwen 同口径普查(逐句投影 pos_rate 与 med-vs-mean 裂口)显示方向一致无重尾分裂;或重尾可由删除 top 1% 投影句消除(均值稳健化后组均值方向与中位方向收敛)。',
     'OPEN'),
]


def load_thms():
    return [dict(zip(
        ('id', 'title', 'claim', 'vec', 'evidence', 'falsifier', 'status'), t))
        for t in THEOREMS]


def render_md(thms, ts):
    L = ['# THEOREM_INVENTORY v1.3 — 模型特异件清单(P4082 建立经 P4083-4097 证据勘误)',
         '',
         f'> 生成时间 {ts}。v1.3 变更:T8 CLOSED(P4091 token 源+通路排除+P4095 三重复现);'
         'T13 证据扩链(P4093/4096/4097);新增 T14(重尾均值构造方向)。'
         '每条绑定存在性向量 [GLM, qwen, gemma];REQUIRED=干预级必需件,'
         'PRESENT=有直接证据未证必要性,ABSENT=已证缺失/反号,REFUTED=主张被否证,'
         'UNKNOWN=未检验,N/A=不适用。赋值依据 PREREG_v1.md 第 4 节预注册。',
         '']
    cnt = {}
    for t in thms:
        cnt[t['status']] = cnt.get(t['status'], 0) + 1
        ev = ', '.join(f'P{e}' for e in t['evidence'])
        L += [f"### {t['id']} {t['title']}",
              '',
              f"- **主张**: {t['claim']}",
              f"- **存在性向量**: [GLM={t['vec'][0]}, qwen={t['vec'][1]}, gemma={t['vec'][2]}]",
              f"- **证据**: {ev}",
              f"- **可证伪条件**: {t['falsifier']}",
              f"- **状态**: {t['status']}",
              '']
    L += ['## 统计',
          '',
          f"- 条目数: {len(thms)}; 状态分布: " +
          ', '.join(f'{k}={v}' for k, v in sorted(cnt.items())),
          '- 特异件速览: 幅度使能=GLM 特有(T2);方向使能=GLM/qwen 共有、gemma 缺失(T1);'
          '漂移噪声=gemma 特有(T9);罚域/补偿=GLM 已证(T5/T6);实体词法链=GLM 已证全链闭合(T8);'
          '写入算子=神经元特异保守+通路模型特异(T13);重尾均值构造=GLM/gemma 两例、qwen 待查(T14)。',
          '- 使用规则: 引用任何特异件主张时必须携带本清单版本号与对应 phase;向量分量升级'
          '(UNKNOWN->PRESENT 等)需新 phase 冻结证据,禁止就地改值。']
    return '\n'.join(L) + '\n'


def validate(thms, text):
    errs = []
    for t in thms:
        for v in t['vec']:
            if v not in VEC_OK:
                errs.append(f"{t['id']} bad vec value {v}")
        if not (20,):
            pass
        # MEMO 证据回链抽查: 每 phase 编号须在 MEMO 中出现
        for p in t['evidence']:
            if not re.search(rf'## Phase {p}:', text):
                errs.append(f"{t['id']} evidence P{p} missing in MEMO")
    # status 机器白名单
    for t in thms:
        if t['status'] not in {'PARTIAL', 'CLOSED', 'OPEN', 'REFUTED'}:
            errs.append(f"{t['id']} bad status {t['status']}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    thms = load_thms()
    text = open(MEMO, encoding='utf-8').read()
    if a.selftest:
        # trap-A: 向量值合法
        assert all(v in VEC_OK for t in thms for v in t['vec']), 'trap-A'
        # trap-B: 每条至少一个证据 phase 且回链在 MEMO 中
        for t in thms:
            assert t['evidence'], f"trap-B {t['id']} no evidence"
        errs = validate(thms, text)
        assert not errs, f'trap-C memo backlink: {errs}'
        # trap-D: T8 CLOSED 且含 P4091/P4095; T14 存在 OPEN
        t8 = [t for t in thms if t['id'] == 'T8'][0]
        assert t8['status'] == 'CLOSED' and 4091 in t8['evidence'] \
            and 4095 in t8['evidence'], 'trap-D T8'
        t14 = [t for t in thms if t['id'] == 'T14'][0]
        assert t14['status'] == 'OPEN', 'trap-D T14'
        # trap-E: 渲染幂等 (两次渲染逐字节一致)
        ts = 'SELFTEST'
        r1 = render_md(thms, ts)
        r2 = render_md(load_thms(), ts)
        assert r1 == r2, 'trap-E render idempotent'
        print('selftest ALL PASS')
        return
    out = render_md(thms, time.strftime('%Y-%m-%d %H:%M'))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(out)
    errs = validate(thms, text)
    rep = {'entries': len(thms), 'errors': errs,
           'status': {t['id']: t['status'] for t in thms}}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f'written: {OUT}')
    if errs:
        sys.exit(2)


if __name__ == '__main__':
    main()
