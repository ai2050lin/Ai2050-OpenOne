# -*- coding: utf-8 -*-
"""P4113 THEOREM_INVENTORY v1.5: 跨词表污染勘误 + T7/T8/T15 向量升级 (零 GPU)
生成 research/glm5/docs/previews/THEOREM_INVENTORY_v1_5.md 并机器校验。
v1.4 -> v1.5 勘误记录 (P4110/P4111/P4112 冻结证据):
  【重大勘误】P4105/P4106/P4107 的 qwen/gemma 实体词法 ABSENT 结论为词表
  伪迹: 该三相共用 GLM 分词器构建实体词表再以 qwen/gemma lm_head 读出
  (36/36 实体 ids 跨词表全不同, GLM ids 在 qwen 词表解码为无关 token)。
  正确词表复测 (P4110, 各模型自身分词器+缓存状态):
    T7: qwen 态通道 ABSENT_RELATIVE->PRESENT_RELATIVE; 三模型态携带全 PRESENT;
        状态 PARTIAL 保持 (差分侧 gemma 未测, 因果链仅 GLM)
    T8: 「实体词法深带重建=GLM 特异件」表述撤销——现象三模型普遍
        (LEX/PERM 全 PRESENT); 状态 CLOSED->PARTIAL (因果链 swap-tok/patch
        仍仅 GLM; 跨模型观察级成立)
    T15: GLM/qwen UNKNOWN->PRESENT (P4111 同口径 ridge CV); 新增定量梯度
        (e64: gemma≈null<glm 1.15x<qwen 1.4x) 与类内分解 (P4112 实体特异
        三模型 SURVIVES, 调度 glm L22-25 < gemma L27 ≈ qwen L28); OPEN->PARTIAL
  新 trap 登记: 跨模型脚本共享 TOK_PATH=词表污染; entity_vocab 必须自带
  decode 回读断言 (合成 selftest 用合成词表抓不到真实词表错配)。
  T7: 证据链 +P4099/4105/4106/4107; qwen 分量 UNKNOWN->ABSENT (态通道配对置换
      相对化门全层零命中 P4107 ABSENT_RELATIVE; 差分 CLEAN P4099); 状态 OPEN->PARTIAL
  T8: 证据链 +P4105/4106 (跨模型收口: 实体词法深带重建=GLM 特异); 状态 CLOSED 不变
  T9: 主张扩展 (P4104 NO_SUBGROUP_EFFECT: 末段 gap 方向=干扰性方向, 正/负子群去投影均改善);
      证据链 +P4104
  T13: 证据链 +P4103/4104; qwen 尾部选择效应开放由 P4103 TRUE_ALTERNATION 闭合
  T14: qwen 分量 UNKNOWN->PRESENT (P4099 末段局部形态); 三模型梯度谱定案
      (gemma 全层 > GLM 局部带 > qwen 仅末 3 层); 状态 OPEN->PARTIAL
"""
import argparse, json, os, re, sys, time

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(BASE, 'research', 'glm5', 'docs', 'previews', 'THEOREM_INVENTORY_v1_5.md')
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
    ('T7', '态携带通道(实体表面词在态中可读;差分通道另计)',
     '实体表面词信息在残差态中可经 norm-lens 线性读出(态携带通道),与类差分通道(ISA-BASE,无实体词法)并行。v1.5 重大勘误(P4110):v1.4 的 qwen ABSENT/gemma ABSENT 为跨词表伪迹(P4099/4105/4106/4107 共用 GLM 分词器构建实体词表)——正确词表+统一配对置换相对门(N_PERM=200,句-实体标签置换)下三模型深带全部命中:GLM 13/13(medΔ 峰 0.43@L35)、qwen 13/13(medΔ 峰 0.37@L36,浅带 L3-15 命中经 P4112 类内置换证伪为类级信号)、gemma 10/10(量级小 0.01-0.06)。差分通道:GLM CLEAN(P4081)、qwen CLEAN(P4099)、gemma 未测。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4070, 4079, 4081, 4099, 4105, 4106, 4107, 4110, 4112],
     '任一模型差分方向在 norm-lens 口径下出现实体词法;或态携带成分随条件化系统性改变;或类内置换(P4112 口径)复测实体特异信号消失(则态携带=纯类级,T7 向量需降级)。',
     'PARTIAL'),
    ('T8', '实体表面词清洗-重建双相载体(现象跨模型普遍;因果链与通路模型特异)',
     '实体表面词在三模型残差态中均呈可读谱:浅带类级信号->中带谷->深带实体特异重建(P4110 z 曲线三段式跨模型;P4112 类内置换实体特异 SURVIVES)。层位调度模型分化:重建起点 glm L22-25 最早、gemma L27≈qwen L28(谷位 glm L17 / qwen L21-27 / gemma 浅谷),幅度 glm≈qwen≫gemma(medΔ 0.43/0.37/0.06)。GLM 因果链(仅 GLM 已证):换实体 patch 重建自足(P4088,L26-34 窗)、swap-tok 镜像翻转+epos 零效应=词法源 token 身份(P4091)、MLP 本地合成通道(P4086)、L24h9 焦点头三重复现(P4095)。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4079, 4081, 4083, 4086, 4088, 4091, 4095, 4105, 4106, 4110, 4112],
     '跨模型观察级已立(P4110/P4112)。剩余开放:qwen/gemma 因果链移植(swap-tok/patch 在两模型复现或失败——失败则「重建自足」为 GLM 特有机制);或类内置换在留出句式族复测实体特异消失(观察级降回类级)。',
     'PARTIAL'),
    ('T9', 'gemma 漂移噪声(类共享几何再对准,类词空间对齐;末段 gap 方向=干扰方向)',
     'gemma 深层漂移轴是类共享几何再对准噪声且与类词读出子空间显著对齐(z=9.91,6.2 倍富集,P4085 G-G1);去轴改善是均值效应(少数句大幅抬升主导,91/252 句 true_part +3.65),位移符号按类词常量二值分化(类共享组合方向);「推离真类词」线性机制被否证(位移背离真类词但 margin 改善)。v1.4 扩展(P4104 NO_SUBGROUP_EFFECT):末段类差 gap 方向整体是干扰性方向——按逐句投影符号分层后,正投影子群(43 句)去投影 disc 也上升 +2.69,负子群上升更多 +4.80,干扰解除与投影符号无关;L31/32 间接正效应超过 L33 直接负效应。含义修正(P4108 DISTRIBUTIVE_LINEAR):类判别信息本身是线性可分的(全层 ridge CV acc 0.81-1.00),但冗余编码于分布式子空间——gap 方向只承载约 cos²≈0.14 的共享成分且自身混有干扰分量,故「单方向去投影/注入」既不能摧毁也不能干净读出类信息;类间信息不走「组均值差方向」这一单一承载,而非不走线性编码。',
     ('N/A', 'N/A', 'REQUIRED'),
     [4065, 4077, 4085, 4104, 4108],
     '去轴增益在留出实体/句式族消失;或逐句水平增益普遍化(非重尾均值);或发现某子群(按投影符号/实体/句式分层)去投影确实受损(干扰方向解释被限定);或发现去除 gap 方向后 ridge CV acc 大幅下降(gap 是必要承载而非冗余成分)。',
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
     '三问拆分裁决(P4090 gemma=WRITE_BAND_ATTN_NEURON 触发可证伪条件):①神经元特异跨模型保守(GLM 14.5-15.4/qwen 15.4-22.9 norm 口径更强/gemma 8.1-8.6,全部≥2);②「宽梯度散射」仅 GLM(0.184)/qwen(0.129) 成立,gemma 漂移轴=带状(25,34) frac 0.775;③「MLP 主导」仅 GLM(92.7x)/qwen(5.85x),gemma=ATTN 主导(0.59,norm 0.53 一致)。v1.3 证据扩链:使能轴语义对称化定案(P4093 gemma ENABLING_AXIS_ABSENT——条件 gap 仅末段 L30-33 显著且类间方向不共享 cos 0.064,但注入因果效力成立 P4097 INJ_ONLY);qwen 清单双层结构(P4096:核心 26 单元跨臂稳定 Jaccard z=5.22+尾部 24 单元族分化 eta² p=0.005)。v1.4 证据扩链:qwen 尾部负相关选择效应已排除(P4103 TRUE_ALTERNATION——匹配选择流程的置换 null 200 次 mean +0.013/min −0.34,实测 −0.632 远超其外 p=0.000),写入单元三层组织定案:跨族稳定核心主干(26 单元,载荷 9%)+族特异臂互补交替边缘(24 单元)+符号混杂;gemma 类差信息不走线性 gap 方向(P4104 去投影双子群均改善+P4108 线性可分性检验)。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4066, 4084, 4089, 4090, 4093, 4096, 4097, 4103, 4104, 4108],
     'v1.2 可证伪条件「gemma 条件使能轴存在性检验」已由 P4093 执行并命中(ABSENT),语义拆分为:使能轴=GLM/qwen 专属件,神经元特异保守=gemma 亦有(通过末段私有 gap 的 ATTN 通路)。qwen 尾部选择效应开放已由 P4103 闭合(TRUE_ALTERNATION)。剩余开放=交替使用的功能意义(为何互补);或某模型神经元特异在更大 null 下消失。',
     'PARTIAL'),
    ('T14', '类差方向=重尾均值构造(均值方向≠典型句方向;三模型梯度谱)',
     '类间差向量(ISA-BASE 组均值差)由少数句的巨大投影主导,逐句投影中位数与均值方向反号。三模型普查(P4099 qwen + GLM P4085/P4087 + gemma P4097)构成梯度谱:gemma 全层普遍(G-C2 去投影反常 +3.89 根因)、GLM 漂移轴局部带(91/252 句 true_part +3.65 主导,med −0.735 vs 均值 +0.549 裂口)、qwen 仅末 3 层 L37-39 弱出现而深带 L28-36 全干净(0/12 类反例)。含义:组均值差方向具有群体级因果效力(P4097 注入 +4.36 null max +0.30,剂量单调)但不是逐句方向;重尾程度跨模型分层,与「类差计算深度」相关。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4085, 4087, 4097, 4099],
     '重尾可由删除 top 1% 投影句消除(均值稳健化后组均值方向与中位方向收敛);或发现重尾与层深度的关联为材料族伪影(换材料族重测收敛)。',
     'PARTIAL'),
    ('T15', '类判别信息=分布式线性子空间(gap 方向仅为小份额成分;三模型保守)',
     'ISA/BASE 条件判别信息在全部层可被线性探针读出(5-fold ridge CV),权重能量高度分散:top-64 维(1.2-1.6% 维度)仅携 10-17% 能量,PR(有效参与维)real 620-1760 远超协方差 null 2-400(P4112);探针主方向与组均值差(gap)方向共享 cos 0.35-0.43(cos²≈12-18%,三模型同域)。跨模型定量梯度(P4111 同口径):acc 曲线 glm/qwen 全层 1.000 饱和(连 embedding 层即 0.995-1.0)而 gemma 0.81-1.00 三段式有中谷;e64 超出比 gemma≈1.0x(纯分布式)<glm ≤1.15x<qwen ≤1.4x(mild 集中,显著性未定,仅描述记录)。P4112 类内分解:实体特异与类级 boost 双层结构,类级浅带即可读(gemma 最大),实体特异深带才出现。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4093, 4097, 4104, 4108, 4111, 4112],
     '某模型在 ISA 句面词法剥离(换写作模板族)后 acc 仍 1.0 且 e64 显著集中(top-8 维>50% 能量,正经置换 p 值)——该模型低维承载,T15 需收窄;或 gemma 去除 top-1 探针方向后 acc 大幅下降(非分布式)。',
     'PARTIAL'),
]


def load_thms():
    return [dict(zip(
        ('id', 'title', 'claim', 'vec', 'evidence', 'falsifier', 'status'), t))
        for t in THEOREMS]


def render_md(thms, ts):
    L = ['# THEOREM_INVENTORY v1.5 — 模型特异件清单(P4082 建立经 P4083-4112 证据勘误)',
         '',
         f'> 生成时间 {ts}。v1.4 变更:T7 跨模型收口(qwen 分量 UNKNOWN->ABSENT,'
         'P4099 差分 CLEAN+P4107 态通道配对置换相对门 ABSENT_RELATIVE);'
         'T9 扩展(末段 gap 方向=干扰性方向,P4104);T13 扩链(qwen 尾部选择效应'
         '由 P4103 TRUE_ALTERNATION 闭合);T14 三模型梯度谱定案(qwen 分量 '
         'UNKNOWN->PRESENT,P4099);T8 证据链补跨模型收口(P4105/4106)。'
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
          '漂移噪声/干扰方向=gemma 特有(T9);罚域/补偿=GLM 已证(T5/T6);实体词法清洗-重建=现象跨模型普遍+因果链 GLM-only(T8,v1.5 勘误);'
          '写入算子=神经元特异保守+通路模型特异(T13);重尾均值构造=三模型梯度谱(T14);'
          '类判别=三模型分布式子空间+梯度(T15,v1.5 升级);'
          '态携带=三模型全 PRESENT(T7,v1.5 勘误)。',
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
        # trap-D: T8 勘误后 PARTIAL 且含 P4110/P4112; T7/T15 三 PRESENT
        t8 = [t for t in thms if t['id'] == 'T8'][0]
        assert t8['status'] == 'PARTIAL' and 4110 in t8['evidence'] \
            and 4112 in t8['evidence'], 'trap-D T8'
        t7 = [t for t in thms if t['id'] == 'T7'][0]
        assert t7['vec'] == ('PRESENT', 'PRESENT', 'PRESENT'), 'trap-D T7'
        t15 = [t for t in thms if t['id'] == 'T15'][0]
        assert t15['vec'] == ('PRESENT', 'PRESENT', 'PRESENT') \
            and t15['status'] == 'PARTIAL', 'trap-D T15'
        t14 = [t for t in thms if t['id'] == 'T14'][0]
        assert t14["status"] == "PARTIAL", 'trap-D T14'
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
