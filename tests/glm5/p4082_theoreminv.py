# -*- coding: utf-8 -*-
"""P4082 THEOREM 格式重估:模型特异件清单(零 GPU)
生成 research/glm5/docs/previews/THEOREM_INVENTORY_v1_2.md 并机器校验。
"""
import argparse, json, os, re, sys, time

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(BASE, 'research', 'glm5', 'docs', 'previews', 'THEOREM_INVENTORY_v1_2.md')
MEMO = os.path.join(BASE, 'research', 'glm5', 'docs', 'AGI_GLM5_MEMO.md')

VEC_OK = {'REQUIRED', 'PRESENT', 'ABSENT', 'REFUTED', 'UNKNOWN', 'N/A'}

# (id, title, claim, vec(glm,qwen,gemma), evidence, falsifier, status)
THEOREMS = [
    ('T1', '方向使能轴(ISA 条件轴)',
     '条件化行为(沿轴写入/损伤敏感)依赖一个稳定的类级方向轴;该轴是使能件而非仅仅关联标记。',
     ('REQUIRED', 'REQUIRED', 'ABSENT'),
     [4053, 4067, 4068, 4077],
     '任一模型在轴消融无害且去轴也无益(排除漂移噪声解释)的新干预证据;或发现轴效应可由低秩共线变量完全复现(轴非特异)。',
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
    ('T8', '实体表面词态携带双相载体(清洗-重建,重建自足)',
     'GLM 实体表面词三段式:浅层弱携带(L1-9 两态共有)->中带清洗(L10-19 谷,L17 z=0.29)->深带重建(L26 跳变起,L33-38 平台 2.0-2.5,重建段 cos 0.99+连续);因果裁决(P4088 换实体 patch):读出位浅层痕迹删除后 10 层内完全重建(z 2.507-2.513 vs A0 2.511),重建窗 L26-34,"贯穿性残留"否证;通路(P4086):head 线性贡献无词法(NONLOCAL_SYNTH),MLP 本地合成通道承载(MLP z 2.36@L38 与重建带重合)。',
     ('PRESENT', 'UNKNOWN', 'UNKNOWN'),
     [4079, 4081, 4083, 4086, 4088],
     '实体 token 位置消融(比读出位 patch 更重)后深带重建消失;或换句式族三段结构不复现。',
     'PARTIAL'),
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
     '三问拆分裁决(P4090 gemma=WRITE_BAND_ATTN_NEURON 触发可证伪条件):①神经元特异跨模型保守(GLM 14.5-15.4/qwen 15.4-22.9 norm 口径更强/gemma 8.1-8.6,全部≥2);②「宽梯度散射」仅 GLM(0.184)/qwen(0.129) 成立,gemma 漂移轴=带状(25,34) frac 0.775;③「MLP 主导」仅 GLM(92.7x)/qwen(5.85x),gemma=ATTN 主导(0.59,norm 0.53 一致);语义不对称注记:GLM/qwen 轴=条件使能轴,gemma 轴=漂移轴(类词空间对齐噪声,P4085),gemma 去轴有益=移除 ATTN 噪声写入。',
     ('PRESENT', 'PRESENT', 'PRESENT'),
     [4066, 4084, 4089, 4090],
     'gemma 条件使能轴存在性检验(其条件 gap 深带近零[P4077],可能无使能轴);或某模型神经元特异在更大 null 下消失。',
     'PARTIAL'),
]


def load_thms():
    return [dict(zip(
        ('id', 'title', 'claim', 'vec', 'evidence', 'falsifier', 'status'), t))
        for t in THEOREMS]


def render_md(thms, ts):
    L = ['# THEOREM_INVENTORY v1.2 — 模型特异件清单(P4082 建立经 P4083-4090 证据勘误)',
         '',
         f'> 生成时间 {ts}。来源:THEORY_COMPOSITION v3.4/v3.5 + MEMO 冻结 phase。'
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
          '漂移噪声=gemma 特有(T9);罚域/补偿=GLM 已证(T5/T6);双通道与贯穿性=GLM 已证、'
          'qwen/gemma 待测(T7/T8)。',
          '- 使用规则: 引用任何特异件主张时必须携带本清单版本号与对应 phase;向量分量升级'
          '(UNKNOWN->PRESENT 等)需新 phase 冻结证据,禁止就地改值。']
    return '\n'.join(L) + '\n'


def validate(md_text, memo_text):
    """返回 (ok, errors)。逐条校验 PREREG 第 5 节规则。"""
    errs = []
    blocks = re.findall(r'^### (T\d+) .+$', md_text, flags=re.M)
    if len(blocks) != 13:
        errs.append(f'entry count {len(blocks)} != 13')
    for m in re.finditer(r'^### (T\d+).*$((?:\n(?!### ).*)*)', md_text, flags=re.M):
        tid = m.group(1)
        body = m.group(2)
        for field in ('主张', '存在性向量', '证据', '可证伪条件', '状态'):
            if f'**{field}**:' not in body:
                errs.append(f'{tid}: missing field {field}')
        vm = re.search(r'\[GLM=([^,\]]+), qwen=([^,\]]+), gemma=([^,\]]+)\]', body)
        if not vm or any(v not in VEC_OK for v in vm.groups()):
            errs.append(f'{tid}: bad existence vector')
        fm = re.search(r'\*\*可证伪条件\*\*: (.+)', body)
        if not fm or len(fm.group(1)) < 10:
            errs.append(f'{tid}: falsifier too short')
        st = re.search(r'\*\*状态\*\*: ([A-Z]+)', body)
        if not st or st.group(1) not in {'CLOSED', 'OPEN', 'PARTIAL'}:
            errs.append(f'{tid}: bad status')
        for pm in re.finditer(r'P(\d+)', body):
            pid = pm.group(1)
            if not re.search(rf'^## Phase {pid}:', memo_text, flags=re.M):
                errs.append(f'{tid}: dead phase link P{pid}')
        if tid == 'T3' and '否证' not in body:
            errs.append('T3: refuted claim not marked')
    return (len(errs) == 0, errs)


def run_selftest():
    log = lambda s: print(f'[{time.strftime("%H:%M:%S")}] {s}', flush=True)
    log('selftest begin')
    thms = load_thms()
    assert len(thms) == 13
    md = render_md(thms, 'SELFTEST')
    memo = open(MEMO, encoding='utf-8').read()
    ok, errs = validate(md, memo)
    assert ok, f'true doc rejected: {errs}'
    log('trap-A true doc PASS (12 entries, all fields, live phase links)')

    # trap-B: missing field
    bad = md.replace(f"### T1 {thms[0]['title']}\n\n- **主张**:",
                     f"### T1 {thms[0]['title']}\n\n- **XXX**:")
    ok, errs = validate(bad, memo)
    assert not ok and any('missing field 主张' in e for e in errs), errs
    # trap-C: illegal vector value
    bad2 = md.replace('[GLM=REQUIRED,', '[GLM=MAYBE,', 1)
    ok2, errs2 = validate(bad2, memo)
    assert not ok2 and any('bad existence vector' in e for e in errs2), errs2
    # trap-D: dead phase link
    bad3 = md.replace('P4053', 'P9999', 1)
    ok3, errs3 = validate(bad3, memo)
    assert not ok3 and any('dead phase link P9999' in e for e in errs3), errs3
    log('trap-B/C/D corrupted docs rejected PASS')
    log('selftest PASS')


def run_main():
    log = lambda s: print(f'[{time.strftime("%H:%M:%S")}] {s}', flush=True)
    log('main begin')
    thms = load_thms()
    ts = time.strftime('%Y-%m-%d %H:%M')
    md = render_md(thms, ts)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(md)
    memo = open(MEMO, encoding='utf-8').read()
    ok, errs = validate(md, memo)
    report = {
        'meta': {'phase': 4082, 'out': OUT, 'generated': ts},
        'n_valid': len(thms) if ok else 0,
        'errors': errs,
        'status_count': {},
        'added': [],
    }
    for t in thms:
        report['status_count'][t['status']] = \
            report['status_count'].get(t['status'], 0) + 1
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'result', 'p4082_theoreminv', 'report_main.json'),
              'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'validate ok={ok} errors={errs}')
    log(f"status_count={report['status_count']}")
    log('main PASS' if ok else 'main FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    (run_selftest if a.stage == 'selftest' else run_main)()
