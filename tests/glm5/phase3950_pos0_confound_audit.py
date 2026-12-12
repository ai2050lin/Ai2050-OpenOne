# -*- coding: utf-8 -*-
"""Phase 3950 (offline audit, ZERO forward / ZERO GPU).

目标：核验「位置 0 巨激活 + 词长稀释」单参数模型能在多大程度上替代解释
P6p / P6q / P6ac / P6ad / P6af / P6ag / P6ah 这条「词内计算平台 + 上下文压制
+ 单神经元载体」线。

单参数模型（只有一个自由参数 V）：
    ISO0 臂 prompt = 实体词本身，span = 全部 token（含位置 0）。
    若 #8833 只在「序列位置 0」以近常数幅度 V 放电、其余位置 ~0，
    则 span-mean = V / len_i ，其中 len_i = 该实体的 token 数。
    由此可预测：激活谱（median/mean/iqr/q90）、公共模份额 cm、
    类间方差比 r_iso0（L4）、以及 xtask 臂（span = 全部 token）的量级。

V 由「拟合 mean」唯一确定：V = obs_mean / mean(1/len)。

本脚本只做三件事：
  1) 用分词器离线算出 A/B 两套词表每个实体的 token 数与类别；
  2) 由单参数模型生成全部预测量，与 p6ag / p6q / p6v 的实测值并排输出；
  3) 复核 P6ag V4「注入充分性」读出位置是否落在左填充 pad 区。

运行：.venv/Scripts/python.exe -u -X utf8 tests/glm5/phase3950_pos0_confound_audit.py
输出：tests/glm5/result/phase3950_pos0_confound_audit/audit.txt + audit.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

OUT = Path('tests/glm5/result/phase3950_pos0_confound_audit')
MODEL_DIR = r'D:\AI2050\Ai2050-OpenOne\models\hf\glm4-9b-chat-hf'

lines = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    lines.append(s)
    print(s, flush=True)


def r_between_scalar(s, labels):
    """与 p6a_isa_first.r_between 同口径（组间平方和 / 总平方和），
    但作用在一维标量上。"""
    X = np.asarray(s, dtype=np.float64)
    X = X - X.mean()
    tot = float((X ** 2).sum())
    if tot <= 0:
        return 0.0
    bet = 0.0
    for j in sorted(set(labels)):
        sel = np.asarray(labels) == j
        k = int(sel.sum())
        if k == 0:
            continue
        m = float(X[sel].mean())
        bet += k * m * m
    return bet / tot


def cm_scalar(s):
    """公共模份额 = ||mean(D)||^2 / mean||D_i||^2 ，D 为去均值后的向量。
    一维退化情形：||mean(D)||^2 = 0 ，故改用「未去均值的公共方向份额」
    的对应量：mean^2 / mean(x^2)。"""
    x = np.asarray(s, dtype=np.float64)
    return float(x.mean() ** 2 / max((x ** 2).mean(), 1e-12))


def stats(v):
    return dict(median=round(float(np.median(v)), 4),
                mean=round(float(v.mean()), 4),
                iqr=round(float(np.percentile(v, 75) - np.percentile(v, 25)), 4),
                q90=round(float(np.percentile(v, 90)), 4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    P('tokenizer:', MODEL_DIR, '| bos_token =', tok.bos_token,
      '| pad_token_id =', tok.pad_token_id)

    import p6c_isa_expanded as p6cA
    import p6h_seed_replication as p6hB
    import p6k_gap_attention as p6k

    obs_p6ag = json.loads(Path('tests/gpt5/result/p6ag_neuron8833/report.json')
                          .read_text(encoding='utf-8'))
    # 实测 r_iso0(L4)：取自 _p6q_main.txt / _p6v_main.txt
    obs_r_iso0 = {'A': 0.5101, 'B': 0.5769}
    obs_r_iso0_l2 = {'A': 0.3887, 'B': 0.3959}
    obs_cm = {'A': obs_p6ag['cells']['A']['V2']['arms']['ko_rnd0']['cm'],
              'B': obs_p6ag['cells']['B']['V2']['arms']['ko_rnd0']['cm']}

    result = {'vocabs': {}}

    for tag, mod in (('A', p6cA), ('B', p6hB)):
        rows, ents, l1_names, gmap = mod.build_rows(False)
        P('')
        P('=' * 72)
        P(f'== 词表 {tag}   实体数 = {len(ents)}   类数 = {len(l1_names)}')
        enc = [tok.encode(e, add_special_tokens=False) for e, _ in ents]
        lens = np.array([len(x) for x in enc], dtype=np.float64)
        labels = [li for _, li in ents]

        # ---- 1. 词长 × 类别 的耦合（这是全部混淆的根源）----
        P(f'-- token 数分布：min {lens.min():.0f} / max {lens.max():.0f} '
          f'/ mean {lens.mean():.3f} / 单 token 占比 {np.mean(lens == 1):.3f}')
        P('-- 每类 token 数（均值 / 全部取值）')
        per_cls = {}
        for li, cname in enumerate(l1_names):
            sel = [i for i, l in enumerate(labels) if l == li]
            L = lens[sel]
            per_cls[cname] = dict(mean=round(float(L.mean()), 3),
                                  vals=sorted(set(int(x) for x in L)))
            P(f'   {cname:<6} mean={L.mean():.3f}  vals={sorted(set(int(x) for x in L))}')
        eta_len = r_between_scalar(1.0 / lens, labels)
        P(f'>> eta^2( 1/len | class ) = {eta_len:.4f}'
          f'   （词长本身就能解释这么多「类结构」）')

        # ---- 2. 单参数模型预测 ----
        v_iso = obs_p6ag['cells'][tag]['V1']['iso']
        V = v_iso['mean'] / float((1.0 / lens).mean())
        P(f'-- 单参数模型：V = obs_mean / mean(1/len) = {V:.1f}')
        pred = stats(V / lens)
        P(f'   激活谱  预测 median {pred["median"]:.1f} / 实测 {v_iso["median"]:.1f}'
          f' | mean 预测 {pred["mean"]:.1f} / 实测 {v_iso["mean"]:.1f}'
          f' | iqr 预测 {pred["iqr"]:.1f} / 实测 {v_iso["iqr"]:.1f}'
          f' | q90 预测 {pred["q90"]:.1f} / 实测 {v_iso["q90"]:.1f}')
        pred_r = r_between_scalar(V / lens, labels)
        P(f'   r_iso0(L4) 预测 {pred_r:.4f} / 实测 {obs_r_iso0[tag]:.4f}'
          f'   （差 {pred_r - obs_r_iso0[tag]:+.4f}）')
        # 方差分解：设 L4 的总方差 = 长度驱动（r = pred_r） + 内容（r 取 L2 实测）
        # 且两者正交，则 r_obs = w*pred_r + (1-w)*r_L2  =>  w = (r_obs-r_L2)/(pred_r-r_L2)
        r_l2 = obs_r_iso0_l2[tag]
        w = (obs_r_iso0[tag] - r_l2) / max(pred_r - r_l2, 1e-9)
        P(f'   方差分解：r_L2(内容基线) = {r_l2:.4f}  →  长度驱动方差份额 w = {w:.4f}'
          f'  （假设内容 r 自 L2 到 L4 不变、且与长度正交）')
        pred_cm = cm_scalar(V / lens)
        P(f'   公共模份额 cm 预测 {pred_cm:.4f} / 实测 {obs_cm[tag]:.4f}')

        # ---- 3. xtask 臂（p6k STD prompt，span = 全部 token）----
        krows = [r for r in p6k.build_rows(False) if r['arm'] == 'STD']
        klens = np.array([len(tok.encode(r['prompt'], add_special_tokens=False))
                          for r in krows], dtype=np.float64)
        v_xt = obs_p6ag['cells'][tag]['V1']['xtask']
        kpred = stats(V / klens)
        P(f'-- xtask 臂：prompt token 数 min {klens.min():.0f} / max {klens.max():.0f}'
          f' / mean {klens.mean():.2f}')
        P(f'   激活谱  预测 median {kpred["median"]:.4f} / 实测 {v_xt["median"]:.4f}'
          f' | iqr 预测 {kpred["iqr"]:.4f} / 实测 {v_xt["iqr"]:.4f}'
          f' | 隐含 V = {v_xt["median"] * float(np.median(klens)):.1f}')
        P(f'   FULL 臂实测 median = {obs_p6ag["cells"][tag]["V1"]["full"]["median"]:.4f}'
          f'  →  FULL 臂实体位于位置 '
          f'{len(tok.encode(mod.FEWSHOT, add_special_tokens=False))}，无位置 0 巨激活')

        result['vocabs'][tag] = dict(
            n_ent=len(ents), lens=[int(x) for x in lens],
            per_class_len=per_cls, eta2_invlen_by_class=round(eta_len, 4),
            V=round(V, 1),
            iso_pred=pred, iso_obs=v_iso,
            r_iso0_pred=round(pred_r, 4), r_iso0_obs=obs_r_iso0[tag],
            r_iso0_l2_obs=r_l2, len_variance_share=round(w, 4),
            cm_pred=round(pred_cm, 4), cm_obs=obs_cm[tag],
            xtask_pred=kpred, xtask_obs=v_xt,
            fewshot_tokens=len(tok.encode(mod.FEWSHOT,
                                          add_special_tokens=False)))

    # ---- 4. P6ag V4 注入充分性：读出位置是否落在 pad 区 ----
    P('')
    P('=' * 72)
    P('== P6ag V4（inject_forward）读出位置复核')
    P('   代码：ids[i, -len(x):] = x  （左填充）；ans = vb.sum(-1) - 1 = len-1')
    P('   左填充下真实 token 位于 [width-len, width-1]；index len-1 是否落在 pad 区：')
    for tag, mod in (('A', p6cA), ('B', p6hB)):
        rows, ents, l1_names, gmap = mod.build_rows(False)
        enc = [tok.encode(e, add_special_tokens=False) for e, _ in ents]
        widths = [len(x) for x in enc]
        width = ((max(widths) + 7) // 8) * 8
        bad = sum(1 for L in widths if (L - 1) < (width - L))
        P(f'   {tag}: len min {min(widths)} / max {max(widths)} / pad width {width}'
          f'  →  index len-1 落在 pad 区的行数 = {bad} / {len(widths)}')
        result.setdefault('v4_bug', {})[tag] = dict(
            pad_width=width, rows_in_pad=bad, rows=len(widths))
    P('   结论：V4 读出的是「无注意力上下文的 pad 位」，注入量在 pad 位同样被写入，')
    P('         因此 proj_inj 随 alpha 线性增长是构造性恒等式，不是「单点充分性」证据。')

    P('')
    P('=' * 72)
    P('== 位置对照臂检索（只查 P6 线脚本 tests/gpt5/p6*.py）')
    hits = []
    for f in sorted(Path('tests/gpt5').glob('p6*.py')):
        try:
            t = f.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        for kw in ('pos_ctrl', 'position_control', 'same_position',
                   '位置对照', 'neutral_prefix', '中性前缀', 'ISO_PREFIX',
                   'iso_prefix'):
            if kw in t:
                hits.append((f.as_posix(), kw))
    P(f'   命中 = {len(hits)}  {hits}')
    result['position_control_arms_found_p6'] = hits
    P('   复核 P6ac 的 prefix 臂（make_arm）：FULL / SWAP / SHUF 只是替换 FEWSHOT 前缀，')
    P('   实体仍在位置 >= 36，不存在「实体不在位置 0 且无 fewshot 场」的臂。')
    for tag, mod in (('A', p6cA), ('B', p6hB)):
        n_fs = len(tok.encode(mod.FEWSHOT, add_special_tokens=False))
        P(f'   {tag}: FEWSHOT = {n_fs} tokens → 实体起始位置 >= {n_fs}（FULL 臂）')

    (OUT / 'audit.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUT / 'audit.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    P('')
    P(f'写出：{OUT}/audit.txt , {OUT}/audit.json')


if __name__ == '__main__':
    main()
