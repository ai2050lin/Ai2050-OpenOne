# P3992 / D27 预注册：head 冗余谱 + L37 MLP→L38 GAIN3 上游定位

## 目的
①定量 3987 补偿 head 冗余结构：随机 4-head 子集效应谱 vs top5 联合（G-K1）。
②定位 GAIN3 偏离的上游来源：L37 MLP 域梯度定位 + top16 置零干预（G-K2）。

## 材料
NEUTRAL n=32（smoke 前 6）；KO16=L4 能量 top16（8833 首位断言）；mi=−off36
（pos0_states3 协议，与 3988 逐位同源）。

## 臂清单（CE 臂 20 + capture 4 + 梯度 1）
锚 5：NAT / KO16 / ZERO / MI@1 / H14_MI（head14 镜像语境置零）
Part A：TOP5_MI（=[14,4,8,5,21] 联合置零；≡3988 CUT5_MI 复现检查）
        R4_k k=0..11：随机 4-head 子集，rng=np.random.default_rng(20261212)，
        每子集 32 选 4 无放回（允许与 top5 重叠），规则冻结于脚本常量。
Part B：CUT37M16_MI（L37 hh pos0 行 top16 置零，fz_groups 协议）
        RAND37M16_MI（对照 16 单元：rng 采样排除 top16_37 后取 16）
capture（hh@38 pos0）：NAT / MI / CUT37M16 / RAND37M16
梯度：grad37_mlp —— MI 条件，L≤37 attention 域 no_grad，hh@37 detach leaf
requires_grad，L38 域 enable_grad，loss=||hh38[p0,GAIN3]−hh38_nat[p0,GAIN3]||
²（NAT 基线预先 capture），t.autograd.grad 取 hh37 pos0 行 → top16_37
（|g| 跨材料均值 rank）。

## 门（冻结）
- G-A 锚：|d_KO16−(−0.1078)|≤0.02；|d_MI−1.7942|≤0.15；|d_ZERO−d_KO16|≤0.02；
  |eff_H14−0.0592|≤0.002（≡3987）；|eff_TOP5−0.1828|≤0.02（≡3988 CUT5_MI−MI）。
  锚败 → 全臂作废重查协议。
- G-K1（冗余谱，分支记录）：ratio = mean(eff_R4) / eff_TOP5。
  ratio ≥ 0.5 → 冗余强（top5 无特异地位）；< 0.25 → top5 特异；
  [0.25,0.5) → 温和偏斜。三分支均为发现，报告如实记录，不设 fail。
- G-K2（上游定位，分支记录）：shr_G3 = 1 − mean_dhh_G3(CUT37M16) /
  mean_dhh_G3(MI)。≥ 0.5 → 上游集中于 L37 MLP top16；< 0.3 → 上游分布式
  （L37 MLP 非主来源）；中间过渡。对照 RAND shr 须显著小于 CUT（
  shr_CUT − shr_RAND ≥ 0.15），否则置零效应非特异性，G-K2 无效记 FAIL。

## 纪律
selftest：head_cut 切片 toy、L37 置零行范围 toy（pos0 行 only）、
rng 子集确定性、shr 算术。freeze 多哈希当场复制；smoke 后臂清单逐项核对；
改动重走四段。capture 形状先打 assert（n_mat, inter）。
