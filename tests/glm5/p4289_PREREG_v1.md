# P4289 PREREG v1 — MODE_KO_CAUSAL 模式级 KO 因果检验

冻结时间：2026-12-16 05:45（main 执行前冻结）。

## 背景

P4287/P4288 确立：L39 激活差分的 top 奇异模式携带类语义身份（k=0 肉类
0.458 符号级；k=1 情感 0.346 幅度级；P4288 细分两档），且 P4285 已证
top-64 写入神经元 KO 因果有效（red_abs=0.128 剂量单调）。开放问题：
**模式级语义身份是否因果**——KO 一个模式的支撑集是否特异性削减该类臂
的轴写入量。

## 材料

T0=`{e}是一种{c}。` 184 对（P4273 build_pairs+token_filter，同源）。
模式支撑集=P4287 singdir.npz Vt4（k=0/k=1）top-64 |Vt[k]| 神经元。
KO=P4285 capture_neurons 的 ko_layer=39/ko_idx 置零口径（已验证）。

## 臂

1. base（无 KO）
2. KO k=0 top-64（肉类模式）
3. KO k=1 top-64（情感模式）
4. KO k=1 top-256（剂量）
5. KO 随机 64（对照，seed 4289+7，从非 [k=0,k=1] top-256 并集中抽）

## 读出与分组

- 读出=P4273/P4285 口径：w_state L39 末列 μ_f 投影的 pair 差
  W=(f−g)，mu=f 句类轴（f/g 共用 μ_f，P4285 已验证口径）。
- 分组：情感参与对=(c=='情感')or(g=='情感')；肉类参与对同口径；其余对。
- 组级指标：nat_g=mean(W[组])，after_g=mean(W_ko[组])，
  red_g=(nat_g−after_g)/|nat_g|（P4288/P4273 v1.1 signed 口径）。

## 门（预注册）

- **G-MODE**：置换检验（pair 级 label 置换 B=2000，seed 4289）下
  red_k1(情感组) − red_k1(其他组) > 0 且 p<0.05，同时
  red_k1(情感组) > red_rand(情感组) → MODE_SPEC；否则 MODE_NOSPEC。
- **G-SPEC-K0**：同口径 red_k0(肉类组) − red_k0(其他组) p<0.05 →
  K0SPEC；否则 K0NOSPEC。
- **G-DOSE**：red_k1_256(情感组) ≥ red_k1_64(情感组) → DOSE；否则 NODOSE。

## 判决模板

`MODEKO_{SPEC|NOSPEC}_{K0SPEC|K0NOSPEC}_{DOSE|NODOSE}`

- 双 SPEC 成立：模式语义身份因果确认（写入算子的模式分解具有类特异
  因果功能）；幅度级对齐（P4288）获得因果内容。
- 双 NOSPEC：模式身份=观察级几何（「对齐≠实现」第四级复现），写入
  功能回到神经元集合整体（P4285 top-64）而非模式分解。

## 风险登记

- KO 置零 L39 激活影响该层全部输出（模式支撑集神经元也参与其他功能）
  ——red 是"删除该模式的主要载体"的因果近似，非精确模式删除。
- 类组样本不平衡（情感参与对数 vs 其他），置换检验在组内 pair 级做，
  不受组大小差影响显著性（影响功效，登记）。
- Vt[k] 稠密：top-64 支撑集截断任选性——按 |Vt[k]| 排序固定规则，
  登记非唯一性。
- selftest 陷阱：组标签置换须在 pair 级；signed red 口径 f64；
  KO 臂 w_state 索引 l39+WB_LO。
