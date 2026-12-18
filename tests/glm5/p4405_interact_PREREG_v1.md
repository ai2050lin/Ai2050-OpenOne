# P4405 PREREG v1.1 — rand 双峰 F-INTERACT（方向×句交互）检验

> v1.1（2026-12-17 00:58）：标定表 AIC 值符号勘误——AIC=−2·LL+2k（LL 为负），
> 正确值 add **4601.3/2982.6** vs full **4400.1/2834.8** → full 实质更优；
> 勘察段误写为负值比较（−4321<−3632）。**门定义与判决表不变**（AIC_add<AIC_full
> → MINOR），判决由冻结表机械执行：G-INTERACT-MINOR 败 → **INTERACT_SUBSTANTIAL**
> （与预期相反，属数据决定的合法路径；锚 A1-A5 v1.1 后全过）。

冻结时间：2026-12-17 00:56 ｜ GPU：零（P4370 raw 落类 am 复算） ｜ 目标相位：P4405

## 背景与动机

- rand 双峰残差三候选（P4378 登记）：F-BASE（弱证据）/F-NLIN（P4404 二审解耦）/F-INTERACT（本相位）。
- P4404 遗留：双峰=方向内落类分裂（per-dir 1−maxfrac 直觉），本相位定案分裂的来源（句交互 vs 方向级性质）。

## 装置（P4370 raw 直接复算，零 GPU）

- 数据：`result/p4370_randdrift/raw_{mdl}.npz` 的 `{si}:r{k}_am`（c8 落类）
- valid = argmax(base)==ks（P42 base，逐步）
- 句箱：基线 margin（top1−top2）步内三分位 → sb∈{0,1,2}
- 方向 id：d=(si−1)*8+k ∈{0..31}
- 观测：每 (d, 句) 恰 1 行 → 全交互模型饱和禁用，用句箱化（96 cells，每 cell ~48 观测）

## 似然分解（multinomial LL，eps=1e-9）

- H0 全局 / H_dir（p(class|dir)）/ H_bin（p(class|sb)）/ H_add（log-linear：p_dir·p_bin/p_global，无交互参数）/ H_full（p(class|d,sb)）
- main(dir)=LL_dir−LL_H0；main(bin)=LL_bin−LL_H0；INTERACT=LL_full−LL_add
- 参数量：add=70（dir 64+bin 6）；full=192（+122 交互参数）
- 置换校准：方向内置换 sb 标签，B=200，rng seed 4405 → INTERACT 零分布

## 门（标定来自 2026-12-17 00:54-00:55 勘察）

| 门 | 定义 | 冻结判据 | 标定值 |
|---|---|---|---|
| G-INTERACT-PERM | INTERACT obs > null q95（双模型） | 交互存在性 | obs **222.6/195.9** vs q95 **45.0/29.4**（p<0.005） |
| G-INTERACT-MINOR | AIC_add < AIC_full 且 main(dir)/main(bin) ≥ 20（双模型） | 效应小 | AIC add 4601.3>full 4400.1（full 优，门败）/ add 2982.6>full 2834.8；主效应比 **69×/598×** |
| G-BIMOD-LINK | spearman(1−maxfrac, acc78) ≥ 0.35（双模型） | 双峰=方向级分裂 | qwen **0.4847**（p=0.005）/ gemma **0.8153**（p=1.3e-8） |

## 判决表

- 三门组合（存在+小效应+方向级双峰）→ **INTERACT_PRESENT_MINOR_BIMOD_DIRLEVEL**
- G-INTERACT-MINOR 败（AIC_full 优）→ INTERACT_SUBSTANTIAL
- G-BIMOD-LINK 败 → BIMOD_UNEXPLAINED

## 锚（round4，容差 1e-4；置换量 round1 容差 0.5）

- A1 main(dir) qwen **2731.2** / gemma **3740.5**（round1）
- A2 INTERACT obs qwen **222.6** / gemma **195.9**（round1）
- A3 rho qwen **0.4847** / gemma **0.8153**
- A4 置换 p < 0.005（双模型，B=200 seed 4405）
- A5 null med qwen **34.8** / gemma **22.5**（round1）

## 方法学守卫

- 全交互模型饱和禁用声明（每 (d,sb) 单元多观测方可 full）——句箱化 3×3=96 cells
- 双峰关联用 P4378 冻结 acc78（同义反复守卫：关联对象非本轮产出）
- 置换在方向内进行（保持方向落类结构，零假设=句箱标签与落类在方向内可交换）
