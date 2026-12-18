# P4395 PREREG v1 — QWEN SUM GAMMA2 DOSE POINT（队列②）

**日期**：2026-12-17 00:06 ｜ **取号**：memo_phase next（4395）｜ **GPU**：极小（qwen 引擎读出 156×4 臂×4 步 ≈ 12s 级）

## 1. 问题

内容逃逸剂量曲线 γ∈{2,4,8} 补点。P4394 定案逃逸=方向-内容竞争弱侧结局；P4391 登记 γ=4 内容赢率大升。本相冻结剂量单调性：**γ 越小方向侧越弱 → 内容赢越多 → 逃逸率越高**。

## 2. 装置

逐字复用 P4387 口径（qwen）：注入公式 `Hp = Hr ± g·D0MED_REF[model]·w + Dw`，
w=U_src[0]（PUSH_CFG qwen=(0,2,1)：推轴 0，端点 sumP→2/sumM→1）、Dw=lam·D[wrong]（wrong-donor 内容 delta）、D0MED_REF 冻结锚、lam=P4387 冻结剂量匹配系数、valid=基线 argmax==ks。
新采集臂：g∈{2}×{pushP,pushM,sumP,sumM}×步 1-4（am+logits 落盘）；g4/g8 从 P4387 冻结 raw 复算作对照。

## 3. 门

- **G-DOSE-MONO（主）**：sumM 全行类 0 逃逸率（池化 4 步×156）剂量单调：
  r(g2) > r(g4) 且 r(g4) > r(g8)（g4/g8 冻结复算 0.3686/0.2532；g2 新采集）。
- **G-CONTENT-DOSE**：dc0 行 sumM 内容赢率 w(g2) > w(g4)（冻结 0.4808）。
- **G-PUSH-ANCH（登记性，无门）**：pushM g2 端点率（对照：g8 1.0 / g4 0.9712——预期 g2 更低=方向侧持续弱化）。
- **G-SUMP（对称性登记）**：sumP 方向赢率剂量单调升（g2 < g4 0.6843 < g8 0.8029）。

## 4. 判决

- G-DOSE-MONO + G-CONTENT-DOSE 过 → **`ESCAPE_DOSE_MONOTONE`**（逃逸=方向剂量的单调弱侧函数，竞争模型闭合）。
- 单调但反向（r(g2)<r(g4)）→ `ESCAPE_DOSE_NONMONO`（登记：非纯剂量竞争，可能 γ2 低于内容写入阈值）。
- 其他 → `MIXED`。

## 5. 锚

- A1：g4/g8 池化逃逸率/内容赢率/sumP 方向赢率复算 vs 上表 dev ≤ 5e-5（round4）。
- A2：g2 pushM 端点率 ≤ 1.0 且 ≥ 0（范围守卫）+ pushM g2 step1 端点率落盘。
- A3：P4387 pushM_g8 端点率复算 == 1.0（位级）。

## 6. 纪律

- 先落盘 raw 再判决；report 含逐步全表+γ 曲线表；门-标定自洽自查（P4391 教训）：本 PREREG 门全部为严格不等式方向性门，无与标定值矛盾风险。
- PREREG sha 冻结于脚本 PREREG_SHA。

## 7. v1.1 修订（2026-12-17 00:10，冻结前勘误）

**dc 内容类口径勘误**：v1 §2 标定 `win_g4=0.4808` 系误用 `dc=ks[wrong]` 口径
（P4391 探索遗留）。delta=D[wrong] 的内容身份=行 wrong[j] 的类=**kd[wrong]**
（P4340 kd=每行 donor 类配对；delta_only 命中 kd[wrong] 0.81-0.99 vs
ks[wrong] 0.00-0.16 决定性）。v1.1 修正：win_g4=**0.5865**（kd[wrong] 口径
dc0 n=52 行）；esc/dirp/pushM 各值不依赖 dc 口径不变；补 pushM_g4_ep=0.9712。
门不等式方向全部不变（w(g2)>0.5865 更严）。G-CONTENT-DOSE 与 G-DOSE-MONO
结构不变。**连带**：P4394 探索同样误用 ks[wrong] 口径 → P4394 以 v1.1 勘误
重跑（其 PREREG v1.1 同步登记），本相不重开号。
