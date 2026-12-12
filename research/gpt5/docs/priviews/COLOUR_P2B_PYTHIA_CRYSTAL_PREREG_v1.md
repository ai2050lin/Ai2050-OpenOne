# COLOUR_P2B_PYTHIA_CRYSTAL_PREREG_v1（Phase 3819）

## 目的
pythia-160m 全部 155 个训练快照（step0–step143000 + main）逐点行为扫描，绘制四臂（base/direct/chain1/chain2）能力结晶曲线。P2a 11 点预检（Phase 3818 后副报）已证实：①贪心 4 步计分下行为探针可行（main direct=0.875，base 地板）；②轨迹**非单调**——step96000 direct 崩塌谷 0.06、step64000 链峰 chain2=0.47 反超最终版 0.09。P2b 将两点分辨为全分辨率轨迹。

## 材料
与 P2a 逐位一致：32 伪词对（seed 2026120818）、128 case、四臂结构同 C15/C18 家族（teach/filler/rel/rel2）。R-MET-55：跨轮材料锚逐位可比。

## 计分（预注册，禁改）
贪心解码 ≤4 步，首个色词 token（' X' 与 'X' 两种形式 id 集合）为预测；4 步内无色词记 None（pythia 特有失败模式，单列剖面）；white_fallback 与 n_fail_colorword 副报。

## 主要对象与判据（形状判据，禁绝对差阈值）
1. **结晶时点**：direct acc 首次 ≥0.50 的 step；首次 ≥0.80 的 step。
2. **非单调谷**（D5 禁均值、D24 轨迹优先）：相邻采样点 direct acc 下降 ≥0.15 记为谷；谷深 = 峰邻值 − 谷值。step96000 谷是否为采样分辨率下的真谷（两侧回升 ≥0.15）。
3. **链能力峰**：chain2 acc 最大值出现 step；判据 max ≥ 0.20 且 ≥ 2× 最终值 → CHAIN-PEAK-CONFIRMED（E1 剖面），否则 CHAIN-FLAT。
4. **失败模式迁移剖面**：None 率与 white_fallback 随 step 的曲线（描述性，E1 剖面=规律）。
5. 几何探针本轮**不做**（嵌入行方向已否定，P2a E-12 复现；残差流 PCA 子空间探针另行预注册）。

## 功效与预算
n=32/臂/点，acc 二项 MDE ≈ 0.17（α=0.05）；轨迹谷/峰判据以 0.15/0.20 幅度设定（≥MDE）。155 点全扫 CPU 预算 ~2h，零 GPU 冲突。本轮为剖面实验（E1），无干预，不占 E 账本；判决入 MEMO。

## 门序
①材料 roundtrip 断言；②base 地板（base acc ≤ 0.10 全程剖面，否则 TECH-FAIL：先验泄漏）；③main 点锚复现（direct ≥0.80、chain1/chain2 与 P2a 逐位一致 ±0）；④resume 幂等（jsonl 增量，重跑跳过已完成点）。

## 止损
任一门 FAIL 即 TECH-FAIL 落盘，不修材料；脚本 bug 允许修复后重跑（write-once 不适用于纯剖面扫描，但材料 seed 与计分定义冻结）。
