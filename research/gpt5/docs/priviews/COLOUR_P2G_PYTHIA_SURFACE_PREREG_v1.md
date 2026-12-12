# COLOUR_P2G_PYTHIA_SURFACE_PREREG_v1 (Phase 3826)

## 背景与问题
P2f 副报定性发现：深谷 top-1「other」竞争者大量是大写形式色词（96000 '\n'26+' Black'6；101000 'The'10+大写色词14+小写色词0）。P2e 的「谷=色词-非色词全面竞争失败」需细化为「正确表面形式的色词竞争失败，色内容存活」。本轮把该剖面定量化并铺满全 155 ckpt 振荡曲线：**发射位 top-1 的表面形式分解**——内容（taught 色任意形式）vs 形式（正确小写形式）。

- H1 CONTENT-ALIVE：谷点 taught 色内容存活率高（任意形式）而正确形式率低——谷失败=表面形式竞争。
- H2 FORMAT-DOMINANT：谷点被 '\n'/'The' 等非色格式主导，内容本身死——P2e 格式先验型推广，与 P2f 几何故事张力并列。
- H3 SPLIT-REGIMES：谷异质（两型并存或逐谷分化）。

## 设计（CPU，pythia-160m，零 GPU 冲突）
- 材料：P2b.build_cases() chain1 32 案例（与 P2b/c/d/e/f 逐位同源）；std_teach 问句臂（行为失败位）。roundtrip 32/32 硬门。
- 全 155 ckpt（step0–143000+main）× 32 案例 × 单步前向；增量 jsonl+resume（P2b 模式）。
- top-1 分类七类：proper-taught（taught 色小写单 token，池=P2E cid 逐字同源）/ proper-other / **cap-taught**（taught 色大写 ' X' 单 token）/ cap-other / nl（NL_IDS 同 P2E）/ the（' The'[380]/'The'[510]/' the'[253]）/ other。
- 分词实证（预注册前）：11 色大写 ' X' 形式全部单 token（orange/purple/yellow 的 cap0 多 token 不入池；cap-sp 11/11 单 token ✓）。
- 派生量（每 ckpt）：content_alive=proper-taught+cap-taught；proper=proper-taught；case_mismatch=cap-taught；cap_any=cap-taught+cap-other；nl；the。
- 谷清单：**确定性重算**自 P2b 归档 direct acc（判据=相邻降 ≥0.15 且下一点回升 ≥0.15，已实证复现 24 谷；P2b 预注册原文为「相邻采样点 direct acc 下降 ≥0.15 记为谷」，24 计数对应双侧变体），断言谷数==24，否则 TECH-FAIL。
- 逐 case 行入档（P2c/P2d 缺分布级数据的教训：归档字段完整性先于「离线可复算」判定）。

## 门序
1. 技术门：roundtrip 32/32；谷重算==24；**一致性锚**：单步 top1 proper-taught 率逐位等于 P2e 归档 std_teach color_top1（6 ckpt：main 0.2188 / 96000 0.0 / 101000 0.0 / 103000 0.0312 / 104000 0.4062 / 106000 0.9375），否则 TECH-FAIL。
2. 主判（24 谷均值）：
   - VALLEY-CONTENT-ALIVE（E1）：content_alive ≥0.40 且 proper ≤0.15 且 nl+the ≤0.60——内容存活、形式失败，表面形式竞争定量定案。
   - VALLEY-FORMAT-DOMINANT（E1）：nl+the ≥0.60 且 content_alive ≤0.20——谷被非色格式主导，内容死（与 P2f 几何弱非零的张力如实并列）。
   - SPLIT-REGIMES（D16）：谷内两类并存（部分谷 content_alive≥0.40、部分 ≤0.20）。
   - MIXED-PARTIAL（D16）：其余。
3. E 记账：两个 E1 判决出其一即 E+1；D16 不占。

## 功率（D19/D23）
n=32/ckpt，率 MDE≈0.17；24 谷均值的 SE 远小于单点（谷清单聚合）。门 0.40/0.60 均 >MDE。

## 副报（无门）
1. 全 155 点五曲线（content_alive/proper/nl/the/cap_any）与 chain1_std acc 的 Spearman。
2. 逐谷分解表（24 行 × 7 类率）。
3. cap-taught 率与 '\n' 率的相位关系（谷内谁主导）。
4. content_alive 曲线平坦性 vs proper 曲线（谷峰比）。

## 产物
tests/gpt5/result/unaided_colour_p2g_pythia_surface/{report.json, scan_results.jsonl(155 行聚合), cases.jsonl(逐 case)}

## 修正案 v1a（2026-12-08 15:58，复判前记档）
首轮 TECH-FAIL 系**锚定义实现错误**：预注册写「单步 top1 proper-taught 率逐位等于 P2e color_top1」，但 P2e color_top1 语义是**任意正确形式色词**（any proper colour，cls=='color'），非 taught 特异。修正为双恒等式锚（与 P2e 归档单步分类逐位同语义）：
1. proper_any = proper-taught + proper-other == P2e std_teach color_top1（容差 2.5e-4，吸收两预舍入值求和的尾差）；
2. nl == P2e std_teach nl_top1（严格逐位）。
已验证：nl 6/6 精确；proper_any 4/6 精确 + main/106000 两处 0.0001-0.0002 舍入尾差（7/32=0.21875、30/32=0.9375 的 4 位舍入）。**数据零改动**——155 ckpt 已全部跑毕归档，修正后复判走 resume 零前向。判据与判决树不变。
