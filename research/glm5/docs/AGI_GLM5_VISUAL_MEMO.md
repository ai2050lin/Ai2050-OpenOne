## AGI Research Memo

> 本文档记录AGI研究的进展、问题分析和下一步行动

---

## 记录规则 [2026-12-12 02:23]

**用户指令（强制）**：客户端与界面的全部工作（界面改动、客户端方案、原型、插件接入、相关审查与收尾核对）一律记录到本文件 `research/glm5/docs/AGI_GLM5_VISUAL_MEMO.md`；**不得**写入 `research/glm5/docs/AGI_GLM5_MEMO.md` 或其他任何 MEMO 文件。

- 本文件编号沿用 Phase 序列（接 AGI_GLM5_MEMO.md 的连续编号），标题格式同模板：`## Phase {序号}: 标题 [yyyy-mm-dd hh:mm]`。
- 编号取自 AGI_GLM5_MEMO.md 已用到的最大号之后，避免与主 MEMO 撞号；客户端轮不再调用 `memo_phase.py append`（该工具固定写主 MEMO）。
- 研究实验轮（模型测试、机制实验、理论综合）仍按原纪律走主 MEMO。

## Phase 4002: 视觉/客户端线建档：规则落盘与既有工作迁移登记 [2026-12-12 02:23]

### 本文件职责

承载全部客户端与界面工作记录（此前分散记录于主 MEMO 与 design/ 方案文档），自本条起生效。

### 既有工作迁移登记（此前已记入主 MEMO，此处仅作索引汇总，不改动主 MEMO）

1. **静态原型** `design/theory_console_mockup_v1.html`（2026-12-12 01:40 前后）：机制链图谱+γ谱+证据账本三区，真实判决数据填充，支持明暗主题。三个待确认设计决策：虚实线语义、否证节点保留、徽章信息密度。
2. **保留框架改进方案 v1** `design/CLIENT_IMPROVEMENT_PLAN_ON_EXISTING_FRAMEWORK_v1.md`（主 MEMO Phase 3999，2026-12-12 01:52）：核查发现现有框架已有等价插槽（researchPlugins 七层语义/atlas_graph_v1 契约/EvidenceBadge 有 CSS 无 JSX），改进全部为接线+补桩。
3. **三大界面改进方案 v2** `design/CLIENT_IMPROVEMENT_PLAN_BY_INTERFACE_v2.md`（主 MEMO Phase 4001，2026-12-12 01:59）：按总览/分析研究/实验管理逐页接线 18 条；最高杠杆=流水线冻结步骤内建五道纪律门；M1-M4 实施顺序。

### 下一步（本线）

- 等用户确认 v2 方案后开工 M1：机制链导出脚本（tests/glm5/export_mechanism_chain_atlas.py）+ EvidenceBadge.jsx 补桩 + 流水线纪律门表单。
- 本线后续所有记录写入本文件；主 MEMO 不再新增客户端条目。

## Phase 4003: 三大界面改进方案 v2 静态预览稿落盘 [2026-12-12 02:26]

### 交付物

`design/client_interface_v2_mockup.html`（单文件静态页，无外部依赖，纯预览未触碰 frontend/ 任何代码）。

### 内容

- 顶部导航按真实 LENSES 结构模拟：总览/分析研究/实验管理三页可切换，系统设置灰显标注「不变」；总览内 研究进展/测试数据库 二级切换。
- 18 条改进全部以编号徽章（M1 红/M2 琥珀/M3 青绿/M4 紫）标注落点，悬停显示改进说明与依据 Phase。
- 数据全部取自 AGI_GLM5_MEMO 已落盘判决，无虚构数值：γ 谱四点+带外坏点灰显、干预臂矩阵（KO16 −0.108/MI +1.79/FGAIN +0.69 等）、机制链 SVG（红实线=过干预门、灰虚线=已证伪、绿=补偿域、直传✗）、#8833 pos0 标注、预测账本 P1-P3 三色、翻案史四事件、流水线纪律门拦截演示、入门协议表、S1-S9 SAE 双轨候选。
- 分解式四分量堆叠带「示意·待 E1 标定」水印；生成步分叉图第 3 步分叉峰红色标注（81% vs 19%）。
- 页尾注明确认流程：用户确认后按 M1 开工真实实现。

### 待确认

用户对静态稿的布局与改进点落位确认后，进入 M1 真实实现（机制链导出脚本 + EvidenceBadge.jsx 补桩 + 流水线纪律门表单）。
