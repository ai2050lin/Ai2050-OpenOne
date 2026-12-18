# P4379 PREREG v1 — 换读内容→轴坐标位移映射（零 GPU）

## 动机
P4374 定案 fullD 类改写=内容身份载体（错类 donor 87% 改写到错误 donor 类）。本相位检验**中介假设**：内容身份效应是否经由类对轴坐标位移实现（donor delta 在 U_src 上的投影把基线推过类边界），还是绕开轴坐标的旁路通道。

## 数据（全冻结，零 GPU）
- P4338 states：`states_{model}_step{si}.npz` Hd−Hr=D（156 行/步）。
- P4340 raw：ks/kd；P4340 的 λ 定义（d0_i/ds_i 剂量匹配）在 P4371 重构口径（v=λ·D@U_src.T）。
- P4371 raw：ax{j}_c4_am（±符号由行自身 proj_j 决定）→ 轴端点类映射构造。
- P4374 raw：fullD_c1_am / wrong_c1_am / samed_c1_am（被注入行 jmap 已存）。

## 映射构造
- 对每轴 j：ax{j}_c4 臂按 sign(proj_j) 分层；(j,+) 端点类=majority(am | proj_j>0)，(j,−)=majority(am | proj_j<0)。
- 端点映射纯度门：全部 6 端点 majority 份额 ≥ 0.8（qwen 吸引子先验支持；不足则 MAPPING_WEAK 单独判决）。

## 主检验
- 对每个被注入行：位移坐标 d_i = λ_i·(D_inj,i @ U_src.T)；预测类 = 端点类(argmax_j |d_j|, sign(d_j))（主导轴规则）。
- 对比观测 am（fullD_c1 / wrong_c1 / samed_c1 三臂各自）。
- 基线：各臂 majority 类基线。

## 门（判决映射，预注册）
- **MEDIATED_BY_AXIS**：fullD map_acc ≥ 0.8 且 ≥ majority 基线 +0.15。
- **OFF_AXIS_CONTENT**：fullD map_acc < 0.6 → 内容身份绕开轴坐标。
- 中间带 → PARTIAL_AXIS_MEDIATION。
- 附：off-axis 能量比 median(||disp||/||λD||) 报告（位移过小时判 MAPPING_WEAK）。

## 陷阱（selftest）
1. toy 单轴端点映射 round-trip（构造→majority）恒等；
2. 主导轴规则在已知 toy 位移上选对 (j,sign)；
3. jmap 重排自反性：wrong/samed 的注入行 D 与 jmap 一致性。
