# P3g 中心化构型坐标架识别性检验 + 高秩材料设计预注册 v1

- Phase: 3848（memo_phase next 2026-12-09 04:26, target glm5）
- 数据: P3c npz 复用（零 GPU）；高秩材料生成为纯 CPU 文本生成
- 脚本: `tests/gpt5/unaided_colour_p3g_glm9_frameid.py`
- 上游: P3e（3846）DC 修正——P3d 的「低秩简并、坐标架不可识别」其低秩主因是 DC 分量；中心化后颜色构型 axis_share 仅 0.33-0.57（中等秩）。本检验直接回答：**在正确口径下坐标架旋转 R 是否可识别**。

## 1. 科学问题

- H-identifiable：中心化后两臂颜色构型（~3-4 维）足以约束 R；R 谱在中心化口径下集中且显著超零分布——坐标架参数可识别，P3d 判决按 DC 伪象部分撤销，印记=（中心化构型, R）双对象成立。
- H-unidentifiable：中心化后 R 谱仍弥散（简并来自构型-噪声比不足，非仅 DC）——坐标架真不可识别，须高秩材料（多属性组合域）。

## 2. 管线（冻结）

L39/L20 双层，每层：
1. 中心化质心（P3e 主口径）→ 联合子空间（r≤22）→ R = procrustes(Ca_c, Cb_c)。
2. **双终点**（P3c 口径移到中心化构型）：构型级 rms vs 置换-yb p95；样本级 LOO 对齐 acc vs 行打乱对照 p95（样本用中心化质心的 NN——注意：中心化改变 NN 几何，LOO 用「去 i 行质心（再中心化）+ 样本 NN」，逐字实现）。
3. **R 谱**（P3d 机器复用）：θ 谱、c1、E；零分布 N2=置换-yb 管线 R 谱（200 次）、N3=行打乱（200 次）。主判 c1 vs N2 c1_p95。
4. σ 比值诊断：中心化 cross-cov σ2/σ1（构型维度）。

## 3. 判决树（冻结）

L39 主层：
- **FRAME-IDENTIFIABLE**（E1）：双终点显著（rms < p95 且 LOO > shuf p95）且 c1 > N2 c1_p95——R 可识别。
- **FRAME-ALIGN-ONLY**（E1）：双终点显著但 c1 不超——对齐可行但 R 谱弥散，R 仍不可唯一解释。
- **FRAME-NONE**（E1）：双终点不显著——中心化后两臂构型无共享形状，跨臂差异是内容级重写。
- MIXED（D16）：终点不一致。

## 4. 高秩材料设计（冻结，依判决触发）

若非 FRAME-IDENTIFIABLE：生成多属性组合材料 `colour_frameid_material_v1`：
- 设计：11 色 × 3 尺寸（small/medium/large）× 2 材质（metal/wood）= 66 物体组合；模板族 4 种问法（直接问色/问尺寸/问材质/组合问）；每组合 4 个造词名词（避免 GLM 记忆真词）。
- 产出：`tests/gpt5/result/unaided_colour_p3g_glm9_frameid/materials.jsonl`（prompt 文本+属性标签），供后续 GPU 采集与中心化 σ 谱验证（目标：中心化 cross-cov σ2/σ1 ≥ 0.3）。
- 若 FRAME-IDENTIFIABLE：跳过材料生成（现有材料已够），记录判定依据。

## 5. selftest（冻结）

1. 合成真旋转（中心化构型，3 维高斯簇×11 类）→ 双终点显著 + c1 超换算 null。
2. 合成 DC 主导情形（加大共同分量）→ 未中心化弥散、中心化恢复。
3. 判决分支惰性。
4. 材料生成器：66 组合完整性、模板渲染、名词唯一性。

## 6. 预算

CPU <5 分钟（LOO 200 行 + 零分布 200×2）。
