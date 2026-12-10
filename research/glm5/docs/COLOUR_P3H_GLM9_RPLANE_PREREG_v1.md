# P3h 中心化 R 旋转平面精查：色轴平面锁定 vs 自由旋转 预注册 v1

- Phase: 3849（memo_phase next 2026-12-09 04:47, target glm5）
- 数据: P3c npz 复用（零 GPU，CPU <5 分钟）
- 脚本: `tests/gpt5/unaided_colour_p3h_glm9_rplane.py`
- 上游: P3g（3848）FRAME-IDENTIFIABLE——中心化口径下坐标架 R 可识别（门缘 c1 0.315 vs 0.300）；P3e（3846）两臂色轴 74°、轴上顺序跨臂保守 ρ=0.85（L20）；P3f（3847）Qwen 中层轴顺序 ρ=0.96 保守。遗留问题：**R 的旋转能量集中在哪个平面？是色轴平面（轴对 {u,v} 张成的 2D 平面）还是构型的非轴方向？该平面跨层是否稳定？**

## 1. 科学问题

- H-axis-locked：R 的主旋转平面与两臂色轴对 {u,v} 张成平面重合——跨臂坐标架差异=色轴平面内的旋转，即「中层保守的顺序在发射层被平面内旋转重映射」，P3e/P3g/P3f 三轮结论闭合为单一机制。
- H-plane-free：旋转能量弥散或位于与色轴无关的平面——坐标架旋转是构型级全局自由度，与颜色组织无特异耦合。
- 附加剖面（不入主判）：跨层主旋转平面稳定性（L20 vs L39 原生空间平面重叠）。

## 2. 管线（冻结）

L39/L20 双层，每层：
1. P3g `centered_configs` 主口径（臂内中心化→联合子空间 r≤22）。
2. R = procrustes(Ca_c, Cb_c)；生成元 L=log(R)（P3d log_matrix，arctan2 口径，anti<1e-6 断言）。
3. **主旋转平面** U2 = L 的 top-2 奇异向量（skew 阵奇异值成对 {θ_i,θ_i}，top 奇异对恰张成最大角旋转平面）。
4. **轴包含度** containment = ‖U2ᵀ W‖_F²/2，W=span([u,v]) 的 2D 正交基；u=Ca_c SVD 左奇异向量[0]，v=Cb_c 奇异向量[0]（P3e 口径）。
5. **浓度剖面**：P3d `spectrum` 的 c1/c2/E + 生成元奇异值序列（多平面结构）。
6. 零分布（N=200 各）：N-A=置换-yb 管线 R 的 containment；N-B=子空间内 Haar 随机 2 平面的 containment；N-C=置换-yb 跨层平面重叠；N-D=Haar 跨层平面重叠。
7. 跨层剖面：原生空间平面基（Pᵀ·U2）主角度重叠 vs N-C/N-D。

## 3. 判决树（冻结，L39+L20 双层一致性）

- **PLANE-AXIS-LOCKED**（E1）：L39 与 L20 的 containment 均超 max(N-A,N-B) p95——旋转平面=色轴平面，H-axis-locked 成立。
- **PLANE-AXIS-L39-ONLY**（E1）：仅 L39 超门——发射层轴锁定、中层自由，层间分化。
- **PLANE-FREE**（E1）：两层均不超门——旋转与色轴无特异耦合，H-plane-free 成立。
- MIXED（D16）：门缘（p90-p95）或其余不一致组合，剖面如实并列。

门缘表述纪律（P3g）：超门但余量小（< null 均值 10% 相对余量）时报「门缘锁定」禁「强证据」。

## 4. selftest（冻结）

1. 合成：跨臂差异=span(u,v) 内纯平面旋转 → containment≈1、c1≈1、判决 PLANE-AXIS-LOCKED。
2. 合成（阴性）：旋转平面正交于轴对 → containment≈0 → 判决 PLANE-FREE。
3. 合成（阴性）：exp(随机 skew) Haar 弥散生成元 → c1 低、containment 不超 Haar 门。
4. 跨层机器：两層同平面→重叠≈1；独立平面→Haar 水平。
5. 判决分支惰性 + 报告字符串。

## 5. 预算

CPU <5 分钟（SVD r≤22 量级，零分布 4×200）。
