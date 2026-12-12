# COLOUR_P2H_PYTHIA_PROBE2_PREREG_v1（Phase 3827，探针族 D12 第 2/3 轮）

**日期**：2026-12-08 16:05（CPU 轨道，与 GPU 零冲突）
**上一轮**：P2f（Phase 3825）MIXED-PARTIAL——LOO 质心探针弱非零（0/6 ≤洗牌 p95，0.22-0.34）、谷均值 0.323<0.60、rho(探针,行为)=−0.85 反向。硬伤：n=32 MDE≈0.17、探针族只用了质心一族。

## 问题
发射位 taught 色线性结构是真实的弱几何还是 n=32 低功效的边缘信号？更强探针（logistic）+ 2×样本下是否复现？几何是否与行为无关（P2f 反向 rho 的复核）？

## 设计（预注册冻结）
- **材料双集**：锚集=原 32 chain1（P2B.build_cases，与 P2b/c/d/e/f 同源同序）；扩展集=32 新 chain1（SEED2=2026120819 派生，伪词与原集不相交断言，taught 平衡分配：11 色 shuffle 重复 3 取前 32）。两集合计 n=64。
- **ckpt**：6 个同 P2f（谷 96000/101000/103000、峰 104000/106000、main 锚）。
- **状态采集**：发射位（prompt 末位）残差流——std_L12（主终点）/std_L6（剖面）/cwo_L12（特异性对照）；64 案例 × 6 ckpt × 3 状态。
- **主探针**：multinomial logistic（11 类 taught 色），StandardScaler + PCA-16 **逐折重拟合**（防泄漏），LOO CV（n=64），max_iter=1000。
- **零假设**：标签置换 100 次 × 同管线 LOO（PCA 投影标签无关，逐折拟合一次复用），p95。
- **副探针**：锚集 32 上 logistic LOO（与 P2f 可比性）；质心 PCA-8 LOO on 64（P2f 探针连续性）；std_L6 logistic；**跨词集迁移**（锚集训练 → 扩展集测试，同 ckpt 内，真泛化——P2f 的跨 ckpt 迁移升级版）。
- **技术门**：①roundtrip 64/64；②行为锚=锚集 32 贪心 ok 逐 ckpt == P2c 归档（main 7 / 96000 0 / 101000 1 / 103000 1 / 104000 9 / 106000 15）；③扩展集 11 类覆盖断言（每类 ≥2）。
- **特异性门**：cwo 探针 ≤ 其洗牌 p95+0.05 全 6 ckpt。

## 判决树（按序）
1. **TECH-FAIL**：roundtrip/锚/覆盖任一失败——禁解读。
2. **NULL-GEOMETRY-ROBUST**：≥5/6 ckpt 主探针 ≤ 洗牌 p95——P2f 弱信号降级为低功效伪影（E 记 NULL，探针族禁再开同口径）。
3. **GEOMETRY-FLAT-BEHAVIOR-OSCILLATORY（E1）**：谷均值 ≥0.60 且 |谷−峰|<0.10 且行为谷峰差 ≥0.25。
4. **GEOMETRY-TRACKS-BEHAVIOR（E2）**：rho(探针,行为 acc) ≥0.70 且谷 < 峰−0.15。
5. **GEOMETRY-WEAK-STATIC（E1）**：≥5/6 ckpt > p95（结构稳健）但谷均值 <0.60 且 |rho|<0.70——弱几何稳健存在且与行为无关（P2f 反向 rho 的裁决：若本轮 rho 仍显著负/正但 |rho|<0.70 如实并列）。
6. **MIXED-PARTIAL（D16）**：其余。

## 剖面（无门）
cwo 特异性；L6 vs L12；质心-logistic 一致性；跨词集迁移率 vs 自身 acc；逐 ckpt logistic acc 与 '\n'-色 gap（P2e）相关。

## 硬伤预告
LOO CV 的 MDE≈0.12（n=64、11 类，D23 如实并列）；100 次置换 p95 的分辨力有限（剖面级方法并列）。

## 事故记录
（无）
