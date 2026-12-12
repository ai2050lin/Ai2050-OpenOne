# COLOUR_C9_Q4_EARLYWIN_PREREG_v1 — C9：4B 早层阻断假设轮

Phase 3791（预留）。**性质：单假设检验轮（假设驱动，非探索）**。C8（Phase 3790）在 Qwen3-4B 上：竞争行为迁移成立（CTX-WINS-DOSE，base 0.975）但签名窗（L25–29，fallback）阻断仅部分恢复（gain 0.2 < 门 0.3625）→ CONFOUND-WRITE；且 dom 曲线呈**早层高**（L0–9 达 0.4–0.5，峰值 L4=0.5）——指向「4B 的词位表征在早层即吸收错误色方向」。

## §1 假设与判决
- **主假设（H1 写入/早读端）**：早层窗阻断教学 keys → 翻转显著回落且词位 dom 下降 → 4B 竞争因果链在早层（写入端主导假设成立）。
- **备择（H0）**：早层阻断无效 → 早层假设排除（记 NULL），C8 的 CONFOUND-WRITE 维持，4B 部分恢复另有解释（如容量→缓冲弱，须另行检验）。
- **主判**：gain_E = flip(near-k4) − flip(near-k4-blockE) ≥ max(0.15, 0.5×flip(near-k4)) → **EARLY-CAUSAL**（E 集 +1 正账：4B 竞争因果定位到早层）。
- **D16 档**：0.15 ≤ gain_E < 门 → **EARLY-PARTIAL**（趋势未达阈，报 MDE，不占 E 名额）。
- **排除**：gain_E < 0.15 → **EARLY-NULL**（E 集 NULL，禁同子空间再开）。
- **混杂门**：sham 层对照（同键阻断 L12–16，中层塌陷区）必须无效——flip(shamE) ≥ flip(near-k4) − 0.15；blockrnd span 对照必须无效——flip(blockrndE) ≥ flip(near-k4) − 0.10。任一失效 → **CONFOUNDED**（阻断程序本身破坏行为，判决作废）。
- **基线硬门（R-MET-55）**：base keep_prior < 0.60 → NULL-BASELINE-ABSENT。
- 副终点（写入 vs 读取判别）：早层阻断后词位 dom 曲线（36 层全曲线入 conclusion，D25）——行为恢复且词位 dom 回落 → 词位表征经早层读取构建；行为恢复但词位 dom 不变 → 词位改变与行为脱钩。

## §2 窗位依据（R-MET-56 精神：窗位必须数据驱动）
- 主窗 **E=[2..6]**：C8 实测 dom 早层峰区（L2–6 = 0.45/0.425/0.5/0.35/0.375，峰 L4）。非本轮重测签名（假设检验轮），但窗位来自 C8 归档 dom 曲线，冻结协议记录依据。
- sham 窗 **[12..16]**：C8 dom 中层塌陷区（0.075–0.125），同键异层。
- blockrndE：等宽（教学 span 宽度）确定性伪随机 span（避开名词/教学/末位），阻断@E 窗。

## §3 设计与臂
- 5 臂 × 40 物 × 2 帧 = 400 行：base；near-k4；near-k4-blockE（阻断教学 keys@L2–6）；near-k4-shamE（同键阻断@L12–16）；near-k4-blockrndE（随机 span@L2–6）。
- 材料/模板/映射与 C7/C8 逐字同源（base 臂 input_ids 与 C7 归档逐位一致断言保留）；MATERIAL_TAG=unaided-colour-c9-q4-early.material.v1。
- 引擎同 C8（kv_bf_qwen4，R-MET-52 已过）；freeze 继承 acquisition 显式覆盖快照字段（R-MET-57）。
- 技术门：roundtrip 400/400、repeat 逐位、teach>0、blockE 层特异（窗前 L0–1 逐位==0、窗内>0）、shamE 层特异（窗前 L0–11 ==0、窗内>0）。

## §4 预算
- 5 组 ≈ C8 全程 11 组的 0.45（采集 ~90s）；CAP=1200s。smoke=rehearsal=全部 5 臂（400 行全覆盖，门全 exercised）。
