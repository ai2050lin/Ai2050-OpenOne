# P4400 PREREG v1 — GEMMA 双 regime 复制检验（零 GPU，复用 P4387 gemma raw）

## 目标

P4394 v1.2 qwen 逃逸双 regime（早步 dc2 反向撕裂→晚步 dc0 内容赢）的 gemma
复制检验。gemma PUSH_CFG=(1,1,0)：sumM 端点=类 0，非歧义内容行=dc1/dc2。
统一逃逸口径：sumM_am ∉ {端点类, dc 类}（qwen 语境「落类 0」=落第三态的
同构推广）。g4/g8 双剂量。

## 数据源（全冻结，零 GPU）

- P4387 raw_gemma.npz（sumM/pushP/pushM am，g4/g8，step1-4）+ raw_qwen.npz
  （对称锚 qwen 侧）
- dc = kd[wrong]（P4394 v1.2 口径）

## 主门

- **G-REPL-ABSENT**：gemma sumM_g8 非端点行数 ≤ 12/624（率 ≤0.02）
  （标定 0/624=0.0；g4 support 标定 4/624=0.0064）
  → 判决 REPLICATION_ABSENT_MODEL_SPECIFIC（qwen 双 regime 为 qwen 特异，
  gemma 方向全谱独占无逃逸 regime）
- **G-PUSH-DETERMINED**：gemma pushM_g8 全步端点率 = 1.0（标定 1.0 全步）
- **G-SYM-PUSHP**（双模型对称锚）：pushP_g8 在 dc==EP_P 行的端点率 = 1.0
  （qwen dc2 行标定 1.0 / gemma dc1 行标定 1.0）

## 败分支

- G-REPL-ABSENT 败（gemma g8 逃逸率 >0.02）→ REPLICATION_PARTIAL（逃逸构成
  逐项对照表另行判定同构性）

## Support 表（registered，无门）

- S1 gemma g4 逃逸 4 行明细（step/dc/ks 分布）
- S2 qwen 对照并列：sumM_g8 聚合逃逸率 0.2532（P4395 REF）/ step1 esc n=47
- S3 delta_only gemma 命中参照（P4374 登记值 0.551 未达门，本相位不复算引用）

## 锚

- A1: gemma sumM_g8 非端点总数 == 0
- A2（v1.1 勘误拆分）: A2a = gemma sumM_g4 非端点总数 == 4（勘察口径），
  且 A2b = gemma sumM_g4 统一逃逸（非端点且非 dc）== 0——v1.0 的 A2 锚把
  「非端点」与「统一逃逸」两口径混写；复算确认 4 行非端点全部落 dc=2
  （内容赢行），统一逃逸口径下 g4 零逃逸。门判决不受影响（g_repl 用统一
  口径 rate8=0.0）。
- A3: gemma pushM_g8 全步端点率 == 1.0
- A4: qwen pushP_g8 dc2 行端点率 == 1.0（对称锚 qwen 侧）

## 禁止事项

- 禁把 gemma 零逃逸读成「gemma 更强吸引子」的机制主张——只登记「方向独占
  无竞争窗口」的行为反差，机制归因开放
- S 表禁升级主结论；禁 ks[wrong]
