# P6AA_ENTITY_DECODE_STRICT_PREREG_v1

Phase 3936 — P6aa 实体 span 状态类解码严格版：消除 P6w 的「类 token 在 span 内」构造平凡性。

## 背景
- P6w（3932）KEEP-ALL：cat span 九层 held-out 类/组解码全 1.0，但平凡性注记——类 token 本身占据 cat span，完美解码部分平凡。P6w 建议严格版=从**实体 span**（仅实体词，无类 token）解码类。
- 新的诚实边界：实体词自带类语义（P6o r_bare 0.32-0.93），绝对解码的语义平凡性不可完全消除——严格版消除的是**构造平凡性**；上下文处理效应=FULL 各层 acc 与 bare 参照（ISO0）的对比。

## 设计（A/B 双词表，TRUE_L1 64 行=每实体 1 行）
- **捕获**：FULL 实体 span AM 状态 @ P6w 九层 (2,6,10,14,18,22,26,30,38)（复用 P6x forward_cap）；ISO0 实体独跑同层作 bare 参照。
- **解码**：16 类 held-out NC 余弦（复用 P6w nc_decode），实体奇偶两折取均值；置换 p=1000（折内）；多数类基线 0.0625；同状态 r 剖面（r_of）同步报告（双度量联署纪律）。
- **判决 V1（绝对）**：FULL 九层两折 acc 最小值 ≥0.85 且全部 p<0.05 → **CLASS-READOUT-PERSISTENT**（实体 span 上中窗处理不丢失类可读性——P6w 结论去平凡化成立）；否则逐层报告损失 → **LOSS-LAYERED**。
- **判决 V2（相对）**：FULL acc(L) 与 ISO0 bare acc 的差≥−0.05 全层 → **CONTEXT-NONDESTRUCTIVE**（上下文处理不低于词内水平）；任一层跌破 → **CONTEXT-DIP:L<层>**。
- 预期（与 P6t/P6w/P6q 一致）：实体 span acc 全程高位；中窗 r 若有谷而 acc 保持 → 实体 span 上复现「重排非抹除」。

## 纪律
- 全局固定 pad；实体 span 前缀编码口径（P6k 法，mod.FEWSHOT 逐词表）；置换折内 seed=39361；门 0.85/0.05/0.05 跑前固定；ISO0 参照同材料同折；GPU 后台+stdout 落 .txt。
