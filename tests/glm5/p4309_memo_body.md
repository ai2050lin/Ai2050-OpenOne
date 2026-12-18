### P4309 — 盲预测④：换算层线性分支证伪 [零 GPU]

**装置**（PREREG v1 sha=e0e5e85e…，规则脚本内冻结；输入=P4307 冻结
report 全层 cos 曲线）：mid 层（晚带前）峰 ≥0.3 且 >rand q95 且
峰−late 中位 >0.1 → TRANSFORM_LINEAR_SUPPORTED；三模型全无 →
TRANSFORM_NONLINEAR_CONFIRMED。

**判决 TRANSFORM_NONLINEAR_CONFIRMED**（9 词全 False）：
- glm 峰 0.027-0.069（L17-28）、qwen 峰 0.048-0.064（L15-29）——
  全层平坦近零，连弱对齐都无；
- gemma 峰 0.096-0.175（全部 L23=mid/late 边界）且 mid < late 中位
  ——单调上升型，无「先对齐后分离」结构。

**理论意义**：盲预测④（P4308 冻结）线性分支被干净证伪——**类词槽
写入方向从早层起就不在类词 unembedding 行上，换算不是晚层一次线性
变换，而是分布化/非线性组织**（写入端坐标系自始独立，读出竞争在
logit 域完成坐标合成）。P4308 §1.3「换算层存在但形式未定」进一步
收窄为「非线性和/或分布化，非单层线性映射」。

**流程注记**：PREREG 由脚本内字符串冻结（先写文件后计算），无门后
修改；SHA 断言内置。

**下一步**（v3.33 §4 更新）：②终止符行对照臂（零 GPU）③M2 最小性
（SAE 基线后）④gemma 谱系采集（proposed）⑤盲预测②③（GPU）。

产物：tests/glm5/p4309_blindpred4.py；
tests/glm5/result/p4309_blindpred4/report_main.json；PREREG
tests/glm5/p4309_PREREG_v1.md。
