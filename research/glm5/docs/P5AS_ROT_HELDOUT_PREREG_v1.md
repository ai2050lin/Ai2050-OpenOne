# P5as（3912）预注册：旋转算子 held-out 重设计（双域）

## 查重回执
P5ar（3911）MACHINERY-FAIL 为唯一直接前置；held-out 重判无先例执行。本轮 = P5ar next 的执行。

## 协议（对 3911 的修订点）
- 捕获协议不变（同材料同 seed：算术 P5G 39111 / 检索 P5H 39112，答案位 h36/h37/h38，n=200/域）；**捕获数据落盘**（h36/h38 npz）供复用。
- **held-out 评估**：偶数行训练、奇数行测试（材料 iid；岭 λ=1e-3、标准化参数仅用训练行估计）。样本外 R² 在测试行上计算。
- 内容依赖判据（修订）：
  - lin-OOS：测试行 d ~ 训练行拟合的 h36→d 映射；
  - 基线 1（错配行）：测试行 d ~ 训练行拟合的「h36→另一测试行 d」置换映射期望（即用测试行自己的 h36 配训练拟合 W 应用到随机另一测试行——等价于 W 的样本外 R² 减去行身份效应；实现为置换测试行配对 200 次取均值 OOS R²）；
  - 基线 2（常数）：d ~ 训练行均值位移，测试行 R²。
  - **ROT-CONTENT ⟺ OOS_lin > OOS_const + 0.05 且 OOS_lin > OOS_perm + 0.05**（逐域）。
- 跨域迁移（修订）：W_A（算术训练行拟合）应用于检索测试行（标准化参数用算术训练行），OOS R² 记 transfer；算子谱/主角度仅在 OOS_lin > OOS_const 的域上计算。
- 判决门：ROT-CONTENT-DUAL / SINGLE / DRIFT-ONLY；SHARED-OPERATOR（min 主角度<30° 且 transfer>0.8）/ DOMAIN-DISTINCT（>60°）/ OPER-MIXED。

## 边界
- 单 split（奇偶）不做交叉验证网格；λ 固定；末 token 口径同 3911。
