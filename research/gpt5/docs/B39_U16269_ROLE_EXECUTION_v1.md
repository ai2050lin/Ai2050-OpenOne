# B39/U16269 本地冻结与执行入口

材料目录为 `tests/gpt5/result/b39_u16269_roles_v1`。本地冻结身份为 `f16be29519f496500337627623abbd2e9ce8e367fb6cd5389b6b61a1dc5bbdcc`。本轮实际完成了 token 化、题族与行序核验、公开旧档标尺拟合、代码与密文哈希绑定。实际模型捕获、科学评分和中心登记仍未开始。

| 文件 | 用途 |
| --- | --- |
| `confirm.jsonl` | 64 个确认家族、640 个唯一输入，保留实际 token 与三个颜色槽 |
| `lockbox.dpapi` | 64 个独立锁箱家族、640 个输入。题面、种子、次序在 Windows 当前用户 DPAPI 密文内 |
| `material-audit.json` | 每套 384 对的预封存分词检查和行序汇总，不含锁箱题面或次序 |
| `predictor.json` | 只用旧父档冻结各角色的预测 G/U、开放尺度和两个非角色基线；匹配单元来自旧 B39 档案的前 512 篇发现材料 |
| `freeze.json` | 模型标识、真实分词文件、主代码与所有主要产物哈希 |
| `diagnostics-freeze.json` | 次要交换诊断脚本的补充绑定，原材料冻结和原密文保持原位 |

场景为项目撰写的虚构档案，来自八类各 20 个候选事件。确认和锁箱从预先隔开的场景储备取样。锁箱成员选择与次序使用独立私有种子，两套的配平配额相同。去重核对两套全部 token 序列、对象及已知的 Phase 3452 开放父档 token 序列。这个核验不代表完成了全中心历史语料查重。现时可以独立读取确认集；不授权将其当作已有实测。锁箱密文需保留在可用的原 Windows 用户配置文件中。

## 本轮已经执行的只读入口

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tests/gpt5/b39_role_panel.py verify
```

该命令只重读代码哈希、密文哈希和预存审计。没有解密路径。已核对无放行文件时，锁箱入口在调用 DPAPI 前拒绝读入。CPU 工程验证覆盖确认集重查、正例计分、作废项混杂、恢复失败、KL、强度量表和等剂量方向的控制几何。CPU 工程验证数值未纳入科学结果。

## 未来的确认执行入口

正式执行前，按项目 test_archive 协议在受信中心完成查重及运行登记，并在开放题上做 CUDA 的数值校准、运行用时、实际写入配平及功效核查。开跑前核对同一冻结合同。以下命令是以后获批才使用的操作入口，本轮没有执行。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tests/gpt5/b39_role_native.py natural --approval <确认自然采集批件>
.\.venv\Scripts\python.exe -X utf8 -B tests/gpt5/b39_role_score.py natural
.\.venv\Scripts\python.exe -X utf8 -B tests/gpt5/b39_role_native.py native --approval <确认干预批件>
.\.venv\Scripts\python.exe -X utf8 -B tests/gpt5/b39_role_score.py final
```

原生采集批件须由正式操作人员形成，其 JSON 字段为 `action: execute-U16269`、本次 `freeze_sha256`、`split`、`stage`、`researcher_approval`、`preflight_id`、`server_run_id` 和正整数 `max_seconds`。本地脚本检查这些字段和绑定。中心回执的真实性由正式执行流程核对。自然门评分前只采自然 G/H/U/A、全词表和 EOS 终止的完整生成。干预要求该评分全部过门，并在重跑的每批核对原样 BF16 数组相同，之后才能输出清零、减半、等幅随机与匹配原生单元、原样恢复、预测恢复及竞争分差。由每批原子提交的清单恢复中断，运行阶段保留真实的缺测及错误。

次要诊断入口 `b39_role_diagnostics.py` 额外执行各配对的 G、U、GU 交换，以及其余三颗和四颗联合的剂量对照。该入口独立于主分数，要求 `stage=diagnostics` 和已绑定的 `diagnostics_sha256`。末层单换造成的异常乘积保持次要证据身份。

锁箱不自动开启。将来确认自然、干预和恢复均通过后，还需要独立研究授权文件。其 JSON 字段为 `action: open-U16269-lockbox`、`researcher_approval`、实际确认结论的 `confirmation_sha256` 和本地密文的 `seal_sha256`。加 `--split lockbox --release <独立批件>` 后，同一原生流程才可在原 Windows 当前用户内读取；每批指定原生采集批件仍必需。首份释放记录写入本地，锁箱不会明文落盘。未提前开封或评分。

[研究方案](B39_U16269_ROLE_PREREG_v1.md) · [冻结清单](../../../tests/gpt5/result/b39_u16269_roles_v1/freeze.json) · [材料检查](../../../tests/gpt5/result/b39_u16269_roles_v1/material-audit.json)
