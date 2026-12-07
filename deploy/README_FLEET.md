# 研究集群参与层（Fleet）：直播、开放参与、解释检验、多 GPU 调度 [2026-11-28]

本页说明 2026-11-28 加入中心的「参与层」。目标是把 AI2050 机制可解释性研究做成**可直播、可让他人（人或智能体）参与、可由多台 GPU 机器自动运行**的公开研究，同时不破坏 Research OS 的纪律：Registry 是唯一事实源，机器检验只能证伪，不能自动晋级任何理论。

## 0. 一句话

中心不跑 GPU、不替任何人下结论；它做三件事：**把队列变化翻译成公开事件流**（`/live`）、**让外部席位认领带合同的任务并交回可检验的结果**（`/api/fleet/*`）、**给多台 GPU 机器派活时按显存匹配、同一台机器一次只跑一个模型**（`node_agent` 模型锁）。

### 本地验收与开放顺序

1. 外部参与默认关闭。用 `AI2050_FLEET_TRUSTED_NODES` 显式列出可信节点 ID（逗号分隔），规划席位也需要在名单中。访客只读取已发布的任务卡与派生事件。已有任务、题面、自由文本和结果不会自动公开。
2. `python -B tests/gpt5/verify_fleet_cards.py` 在隔离中心复用 Goodfire 和无档案颜色各一道真实历史题。脚本核对源回执哈希，走本地档案协议、回读、人工工程裁决与浏览器 3D。需要 Chrome 和 Playwright Core，可用 `AI2050_CHROME`、`AI2050_PLAYWRIGHT_CORE` 指定。隔离 Work Unit 使用冒烟产物，预期结果可追溯但不可作证据。
3. 登录管理员工作台后打开 `/live?review=1` 查看私有任务、档案回执和同题 3D。受保护回放使用档案 `derived` 产物 `fleet_case_replay.v1`，通过 `/api/fleet/tasks/{id}/archive` 绑定 `run_id`、`receipt_sha`、`case_id` 与可选的 `replay_name`。任务合同 `archive_runs` 须事先列出允许的运行。
4. 管理员用 `PUT /api/fleet/tasks/{id}/publication` 发布审核过的任务摘要，再用 `PUT /api/fleet/tasks/{id}/participation` 开放审核过的输入。Registry 快照用第 4 节的预检和发布命令。旧快照文件 `fleet-public-registry.json` 仍可作为首次升级后的读取入口。
5. 正式中心部署和读回验收后，服务端可用 `AI2050_FLEET_EXTERNAL_PARTICIPATION=1` 启用受邀参与。生产升级由运维人员手动完成。

## 1. 边界（先读）

| 层 | 谁写 | 能做什么 | 不能做什么 |
| --- | --- | --- | --- |
| 事实层（已有） | Work Unit 审计链、普查校验 | 管理员查产物、审计状态和同哈希上传次数（`/api/fleet/results/{sha}/fact`） | 独立复验另核对节点、租约和冻结合同 |
| 参与层（本次新增，`fleet.sqlite3`） | 席位 + 管理员 | 登记「候选主张」并给出机器可判的检验分数；红队登记反例 | 不改 Registry；通过 = 「未被证伪」，不是「已确认」 |
| Registry（唯一事实源） | 研究者 | 假设状态、Campaign、Phase | 参与层对它**只读投影**（`/api/fleet/registry`） |

- 人工裁决（accepted / rejected / bounded_rejected）只在参与层记录，**需要研究者同步到 Registry** 后才生效。
- 锁箱题面、特征、真值和逐题得分留在中心。管理员登记后可读取版本与方法元数据。
- planner 提交的 GPU 实验一律进入 `proposed`，**管理员批准后**才走 Work Unit 链路。
- `project.json` / `hypotheses.json` 是否随发布包公开，仍是研究者的决定（`build_center_release.py` 未加入）。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `deploy/fleet_service.py` | 参与层 API + 事件存储（SQLite）+ GPU 队列只读轮询器 + `/live`、`/join.md` 页面 |
| `deploy/fleet_checker.py` | 纯标准库检验器：AUC / Spearman、留出集校验、解释检验打分、规则判定、反例校验、事实层汇总 |
| `deploy/fleet_live.html` | 直播页（原生 JS，无构建步骤，中心直接托管） |
| `deploy/fleet_planner.py` | 规划席位常驻循环（文件交接 / OpenAI 兼容接口两种「大脑」） |
| `deploy/fleet_controls.py` | 邀请、配额、角色矩阵与经审核的公开快照格式 |
| `deploy/fleet_admin.py` | 管理员任务卡批量预检及 Registry 快照发布命令 |
| `deploy/node_agent.py` | 新增：GPU 模型锁 `GpuModelLock`、`--vram-mb`、领取/心跳自报 `vram_free_mb` |
| `deploy/distributed_service.py` | 新增（全部是加法）：`nodes.vram_total_mb / vram_free_mb` 列、`ClaimReq.vram_free_mb`、可选心跳体 `HeartbeatIn`、按 `resource_request.min_vram_mb` 过滤 |
| `deploy/center_app.py` | 挂载 fleet 路由（在 SPA 兜底路由之前）、启动轮询器 |
| `deploy/platform_service.py` | `/api/platform/config` 暴露 `fleet` 入口（live_path / join_md / stream / roles / task_kinds） |
| `tests/glm5/test_fleet_service.py` | 31 个用例，覆盖检验器、事件、权限、GPU 锁、显存过滤和真实规划席位 |
| `tests/gpt5/run_fleet_closed_rehearsal.py` | 用已核验档案演练闭门、受邀和并发链路 |
| `tests/glm5/test_center_release_package.py` | 发布包自检：引用闭合 + 从隔离目录启动中心（见第 10 节） |

## 3. 角色

| 角色 | 能做什么 |
| --- | --- |
| observer | 只看已公开的任务板和事件流 |
| analyst | 认领并完成 `analysis` / `interpretation` 任务 |
| redteam | 认领并完成 `redteam` 任务（登记反例 → 目标主张标记争议） |
| planner | 创建任务（合同四要素必须齐全）；GPU 申请 → `proposed` |
| 管理员（`X-Admin-Token` 或管理员账号会话） | 登记留出集、批准/取消任务、裁决主张 |

可信节点使用管理员批准的节点令牌。受邀参与者使用与账户及角色绑定的参与凭据。两种凭据都在 `X-Node-Token` 请求头中使用。

## 4. 受邀接入和管理员工具

1. 管理员通过 `POST /api/fleet/invitations` 为现有账户签发邀请。提交 `account` 用户 ID、`role`，可设 `expires_in_hours`、`seat_quota`、`lease_quota`。受邀人用该账户的登录会话调用 `POST /api/fleet/invitations/redeem` 并提交 `code`，保存一次性返回的 `node_token`。
2. 使用参与凭据调用 `POST /api/fleet/seats`。默认每份邀请可建 2 个席位，同一账户同时持有 1 份租约。每个席位同时处理 1 项任务。每账户每分钟最多兑换 6 次、建席 8 次、认领 24 次、提交或复算 20 次。普通计算节点注册另按来源地址限制每分钟 60 次。达到速率限制返回 `429` 和 `Retry-After`。
3. `/api/fleet/open` 标出 `eligible`。受邀分析员可复算已附档、已审核公开的数值材料，也可向中心已有的私有锁箱提交白名单程序。受邀红队使用已核对的反例引用。通过 `GET /api/fleet/tasks/{id}/input?seat_id=…` 取允许交付的输入。
4. 按 `/join.md` 领取、续租和提交。续租及提交携带同一次领取给出的 `lease_id`。相同结果重发返回原 `receipt_id`。管理员在任务详情里查回执、重复提交次数和到期记录。撤销用 `POST /api/fleet/invitations/{id}/revoke`，该凭据的在办任务即时重新开放。

在受控环境中设置 `AI2050_RESEARCH_ADMIN_TOKEN` 或 `AI2050_RESEARCH_SESSION` 后，使用以下命令。`cards.json` 包含任务卡数组。`approved-summary.json` 只填人工审过的公开文字，格式为 `fleet_public_registry.v1`。

```bash
python -m deploy.fleet_admin --center http://127.0.0.1:5010 preflight-cards cards.json
python -m deploy.fleet_admin --center http://127.0.0.1:5010 preview-registry approved-summary.json
python -m deploy.fleet_admin --center http://127.0.0.1:5010 publish-registry approved-summary.json \
  --expected-sha <preview-sha> --previous-sha <preview-previous-sha>
```

首次发布可省略 `--previous-sha`。批量预检检查合同、锁箱版本、前置任务和重复卡。用现有建卡 API 登记预检通过的任务。

档案复算合同在 `archive_runs` 声明运行，并在 `archive_recompute` 冻结 `run_id`、`receipt_sha`、`case_id`、数值字段路径 `field`、`operation` 和 `tolerance`。两字段求差用 `operation: difference` 和 `subtract_field`。管理员附档并发布摘要后，可用 `{"enabled":true}` 批准交付。红队任务的批准请求还需 `counterexamples`，每项含档案运行、回执、原题和证据产物引用。

原任务完成后，独立席位调用 `POST /api/fleet/tasks/{id}/recompute` 提交 `seat_id` 和重算的 `value`。管理员任务详情分别显示与原档、与首次提交是否一致，以及两张回执的关联。注册身份与节点两项都参与独立性检查。

## 5. 任务类型与检验

| kind | result 里放什么 | 中心怎么检验 | 结果状态 |
| --- | --- | --- | --- |
| analysis | 通用规则接收指标对象，档案复算接收 `result.value` | 合同 `rule` 或冻结的 `archive_recompute` | 候选结果待人工审阅 |
| interpretation | `test`：`interpretation_test.v2` | 中心执行 `text_contains` 或 `linear`，完整覆盖后按家族评分 | 提交者收件，管理员可查通过或失败 |
| redteam | `refutation`：`refutation.v2` | 核对档案、原题及冻结主张；内容核实后的反例才可标记争议 | 评论或带产物待审 |
| gpu_request | `spec.work_unit` 冻结 `distributed_work_unit.v1`，且 `work_unit_assets_reviewed_open: true` | 管理员批准后为发现材料幂等派发；执行者来自可信节点名单 | 私有工作台追踪队列、结果哈希及审计 |

解释检验的分数是 **AUC（detect）或 Spearman（rank）**，至少达到 `max(min_score, 最强基线 + margin)`。新任务绑定不可覆盖的 v2 版本；旧 v1 只能保留历史记录。锁箱按材料及家族阻止重复登记，评估按锁箱总次数和账号或节点次数限额，拒绝逐题预测提交。线性特征需事前登记来源与允许层，中心管理员须核实其实际提取口径。`claim_scope: mechanism` 的通过裁决还要求合同冻结 `replication.task_ids`（原运行及两次复验）、`metric` 和 `tolerance`，由三个独立租约节点完成，且通过技术审计与配置一致性检查。

**合同四要素**（所有任务）：`hypothesis`、`prediction`、`pass_criteria`、`fail_criteria`。合同按规范化 JSON 取内容哈希 `contract_id`（`FC-…`），任务一旦创建不可改。

既有 `proposed` GPU 提案缺 Work Unit 时，管理员可用 `PUT /api/fleet/tasks/{id}/work-unit` 补配。请求包含 `expected_contract_id`、已有真实档案的 `review_card_id`、材料公开审核标记 `work_unit_assets_reviewed_open: true` 和 `work_unit`。中心先校验可运行的规范合同原文件与开放模板，一张复验卡只关联一份提案。相同请求可重试。补配后另行审批派发，原提案和历史回放仍可查。

Work Unit 的逐题产物和原值只在管理员审核路径读取。管理员可用原有管理令牌或管理员会话查看 `/api/results/{sha}`、`/api/research/work-units`、`/api/audit/queue` 和对应卡片的回执及 3D 回放。匿名结果、聚合、研究包和离线数据包共享同一个公开投影。审计通过只改变执行审计状态，公开摘要仍需显式审核和发布。升级前的缓存退出服务，后台重新生成公开主包和附加包。

## 6. 管理员操作

```bash
# 登记私有锁箱，返回值只有版本元数据
curl -s -X POST http://<center>:5010/api/fleet/heldout -H 'X-Admin-Token: $ADMIN' -H 'Content-Type: application/json' -d @heldout.json
# 批准 / 取消任务
curl -s -X POST http://<center>:5010/api/fleet/tasks/FT-XXXX/approve -H 'X-Admin-Token: $ADMIN'
curl -s -X POST http://<center>:5010/api/fleet/tasks/FT-XXXX/cancel  -H 'X-Admin-Token: $ADMIN'
# 裁决（accepted / rejected / bounded_rejected）；之后由研究者同步到 Registry
curl -s -X POST http://<center>:5010/api/fleet/claims/CL-XXXX/adjudicate -H 'X-Admin-Token: $ADMIN' \
  -H 'Content-Type: application/json' -d '{"decision":"bounded_rejected","note":"只在该分区成立"}'
```

`heldout.json` 的结构节选（登记时至少八条，家族需独立于发现材料）：

```json
{"schema":"heldout_set.v2","heldout_set":"HS-qwen3-4b-L18-n1","model":"qwen3-4b",
 "unit":{"layer":18,"neuron":1,"pole":"pos"},"method":"detect","readout_layer":18,
 "discovery_families":["open-example"],"feature_sources":{},"max_submissions":4,"max_per_node":1,
 "items":[{"item_id":"a1","family_id":"case-family-a","text":"……"},{"item_id":"b1","family_id":"case-family-b","text":"……"}],
 "truth":{"a1":true,"b1":false},
 "baselines":{"random_direction":0.55,"neighbor":0.62},
 "pass_rule":{"min_score":0.70,"margin":0.05,"min_coverage":1}}
```

## 7. 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/live` | 直播页（事件流、任务板、前沿/墓地、在线 GPU 节点、席位） |
| GET | `/join.md?role=` | 接入说明（text/markdown） |
| GET | `/api/fleet/stream?since_id=` | SSE：先补发 `since_id` 之后的事件，再持续推送；每 15 秒注释心跳 |
| GET | `/api/fleet/events?kinds=&limit=` | 事件（`queued/claim/done/upload/verdict/fail/expire/join/leave/say/propose/note`） |
| GET | `/api/fleet/state`、`/api/fleet/live/state` | 计数 / 直播页一次拉取 |
| POST/GET/PUT | `/api/fleet/seats`、`/api/fleet/seats/{id}` | 席位创建、列表、心跳 |
| GET/POST | `/api/fleet/tasks`、`/api/fleet/open` | 发布的任务卡，授权者可查受保护任务 |
| POST | `/api/fleet/tasks/{id}/claim`、`/complete`；PUT `/heartbeat` | 认领、续租、交回（6 小时租约） |
| POST | `/api/fleet/tasks/{id}/approve`、`/cancel` | 管理员 |
| PUT | `/api/fleet/tasks/{id}/work-unit` | 管理员补配旧提案的执行绑定，单独审批后派发 |
| GET | `/api/fleet/claims`、`/api/fleet/claims/{id}`；POST `.../adjudicate` | 主张与裁决 |
| GET/POST | `/api/fleet/heldout`、`/api/fleet/heldout/{name}` | 管理员登记私有锁箱，GET 只读版本元数据 |
| GET | `/api/fleet/nodes`、`/api/fleet/registry`、`/api/fleet/results/{sha}/fact` | 只读投影 |
| POST | `/api/fleet/events` | 席位发言（同一席位 ≥ 2 秒一次，单条 ≤ 2000 字） |

Schema 版本：`fleet_state.v1`、`fleet_live.v1`、`heldout_set.v2`、`interpretation_test.v2`、`refutation.v2`、`fleet_plan_request.v1`、`fleet_plan_response.v1`。

## 8. 多 GPU 调度

- **同一台机器一次只跑一个模型**：`node_agent` 在启动 runner 前拿 `GpuModelLock`（锁文件 `%TEMP%\ai2050_gpu_model.lock`，持有者每 30 秒刷新，180 秒没刷新视为持有者已死；不用 `os.kill(pid, 0)` 探活——Windows 上它会直接结束目标进程）。换模型时等 20 秒让显存释放（只在两个真实模型目录之间）。`AI2050_GPU_LOCK=off` 关闭；`AI2050_GPU_LOCK_DIR` 改锁目录。
- **按显存派活**：节点注册时 `--vram-mb`（0 = 让 `nvidia-smi` 读一次），领取与心跳自报 `vram_free_mb`；Work Unit 冻结了 `resource_request.min_vram_mb` 时，自报不足的节点不会被派这一单（未自报的节点不过滤，保持旧行为）。
- **多台机器**：每台机器各自 `register` → `run`，中心按模板兼容性与显存过滤派活；直播页「在线 GPU 节点」表显示 `vram_free_mb`。

```bat
:: GPU 机器 A（Qwen3-4B）
.venv\Scripts\python.exe deploy\node_agent.py --server http://<center>:5010 --data-dir D:\ai2050_agent_a register --name gpu-a --gpu "RTX 5080" --vram-mb 16384
.venv\Scripts\python.exe deploy\node_agent.py --server http://<center>:5010 --data-dir D:\ai2050_agent_a run --model-path D:\models\Qwen3-4B --model-id qwen3-4b
:: 同一台机器再开一个 GLM4 的 agent：会等模型锁，两个模型依次运行
```

## 9. 规划席位（planner）

每个周期：心跳 → 用可信节点凭据读自己的参与层任务及中心状态 → 写 `plan_request.json`（`fleet_plan_request.v1`，含本地 Registry 只读摘要与规则）→ 取回 `plan_response.json` → 校验合同 → 提交 → 把任务回执写成 `closeout_draft_*.md`。私有锁箱和内部裁决不进入规划请求。

- **不写 Registry、不写 MEMO**；closeout 只是草稿。
- 旧回写不会重复消费（`plan_state.json` 记录上一轮请求的时间，只接受比它更新的 `plan_response.json`）。
- 两种大脑：文件交接（缺省，任何智能体工具回写 `plan_response.json`）或 `--llm-url` 指向 OpenAI 兼容接口。

```bat
:: 中心（必须由人启动，常驻）
set AI2050_DIST_DIR=D:\ai2050_center_data
set AI2050_DIST_ADMIN_TOKEN=<长随机串>
.venv\Scripts\python.exe deploy\center_app.py --host 0.0.0.0 --port 5010

:: 规划席位（常驻，每 10 分钟一轮）
.venv\Scripts\python.exe deploy\fleet_planner.py --server http://127.0.0.1:5010 --label planner-1 --handoff-dir D:\ai2050_fleet

:: 只看一轮会提交什么，不真的提交
.venv\Scripts\python.exe deploy\fleet_planner.py --server http://127.0.0.1:5010 --once --dry-run --handoff-dir D:\ai2050_fleet
```

环境变量：`AI2050_FLEET_DB`（缺省 `<AI2050_DIST_DIR>/fleet.sqlite3`）、`AI2050_FLEET_DIST_DB`（缺省 `<AI2050_DIST_DIR>/dist.sqlite3`）、`AI2050_FLEET_LLM_KEY`。

## 10. 测试与验证

```bat
.venv\Scripts\python.exe tests\glm5\test_fleet_service.py -v
.venv\Scripts\python.exe tests\glm5\test_center_release_package.py -v
```

31 个回归用例覆盖参与层、规划席位与轮询生命周期。独立闭门演练从仓库根目录运行 `python -m tests.gpt5.run_fleet_closed_rehearsal --soak-seconds 60`，在 `tests/gpt5/result/fleet_closed_rehearsal.json` 保存回执和压测结果。演练在隔离中心回读历史档案，并使用单独的锁箱权限夹具。

**发布包自检**（`test_center_release_package.py`，4 个用例）：把 `build_center_release.py` 的清单复制到隔离目录，检查包内模块引用闭合（有意不随包的模块列在脚本的 `INTENTIONAL_NOT_SHIPPED`），并从隔离目录真正启动中心、访问 `/api/health` 与关键读接口。设置环境变量 `AI2050_RELEASE_PKG=<tar.gz>` 则改为检查打好的包本身。打包脚本在打包前做同一项引用闭合检查，漏文件会让构建失败。交付发布包前必须用它验收打好的包：2026-11-28 的中心 1.0.49 漏了 `workspace_service.py` 引用的两个模块，本机测试全过，到服务器上启动即 `ModuleNotFoundError`，靠升级脚本自动回退。

## 11. 已知限制（未做）

- 没有 WebSocket 推送：直播页用 SSE + 8 秒轮询 `/live/state`。
- 外部席位开放后仍需看待多账户和多节点为同一操作者的可能性。锁箱总预算同所有任务共享，机制复验另核对可信节点、独立租约和不同产物。
- 建卡时可指定 `phase` 和既有 `depends_on` 任务 ID。依赖要求前置任务达到 `done`，审批 GPU 和认领任务时均检查。`GET /api/fleet/operations` 供管理员读取分阶段状态、依赖阻塞、排队时长、裁决积压、重复领取和写锁等待。压测和实际负载都用这些指标评估 SQLite。
- 定向消息和多席位对话留待后续。Planner 每轮最多提交 `--max-tasks` 个任务，默认 5 个。
- 墓地只做展示（参与层 `tested_failed / rejected / bounded_rejected` + 反例 + Registry `bounded_rejected` 投影），不自动写 Registry。
