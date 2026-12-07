# 正式中心数据目录与格式协议

中心通过公开目录说明已经发布了哪些数据、使用哪个格式版本、从哪里读原对象。目录复用现有的公开过滤。私有实验、受限材料和机器文件路径沿用原权限。原有端点继续按各自的协议读写。

## 查询目录和格式

```bash
BASE=https://server.ai2050.com
curl -fsS "$BASE/api/research/data-catalog?limit=0"
curl -fsS "$BASE/api/research/data-catalog?type=goodfire_mlp&limit=30"
curl -fsS "$BASE/api/research/data-catalog/formats"
curl -fsS "$BASE/api/research/data-catalog/formats/workspace_mlp_display_manifest.v1"
```

`GET /api/research/data-catalog` 返回 `center_data_catalog.v1`。`observed_at` 是 UTC 查询时间。`type` 可省略，指定时只读取该分区。`limit` 是每分区的预览条数，默认 10，可取 0–100。`limit=0` 只读元数据和计数。`has_more_items` 提示预览是否还有条目，完整列表沿用 `links` 的原接口。未知格式或类型返回 404，非法分页参数返回 422。

| `state` | 含义 |
| --- | --- |
| `available` | 有公开源数据或索引记录 |
| `empty` | 源可读取，该分区计数为零 |
| `partial` | 部分计数可知，其余字段为 `null`，例如后台快照待生成 |
| `unavailable` | 源读取失败，`counts` 为 `null` |
| `restricted` | 该分区的计数和条目由已有管理员接口提供 |

`GET /formats` 列出格式 ID。`/formats/{id}` 返回 `center_data_format.v1`，含编码、字段、规则及规范或校验器引用。打包格式另列关键成员和数组约定。新增类型应在[格式注册表](data_catalog_formats.json)登记唯一格式 ID、访问范围、字段、完整性规则及读取接口。改变既有字段含义、编码或数组轴顺序时使用新版本，旧档案保留原格式。

## 数据分区和规范

| `type` | 目录给出的范围 | 规范入口 |
| --- | --- | --- |
| `workspace` | 模型结构、公开观察轨迹和资源登记 | `workspace_catalog.v1`、`workspace_observation.v1` |
| `goodfire_mlp` | Goodfire 3D 读数目录及完整科研档案 | 下节的 Goodfire 协议 |
| `goodfire_records` | 公开测试说明、结果摘要和反例 | `research_test_records.v1` |
| `research` | 公开产物、图谱修订、研究登记 | `research_library.v1`、`research_graph.v1`、`research_catalog.v1`、`research_space_index.v1` |
| `distributed` | 公开模板及分片结果 | [平台规范](../design/platform_spec_v1.md)中的分布式协议 |
| `census` | 已索引的自然语料普查与选择性结果 | `mlp_census.v1`、`census_job.v1`；活动作业从 `/api/census/jobs` 读 |
| `language` | 语言结构词表及研究状态快照 | `lang_map.v1`、`lang_tree_status.v1` |
| `benchmark` | 数据集索引、题量及来源模式 | `lang_atlas_datasets.v2` |
| `datapacks` | 当前公开范围内已经生成的主包和附加包 | `datapack.v1`、`datapack_extra.v1` |
| `test_archive` | 私有运行、材料和回执 | [实验归档协议](README_TEST_ARCHIVE.md) |
| `admin_storage` | 内部存储、计数、上传及归属 | `data_admin.v1` |

计数按分区使用。同一研究运行可能同时对应报告、图谱修订和原生归档，分别计数。档案存在、上传成功、审计通过和科学结论是独立事实。管理员用已有会话查询 `/api/admin/data/overview`、`/api/admin/data/uploads` 和 `/api/test-archive/runs`。公开目录只覆盖已登记且可公开索引的来源，未登记磁盘文件没有公共统计。

## 磁盘满时的盘点与清理顺序

先查哪个挂载点空间或 inode 用尽，再查最大的目录。上传目录、备份、旧程序、离线数据包和原始研究库的保留条件不同。在正式中心主机执行以下只读命令。

```bash
df -hT
df -ih
svc=ai2050-center
up=/var/lib/ai2050/incoming/qwen14-goodfire-display
pid=$(systemctl show "$svc" -p MainPID --value)
app=$(systemctl show "$svc" -p WorkingDirectory --value)
data=
if [ "$pid" -gt 0 ]; then
  sudo cat "/proc/$pid/environ" | tr '\0' '\n' \
    | grep -E '^AI2050_(DIST_DIR|NATIVE_DIR|NATIVE_MLP_ROOT|QWEN14_MLP_DIR|RESEARCH_DIR)='
  data=$(sudo cat "/proc/$pid/environ" | tr '\0' '\n' | sed -n 's/^AI2050_DIST_DIR=//p')
fi
for p in "$data" "$app" "$up" /var/lib/ai2050 /opt/ai2050 /data /root/ai2050-backups /var/log /tmp; do
  if [[ "$p" = /* ]] && sudo test -d "$p"; then
    printf '\n%s\n' "$p"
    sudo df -hT -- "$p"
    sudo du -xhd1 -- "$p" | sort -hr | head -16
  fi
done
sudo journalctl --disk-usage
```

父路径与子路径的统计会重叠。`du -x` 保持在当前文件系统内，如果原生档案在其他挂载点，单独对上面列出的实际路径执行 `df -hT` 和 `du -xhd1`。若 `df` 明显高于 `du`，用 `sudo lsof -nP +L1` 检查被进程继续打开的已删除文件，核对归属后再安排重启对应服务。

```bash
if sudo test -d "$up"; then
  sudo find "$up" -maxdepth 1 -type f -printf '%s\t%p\n' | sort -nr | head -20
fi
if [[ "$data" = /* ]] && sudo test -d "$data/workspace_mlp_atlases"; then
  sudo find "$data/workspace_mlp_atlases" -mindepth 1 -maxdepth 1 \
    -type d -name '*.staging-*' -exec du -shx -- {} +
fi
sudo pgrep -af 'workspace_mlp_pack[.]py import|rsync|sftp-server'
```

| 优先顺序 | 数据位置 | 处理方式 |
| --- | --- | --- |
| 1 | 专用上传目录里的重复压缩包、确定已中止的失败上传 | 确认没有传输或导入正在使用，且源文件有已校验的副本，再逐个移出或清除。两个 14B 显示压缩包合计约 3.78 GiB。同盘改名或移动不释放空间。 |
| 2 | `workspace_mlp_atlases` 下特定的 `<RUN>.staging-<PID>` | 导入器在普通失败时会清理本次暂存。若强制中断遗留，先核对该导入进程已经退出、路径确属于本轮暂存，保留失败日志后再逐个处理。最终 `<RUN>` 目录是正式档案。 |
| 3 | 旧发布包、`/opt/ai2050/app.bak-*`、`/root/ai2050-backups` | 核对 systemd 和 Nginx 使用的程序与静态目录，保留最近一套可用的升级回退和数据库备份。已验证有异盘副本、更早且无引用的备份优先移出。 |
| 4 | 旧 `datapack/<scope>`、旧快照与普通日志 | 先标明当前公开范围、可重建来源和需要保留的事故日志，再清理具体旧版本。当前数据包供客户端同步，删除后会影响下载直到重建。 |
| 保留 | `dist.sqlite3` 与 WAL、`research_library`、`objects`、`census`、已安装的原生与显示档案 | 包含账户、任务、复核证据或当前可读档案。保留在原处，或按备份、校验、重新配置和读回的流程迁移。完整原生档案可能有硬链接，单独删除某一路径也未必释放相同字节数。 |

14B 若尚未安装，优先把显示压缩包放在另一个有空间的挂载点。导入程序可以从另一个挂载点读取，持久盘仍需容纳约 3.77 GiB 的解包内容及本机存储保留量。按 [14B 导入说明](README_QWEN14_MLP.md) 把上传目录设为实际路径并保留 SHA-256 校验。若同盘已有从本机上传的唯一可用文件，先在本机或异盘验回副本再清理。

## Goodfire 协议

### 身份与读取

`research_test_records.v1` 是测试记录。整层可读范围另查 `goodfire_mlp`。`surface=workspace` 表示 3D 索引，`surface=full_native` 表示完整科研入口索引。同一运行可能出现在两个入口，两类计数分别报告。目录检查清单、所需成员是否存在及长度。逐文件 SHA-256 在导入和实际读取时核验。

一个对象由完整 `model_snapshot`、`run`、`revision`、零基 `block` 和 `unit` 定位。`revision` 是当前清单的 SHA-256；显示包的 `source_revision` 指向源科研清单。原生 B27 对应界面第 28 层。`width` 是每块的原生 MLP 宽度。

```text
GET /api/research/workspace/models/{snapshot}/mlp-atlas
GET /api/research/workspace/models/{snapshot}/mlp-atlas/{block}?run=...&revision=...&metric=std
GET /api/research/workspace/models/{snapshot}/mlp-atlas/{block}/units/{unit}?run=...&revision=...
GET /api/research/workspace/models/{snapshot}/mlp-atlas/{block}/field?run=...&revision=...&sample=...
```

目录、层、单元和位置分别返回 `workspace_mlp_atlas.v1`、`workspace_mlp_layer.v1`、`workspace_mlp_unit.v1`、`workspace_mlp_field.v1`。整层着色支持 `mean`、`std`、`min`、`max`，数组保持原生单元顺序。单元报告附统计、候选语境及留出集中两端响应。位置响应给出文档、token 位置、token ID 和全部 A 值。版本不匹配返回 409，越界返回 422，缺少可访问档案返回 404。

### 文件及导入

| 格式 | 内容 | 安装口径 |
| --- | --- | --- |
| `workspace_mlp_display_manifest.v1` | 3D 用 `B{block}-A.npy`、`B{block}-profile.json`、`B{block}-cues.json`，共用 `documents.json`、`tokenizer.json`、许可和来源说明 | 独立导入 `$AI2050_DIST_DIR/workspace_mlp_atlases/<RUN>` |
| `native_mlp_manifest.v1` | 4B/14B B18–B28，含 A/G/V、MLP 输入、权重、预测和验证产物 | 完整包，导入 `$AI2050_DIST_DIR/native_atlases/<RUN>` |
| `qwen14_mlp_manifest.v1` | 14B B28–B35 完整基础档案 | 导入原生档案目录 |
| `qwen14_mlp_manifest.v2` | 14B B28–B39 扩展科研档案，另含标准化预测及干预回放 | 带 `source_run` 的文件引用已经验证的 v1 基础包 |

档案使用 `tar.gz`，首成员为普通文件 `manifest.json`，压缩包附同名 SHA-256。清单绑定 `schema`、`run_id`、`kind`、`model_snapshot`、`blocks`、`width` 与各成员的 `path`、`bytes`、`sha256`。显示包还要求 `source_revision`，禁止额外成员、链接和外部依赖。完整档案以导入器各版本的必需成员表为准。相同版本重复安装会重新校验；版本冲突、缺件或哈希不一致会阻止激活。导入命令见 [Qwen3-14B 部署说明](README_QWEN14_MLP.md)。

### 数值、位置与语境

- `B{block}-A.npy` 的轴为 `[文档, 固定读出, 原生单元]`，dtype 为 little-endian `uint16`，元素存 BF16 位型。解码时左移 16 位，再将所得位型解释为 float32。计算定义为 `A = SiLU(G) × V`。
- `documents.json` 的 `docs` 保持源文档顺序，每篇保留 `doc_id`、`split`、`tokens`。`positions` 是固定读出位置表。`sample = 文档索引 × positions 长度 + 位置槽索引`。
- `profile.json` 包含块和快照身份，`fields.A/G/V` 的 `mean/std/min/max`，A 的留出两端样本索引与符号区统计。`cues.json` 的 `units[unit]` 保留同一原生单元的候选语境、复核结果及 `semantic_confirmed`。
- 两端语境必须来自被冻结的留出划分，并带原 token ID、位置及数值。激活统计和候选语境是可回查观测；语义、跨条件推广及因果作用在有相应证据时独立登记。

## 发布验收

更新中心程序后，先查看 `/api/health`，再查询统一目录和一个格式版本。导入 Goodfire 后核对对应模型的运行、实际层覆盖和单元详情。管理员分区在公开目录仍应显示 `restricted`。中心程序沿用既有手动升级流程，数据导入、公开及撤回沿用各自协议。
