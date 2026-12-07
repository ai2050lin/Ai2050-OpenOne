# 单盘服务器清理与 Goodfire 手动更新

适用于正式中心的数据目录仍在根盘的情况。可以在切换和核验后直接回收确定要删除的旧测试，也可以通过 SSH 把旧测试备份到工作站的 D 盘后再回收。清理范围由计划逐项列出，包含旧私有测试归档和分布式结果对象。中心账户、权限、原生档案、公开图谱、已审计的结果及关键引用继续保留。来源不明的对象单独留在现有对象库，待确定归属后处理。

## 上传哪些文件

| 文件 | 用途 |
| --- | --- |
| goodfire-single-disk-ops.zip 及其 .sha256 | 清理、原运行续传、图谱校验、部署和验收脚本，以及构建好的 Web 工作台 |
| goodfire-reclaim-in-place-20261201.zip 及其 .sha256 | 在上述操作包基础上更新清理脚本与保留清单，可跳过 D 盘备份 |
| goodfire-35b-runtime-2026-11-09-082204.tar.gz 及其 .sha256 | 35B 线上图谱。包含 SQLite 索引、地图、搜索分片及 2,930 份深度卡。约 3.44 GiB 上传、7.51 GiB 落盘 |
| qwen14-goodfire-display-b27.tar.gz 与 qwen14-goodfire-display-b28-b39.tar.gz，各附 .sha256 | 14B 的原有 B27–B39 显示恢复包，线上验收通过时留在本机备用 |
| goodfire-35b-extra-source-2026-11-09-082204.tar.gz 及其 .sha256 | 本地留存的 35B 原版专家 JSON 和入口索引，约 3.29 GiB。线上读取由 SQLite 提供，这份补充包留在本地 |

35B 的运行包及补充源包合计覆盖固定发布版的 15,129 个原始资产，运行包另含检索库。14B 的 B0–B17 原始科研档案仍从原运行补传，脚本核对现有工作目录里的 212 个文件并继续原归档回执。

## 1. 服务现场准备

选择维护窗口，暂停新增上传、分布式任务领取及 14B 定时任务。若选择备份旧测试，工作站 D 盘需要为冷备份实际大小再留 20 GiB 余量。

```bash
set -euo pipefail
APP=/opt/ai2050/app
PY=/opt/ai2050/venv/bin/python
DATA=/var/lib/ai2050/center
JOB=goodfire-single-01
UP=/path/to/upload
cd "$UP"
sha256sum -c goodfire-single-disk-ops.zip.sha256
BUNDLE=$(mktemp -d)
chmod 0755 "$BUNDLE"
sudo "$PY" -m zipfile -e goodfire-single-disk-ops.zip "$BUNDLE"
for name in center_single_disk_cleanup.py center_data_rebuild.py center_rebuild_keep.json center_rebuild_restore.py goodfire_35b_pack.py activate_goodfire_35b.py; do
  sudo install -m 0644 "$BUNDLE/deploy/$name" "$APP/deploy/$name"
done
cd "$APP"
systemctl show ai2050-center.service -p WorkingDirectory -p User
df -hT "$DATA"
```

上述变量在同一 SSH 会话内有效。若按默认样例部署，程序入口在 /opt/ai2050/app，端口为 localhost:5010。自定义部署请填入实际数据目录和服务地址。若中途退出，再按相同值设置变量。操作包小目录保留到 35B 启用和验收结束。

若使用已上传的初版操作包，在生成计划前安装 12 月 1 日的小更新。新保留清单显式包含最新一批 14B 全层分析。

```bash
cd "$UP"
sha256sum -c goodfire-reclaim-in-place-20261201.zip.sha256
PATCH=$(mktemp -d /tmp/ai2050-reclaim.XXXXXX)
sudo "$PY" -m zipfile -e goodfire-reclaim-in-place-20261201.zip "$PATCH"
sudo install -m 0644 "$PATCH/deploy/center_single_disk_cleanup.py" "$APP/deploy/center_single_disk_cleanup.py"
sudo install -m 0644 "$PATCH/deploy/center_rebuild_keep.json" "$APP/deploy/center_rebuild_keep.json"
cd "$APP"
```

## 2. 预览清理范围并切换

```bash
sudo "$PY" -B -m deploy.center_single_disk_cleanup plan --data-dir "$DATA" --job "$JOB"
PLAN="$DATA/.single-disk-rebuild/$JOB/plan.json"
sudo less "$PLAN"
SHA=$(sudo sha256sum "$PLAN" | awk '{print $1}')
printf '%s\n' "$SHA"
sudo "$PY" -u -B -m deploy.center_single_disk_cleanup apply \
  --data-dir "$DATA" --job "$JOB" --plan-sha "$SHA"
```

预览重点看 retire_private_runs、retire_distributed、keep_private_runs 和 active_tasks。需要保留额外运行时，在清单模板中追加明确的 ID，然后用新 JOB 重新生成计划。脚本从 Goodfire、已知工作台引用、正式父运行、历史回执、已审计通过结果和活动归档推导保留对象。清单变化或仍有活跃租约会暂停切换。

apply 会短暂停中心服务，切换到过滤后的活动数据库，并保留原库及对象目录。此时旧数据仍在服务器，空间还未释放。可先检查 14B 两个边界层和管理员页面。如果需要回退，在新任务或上传开始前执行：

```bash
sudo "$PY" -B -m deploy.center_single_disk_cleanup rollback \
  --data-dir "$DATA" --job "$JOB" --plan-sha "$SHA" --confirm "$JOB"
```

## 3. 回收服务器空间

### 直接回收旧测试

在计划显示的旧测试均可永久删除时，直接回收。脚本会重新检查当前保留清单、活动数据库和保留对象的 SHA-256，再按既有隔离清单删除服务器上的旧副本。共享对象在活动库仍有链接。开始回收后失去整库回滚能力。命令中断后用原作业、计划 SHA 和模式再次执行，进度和结果留在作业目录。

```bash
"$PY" -B deploy/center_rebuild_restore.py verify-online --center https://server.ai2050.com &&
sudo "$PY" -u -B -m deploy.center_single_disk_cleanup reclaim \
  --data-dir "$DATA" --job "$JOB" --plan-sha "$SHA" --confirm "$JOB" --discard-old
df -hT "$DATA"
```

若已经按旧计划完成 `apply`，直接核对该计划是否包含新保留清单。出现 `Reviewed plan omits a current protected run` 时，在采集和上传仍暂停的情况下回滚旧作业，再用新 `JOB` 生成计划。若计划和保留清单都正确，可以沿用已切换的作业及原 SHA。

### 下载到 D 盘后回收

在项目本机 PowerShell 中设置现有服务器的 SSH 登录名。下载命令使用无伪终端的 SSH，运行该服务器账号已具备的非交互式 sudo。服务器允许 root SSH 登录时也可使用已有的 root 登录。如部署账号仅支持交互式 sudo，需要由管理员安排能运行这条只读流式备份命令的现有管理入口。

```powershell
$serverSsh = '你的管理账号@服务器'
$job = 'goodfire-single-01'
$planSha = '上一步输出的计划 SHA-256'
$backup = 'D:/AI2050/server-backups/goodfire-single-01.tar'
.\.venv\Scripts\python.exe -u -B -m deploy.center_single_disk_cleanup fetch --ssh $serverSsh --job $job --plan-sha $planSha --out $backup
if ($LASTEXITCODE -ne 0) { throw '冷备份下载或校验失败，停止' }
scp "${backup}.proof.json" "${serverSsh}:/tmp/${job}.proof.json"
```

fetch 把原数据库、私有归档和分布式对象直接写到 D 盘，然后逐件读回 SHA-256，最终写出配套 proof。传回服务器的是这个小证明文件，D 盘的完整 tar 保留。若中断，重新进入 fetch 即可。确认为备份成功且新中心可用后，回到服务器会话执行：

```bash
sudo "$PY" -B deploy/center_rebuild_restore.py verify-online --center https://server.ai2050.com
sudo "$PY" -u -B -m deploy.center_single_disk_cleanup reclaim \
  --data-dir "$DATA" --job "$JOB" --plan-sha "$SHA" --confirm "$JOB" \
  --proof "/tmp/$JOB.proof.json"
df -hT "$DATA"
```

reclaim 检查下载证明是否与待回收档案逐项对应，再按备份清单移除服务器那一份旧副本。释放量以实际 df 为准。服务器只能核对工作站证明和本次档案身份，工作站 script 负责逐字节读回，请确认冷备份 tar 和 proof 均保存在可靠存储后再回收。旧归档要整体恢复时，按需对 D 盘 tar 运行 verify，保留释放后新增的运行，再在维护窗口恢复旧数据库及对应的内容寻址对象。

## 4. 上传和启用 35B

回收完成后检查 35B 运行包与 SHA 已在服务器暂存目录。已上传压缩包占用反映在 `df` 中。解包数据约 7.51 GiB，安装器默认还预留 4 GiB 和 0.25 GiB 项目保留线，开始安装前需约 11.8 GiB 可用。使用实际应用服务账号。生产服务名称默认 ai2050-center.service。

```bash
cd "$UP"
sha256sum -c goodfire-35b-runtime-2026-11-09-082204.tar.gz.sha256
sudo install -d -m 0755 -o ai2050 -g ai2050 "$DATA/public-goodfire"
cd "$APP"
sudo -u ai2050 "$PY" -u -B -m deploy.goodfire_35b_pack install \
  --archive "$UP/goodfire-35b-runtime-2026-11-09-082204.tar.gz" \
  --root "$DATA/public-goodfire"
sudo "$PY" -u -B -m deploy.activate_goodfire_35b \
  --atlas-dir "$DATA/public-goodfire/2026-11-09-082204" \
  --payload "$BUNDLE" --backup-dir "$DATA/.goodfire-activation-$JOB" --install-web
"$PY" -u -B deploy/center_rebuild_restore.py verify-online --center https://server.ai2050.com --require-35b
```

保证 ai2050 账号可以读取上传的 tar.gz。启用脚本复用已安装中心，只加一条公开只读路由和指定的 systemd 环境变量，并切换随包构建的页面与 JS/CSS。现有静态数据文件与旧缓存分块保留。脚本复制旧配置和文件后再重启，验证 35B 状态与一张真实深度卡。启用失败会恢复旧配置。若因正式中心入口结构不匹配而停止，按正常发布流程部署已合入 Goodfire 路由的中心版本，再设置相同数据目录。

## 5. 14B 后续恢复

现有 B27–B39 两个显示包通过线上验收时直接保留。需要重装时，上传两个显示压缩包及 SHA，使用仓库的显示包导入器。B0–B17 原生科研档案按原角色走已有运行：

```bash
df -B1 --output=avail "$DATA/research_library/test_archive" | tail -1
```

本机执行下列命令前，将数字改成服务器实测值。它会检查真实还缺哪些对象并核对原运行。若当前全部缺失，需要 21.11 GiB 加预留空间。容量不足时保留本机原档，可先完成 35B 轻量上线。

```powershell
$serverArchiveFreeBytes = 0 # 改为服务器 df 返回值
.\.venv\Scripts\python.exe -u -B deploy/center_rebuild_restore.py resume-early --archive-free-bytes $serverArchiveFreeBytes --token-file D:/AI2050/ai2050-center-auth/admin_token
```
