# 正式中心 60G 重建手册

这次把旧测试从在线归档移入独立备份，线上保留原生档案、Goodfire 及确实依赖的研究数据。操作在维护窗口内执行，先暂停节点领取、新上传和定时归档。14B 对标任务的续传应等到旧副本回收和磁盘检查完成后进行。

| 恢复范围 | 新增数据量，假定指定对象尚未安装 |
| --- | ---: |
| 14B 已在用的两份 B27–B39 显示包 | 解包 3.77 GiB |
| 14B B0–B17 的原归档 | 21.11 GiB |
| 35B 官网版源资产与 SQLite | 14.25 GiB |
| 14B 全 40 层 G/U/A、输入输出和三类索引 | 39.18 GiB，未含完整权重等额外成员 |

60 GB 等于约 55.88 GiB，以实际挂载点的 `df -B1` 为准。两种模型都需要上线时，优先保留现有 14B 显示包，再恢复 14B 早段和 35B。如果 60G 卷放不下这两项，先把 35B 放到独立数据卷。14B 完整原生包及 35B 不能仅凭标称 60G 承诺同卷安装。以下取 4 GiB 作为恢复时的操作预留，脚本允许按实际服务器设置。预留不代替压缩包和解包文件共存的预算。

## 1. 核对服务器和独立备份盘

以下按生产的服务名、程序目录和路径示例。先根据 `systemctl show` 和 `findmnt` 调整路径。备份块设备、NAS 或已挂载网络盘必须位于不同文件系统，并留有容纳原私有归档和分布式对象全量副本的空间。只有一个 60G 分区时，先挂独立盘，或把备份落在可持久访问的独立挂载上。同盘新建目录不能同时提供备份保障和释放空间。

```bash
set -euo pipefail
cd /opt/ai2050/app
PY=/opt/ai2050/venv/bin/python
DATA=/var/lib/ai2050/center
COLD=/mnt/ai2050-cold
JOB=goodfire-rebuild-01
systemctl show ai2050-center.service -p MainPID -p WorkingDirectory -p User
findmnt -T "$DATA"
findmnt -T "$COLD"
df -hT "$DATA" "$COLD"
df -B1 "$DATA" "$COLD"
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
```

本次交付前中心 API 仍报告当前服务数据卷总容量 52,448,063,488 字节（48.85 GiB）。如果 `lsblk` 能看到扩大的设备但 `df` 仍显示旧容量，应先确认服务使用的挂载点及文件系统是否已经扩展。新挂载的数据盘应用其实际路径作为 35B 目录或独立备份盘。脚本的容量检查以此时现场文件系统结果为准。

`deploy/center_data_rebuild.py`、`deploy/center_rebuild_keep.json` 和 `deploy/center_rebuild_restore.py` 需要放在上述应用目录中的 `deploy/`。第一步可把这三个操作脚本随现行发布程序一起放置。操作脚本使用已安装的归档模块。35B 的读接口需要第 5 节的新版发布包。

若采用交付的操作包，把 ZIP 和 SHA-256 文件放在服务器同一目录，先核对再解压到应用根目录。操作包内含这三个文件和本手册。

```bash
cd /path/to/upload
sha256sum -c center-rebuild-60g.zip.sha256
sudo /opt/ai2050/venv/bin/python -m zipfile -e center-rebuild-60g.zip /opt/ai2050/app
cd /opt/ai2050/app
```

## 2. 生成清理清单

```bash
sudo "$PY" -u deploy/center_data_rebuild.py plan --data-dir "$DATA" --cold-root "$COLD" --job "$JOB"
sudo less "$COLD/$JOB/plan.json"
SHA=$(sudo sha256sum "$COLD/$JOB/plan.json" | awk '{print $1}')
printf '%s\n' "$SHA"
```

重点核对 `keep_private_runs`、`retire_private_runs`、`keep_distributed`、`retire_distributed` 和 `close_templates`。核对当前活跃租约为零。脚本保留指定的 14B 父档、Goodfire 归档及其依赖、运行中的私有实验、工作台登记的引用、活跃研究工作单元绑定的分布式结果、已审计通过的结果和校准引用。还会保留未登记的对象并报告数量。需要保留额外运行时，复制 keep JSON 并追加确切 ID，给 plan 和 apply 都传同一个 `--keep 路径`，另取新的 JOB。私有父依赖递归覆盖当前及历史回执中的文件引用。该核查以实际归档和已知引用入口为依据，站外链接与手工维护的另库存档仍需管理员确认。

历史报告、发布记录、语言图谱、账户和权限、模板定义、普查目录、已安装的原生档案以及 14B 线上显示包继续保留。旧测试的详细归档在冷备份中。部分历史报告仍会出现在研究库，其旧逐题附件需从冷库复核。

## 3. 备份、切换、验收和回收

```bash
sudo "$PY" -u deploy/center_data_rebuild.py apply --data-dir "$DATA" --cold-root "$COLD" \
  --job "$JOB" --reviewed-sha "$SHA" 2>&1 | tee "center-$JOB-apply.log"
"$PY" -B deploy/center_rebuild_restore.py verify-online --center https://server.ai2050.com
```

`apply` 会停中心服务，再生成一次清单，与已批准版本逐字节比对。它把两个 SQLite 库和两个对象目录备份并逐件校验，在同卷新建筛选后的数据库和保留对象目录，切换后检查服务健康、保留运行和对象。此时旧副本还在同卷，`df` 还没有回升。用管理员账号检查权限、14B B27/B39 两端神经元、Goodfire 私有父档、项目总览与新旧研究目录。旧卷中其他应用仍运行时应核查是否直接读本服务的 SQLite 或对象目录。

切换后、开始新上传以前，如需还原，执行以下命令。它检查切换后是否有新增运行、任务、上传或账户变更。有新写入时保留现场，结合冷库及新运行做合并恢复。

```bash
sudo "$PY" -u deploy/center_data_rebuild.py rollback --data-dir "$DATA" --cold-root "$COLD" \
  --job "$JOB" --reviewed-sha "$SHA" --confirm-rollback "$JOB"
```

验收通过后，再执行空间回收。该命令会再次复核冷备份全部对象，并只移除这次 JOB 生成的旧副本目录。以命令输出和 `df` 的实际变化为准。

```bash
sudo "$PY" -u deploy/center_data_rebuild.py reclaim --data-dir "$DATA" --cold-root "$COLD" \
  --job "$JOB" --reviewed-sha "$SHA" --confirm-reclaim "$JOB" 2>&1 | tee "center-$JOB-reclaim.log"
df -B1 "$DATA"
```

备份的精确路径在 `$COLD/$JOB/backup`，其中保存了原 SQLite 与原内容寻址对象目录。该证据和 `plan.json` 由管理员保存。旧副本回收后若需要恢复整个备份，应安排停机、先单独保护切换后的新工作，在空的恢复目录核对原文件和回执后再切换。

## 4. 恢复 14B 原生归档与现有显示

如果步骤 3 的线上验收通过，两个现用 14B 显示包已经可用。需要重新安装时，把原始两份 `qwen14-goodfire-display-*.tar.gz` 和随包 SHA 文件放在独立暂存盘，使用[现有显示包导入命令](README_QWEN14_MLP.md)。另外恢复早段科研原场时，先在服务器检查真正写入的私有归档挂载点。

```bash
ARCHIVE="$DATA/research_library/test_archive"
"$PY" -B deploy/center_rebuild_restore.py space --target "$ARCHIVE" --add early
df -B1 --output=avail "$ARCHIVE" | tail -1
```

在项目本机的 PowerShell 中执行下列命令。将 `$archiveFree` 改为上一步的整数，令牌路径使用本机已有管理员文件。脚本按原清单核对 212 个文件，只续传原运行，支持续跑和同 SHA 去重。服务端有效回执成功后才标记该批完成。

```powershell
$archiveFree = 0 # 替换为服务器 df 返回的字节数
$adminTokenPath = 'D:/AI2050/ai2050-center-auth/admin_token'
.\.venv\Scripts\python.exe -u -B deploy/center_rebuild_restore.py resume-early --archive-free-bytes $archiveFree --token-file $adminTokenPath
```

如已上传一部分且总空间预估失败，使用同一命令加 `--check-only` 核算剩余对象空间。B0–B17 此处是正式科研归档，14B 3D 显示仍按各包的已安装层展示。

如果还要安装 B18–B39 完整的科研包，按 B18–B28、B28–B35 基础包、B28–B39 增量包的顺序使用现行导入器。将压缩包放在独立暂存盘，先在实际持久卷检查余量，按包内清单核算解包空间。完整包的三份本机位置如下。

- `tests/glm5/result/goodfire_middle_20261113_v2/qwen14-b18-b28-native.tar.gz`
- `tests/glm5/result/qwen14_mlp_atlas_v1/ai2050-qwen14-native.tar.gz`
- `tests/glm5/result/qwen14_client_v2/ai2050-qwen14-b28-b39-delta.tar.gz`

```bash
NATIVE_IN=/mnt/ai2050-cold/incoming
df -hT "$DATA" "$NATIVE_IN"
# 仅在目标卷和档案已核对且空间充足时逐批执行。以下账号取自生产服务。
sudo -u ai2050 "$PY" -u -m deploy.native_mlp_pack import --archive "$NATIVE_IN/qwen14-b18-b28-native.tar.gz" --data-dir "$DATA"
sudo -u ai2050 "$PY" -u -m deploy.qwen14_mlp_pack import --archive "$NATIVE_IN/ai2050-qwen14-native.tar.gz" --data-dir "$DATA"
sudo -u ai2050 "$PY" -u -m deploy.qwen14_mlp_pack import --archive "$NATIVE_IN/ai2050-qwen14-b28-b39-delta.tar.gz" --data-dir "$DATA"
```

## 5. 上线 35B Goodfire

先通过现有 [中心发布流程](README_DEPLOY.md) 部署包含 `server/goodfire_public_atlas.py` 和本轮 `deploy/center_app.py` 路由变更的版本。在已确认可发布的代码和前端产物上运行 `python scripts/build_center_release.py --bump patch`，把版本对应的发布压缩包、SHA 文件交给服务器上的 `upgrade_center.sh`。本轮脚本与功能校验可以独立执行，发布应在维护窗口内单独验收。

把本机 `data/external/goodfire_neuron_atlas/2026-11-09-082204` 中的 `raw/`、`atlas.sqlite`、`manifest.json` 原样传输到选定卷。传输前执行空间门。直接写入待验证的版本目录，校验通过后指向该目录，避免额外制作同盘压缩副本。

```bash
GF_PARENT=/mnt/ai2050-atlas
GF="$GF_PARENT/2026-11-09-082204"
"$PY" -B deploy/center_rebuild_restore.py space --target "$GF_PARENT" --add 35b
# 让现有 SFTP 账号能写入这个新目录，然后上传 raw/、atlas.sqlite 和 manifest.json。
"$PY" -u -B deploy/center_rebuild_restore.py verify-35b --snapshot-dir "$GF"
sudo -u ai2050 test -r "$GF/atlas.sqlite"
sudo -u ai2050 test -r "$GF/raw/label_atlas_data/map/overview.bin"
sudo install -d /etc/systemd/system/ai2050-center.service.d
printf '[Service]\nEnvironment=AI2050_GOODFIRE_DATA_DIR=%s\n' "$GF" |
  sudo tee /etc/systemd/system/ai2050-center.service.d/35b-goodfire.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart ai2050-center.service
"$PY" -B deploy/center_rebuild_restore.py verify-online --center https://server.ai2050.com --require-35b
```

也可以从本机用 OpenSSH 客户端上传。先用 SFTP 建目录或由管理员在服务器创建该目录，自行替换账号、主机和目标路径。上传后使用上面的 `verify-35b`。

```powershell
$gfSource = 'data/external/goodfire_neuron_atlas/2026-11-09-082204'
$remote = '部署账号@服务器:/mnt/ai2050-atlas/2026-11-09-082204/'
scp -r "$gfSource/raw" "$gfSource/atlas.sqlite" "$gfSource/manifest.json" $remote
```

如果第 4 节也已上传成功，最终在有管理员凭据的本机运行 `verify-online --require-35b --require-early --token-file 令牌文件`。界面切换 14B 和 35B，分别抽检 14B 的原生索引，以及 35B 按标签查找、高亮、按层及专家定位、正负极和研究卡。35B 读接口只使用固定公开图谱数据目录，中心不需要加载 35B 模型权重。
