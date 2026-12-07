# Qwen3-14B B28–B39 全量档案与客户端

关于档案格式、查询字段与语境索引规则，见 [Goodfire 数据协议](README_DATA_CATALOG.md#goodfire-协议)。

## 正式中心按需部署第 28–40 层 3D 显示包

显示包覆盖界面第 28–40 层、零基 B27–B39，共 226,304 个原生 MLP 单元。每层保留全部单元的激活统计、候选语境和全部归档位置的原始 BF16 A 激活。原生权重行列、G/V 原场、HiddenState 和干预回放继续由完整科研档案提供。两个显示包合计约 3.78 GiB，解包约 3.77 GiB，独立安装。完整科研档案若同时安装，工作台优先使用完整档案。

### 1. 上传文件

从本机 `D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\qwen14_goodfire_3d_display` 上传以下四个文件。1.0.55 的中心程序已包含导入器和读取接口，使用当前服务即可。

| 文件 | 用途 |
| --- | --- |
| `qwen14-goodfire-display-b27.tar.gz` | 第 28 层，零基 B27，317,683,976 字节 |
| `qwen14-goodfire-display-b27.tar.gz.sha256` | B27 显示包校验值 |
| `qwen14-goodfire-display-b28-b39.tar.gz` | 第 29–40 层，零基 B28–B39，3,745,281,006 字节 |
| `qwen14-goodfire-display-b28-b39.tar.gz.sha256` | B28–B39 显示包校验值 |

以下以 `/var/lib/ai2050/incoming/qwen14-goodfire-display` 作为上传目录。用实际上传账号在服务器执行。如果用不同账号上传，把 `$(id -un)` 换成实际上传账号。压缩包和解包目录若位于同一磁盘，上传前留至少约 8 GiB 可用空间。

```bash
svc=ai2050-center
up=/var/lib/ai2050/incoming/qwen14-goodfire-display
group=$(systemctl show "$svc" -p Group --value)
if [ -z "$group" ]; then
  account=$(systemctl show "$svc" -p User --value)
  group=$(id -gn "${account:-root}")
fi
sudo install -d -m 0750 -o "$(id -un)" -g "$group" "$up"
df -h "$up"
```

### 2. 导入运行中服务的数据目录

下面的命令从实际运行进程读取 `AI2050_DIST_DIR` 来确定目标。当前正式中心的 `ExecStart` 使用 `/opt/ai2050/venv/bin/python`，程序目录为 `/opt/ai2050/app`。若查不到数据变量，先核对服务实际使用的持久目录，再把同一路径显式配置为服务的 `AI2050_DIST_DIR`。

```bash
(
  set -euo pipefail
  svc=ai2050-center
  up=/var/lib/ai2050/incoming/qwen14-goodfire-display
  PY=/opt/ai2050/venv/bin/python
  pid=$(systemctl show "$svc" -p MainPID --value)
  [ "$pid" -gt 0 ]
  app=$(systemctl show "$svc" -p WorkingDirectory --value)
  account=$(systemctl show "$svc" -p User --value)
  account=${account:-root}
  group=$(systemctl show "$svc" -p Group --value)
  group=${group:-$(id -gn "$account")}
  data=$(sudo cat "/proc/$pid/environ" | tr '\0' '\n' | sed -n 's/^AI2050_DIST_DIR=//p')
  if [[ "$data" != /* ]] || ! sudo test -d "$data"; then
    echo "请先核对服务的 AI2050_DIST_DIR，当前未读到有效的绝对目录" >&2
    exit 1
  fi
  data=$(sudo realpath -e -- "$data")
  printf '进程 %s · 账号 %s · 数据目录 %s\n' "$pid" "$account" "$data"
  sudo test -x "$PY"
  sudo test -r "$app/deploy/workspace_mlp_pack.py"
  df -h "$up"
  sudo df -h "$data"
  cd "$up"
  b27=qwen14-goodfire-display-b27.tar.gz
  b28_b39=qwen14-goodfire-display-b28-b39.tar.gz
  sha256sum -c "$b27.sha256" "$b28_b39.sha256"
  sudo chgrp -- "$group" "$b27" "$b28_b39"
  sudo chmod g+r -- "$b27" "$b28_b39"
  for pack in "$b27" "$b28_b39"; do
    sudo -u "$account" -g "$group" -- test -r "$up/$pack"
    sudo -u "$account" -g "$group" -- "$PY" -u "$app/deploy/workspace_mlp_pack.py" \
      import --archive "$up/$pack" --data-dir "$data"
  done
)
```

成功后每个包输出 `installed` 或 `already_installed`。目录写入 `$data/workspace_mlp_atlases/<RUN>`。导入器先校验成员，再原子切换目录。1.0.55 每次请求会检查档案，导入后可直接刷新。只有修改了服务环境变量时才需重启服务以应用配置。

#### 两个压缩包已放在 /data

可以直接从 `/data` 导入。已有压缩包占用计入 `df` 的已用空间，持久盘只需再容纳约 3.77 GiB 解包数据和 0.25 GiB 存储保留线。以下命令用发布时的 SHA-256 校验，无需在 `/data` 重建校验文件。

```bash
(
  set -euo pipefail
  svc=ai2050-center
  pid=$(systemctl show "$svc" -p MainPID --value)
  [ "$pid" -gt 0 ]
  app=$(systemctl show "$svc" -p WorkingDirectory --value)
  account=$(systemctl show "$svc" -p User --value)
  account=${account:-root}
  group=$(systemctl show "$svc" -p Group --value)
  group=${group:-$(id -gn "$account")}
  data=$(sudo cat "/proc/$pid/environ" | tr '\0' '\n' | sed -n 's/^AI2050_DIST_DIR=//p')
  [[ "$data" = /* ]]
  sudo test -d "$data"
  printf '显示档案安装目录 %s/workspace_mlp_atlases\n' "$data"
  sudo df -h -- "$data"
  cd /data
  b27=qwen14-goodfire-display-b27.tar.gz
  late=qwen14-goodfire-display-b28-b39.tar.gz
  sudo sha256sum -c - <<EOF
4a702478447b19b43d052e0b73978b5942b494a7489aa4aa8d5db2c51a0032d9  $b27
f87b90d9f935a301ad2e6fef2bc0d05afd121c3bbe13a105a68e3ef15e2ce620  $late
EOF
  for f in "$b27" "$late"; do
    if ! sudo -u "$account" -g "$group" -- test -r "/data/$f"; then
      sudo chgrp -- "$group" "/data/$f"
      sudo chmod g+r -- "/data/$f"
      sudo -u "$account" -g "$group" -- test -r "/data/$f"
    fi
    sudo -u "$account" -g "$group" -- /opt/ai2050/venv/bin/python -u \
      "$app/deploy/workspace_mlp_pack.py" import --archive "/data/$f" --data-dir "$data"
  done
  sudo sha256sum -- \
    "$data/workspace_mlp_atlases/QWEN14-GOODFIRE-B18-B28-20261113-v2/manifest.json" \
    "$data/workspace_mlp_atlases/QWEN14-GOODFIRE-B28-B39-20261113-v2/manifest.json"
)
```

逐层验收通过后，若本机还有相同 SHA-256 的原包，可从 `/data` 移出服务器的两份压缩副本，释放约 3.78 GiB。已解包的显示数据由中心从持久目录读取。

### 3. 验收 13 层与真实神经元

在能访问公网正式中心的机器上运行。程序从目录取回实际 `run` 和 `revision`，核对 B27–B39 都存在、逐层读取 17,408 个数值，并读回两个边界单元与一份归档激活。

```bash
atlas=https://server.ai2050.com/api/research/workspace/models/1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce/mlp-atlas
python3 - "$atlas" <<'PY'
import json
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

base = sys.argv[1]
width = 17408

def read(suffix="", **query):
    url = base + suffix + ("?" + urlencode(query) if query else "")
    with urlopen(url, timeout=60) as response:
        return json.load(response)

catalog = read()
assert catalog["schema"] == "workspace_mlp_atlas.v1", catalog["schema"]
runs = {block: run for run in catalog["runs"] for block in run["blocks"]}
missing = sorted(set(range(27, 40)) - runs.keys())
assert not missing, f"缺少零基层 B{', B'.join(map(str, missing))}"
for block in range(27, 40):
    run = runs[block]
    key = dict(run=run["run"], revision=run["revision"])
    assert run["width"] == width, (block, run["width"])
    layer = read(f"/{block}", metric="std", **key)
    assert (layer["schema"], layer["block"], len(layer["values"])) == (
        "workspace_mlp_layer.v1", block, width
    ), block
    print(f"第 {block+1} 层 B{block}: {width} 个单元", flush=True)
    if block in (27, 39):
        unit = 0 if block == 27 else width - 1
        card = read(f"/{block}/units/{unit}", **key)
        assert (card["schema"], card["block"], card["unit"]) == (
            "workspace_mlp_unit.v1", block, unit
        )
        assert {p["pole"] for p in card["poles"]} == {"positive", "negative"}
        print(f"B{block}/U{unit}: 单元档案和高低响应语境可读", flush=True)
        if block == 39:
            sample = card["poles"][0]["sample"]
            field = read(f"/{block}/field", sample=sample, **key)
            assert (field["schema"], field["sample"], len(field["values"])) == (
                "workspace_mlp_field.v1", sample, width
            )
            print(f"B{block}: 样本 {sample} 的 {width} 维原始激活可读", flush=True)
PY
```

最后在「分析研究 → 模型分析」选 Qwen3-14B，再选「特征分析 → MLP → Goodfire」。点「重新读取」，切到第 28 层和第 40 层，分别打开 B27/U0 和 B39/U17407，检查统计与高低响应语境。公网原生全档案接口 `/api/research/qwen14-mlp` 对应完整科研包。此处用工作台 `/mlp-atlas` 验收显示包。

### 公网清单为空时定位实际安装位置

安装日志里的 `installed` 只打印运行 ID 和文件数量。实际落盘目录为 `--data-dir` 指定路径下的 `workspace_mlp_atlases/<RUN>`。运行中的中心从其进程环境的 `AI2050_DIST_DIR` 读取同一相对路径。用下面的只读命令比对。

```bash
svc=ai2050-center
pid=$(systemctl show "$svc" -p MainPID --value)
data=$(sudo cat "/proc/$pid/environ" | tr '\0' '\n' | sed -n 's/^AI2050_DIST_DIR=//p')
printf 'PID=%s  AI2050_DIST_DIR=%s\n' "$pid" "$data"
sudo systemctl show "$svc" -p WorkingDirectory -p ExecStart -p User -p Group --no-pager
snapshot=1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce
url="/api/research/workspace/models/$snapshot/mlp-atlas"
curl -fsS --max-time 15 "http://127.0.0.1:5010$url"; echo
curl -fsS --max-time 15 "https://server.ai2050.com$url?probe=$(date +%s)"; echo
if [[ "$data" = /* ]]; then
  sudo df -h -- "$data"
  for run in QWEN14-GOODFIRE-B18-B28-20261113-v2 QWEN14-GOODFIRE-B28-B39-20261113-v2; do
    sudo sha256sum -- "$data/workspace_mlp_atlases/$run/manifest.json"
  done
fi
sudo find /data /var/lib/ai2050 /opt/ai2050 -maxdepth 7 -type f \
  \( -path '*/QWEN14-GOODFIRE-B18-B28-20261113-v2*/manifest.json' \
     -o -path '*/QWEN14-GOODFIRE-B28-B39-20261113-v2*/manifest.json' \) -print
```

若实际监听端口和 5010 不同，按 `ExecStart` 替换端口。路径中的 `.staging-*` 表示导入未提交的暂存位置。最终目录的显示包清单分别应有以下 SHA-256。

| 档案 | 清单摘要 |
| --- | --- |
| B27 | `f89d666df94fcdc29377a56030c1d437658ad209ef215990b663f5986c31c66b` |
| B28–B39 | `acef2fff1b7b5c4acb4ea9e2819d1fc243276375551ce4c497709fcdbc899140` |

按实际输出选择修复路径。

1. **回环能看到两条运行，只有公网为空。** 查 `sudo nginx -T 2>&1 | grep -nE 'configuration file |server_name.*server[.]ai2050[.]com|upstream |proxy_pass '`。若本机 Nginx 监听 HTTPS，先用 `curl -fsS --resolve server.ai2050.com:443:127.0.0.1 "https://server.ai2050.com$url"` 验证本机代理。若本机代理仍为空，备份并编辑实际站点配置，使上游指向已验证的回环服务，再执行 `sudo nginx -t && sudo systemctl reload nginx`。若本机代理有数据，核对 DNS 与外部代理上游。
2. **回环也为空，运行目录没有最终清单。** 先查看原始导入终端的首条报错和末尾的 `installed` 或 `already_installed`。若没有完成导入且目标有约 4.1 GiB 可用，按上节「两个压缩包已放在 /data」重跑。可将整段命令外层括号末尾的 `)` 改为 `) 2>&1 | tee "$HOME/qwen14-goodfire-import.log"`，并在运行它的同一个 Bash 会话先执行 `set -o pipefail`。
3. **发现完整显示档案位于另一目录，同盘余量不足以再解包。** 先核对它是本次已完成的独立显示档案，清单 SHA-256 与上表一致，成员文件已按清单验证，且源目录无其他调用者。只在目标目录不存在、源和目标父目录属于同一挂载点时，把对应的完整运行目录移入运行中中心的 `workspace_mlp_atlases`。下例移动 B27，B28–B39 使用对应的完整运行 ID，切换后重新执行逐层验收。

```bash
(
  set -euo pipefail
  run=QWEN14-GOODFIRE-B18-B28-20261113-v2
  src="/实际找到的已验过的目录/$run"
  [[ "$data" = /* ]]
  [[ "$(basename -- "$src")" = "$run" ]]
  sudo test -d "$data"
  sudo test -d "$src"
  sudo test ! -L "$src"
  case "$run" in
    QWEN14-GOODFIRE-B18-B28-20261113-v2) expected=f89d666df94fcdc29377a56030c1d437658ad209ef215990b663f5986c31c66b ;;
    QWEN14-GOODFIRE-B28-B39-20261113-v2) expected=acef2fff1b7b5c4acb4ea9e2819d1fc243276375551ce4c497709fcdbc899140 ;;
    *) exit 1 ;;
  esac
  printf '%s  %s\n' "$expected" "$src/manifest.json" | sudo sha256sum -c -
  root="$data/workspace_mlp_atlases"
  sudo test ! -e "$root/$run"
  sudo test ! -L "$root/$run"
  source_mount=$(sudo findmnt -n -o ID -T "$src")
  data_mount=$(sudo findmnt -n -o ID -T "$data")
  [[ -n "$source_mount" && "$source_mount" = "$data_mount" ]]
  account=$(systemctl show ai2050-center -p User --value)
  group=$(systemctl show ai2050-center -p Group --value)
  account=${account:-root}
  group=${group:-$(id -gn "$account")}
  if ! sudo test -d "$root"; then
    sudo -u "$account" -g "$group" -- mkdir -- "$root"
  fi
  [[ "$source_mount" = "$(sudo findmnt -n -o ID -T "$root")" ]]
  sudo mv -nT -- "$src" "$root/$run"
  sudo test ! -e "$src"
  sudo -u "$account" -g "$group" -- test -r "$root/$run/manifest.json"
)
```

如果清单已在正确目录但回环仍为空，以服务账号检查目录遍历权限和读取权限，并核对清单引用的文件及大小。查服务错误可用 `sudo journalctl -u ai2050-center -n 100 --no-pager`。若 `AI2050_DIST_DIR` 未设置，先确定中心实际使用的原持久库，再在 systemd 显式声明同一路径。保存后重启服务应用环境，重新验证健康接口、原库与 14B 清单。

## B18–B39 在模型分析 3D 中查看

在「分析研究 → 模型分析」选择 Qwen3-14B，进入「特征分析 → MLP → Goodfire」。在 3D 上方的「当前模型层」选择第 40 层（B39）即可查看该层档案。界面第 28 层对应 B27，第 29 层对应 B28。导入两个档案后可查看 B18–B39 共 22 个块，每块 17,408 个原生单元。3D 网格按 A = SiLU(G) × V 的统计着色。点击单元可以查看 Goodfire 风格语料档案，并把高低响应语境的原始 token 激活显示到同一块 3D 网格。B28 的两次运行可分别选择。数据通过中心按块和单元读取。

使用本轮更新包中的 `upgrade_center.sh` 升级中心程序。中心须已导入 B18–B28 14B 包与 B28–B39 14B 增量档案。若缺少 B28–B39 的旧基础档案，按下文先导入旧 B28–B35 基础包再导入增量。B18–B28 的导入命令见 [中段原生档案部署说明](README_NATIVE_MIDDLE.md)。已导入且完整的原生包可以直接复用。客户端安装包按原配置连接中心。

用下列接口核对客户端实际读取的数据。若返回 `"runs": []`，先确认原生包已导入运行中中心实际使用的 `AI2050_DIST_DIR`，以及 `AI2050_QWEN14_MLP_DIR` 或 `AI2050_NATIVE_MLP_ROOT` 是否仍指向旧路径。研究登记回执和报告可见时，原生档案仍需通过这里核验。

```bash
curl -fsS 'https://server.ai2050.com/api/research/workspace/models/1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce/mlp-atlas'
```

确认目录中 `QWEN14-GOODFIRE-B28-B39-20261113-v2` 的 `blocks` 包含 `39`，`width` 为 `17408`。回到客户端点「重新读取」并打开 B39/U17407。导入中段档案后，也可复查 B18/U0、B23/U7708 与 B27/U17407。

## 历史 B28–B39 扩展档案

当前客户端版本 1.0.14，中心更新包 1.0.36。新研究运行 `QWEN14-GOODFIRE-B28-B39-20261113-v2`，模型快照 `1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce`。覆盖零基 B28–B39，每层 U0–U17407，共208,896个原生MLP单元。模型共40块；B28包含在本次范围内。

## 在客户端查看

1. 打开「空间 → 关联机制 → 成果库」。
2. 选择「Qwen3-14B · B28–B39全部208,896个单元」，点开报告，再展开「完整报告与原始证据」。
3. 用层和单元编号查看「响应与语境」「完整参数」「上下游关联」「验证与反例」。每个gate行、up行、down列均有全部5120个参数；相邻层查询保留全部17408个数值。
4. 在「定位卡与关联」检索 `B39:U17407`，选中后点「定位到当前空间」。主空间与对象详情显示同一快照和原生单元，刷新保留位置。

12层汇总、双负分支频率/绝对激活份额/平方幅值份额、SiLU负导数区间、原预测与次级标准化预测、冻结父单元、24个已测单元的有限干预、逐样本失败对照均可回查。8个新干预单元与16个历史单元保留各自原始回放基线。

旧运行 `QWEN14-MLP-B28-B35-20261109-v1` 继续独立显示原8层139,264个单元；不会用新实验替换其证据。API支持 `?run=<完整运行ID>`；省略时在已安装的完整版本中优先选择新版。

208,896是观察档案覆盖量。正式语义确认数仍为0，不能称为全部语言机制已经破解。本轮客户端接入没有新增模型实验。相关、参数对齐、响应预测与有限范围干预分别标记。

## 本机产物

以下路径均相对于项目根目录：

- Windows安装包：`tests/glm5/result/qwen14_client_v2/desktop/AI2050-Setup-1.0.14-x64.exe`。
- 同一安装内容的可运行目录：`tests/glm5/result/qwen14_client_v2/desktop/win-unpacked/`。
- 中心更新：`release/ai2050-center-1.0.36.tar.gz` 与 `.sha256`。
- 新研究登记包：`tests/glm5/result/qwen14_client_v2/ai2050-qwen14-b28-b39-research-upload.tar.gz`。
- 原生增量包：`tests/glm5/result/qwen14_client_v2/ai2050-qwen14-b28-b39-delta.tar.gz` 与 `.sha256`。
- 原生数据组合清单：`tests/glm5/result/qwen14_client_v2/native/manifest.json`。
- 校验、截图与最终交付状态：`tests/glm5/result/qwen14_client_v2/`。

本机完整数据目录以硬链接共享既有D盘原场，不复制整套数组。所有链接对象视为不可变；修改分析时写新文件。保留旧、新研究原始目录及其清单。登记包只有报告和单元卡，不能独立提供全部原生参数。

## 正式中心手动更新

沿用用户手动升级中心的安排；本轮未自动发布到公网。中心不需要加载14B模型或运行GPU。

1. 上传中心更新包、对应SHA256及 `release/upgrade_center.sh`，按既有流程执行 `sudo bash upgrade_center.sh`。保留账号和正式 `AI2050_DIST_DIR`。
2. 若旧B28–B35原生包尚未安装，先上传上一轮的 `tests/glm5/result/qwen14_mlp_atlas_v1/ai2050-qwen14-native.tar.gz` 及校验文件，使用新版导入器导入。若已安装可跳过：

```bash
sha256sum -c ai2050-qwen14-native.tar.gz.sha256
python deploy/qwen14_mlp_pack.py import --archive /上传目录/ai2050-qwen14-native.tar.gz --data-dir /实际中心数据目录
```

3. 上传新增量包及校验文件。增量包要求上一步的旧包，复用文件在导入时逐个核对大小和SHA256；同卷硬链接复用，新增成员逐个校验后原子激活。缺旧包、损坏、重复或非法路径均拒绝，失败的暂存目录清理后可重试。

```bash
sha256sum -c ai2050-qwen14-b28-b39-delta.tar.gz.sha256
python deploy/qwen14_mlp_pack.py import --archive /上传目录/ai2050-qwen14-b28-b39-delta.tar.gz --data-dir /实际中心数据目录
```

若旧包已安装，本次还需容纳约6.3 GiB增量压缩包与6.1 GiB新增解包数据，并满足系统保留空间要求。旧包复用数据不重复复制。重复导入同版本会重新校验并返回 `already_installed`；不同内容不得覆盖相同运行。

4. 在中心客户端「研发 → 上传研究包」上传新研究登记包，沿用已有认证、整包校验和去重协议。原生增量大包使用上面的独立导入器，不把它称为客户端协议断点上传。
5. 如果服务环境曾用 `AI2050_QWEN14_MLP_DIR` 固定到旧目录，改指向新目录或移除该固定值，使用 `AI2050_DIST_DIR/native_atlases/<RUN>`。重启中心。
6. 桌面用户更新1.0.14安装包并连接该中心；网页用户刷新。核对：

```bash
curl -fsS https://server.ai2050.com/api/health
curl -fsS 'https://server.ai2050.com/api/research/qwen14-mlp?run=QWEN14-GOODFIRE-B28-B39-20261113-v2'
curl -fsS 'https://server.ai2050.com/api/research/qwen14-mlp/units/39/17407?run=QWEN14-GOODFIRE-B28-B39-20261113-v2'
```

无匹配数据时显示缺包原因；快照或研究版本不匹配时拒绝显示。断网时仅显示已有匹配缓存或明确失败，不用4B或演示数据填充。安装向导未在用户系统上执行；已验收打包后的真实Electron程序与其内置文件。

## 证据与验证边界

材料仍是1024篇历史合法来源长文本，发现512篇、确认和留出各256篇，每篇8个固定读出；另扫描后半段正负极值。`A=SiLU(G)×V` 与单列写出 `A×d` 是原生计算定义。双负份额按单元的 `sum(|A|·I[G<0,V<0])/sum(|A|)` 计算，不是语义贡献比例。

原始未标准化预测失败、次级预测的弱哈希基线、单父递推失败、已暴露语料、旧provenance限制和有限干预范围继续保留。新版本登记与客户端验收不会升级研究结论。

完整协议回归有一项既有工作区失败：`SOURCE-BINDING-20261110.source` 未映射到语言项。本轮没有改动这份文法或其冻结身份。客户端、原生包导入、索引最新版本语义及真实数据读回的结果分别见交付记录。
