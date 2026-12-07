#!/usr/bin/env bash
# Single-disk deployment for the pinned AI2050 Goodfire release.
set -Eeuo pipefail
umask 022

SERVICE=ai2050-center.service
PY=/opt/ai2050/venv/bin/python
CENTER=https://server.ai2050.com
JOB=goodfire-single-01
RELEASE=2026-11-09-082204
OPS=goodfire-single-disk-ops-web-20261201.zip
PACK=goodfire-35b-runtime-$RELEASE.tar.gz
OPS_SHA=3a177ac10aed836ccd8ecdd0b4ebfd6faec29655521701fae46bb12b251333b8
PACK_SHA=6c3da681aee9acc3f2f952eb91dfb0493350cb7c9a70323dc76159ff2ae90a31
PATCH_SHA=d45e024b4500c41406f1935b271850d06ebdd8ed5307286f1796be553efd4332
UP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

usage() {
    cat <<'HELP'
用法：sudo bash goodfire-clean-and-deploy.sh [--upload-dir 上传目录] [--job 作业编号]
默认从脚本所在目录读取 goodfire-single-disk-ops-web-20261201.zip 和 35B 运行包。维护期间暂停上传、任务领取和 14B 定时归档。
脚本生成计划，确认后在服务器永久回收旧测试，随后安装和验收 35B。中断后重跑同一作业。
兼容正式中心 1.0.56 的 CRLF 入口和旧清单中的零字节归档对象。
HELP
}

die() { printf '停止：%s\n' "$*" >&2; exit 1; }

ill_formed() { usage >&2; die "参数无效。"; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --upload-dir) (($# >= 2)) || ill_formed; UP=$2; shift 2 ;;
        --job) (($# >= 2)) || ill_formed; JOB=$2; shift 2 ;;
        *) ill_formed ;;
    esac
done

((EUID == 0)) || die "请用 sudo bash 运行。"
[[ $JOB =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die "作业编号格式无效。"
[[ -x "$PY" ]] || die "找不到中心 Python：$PY"
UP=$(cd -- "$UP" && pwd -P)
systemctl is-active --quiet "$SERVICE" || die "$SERVICE 当前未运行。"
APP=$(systemctl show "$SERVICE" -p WorkingDirectory --value)
[[ "$APP" = /* && -r "$APP/deploy/center_app.py" ]] || die "未找到中心程序目录。"
APP=$(cd -- "$APP" && pwd -P)
ACCOUNT=$(systemctl show "$SERVICE" -p User --value)
ACCOUNT=${ACCOUNT:-root}
GROUP=$(systemctl show "$SERVICE" -p Group --value)
GROUP=${GROUP:-$(id -gn "$ACCOUNT")}

service_path() {
    local pid
    pid=$(systemctl show "$SERVICE" -p MainPID --value)
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || die "服务进程不存在。"
    tr '\0' '\n' <"/proc/$pid/environ" | sed -n "s/^$1=//p"
}

DATA=$(service_path AI2050_DIST_DIR)
[[ "$DATA" = /* && -d "$DATA" ]] || die "未找到中心的 AI2050_DIST_DIR。"
DATA=$(cd -- "$DATA" && pwd -P)
WORK="$DATA/.single-disk-rebuild/$JOB"
PLAN="$WORK/plan.json"
ATLAS="$DATA/public-goodfire/$RELEASE"
[[ $(realpath -m -- "$WORK") = "$WORK" && ! -L "$DATA/public-goodfire" && ! -L "$ATLAS" ]] ||
    die "清理或安装目录指向了其他位置。"
stage=准备
trap 'printf "步骤「%s」中止。保留作业 %s，按错误提示修复后可重试。\n" "$stage" "$JOB" >&2' ERR

exec 9>"$DATA/.goodfire-deploy.lock"
flock -n 9 || die "另一个 Goodfire 部署正在执行。"

verify_sha() {
    local value
    [[ -f "$1" ]] || die "缺少文件：$1"
    value=$(sha256sum <"$1")
    [[ ${value%% *} = "$2" ]] || die "SHA-256 不符：$1"
    printf '校验通过 %s\n' "$1"
}

# The small reclaim update is embedded so a separate patch upload is unnecessary.
write_patch() {
    base64 --decode <<'GOODFIRE_PATCH_ZIP'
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
GOODFIRE_PATCH_ZIP
}

printf '\n[1/5] 校验上传包并准备工具\n'
verify_sha "$UP/$OPS" "$OPS_SHA"
if [[ ! -e "$ATLAS" ]]; then
    verify_sha "$UP/$PACK" "$PACK_SHA"
fi
BUNDLE=$(mktemp -d /tmp/ai2050-goodfire.XXXXXXXX)
trap 'case "$BUNDLE" in /tmp/ai2050-goodfire.*) rm -rf -- "$BUNDLE" ;; esac' EXIT
write_patch >"$BUNDLE/reclaim-update.zip"
verify_sha "$BUNDLE/reclaim-update.zip" "$PATCH_SHA"
"$PY" -m zipfile -e "$UP/$OPS" "$BUNDLE"
"$PY" -m zipfile -e "$BUNDLE/reclaim-update.zip" "$BUNDLE"
for name in center_single_disk_cleanup.py center_data_rebuild.py center_rebuild_keep.json \
            center_rebuild_restore.py goodfire_35b_pack.py activate_goodfire_35b.py; do
    install -m 0644 "$BUNDLE/deploy/$name" "$APP/deploy/$name"
done
cd -- "$APP"
clean() { "$PY" -u -B -m deploy.center_single_disk_cleanup "$@" --data-dir "$DATA" --job "$JOB"; }
online() { "$PY" -u -B deploy/center_rebuild_restore.py verify-online --center "$CENTER" "$@"; }
"$PY" -B - "$ATLAS" <<'PYCODE'
import sys
from pathlib import Path
from deploy.activate_goodfire_35b import patch_app, file_hash
from deploy.goodfire_35b_pack import DB_SHA, MANIFEST_SHA

patch_app(Path("deploy/center_app.py").read_bytes())
atlas = Path(sys.argv[1])
if atlas.exists() and (file_hash(atlas / "manifest.json") != MANIFEST_SHA or file_hash(atlas / "atlas.sqlite") != DB_SHA):
    raise SystemExit("已存在的 35B 目录与当前发布不符。")
PYCODE

stage=清理计划
printf '\n[2/5] 核对清理计划\n'
if [[ ! -f "$PLAN" ]]; then
    clean plan
fi
SHA=$(sha256sum <"$PLAN")
SHA=${SHA%% *}
"$PY" -B - "$PLAN" "$DATA" "$SHA" <<'PYCODE'
from hashlib import sha256
import json
import sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
if sha256(raw).hexdigest() != sys.argv[3]:
    raise SystemExit("清理计划已变更，请重新预览。")
plan = json.loads(raw)
keep = json.loads(Path("deploy/center_rebuild_keep.json").read_bytes())
if plan["root"] != sys.argv[2]:
    raise SystemExit("计划属于另一个数据目录。")
if plan["active_tasks"]:
    raise SystemExit("计划中仍有活跃租约。暂停领取并等待任务退出后，指定新作业编号生成计划。")
if set(keep["private_runs"]) - set(plan["keep_private_runs"]):
    raise SystemExit("旧计划缺少当前保留的研究运行。若已经切换，请先回滚旧作业，再使用新的作业编号。")
print("计划文件", sys.argv[1], flush=True)
print("待删私有运行", len(plan["retire_private_runs"]), "个，待删分布式结果", len(plan["retire_distributed"]), "个")
print("保留私有运行", len(plan["keep_private_runs"]), "个，保留分布式结果", len(plan["keep_distributed"]), "个")
print(f"预计回收上限 {plan['retire_nominal_bytes'] / (2**30):.2f} GiB")
for run in plan["retire_private_runs"]:
    print("  待删运行", run)
PYCODE

stage=切换与回收
printf '\n[3/5] 切换与原地回收\n'
if [[ ! -f "$WORK/reclaimed.json" ]]; then
    if [[ ! -f "$WORK/ready.json" && ( -e "$WORK/stage" || -e "$WORK/old" || -e "$WORK/failed" ) ]]; then
        die "旧作业切换未完成，请先核对 $WORK 中的隔离状态。"
    fi
    [[ -t 0 ]] || die "请在可交互的 SSH 终端执行，回收前需确认计划。"
    printf '核对计划并暂停后台写入后，输入 %s 确认永久回收旧测试。回车取消。\n' "$JOB"
    read -r answer
    [[ "$answer" = "$JOB" ]] || die "已取消。"
    if [[ ! -f "$WORK/ready.json" ]]; then
        clean apply --plan-sha "$SHA"
    fi
    online
    clean reclaim --plan-sha "$SHA" --confirm "$JOB" --discard-old
fi
df -hT -- "$DATA"

stage=安装图谱
printf '\n[4/5] 安装 35B 图谱\n'
if [[ ! -e "$ATLAS" ]]; then
    install -d -m 0755 -- "$DATA/public-goodfire"
    # Published data is read-only and world-readable. Root can read uploads inside a private login directory.
    "$PY" -u -B -m deploy.goodfire_35b_pack install --archive "$UP/$PACK" --root "$DATA/public-goodfire"
fi
[[ -d "$ATLAS" && ! -L "$ATLAS" ]] || die "图谱安装目录无效。"
runuser -u "$ACCOUNT" -g "$GROUP" -- test -r "$ATLAS/atlas.sqlite" || die "应用账号无法读取图谱。"

stage=启用与验收
printf '\n[5/5] 启用 35B 和验收工作台\n'
FRONTEND=$(service_path AI2050_FRONTEND_DIST)
FRONTEND=${FRONTEND:-$APP/frontend/dist}
if cmp -s -- "$FRONTEND/index.html" "$BUNDLE/web-client/index.html" && online --require-35b; then
    printf '同一发布版本已在线。\n'
else
    ACT_DIR=$(mktemp -d "$WORK/activation.XXXXXXXX")
    "$PY" -u -B -m deploy.activate_goodfire_35b --atlas-dir "$ATLAS" --payload "$BUNDLE" \
        --backup-dir "$ACT_DIR/${ACT_DIR##*/}" --service "$SERVICE" --install-web
    online --require-35b
fi
printf '\n完成。打开「模型分析」，切换到 35B，搜索 apple 并查看 L4 / E1 / N177。验收通过后恢复后台任务。\n'
