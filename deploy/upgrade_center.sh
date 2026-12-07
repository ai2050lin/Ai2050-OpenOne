#!/usr/bin/env bash
# AI2050 中心一键升级：把发布包和本脚本放在同一目录（如 /data），以 root 运行：
#
#     sudo bash upgrade_center.sh                     # 自动选同目录下版本号最高的 ai2050-center-*.tar.gz
#     sudo bash upgrade_center.sh ai2050-center-1.0.14.tar.gz
#     bash upgrade_center.sh --check ai2050-center-1.0.14.tar.gz  # 仅核对文件
#
# 依次：核对 sha256 → 从 systemd 读出当前程序目录、数据目录与端口 → 备份数据库 → 部署新版本 → 重启 →
# 等 /api/health 报告新版本。任何一步失败都自动回退到旧版本（程序与 systemd 配置；数据库没有被替换）。
#
# 两种布局自动识别：
#   版本目录  WorkingDirectory=/data/ai2050-center-<旧版本>：新版本解压到同一父目录，systemd 改指新目录，旧目录保留以便回退
#   固定目录  WorkingDirectory=/opt/ai2050/app（install_center.sh 的布局）：旧程序先复制为 app.bak-<旧版本>，再同步新程序
#
# 环境变量：SERVICE（缺省 ai2050-center）、BACKUP_DIR（缺省 /root/ai2050-backups）、HEALTH_TIMEOUT（秒，缺省 90）。
set -Eeuo pipefail

SERVICE=${SERVICE:-ai2050-center}
SERVICE=${SERVICE%.service}
BACKUP_DIR=${BACKUP_DIR:-/root/ai2050-backups}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-90}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TS=$(date +%Y%m%d-%H%M%S)

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# ---------- 1. 发布包 ----------
step "发布包"
CHECK_ONLY=false
if [ "${1:-}" = --check ]; then CHECK_ONLY=true; shift; fi
[ $# -le 1 ] || die "用法：bash $0 [--check] [发布包.tar.gz]"
if [ $# -ge 1 ]; then
  PKG=$(readlink -f "$1")
else
  PKG=$(ls -1 "$HERE"/ai2050-center-*.tar.gz 2>/dev/null | sort -V | tail -1 || true)
  [ -n "$PKG" ] || die "在 $HERE 没找到 ai2050-center-*.tar.gz；把发布包放在本脚本旁边，或把路径作为参数传入"
fi
[ -f "$PKG" ] || die "找不到 $PKG"
NAME=$(basename "$PKG" .tar.gz)
NEW_VER=${NAME#ai2050-center-}
[[ "$NEW_VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "文件名应为 ai2050-center-<x.y.z>.tar.gz：$PKG"
[ -f "$PKG.sha256" ] || die "缺少 $PKG.sha256，请与发布包一起上传"
want=$(awk 'NR==1 {print $1}' "$PKG.sha256")
got=$(sha256sum "$PKG" | awk '{print $1}')
[[ "$want" =~ ^[0-9a-f]{64}$ && "$want" = "$got" ]] || die "sha256 不一致，请重新核对发布包和校验文件"
members=$(tar -tzf "$PKG") || die "无法读取发布包目录"
for required in VERSION RELEASE_MANIFEST.json deploy/center_app.py frontend/dist/index.html; do
  grep -Fxq "$NAME/$required" <<<"$members" || die "发布包缺少 $required"
done
PKG_VER=$(tar -xOzf "$PKG" "$NAME/VERSION" | tr -d '[:space:]')
[ "$PKG_VER" = "$NEW_VER" ] || die "包内 VERSION 与文件名的版本不同"
ok "$NAME（SHA-256、目录和版本已核对）"
if [ "$CHECK_ONLY" = true ]; then exit 0; fi

[ "$(id -u)" = 0 ] || die "请用 root 运行：sudo bash $0"
command -v systemctl >/dev/null || die "需要 systemd"
command -v curl >/dev/null || die "需要 curl"

# ---------- 2. 当前部署 ----------
step "当前部署（systemd: $SERVICE）"
[[ "$SERVICE" =~ ^[a-zA-Z0-9_.@-]+$ && "$SERVICE" != -* ]] || die "systemd 服务名称无效"
UNIT=$(systemctl show -p FragmentPath --value "$SERVICE")
[ -n "$UNIT" ] && [ -f "$UNIT" ] || die "找不到 systemd 服务 $SERVICE（可用 SERVICE=<名称> 指定）"
OLD_DIR=$(systemctl show -p WorkingDirectory --value "$SERVICE")
[ -n "$OLD_DIR" ] && [ -d "$OLD_DIR" ] || die "服务的 WorkingDirectory 无效：'$OLD_DIR'"
OLD_DIR_RAW=${OLD_DIR%/}                     # systemd 配置里的写法（可能经过符号链接），改配置时按它替换
OLD_DIR=$(readlink -f "$OLD_DIR")
ENVS=$(systemctl show -p Environment --value "$SERVICE")
envval() { tr ' ' '\n' <<<"$ENVS" | sed -n "s/^$1=//p" | tail -1; }
DATA_DIR=$(envval AI2050_DIST_DIR)
[ -n "$DATA_DIR" ] || DATA_DIR="$OLD_DIR/distributed_data"
DATA_DIR=$(readlink -f "$DATA_DIR")
EXEC=$(systemctl cat "$SERVICE" | sed -n 's/^ExecStart=//p' | tail -1)
PY=$(awk '{print $1}' <<<"$EXEC")
PORT=$(grep -oE -- '--port[ =][0-9]+' <<<"$EXEC" | grep -oE '[0-9]+' || true)
PORT=${PORT:-5010}
HEALTH="http://127.0.0.1:$PORT/api/health"
OLD_VER=$(curl -fsS -m 5 "$HEALTH" 2>/dev/null | sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' || true)
[ -n "$OLD_VER" ] || OLD_VER=$(tr -d '[:space:]' < "$OLD_DIR/VERSION" 2>/dev/null || echo unknown)
SVC_USER=$(systemctl show -p User --value "$SERVICE"); SVC_USER=${SVC_USER:-root}
SVC_GROUP=$(systemctl show -p Group --value "$SERVICE"); SVC_GROUP=${SVC_GROUP:-$SVC_USER}
ok "程序目录 $OLD_DIR（版本 $OLD_VER）"
ok "数据目录 $DATA_DIR"
ok "解释器 $PY，端口 $PORT，运行用户 $SVC_USER"

[ "$OLD_VER" != "$NEW_VER" ] || die "当前已经是 $NEW_VER，无需升级"
[ -x "$PY" ] || die "ExecStart 的解释器不存在：$PY"
case "$DATA_DIR/" in
  "$OLD_DIR"/*) die "数据目录 $DATA_DIR 在程序目录之内，换目录会丢数据。先在 systemd 里设置 AI2050_DIST_DIR 指向程序目录之外并迁移数据（见 deploy/README_DEPLOY.md 2.1）";;
esac
[ -f "$DATA_DIR/dist.sqlite3" ] || warn "数据目录里还没有 dist.sqlite3（新中心？）"

LAYOUT=fixed
if [[ "$(basename "$OLD_DIR")" =~ ^ai2050-center-[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  LAYOUT=versioned
  NEW_DIR="$(dirname "$OLD_DIR")/$NAME"
  NEW_DIR_RAW="$(dirname "$OLD_DIR_RAW")/$NAME"
  case "$PY" in "$OLD_DIR"/*) die "解释器在旧版本目录里（$PY），换目录后会失效；请先把 Python 环境放到版本目录之外";; esac
  [ ! -e "$NEW_DIR" ] || die "$NEW_DIR 已存在：确认后删除或改名再运行"
else
  NEW_DIR="$OLD_DIR"
  PROGRAM_BAK="$OLD_DIR.bak-$OLD_VER-$TS"
fi
ok "布局：$([ $LAYOUT = versioned ] && echo "版本目录 → $NEW_DIR" || echo "固定目录（原地同步，旧程序备份为 $PROGRAM_BAK）")"

# ---------- 3. 备份 ----------
step "备份"
mkdir -p "$BACKUP_DIR"; chmod 700 "$BACKUP_DIR"
if [ -f "$DATA_DIR/dist.sqlite3" ]; then
  DB_BAK="$BACKUP_DIR/dist-$OLD_VER-$TS.sqlite3"
  "$PY" - "$DATA_DIR/dist.sqlite3" "$DB_BAK" <<'EOF'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=60)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
assert dst.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
dst.close(); src.close()
EOF
  ok "数据库 → $DB_BAK（$(du -h "$DB_BAK" | cut -f1)，完整性已检查）"
fi
for ARCHIVE_DB in research_library/library.sqlite3 research_library/test_archive/archive.sqlite3 fleet.sqlite3; do
  if [ -f "$DATA_DIR/$ARCHIVE_DB" ]; then
    ARCHIVE_BAK="$BACKUP_DIR/$(echo "$ARCHIVE_DB" | tr '/' '_')-$OLD_VER-$TS.sqlite3"
    "$PY" - "$DATA_DIR/$ARCHIVE_DB" "$ARCHIVE_BAK" <<'EOF'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=60)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
assert dst.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
dst.close(); src.close()
EOF
    ok "研究档案数据库 → $ARCHIVE_BAK（完整性已检查；对象文件保留在原数据目录）"
  fi
done
UNIT_FILES=("$UNIT")
for f in /etc/systemd/system/"$SERVICE".service.d/*.conf; do [ -f "$f" ] && UNIT_FILES+=("$f"); done
UNIT_BAK="$BACKUP_DIR/systemd-$OLD_VER-$TS"
mkdir -p "$UNIT_BAK"
for f in "${UNIT_FILES[@]}"; do cp -p "$f" "$UNIT_BAK/$(echo "$f" | tr '/' '_')"; done
ok "systemd 配置 → $UNIT_BAK"

# ---------- 4. 部署 ----------
step "部署 $NEW_VER"
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/ai2050-upgrade.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
tar xzf "$PKG" -C "$STAGE"
SRC="$STAGE/$NAME"
[ -f "$SRC/deploy/center_app.py" ] || die "发布包内容不完整：缺 deploy/center_app.py"
PKG_VER=$(tr -d '[:space:]' < "$SRC/VERSION" 2>/dev/null || true)      # 容忍 CRLF 与行尾空白
[ "$PKG_VER" = "$NEW_VER" ] || die "发布包里的 VERSION 是 '$PKG_VER'，与文件名的 $NEW_VER 不符"
required_contracts=$("$PY" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1],encoding="utf-8")).get("required_runnable_contracts",{})))' "$SRC/RELEASE_MANIFEST.json") || die "无法读取发布包合同清单"

FLEET_HOLD=/etc/systemd/system/$SERVICE.service.d/99-ai2050-fleet-release-hold.conf
FLEET_HOLD_NEEDED=false
FLEET_HOLD_CREATED=false
if grep -Fq 'AI2050_FLEET_EXTERNAL_PARTICIPATION' "$SRC/deploy/fleet_service.py" 2>/dev/null; then
  FLEET_HOLD_NEEDED=true
  printf '[Service]\nUnsetEnvironment=AI2050_FLEET_EXTERNAL_PARTICIPATION\n' > "$STAGE/fleet-release-hold.conf"
  if [ -e "$FLEET_HOLD" ] || [ -L "$FLEET_HOLD" ]; then
    [ ! -L "$FLEET_HOLD" ] && cmp -s "$FLEET_HOLD" "$STAGE/fleet-release-hold.conf" || \
      die "现有 $FLEET_HOLD 与本次关闭配置不一致，请人工核对"
  fi
fi

rollback() {
  trap - ERR
  printf '\n\033[31m✗ %s，回退到 %s\033[0m\n' "$1" "$OLD_VER" >&2
  if [ "$FLEET_HOLD_CREATED" = true ]; then rm -f -- "$FLEET_HOLD"; fi
  for f in "${UNIT_FILES[@]}"; do cp -p "$UNIT_BAK/$(echo "$f" | tr '/' '_')" "$f"; done
  if [ $LAYOUT = fixed ] && [ -d "$PROGRAM_BAK" ]; then
    rsync -a --checksum --delete "$PROGRAM_BAK/" "$OLD_DIR/"
  fi
  systemctl daemon-reload
  systemctl restart "$SERVICE" || true
  sleep 3
  echo "--- 新版本启动日志（最后 40 行）---" >&2
  journalctl -u "$SERVICE" -n 40 --no-pager >&2 || true
  if curl -fsS -m 5 "$HEALTH" 2>/dev/null | "$PY" -c 'import json,sys; sys.exit(json.load(sys.stdin).get("version") != sys.argv[1])' "$OLD_VER"; then
    echo "已回退，服务正常（$OLD_VER）。新版本目录与备份保留，便于排查。" >&2
  else
    echo "回退后服务仍未响应：systemctl status $SERVICE；数据库备份在 ${DB_BAK:-（无）}" >&2
  fi
  exit 1
}

if ! cmp -s "$OLD_DIR/deploy/requirements-center.txt" "$SRC/deploy/requirements-center.txt"; then
  "$(dirname "$PY")/pip" install -q -r "$SRC/deploy/requirements-center.txt" || die "依赖安装失败（尚未改动服务）"
  ok "依赖已按新 requirements-center.txt 更新"
fi

if [ $LAYOUT = versioned ]; then
  mv "$SRC" "$NEW_DIR"
  chown -R "$SVC_USER:$SVC_GROUP" "$NEW_DIR"
  # 题库正文不在发布包里（按源地址在本机取），但服务器上可能单独放过一份：
  # 换目录时把它带过去，否则升级后中心会从「按正文统计」退化成「按 meta 摘要」
  # （题量与三类分布一样，但没有逐题能力，界面会标注「建库时统计」）。
  for f in "$OLD_DIR"/data/lang_bench/questions*.jsonl; do
    [ -f "$f" ] || continue
    mkdir -p "$NEW_DIR/data/lang_bench"
    cp -p "$f" "$NEW_DIR/data/lang_bench/"
    ok "题库正文随版本目录带过去：$(basename "$f")"
  done
  trap 'rollback "切换服务配置时执行失败（行 $LINENO）"' ERR
  for f in "${UNIT_FILES[@]}"; do sed -i "s#$OLD_DIR_RAW#$NEW_DIR_RAW#g" "$f"; done
  grep -q "$NEW_DIR_RAW" "${UNIT_FILES[@]}" || rollback "systemd 配置里没找到 $OLD_DIR_RAW，无法改指新目录"
  ok "程序 → $NEW_DIR；systemd 已改指新目录"
else
  command -v rsync >/dev/null || die "需要 rsync"
  [ ! -e "$PROGRAM_BAK" ] || die "旧程序备份路径已存在：$PROGRAM_BAK"
  cp -a "$OLD_DIR" "$PROGRAM_BAK"
  trap 'rollback "同步程序时执行失败（行 $LINENO）"' ERR
  # --delete 会删掉包里没有的文件，所以显式排除题库正文：它可能被单独放在服务器上，
  # 属于数据而不是程序，升级不该动它。
  # VERSION is generated when packaging. Two releases may carry different bytes
  # with identical sizes and mtimes, which rsync's default quick check skips.
  rsync -a --checksum --delete --exclude '__pycache__' --exclude 'data/lang_bench/questions*.jsonl' "$SRC/" "$OLD_DIR/"
  cmp -s "$SRC/VERSION" "$OLD_DIR/VERSION" || rollback "固定目录中的 VERSION 与发布包不一致"
  chown -R "$SVC_USER:$SVC_GROUP" "$OLD_DIR"
  ok "程序已同步到 $OLD_DIR（旧程序 → $PROGRAM_BAK；题库正文保留）"
fi

# ---------- 5. 重启与检查 ----------
step "重启"
if [ "$FLEET_HOLD_NEEDED" = true ] && [ ! -e "$FLEET_HOLD" ]; then
  mkdir -p "$(dirname "$FLEET_HOLD")"
  FLEET_HOLD_CREATED=true
  install -m 0644 "$STAGE/fleet-release-hold.conf" "$FLEET_HOLD"
fi
systemctl daemon-reload
systemctl restart "$SERVICE" || rollback "重启失败"
deadline=$((SECONDS + HEALTH_TIMEOUT))
body=''
healthy=false
while [ $SECONDS -lt $deadline ]; do
  body=$(curl -fsS -m 5 "$HEALTH" 2>/dev/null || true)
  if [ -n "$body" ] && "$PY" -c 'import json,sys; sys.exit(json.load(sys.stdin).get("version") != sys.argv[1])' "$NEW_VER" <<<"$body" 2>/dev/null; then
    healthy=true
    break
  fi
  systemctl is-failed -q "$SERVICE" && rollback "服务启动后退出"
  sleep 2
done
[ -n "$body" ] || rollback "${HEALTH_TIMEOUT} 秒内 $HEALTH 没有响应"
[ "$healthy" = true ] || rollback "${HEALTH_TIMEOUT} 秒内 health 未报告版本 $NEW_VER：$body"
grep -q '"data_dir_in_release": *false' <<<"$body" || warn "health 报告 data_dir_in_release 不是 false：$body"
ok "$HEALTH → $NEW_VER"
if [ "$FLEET_HOLD_NEEDED" = true ]; then
  if ! curl -fsS -m 10 "http://127.0.0.1:$PORT/api/fleet/state" | \
      "$PY" -c 'import json,sys; sys.exit(json.load(sys.stdin).get("external_participation") is not False)'; then
    rollback "参与层状态无法确认关闭"
  fi
  ok "外部参与已关闭：$FLEET_HOLD"
fi
if [ "$required_contracts" != '{}' ]; then
  if ! curl -fsS -m 15 "http://127.0.0.1:$PORT/api/research/work-units" | \
      "$PY" -c 'import json,sys; expected=json.loads(sys.argv[1]); actual={r["contract_id"]:r["contract_sha256"] for r in json.load(sys.stdin)["runnable_contracts"]}; sys.exit(any(actual.get(k)!=v for k,v in expected.items()))' "$required_contracts"; then
    rollback "运行中的中心未读回随包安装的规范合同"
  fi
  ok "运行中的中心已读回随包安装的规范合同"
fi
if [ -f "$NEW_DIR/deploy/project_status_service.py" ]; then
  origin="http://127.0.0.1:$PORT"
  if ! curl -fsS -m 15 "$origin/api/research/project-status" | \
      "$PY" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(d.get("schema")!="project_status.v1" or d.get("center_version")!=sys.argv[1])' "$NEW_VER"; then
    rollback "新版项目状态接口未通过读回"
  fi
  if ! curl -fsS -m 15 "$origin/api/research/project-status/standard" | \
      "$PY" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(d.get("schema")!="project_standard.v1" or not d.get("milestones"))'; then
    rollback "随包项目规范未通过读回"
  fi
  if ! curl -fsS -m 15 "$origin/api/research/data-catalog?limit=0" | \
      "$PY" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(d.get("schema")!="center_data_catalog.v1" or not d.get("types"))'; then
    rollback "新版数据目录未通过读回"
  fi
  ok "项目状态、项目规范与数据目录已读回"
fi
trap - ERR

step "完成：$OLD_VER → $NEW_VER"
echo "  数据库备份：${DB_BAK:-（无）}"
echo "  systemd 备份：$UNIT_BAK"
if [ $LAYOUT = versioned ]; then
  echo "  旧版本目录保留：$OLD_DIR"
  echo "  回退：把 $UNIT_BAK 里的配置复制回 ${UNIT_FILES[*]}，再 systemctl daemon-reload && systemctl restart $SERVICE"
else
  echo "  旧程序备份：$PROGRAM_BAK"
  echo "  回退：rsync -a --checksum --delete $PROGRAM_BAK/ $OLD_DIR/ && systemctl restart $SERVICE"
fi
