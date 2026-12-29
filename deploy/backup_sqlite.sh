#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/tassajara-weather/app"
DB_SRC="${APP_DIR}/tassajara_weather.db"
BACKUP_ROOT="/mnt/backup"
STAMP="$(date -u +%F)"
OUT="${BACKUP_ROOT}/sqlite/tassajara_weather_${STAMP}.db"

mkdir -p "${BACKUP_ROOT}/sqlite" "${BACKUP_ROOT}/config" "${BACKUP_ROOT}/cold_archive"

# 1. Online WAL-safe SQLite snapshot + integrity verification
/usr/bin/sqlite3 "${DB_SRC}" ".timeout 20000" ".backup '${OUT}'"
/usr/bin/sqlite3 "${OUT}" "PRAGMA integrity_check;" | grep -qx "ok"

# 2. Mirror local secrets and landmark config onto backup SSD
cp -a /opt/tassajara-weather/.env       "${APP_DIR}/data/creek_landmarks.json"       "${BACKUP_ROOT}/config/"

# 3. Export aged raw 168h forecasts (Days 3..6) to monthly Zstd Parquet + R2 cold/
#    (Runs offline-safe: local Parquet always writes even if WAN/R2 is down)
"${APP_DIR}/.venv/bin/python3" "${APP_DIR}/r2_sync.py"     --archive-cold     --db "${DB_SRC}"     --archive-dir "${BACKUP_ROOT}/cold_archive"     || echo "WARNING: cold Parquet archive exited non-zero" >&2

# 4. Retain 30 days of local daily SQLite snapshots
find "${BACKUP_ROOT}/sqlite" -name "tassajara_weather_*.db" -mtime +30 -delete
