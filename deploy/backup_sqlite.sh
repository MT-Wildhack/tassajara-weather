#!/usr/bin/env bash
set -euo pipefail

DB_SRC="/opt/tassajara-weather/app/tassajara_weather.db"
BACKUP_ROOT="/mnt/backup"
STAMP="$(date +%F)"
OUT="${BACKUP_ROOT}/sqlite/tassajara_weather_${STAMP}.db"

mkdir -p "${BACKUP_ROOT}/sqlite" "${BACKUP_ROOT}/config"

/usr/bin/sqlite3 "${DB_SRC}" ".timeout 20000" ".backup '${OUT}'"
/usr/bin/sqlite3 "${OUT}" "PRAGMA integrity_check;" | grep -qx "ok"

cp -a /opt/tassajara-weather/.env \
      /opt/tassajara-weather/app/data/creek_landmarks.json \
      "${BACKUP_ROOT}/config/"

find "${BACKUP_ROOT}/sqlite" -name "tassajara_weather_*.db" -mtime +30 -delete
