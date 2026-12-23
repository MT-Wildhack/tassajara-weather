#!/usr/bin/env python3
"""Conflict-free JSON sync between Stone Office NucBox G3 Plus and GitHub Actions."""

import argparse
import json
import logging
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CreekGaugeGitSync")

SYNC_STATE_KEYS = (
    "creek_radar_last_utc",
    "creek_temp_last_utc",
    "creek_debris_dam_anomaly_json",
)


def export_payload(db_path: str, hours: int = 72) -> dict:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    try:
        rows = conn.execute(
            """
            SELECT valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                   rate_of_rise_m_hr, estimated_discharge_cfs, water_temp_c,
                   battery_v, sensor_health, qc_flag
            FROM stream_gauge_observations
            WHERE valid_time_utc >= ?
            ORDER BY valid_time_utc ASC
            """,
            (cutoff,),
        ).fetchall()
        st_rows = conn.execute(
            "SELECT key, val_text, val_num, updated_utc FROM ingest_state WHERE key IN (?, ?, ?)",
            SYNC_STATE_KEYS,
        ).fetchall()
    finally:
        conn.close()

    return {
        "schema_version": 1,
        "exported_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "observations": [
            {
                "valid_time_utc": r[0], "gauge_id": r[1], "stream_stage_m": r[2],
                "stream_stage_ft": r[3], "rate_of_rise_m_hr": r[4],
                "estimated_discharge_cfs": r[5], "water_temp_c": r[6],
                "battery_v": r[7], "sensor_health": r[8], "qc_flag": r[9],
            }
            for r in rows
        ],
        "state": {
            r[0]: {"val_text": r[1], "val_num": r[2], "updated_utc": r[3]}
            for r in st_rows
        },
    }


def export_and_push(db_path: str, sync_repo: Path, rel_path: str) -> None:
    payload = export_payload(db_path)
    out_file = sync_repo / rel_path
    out_file.parent.mkdir(parents=True, exist_ok=True)
    new_json = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    # Skip commit if observations & state are identical (ignore exported_utc tick)
    if out_file.exists():
        try:
            old = json.loads(out_file.read_text(encoding="utf-8"))
            if old.get("observations") == payload["observations"] and old.get("state") == payload["state"]:
                logger.info("No new creek gauge telemetry since last sync; skipping Git push.")
                return
        except Exception:
            pass

    def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(sync_repo), *args], capture_output=True, text=True, check=check)

    try:
        _git("fetch", "origin", "main")
        _git("reset", "--hard", "origin/main")
    except subprocess.CalledProcessError as exc:
        logger.warning(f"WAN/Git unreachable (offline-safe skip): {exc.stderr.strip()}")
        return

    out_file.write_text(new_json, encoding="utf-8")
    _git("add", rel_path)
    diff = _git("diff", "--staged", "--quiet", check=False)
    if diff.returncode == 0:
        return
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _git("commit", "-m", f"chore(creek-gauge): sync creek_gauge_sync.json [{ts}] [skip ci]")
    for attempt in (1, 2):
        res = _git("push", "origin", "HEAD:main", check=False)
        if res.returncode == 0:
            logger.info(f"Pushed {len(payload['observations'])} gauge rows cleanly on attempt {attempt}.")
            return
        _git("pull", "--rebase", "origin", "main", check=False)
    logger.warning("Push deferred after retry (will retry next 15-min timer).")


def merge_into_db(db_path: str, input_path: Path) -> None:
    if not input_path.exists():
        logger.info(f"No sync file at {input_path}; nothing to merge.")
        return
    data = json.loads(input_path.read_text(encoding="utf-8"))
    obs = data.get("observations") or []
    state = data.get("state") or {}
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS ingest_state (key TEXT PRIMARY KEY, val_text TEXT, val_num REAL, updated_utc TEXT)"
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO stream_gauge_observations (
                valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                rate_of_rise_m_hr, estimated_discharge_cfs, water_temp_c,
                battery_v, sensor_health, qc_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    o["valid_time_utc"], o.get("gauge_id", "TASS_CREEK_FOOTBRIDGE"),
                    o.get("stream_stage_m"), o.get("stream_stage_ft"),
                    o.get("rate_of_rise_m_hr", 0.0), o.get("estimated_discharge_cfs"),
                    o.get("water_temp_c"), o.get("battery_v"),
                    o.get("sensor_health", "OK"), o.get("qc_flag", "OK"),
                )
                for o in obs
            ],
        )
        for k, v in state.items():
            if k in SYNC_STATE_KEYS:
                conn.execute(
                    "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, ?, ?)",
                    (k, v.get("val_text"), v.get("val_num"), v.get("updated_utc")),
                )
        conn.commit()
    logger.info(f"Merged {len(obs)} creek gauge observations into {db_path}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-and-push", action="store_true")
    ap.add_argument("--merge-into-db", metavar="DB_PATH")
    ap.add_argument("--db", default="tassajara_weather.db")
    ap.add_argument("--sync-repo", default="/opt/tassajara-weather/sync-repo")
    ap.add_argument("--input", default="data/creek_gauge_sync.json")
    args = ap.parse_args()
    if args.merge_into_db:
        merge_into_db(args.merge_into_db, Path(args.input))
    elif args.export_and_push:
        export_and_push(args.db, Path(args.sync_repo), args.input)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
