#!/usr/bin/env python3
"""
r2_sync.py — Phase 2 Cloudflare R2 Hot-Snapshot, Creek Overlay, Cold Parquet Archive & Watchdog

Roles:
  - tzmc-env-01 (hourly)  : python r2_sync.py --push-hot
  - tzmc-env-01 (5-15m)   : python r2_sync.py --push-creek
  - tzmc-env-01 (daily)   : python r2_sync.py --archive-cold --backup-sqlite-dir /mnt/backup/sqlite_daily
  - tzmc-env-01 (weekly)  : python r2_sync.py --push-hot --push-model
  - GitHub Watchdog       : python r2_sync.py --check-heartbeat --max-age-min 90
  - GitHub Failover       : python r2_sync.py --pull-failover-base /tmp/failover.db
                            python r2_sync.py --push-hot --db /tmp/failover.db --prefix failover
  - Streamlit Cloud       : r2_sync.ensure_fresh_local_db()
"""

import argparse
import gzip
import json
import logging
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("TassajaraR2Sync")

DEFAULT_CACHE_DIR = Path("/tmp/tassajara_r2")
HOT_DB_KEY = "hot/tassajara_hot.db.gz"
FAILOVER_DB_KEY = "failover/tassajara_failover.db.gz"
HOT_MODEL_KEY = "hot/tassajara_mos_v1.joblib"
HOT_CREEK_KEY = "hot/creek_latest.json"
HOT_HEARTBEAT_KEY = "hot/heartbeat.json"

CREEK_STATE_KEYS = (
    "creek_radar_last_utc",
    "creek_temp_last_utc",
    "creek_debris_dam_anomaly_json",
)

COLD_TABLES = {
    "nws_forecasts": ("issue_time_utc", "valid_time_utc"),
    "mos_corrected_forecasts": ("issue_time_utc", "valid_time_utc", "model_version"),
    "hydrological_forecast_series": ("issue_time_utc", "valid_time_utc"),
}


def get_r2_config() -> Dict[str, str]:
    return {
        "account_id": os.getenv("R2_ACCOUNT_ID", "").strip(),
        "bucket": os.getenv("R2_BUCKET_NAME", "tassajara-weather-data").strip(),
        "access_key": os.getenv("R2_ACCESS_KEY_ID", "").strip(),
        "secret_key": os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
    }


def get_r2_client():
    import boto3
    from botocore.config import Config

    cfg = get_r2_config()
    if not (cfg["account_id"] and cfg["bucket"] and cfg["access_key"] and cfg["secret_key"]):
        raise RuntimeError(
            "Missing R2 credentials (R2_ACCOUNT_ID, R2_BUCKET_NAME, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY)."
        )

    endpoint_url = f"https://{cfg['account_id']}.r2.cloudflarestorage.com"
    try:
        boto_cfg = Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
            connect_timeout=10,
            read_timeout=30,
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        )
    except TypeError:
        boto_cfg = Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
            connect_timeout=10,
            read_timeout=30,
        )

    client = boto3.client(
        service_name="s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=cfg["access_key"],
        aws_secret_access_key=cfg["secret_key"],
        region_name="auto",
        config=boto_cfg,
    )
    return client, cfg["bucket"]


def _online_sqlite_snapshot(src_db: str, dst_db: str) -> None:
    """Creates a transactionally consistent copy of a live WAL SQLite DB via the backup API."""
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30)
    dst_conn = sqlite3.connect(dst_db, timeout=30)
    try:
        src_conn.backup(dst_conn)
        dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        dst_conn.execute("PRAGMA journal_mode=DELETE;")
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()


def _gzip_file(src_path: Path, dst_gz: Path, compresslevel: int = 6) -> None:
    with open(src_path, "rb") as f_in, gzip.open(dst_gz, "wb", compresslevel=compresslevel) as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)


def _db_health_summary(db_path: str) -> Dict[str, Any]:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as conn:
        def _scalar(sql: str, default=None):
            try:
                row = conn.execute(sql).fetchone()
                return row[0] if row else default
            except Exception:
                return default

        return {
            "obs_count": int(_scalar("SELECT COUNT(*) FROM local_observations WHERE temp_c IS NOT NULL", 0) or 0),
            "nws_count": int(_scalar("SELECT COUNT(*) FROM nws_forecasts", 0) or 0),
            "mos_count": int(_scalar("SELECT COUNT(*) FROM mos_corrected_forecasts", 0) or 0),
            "gauge_count": int(_scalar("SELECT COUNT(*) FROM stream_gauge_observations", 0) or 0),
            "latest_obs_utc": _scalar("SELECT MAX(valid_time_utc) FROM local_observations WHERE temp_c IS NOT NULL"),
            "latest_gauge_utc": _scalar("SELECT MAX(valid_time_utc) FROM stream_gauge_observations WHERE qc_flag = 'OK'"),
        }


def push_hot(
    db_path: str = "tassajara_weather.db",
    model_path: str = "models/tassajara_mos_v1.joblib",
    push_model: bool = False,
    prefix: str = "hot",
) -> Dict[str, Any]:
    """Snapshots SQLite safely, gzips it, and uploads to R2 hot/ or failover/."""
    client, bucket = get_r2_client()
    db_key = HOT_DB_KEY if prefix == "hot" else FAILOVER_DB_KEY

    with tempfile.TemporaryDirectory(prefix="tzmc_r2_push_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        snap_db = tmp_path / "snapshot.db"
        snap_gz = tmp_path / "snapshot.db.gz"

        _online_sqlite_snapshot(db_path, str(snap_db))
        _gzip_file(snap_db, snap_gz)
        gz_mb = round(snap_gz.stat().st_size / (1024.0 * 1024.0), 2)

        client.upload_file(
            str(snap_gz),
            bucket,
            db_key,
            ExtraArgs={"ContentType": "application/gzip"},
        )
        logger.info(f"Uploaded {db_key} ({gz_mb:.2f} MB gzipped) to R2 bucket '{bucket}'.")

        if push_model and Path(model_path).exists():
            client.upload_file(
                str(model_path),
                bucket,
                HOT_MODEL_KEY,
                ExtraArgs={"ContentType": "application/octet-stream"},
            )
            m_mb = round(Path(model_path).stat().st_size / (1024.0 * 1024.0), 2)
            logger.info(f"Uploaded {HOT_MODEL_KEY} ({m_mb:.2f} MB) to R2.")

        result = {
            "updated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "host": socket.gethostname(),
            "prefix": prefix,
            "db_key": db_key,
            "db_gzip_mb": gz_mb,
            "stats": _db_health_summary(str(snap_db)),
        }

        if prefix == "hot":
            client.put_object(
                Bucket=bucket,
                Key=HOT_HEARTBEAT_KEY,
                Body=json.dumps(result, indent=2).encode("utf-8"),
                ContentType="application/json",
            )
            logger.info(f"Updated {HOT_HEARTBEAT_KEY} (latest_obs={result['stats']['latest_obs_utc']}).")

        return result


def push_creek_latest(db_path: str = "tassajara_weather.db", hours: int = 72) -> int:
    """Uploads the most recent creek gauge telemetry as a tiny JSON overlay (~5 KB)."""
    client, bucket = get_r2_client()
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=int(hours))).isoformat()

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                    rate_of_rise_m_hr, estimated_discharge_cfs, water_temp_c,
                    battery_v, sensor_health, qc_flag
                FROM stream_gauge_observations
                WHERE valid_time_utc >= ?
                ORDER BY valid_time_utc ASC
                """,
                (cutoff_iso,),
            ).fetchall()
        ]

    state: Dict[str, Dict[str, Any]] = {}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as conn:
            st_rows = conn.execute(
                "SELECT key, val_text, val_num, updated_utc FROM ingest_state WHERE key IN (?, ?, ?)",
                CREEK_STATE_KEYS,
            ).fetchall()
            state = {
                r[0]: {"val_text": r[1], "val_num": r[2], "updated_utc": r[3]}
                for r in st_rows
            }
    except Exception:
        state = {}

    payload = {
        "updated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "host": socket.gethostname(),
        "row_count": len(rows),
        "rows": rows,
        "state": state,
    }
    client.put_object(
        Bucket=bucket,
        Key=HOT_CREEK_KEY,
        Body=json.dumps(payload).encode("utf-8"),
        ContentType="application/json",
    )
    logger.info(f"Uploaded {HOT_CREEK_KEY} ({len(rows)} creek rows from last {hours}h).")
    return len(rows)


def archive_cold_parquet(
    db_path: str = "tassajara_weather.db",
    local_archive_dir: str = "/mnt/backup/cold_archive",
    min_age_days: int = 3,
    max_age_days: int = 6,
    upload_to_r2: bool = True,
    backup_sqlite_dir: Optional[str] = None,
    keep_daily_backups: int = 14,
) -> Dict[str, int]:
    """
    Exports raw 168-hour forecast rows aged [min_age_days, max_age_days] to monthly Zstd Parquet
    files BEFORE Day-4 thinning deletes them, syncing each updated monthly shard to R2 cold/.
    Optionally writes a rotating daily gzipped SQLite backup to backup_sqlite_dir.
    """
    import pandas as pd

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    upper_iso = (now_utc - timedelta(days=int(min_age_days))).isoformat()
    lower_iso = (now_utc - timedelta(days=int(max_age_days))).isoformat()

    archive_root = Path(local_archive_dir)
    archive_root.mkdir(parents=True, exist_ok=True)
    client, bucket = (None, None)
    if upload_to_r2:
        try:
            client, bucket = get_r2_client()
        except Exception as exc:
            logger.warning(f"R2 unavailable for cold sync (local Parquet still written): {exc}")

    exported_counts: Dict[str, int] = {}
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30) as conn:
        for tbl, pk_cols in COLD_TABLES.items():
            df = pd.read_sql_query(
                f"""
                SELECT * FROM {tbl}
                WHERE issue_time_utc >= ? AND issue_time_utc < ?
                """,
                conn,
                params=(lower_iso, upper_iso),
            )
            exported_counts[tbl] = len(df)
            if df.empty:
                continue

            df["_ym"] = df["issue_time_utc"].astype(str).str.slice(0, 7)
            for ym, grp in df.groupby("_ym"):
                ym_dir = archive_root / str(ym)
                ym_dir.mkdir(parents=True, exist_ok=True)
                dest = ym_dir / f"{tbl}.parquet"
                chunk = grp.drop(columns=["_ym"])

                if dest.exists():
                    prev = pd.read_parquet(dest, engine="pyarrow")
                    merged = pd.concat([prev, chunk], ignore_index=True)
                else:
                    merged = chunk

                merged = merged.drop_duplicates(subset=list(pk_cols), keep="last").sort_values(
                    list(pk_cols)
                )
                tmp_pq = dest.with_suffix(".parquet.tmp")
                merged.to_parquet(tmp_pq, engine="pyarrow", compression="zstd", index=False)
                os.replace(tmp_pq, dest)

                if client and bucket:
                    try:
                        r2_key = f"cold/{ym}/{tbl}.parquet"
                        client.upload_file(str(dest), bucket, r2_key)
                        logger.info(f"Synced {r2_key} ({len(merged):,} total rows in month shard).")
                    except Exception as exc:
                        logger.warning(f"R2 cold upload skipped for {ym}/{tbl} (offline-safe): {exc}")

    if backup_sqlite_dir:
        bdir = Path(backup_sqlite_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = now_utc.strftime("%Y%m%d")
        out_gz = bdir / f"tassajara_weather_{stamp}.db.gz"
        with tempfile.TemporaryDirectory(prefix="tzmc_daily_bak_") as tmp_dir:
            snap_db = Path(tmp_dir) / "daily.db"
            _online_sqlite_snapshot(db_path, str(snap_db))
            tmp_gz = out_gz.with_suffix(".gz.tmp")
            _gzip_file(snap_db, tmp_gz)
            os.replace(tmp_gz, out_gz)
        old_baks = sorted(bdir.glob("tassajara_weather_*.db.gz"))
        for stale in old_baks[:-int(keep_daily_backups)]:
            stale.unlink(missing_ok=True)
        logger.info(f"Saved local SQLite daily backup: {out_gz}")

    return exported_counts


def read_heartbeat() -> Optional[Dict[str, Any]]:
    from botocore.exceptions import ClientError

    client, bucket = get_r2_client()
    try:
        obj = client.get_object(Bucket=bucket, Key=HOT_HEARTBEAT_KEY)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except ClientError:
        return None


def heartbeat_age_minutes(hb: Optional[Dict[str, Any]]) -> float:
    if not isinstance(hb, dict) or not hb.get("updated_utc"):
        return 999999.0
    ts = datetime.fromisoformat(str(hb["updated_utc"]).replace("Z", "+00:00"))
    return max(0.0, (datetime.now(timezone.utc) - ts).total_seconds() / 60.0)


def _head_key(client, bucket: str, key: str) -> Optional[Dict[str, Any]]:
    from botocore.exceptions import ClientError

    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError:
        return None


def _download_gz_db_atomically(client, bucket: str, key: str, dest_db: Path) -> None:
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dest_db.with_suffix(".db.gz.tmp")
    tmp_db = dest_db.with_suffix(".db.tmp")
    try:
        client.download_file(bucket, key, str(tmp_gz))
        with gzip.open(tmp_gz, "rb") as f_in, open(tmp_db, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
        os.replace(tmp_db, dest_db)
    finally:
        tmp_gz.unlink(missing_ok=True)
        tmp_db.unlink(missing_ok=True)


def _merge_creek_overlay(db_path: Path, payload: Dict[str, Any]) -> int:
    rows = payload.get("rows") or []
    state = payload.get("state") or {}
    if (not rows and not state) or not db_path.exists():
        return 0
    tuples = [
        (
            r.get("valid_time_utc"),
            r.get("gauge_id") or "TASS_CREEK_FOOTBRIDGE",
            r.get("stream_stage_m"),
            r.get("stream_stage_ft"),
            r.get("rate_of_rise_m_hr"),
            r.get("estimated_discharge_cfs"),
            r.get("water_temp_c"),
            r.get("battery_v"),
            r.get("sensor_health") or "OK",
            r.get("qc_flag") or "OK",
        )
        for r in rows
        if r.get("valid_time_utc")
    ]
    with sqlite3.connect(str(db_path), timeout=15) as conn:
        if tuples:
            conn.executemany(
                """
                INSERT OR REPLACE INTO stream_gauge_observations (
                    valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                    rate_of_rise_m_hr, estimated_discharge_cfs, water_temp_c,
                    battery_v, sensor_health, qc_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuples,
            )
        if isinstance(state, dict) and state:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS ingest_state (key TEXT PRIMARY KEY, val_text TEXT, val_num REAL, updated_utc TEXT)"
            )
            for k, v in state.items():
                if k in CREEK_STATE_KEYS and isinstance(v, dict):
                    conn.execute(
                        "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, ?, ?)",
                        (k, v.get("val_text"), v.get("val_num"), v.get("updated_utc")),
                    )
        conn.commit()
    return len(tuples)


def ensure_fresh_local_db(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    failover_stale_minutes: float = 90.0,
    sync_model: bool = True,
) -> Dict[str, Any]:
    """
    ETag-cached R2 reader for Streamlit Community Cloud.
    Selects hot/tassajara_hot.db.gz normally, switches to failover/tassajara_failover.db.gz
    if the edge heartbeat is stale and failover is newer, and overlays hot/creek_latest.json.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_db = cache_dir / "tassajara_weather.db"
    local_model = cache_dir / "tassajara_mos_v1.joblib"
    db_etag_file = cache_dir / ".db.etag"
    creek_etag_file = cache_dir / ".creek.etag"
    model_etag_file = cache_dir / ".model.etag"

    status: Dict[str, Any] = {
        "db_path": str(local_db),
        "model_path": str(local_model),
        "source": "cache",
        "heartbeat_age_min": None,
        "error": None,
    }

    try:
        client, bucket = get_r2_client()
        hb = read_heartbeat()
        age_min = heartbeat_age_minutes(hb)
        status["heartbeat_age_min"] = round(age_min, 1) if age_min < 99999 else None

        hot_head = _head_key(client, bucket, HOT_DB_KEY)
        fail_head = _head_key(client, bucket, FAILOVER_DB_KEY) if age_min > failover_stale_minutes else None

        chosen_key = HOT_DB_KEY
        chosen_head = hot_head
        if fail_head is not None:
            if hot_head is None or fail_head["LastModified"] > hot_head["LastModified"]:
                chosen_key = FAILOVER_DB_KEY
                chosen_head = fail_head

        if chosen_head is None:
            status["error"] = "No hot or failover database object found in R2."
            return status

        remote_etag = f"{chosen_key}:{chosen_head.get('ETag', '')}"
        cached_etag = db_etag_file.read_text().strip() if db_etag_file.exists() else ""
        db_refreshed = False

        if (not local_db.exists()) or remote_etag != cached_etag:
            _download_gz_db_atomically(client, bucket, chosen_key, local_db)
            db_etag_file.write_text(remote_etag)
            db_refreshed = True

        status["source"] = "r2_failover" if chosen_key == FAILOVER_DB_KEY else "r2_hot"

        # Overlay sub-hourly creek telemetry whenever DB refreshed OR creek JSON updated
        creek_head = _head_key(client, bucket, HOT_CREEK_KEY)
        if creek_head is not None:
            remote_c_etag = str(creek_head.get("ETag", ""))
            cached_c_etag = creek_etag_file.read_text().strip() if creek_etag_file.exists() else ""
            if db_refreshed or remote_c_etag != cached_c_etag:
                c_obj = client.get_object(Bucket=bucket, Key=HOT_CREEK_KEY)
                c_payload = json.loads(c_obj["Body"].read().decode("utf-8"))
                _merge_creek_overlay(local_db, c_payload)
                creek_etag_file.write_text(remote_c_etag)

        # Sync weekly MOS model artifact if updated
        if sync_model:
            model_head = _head_key(client, bucket, HOT_MODEL_KEY)
            if model_head is not None:
                remote_m_etag = str(model_head.get("ETag", ""))
                cached_m_etag = model_etag_file.read_text().strip() if model_etag_file.exists() else ""
                if (not local_model.exists()) or remote_m_etag != cached_m_etag:
                    tmp_m = local_model.with_suffix(".joblib.tmp")
                    client.download_file(bucket, HOT_MODEL_KEY, str(tmp_m))
                    os.replace(tmp_m, local_model)
                    model_etag_file.write_text(remote_m_etag)

    except Exception as exc:
        logger.warning(f"R2 sync warning (continuing with local cache if present): {exc}")
        status["error"] = str(exc)

    return status


def pull_failover_base(dest_db: str, dest_model: str = "models/tassajara_mos_v1.joblib") -> str:
    """Downloads the newest available DB (hot vs failover) + model from R2 for Actions failover."""
    client, bucket = get_r2_client()
    hot_head = _head_key(client, bucket, HOT_DB_KEY)
    fail_head = _head_key(client, bucket, FAILOVER_DB_KEY)

    chosen_key = None
    if hot_head and fail_head:
        chosen_key = FAILOVER_DB_KEY if fail_head["LastModified"] > hot_head["LastModified"] else HOT_DB_KEY
    elif hot_head:
        chosen_key = HOT_DB_KEY
    elif fail_head:
        chosen_key = FAILOVER_DB_KEY
    else:
        raise RuntimeError("Neither hot nor failover DB exists in R2 yet.")

    _download_gz_db_atomically(client, bucket, chosen_key, Path(dest_db))
    logger.info(f"Pulled failover base {chosen_key} -> {dest_db}")

    model_head = _head_key(client, bucket, HOT_MODEL_KEY)
    if model_head is not None:
        m_dest = Path(dest_model)
        m_dest.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, HOT_MODEL_KEY, str(m_dest))
        logger.info(f"Pulled {HOT_MODEL_KEY} -> {dest_model}")

    return chosen_key


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Cloudflare R2 sync helper for tassajara-weather.")
    parser.add_argument("--db", default="tassajara_weather.db", help="Path to SQLite database")
    parser.add_argument("--model", default="models/tassajara_mos_v1.joblib", help="Path to MOS model artifact")
    parser.add_argument("--push-hot", action="store_true", help="Snapshot & upload DB to R2")
    parser.add_argument("--push-model", action="store_true", help="Also upload joblib model artifact")
    parser.add_argument("--prefix", choices=("hot", "failover"), default="hot", help="Upload target prefix")
    parser.add_argument("--push-creek", action="store_true", help="Upload 72h creek JSON overlay")
    parser.add_argument("--archive-cold", action="store_true", help="Export aged 168h runs to Zstd Parquet + R2")
    parser.add_argument("--archive-dir", default="/mnt/backup/cold_archive", help="Local Parquet archive dir")
    parser.add_argument("--backup-sqlite-dir", default="", help="Optional local daily gzipped SQLite backup dir")
    parser.add_argument("--no-r2-cold", action="store_true", help="Write local Parquet only without R2 upload")
    parser.add_argument("--check-heartbeat", action="store_true", help="Exit 0 if edge fresh, 2 if stale")
    parser.add_argument("--max-age-min", type=float, default=90.0, help="Stale threshold in minutes")
    parser.add_argument("--pull-failover-base", default="", help="Download latest R2 DB to this path")
    args = parser.parse_args()

    if args.check_heartbeat:
        hb = read_heartbeat()
        age = heartbeat_age_minutes(hb)
        if age <= args.max_age_min:
            logger.info(f"Edge host healthy: heartbeat age {age:.1f} min <= {args.max_age_min:.0f} min.")
            return 0
        logger.warning(f"Edge heartbeat STALE ({age:.1f} min > {args.max_age_min:.0f} min). Failover needed.")
        return 2

    if args.pull_failover_base:
        pull_failover_base(args.pull_failover_base, args.model)
        return 0

    if args.archive_cold:
        counts = archive_cold_parquet(
            db_path=args.db,
            local_archive_dir=args.archive_dir,
            upload_to_r2=not args.no_r2_cold,
            backup_sqlite_dir=args.backup_sqlite_dir or None,
        )
        logger.info(f"Cold archive complete: {counts}")

    if args.push_creek:
        push_creek_latest(db_path=args.db)

    if args.push_hot:
        push_hot(
            db_path=args.db,
            model_path=args.model,
            push_model=args.push_model,
            prefix=args.prefix,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
