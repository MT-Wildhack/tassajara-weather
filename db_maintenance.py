#!/usr/bin/env python3
"""
db_maintenance.py — Forecast Retention Thinning, Redundant Index Cleanup & Threshold VACUUM

Retention policy across nws_forecasts, mos_corrected_forecasts, and hydrological_forecast_series:
  - Days 0..3   : Keep 100% of hourly 168-hour operational runs.
  - Days 4..30  : Keep lead_time_hours IN (1, 6, 24, 48, 72) on every hourly run,
                  PLUS full contiguous hours 1..72 on the daily 12Z UTC synoptic run.
  - Day 31+     : Keep lead_time_hours = 6 only (plus permanent Archived NWP Grid & MOS_GBM_v3_OOF).
  - Always kept : Latest full operational batch (>= 24 rows) and 100% of observation/state tables.
"""

import argparse
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Dict

logger = logging.getLogger("TassajaraDBMaintenance")

REDUNDANT_INDEXES = (
    "idx_nws_fc_issue",
    "idx_mos_fc_issue",
    "idx_hydro_fc_issue",
)


def drop_redundant_indexes(conn: sqlite3.Connection) -> None:
    """Drops secondary indexes duplicated by composite PRIMARY KEY (issue_time_utc, ...) prefixes."""
    for idx_name in REDUNDANT_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {idx_name};")


def _get_latest_full_issue(conn: sqlite3.Connection, table: str, extra_where: str = "") -> str:
    where_clause = f"WHERE {extra_where}" if extra_where else ""
    row = conn.execute(
        f"""
        SELECT issue_time_utc
        FROM {table}
        {where_clause}
        GROUP BY issue_time_utc
        HAVING COUNT(*) >= 24
        ORDER BY issue_time_utc DESC
        LIMIT 1
        """
    ).fetchone()
    return str(row[0]) if (row and row[0]) else ""


def prune_forecast_tables(
    db_path: str = "tassajara_weather.db",
    full_keep_days: int = 3,
    rolling_keep_days: int = 30,
) -> Dict[str, int]:
    """
    Applies 3-tier lead-bucket + 12Z synoptic thinning across all three forecast tables.
    Prunes mos_corrected_forecasts before nws_forecasts so exact parent lead_time_hours align.
    """
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    cutoff_3d = (now_utc - timedelta(days=int(full_keep_days))).isoformat()
    cutoff_30d = (now_utc - timedelta(days=int(rolling_keep_days))).isoformat()

    deleted = {"mos": 0, "hydro": 0, "nws": 0}

    with sqlite3.connect(db_path, timeout=30) as conn:
        drop_redundant_indexes(conn)

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        latest_mos = (
            _get_latest_full_issue(
                conn,
                "mos_corrected_forecasts",
                "COALESCE(model_version, '') != 'MOS_GBM_v3_OOF'",
            )
            if "mos_corrected_forecasts" in tables
            else ""
        )
        latest_hydro = (
            _get_latest_full_issue(conn, "hydrological_forecast_series")
            if "hydrological_forecast_series" in tables
            else ""
        )
        latest_nws = (
            _get_latest_full_issue(
                conn,
                "nws_forecasts",
                "COALESCE(short_forecast, '') != 'Archived NWP Grid'",
            )
            if "nws_forecasts" in tables
            else ""
        )

        # 1. Prune mos_corrected_forecasts FIRST (uses nws_forecasts.lead_time_hours while intact)
        if "mos_corrected_forecasts" in tables:
            mos_lead_expr = """
                COALESCE(
                    (
                        SELECT f.lead_time_hours
                        FROM nws_forecasts f
                        WHERE f.issue_time_utc = mos_corrected_forecasts.issue_time_utc
                          AND f.valid_time_utc = mos_corrected_forecasts.valid_time_utc
                    ),
                    CAST(ROUND((julianday(valid_time_utc) - julianday(issue_time_utc)) * 24.0) AS INTEGER),
                    -1
                )
            """
            cur = conn.execute(
                f"""
                DELETE FROM mos_corrected_forecasts
                WHERE COALESCE(model_version, '') != 'MOS_GBM_v3_OOF'
                  AND issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_3d
                  AND issue_time_utc >= :cutoff_30d
                  AND NOT (
                      ({mos_lead_expr}) IN (1, 6, 24, 48, 72)
                      OR (
                          COALESCE(strftime('%H', issue_time_utc), '') = '12'
                          AND ({mos_lead_expr}) BETWEEN 1 AND 72
                      )
                  )
                """,
                {
                    "latest_issue": latest_mos,
                    "cutoff_3d": cutoff_3d,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["mos"] += max(0, cur.rowcount)

            cur = conn.execute(
                f"""
                DELETE FROM mos_corrected_forecasts
                WHERE COALESCE(model_version, '') != 'MOS_GBM_v3_OOF'
                  AND issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_30d
                  AND ({mos_lead_expr}) != 6
                """,
                {
                    "latest_issue": latest_mos,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["mos"] += max(0, cur.rowcount)

        # 2. Prune hydrological_forecast_series
        if "hydrological_forecast_series" in tables:
            hydro_lead_expr = (
                "COALESCE("
                "lead_time_hours, "
                "CAST(ROUND((julianday(valid_time_utc) - julianday(issue_time_utc)) * 24.0) AS INTEGER), "
                "-1)"
            )
            cur = conn.execute(
                f"""
                DELETE FROM hydrological_forecast_series
                WHERE issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_3d
                  AND issue_time_utc >= :cutoff_30d
                  AND NOT (
                      ({hydro_lead_expr}) IN (1, 6, 24, 48, 72)
                      OR (
                          COALESCE(strftime('%H', issue_time_utc), '') = '12'
                          AND ({hydro_lead_expr}) BETWEEN 1 AND 72
                      )
                  )
                """,
                {
                    "latest_issue": latest_hydro,
                    "cutoff_3d": cutoff_3d,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["hydro"] += max(0, cur.rowcount)

            cur = conn.execute(
                f"""
                DELETE FROM hydrological_forecast_series
                WHERE issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_30d
                  AND ({hydro_lead_expr}) != 6
                """,
                {
                    "latest_issue": latest_hydro,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["hydro"] += max(0, cur.rowcount)

        # 3. Prune nws_forecasts LAST (always preserves Archived NWP Grid)
        if "nws_forecasts" in tables:
            nws_lead_expr = (
                "COALESCE("
                "lead_time_hours, "
                "CAST(ROUND((julianday(valid_time_utc) - julianday(issue_time_utc)) * 24.0) AS INTEGER), "
                "-1)"
            )
            cur = conn.execute(
                f"""
                DELETE FROM nws_forecasts
                WHERE COALESCE(short_forecast, '') != 'Archived NWP Grid'
                  AND issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_3d
                  AND issue_time_utc >= :cutoff_30d
                  AND NOT (
                      ({nws_lead_expr}) IN (1, 6, 24, 48, 72)
                      OR (
                          COALESCE(strftime('%H', issue_time_utc), '') = '12'
                          AND ({nws_lead_expr}) BETWEEN 1 AND 72
                      )
                  )
                """,
                {
                    "latest_issue": latest_nws,
                    "cutoff_3d": cutoff_3d,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["nws"] += max(0, cur.rowcount)

            cur = conn.execute(
                f"""
                DELETE FROM nws_forecasts
                WHERE COALESCE(short_forecast, '') != 'Archived NWP Grid'
                  AND issue_time_utc != :latest_issue
                  AND issue_time_utc < :cutoff_30d
                  AND ({nws_lead_expr}) != 6
                """,
                {
                    "latest_issue": latest_nws,
                    "cutoff_30d": cutoff_30d,
                },
            )
            deleted["nws"] += max(0, cur.rowcount)

        conn.commit()

    logger.info(
        "Forecast thinning complete (3d full / 30d lead+12Z / 31d+ 6h): "
        f"deleted nws={deleted['nws']}, mos={deleted['mos']}, hydro={deleted['hydro']}."
    )
    return deleted


def checkpoint_and_maybe_vacuum(
    db_path: str = "tassajara_weather.db",
    force_vacuum: bool = False,
    max_size_mb: float = 55.0,
    max_freelist_mb: float = 8.0,
    force_delete_journal: bool = True,
) -> Dict[str, float]:
    """
    Checkpoints WAL, optionally sets journal_mode=DELETE (for Git commits), and
    triggers VACUUM when forced, when file size >= max_size_mb, or when reclaimable
    freelist pages >= max_freelist_mb.
    """
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchall()
        if force_delete_journal:
            conn.execute("PRAGMA journal_mode=DELETE;").fetchall()

        page_size = int(conn.execute("PRAGMA page_size;").fetchone()[0])
        freelist_cnt = int(conn.execute("PRAGMA freelist_count;").fetchone()[0])
        size_before_mb = os.path.getsize(db_path) / (1024.0 * 1024.0)
        freelist_mb = (freelist_cnt * page_size) / (1024.0 * 1024.0)

        did_vacuum = False
        if force_vacuum or size_before_mb >= max_size_mb or freelist_mb >= max_freelist_mb:
            logger.info(
                f"Running VACUUM (size={size_before_mb:.2f} MB, freelist={freelist_mb:.2f} MB, "
                f"forced={force_vacuum})..."
            )
            conn.execute("VACUUM;")
            did_vacuum = True

        size_after_mb = os.path.getsize(db_path) / (1024.0 * 1024.0)
        return {
            "size_before_mb": round(size_before_mb, 2),
            "size_after_mb": round(size_after_mb, 2),
            "freelist_mb": round(freelist_mb, 2),
            "did_vacuum": did_vacuum,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Prune forecast tables & reclaim SQLite space.")
    parser.add_argument("--db", default="tassajara_weather.db", help="Path to SQLite database")
    parser.add_argument("--vacuum", action="store_true", help="Force VACUUM after pruning")
    parser.add_argument(
        "--keep-wal",
        action="store_true",
        help="Keep WAL journal mode instead of switching to DELETE",
    )
    args = parser.parse_args()

    prune_forecast_tables(args.db)
    stats = checkpoint_and_maybe_vacuum(
        args.db,
        force_vacuum=args.vacuum,
        force_delete_journal=not args.keep_wal,
    )
    print(f"DB Maintenance Result: {stats}")
