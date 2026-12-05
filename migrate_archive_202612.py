#!/usr/bin/env python3
"""
migrate_archive_202612.py — Idempotent Archive Recovery & Homogenization CLI (Bundle 5)

Performs five ordered, guarded migrations on tassajara_weather.db:
  1. Scales legacy WL_HISTORIC 16-point wind_dir_deg codes (0..15) by 22.5 deg -> 0.0..337.5 deg.
  2. Updates stations_metadata TASS_VP2 elevation from 485.0 m -> 466.0 m (1,529 ft).
  3. Creates & populates sensor_epochs provenance table (dead anemometer, wind cups, barometer).
  4. Backfills Nov 27–Dec 1 WL_LIVE gaps & -0.06 in rain drift from TZMC_partial_logger_backup_20261201.txt.
  5. Applies parameterized Davis AN28 mslp_hpa homogenization (1,962 ft -> 1,529 ft) for rows strictly
     before --baro-cutoff-utc and recomputes pressure_trend_3hr_hpa across the full archive.

Default mode is --dry-run (modifies nothing).
"""

import argparse
import math
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DB_DEFAULT = "tassajara_weather.db"
LOGGER_DEFAULT = "TZMC_partial_logger_backup_20261201.txt"

OLD_BARO_ELEV_FT = 1962.0
NEW_BARO_ELEV_FT = 1529.0
NEW_ELEV_M = 466.0

COMPASS_TO_DEG: Dict[str, float] = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}


def stull_wetbulb_c(temp_c: float, rh_pct: float) -> float:
    """Stull (2011) empirical wet-bulb temperature approximation (C)."""
    t = float(temp_c)
    rh = float(np.clip(rh_pct, 1.0, 100.0))
    wb = (
        t * math.atan(0.151977 * math.sqrt(rh + 8.313659))
        + math.atan(t + rh)
        - math.atan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * math.atan(0.023101 * rh)
        - 4.686035
    )
    return round(wb, 2)


def davis_an28_ratio(elev_ft: float, t12_f: float, dew_c: float, mslp_ref_hpa: float) -> float:
    """
    Davis Application Note 28 sea-level pressure reduction ratio R(Z, T_12h, T_d).
    Computes virtual temperature (Rankine) with standard elevation lapse & vapor humidity terms.
    """
    t_r = float(t12_f) + 459.67
    # Approximate station pressure for virtual temperature vapor term
    p_stn_est = float(mslp_ref_hpa) / (10.0 ** (OLD_BARO_ELEV_FT / (122.8943111 * (t_r + 0.0018 * OLD_BARO_ELEV_FT))))
    e_hpa = 6.1078 * math.exp((17.27 * float(dew_c)) / (float(dew_c) + 237.3))
    t_v_r = (t_r / max(0.85, 1.0 - 0.378 * (e_hpa / max(p_stn_est, 500.0)))) + 0.0018 * float(elev_ft)
    return 10.0 ** (float(elev_ft) / (122.8943111 * t_v_r))


def an28_homogenize_mslp(mslp_1962_hpa: float, t12_c: float, dew_c: float) -> float:
    """Converts MSLP logged at 1,962 ft console elevation to exact 1,529 ft MSLP (hPa)."""
    t12_f = float(t12_c) * 9.0 / 5.0 + 32.0
    r_old = davis_an28_ratio(OLD_BARO_ELEV_FT, t12_f, dew_c, mslp_1962_hpa)
    r_new = davis_an28_ratio(NEW_BARO_ELEV_FT, t12_f, dew_c, mslp_1962_hpa)
    return round(float(mslp_1962_hpa) * (r_new / r_old), 2)


def parse_partial_logger_hourly(
    logger_path: Path,
    start_utc: str = "2026-11-27T00:00:00+00:00",
    end_utc_inclusive: str = "2026-12-01T16:00:00+00:00",
) -> pd.DataFrame:
    """
    Parses Davis WeatherLink desktop tab-separated 15-min export into complete hourly
    WL_HISTORIC buckets (strictly 4x15-min packets per hour), masking the Nov 26 13:30 PST blip.
    """
    rows = []
    with logger_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    for ln in lines[2:]:
        p = ln.strip().split("\t")
        if len(p) < 17:
            continue
        try:
            t_clean = p[1].strip().replace("a", "AM").replace("p", "PM")
            dt_loc = pd.to_datetime(f"{p[0].strip()} {t_clean}", format="%m/%d/%y %I:%M %p")
            dt_utc = dt_loc.tz_localize("America/Los_Angeles", ambiguous="infer").tz_convert("UTC")
        except Exception:
            continue

        def _f(idx: int) -> float:
            s = p[idx].strip()
            return np.nan if s in ("---", "") else float(s)

        temp_f = _f(2)
        rh = _f(5)
        dew_f = _f(6)
        wspd_mph = _f(7)
        wdir_txt = p[8].strip()
        gust_mph = _f(10)
        bar_in = _f(15)
        rain_in = _f(16)

        # Mask the single Nov 26 13:30 PST (21:30 UTC) 1,590 ft elevation-test blip
        if (
            pd.Timestamp("2026-11-26T21:15:00+00:00") <= dt_utc <= pd.Timestamp("2026-11-26T21:35:00+00:00")
            and pd.notna(bar_in)
            and bar_in < 30.45
        ):
            bar_in = np.nan

        temp_c = round((temp_f - 32.0) * 5.0 / 9.0, 2) if pd.notna(temp_f) else np.nan
        dew_c = round((dew_f - 32.0) * 5.0 / 9.0, 2) if pd.notna(dew_f) else np.nan
        wet_c = stull_wetbulb_c(temp_c, rh) if (pd.notna(temp_c) and pd.notna(rh)) else np.nan
        wspd_ms = round(wspd_mph * 0.44704, 2) if pd.notna(wspd_mph) else 0.0
        gust_ms = round(gust_mph * 0.44704, 2) if pd.notna(gust_mph) else wspd_ms
        mslp_hpa = round(bar_in * 33.86389, 2) if pd.notna(bar_in) else np.nan
        rain_mm = round(max(0.0, rain_in * 25.4), 3) if pd.notna(rain_in) else 0.0
        wdir_deg = COMPASS_TO_DEG.get(wdir_txt, np.nan)

        rows.append({
            "dt_utc": dt_utc,
            "hr_utc": dt_utc.floor("h"),
            "temp_c": temp_c,
            "dewpoint_c": dew_c,
            "wetbulb_c": wet_c,
            "rh_pct": rh,
            "wind_speed_ms": wspd_ms,
            "wind_gust_ms": max(gust_ms, wspd_ms),
            "wind_dir_deg": wdir_deg,
            "mslp_hpa": mslp_hpa,
            "precip_1hr_mm": rain_mm,
        })

    if not rows:
        return pd.DataFrame()

    raw = pd.DataFrame(rows).sort_values("dt_utc").drop_duplicates("dt_utc", keep="last")
    hourly = raw.groupby("hr_utc", as_index=False).agg(
        n_pkts=("dt_utc", "count"),
        temp_c=("temp_c", "mean"),
        dewpoint_c=("dewpoint_c", "mean"),
        wetbulb_c=("wetbulb_c", "mean"),
        rh_pct=("rh_pct", "mean"),
        wind_speed_ms=("wind_speed_ms", "mean"),
        wind_gust_ms=("wind_gust_ms", "max"),
        wind_dir_deg=("wind_dir_deg", "last"),
        mslp_hpa=("mslp_hpa", "mean"),
        precip_1hr_mm=("precip_1hr_mm", "sum"),
    )
    t0 = pd.Timestamp(start_utc)
    t1 = pd.Timestamp(end_utc_inclusive)
    hourly = hourly[(hourly["hr_utc"] >= t0) & (hourly["hr_utc"] <= t1) & (hourly["n_pkts"] == 4)].copy()
    hourly["valid_time_utc"] = hourly["hr_utc"].map(lambda x: x.isoformat())
    for c in ("temp_c", "dewpoint_c", "wetbulb_c", "wind_speed_ms", "wind_gust_ms", "mslp_hpa"):
        hourly[c] = hourly[c].round(2)
    hourly["rh_pct"] = hourly["rh_pct"].round(1)
    hourly["precip_1hr_mm"] = hourly["precip_1hr_mm"].round(3)
    hourly["wind_gust_ms"] = np.maximum(hourly["wind_gust_ms"], hourly["wind_speed_ms"]).round(2)
    return hourly.reset_index(drop=True)


def _get_state(conn: sqlite3.Connection, key: str) -> Optional[str]:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingest_state (
            key TEXT PRIMARY KEY,
            val_text TEXT,
            val_num REAL,
            updated_utc TEXT
        )
        """
    )
    row = conn.execute("SELECT val_text FROM ingest_state WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _set_state(conn: sqlite3.Connection, key: str, val_text: str, val_num: Optional[float] = None) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, ?, ?)",
        (key, val_text, val_num, now_iso),
    )


def _recompute_pressure_trends(conn: sqlite3.Connection) -> int:
    baro = pd.read_sql_query(
        "SELECT valid_time_utc, mslp_hpa FROM local_observations WHERE mslp_hpa IS NOT NULL ORDER BY valid_time_utc ASC",
        conn,
    )
    if baro.empty:
        return 0
    baro["dt"] = pd.to_datetime(baro["valid_time_utc"], utc=True)
    b_map = baro.set_index("dt")["mslp_hpa"].to_dict()
    updates: List[Tuple[Optional[float], str]] = []
    for r in baro.itertuples(index=False):
        prev = b_map.get(r.dt - pd.Timedelta(hours=3))
        if prev is not None and pd.notna(prev):
            updates.append((round(float(r.mslp_hpa) - float(prev), 2), r.valid_time_utc))
        else:
            updates.append((0.0, r.valid_time_utc))
    conn.executemany(
        "UPDATE local_observations SET pressure_trend_3hr_hpa = ? WHERE valid_time_utc = ?",
        updates,
    )
    return len(updates)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bundle 5 archive recovery & AN28 homogenization CLI")
    ap.add_argument("--db", default=DB_DEFAULT, help="Path to tassajara_weather.db")
    ap.add_argument("--logger-file", default=LOGGER_DEFAULT, help="Path to Nov 26–Dec 1 partial logger backup")
    ap.add_argument("--skip-logger-backfill", action="store_true", help="Skip Step 4 logger backfill")
    ap.add_argument(
        "--baro-cutoff-utc",
        default=None,
        help="Exact top-of-hour UTC ISO timestamp when console was permanently set to 1,529 ft (e.g. 2026-12-05T18:00:00+00:00)",
    )
    ap.add_argument(
        "--cups-changed",
        action="store_true",
        help="Record wind_cup_small -> wind_cup_large transition at --wind-cup-cutoff-utc (or --baro-cutoff-utc)",
    )
    ap.add_argument("--wind-cup-cutoff-utc", default=None, help="Optional separate UTC cutoff for wind cup change")
    ap.add_argument("--force-baro", action="store_true", help="Override median-MSLP double-homogenization sanity guard")
    ap.add_argument("--dry-run", action="store_true", help="Inspect planned changes without writing (default)")
    ap.add_argument("--apply", action="store_true", help="Apply migration to SQLite with timestamped safety backup")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        sys.exit(f"ERROR: Database not found: {db_path}")

    do_apply = bool(args.apply) and not bool(args.dry_run)
    baro_cutoff_iso: Optional[str] = None
    if args.baro_cutoff_utc:
        baro_cutoff_iso = pd.to_datetime(args.baro_cutoff_utc, utc=True).floor("h").isoformat()

    cup_cutoff_iso: Optional[str] = None
    if args.wind_cup_cutoff_utc:
        cup_cutoff_iso = pd.to_datetime(args.wind_cup_cutoff_utc, utc=True).floor("h").isoformat()
    elif args.cups_changed and baro_cutoff_iso:
        cup_cutoff_iso = baro_cutoff_iso

    # Inspect current DB state (read-only phase)
    conn_ro = sqlite3.connect(str(db_path), timeout=30)
    try:
        wind_done = _get_state(conn_ro, "migration_wind_dir_scaled_utc")
        w_stats = conn_ro.execute(
            """
            SELECT COUNT(*), MAX(wind_dir_deg)
            FROM local_observations
            WHERE source = 'WL_HISTORIC'
              AND valid_time_utc < '2026-11-27T00:00:00+00:00'
              AND wind_dir_deg IS NOT NULL
            """
        ).fetchone()
        w_cnt, w_max = int(w_stats[0] or 0), w_stats[1]
        needs_wind_scale = (wind_done is None) and (w_cnt > 0) and (w_max is not None and float(w_max) <= 15.0)

        meta_tables = {r[0] for r in conn_ro.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        meta_elev_col = None
        meta_cur_elev = None
        if "stations_metadata" in meta_tables:
            mcols = {r[1] for r in conn_ro.execute("PRAGMA table_info(stations_metadata)").fetchall()}
            for cand in ("elevation_m", "elev_m"):
                if cand in mcols:
                    meta_elev_col = cand
                    row = conn_ro.execute(
                        f"SELECT {cand} FROM stations_metadata WHERE station_id = 'TASS_VP2'"
                    ).fetchone()
                    meta_cur_elev = row[0] if row else None
                    break

        logger_df = pd.DataFrame()
        logger_path = Path(args.logger_file)
        if not args.skip_logger_backfill and logger_path.exists():
            logger_df = parse_partial_logger_hourly(logger_path)

        prev_an28_utc = _get_state(conn_ro, "migration_an28_last_utc")
        an28_candidates = 0
        an28_med_before = None
        if baro_cutoff_iso:
            lo_bound = prev_an28_utc or "1970-01-01T00:00:00+00:00"
            if baro_cutoff_iso > lo_bound:
                bdf = pd.read_sql_query(
                    """
                    SELECT mslp_hpa FROM local_observations
                    WHERE mslp_hpa IS NOT NULL
                      AND valid_time_utc >= ?
                      AND valid_time_utc < ?
                    """,
                    conn_ro,
                    params=(lo_bound, baro_cutoff_iso),
                )
                an28_candidates = len(bdf)
                if an28_candidates > 0:
                    an28_med_before = float(bdf["mslp_hpa"].median())
    finally:
        conn_ro.close()

    print("=== BUNDLE 5 MIGRATION PLAN ===")
    print(f"Database         : {db_path}")
    print(f"Mode             : {'APPLY' if do_apply else 'DRY-RUN (no writes)'}")
    print(f"1) Wind Dir x22.5: {'WILL SCALE ' + str(w_cnt) + ' WL_HISTORIC rows (max=' + str(w_max) + ')' if needs_wind_scale else 'SKIP (already scaled; max=' + str(w_max) + ')'}")
    print(f"2) stations_meta : {f'TASS_VP2.{meta_elev_col} {meta_cur_elev} -> {NEW_ELEV_M}' if meta_elev_col else 'SKIP (no stations_metadata elevation col)'}")
    print(f"3) sensor_epochs : Create/upsert dead-anemometer, wind-cup & barometer epoch rows")
    if not logger_df.empty:
        print(
            f"4) Logger Backfill: {len(logger_df)} complete hours "
            f"({logger_df['valid_time_utc'].iloc[0]} -> {logger_df['valid_time_utc'].iloc[-1]}, "
            f"rain={logger_df['precip_1hr_mm'].sum():.3f} mm / {logger_df['precip_1hr_mm'].sum()/25.4:.3f} in)"
        )
    else:
        print(f"4) Logger Backfill: SKIP ({'disabled' if args.skip_logger_backfill else str(logger_path) + ' not found'})")

    if baro_cutoff_iso:
        print(
            f"5) AN28 Baro Fix : {an28_candidates:,} rows in [{prev_an28_utc or 'START'}, {baro_cutoff_iso}) "
            f"(median before={an28_med_before:.2f} hPa)" if an28_med_before is not None else
            f"5) AN28 Baro Fix : 0 new rows before {baro_cutoff_iso} (prev_applied={prev_an28_utc})"
        )
    else:
        print("5) AN28 Baro Fix : SKIP (--baro-cutoff-utc not supplied; run after console elevation change)")

    if not do_apply:
        print("\n[DRY-RUN COMPLETE] Re-run with --apply (and --baro-cutoff-utc <UTC> post-console flip) to execute.")
        return

    # Guard against accidental double-homogenization
    if baro_cutoff_iso and an28_candidates > 0 and an28_med_before is not None and an28_med_before < 1022.0 and not args.force_baro:
        sys.exit(
            f"ABORTING: Median MSLP in target window is {an28_med_before:.2f} hPa (< 1022.0 hPa), "
            "which looks already homogenized. Pass --force-baro only if you are certain."
        )

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bak_path = Path(f"{db_path}.bak_{ts_tag}")
    shutil.copy2(db_path, bak_path)
    print(f"\nCreated safety backup: {bak_path}")

    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        # Step 1: WL_HISTORIC wind_dir_deg 0..15 -> 0..337.5 deg
        if needs_wind_scale:
            cur = conn.execute(
                """
                UPDATE local_observations
                SET wind_dir_deg = ROUND(wind_dir_deg * 22.5, 1)
                WHERE source = 'WL_HISTORIC'
                  AND valid_time_utc < '2026-11-27T00:00:00+00:00'
                  AND wind_dir_deg IS NOT NULL
                  AND wind_dir_deg <= 15.0
                """
            )
            _set_state(conn, "migration_wind_dir_scaled_utc", datetime.now(timezone.utc).isoformat(), float(cur.rowcount))
            print(f"[1/5] Scaled {cur.rowcount:,} WL_HISTORIC wind_dir_deg rows by 22.5 deg.")
        else:
            print("[1/5] Wind direction scaling skipped (already applied).")

        # Step 2: stations_metadata elevation 485.0 -> 466.0 m
        if meta_elev_col:
            conn.execute(
                f"UPDATE stations_metadata SET {meta_elev_col} = ? WHERE station_id = 'TASS_VP2'",
                (NEW_ELEV_M,),
            )
            print(f"[2/5] Updated stations_metadata TASS_VP2.{meta_elev_col} -> {NEW_ELEV_M} m.")

        # Step 3: sensor_epochs provenance table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sensor_epochs (
                epoch_id TEXT PRIMARY KEY,
                station_id TEXT NOT NULL,
                sensor_name TEXT NOT NULL,
                start_utc TEXT NOT NULL,
                end_utc TEXT,
                setting_value TEXT NOT NULL,
                qc_status TEXT NOT NULL,
                notes TEXT
            )
            """
        )
        epoch_rows = [
            (
                "tass_anemometer_dead_2025",
                "TASS_VP2",
                "anemometer",
                "2025-06-21T00:00:00+00:00",
                "2026-03-21T20:59:59+00:00",
                "FAILED_ZERO",
                "SUSPECT_DEAD_SENSOR",
                "6,567 consecutive 0.0 m/s hours prior to March 2026 repair; exclude from wind MOS training.",
            ),
            (
                "tass_wind_cups_small_2026",
                "TASS_VP2",
                "anemometer_cups",
                "2026-03-21T21:00:00+00:00",
                cup_cutoff_iso,
                "SMALL",
                "ACTIVE_CHECK_HARDWARE",
                "Console Screen 11 set to SMALL; verify physical cups (7905L vs 7905S) before rescaling.",
            ),
            (
                "tass_baro_elev_1962ft",
                "TASS_VP2",
                "barometer",
                "2025-06-21T00:00:00+00:00",
                baro_cutoff_iso,
                "1962_FT",
                "HOMOGENIZED_TO_1529FT" if baro_cutoff_iso else "HIGH_BIAS_PLUS_16HPA",
                "Console elevation set to 1,962 ft (+15.0 to +16.6 hPa high bias vs true 1,529 ft Stone Office).",
            ),
        ]
        if baro_cutoff_iso:
            epoch_rows.append((
                "tass_baro_elev_1529ft",
                "TASS_VP2",
                "barometer",
                baro_cutoff_iso,
                None,
                "1529_FT",
                "CALIBRATED",
                "Permanent console elevation correction to 1,529 ft (466.0 m MSL).",
            ))
        if cup_cutoff_iso:
            epoch_rows.append((
                "tass_wind_cups_large_2026",
                "TASS_VP2",
                "anemometer_cups",
                cup_cutoff_iso,
                None,
                "LARGE",
                "CALIBRATED",
                "Console Screen 11 updated to standard LARGE cups (7905L).",
            ))
        conn.executemany(
            """
            INSERT OR REPLACE INTO sensor_epochs (
                epoch_id, station_id, sensor_name, start_utc, end_utc,
                setting_value, qc_status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            epoch_rows,
        )
        print(f"[3/5] Upserted {len(epoch_rows)} provenance rows into sensor_epochs.")

        # Step 4: Backfill Nov 27 - Dec 1 complete hours from partial logger backup
        if not logger_df.empty:
            up_rows = [
                (
                    r.valid_time_utc, "TASS_VP2",
                    None if pd.isna(r.temp_c) else float(r.temp_c),
                    None if pd.isna(r.dewpoint_c) else float(r.dewpoint_c),
                    None if pd.isna(r.wetbulb_c) else float(r.wetbulb_c),
                    None if pd.isna(r.rh_pct) else float(r.rh_pct),
                    float(r.wind_speed_ms), float(r.wind_gust_ms),
                    None if pd.isna(r.wind_dir_deg) else float(r.wind_dir_deg),
                    None if pd.isna(r.mslp_hpa) else float(r.mslp_hpa),
                    0.0,
                    float(r.precip_1hr_mm),
                    None, None, "OK", "WL_HISTORIC",
                )
                for r in logger_df.itertuples(index=False)
                if pd.notna(r.temp_c)
            ]
            conn.executemany(
                """
                INSERT INTO local_observations (
                    valid_time_utc, station_id, temp_c, dewpoint_c, wetbulb_c,
                    rh_pct, wind_speed_ms, wind_gust_ms, wind_dir_deg,
                    mslp_hpa, pressure_trend_3hr_hpa, precip_1hr_mm,
                    solar_rad_wm2, uv_index, qc_flag, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(valid_time_utc) DO UPDATE SET
                    temp_c = excluded.temp_c,
                    dewpoint_c = excluded.dewpoint_c,
                    wetbulb_c = COALESCE(excluded.wetbulb_c, local_observations.wetbulb_c),
                    rh_pct = excluded.rh_pct,
                    wind_speed_ms = excluded.wind_speed_ms,
                    wind_gust_ms = excluded.wind_gust_ms,
                    wind_dir_deg = COALESCE(excluded.wind_dir_deg, local_observations.wind_dir_deg),
                    mslp_hpa = COALESCE(excluded.mslp_hpa, local_observations.mslp_hpa),
                    precip_1hr_mm = excluded.precip_1hr_mm,
                    qc_flag = 'OK',
                    source = 'WL_HISTORIC'
                """,
                up_rows,
            )
            print(f"[4/5] Backfilled {len(up_rows)} complete WL_HISTORIC hours from {logger_path.name}.")
        else:
            print("[4/5] Logger backfill skipped.")

        # Step 5: Parameterized Davis AN28 mslp_hpa homogenization (< baro_cutoff_iso)
        if baro_cutoff_iso:
            lo_bound = prev_an28_utc or "1970-01-01T00:00:00+00:00"
            if baro_cutoff_iso > lo_bound:
                all_baro = pd.read_sql_query(
                    """
                    SELECT valid_time_utc, temp_c, dewpoint_c, rh_pct, mslp_hpa
                    FROM local_observations
                    WHERE mslp_hpa IS NOT NULL
                    ORDER BY valid_time_utc ASC
                    """,
                    conn,
                )
                all_baro["t12_c"] = (
                    pd.to_numeric(all_baro["temp_c"], errors="coerce")
                    .rolling(12, min_periods=1)
                    .mean()
                    .fillna(12.0)
                )
                dew_s = pd.to_numeric(all_baro["dewpoint_c"], errors="coerce")
                rh_s = pd.to_numeric(all_baro["rh_pct"], errors="coerce").fillna(60.0)
                t_s = pd.to_numeric(all_baro["temp_c"], errors="coerce").fillna(12.0)
                all_baro["dew_fill_c"] = dew_s.fillna(t_s - ((100.0 - rh_s) / 5.0))

                mask = (all_baro["valid_time_utc"] >= lo_bound) & (all_baro["valid_time_utc"] < baro_cutoff_iso)
                sub = all_baro.loc[mask]
                baro_updates = [
                    (an28_homogenize_mslp(r.mslp_hpa, r.t12_c, r.dew_fill_c), r.valid_time_utc)
                    for r in sub.itertuples(index=False)
                ]
                if baro_updates:
                    conn.executemany(
                        "UPDATE local_observations SET mslp_hpa = ? WHERE valid_time_utc = ?",
                        baro_updates,
                    )
                    _set_state(conn, "migration_an28_last_utc", baro_cutoff_iso, float(len(baro_updates)))
                    new_med = float(np.median([x[0] for x in baro_updates]))
                    print(
                        f"[5/5] AN28 homogenized {len(baro_updates):,} mslp_hpa rows "
                        f"(median {an28_med_before:.2f} -> {new_med:.2f} hPa)."
                    )
                else:
                    print("[5/5] No unhomogenized rows found before cutoff.")
            else:
                print(f"[5/5] Skipped: cutoff {baro_cutoff_iso} <= already homogenized {prev_an28_utc}.")
        else:
            print("[5/5] AN28 homogenization deferred (--baro-cutoff-utc not supplied).")

        n_trends = _recompute_pressure_trends(conn)
        conn.commit()
        print(f"Recomputed 3-hour pressure trends for {n_trends:,} rows.")
    finally:
        conn.close()

    # Clean WAL flush + journal_mode=DELETE (Bundle 4B pattern)
    c2 = sqlite3.connect(str(db_path), isolation_level=None, timeout=30)
    try:
        c2.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchall()
        c2.execute("PRAGMA journal_mode=DELETE;").fetchall()
    finally:
        c2.close()
    print("Migration complete and SQLite flushed cleanly to DELETE journal mode.")


if __name__ == "__main__":
    main()
