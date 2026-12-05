#!/usr/bin/env python3
"""
Download, cache, verify, and apply piecewise clock-corrected Vantage Pro2 (lsid=117493)
historical records to tassajara_weather.db.

Default mode is --dry-run (modifies nothing).
"""
import argparse
import os
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from ingest_weather import (
    extract_archive_rain_mm,
    extract_record_wind,
    f_to_c,
    first_not_none,
    inhg_to_hpa,
)

DB_PATH = "tassajara_weather.db"
CACHE_PATH = "/tmp/tassajara_vp2_raw_15m.csv"
STATION_ID = 36966
VP2_LSID = 117493
TZ_LOCAL = ZoneInfo("America/Los_Angeles")

# Initial piecewise clock shifts (added to raw VP2 ts -> true UTC).
# Verify with --dry-run before running --apply.
CLOCK_SHIFTS = [
    # (start_utc_iso, end_utc_iso_exclusive, shift_hours, label)
    ("2025-06-20T00:00:00+00:00", "2025-07-12T10:15:00+00:00", 12, "R0_2025_ampm_12h"),
    ("2025-07-12T10:15:00+00:00", "2026-01-21T00:00:00+00:00", 0, "R1_2025_clean"),
    ("2026-01-21T00:00:00+00:00", "2026-03-27T06:05:00+00:00", 2, "R2_winter_2026"),
    ("2026-03-27T06:05:00+00:00", "2026-06-20T14:15:00+00:00", 7, "R3_spring_7h"),
    ("2026-06-20T14:15:00+00:00", "2026-09-04T00:00:00+00:00", 0, "R4_summer_clean"),
    ("2026-09-04T00:00:00+00:00", "2026-11-26T18:30:00+00:00", 2, "R5_autumn_2026"),
    ("2026-11-26T18:30:00+00:00", "2027-01-01T00:00:00+00:00", 0, "R6_post_fix"),
]


def fetch_or_load_raw_vp2(force_refresh: bool = False) -> pd.DataFrame:
    if os.path.exists(CACHE_PATH) and not force_refresh:
        df = pd.read_csv(CACHE_PATH)
        print(f"Loaded cached VP2 archive: {len(df):,} 15-min records from {CACHE_PATH}")
        return df

    key = os.environ["WL_API_KEY"]
    secret = os.environ["WL_API_SECRET"]
    days = pd.date_range("2025-06-20", "2026-11-26", freq="D", tz="UTC")
    rows = []
    sess = requests.Session()
    sess.headers.update({"X-Api-Secret": secret})

    print(f"Fetching {len(days)} days of raw VP2 (lsid={VP2_LSID}) from WeatherLink /v2/historic/{STATION_ID}...")
    for idx, day in enumerate(days, 1):
        t0 = int(day.timestamp())
        payload = {}
        for attempt in range(3):
            try:
                r = sess.get(
                    f"https://api.weatherlink.com/v2/historic/{STATION_ID}",
                    params={"api-key": key, "start-timestamp": t0, "end-timestamp": t0 + 86400},
                    timeout=20,
                )
                if r.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if not r.ok:
                    time.sleep(0.5)
                    continue
                payload = r.json()
                break
            except Exception:
                time.sleep(1.0)

        for s in payload.get("sensors", []):
            if s.get("lsid") != VP2_LSID and int(s.get("sensor_type") or 0) != 23:
                continue
            dst = int(s.get("data_structure_type") or 0)
            for rec in s.get("data", []):
                ts = rec.get("ts")
                if not ts:
                    continue
                t_f = first_not_none(rec.get("temp_out"), rec.get("temp_out_last"), rec.get("temp_out_avg"), rec.get("temp_last"))
                dew_f = first_not_none(rec.get("dew_point_out"), rec.get("dew_point_last"), rec.get("dew_point_avg"))
                wet_f = first_not_none(rec.get("wet_bulb_out"), rec.get("wet_bulb_last"), rec.get("wet_bulb_avg"))
                rh = first_not_none(rec.get("hum_out"), rec.get("hum_out_last"), rec.get("hum_last"))
                bar_inhg = first_not_none(
                    rec.get("bar_sea_level"), rec.get("bar_sea_level_last"),
                    rec.get("bar_final"), rec.get("bar"), rec.get("bar_absolute"),
                )
                spd_ms, gst_ms, wdir = extract_record_wind(rec, dst=dst)
                rain_mm = extract_archive_rain_mm(rec)
                rows.append({
                    "ts": int(ts),
                    "temp_f": float(t_f) if t_f is not None else np.nan,
                    "dew_f": float(dew_f) if dew_f is not None else np.nan,
                    "wet_f": float(wet_f) if wet_f is not None else np.nan,
                    "rh_pct": float(rh) if rh is not None else np.nan,
                    "bar_inhg": float(bar_inhg) if bar_inhg is not None else np.nan,
                    "wind_ms": float(spd_ms) if spd_ms is not None else np.nan,
                    "gust_ms": float(gst_ms) if gst_ms is not None else np.nan,
                    "wind_dir": float(wdir) if wdir is not None else np.nan,
                    "rain_mm": float(rain_mm or 0.0),
                    "solar_rad": float(rec["solar_rad_avg"]) if rec.get("solar_rad_avg") is not None else np.nan,
                    "uv_index": float(rec["uv_index_avg"]) if rec.get("uv_index_avg") is not None else np.nan,
                })
        if idx % 50 == 0 or idx == len(days):
            print(f"  Progress: {idx}/{len(days)} days ({len(rows):,} raw records)")
        time.sleep(0.11)

    df = pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_csv(CACHE_PATH, index=False)
    print(f"Saved {len(df):,} unique 15-min VP2 records to {CACHE_PATH}")
    return df


def apply_shifts_and_aggregate(raw: pd.DataFrame, baro_cutoff_utc: str = None) -> pd.DataFrame:
    df = raw.copy()
    df["dt_raw"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    # Guard cached CSVs pulled prior to Bundle 1 (legacy 0..15 compass codes)
    if "wind_dir" in df.columns and df["wind_dir"].notna().any() and float(df["wind_dir"].max()) <= 15.0:
        df["wind_dir"] = (df["wind_dir"] * 22.5).round(1)

    # Mask the single Nov 26 13:30 PST (21:30 UTC) elevation-test barometer blip (30.27 inHg)
    blip_mask = (
        (df["dt_raw"] >= pd.Timestamp("2026-11-26T21:15:00+00:00"))
        & (df["dt_raw"] <= pd.Timestamp("2026-11-26T21:35:00+00:00"))
        & (df["bar_inhg"] < 30.45)
    )
    if blip_mask.any():
        print(f"Masked {blip_mask.sum()} Nov 26 elevation-test barometer reading(s).")
        df.loc[blip_mask, "bar_inhg"] = np.nan

    shift_h = pd.Series(0, index=df.index, dtype=int)
    for start_iso, end_iso, sh, _ in CLOCK_SHIFTS:
        m = (df["dt_raw"] >= pd.Timestamp(start_iso)) & (df["dt_raw"] < pd.Timestamp(end_iso))
        shift_h.loc[m] = sh

    df["dt_corr"] = df["dt_raw"] + pd.to_timedelta(shift_h, unit="h")
    df["hr_utc"] = df["dt_corr"].dt.floor("h")

    df["temp_c"] = df["temp_f"].map(lambda x: f_to_c(x) if pd.notna(x) else np.nan)
    df["dewpoint_c"] = df["dew_f"].map(lambda x: f_to_c(x) if pd.notna(x) else np.nan)
    df["wetbulb_c"] = df["wet_f"].map(lambda x: f_to_c(x) if pd.notna(x) else np.nan)
    df["mslp_hpa"] = df["bar_inhg"].map(lambda x: inhg_to_hpa(x) if pd.notna(x) else np.nan)

    df = df.sort_values("ts").drop_duplicates("dt_corr", keep="last")

    hourly = df.groupby("hr_utc", as_index=False).agg(
        temp_c=("temp_c", "mean"),
        dewpoint_c=("dewpoint_c", "mean"),
        wetbulb_c=("wetbulb_c", "mean"),
        rh_pct=("rh_pct", "mean"),
        wind_speed_ms=("wind_ms", "mean"),
        wind_gust_ms=("gust_ms", "max"),
        wind_dir_deg=("wind_dir", "last"),
        mslp_hpa=("mslp_hpa", "mean"),
        precip_1hr_mm=("rain_mm", "sum"),
        solar_rad_wm2=("solar_rad", "mean"),
        uv_index=("uv_index", "mean"),
    )
    hourly["wind_speed_ms"] = hourly["wind_speed_ms"].fillna(0.0).round(2)
    hourly["wind_gust_ms"] = np.maximum(hourly["wind_gust_ms"].fillna(0.0), hourly["wind_speed_ms"]).round(2)
    hourly["precip_1hr_mm"] = hourly["precip_1hr_mm"].fillna(0.0).round(3)
    for c in ("temp_c", "dewpoint_c", "wetbulb_c", "mslp_hpa"):
        hourly[c] = hourly[c].round(2)
    hourly["rh_pct"] = hourly["rh_pct"].round(1)
    hourly["valid_time_utc"] = hourly["hr_utc"].map(lambda x: x.isoformat())
    if baro_cutoff_utc:
        from migrate_archive_202612 import an28_homogenize_mslp
        cutoff_iso = pd.to_datetime(baro_cutoff_utc, utc=True).floor("h").isoformat()
        t12 = hourly["temp_c"].rolling(12, min_periods=1).mean().fillna(12.0)
        dew = hourly["dewpoint_c"].fillna(hourly["temp_c"] - ((100.0 - hourly["rh_pct"].fillna(60.0)) / 5.0)).fillna(5.0)
        m_baro = (hourly["valid_time_utc"] < cutoff_iso) & hourly["mslp_hpa"].notna()
        hourly.loc[m_baro, "mslp_hpa"] = [
            an28_homogenize_mslp(p, t, d)
            for p, t, d in zip(hourly.loc[m_baro, "mslp_hpa"], t12.loc[m_baro], dew.loc[m_baro])
        ]
    return hourly


def run_verification(raw: pd.DataFrame, hourly: pd.DataFrame) -> None:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        nwp = pd.read_sql_query(
            "SELECT valid_time_utc, nws_temp_c * 1.8 + 32.0 AS nwp_f FROM vw_mos_training_dataset WHERE nws_temp_c IS NOT NULL",
            conn,
        )
        live_nov = pd.read_sql_query(
            """
            SELECT valid_time_utc, temp_c * 1.8 + 32.0 AS live_f
            FROM local_observations
            WHERE source = 'WL_LIVE' AND valid_time_utc >= '2026-11-05T00:00:00+00:00'
              AND temp_c IS NOT NULL
            """,
            conn,
        )

    nwp["hr"] = pd.to_datetime(nwp["valid_time_utc"], utc=True).dt.floor("h")
    nwp_g = nwp.drop_duplicates("hr").set_index("hr")["nwp_f"].asfreq("1h")

    raw_hr = raw.assign(hr=pd.to_datetime(raw["ts"], unit="s", utc=True).dt.floor("h")).groupby("hr")["temp_f"].mean().asfreq("1h")
    cor_hr = hourly.set_index("hr_utc")["temp_c"].mul(1.8).add(32.0).asfreq("1h")

    print("\n=== 1. REGIME VERIFICATION (RAW vs CORRECTED VP2 AGAINST INDEPENDENT NWP) ===")
    print("Regime           | Shift |  Hrs | Raw BestLag (r)  | Corr BestLag (r) | Corr r(0h)")
    print("-" * 82)
    for start_iso, end_iso, sh, label in CLOCK_SHIFTS:
        s_ts, e_ts = pd.Timestamp(start_iso), pd.Timestamp(end_iso)
        r_sub = raw_hr[(raw_hr.index >= s_ts) & (raw_hr.index < e_ts)]
        c_sub = cor_hr[(cor_hr.index >= s_ts) & (cor_hr.index < e_ts)]
        if c_sub.notna().sum() < 24:
            continue
        cr = {l: r_sub.corr(nwp_g.shift(-l)) for l in range(-12, 13)}
        cc = {l: c_sub.corr(nwp_g.shift(-l)) for l in range(-6, 7)}
        br = max(cr, key=lambda k: cr[k] if pd.notna(cr[k]) else -9)
        bc = max(cc, key=lambda k: cc[k] if pd.notna(cc[k]) else -9)
        print(
            f"{label:16s} | {sh:+4d}h | {c_sub.notna().sum():4d} |"
            f" {br:+3d}h ({cr[br]:.3f})       |"
            f" {bc:+3d}h ({cc[bc]:.3f})       | {cc[0]:.3f}"
        )

    print("\n=== 2. WEEKLY CHECK OF RAW VP2 OFFSET (AUG 24 - NOV 26, PINPOINTS +1h/+2h/+3h) ===")
    live_nov["hr"] = pd.to_datetime(live_nov["valid_time_utc"], utc=True).dt.floor("h")
    l_g = live_nov.groupby("hr")["live_f"].mean()
    print("Week (UTC)  | NWP BestLag | r(0h) | r(+1h) | r(+2h) | r(+3h) | vs Nov WL_LIVE BestShift (MAE)")
    print("-" * 92)
    for w_start in pd.date_range("2026-08-24", "2026-11-23", freq="7D", tz="UTC"):
        w_end = w_start + pd.Timedelta(days=7)
        sub = raw_hr[(raw_hr.index >= w_start) & (raw_hr.index < w_end)]
        if sub.notna().sum() < 24:
            continue
        cn = {l: sub.corr(nwp_g.shift(-l)) for l in range(-1, 5)}
        bn = max(cn, key=lambda k: cn[k] if pd.notna(cn[k]) else -9)
        live_txt = "--"
        l_sub = l_g[(l_g.index >= w_start) & (l_g.index < w_end)]
        if len(l_sub) >= 12:
            maes = {}
            for sh in range(0, 5):
                j = pd.concat([l_sub.rename("l"), sub.set_axis(sub.index + pd.Timedelta(hours=sh)).rename("h")], axis=1, sort=False).dropna()
                if len(j) >= 10:
                    maes[sh] = (j["l"] - j["h"]).abs().mean()
            if maes:
                bl = min(maes, key=maes.get)
                live_txt = f"{bl:+d}h (MAE {maes[bl]:.2f} °F)"
        print(
            f"{w_start:%Y-%m-%d}  | {bn:+10d}h |"
            f" {cn[0]:5.3f} | {cn[1]:6.3f} | {cn[2]:6.3f} | {cn[3]:6.3f} | {live_txt}"
        )


def apply_to_sqlite(hourly: pd.DataFrame, mode: str) -> None:
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bak_path = f"{DB_PATH}.bak_{ts_tag}"
    shutil.copy2(DB_PATH, bak_path)
    print(f"\nCreated safety backup: {bak_path}")

    cutoff_keep_live = "2026-11-26T23:00:00+00:00"
    if mode == "full":
        delete_start = "2000-01-01T00:00:00+00:00"
        insert_df = hourly[hourly["valid_time_utc"] < cutoff_keep_live].copy()
    else:
        delete_start = "2026-08-15T00:00:00+00:00"
        insert_df = hourly[
            (hourly["valid_time_utc"] >= delete_start)
            & (hourly["valid_time_utc"] < cutoff_keep_live)
        ].copy()

    rows = [
        (
            r.valid_time_utc, "TASS_VP2",
            None if pd.isna(r.temp_c) else float(r.temp_c),
            None if pd.isna(r.dewpoint_c) else float(r.dewpoint_c),
            None if pd.isna(r.wetbulb_c) else float(r.wetbulb_c),
            None if pd.isna(r.rh_pct) else float(r.rh_pct),
            float(r.wind_speed_ms), float(r.wind_gust_ms),
            None if pd.isna(r.wind_dir_deg) else float(r.wind_dir_deg),
            None if pd.isna(r.mslp_hpa) else float(r.mslp_hpa),
            None,
            float(r.precip_1hr_mm),
            None if pd.isna(r.solar_rad_wm2) else float(r.solar_rad_wm2),
            None if pd.isna(r.uv_index) else float(r.uv_index),
            "OK", "WL_HISTORIC",
        )
        for r in insert_df.itertuples(index=False)
        if pd.notna(r.temp_c)
    ]

    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        cur = conn.execute(
            "DELETE FROM local_observations WHERE valid_time_utc >= ? AND valid_time_utc < ?",
            (delete_start, cutoff_keep_live),
        )
        print(f"Deleted {cur.rowcount:,} old/contaminated rows ({mode} mode).")

        conn.executemany(
            """
            INSERT OR REPLACE INTO local_observations (
                valid_time_utc, station_id, temp_c, dewpoint_c, wetbulb_c,
                rh_pct, wind_speed_ms, wind_gust_ms, wind_dir_deg,
                mslp_hpa, pressure_trend_3hr_hpa, precip_1hr_mm,
                solar_rad_wm2, uv_index, qc_flag, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        print(f"Inserted {len(rows):,} clean time-aligned VP2 rows.")

        baro = pd.read_sql_query(
            "SELECT valid_time_utc, mslp_hpa FROM local_observations WHERE mslp_hpa IS NOT NULL ORDER BY valid_time_utc ASC",
            conn,
        )
        baro["dt"] = pd.to_datetime(baro["valid_time_utc"], utc=True)
        b_map = baro.set_index("dt")["mslp_hpa"].to_dict()
        updates = []
        for r in baro.itertuples(index=False):
            prev = b_map.get(r.dt - pd.Timedelta(hours=3))
            if prev is not None and pd.notna(prev):
                updates.append((round(float(r.mslp_hpa) - float(prev), 2), r.valid_time_utc))
        conn.executemany(
            "UPDATE local_observations SET pressure_trend_3hr_hpa = ? WHERE valid_time_utc = ?",
            updates,
        )
        conn.commit()
        print(f"Recomputed 3-hour pressure trends for {len(updates):,} rows.")
    conn.close()

    c2 = sqlite3.connect(DB_PATH, isolation_level=None, timeout=30)
    try:
        c2.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchall()
        c2.execute("PRAGMA journal_mode=DELETE;").fetchall()
    finally:
        c2.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-cache", action="store_true", help="Re-download raw VP2 archive from WeatherLink API")
    ap.add_argument("--apply", action="store_true", help="Write changes to tassajara_weather.db (default is dry-run)")
    ap.add_argument("--mode", choices=["full", "patch"], default="full", help="full = pure 17-mo VP2; patch = Aug 15-Nov 26 only")
    ap.add_argument("--baro-cutoff-utc", default=None, help="Optional UTC ISO cutoff for Davis AN28 1962->1529 ft homogenization")
    args = ap.parse_args()

    raw = fetch_or_load_raw_vp2(force_refresh=args.refresh_cache)
    hourly = apply_shifts_and_aggregate(raw, baro_cutoff_utc=args.baro_cutoff_utc)
    run_verification(raw, hourly)

    if args.apply:
        apply_to_sqlite(hourly, args.mode)
        print("\nDone. Next: run `python3 backfill_and_train.py --skip-fetch` to retrain MOS on the clean archive.")
    else:
        print("\n[DRY-RUN COMPLETE] No changes were written to tassajara_weather.db.")


if __name__ == "__main__":
    main()
