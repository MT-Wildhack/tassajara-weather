#!/usr/bin/env python3
"""Read-only creek telemetry loader, Everyday Creek chart, Storm Watch triage board, and Scientific calibration panel."""

import html
import json
import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

LOCAL_TZ = "America/Los_Angeles"
FT_PER_M = 3.28084
STORM_P90_DAMPING = 0.35
LANDMARKS_PATH = Path("data/creek_landmarks.json")
NWS_MTR_POINT_URL = "https://forecast.weather.gov/MapClick.php?lat=36.2337&lon=-121.5501"
PLOT_BG_RGBA = "rgba(148, 163, 184, 0.08)"
GRID_RGBA = "rgba(148, 163, 184, 0.22)"

TONE_STYLES: Dict[str, Tuple[str, str, str]] = {
    "green":  ("rgba(16, 185, 129, 0.14)", "rgba(16, 185, 129, 0.50)", "#059669"),
    "amber":  ("rgba(234, 179, 8, 0.16)", "rgba(234, 179, 8, 0.55)", "#ca9a04"),
    "orange": ("rgba(249, 115, 22, 0.17)", "rgba(249, 115, 22, 0.68)", "#ea580c"),
    "red":    ("rgba(239, 68, 68, 0.19)",  "rgba(239, 68, 68, 0.75)",  "#ef4444"),
    "purple": ("rgba(168, 85, 247, 0.19)", "rgba(168, 85, 247, 0.75)", "#a855f7"),
    "blue":   ("rgba(14, 165, 233, 0.14)", "rgba(14, 165, 233, 0.50)", "#0284c7"),
    "slate":  ("rgba(148, 163, 184, 0.12)", "rgba(148, 163, 184, 0.40)", "#64748b"),
}


def _ro_conn(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)


def _oct1_wytd_start_utc(now_utc: datetime) -> str:
    loc = now_utc.astimezone(ZoneInfo(LOCAL_TZ))
    wy_year = loc.year if loc.month >= 10 else loc.year - 1
    return datetime(wy_year, 10, 1, 0, 0, 0, tzinfo=ZoneInfo(LOCAL_TZ)).astimezone(timezone.utc).isoformat()


def _baselines(cfg: Dict[str, Any]) -> Dict[str, Any]:
    b = cfg.get("storm_baselines") or {}
    return {
        "ffg_1h": float(b.get("ffg_baseline_1h_in", 1.00)),
        "ffg_3h": float(b.get("ffg_baseline_3h_in", 1.80)),
        "ffg_6h": float(b.get("ffg_baseline_6h_in", 2.50)),
        "i15_trig": float(b.get("i15_debris_trigger_in", 0.25)),
        "i60_trig": float(b.get("i60_rapid_rise_in", 0.50)),
        "chews_ft": float(b.get("chews_summit_ft", 5039.0)),
        "chews_buf_ft": float(b.get("chews_caution_buffer_ft", 811.0)),
        "slide_in": float(b.get("wytd_slide_mark_in", 10.0)),
    }


def load_creek_and_ops_context(db_path: str, now_hour_utc: datetime) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "landmarks_cfg": {}, "gauge_df": pd.DataFrame(), "latest_ok": None,
        "wytd_in": 0.0, "wytd_obs_hrs": 0, "state": {},
        "nws_alerts": [], "usgs_11151870": None, "cnrfc_ffg": None,
        "debris_anomaly": {"active": False},
        "asrc1_72h_in": None, "asrc1_obs_hrs": 0, "asrc1_last_utc": None,
    }
    if LANDMARKS_PATH.exists():
        try:
            out["landmarks_cfg"] = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not Path(db_path).exists():
        return out

    cutoff_72h = (now_hour_utc - timedelta(hours=72)).isoformat()
    wytd_start = _oct1_wytd_start_utc(now_hour_utc)
    with _ro_conn(db_path) as conn:
        try:
            gdf = pd.read_sql_query(
                """
                SELECT valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                       rate_of_rise_m_hr, water_temp_c, battery_v, sensor_health, qc_flag
                FROM stream_gauge_observations
                WHERE valid_time_utc >= ?
                ORDER BY valid_time_utc ASC
                """,
                conn,
                params=(cutoff_72h,),
            )
            out["gauge_df"] = gdf
            ok_df = gdf[(gdf["qc_flag"] == "OK") & gdf["stream_stage_m"].notna()]
            if not ok_df.empty:
                out["latest_ok"] = ok_df.iloc[-1].to_dict()
        except Exception:
            pass

        try:
            w_row = conn.execute(
                """
                SELECT COALESCE(SUM(precip_1hr_mm), 0.0), COUNT(*)
                FROM local_observations
                WHERE valid_time_utc >= ?
                  AND COALESCE(source, 'WL_LIVE') != 'OPENMETEO_SYNTH'
                """,
                (wytd_start,),
            ).fetchone()
            if w_row:
                out["wytd_in"] = round(float(w_row[0] or 0.0) / 25.4, 2)
                out["wytd_obs_hrs"] = int(w_row[1] or 0)
        except Exception:
            pass

        try:
            rows = conn.execute("SELECT key, val_text, val_num, updated_utc FROM ingest_state").fetchall()
            st_map = {r[0]: {"text": r[1], "num": r[2], "updated_utc": r[3]} for r in rows}
            out["state"] = st_map
            if st_map.get("nws_mtr_alerts_json", {}).get("text"):
                out["nws_alerts"] = json.loads(st_map["nws_mtr_alerts_json"]["text"]).get("alerts", [])
            if st_map.get("usgs_11151870_json", {}).get("text"):
                out["usgs_11151870"] = json.loads(st_map["usgs_11151870_json"]["text"])
            if st_map.get("cnrfc_ffg_json", {}).get("text"):
                out["cnrfc_ffg"] = json.loads(st_map["cnrfc_ffg_json"]["text"])
            if st_map.get("creek_debris_dam_anomaly_json", {}).get("text"):
                out["debris_anomaly"] = json.loads(st_map["creek_debris_dam_anomaly_json"]["text"])
        except Exception:
            pass

        try:
            tbls = [
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                if r[0] != "local_observations"
            ]
            for tbl in tbls:
                cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()}
                st_col = next((c for c in ("station_id", "stid", "station") if c in cols), None)
                ts_col = next((c for c in ("valid_time_utc", "obs_time_utc", "timestamp_utc") if c in cols), None)
                p_col = next((c for c in ("precip_1hr_mm", "precip_1h_mm", "precip_mm") if c in cols), None)
                if not (st_col and ts_col and p_col):
                    continue
                row = conn.execute(
                    f'SELECT SUM("{p_col}"), COUNT("{p_col}"), MAX("{ts_col}") '
                    f'FROM "{tbl}" WHERE "{st_col}" = ? AND "{ts_col}" >= ?',
                    ("ASRC1", cutoff_72h),
                ).fetchone()
                if row and int(row[1] or 0) > 0:
                    out["asrc1_72h_in"] = round(float(row[0] or 0.0) / 25.4, 2)
                    out["asrc1_obs_hrs"] = int(row[1] or 0)
                    out["asrc1_last_utc"] = row[2]
                    break
        except Exception:
            pass
    return out


def _age_minutes(iso_ts: Optional[str], now_utc: datetime) -> Optional[float]:
    if not iso_ts:
        return None
    try:
        return max(0.0, (now_utc - pd.to_datetime(iso_ts, utc=True).to_pydatetime()).total_seconds() / 60.0)
    except Exception:
        return None


def _age_tone(age_min: Optional[float], pending: bool = False, green_max: float = 15.0, amber_max: float = 45.0) -> str:
    if pending:
        return "slate"
    if age_min is None or age_min > amber_max:
        return "red"
    if age_min > green_max:
        return "amber"
    return "green"


def _pill_html(label: str, tone: str, title: str = "") -> str:
    bg, border, txt = TONE_STYLES.get(tone, TONE_STYLES["slate"])
    dot = f'<span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:{txt};margin-right:6px;"></span>'
    t_attr = f' title="{title}"' if title else ""
    return (
        f'<span{t_attr} style="display:inline-flex;align-items:center;padding:4px 10px;border-radius:999px;'
        f'background:{bg};border:1px solid {border};color:{txt};font-size:0.78rem;font-weight:600;">'
        f'{dot}{label}</span>'
    )


def _badge_html(text: str, tone: str) -> str:
    bg, border, txt = TONE_STYLES.get(tone, TONE_STYLES["slate"])
    return (
        f'<div style="margin-top:6px;margin-bottom:2px;padding:4px 8px;border-radius:6px;'
        f'background:{bg};border:1px solid {border};color:{txt};font-size:0.74rem;font-weight:600;line-height:1.3;">'
        f'{text}</div>'
    )


def _bar_html(pct: float, tone: str, left_lbl: str, right_lbl: str) -> str:
    _, _, fill = TONE_STYLES.get(tone, TONE_STYLES["blue"])
    clamped = max(0.0, min(100.0, pct))
    return (
        f'<div style="margin-top:6px;margin-bottom:2px;">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.71rem;opacity:0.85;margin-bottom:3px;">'
        f'<span>{left_lbl}</span><span>{right_lbl}</span></div>'
        f'<div style="width:100%;height:6px;background:rgba(148,163,184,0.24);border-radius:4px;overflow:hidden;">'
        f'<div style="width:{clamped:.1f}%;height:100%;background:{fill};border-radius:4px;"></div></div></div>'
    )


def _sum_in(df_s: pd.DataFrame, col: str, hrs: int) -> float:
    if df_s.empty or col not in df_s.columns:
        return 0.0
    return round(float(pd.to_numeric(df_s.head(hrs)[col], errors="coerce").fillna(0.0).sum()) / 25.4, 2)


def _damped_storm_p90_in(df_s: pd.DataFrame, hrs: int) -> float:
    """Multi-hour storm-scale P90 matching hydro_risk_engine.py damping (0.35 excess weight)."""
    if df_s.empty or "mos_qpf_mm" not in df_s.columns:
        return 0.0
    sub = df_s.head(hrs)
    exp = pd.to_numeric(sub["mos_qpf_mm"], errors="coerce").fillna(0.0)
    p90 = pd.to_numeric(sub.get("mos_qpf_p90_mm", exp), errors="coerce").fillna(exp)
    damped = exp + STORM_P90_DAMPING * (p90 - exp).clip(lower=0.0)
    return round(float(damped.sum()) / 25.4, 2)


def _water_temp_metrics(gdf: pd.DataFrame, latest_ok: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extracts latest PT100 water temp, 3-hour delta (for storm-dilution / exposure checks), and battery."""
    res: Dict[str, Any] = {
        "wt_c": None, "wt_f": None, "delta_3h_c": None, "delta_3h_f": None, "battery_v": None,
    }
    if latest_ok is not None:
        if pd.notna(latest_ok.get("water_temp_c")):
            wt_c = float(latest_ok["water_temp_c"])
            res["wt_c"] = round(wt_c, 2)
            res["wt_f"] = round(wt_c * 9.0 / 5.0 + 32.0, 1)
        if pd.notna(latest_ok.get("battery_v")):
            res["battery_v"] = round(float(latest_ok["battery_v"]), 2)
    if gdf is None or gdf.empty or "water_temp_c" not in gdf.columns:
        return res
    wdf = gdf[gdf["water_temp_c"].notna()].copy()
    if wdf.empty:
        return res
    wdf["_ts"] = pd.to_datetime(wdf["valid_time_utc"], utc=True, errors="coerce")
    wdf = wdf.dropna(subset=["_ts"]).sort_values("_ts")
    if wdf.empty:
        return res
    last_row = wdf.iloc[-1]
    if res["wt_c"] is None:
        wt_c = float(last_row["water_temp_c"])
        res["wt_c"] = round(wt_c, 2)
        res["wt_f"] = round(wt_c * 9.0 / 5.0 + 32.0, 1)
    target_ts = last_row["_ts"] - pd.Timedelta(hours=3)
    win = wdf[(wdf["_ts"] >= target_ts - pd.Timedelta(minutes=90)) & (wdf["_ts"] <= target_ts + pd.Timedelta(minutes=60))]
    if not win.empty:
        ref_idx = (win["_ts"] - target_ts).abs().idxmin()
        ref_c = float(win.loc[ref_idx, "water_temp_c"])
        dc = float(last_row["water_temp_c"]) - ref_c
        res["delta_3h_c"] = round(dc, 2)
        res["delta_3h_f"] = round(dc * 9.0 / 5.0, 1)
    return res


def render_everyday_creek_section(
    creek_bundle: Optional[Dict[str, Any]],
    hydro_bundle: Optional[Dict[str, Any]],
    obs_df: pd.DataFrame,
    now_hour_utc: datetime,
) -> None:
    """View 1 (Everyday): Independent radar stage, PT100 water temp, and 72h rain/API view."""
    cb = creek_bundle or {}
    bl = _baselines(cb.get("landmarks_cfg") or {})
    latest_ok = cb.get("latest_ok")
    gdf = cb.get("gauge_df", pd.DataFrame())
    landmarks = (cb.get("landmarks_cfg") or {}).get("landmarks", [])
    s = (hydro_bundle or {}).get("summary", {})
    api_in = float(s.get("api_in", 0.0))
    runoff_pct = float(s.get("runoff_coeff_pct", 5.0))
    wytd_in = float(cb.get("wytd_in", 0.0))

    ok_rows = gdf[gdf["qc_flag"] == "OK"].copy() if (not gdf.empty and "qc_flag" in gdf.columns) else pd.DataFrame()
    stage_df = ok_rows[ok_rows["stream_stage_ft"].notna()].copy() if (not ok_rows.empty and "stream_stage_ft" in ok_rows.columns) else pd.DataFrame()
    temp_df = ok_rows[ok_rows["water_temp_c"].notna()].copy() if (not ok_rows.empty and "water_temp_c" in ok_rows.columns) else pd.DataFrame()
    has_stage, has_temp = not stage_df.empty, not temp_df.empty
    wt_info = _water_temp_metrics(temp_df, latest_ok if has_stage else None)

    t_end = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ)
    t_start = t_end - pd.Timedelta(hours=72)
    o72 = pd.DataFrame()
    if obs_df is not None and not obs_df.empty and "valid_time_utc" in obs_df.columns:
        tmp = obs_df.head(96).copy()
        tmp["loc"] = pd.to_datetime(tmp["valid_time_utc"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
        tmp = tmp[tmp["loc"].notna() & (tmp["loc"] >= t_start)].sort_values("loc")
        if not tmp.empty:
            tmp["r_in"] = (
                pd.to_numeric(tmp["precip_1hr_mm"], errors="coerce").fillna(0.0).clip(lower=0.0) / 25.4
                if "precip_1hr_mm" in tmp.columns else 0.0
            )
            tmp["cum_in"] = tmp["r_in"].cumsum().round(2)
            o72 = tmp
    rain_72_in = round(float(o72["r_in"].sum()), 2) if not o72.empty else float(s.get("precip_72hr_in", 0.0))
    peak_1h_in = round(float(o72["r_in"].max()), 2) if not o72.empty else 0.0

    soil_lbl = "Dry" if api_in < 1.0 else ("Priming" if api_in < 2.0 else ("Wet" if api_in < 3.5 else "Saturated"))
    api_help = (
        f'30-day decayed Antecedent Precipitation Index (API) tracking catchment soil moisture across Tassajara Canyon (current: **{api_in:.2f}"**).  \n'
        '**Scale:** **< 1.0"** Dry • **1.0–2.0"** Priming • **2.0–3.5"** Wet (muddy road, faster runoff) • **≥ 3.5"** Saturated (high runoff fraction, road-cut slipouts).'
    )
    sm = bl["slide_in"]
    wytd_delta = f'Above {sm:.0f}" slide-season mark' if wytd_in >= sm else f'{sm - wytd_in:.2f}" below {sm:.0f}" slide mark'
    wtemp_str = f"{wt_info['wt_f']:.1f} °F ({wt_info['wt_c']:.1f} °C)" if wt_info["wt_c"] is not None else "Awaiting PT100"
    wtemp_sub = (
        f"3h change: {wt_info['delta_3h_f']:+.1f} °F ({wt_info['delta_3h_c']:+.1f} °C)"
        if wt_info["delta_3h_c"] is not None else "PT100 Probe (15-min)"
    )

    if has_stage:
        st.subheader("Tassajara Creek Height & Water Temperature (Past 72 Hours)")
        st_row = stage_df.iloc[-1].to_dict()
        stage_ft = float(st_row.get("stream_stage_ft") or 0.0)
        rise_ft_hr = float(st_row.get("rate_of_rise_m_hr") or 0.0) * FT_PER_M
        lm_band = "Baseflow"
        for lm in sorted(landmarks, key=lambda x: float(x.get("stage_ft") or 0.0)):
            if stage_ft >= float(lm.get("stage_ft") or 0.0):
                lm_band = str(lm.get("label") or "").replace(" (Placeholder)", "").strip() or lm_band
        c1, c2, c3 = st.columns(3)
        c1.metric("Observed Creek Height", f"{stage_ft:.2f} ft", f"{lm_band} · {rise_ft_hr:+.2f} ft/hr", delta_color="off",
                  help="Observed water height at the Old Bathhouse Footbridge (15-min baseline; 5-min during rising water).")
        c2.metric("Creek Water Temperature", wtemp_str, wtemp_sub, delta_color="off",
                  help="Direct Tassajara Creek water temperature from the submerged PT100 probe at the Old Bathhouse Footbridge, with 3-hour change to track storm runoff pulses.")
        c3.metric("Catchment Soil Wetness (30d API)", soil_lbl, f'API: {api_in:.2f}" · WYTD: {wytd_in:.2f}"', delta_color="off",
                  help=api_help + f'  \n**Oct 1 WYTD Rain:** {wytd_in:.2f}" ({wytd_delta}).')
    elif has_temp:
        st.subheader("Tassajara Creek Water Temperature & Catchment Rain (Past 72 Hours)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Creek Water Temperature", wtemp_str, wtemp_sub, delta_color="off",
                  help="Direct Tassajara Creek water temperature from the submerged PT100 probe at the Old Bathhouse Footbridge, with 3-hour change to track storm runoff pulses.")
        c2.metric("Catchment Soil Wetness (30d API)", soil_lbl, f'30d API: {api_in:.2f}" · Runoff C: {runoff_pct:.0f}%', delta_color="off", help=api_help)
        c3.metric("Water-Year Rain (Since Oct 1)", f"{wytd_in:.2f} in", wytd_delta, delta_color="off",
                  help="Cumulative Stone Office rain since Oct 1. In the Santa Lucia Mountains, ~10 in typically primes hillsides for winter slides and faster creek response.")
    else:
        st.subheader("Tassajara Catchment Rain & Soil Wetness (Past 72 Hours)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Stone Office Rain (Past 72h)", f"{rain_72_in:.2f} in", f'Peak 1h: {peak_1h_in:.2f}"/hr', delta_color="off",
                  help="Observed Stone Office tipping-bucket rainfall over the past 72 hours, with peak hourly intensity.")
        c2.metric("Catchment Soil Wetness (30d API)", soil_lbl, f'30d API: {api_in:.2f}" · Runoff C: {runoff_pct:.0f}%', delta_color="off", help=api_help)
        c3.metric("Water-Year Rain (Since Oct 1)", f"{wytd_in:.2f} in", wytd_delta, delta_color="off",
                  help="Cumulative Stone Office rain since Oct 1. In the Santa Lucia Mountains, ~10 in typically primes hillsides for winter slides and faster creek response.")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    wt_f_ser, wt_range = None, None
    if has_temp:
        temp_df["valid_local"] = pd.to_datetime(temp_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        wt_f_ser = (pd.to_numeric(temp_df["water_temp_c"], errors="coerce") * 9.0 / 5.0 + 32.0).round(1)
        wt_v = wt_f_ser.dropna()
        if not wt_v.empty:
            wt_mid = 0.5 * (float(wt_v.min()) + float(wt_v.max()))
            wt_half = max(5.0, (float(wt_v.max()) - float(wt_v.min())) * 0.65)
            wt_range = [round(wt_mid - wt_half, 1), round(wt_mid + wt_half, 1)]

    if has_stage:
        stage_df["valid_local"] = pd.to_datetime(stage_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        fig.add_trace(
            go.Scatter(
                x=stage_df["valid_local"], y=stage_df["stream_stage_ft"], mode="lines+markers",
                fill="tozeroy", fillcolor="rgba(2, 132, 199, 0.12)",
                line=dict(color="#0284c7", width=2.5), marker=dict(size=4), name="Creek Height (ft)",
            ),
            secondary_y=False,
        )
        if has_temp and wt_f_ser is not None:
            fig.add_trace(
                go.Scatter(
                    x=temp_df["valid_local"], y=wt_f_ser, mode="lines",
                    line=dict(color="#ea580c", width=2.0, dash="dot"), name="Water Temp (°F)",
                ),
                secondary_y=True,
            )
        max_stage = max(float(stage_df["stream_stage_ft"].max()), 1.0)
        y_top = max(max_stage + 2.0, 5.5)
        for lm in landmarks:
            lm_ft = float(lm.get("stage_ft") or 0.0)
            if lm_ft <= y_top:
                lm_lbl = str(lm.get("label") or "").replace(" (Placeholder)", "")
                fig.add_hline(
                    y=lm_ft, line_dash="dot", line_color=lm.get("color", "#64748b"),
                    annotation_text=f"{lm_lbl} ({lm_ft:.1f} ft)", annotation_position="top left",
                    secondary_y=False,
                )
        fig.update_yaxes(title_text="Creek Height (ft)", range=[0, y_top], gridcolor=GRID_RGBA, secondary_y=False)
        if wt_range is not None:
            fig.update_yaxes(title_text="Water Temp (°F)", range=wt_range, showgrid=False, secondary_y=True)
        else:
            fig.update_yaxes(title_text="Water Temp (°F)", tickmode="auto", showgrid=False, secondary_y=True)
    elif has_temp and wt_f_ser is not None:
        fig.add_trace(
            go.Scatter(
                x=temp_df["valid_local"], y=wt_f_ser, mode="lines+markers",
                line=dict(color="#ea580c", width=2.4), marker=dict(size=4), name="Water Temp (°F)",
            ),
            secondary_y=False,
        )
        r_pk = float(o72["r_in"].max()) if not o72.empty else 0.0
        if not o72.empty:
            fig.add_trace(
                go.Bar(x=o72["loc"], y=o72["r_in"], name="Stone Office Rain (in/hr)",
                       marker_color="rgba(16, 185, 129, 0.55)"),
                secondary_y=True,
            )
        r_step = 0.1 if r_pk <= 0.35 else (0.25 if r_pk <= 1.1 else 0.5)
        r_top = max(3.0 * r_step, math.ceil((max(r_pk, 0.05) * 1.25) / r_step) * r_step)
        fig.update_xaxes(range=[t_start, t_end])
        fig.update_yaxes(title_text="Water Temp (°F)", range=wt_range, gridcolor=GRID_RGBA, secondary_y=False)
        fig.update_yaxes(
            title_text="Hourly Rain (in/hr)", range=[0, round(r_top, 2)],
            tickmode="linear", tick0=0.0, dtick=r_step, showgrid=False, secondary_y=True,
        )
    else:
        if not o72.empty:
            fig.add_trace(
                go.Bar(x=o72["loc"], y=o72["r_in"], name="Stone Office Rain (in/hr)",
                       marker_color="rgba(16, 185, 129, 0.72)"),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(x=o72["loc"], y=o72["cum_in"], mode="lines",
                           line=dict(color="#0284c7", width=2.4), name="72h Cumulative Rain (in)"),
                secondary_y=True,
            )
            r_pk, c_pk = float(o72["r_in"].max()), float(o72["cum_in"].max())
        else:
            fig.add_trace(
                go.Scatter(x=[t_start, t_end], y=[0.0, 0.0], mode="lines",
                           line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"),
                secondary_y=False,
            )
            r_pk, c_pk = 0.0, 0.0
        r_step = 0.1 if r_pk <= 0.35 else (0.25 if r_pk <= 1.1 else 0.5)
        r_top = max(3.0 * r_step, math.ceil((max(r_pk, 0.05) * 1.25) / r_step) * r_step)
        c_top = max(0.5, math.ceil(max(c_pk, 0.1) * 1.2 * 2.0) / 2.0)
        if c_pk <= 0.0:
            fig.add_annotation(
                x=t_start + pd.Timedelta(hours=36), y=r_top * 0.5,
                text="No measurable rainfall recorded at Stone Office in the past 72 hours",
                showarrow=False, font=dict(size=12, color="#94a3b8"),
            )
        fig.update_xaxes(range=[t_start, t_end])
        fig.update_yaxes(
            title_text="Hourly Rain (in/hr)", range=[0, round(r_top, 2)],
            tickmode="linear", tick0=0.0, dtick=r_step, gridcolor=GRID_RGBA, secondary_y=False,
        )
        fig.update_yaxes(
            title_text="72h Cumulative (in)", range=[0, round(c_top, 2)],
            showgrid=False, secondary_y=True,
        )

    fig.update_layout(
        height=310, margin=dict(t=32, b=35, l=48, r=48), hovermode="x unified",
        plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    st.plotly_chart(fig, width="stretch")
    if not has_stage and not has_temp:
        st.caption(
            "Old Bathhouse Footbridge radar stage and PT100 water temperature will appear here automatically once commissioned."
        )
    elif not has_stage:
        st.caption("Old Bathhouse Footbridge radar stage will appear here automatically once commissioned.")

def _fmt_wet_window(t0_utc: Any, t1_utc: Any) -> Tuple[str, str]:
    """Formats forecast rain start and window in plain 12-hour AM/PM local time."""
    d0 = pd.to_datetime(t0_utc, utc=True).tz_convert(LOCAL_TZ)
    d1 = pd.to_datetime(t1_utc, utc=True).tz_convert(LOCAL_TZ)
    start_str = f"{d0.strftime('%a')} {int(d0.strftime('%I'))} {d0.strftime('%p')}"
    if d0.date() == d1.date():
        end_str = f"{int(d1.strftime('%I'))} {d1.strftime('%p')}"
    else:
        end_str = f"{d1.strftime('%a')} {int(d1.strftime('%I'))} {d1.strftime('%p')}"
    return start_str, f"{start_str}–{end_str}"


def _compute_situation_summary(
    hydro_summary: Dict[str, Any],
    latest_ok: Optional[Dict[str, Any]],
    landmarks: List[Dict[str, Any]],
    dam_info: Dict[str, Any],
    i15_in: float,
    max_1h_in: float,
    ffg_1h: float,
    bl: Dict[str, Any],
    wytd_in: float,
    exp24: float,
    exp72: float,
    p90_72_storm: float,
    fzl_min_ft: Optional[float],
    wet_window: str,
    wet_start: Optional[str],
) -> Dict[str, Any]:
    """Builds a unified status banner matching Everyday/Scientific tiers, decoupling Now from 24h/72h outlooks."""
    alert = str(hydro_summary.get("alert_code") or "GREEN").upper()
    api_in = float(hydro_summary.get("api_in") or 0.0)
    rain_24_obs = float(hydro_summary.get("precip_24hr_in") or 0.0)
    reasons = [str(r) for r in (hydro_summary.get("trigger_reasons") or [])]
    is_future_only = (
        alert != "GREEN"
        and len(reasons) > 0
        and all(r.startswith(("24h Watch:", "72h Outlook:")) for r in reasons)
    )
    active_alert = "GREEN" if is_future_only else alert

    stage_ft = float(latest_ok["stream_stage_ft"]) if latest_ok and pd.notna(latest_ok.get("stream_stage_ft")) else None
    low_chord_ft = next((float(lm["stage_ft"]) for lm in landmarks if lm.get("id") == "bridge_low_chord"), 12.5)
    clearance_ft = (low_chord_ft - stage_ft) if stage_ft is not None else None

    # --- Column 1: Tassajara Road (Now) ---
    if active_alert == "RED":
        road_now = {"tone": "red", "status": "Washout / Slide Risk", "text": "Active high-runoff storm on saturated slopes; expect rockfall, mudslides, or impassable grades."}
    elif active_alert == "ORANGE" or api_in >= 3.5:
        road_now = {"tone": "orange", "status": "High Caution", "text": "Wet, primed slopes and clay grade with elevated rockfall and slipout potential."}
    elif active_alert == "YELLOW" or api_in >= 2.0 or rain_24_obs >= 0.50 or max_1h_in >= 0.15:
        road_now = {"tone": "amber", "status": "Caution — Wet", "text": "Damp to slick unpaved clay sections; standard 4WD/AWD mountain precautions apply."}
    else:
        road_now = {"tone": "green", "status": "Open / Dry to Damp", "text": "Passable unpaved grade; standard high-clearance / AWD mountain precautions apply."}

    # --- Column 2: Tassajara Creek & Bridges (Now) ---
    if dam_info.get("active"):
        creek_now = {
            "tone": "purple", "status": "Debris-Dam Drop",
            "text": "Sudden stage drop during active rain; check upstream for a woody debris jam from high ground.",
        }
    elif active_alert == "RED" or max_1h_in >= ffg_1h or (clearance_ft is not None and clearance_ft <= 0):
        creek_now = {
            "tone": "red", "status": "Critical",
            "text": "Flash-flood or footbridge low-chord conditions; stay clear of creek banks and bridges.",
        }
    elif active_alert == "ORANGE" or i15_in >= bl["i15_trig"] or max_1h_in >= bl["i60_trig"] or (clearance_ft is not None and clearance_ft <= 2.5):
        creek_now = {
            "tone": "orange", "status": "High Flow",
            "text": "Intense rain or high water with debris risk; expect rapid rise over the next 1–6 hours.",
        }
    elif active_alert == "YELLOW" or max_1h_in >= 0.15 or (stage_ft is not None and stage_ft >= 5.0):
        creek_now = {
            "tone": "amber", "status": "Elevated",
            "text": "Active rain wetting the watershed; monitor creek levels as upper-ridge runoff arrives.",
        }
    else:
        c_txt = (
            "Steady low flow; footbridges clear and well above water line."
            if stage_ft is not None
            else ("No active storm runoff; dry through 3 days." if not wet_start else f"No active storm runoff; next rain begins {wet_start}.")
        )
        creek_now = {"tone": "green", "status": "Normal", "text": c_txt}

    # --- Column 3: Incoming 72h Outlook ---
    proj_exp = round(wytd_in + exp72, 2)
    proj_p90 = round(wytd_in + p90_72_storm, 2)
    caution_top = bl["chews_ft"] + bl["chews_buf_ft"]
    fzl_below = fzl_min_ft is not None and fzl_min_ft <= bl["chews_ft"]
    fzl_near = fzl_min_ft is not None and bl["chews_ft"] < fzl_min_ft <= caution_top

    impacts: List[str] = []
    if fzl_below and exp72 >= 0.10:
        impacts.append("snow and ice likely on Chews Ridge grade")
    elif fzl_near and exp72 >= 0.05:
        impacts.append("possible wet snow or ice near Chews Summit")

    if wytd_in >= bl["slide_in"] and exp72 >= 0.50:
        impacts.append("seasonally primed hillsides with slide and rockfall risk")
    elif proj_exp >= bl["slide_in"]:
        impacts.append("rain primes hillsides for winter slides and slick clay grades")
    elif proj_p90 >= bl["slide_in"]:
        impacts.append("slide-primed hillsides if heavier rain bands stall")
    elif exp72 >= 1.0 or api_in >= 2.0:
        impacts.append("slick, muddy clay grades")
    elif p90_72_storm >= 2.0:
        impacts.append("slick grades possible if heavier bands stall")

    if (fzl_below and exp72 >= 0.50) or (wytd_in >= bl["slide_in"] and exp24 >= 2.25):
        out_tone, out_status = "red", "Severe Storm Risk"
    elif (fzl_below and exp72 >= 0.10) or (proj_exp >= bl["slide_in"] and exp72 >= 1.50) or exp24 >= 2.25:
        out_tone, out_status = "orange", "High Slide / Snow Risk"
    elif (fzl_near and exp72 >= 0.05) or proj_p90 >= bl["slide_in"] or exp72 >= 1.0 or p90_72_storm >= 2.0:
        out_tone, out_status = "amber", "Caution"
    else:
        out_tone, out_status = "green", "Quiet"

    if impacts:
        out_txt = f"Rain {wet_window}; {' and '.join(impacts[:2])}." if wet_start else f"{' and '.join(impacts[:2]).capitalize()}."
    else:
        out_txt = "Dry through 3 days; no road or creek hazards forecast." if not wet_start else f"Light rain {wet_window}; no major hazards expected."

    outlook_72h = {"tone": out_tone, "status": out_status, "text": out_txt}

    # --- Overall Banner Tier (synced with Everyday & Scientific) ---
    if dam_info.get("active"):
        tier_tone, tier_label = "purple", "DEBRIS-DAM ANOMALY (PURPLE): Sudden Creek Drop During Active Rain"
    elif alert == "RED" or creek_now["tone"] == "red":
        tier_tone, tier_label = "red", "TIER 3 (RED): High-Impact Flood & Road Washout Hazard"
    elif alert == "ORANGE" or creek_now["tone"] == "orange":
        tier_tone = "orange"
        tier_label = (
            "TIER 2 (ORANGE): Incoming Storm Watch (7–24h) — Flood & Slide Risk Ahead"
            if (is_future_only and creek_now["tone"] != "orange")
            else "TIER 2 (ORANGE): Elevated Flood & Road Slide Risk"
        )
    elif alert == "YELLOW" or creek_now["tone"] == "amber":
        tier_tone = "amber"
        tier_label = (
            "TIER 1 (YELLOW): Outlook Advisory — Dry Now; Incoming Rain & Slick Road"
            if (is_future_only and creek_now["tone"] != "amber" and road_now["tone"] == "green")
            else "TIER 1 (YELLOW): Advisory — Wetting Watershed & Slick Road"
        )
    else:
        tier_tone = "green"
        tier_label = "TIER 0 (GREEN): Normal — Creek Stable & Road Passable"

    return {
        "tier_tone": tier_tone,
        "tier_label": tier_label,
        "road_now": road_now,
        "creek_now": creek_now,
        "outlook_72h": outlook_72h,
    }


def _format_nws_alert_bar(al: Dict[str, Any]) -> str:
    """Formats an official NWS Monterey alert bar with deduplicated title, linked 'Issued', and severity styling."""
    raw_ev = str(al.get("event") or "Weather Alert").strip()
    raw_hl = str(al.get("headline") or "").strip()
    sev = str(al.get("severity") or "").strip().lower()

    body = re.sub(rf"^{re.escape(raw_ev)}\s*[:\-—]*\s*", "", raw_hl, flags=re.IGNORECASE).strip()
    body = re.sub(r"\s+by\s+NWS\b.*$", "", body, flags=re.IGNORECASE).strip()

    ev_esc = html.escape(raw_ev)
    body_esc = html.escape(body)
    link_open = (
        f'<a href="{NWS_MTR_POINT_URL}" target="_blank" rel="noopener noreferrer" '
        f'style="color:inherit;text-decoration:underline;font-weight:600;">'
    )
    if re.search(r"\bissued\b", body_esc, flags=re.IGNORECASE):
        body_html = re.sub(
            r"\b(issued)\b",
            lambda m: f"{link_open}{m.group(1).capitalize() if m.start() == 0 else m.group(1)}</a>",
            body_esc,
            count=1,
            flags=re.IGNORECASE,
        )
    elif body_esc:
        body_html = f'{body_esc} ({link_open}verify on NWS Monterey</a>)'
    else:
        body_html = f'{link_open}Verify active alert on NWS Monterey</a>'

    ev_low = raw_ev.lower()
    if "warning" in ev_low or sev in ("extreme", "severe"):
        tone = "red"
    elif "watch" in ev_low:
        tone = "orange"
    else:
        tone = "amber"
    bg, border, txt = TONE_STYLES[tone]
    return (
        f'<div style="background:{bg};border:1px solid {border};'
        f'border-left:4px solid {txt};border-radius:8px;padding:8px 16px;margin-bottom:12px;'
        f'font-size:0.83rem;line-height:1.45;color:var(--text-color);">'
        f'<b style="color:{txt};">Official NWS Monterey (MTR) &mdash; {ev_esc}:</b> {body_html}'
        f'</div>'
    )


def render_nws_alerts_bar(creek_bundle: Optional[Dict[str, Any]]) -> None:
    """Renders Official NWS Monterey (MTR) active alerts bar or quiet verification caption."""
    nws_alerts = (creek_bundle or {}).get("nws_alerts") or []
    if nws_alerts:
        for al in nws_alerts:
            st.markdown(_format_nws_alert_bar(al), unsafe_allow_html=True)
    else:
        st.caption(
            f"Official NWS Monterey (MTR) Active Alerts: None active "
            f"([Verify on weather.gov]({NWS_MTR_POINT_URL}))."
        )


def render_emergency_ops_view(
    obs_df: pd.DataFrame,
    future_fc_df: pd.DataFrame,
    ref_dict: Dict[str, Any],
    hydro_bundle: Dict[str, Any],
    creek_bundle: Dict[str, Any],
    now_utc: datetime,
) -> None:
    """View 2 (Storm Watch / ?view=storm): 3-Second Triage & Hydrological Situation Board."""
    state = (creek_bundle or {}).get("state") or {}
    latest_ok = (creek_bundle or {}).get("latest_ok")
    cfg = (creek_bundle or {}).get("landmarks_cfg") or {}
    bl = _baselines(cfg)
    landmarks = cfg.get("landmarks") or []
    hist_storms = cfg.get("historical_storms") or []
    s = (hydro_bundle or {}).get("summary") or {}
    dam_info = (creek_bundle or {}).get("debris_anomaly") or {}

    # --- Pre-compute core metrics for Dual-Track Triage Banner & KPI cards ---
    fc72 = future_fc_df.head(72).copy() if future_fc_df is not None and not future_fc_df.empty else pd.DataFrame()
    exp6, exp24, exp72 = _sum_in(fc72, "mos_qpf_mm", 6), _sum_in(fc72, "mos_qpf_mm", 24), _sum_in(fc72, "mos_qpf_mm", 72)
    p90_6, p90_24, p90_72_storm = _damped_storm_p90_in(fc72, 6), _damped_storm_p90_in(fc72, 24), _damped_storm_p90_in(fc72, 72)
    p90_72_raw = _sum_in(fc72, "mos_qpf_p90_mm", 72)
    ch72 = _sum_in(fc72, "chews_qpf_mean_mm", 72)

    fzl_min_ft = None
    if not fc72.empty and "om_freezing_level_m" in fc72.columns:
        fzl_s = pd.to_numeric(fc72["om_freezing_level_m"], errors="coerce").dropna()
        if not fzl_s.empty:
            fzl_min_ft = round(float(fzl_s.min()) * FT_PER_M, 0)

    wet_window = "Dry through 72h"
    wet_start: Optional[str] = None
    if not fc72.empty and "mos_qpf_mm" in fc72.columns:
        wet_rows = fc72[pd.to_numeric(fc72["mos_qpf_mm"], errors="coerce").fillna(0.0) >= 0.254]
        if not wet_rows.empty:
            wet_start, wet_window = _fmt_wet_window(wet_rows.iloc[0]["valid_time_utc"], wet_rows.iloc[-1]["valid_time_utc"])

    st_i15 = state.get("stone_office_i15_mm") or {}
    st_i60 = state.get("stone_office_i60_mm") or {}
    st_i15_age = _age_minutes(st_i15.get("updated_utc"), now_utc)
    st_i60_age = _age_minutes(st_i60.get("updated_utc"), now_utc)
    i15_mm = float(st_i15["num"]) if (st_i15.get("num") is not None and (st_i15_age is None or st_i15_age <= 75.0)) else None
    i60_mm = float(st_i60["num"]) if (st_i60.get("num") is not None and (st_i60_age is None or st_i60_age <= 75.0)) else None

    obs_1h_mm, age0 = None, None
    if obs_df is not None and not obs_df.empty:
        r0 = obs_df.iloc[0]
        ts0 = r0.get("exact_obs_time_utc") if pd.notna(r0.get("exact_obs_time_utc")) else r0.get("valid_time_utc")
        age0 = _age_minutes(str(ts0) if pd.notna(ts0) else None, now_utc)
        if age0 is None or age0 <= 90.0:
            live_i15 = float(r0["precip_15min_mm"]) if ("precip_15min_mm" in obs_df.columns and pd.notna(r0.get("precip_15min_mm"))) else None
            live_i60 = float(r0["precip_60min_mm"]) if ("precip_60min_mm" in obs_df.columns and pd.notna(r0.get("precip_60min_mm"))) else None
            if live_i15 is not None and (i15_mm is None or (age0 is not None and st_i15_age is not None and age0 < st_i15_age) or live_i15 > i15_mm):
                i15_mm = live_i15
            if live_i60 is not None and (i60_mm is None or (age0 is not None and st_i60_age is not None and age0 < st_i60_age) or live_i60 > i60_mm):
                i60_mm = live_i60
            p0 = float(r0.get("precip_1hr_mm") or 0.0) if pd.notna(r0.get("precip_1hr_mm")) else 0.0
            obs_1h_mm = p0
            if p0 <= 0.0 and len(obs_df) > 1 and now_utc.minute < 15:
                r1 = obs_df.iloc[1]
                age1 = _age_minutes(str(r1.get("valid_time_utc") or ""), now_utc)
                if age1 is not None and age1 <= 90.0 and pd.notna(r1.get("precip_1hr_mm")):
                    obs_1h_mm = max(p0, float(r1["precip_1hr_mm"]))

    i15_avail = i15_mm is not None
    i60_avail = (i60_mm is not None) or (obs_1h_mm is not None)
    wx_stale_min = age0 if age0 is not None else st_i60_age
    wx_age_tag = (
        f"{wx_stale_min / 60.0:.1f}h"
        if (wx_stale_min is not None and wx_stale_min >= 120.0)
        else (f"{int(round(wx_stale_min))}m" if wx_stale_min is not None else "offline")
    )
    i15_in = max(0.0, i15_mm) / 25.4 if i15_avail else 0.0
    if i60_mm is not None and obs_1h_mm is not None:
        i60_in, i60_src = max(0.0, i60_mm, obs_1h_mm) / 25.4, "rolling 60-min / live Stone Office"
    elif i60_mm is not None:
        i60_in, i60_src = max(0.0, i60_mm) / 25.4, "rolling 60-min"
    elif obs_1h_mm is not None:
        i60_in, i60_src = max(0.0, obs_1h_mm) / 25.4, "latest Stone Office hourly bucket"
    else:
        i60_in, i60_src = 0.0, f"stale — {wx_age_tag} old"

    ch_on_r = bool(ref_dict.get("CHWC1", {}).get("online"))
    vt_on_r = bool(ref_dict.get("VTCC1", {}).get("online"))
    ch_r = float(ref_dict.get("CHWC1", {}).get("precip_1hr_mm") or 0.0) / 25.4 if ch_on_r else 0.0
    vt_r = float(ref_dict.get("VTCC1", {}).get("precip_1hr_mm") or 0.0) / 25.4 if vt_on_r else 0.0
    ch_lbl = f'{ch_r:.2f}"' if ch_on_r else "Stale"
    vt_lbl = f'{vt_r:.2f}"' if vt_on_r else "Stale"
    max_1h_in = max(i60_in, ch_r, vt_r)

    ffg = (creek_bundle or {}).get("cnrfc_ffg") or {}
    ffg_live = ffg.get("status") == "OK" and ffg.get("ffg_1h_in") is not None
    ffg_1h = float(ffg["ffg_1h_in"]) if ffg_live else bl["ffg_1h"]
    ffg_3h = float(ffg.get("ffg_3h_in") or bl["ffg_3h"]) if ffg_live else bl["ffg_3h"]
    ffg_6h = float(ffg.get("ffg_6h_in") or bl["ffg_6h"]) if ffg_live else bl["ffg_6h"]

    wytd = float((creek_bundle or {}).get("wytd_in", 0.0))
    proj_wytd_exp = round(wytd + exp72, 2)
    proj_wytd_p90 = round(wytd + p90_72_storm, 2)
    api_in = float(s.get("api_in", 0.0))

    # --- Scoped CSS: exception-only text color on native st.metric delta pills ---
    st.markdown(
        '<style>'
        '[class*="st-key-storm_tone_amber_"] [data-testid="stMetricDelta"], '
        '[class*="st-key-storm_tone_amber_"] [data-testid="stMetricDelta"] * { color: #ca9a04 !important; }'
        '[class*="st-key-storm_tone_orange_"] [data-testid="stMetricDelta"], '
        '[class*="st-key-storm_tone_orange_"] [data-testid="stMetricDelta"] * { color: #ea580c !important; }'
        '[class*="st-key-storm_tone_red_"] [data-testid="stMetricDelta"], '
        '[class*="st-key-storm_tone_red_"] [data-testid="stMetricDelta"] * { color: #ef4444 !important; }'
        '[class*="st-key-storm_tone_purple_"] [data-testid="stMetricDelta"], '
        '[class*="st-key-storm_tone_purple_"] [data-testid="stMetricDelta"] * { color: #a855f7 !important; }'
        '</style>',
        unsafe_allow_html=True,
    )

    # --- Compact Telemetry Strip (uses shared .met-subbanner class from app.py) ---
    radar_ts = (state.get("creek_radar_last_utc") or {}).get("text") or (latest_ok.get("valid_time_utc") if latest_ok else None)
    radar_age = _age_minutes(radar_ts, now_utc)
    if radar_age is None:
        radar_tone, radar_txt = "slate", "Pre-Install"
    else:
        radar_tone = _age_tone(radar_age)
        radar_txt = f"{'Live' if radar_age <= 15 else ('Delayed' if radar_age <= 45 else 'Stale')} ({radar_age:.0f}m)"

    wx_src = (state.get("stone_office_telemetry_source") or {}).get("text") or "WL_CLOUD"
    wx_lbl = "Local LAN" if "LAN" in wx_src else "Cloud API"
    wx_ts = None
    if obs_df is not None and not obs_df.empty:
        if "exact_obs_time_utc" in obs_df.columns and pd.notna(obs_df.iloc[0].get("exact_obs_time_utc")):
            wx_ts = str(obs_df.iloc[0]["exact_obs_time_utc"])
        else:
            wx_ts = str(obs_df.iloc[0]["valid_time_utc"])
    obs_age = _age_minutes(wx_ts, now_utc)
    wx_tone = _age_tone(obs_age)
    wx_txt = f"{wx_lbl} ({obs_age:.0f}m)" if obs_age is not None else "Offline"

    ch_info, vt_info = ref_dict.get("CHWC1", {}), ref_dict.get("VTCC1", {})
    ch_on, vt_on = bool(ch_info.get("online")), bool(vt_info.get("online"))
    crest_tone = "green" if (ch_on and vt_on) else ("amber" if (ch_on or vt_on) else "red")
    crest_txt = "CHWC1 / VTCC1 Live" if (ch_on and vt_on) else f"CHWC1 {'Live' if ch_on else 'Stale'} / VTCC1 {'Live' if vt_on else 'Stale'}"

    fc_mode = (state.get("forecast_fetch_mode") or {}).get("text") or "LIVE"
    fc_ts = str(fc72.iloc[0]["issue_time_utc"]) if (not fc72.empty and "issue_time_utc" in fc72.columns and pd.notna(fc72.iloc[0].get("issue_time_utc"))) else (state.get("forecast_fetch_mode") or {}).get("updated_utc")
    fc_age = _age_minutes(fc_ts, now_utc)
    if fc_mode == "OFFLINE_CACHE":
        fc_tone, fc_txt = ("amber" if (fc_age or 0) <= 360 else "red"), "Offline Cache"
    else:
        fc_tone = _age_tone(fc_age, green_max=480.0, amber_max=720.0)
        try:
            fc_init = pd.to_datetime(fc_ts, utc=True).tz_convert(LOCAL_TZ).strftime("%H:%M %Z") if fc_ts else "Live"
        except Exception:
            fc_init = "Live"
        fc_txt = fc_init

    dot_hex = {"green": "#10b981", "amber": "#eab308", "orange": "#ea580c", "red": "#ef4444", "slate": "#64748b"}
    def _dot(t: str) -> str:
        return f'<span style="color:{dot_hex.get(t, "#64748b")};font-size:0.72rem;">&#9679;</span>'

    def _seg(k: str, d: str, v: str) -> str:
        return f'<span style="white-space:nowrap;"><b>{k}:</b> {d} {v}</span>'

    rendered_str = now_utc.astimezone(ZoneInfo(LOCAL_TZ)).strftime("%Y-%m-%d %H:%M %Z")
    st.markdown(
        f'<div class="met-subbanner" style="display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;margin:2px 0 12px 0;">'
        f'{_seg("STONE OFFICE WX", _dot(wx_tone), wx_txt)}'
        f'{_seg("CREEK RADAR", _dot(radar_tone), radar_txt)}'
        f'{_seg("CREST GAUGES", _dot(crest_tone), crest_txt)}'
        f'{_seg("NWS/MOS INIT", _dot(fc_tone), fc_txt)}'
        f'<span style="white-space:nowrap;opacity:0.80;margin-left:auto;"><b>UPDATED:</b> {rendered_str}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # --- Unified 3-Column Warning Banner (matches Everyday & Scientific banner geometry & theme tokens) ---
    sit = _compute_situation_summary(
        s, latest_ok, landmarks, dam_info, i15_in, max_1h_in, ffg_1h, bl,
        wytd, exp24, exp72, p90_72_storm, fzl_min_ft, wet_window, wet_start,
    )
    b_bg, b_border, b_txt = TONE_STYLES[sit["tier_tone"]]
    bar_hex = {"green": "#10b981", "amber": "#eab308", "orange": "#f97316", "red": "#ef4444", "purple": "#a855f7"}
    b_bar = bar_hex.get(sit["tier_tone"], b_txt)
    accent_hex = {"green": "#059669", "amber": "#ca9a04", "orange": "#ea580c", "red": "#ef4444", "purple": "#a855f7"}

    def _col_cell(title_lbl: str, item: Dict[str, str]) -> str:
        t = item["tone"]
        st_col = accent_hex[t] if t != "green" else "inherit"
        st_w = "700" if t != "green" else "600"
        return (
            f'<div style="font-size:0.84rem;line-height:1.45;color:var(--text-color);">'
            f'<b>{title_lbl}:</b> <span style="color:{st_col};font-weight:{st_w};">{item["status"]}</span> '
            f'&mdash; <span style="opacity:0.90;">{item["text"]}</span>'
            f'</div>'
        )

    pill_summary = f'API: {api_in:.2f}&quot; &nbsp;|&nbsp; WYTD: {wytd:.2f}&quot; / {bl["slide_in"]:.0f}&quot; &nbsp;|&nbsp; 72h MOS: {exp72:.2f}&quot; (P90 {p90_72_storm:.2f}&quot;)'
    st.markdown(
        f'<div style="background:{b_bg};border:1.5px solid {b_border};border-left:6px solid {b_bar};'
        f'border-radius:8px;padding:14px 18px;margin-bottom:10px;color:var(--text-color);">'
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:11px;">'
        f'<div style="display:flex;align-items:center;gap:9px;font-size:0.96rem;font-weight:800;line-height:1.3;">'
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{b_bar};flex-shrink:0;"></span>'
        f'<span>CREEK FLOOD &amp; TASSAJARA ROAD WARNING SYSTEM &mdash; <span style="color:{b_txt};">{sit["tier_label"]}</span></span></div>'
        f'<div class="tzmc-pill">{pill_summary}</div>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px 22px;">'
        f'{_col_cell("Tassajara Road (Now)", sit["road_now"])}'
        f'{_col_cell("Tassajara Creek &amp; Bridges (Now)", sit["creek_now"])}'
        f'{_col_cell("Incoming 72h Outlook", sit["outlook_72h"])}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    render_nws_alerts_bar(creek_bundle)

    # --- Section 1: Creek Corridor Nowcast (Now–6h) ---
    st.markdown("### Creek Corridor Nowcast (Now–6h)")
    a1, a2, a3, a4 = st.columns(4)
    stage_ft = float(latest_ok["stream_stage_ft"]) if latest_ok and pd.notna(latest_ok.get("stream_stage_ft")) else None
    rise_ft_hr = float(latest_ok.get("rate_of_rise_m_hr") or 0.0) * FT_PER_M if latest_ok else None
    low_chord_ft = next((float(lm["stage_ft"]) for lm in landmarks if lm.get("id") == "bridge_low_chord"), 12.5)
    clearance_ft = (low_chord_ft - stage_ft) if stage_ft is not None else None

    if stage_ft is None:
        a1_delta, a1_tone = "Unsurveyed datum", "neutral"
    elif clearance_ft <= 0:
        a1_delta, a1_tone = "Low chord reached", "red"
    elif clearance_ft <= 2.5:
        a1_delta, a1_tone = f"{clearance_ft:.1f} ft below low chord", "orange"
    elif stage_ft >= 5.0:
        a1_delta, a1_tone = f"{clearance_ft:.1f} ft below low chord", "amber"
    else:
        a1_delta, a1_tone = f"Clearance to Low Chord: {clearance_ft:.1f} ft", "neutral"

    wt_info = _water_temp_metrics((creek_bundle or {}).get("gauge_df", pd.DataFrame()), latest_ok)
    if wt_info["wt_c"] is not None:
        wt_d_str = f" ({wt_info['delta_3h_f']:+.1f} °F / 3h)" if wt_info["delta_3h_f"] is not None else ""
        bat_str = f" · Battery {wt_info['battery_v']:.2f} V" if wt_info["battery_v"] is not None else ""
        wt_help_line = f"  \n**Footbridge PT100:** {wt_info['wt_f']:.1f} °F ({wt_info['wt_c']:.1f} °C){wt_d_str}{bat_str}."
    else:
        wt_help_line = "  \n**Footbridge PT100 Water Temp:** Awaiting mount (sharp cold drops during rain signal cold headwater/snowmelt runoff; swings matching air temp flag an exposed probe)."

    with a1:
        with st.container(key=f"storm_tone_{a1_tone}_a1"):
            st.metric(
                "Observed Stage (Footbridge)",
                f"{stage_ft:.2f} ft" if stage_ft is not None else "Pre-Install",
                a1_delta,
                delta_color="off",
                help=(
                    f"Water height above creek datum at Old Bathhouse Footbridge "
                    f"({'awaiting mount & survey; ' if stage_ft is None else ''}15-min baseline; 5-min during rapid change).  \n"
                    f"Watch **clearance to low chord ({low_chord_ft:.1f} ft)** — floating logs and rootwads snag on bridge stringers well before water reaches the deck."
                    f"{wt_help_line}"
                ),
            )

    if dam_info.get("active"):
        a2_delta, a2_tone = f"Debris-Dam Drop: -{dam_info.get('drop_ft', 0.0):.2f} ft", "purple"
    elif rise_ft_hr is None:
        a2_delta, a2_tone = "Debris-Dam Drop Flag: None", "neutral"
    elif rise_ft_hr >= 1.0:
        a2_delta, a2_tone = "Rapid rise · Drop Flag: None", "orange"
    elif rise_ft_hr >= 0.5:
        a2_delta, a2_tone = "Rising · Drop Flag: None", "amber"
    else:
        a2_delta, a2_tone = "Debris-Dam Drop Flag: None", "neutral"

    with a2:
        with st.container(key=f"storm_tone_{a2_tone}_a2"):
            st.metric(
                "Stage Trend (dH/dt)",
                f"{rise_ft_hr:+.2f} ft/hr" if rise_ft_hr is not None else "Pre-Install",
                a2_delta,
                delta_color="off",
                help=(
                    "Rate of creek rise or fall (ft/hr). **+0.5 to +1.0 ft/hr** signals rapid watershed response.  \n"
                    "**Debris-Dam Watch:** Triggers on a 2-sample confirmed **drop >= 0.5 ft in 15–30 min during active rain** "
                    "(possible upstream woody debris jam with outburst surge risk)."
                ),
            )

    i15_pct = (i15_in / bl["i15_trig"]) * 100.0
    h1_pct = (max_1h_in / ffg_1h) * 100.0
    stale_tag = f"WX Stale ({wx_age_tag})"
    if i15_avail and i15_in >= bl["i15_trig"]:
        a3_delta, a3_tone = f"Debris trigger · Crest {max(ch_r, vt_r):.2f}\"", "red"
    elif max_1h_in >= ffg_1h:
        lbl_pre = f"1h FFG hit ({stale_tag})" if not i60_avail else "1h FFG hit"
        a3_delta, a3_tone = f"{lbl_pre} · CHWC1 {ch_lbl} | VTCC1 {vt_lbl}", "red"
    elif max_1h_in >= bl["i60_trig"]:
        lbl_pre = f"Heavy 1h ({stale_tag})" if not i60_avail else "Heavy 1h"
        a3_delta, a3_tone = f"{lbl_pre} · CHWC1 {ch_lbl} | VTCC1 {vt_lbl}", "orange"
    elif not i60_avail:
        a3_delta, a3_tone = f"{stale_tag} · CHWC1 {ch_lbl} | VTCC1 {vt_lbl}", "amber"
    elif (i15_avail and i15_in >= 0.15) or max_1h_in >= 0.25:
        a3_delta, a3_tone = f"Crest 1h: CHWC1 {ch_lbl} | VTCC1 {vt_lbl}", "amber"
    else:
        a3_delta, a3_tone = f"Crest 1h: CHWC1 {ch_lbl} | VTCC1 {vt_lbl}", "neutral"

    i15_disp = f'{i15_in:.2f}"' if i15_avail else "—"
    i60_disp = f'{i60_in:.2f}"' if i60_avail else "—"
    i15_help = (
        f"Canyon I15 is **{i15_pct:.0f}%** of {bl['i15_trig']:.2f}\" debris-flow trigger"
        if i15_avail
        else (
            f"Stone Office telemetry stale (**{wx_age_tag}** old; debris-flow trigger {bl['i15_trig']:.2f}\"/15m)"
            if not i60_avail
            else f"Canyon I15 awaiting 15-min telemetry (debris-flow trigger: {bl['i15_trig']:.2f}\"/15m)"
        )
    )
    pk_lbl = "crest-only peak 1h" if not i60_avail else "peak 1h"
    with a3:
        with st.container(key=f"storm_tone_{a3_tone}_a3"):
            st.metric(
                "Short-Term Rain (I15 / I60)",
                f"{i15_disp} / {i60_disp}",
                a3_delta,
                delta_color="off",
                help=(
                    f"15-min (I15) and 60-min (I60: {i60_src}) Stone Office rain + live ridge gauges (`CHWC1`, `VTCC1`).  \n"
                    f"**Live thresholds:** {i15_help}; "
                    f"{pk_lbl} ({max_1h_in:.2f}\") is **{h1_pct:.0f}%** of {ffg_1h:.2f}\" 1h FFG.  \n"
                    f"Ridge rain often leads canyon creek response by **1–3 hrs**."
                ),
            )

    with a4:
        with st.container(key="storm_tone_neutral_a4"):
            st.metric(
                "Footbridge Visual Check",
                "Camera Slot",
                "Reserved: Reolink Altas (LAN)",
                delta_color="off",
                help="Reserved for local offline LAN snapshots from the Reolink Altas camera aimed at Old Bathhouse Footbridge to visually confirm debris jams or sensor obstructions.",
            )

    # --- Section 2: Road, Ridge & Incoming Storm Horizon (6–72h) ---
    st.markdown("### Road, Ridge & Incoming Storm Horizon (6–72h)")
    b1, b2, b3, b4 = st.columns(4)

    p90_elevated = p90_72_storm >= 2.0 or (exp72 >= 0.15 and p90_72_storm >= 1.8 * exp72) or p90_72_raw >= 2.5
    if p90_72_storm >= 3.0:
        b1_tone = "orange"
    elif p90_elevated:
        b1_tone = "amber"
    else:
        b1_tone = "neutral"

    with b1:
        with st.container(key=f"storm_tone_{b1_tone}_b1"):
            st.metric(
                "Stone Office MOS Rain (6h / 24h / 72h)",
                f"{exp6:.2f}\" / {exp24:.2f}\" / {exp72:.2f}\"",
                f"72h P90: {p90_72_storm:.2f}\" | Chews 72h: {ch72:.2f}\"",
                delta_color="off",
                help=(
                    f"Expected (P50) Stone Office rainfall over the next 6h, 24h, and 72h.  \n"
                    f"**Forecast context:** 24h Storm P90 = **{p90_24:.2f}\"** • 72h Storm P90 = **{p90_72_storm:.2f}\"** • Chews 72h Mean = **{ch72:.2f}\"** • Wet window: **{wet_window}**.  \n"
                    f"**Benchmarks:** **1.0\"/24h** or **1.5\"/72h** = slick clay grades; **2.25\"/24h** or **3.5\"/72h** on primed soil = elevated slipouts & creek rise; **>= 1.2\"/6h** on saturated ground = shallow-slide mark."
                ),
            )

    caution_top = bl["chews_ft"] + bl["chews_buf_ft"]
    if fzl_min_ft is None:
        fzl_val, b2_delta, b2_tone = "Pending", f"Chews Summit: {bl['chews_ft']:,.0f} ft", "neutral"
    elif fzl_min_ft <= bl["chews_ft"]:
        diff = fzl_min_ft - bl["chews_ft"]
        fzl_val, b2_delta, b2_tone = f"{fzl_min_ft:,.0f} ft", f"{diff:+,.0f} ft vs Chews · Snow/Ice", "red"
    elif fzl_min_ft <= caution_top:
        diff = fzl_min_ft - bl["chews_ft"]
        fzl_val, b2_delta, b2_tone = f"{fzl_min_ft:,.0f} ft", f"{diff:+,.0f} ft vs Chews · Ice Watch", "amber"
    else:
        diff = fzl_min_ft - bl["chews_ft"]
        fzl_val, b2_delta, b2_tone = f"{fzl_min_ft:,.0f} ft", f"{diff:+,.0f} ft above Chews ({bl['chews_ft']:,.0f} ft)", "neutral"

    with b2:
        with st.container(key=f"storm_tone_{b2_tone}_b2"):
            st.metric(
                "Min 72h Freezing Level vs Chews",
                fzl_val,
                b2_delta,
                delta_color="off",
                help=(
                    f"Lowest 72h 0°C altitude compared to **Chews Ridge summit ({bl['chews_ft']:,.0f} ft)**.  \n"
                    f"During heavy rain, **snow level drops 800–1,000 ft below** the freezing level: "
                    f"**<= 5,850 ft** = wet snow/slush watch on summit; **<= 5,039 ft** = accumulating snow/ice on upper Tassajara Rd."
                ),
            )

    r24_obs = float(s.get("precip_24hr_in", 0.0))
    r72_obs = float(s.get("precip_72hr_in", 0.0))
    if api_in < 1.0:
        api_lbl, b3_tone = "Dry", "neutral"
    elif api_in < 2.0:
        api_lbl, b3_tone = "Priming", "neutral"
    elif api_in < 3.5:
        api_lbl, b3_tone = "Wet", "amber"
    else:
        api_lbl, b3_tone = "Saturated", "orange"

    with b3:
        with st.container(key=f"storm_tone_{b3_tone}_b3"):
            st.metric(
                "Recent Rain (24h / 72h) & 30d API",
                f"{r24_obs:.2f}\" / {r72_obs:.2f}\"",
                f"30d API: {api_in:.2f}\" ({api_lbl})",
                delta_color="off",
                help=(
                    f"Observed Stone Office rain (**24h:** {r24_obs:.2f}\" • **72h:** {r72_obs:.2f}\") + 30-day decayed Antecedent Precipitation Index (API).  \n"
                    f"**Scale:** **< 1.0\"** Dry • **1.0–2.0\"** Priming • **2.0–3.5\"** Wet (muddy road, faster runoff) • **>= 3.5\"** Saturated (high runoff fraction, road-cut slipouts)."
                ),
            )

    if wytd >= bl["slide_in"]:
        b4_delta, b4_tone = f"Above {bl['slide_in']:.0f}\" · Hillsides Primed", "orange"
    elif proj_wytd_exp >= bl["slide_in"]:
        b4_delta, b4_tone = f"+72h Exp {proj_wytd_exp:.2f}\" (>{bl['slide_in']:.0f}\" Mark)", "orange"
    elif proj_wytd_p90 >= bl["slide_in"]:
        b4_delta, b4_tone = f"+72h: {proj_wytd_exp:.2f}\" Exp | {proj_wytd_p90:.2f}\" P90 (>{bl['slide_in']:.0f}\")", "amber"
    else:
        b4_delta, b4_tone = f"+72h: {proj_wytd_exp:.2f}\" Exp | {proj_wytd_p90:.2f}\" P90", "neutral"

    with b4:
        with st.container(key=f"storm_tone_{b4_tone}_b4"):
            st.metric(
                "Oct 1 WYTD vs 10\" Slide Mark",
                f"{wytd:.2f} / {bl['slide_in']:.1f} in",
                b4_delta,
                delta_color="off",
                help=(
                    f"Cumulative Stone Office rain since Oct 1 vs. the regional **10.0\"** Santa Lucia slide-season benchmark (Wilson & Wieczorek).  \n"
                    f"**+72h Projections:** **{proj_wytd_exp:.2f}\"** Expected • **{proj_wytd_p90:.2f}\"** Storm-P90.  \n"
                    f"Below **10\"**, deep colluvium absorbs most rain; above **10\"**, hillsides are seasonally primed for road slumps and rockfall."
                ),
            )

    # --- Two Clean Operational Charts ---
    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        st.markdown("**Observed Creek Stage vs. Landmarks & Local Rain (Past 72h)**")
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        gdf = (creek_bundle or {}).get("gauge_df", pd.DataFrame())
        ok_df = gdf[(gdf["qc_flag"] == "OK") & gdf["stream_stage_ft"].notna()].copy() if not gdf.empty else pd.DataFrame()
        t_end = pd.Timestamp(now_utc).tz_convert(LOCAL_TZ)
        t_start = t_end - pd.Timedelta(hours=72)
        if not ok_df.empty:
            ok_df["loc"] = pd.to_datetime(ok_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            fig1.add_trace(go.Scatter(x=ok_df["loc"], y=ok_df["stream_stage_ft"], mode="lines+markers",
                                      line=dict(color="#0284c7", width=2.4), name="Observed Stage (ft)"), secondary_y=False)
            stage_top = max(float(ok_df["stream_stage_ft"].max()) + 2.5, 16.5)
        else:
            fig1.add_trace(go.Scatter(x=[t_start, t_end], y=[0.0, 0.0], mode="lines",
                                      line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"), secondary_y=False)
            fig1.add_annotation(x=t_start + pd.Timedelta(hours=36), y=8.5,
                                text="Awaiting footbridge radar telemetry (unsurveyed placeholder datums)",
                                showarrow=False, font=dict(size=12, color="#94a3b8"))
            stage_top = 16.5

        creek_elevated = stage_ft is not None and (
            stage_ft >= 4.5
            or str(s.get("alert_code") or "GREEN").upper() != "GREEN"
            or bool(dam_info.get("active"))
        )
        if creek_elevated:
            fig1.add_shape(type="rect", xref="x domain", x0=0, x1=1, yref="y", y0=5.0, y1=12.5,
                           fillcolor="rgba(245, 158, 11, 0.07)", line_width=0, layer="below")
            fig1.add_shape(type="rect", xref="x domain", x0=0, x1=1, yref="y", y0=12.5, y1=stage_top,
                           fillcolor="rgba(239, 68, 68, 0.11)", line_width=0, layer="below")

        rain1_ceil = 1.0
        if obs_df is not None and not obs_df.empty:
            o72 = obs_df.head(72).copy()
            o72["loc"] = pd.to_datetime(o72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            o72["r_in"] = pd.to_numeric(o72["precip_1hr_mm"], errors="coerce").fillna(0.0) / 25.4
            rain1_ceil = max(1.0, math.ceil(float(o72["r_in"].max()) * 1.25 * 4.0) / 4.0)
            fig1.add_trace(go.Bar(x=o72["loc"], y=o72["r_in"], name="Observed Rain (in/hr)",
                                  marker_color="rgba(16,185,129,0.55)"), secondary_y=True)
        for lm in landmarks:
            fig1.add_hline(y=float(lm["stage_ft"]), line_dash="dot", line_color=lm.get("color", "#64748b"),
                           annotation_text=f"{lm['label'].replace(' (Placeholder)', '')} ({lm['stage_ft']} ft)",
                           annotation_position="top right", annotation_font_size=10, secondary_y=False)
        fig1.update_yaxes(title_text="Stage (ft)", range=[0, stage_top], tickmode="linear", tick0=0, dtick=5, gridcolor=GRID_RGBA, secondary_y=False)
        fig1.update_yaxes(
            title_text="Rain (in/hr)", range=[0, rain1_ceil],
            tickmode="linear", tick0=0.0, dtick=0.25 if rain1_ceil <= 1.5 else 0.5,
            showgrid=False, secondary_y=True,
        )
        fig1.update_layout(height=365, margin=dict(t=32, b=35, l=48, r=48), hovermode="x unified",
                           plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
        st.plotly_chart(fig1, width="stretch")

    with ch_col2:
        st.markdown(f"**Incoming 72h MOS Rain & Freezing Level (72h: {exp72:.2f}\" Exp | {p90_72_storm:.2f}\" P90)**")
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        rain2_ceil = 0.60
        fzl_lo, fzl_hi = 3000.0, 10000.0
        if not fc72.empty:
            fc72["loc"] = pd.to_datetime(fc72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            q_exp = pd.to_numeric(fc72.get("mos_qpf_mm", 0.0), errors="coerce").fillna(0.0) / 25.4
            q_p90 = pd.to_numeric(fc72.get("mos_qpf_p90_mm", 0.0), errors="coerce").fillna(0.0) / 25.4
            rain2_ceil = max(0.60, math.ceil(float(max(q_exp.max(), q_p90.max())) * 1.25 * 5.0) / 5.0)
            fig2.add_trace(go.Bar(x=fc72["loc"], y=q_exp, name="MOS Expected (in/hr)", marker_color="#0284c7"), secondary_y=False)
            fig2.add_trace(go.Scatter(x=fc72["loc"], y=q_p90, mode="lines", line=dict(color="#f97316", width=1.8, dash="dash"),
                                      name="MOS Hourly P90 (in/hr)"), secondary_y=False)
            if "om_freezing_level_m" in fc72.columns and fc72["om_freezing_level_m"].notna().any():
                fzl_ft = (pd.to_numeric(fc72["om_freezing_level_m"], errors="coerce") * FT_PER_M).round(0)
                fzl_lo = min(3000.0, math.floor(float(fzl_ft.min()) / 1000.0) * 1000.0)
                fzl_hi = max(10000.0, math.ceil((float(fzl_ft.max()) + 500.0) / 1000.0) * 1000.0)
                fig2.add_trace(go.Scatter(x=fc72["loc"], y=fzl_ft, mode="lines", line=dict(color="#818cf8", width=2.2),
                                          name="0°C Freezing Level (ft)"), secondary_y=True)
            else:
                fig2.add_trace(go.Scatter(x=[fc72["loc"].iloc[0], fc72["loc"].iloc[-1]], y=[bl["chews_ft"], bl["chews_ft"]],
                                          mode="lines", line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"), secondary_y=True)

        # Shaded Snow/Ice Watch Band (5,039-5,850 ft) + Chews Summit dashed line strictly on y2
        caution_top = bl["chews_ft"] + bl["chews_buf_ft"]
        fig2.add_shape(type="rect", xref="x domain", x0=0, x1=1, yref="y2", y0=bl["chews_ft"], y1=caution_top,
                       fillcolor="rgba(234, 179, 8, 0.11)", line_width=0, layer="below")
        fig2.add_shape(type="line", xref="x domain", x0=0, x1=1, yref="y2", y0=bl["chews_ft"], y1=bl["chews_ft"],
                       line=dict(color="#eab308", width=1.5, dash="dash"))
        fig2.add_annotation(xref="x domain", x=0.01, yref="y2", y=caution_top, xanchor="left", yanchor="bottom",
                            text=f"Chews Snow/Ice Watch ({bl['chews_ft']:,.0f}–{caution_top:,.0f} ft)",
                            showarrow=False, bgcolor="rgba(234, 179, 8, 0.16)",
                            bordercolor="rgba(234, 179, 8, 0.60)", borderwidth=1, borderpad=3,
                            font=dict(size=10, color="#ca9a04"))

        # Heavy 1-hr rain benchmark (0.50 in/hr) on primary rain axis
        fig2.add_shape(type="line", xref="x domain", x0=0, x1=1, yref="y", y0=bl["i60_trig"], y1=bl["i60_trig"],
                       line=dict(color="rgba(239, 68, 68, 0.55)", width=1.1, dash="dot"))
        fig2.add_annotation(xref="x domain", x=0.99, yref="y", y=bl["i60_trig"], xanchor="right", yanchor="bottom",
                            text=f"Heavy Band ({bl['i60_trig']:.2f}\"/hr)",
                            showarrow=False, bgcolor="rgba(239, 68, 68, 0.14)",
                            bordercolor="rgba(239, 68, 68, 0.55)", borderwidth=1, borderpad=3,
                            font=dict(size=10, color="#ef4444"))

        fig2.update_yaxes(
            title_text="Rain (in/hr)", range=[0, round(rain2_ceil, 2)],
            tickmode="linear", tick0=0.0, dtick=0.2 if rain2_ceil <= 1.2 else 0.5,
            gridcolor=GRID_RGBA, secondary_y=False,
        )
        fig2.update_yaxes(
            title_text="Freezing Level (ft MSL)", range=[fzl_lo, fzl_hi],
            tickmode="linear", tick0=2000.0, dtick=1000.0, tickformat=",",
            showgrid=False, secondary_y=True,
        )
        fig2.update_layout(height=365, margin=dict(t=32, b=35, l=48, r=58), hovermode="x unified",
                           plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
        st.plotly_chart(fig2, width="stretch")

    # --- Collapsible Regional Basin Context & Historical Reference ---
    with st.expander("Regional Basin Context & Historical Reference (USGS 11151870 & Storm Benchmarks)", expanded=False):
        col_usgs, col_hist = st.columns([1.05, 1.95])
        usgs = (creek_bundle or {}).get("usgs_11151870") or {}
        u_stage = usgs.get("stage_ft")
        u_cfs = usgs.get("discharge_cfs")
        u_d3 = usgs.get("stage_delta_3h_ft")
        u_pk = usgs.get("stage_peak_72h_ft")
        u_pk_utc = usgs.get("stage_peak_72h_utc")
        u_obs = usgs.get("observed_utc")
        asrc_72h = (creek_bundle or {}).get("asrc1_72h_in")
        asrc_hrs = int((creek_bundle or {}).get("asrc1_obs_hrs") or 0)
        asrc_last = (creek_bundle or {}).get("asrc1_last_utc")

        u_obs_str = ""
        if u_obs:
            try:
                u_obs_str = f" (observed {pd.to_datetime(u_obs, utc=True).tz_convert(LOCAL_TZ).strftime('%H:%M %Z')})"
            except Exception:
                u_obs_str = ""

        pk_line = ""
        if u_pk is not None:
            pk_when = ""
            if u_pk_utc:
                try:
                    dt_pk = pd.to_datetime(u_pk_utc, utc=True).tz_convert(LOCAL_TZ)
                    pk_when = f" ({dt_pk.strftime('%a')} {int(dt_pk.strftime('%I'))} {dt_pk.strftime('%p')})"
                except Exception:
                    pk_when = ""
            pk_line = f"  \n**72h Peak Stage:** {float(u_pk):.2f} ft{pk_when}."

        asrc_line = ""
        if asrc_72h is not None:
            a_when = ""
            if asrc_last:
                try:
                    a_when = f", last {pd.to_datetime(asrc_last, utc=True).tz_convert(LOCAL_TZ).strftime('%H:%M %Z')}"
                except Exception:
                    a_when = ""
            asrc_line = f"  \n**Arroyo Seco RAWS (`ASRC1`, 268 m) 72h Rain:** {float(asrc_72h):.2f}\" ({asrc_hrs}h obs{a_when})."

        sub_parts: List[str] = []
        if u_cfs is not None:
            sub_parts.append(f"{float(u_cfs):,.0f} CFS")
        if u_d3 is not None:
            sub_parts.append(f"3h {float(u_d3):+.2f} ft")
        if asrc_72h is not None:
            win_lbl = f"{asrc_hrs}h" if asrc_hrs < 60 else "72h"
            sub_parts.append(f"ASRC1 {win_lbl} {float(asrc_72h):.2f}\"")
        u_sub = " · ".join(sub_parts) if sub_parts else "Awaiting next hourly USGS refresh"

        with col_usgs:
            st.metric(
                "Arroyo Seco Canyon (USGS 11151870)",
                f"{float(u_stage):.2f} ft" if u_stage is not None else "Pending / Cached",
                u_sub,
                delta_color="off",
                help=(
                    f"Closest active continuous USGS gage — located in Arroyo Seco Canyon just below the Tassajara Creek confluence "
                    f"(~810 ft MSL, ~113 sq mi; USGS name \"near Greenfield\"){u_obs_str}. "
                    f"Lags Tassajara Creek peaks and serves as a broader Santa Lucia / Arroyo Seco Rd basin check."
                    f"{pk_line}{asrc_line}"
                ),
            )
            u_val = float(u_stage) if u_stage is not None else 0.0
            u_tone = "red" if u_val >= 15.0 else ("orange" if u_val >= 13.0 else ("amber" if u_val >= 9.0 else "blue"))
            u_pct = (u_val / 13.0) * 100.0 if u_stage is not None else 0.0
            bar_block = _bar_html(
                u_pct, u_tone,
                f"Stage vs. NWS Action ({u_val:.2f} / 13.0 ft)" if u_stage is not None else "Stage vs. NWS Action (13.0 ft)",
                "Mod 15.0 · Rec 16.34 ft",
            )
            pk_txt = f"{float(u_pk):.2f} ft{pk_when}" if u_pk is not None else "Pending"
            asrc_txt = f"{float(asrc_72h):.2f}\" ({asrc_hrs}h)" if asrc_72h is not None else "Pending"
            ffg_src_lbl = "Live MTR" if ffg_live else "Santa Lucia Baseline"
            st.markdown(
                f'<div class="tzmc-card" style="padding:10px 14px;margin-top:8px;font-size:0.79rem;line-height:1.55;">'
                f'<div style="font-weight:700;margin-bottom:4px;">Basin &amp; Flash Flood Guidance</div>'
                f'{bar_block}'
                f'<div style="margin-top:8px;"><b>72h Peak Stage:</b> {pk_txt}</div>'
                f'<div><b>Arroyo Seco RAWS (ASRC1):</b> {asrc_txt}</div>'
                f'<div><b>CNRFC FFG (1h / 3h / 6h):</b> {ffg_1h:.2f}&quot; / {ffg_3h:.2f}&quot; / {ffg_6h:.2f}&quot; '
                f'<span class="tzmc-muted">({ffg_src_lbl})</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            u_pts = usgs.get("stage_series_72h") or []
            u_df = pd.DataFrame(
                [(r[0], r[1]) for r in u_pts if isinstance(r, (list, tuple)) and len(r) >= 2],
                columns=["ts", "ft"],
            )
            if not u_df.empty:
                u_df["loc"] = pd.to_datetime(u_df["ts"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
                u_df["ft"] = pd.to_numeric(u_df["ft"], errors="coerce")
                u_df = u_df.dropna(subset=["loc", "ft"]).sort_values("loc")
            if len(u_df) >= 2:
                sp_col = {"blue": "#0284c7", "amber": "#ca9a04", "orange": "#ea580c", "red": "#ef4444"}.get(u_tone, "#0284c7")
                sp_fill = {"blue": "rgba(2,132,199,0.14)", "amber": "rgba(234,179,8,0.15)",
                           "orange": "rgba(249,115,22,0.16)", "red": "rgba(239,68,68,0.18)"}.get(u_tone, "rgba(2,132,199,0.14)")
                v_min, v_max = float(u_df["ft"].min()), float(u_df["ft"].max())
                pad = max(0.75, (v_max - v_min) * 0.20)
                y_lo = max(0.0, math.floor((v_min - pad) * 2.0) / 2.0)
                y_hi = math.ceil((v_max + pad) * 2.0) / 2.0
                if v_max >= 9.0:
                    y_hi = max(y_hi, 13.5)
                fig_u = go.Figure(go.Scatter(
                    x=u_df["loc"], y=u_df["ft"], mode="lines", fill="tozeroy", fillcolor=sp_fill,
                    line=dict(color=sp_col, width=2.0),
                    hovertemplate="%{x|%a %I:%M %p}: <b>%{y:.2f} ft</b><extra></extra>",
                ))
                if v_max >= 9.0:
                    fig_u.add_hline(y=13.0, line_dash="dot", line_color="#ea580c",
                                    annotation_text="Action (13 ft)", annotation_position="top left",
                                    annotation_font_size=10)
                fig_u.update_xaxes(tickformat="%b %d", nticks=4, showgrid=False)
                fig_u.update_yaxes(range=[y_lo, y_hi], nticks=4, gridcolor=GRID_RGBA)
                fig_u.update_layout(
                    title=dict(text="Past 72h Arroyo Seco Stage (ft)", font=dict(size=12), x=0.0, y=0.95),
                    height=155, margin=dict(t=26, b=22, l=34, r=10), showlegend=False,
                    hovermode="x", plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_u, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("72h Arroyo Seco stage sparkline populates on the next hourly USGS refresh.")

        with col_hist:
            if hist_storms:
                st.markdown("**Historical Storm Reference Anchors**")
                has_stage = any(hs.get("stage_ft") is not None for hs in hist_storms)
                if has_stage:
                    md_lines = ["| Event | 24h | 72h | Peak | Notes |", "| :--- | :---: | :---: | :---: | :--- |"]
                else:
                    md_lines = ["| Event | 24h | 72h | Notes |", "| :--- | :---: | :---: | :--- |"]
                for hs in hist_storms:
                    ev = str(hs.get("event") or "—")
                    r24 = f"{float(hs['rain_24h_in']):.2f}\"" if hs.get("rain_24h_in") is not None else "—"
                    r72 = f"{float(hs['rain_72h_in']):.2f}\"" if hs.get("rain_72h_in") is not None else "—"
                    note = str(hs.get("note") or "").replace("|", "/")
                    if has_stage:
                        stg = f"{float(hs['stage_ft']):.1f} ft" if hs.get("stage_ft") is not None else "—"
                        md_lines.append(f"| {ev} | {r24} | {r72} | {stg} | {note} |")
                    else:
                        md_lines.append(f"| {ev} | {r24} | {r72} | {note} |")
                st.markdown("\n".join(md_lines))
                st.caption(
                    "Stone Office WeatherLink archive covers 2018–2022 and mid-2025–Dec 2026 "
                    "(Jan 2023–mid-2025 missing; *regional estimate). Creek stage unmeasured prior to footbridge radar install."
                )

    st.markdown(
        '<hr style="margin:14px 0 8px 0;border:none;border-top:1px solid rgba(148,163,184,0.28);">',
        unsafe_allow_html=True,
    )
    st.markdown(
        "**External Reference Links (When WAN Online — Not Scraped):** "
        "[NWS Monterey (MTR) Point Forecast](https://forecast.weather.gov/MapClick.php?lat=36.2337&lon=-121.5501) &bull; "
        "[CW3E Atmospheric River Scale](https://cw3e.ucsd.edu/arscale/) &bull; "
        "[CNRFC River & Flash Flood Guidance](https://www.cnrfc.noaa.gov/) &bull; "
        "[USGS 11151870 Hydrograph](https://waterdata.usgs.gov/monitoring-location/11151870/) &bull; "
        "[NOAA Arroyo Seco nr Greenfield (11151870)](https://water.noaa.gov/gauges/11151870) &bull; "
        "[CNRFC Arroyo Seco Forecast (SOLC1)](https://www.cnrfc.noaa.gov/graphicalRVF.php?id=SOLC1)"
    )


def render_scientific_gauge_calibration(
    creek_bundle: Optional[Dict[str, Any]],
    hydro_bundle: Optional[Dict[str, Any]],
    obs_df: pd.DataFrame,
) -> None:
    """View 3 (Scientific): Stage-vs-Modeled-CFS & Water-vs-Air Temp calibration panel."""
    gdf = (creek_bundle or {}).get("gauge_df", pd.DataFrame())
    ok_rows = gdf[gdf["qc_flag"] == "OK"].copy() if (not gdf.empty and "qc_flag" in gdf.columns) else pd.DataFrame()
    stage_df = ok_rows[ok_rows["stream_stage_ft"].notna()].copy() if (not ok_rows.empty and "stream_stage_ft" in ok_rows.columns) else pd.DataFrame()
    temp_df = ok_rows[ok_rows["water_temp_c"].notna()].copy() if (not ok_rows.empty and "water_temp_c" in ok_rows.columns) else pd.DataFrame()
    has_any = not stage_df.empty or not temp_df.empty

    with st.expander("Physical Stream Gauge Calibration & Ecology Diagnostics (Milesight Stage vs. Modeled CFS)", expanded=has_any):
        if not has_any:
            st.info("Pre-commissioning: Once the Old Bathhouse Footbridge radar (EM410-RDL) and water temperature probe (EM500-PT100) begin reporting, this panel will automatically plot Observed Stage (ft) vs. Modeled Routed Discharge (CFS) for rating-curve calibration, plus Water Temp vs. Air Temp.")
            return
        c1, c2 = st.columns(2)
        with c1:
            if stage_df.empty:
                st.info("Awaiting Old Bathhouse Footbridge radar (EM410-RDL) stage telemetry for rating-curve calibration.")
            else:
                stage_df["loc"] = pd.to_datetime(stage_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
                fig_cal = make_subplots(specs=[[{"secondary_y": True}]])
                fig_cal.add_trace(go.Scatter(x=stage_df["loc"], y=stage_df["stream_stage_ft"], mode="lines+markers",
                                             line=dict(color="#0284c7", width=2.2), name="Observed Stage (ft)"), secondary_y=False)
                h_df = (hydro_bundle or {}).get("hist_hydro_df", pd.DataFrame())
                if not h_df.empty:
                    h72 = h_df.tail(72).copy()
                    h72["loc"] = pd.to_datetime(h72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
                    fig_cal.add_trace(go.Scatter(x=h72["loc"], y=h72["discharge_index_cfs"], mode="lines",
                                                 line=dict(color="#10b981", width=1.8, dash="dash"), name="Modeled Creek Q (CFS)"), secondary_y=True)
                fig_cal.update_yaxes(title_text="Observed Stage (ft)", gridcolor=GRID_RGBA, secondary_y=False)
                fig_cal.update_yaxes(title_text="Modeled Discharge (CFS)", tickmode="auto", showgrid=False, secondary_y=True)
                fig_cal.update_layout(title="Observed Stage vs. Modeled Discharge", height=320, margin=dict(t=42, b=30, l=45, r=45),
                                      hovermode="x unified", plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
                st.plotly_chart(fig_cal, width="stretch")
        with c2:
            if temp_df.empty:
                st.info("Awaiting Old Bathhouse Footbridge PT100 (EM500-PT100) water temperature telemetry.")
            else:
                temp_df["loc"] = pd.to_datetime(temp_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
                fig_eco = go.Figure()
                fig_eco.add_trace(go.Scatter(x=temp_df["loc"], y=temp_df["water_temp_c"], mode="lines",
                                             line=dict(color="#0ea5e9", width=2.2), name="Creek Water Temp (°C)"))
                if obs_df is not None and not obs_df.empty:
                    o72 = obs_df.head(72).copy()
                    o72["loc"] = pd.to_datetime(o72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
                    fig_eco.add_trace(go.Scatter(x=o72["loc"], y=o72["temp_c"], mode="lines",
                                                 line=dict(color="#ea580c", width=1.6, dash="dot"), name="Stone Office Air Temp (°C)"))
                fig_eco.update_yaxes(title_text="Temperature (°C)", gridcolor=GRID_RGBA)
                fig_eco.update_layout(title="Stream Thermal Buffering (Water vs. Air °C)", height=320, margin=dict(t=42, b=30, l=45, r=35),
                                      hovermode="x unified", plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
                st.plotly_chart(fig_eco, width="stretch")
