#!/usr/bin/env python3
"""Read-only creek telemetry loader, Everyday Creek chart, Storm Watch view, and Scientific calibration panel."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

LOCAL_TZ = "America/Los_Angeles"
CHEWS_ELEV_FT = 5039.0
SLIDE_SEASON_MARK_IN = 10.0
FT_PER_M = 3.28084
LANDMARKS_PATH = Path("data/creek_landmarks.json")
PLOT_BG_RGBA = "rgba(148, 163, 184, 0.08)"
GRID_RGBA = "rgba(148, 163, 184, 0.25)"


def _ro_conn(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)


def _oct1_wytd_start_utc(now_utc: datetime) -> str:
    loc = now_utc.astimezone(ZoneInfo(LOCAL_TZ))
    wy_year = loc.year if loc.month >= 10 else loc.year - 1
    return datetime(wy_year, 10, 1, 0, 0, 0, tzinfo=ZoneInfo(LOCAL_TZ)).astimezone(timezone.utc).isoformat()


def load_creek_and_ops_context(db_path: str, now_hour_utc: datetime) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "landmarks_cfg": {}, "gauge_df": pd.DataFrame(), "latest_ok": None,
        "wytd_in": 0.0, "wytd_obs_hrs": 0, "state": {},
        "nws_alerts": [], "usgs_11151870": None, "cnrfc_ffg": None,
        "debris_anomaly": {"active": False},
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
    return out


def _age_minutes(iso_ts: Optional[str], now_utc: datetime) -> Optional[float]:
    if not iso_ts:
        return None
    try:
        return max(0.0, (now_utc - pd.to_datetime(iso_ts, utc=True).to_pydatetime()).total_seconds() / 60.0)
    except Exception:
        return None


def render_everyday_creek_section(
    creek_bundle: Optional[Dict[str, Any]],
    hydro_bundle: Optional[Dict[str, Any]],
    obs_df: pd.DataFrame,
    now_hour_utc: datetime,
) -> None:
    """View 1 (Everyday): Creek Height & Water Temperature cards + 72-hour graphic."""
    st.subheader("Tassajara Creek Height & Water Temperature (Past 72 Hours)")
    cb = creek_bundle or {}
    latest_ok = cb.get("latest_ok")
    gdf = cb.get("gauge_df", pd.DataFrame())
    landmarks = (cb.get("landmarks_cfg") or {}).get("landmarks", [])
    s = (hydro_bundle or {}).get("summary", {})
    rain_24_in = float(s.get("precip_24hr_in", 0.0))
    api_in = float(s.get("api_in", 0.0))
    wytd_in = float(cb.get("wytd_in", 0.0))

    if latest_ok is None:
        soil_lbl = (
            "Dry Canyon Soil" if api_in < 1.0
            else ("Damp / Wetting Soil" if api_in < 2.0
                  else ("Saturated Soil — Quick Creek Response" if api_in >= 3.5 else "Moist Soil"))
        )
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Creek Height (Footbridge)", "Pre-Commissioning", "Awaiting Old Bathhouse mount",
            delta_color="off",
            help="Live creek water level measured by the 60 GHz non-contact radar mounted on the Old Bathhouse Footbridge (updates every 15 min; every 5 min during storms).",
        )
        c2.metric(
            "Catchment Soil Condition", soil_lbl, f"Past 24h Stone Office Rain: {rain_24_in:.2f} in",
            delta_color="off",
            help="Plain-language summary of how wet the surrounding canyon hillsides are based on the past 30 days of rainfall.",
        )
        c3.metric(
            "Water-Year Rain (Since Oct 1)", f"{wytd_in:.2f} in", f"Slide-season mark: {SLIDE_SEASON_MARK_IN:.0f} in",
            delta_color="off",
            help="Total rainfall measured at the Stone Office since October 1. In the Santa Lucia Mountains, ~10 inches typically primes hillsides for winter slides and faster creek response.",
        )
    else:
        stage_ft = float(latest_ok.get("stream_stage_ft") or 0.0)
        rise_ft_hr = float(latest_ok.get("rate_of_rise_m_hr") or 0.0) * FT_PER_M
        wtemp_c = latest_ok.get("water_temp_c")
        wtemp_str = f"{(float(wtemp_c) * 9.0 / 5.0 + 32.0):.1f} °F ({float(wtemp_c):.1f} °C)" if pd.notna(wtemp_c) else "Awaiting PT100"
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Observed Creek Height", f"{stage_ft:.2f} ft", f"Trend: {rise_ft_hr:+.2f} ft/hr",
            delta_color="off",
            help="Observed water height at the Old Bathhouse Footbridge (15-min baseline; 5-min during rising water).",
        )
        c2.metric(
            "Creek Water Temperature", wtemp_str, "PT100 Probe (15-min)",
            delta_color="off",
            help="Direct Tassajara Creek water temperature from the submerged PT100 probe at the Old Bathhouse Footbridge.",
        )
        c3.metric(
            "Stone Office Rain (Past 24h)", f"{rain_24_in:.2f} in", f"Oct 1 WYTD: {wytd_in:.2f} in",
            delta_color="off",
            help="Rolling 24-hour rainfall at the Stone Office alongside cumulative Water-Year rainfall since October 1.",
        )

    # Always render a clean 72-hour chart (shows live Stage + Water Temp once online, or 72h rain + awaiting frame pre-commissioning)
    ok_df = gdf[(gdf["qc_flag"] == "OK") & gdf["stream_stage_ft"].notna()].copy() if not gdf.empty else pd.DataFrame()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if not ok_df.empty:
        ok_df["valid_local"] = pd.to_datetime(ok_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        fig.add_trace(
            go.Scatter(
                x=ok_df["valid_local"], y=ok_df["stream_stage_ft"], mode="lines+markers",
                fill="tozeroy", fillcolor="rgba(2, 132, 199, 0.12)",
                line=dict(color="#0284c7", width=2.5), marker=dict(size=4), name="Creek Height (ft)",
            ),
            secondary_y=False,
        )
        if ok_df["water_temp_c"].notna().any():
            wt_f = (pd.to_numeric(ok_df["water_temp_c"], errors="coerce") * 9.0 / 5.0 + 32.0).round(1)
            fig.add_trace(
                go.Scatter(
                    x=ok_df["valid_local"], y=wt_f, mode="lines",
                    line=dict(color="#ea580c", width=2.0, dash="dot"), name="Water Temp (°F)",
                ),
                secondary_y=True,
            )
        max_stage = max(float(ok_df["stream_stage_ft"].max()), 1.0)
        y_top = max(max_stage + 2.0, 5.5)
        for lm in landmarks:
            lm_ft = float(lm.get("stage_ft") or 0.0)
            if lm_ft <= y_top:
                fig.add_hline(
                    y=lm_ft, line_dash="dot", line_color=lm.get("color", "#64748b"),
                    annotation_text=f"{lm['label']} ({lm_ft:.1f} ft)", annotation_position="top left",
                    secondary_y=False,
                )
        fig.update_yaxes(title_text="Creek Height (ft)", range=[0, y_top], gridcolor=GRID_RGBA, secondary_y=False)
        fig.update_yaxes(title_text="Water Temp (°F)", showgrid=False, secondary_y=True)
    else:
        t_end = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ)
        t_start = t_end - pd.Timedelta(hours=72)
        fig.add_trace(
            go.Scatter(x=[t_start, t_end], y=[0.0, 0.0], mode="lines", line=dict(color="rgba(0,0,0,0)"),
                       showlegend=False, hoverinfo="skip"),
            secondary_y=False,
        )
        if obs_df is not None and not obs_df.empty:
            o72 = obs_df.head(72).copy()
            o72["loc"] = pd.to_datetime(o72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            o72["r_in"] = pd.to_numeric(o72["precip_1hr_mm"], errors="coerce").fillna(0.0) / 25.4
            max_r = max(0.15, float(o72["r_in"].max()) * 1.35)
            fig.add_trace(
                go.Bar(x=o72["loc"], y=o72["r_in"], name="Stone Office Rain (in/hr)",
                       marker_color="rgba(16, 185, 129, 0.55)"),
                secondary_y=True,
            )
        else:
            max_r = 0.15
        fig.add_annotation(
            x=t_start + pd.Timedelta(hours=36), y=3.0,
            text="Awaiting Old Bathhouse Footbridge radar & water temp sensors (past 72h local rain shown)",
            showarrow=False, font=dict(size=12, color="#94a3b8"),
        )
        fig.update_yaxes(title_text="Creek Height (ft)", range=[0, 6], gridcolor=GRID_RGBA, secondary_y=False)
        fig.update_yaxes(title_text="Local Rain (in/hr)", range=[0, max_r], showgrid=False, secondary_y=True)

    fig.update_layout(
        height=310, margin=dict(t=32, b=35, l=48, r=48), hovermode="x unified",
        plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    st.plotly_chart(fig, width="stretch")


def render_emergency_ops_view(
    obs_df: pd.DataFrame,
    future_fc_df: pd.DataFrame,
    ref_dict: Dict[str, Any],
    hydro_bundle: Dict[str, Any],
    creek_bundle: Dict[str, Any],
    now_utc: datetime,
) -> None:
    """View 2 (Storm Watch / ?view=ops): Factual Creek & Road Conditions Board."""
    st.markdown(
        '<div style="border-bottom:1px solid rgba(148,163,184,0.35);padding-bottom:6px;margin-bottom:10px;">'
        '<h2 style="margin:0;">Tassajara Storm Watch — Creek &amp; Road Conditions</h2>'
        '<div class="tzmc-muted" style="font-size:0.82rem;">Real-time hydrological &amp; storm telemetry &bull; '
        f'Updated {now_utc.astimezone(ZoneInfo(LOCAL_TZ)).strftime("%Y-%m-%d %H:%M %Z")}</div></div>',
        unsafe_allow_html=True,
    )

    state = creek_bundle.get("state") or {}
    latest_ok = creek_bundle.get("latest_ok")
    cfg = creek_bundle.get("landmarks_cfg") or {}
    landmarks = cfg.get("landmarks") or []
    hist_storms = cfg.get("historical_storms") or []
    s = (hydro_bundle or {}).get("summary") or {}

    radar_ts = (state.get("creek_radar_last_utc") or {}).get("text") or (latest_ok.get("valid_time_utc") if latest_ok else None)
    radar_age = _age_minutes(radar_ts, now_utc)
    if radar_age is None:
        radar_pill = "Creek Radar: Not Yet Reporting"
    elif radar_age > 30.0:
        radar_pill = f"Creek Radar: Stale ({radar_age:.0f}m since last uplink)"
    else:
        radar_pill = f"Creek Radar: Live ({radar_age:.0f}m ago)"

    wx_src = (state.get("stone_office_telemetry_source") or {}).get("text") or "WL_CLOUD"
    wx_lbl = "Local LAN (6555)" if "LAN" in wx_src else "Cloud API"
    obs_age = _age_minutes(str(obs_df.iloc[0]["valid_time_utc"]) if not obs_df.empty else None, now_utc)
    wx_pill = f"Stone Office WX: {wx_lbl}" + (f" ({obs_age:.0f}m)" if obs_age is not None else "")
    ch_on = bool(ref_dict.get("CHWC1", {}).get("online"))
    vt_on = bool(ref_dict.get("VTCC1", {}).get("online"))
    crest_pill = f"Crest Gauges: CHWC1 {'Live' if ch_on else 'Stale'} / VTCC1 {'Live' if vt_on else 'Stale'}"
    fc_mode = (state.get("forecast_fetch_mode") or {}).get("text") or "LIVE"
    fc_pill = f"Forecasts: {'Offline Cache' if fc_mode == 'OFFLINE_CACHE' else 'Live NWP/MOS'}"

    st.markdown(
        '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">'
        + "".join(f'<span class="tzmc-pill">{p}</span>' for p in (radar_pill, wx_pill, crest_pill, fc_pill))
        + "</div>",
        unsafe_allow_html=True,
    )
    if radar_age is not None and radar_age > 30.0:
        st.info(f"Telemetry notice: No creek radar uplink received in {radar_age:.0f} minutes (>30 min threshold).")

    nws_alerts = creek_bundle.get("nws_alerts") or []
    if nws_alerts:
        for al in nws_alerts:
            st.warning(f"**Official NWS Monterey (`MTR`) — {al.get('event')}:** {al.get('headline')}")
    else:
        st.caption("Official NWS Monterey (`MTR`) Active Alerts for Tassajara point: None active (or cached offline).")

    # --- Section 1: Creek Corridor Nowcast (Now–6h) ---
    st.markdown("### Creek Corridor Nowcast (Now–6h)")
    dam_info = creek_bundle.get("debris_anomaly") or {}
    if dam_info.get("active"):
        st.warning(
            f"**Observed Stage-Drop Anomaly (2-Sample Confirmed):** Stage fell by "
            f"**{dam_info.get('drop_ft', 0.0):.2f} ft** within 15–30 min during active rain "
            f"(detected {dam_info.get('detected_utc', '')}). Consistent with potential upstream debris impoundment or sensor obstruction."
        )

    a1, a2, a3, a4 = st.columns([1.2, 1.2, 1.2, 1.4])
    stage_ft = float(latest_ok["stream_stage_ft"]) if latest_ok and pd.notna(latest_ok.get("stream_stage_ft")) else None
    rise_ft_hr = float(latest_ok.get("rate_of_rise_m_hr") or 0.0) * FT_PER_M if latest_ok else None
    low_chord_ft = next((float(lm["stage_ft"]) for lm in landmarks if lm.get("id") == "bridge_low_chord"), 12.5)
    clearance_ft = (low_chord_ft - stage_ft) if stage_ft is not None else None
    i15_in = float((state.get("stone_office_i15_mm") or {}).get("num") or 0.0) / 25.4
    i60_in = float((state.get("stone_office_i60_mm") or {}).get("num") or 0.0) / 25.4
    ch_r = float(ref_dict.get("CHWC1", {}).get("precip_1hr_mm") or 0.0) / 25.4
    vt_r = float(ref_dict.get("VTCC1", {}).get("precip_1hr_mm") or 0.0) / 25.4

    a1.metric(
        "Observed Stage (Footbridge)", f"{stage_ft:.2f} ft" if stage_ft is not None else "Pending",
        f"Clearance to Low Chord: {clearance_ft:.1f} ft" if clearance_ft is not None else "Placeholder datum",
        delta_color="off",
        help="Water height above creek datum measured by the 60 GHz radar on the Old Bathhouse Footbridge, plus vertical clearance below the bridge low chord.",
    )
    a2.metric(
        "Stage Trend (dH/dt)", f"{rise_ft_hr:+.2f} ft/hr" if rise_ft_hr is not None else "Pending",
        f"Debris-Dam Drop Flag: {'ACTIVE' if dam_info.get('active') else 'None'}",
        delta_color="off",
        help="Rate of creek rise or fall (ft/hr). Also monitors for abrupt >= 0.5 ft drops over 15–30 min during active rain (possible upstream woody debris dam).",
    )
    a3.metric(
        "Short-Term Rain (I15 / I60)", f"{i15_in:.2f}\" / {i60_in:.2f}\"",
        f"Crest 1h: CHWC1 {ch_r:.2f}\" | VTCC1 {vt_r:.2f}\"",
        delta_color="off",
        help="Rolling 15-minute (I15) and 60-minute (I60) Stone Office rain intensity alongside live headwater ridge gauges at Chews Ridge (CHWC1) and Ventana Cone (VTCC1).",
    )
    with a4:
        st.markdown(
            '<div class="tzmc-card" style="padding:10px 12px;font-size:0.80rem;min-height:84px;" '
            'title="Reserved slot for a local LAN snapshot from the Reolink Altas camera aimed at the Old Bathhouse Footbridge for visual debris verification.">'
            '<b>Footbridge Visual Verification Slot</b> <span style="opacity:0.65;cursor:help;">&#9432;</span><br>'
            '<span class="tzmc-muted">Reserved for local Reolink Altas camera snapshot (offline LAN).</span></div>',
            unsafe_allow_html=True,
        )

    # --- Section 2: Road, Ridge & Incoming Storm Horizon (6–72h) ---
    st.markdown("### Road, Ridge & Incoming Storm Horizon (6–72h)")
    fc72 = future_fc_df.head(72).copy() if not future_fc_df.empty else pd.DataFrame()
    def _sum_in(df_s: pd.DataFrame, col: str, hrs: int) -> float:
        if df_s.empty or col not in df_s.columns:
            return 0.0
        return round(float(pd.to_numeric(df_s.head(hrs)[col], errors="coerce").fillna(0.0).sum()) / 25.4, 2)

    exp6, exp24, exp72 = _sum_in(fc72, "mos_qpf_mm", 6), _sum_in(fc72, "mos_qpf_mm", 24), _sum_in(fc72, "mos_qpf_mm", 72)
    p90_6, p90_24, p90_72 = _sum_in(fc72, "mos_qpf_p90_mm", 6), _sum_in(fc72, "mos_qpf_p90_mm", 24), _sum_in(fc72, "mos_qpf_p90_mm", 72)
    ch72 = _sum_in(fc72, "chews_qpf_mean_mm", 72)

    fzl_min_ft = None
    if not fc72.empty and "om_freezing_level_m" in fc72.columns:
        fzl_s = pd.to_numeric(fc72["om_freezing_level_m"], errors="coerce").dropna()
        if not fzl_s.empty:
            fzl_min_ft = round(float(fzl_s.min()) * FT_PER_M, 0)
    fzl_sub = (
        f"Chews ({CHEWS_ELEV_FT:,.0f} ft): {'At/Below Summit' if fzl_min_ft <= CHEWS_ELEV_FT else 'Above Summit'}"
        if fzl_min_ft is not None else f"Awaiting next NWP run (Chews: {CHEWS_ELEV_FT:,.0f} ft)"
    )

    wet_window = "Dry through 72h"
    if not fc72.empty and "mos_qpf_mm" in fc72.columns:
        wet_rows = fc72[pd.to_numeric(fc72["mos_qpf_mm"], errors="coerce").fillna(0.0) >= 0.254]
        if not wet_rows.empty:
            t0 = pd.to_datetime(wet_rows.iloc[0]["valid_time_utc"], utc=True).tz_convert(LOCAL_TZ).strftime("%a %Hh")
            t1 = pd.to_datetime(wet_rows.iloc[-1]["valid_time_utc"], utc=True).tz_convert(LOCAL_TZ).strftime("%a %Hh")
            wet_window = f"{t0}–{t1}"

    b1, b2, b3, b4 = st.columns(4)
    b1.metric(
        "Stone Office MOS Rain (6h / 24h / 72h)", f"{exp6:.2f}\" / {exp24:.2f}\" / {exp72:.2f}\"",
        f"P90: {p90_6:.2f}\" / {p90_24:.2f}\" / {p90_72:.2f}\" | Chews 72h: {ch72:.2f}\"",
        delta_color="off",
        help="Expected (P50) and high-end (P90) MOS rainfall totals over the next 6, 24, and 72 hours at Stone Office, plus 72-hour mean forecast rain at Chews Ridge.",
    )
    b2.metric(
        "Min 72h Freezing Level vs Chews", f"{fzl_min_ft:,.0f} ft" if fzl_min_ft is not None else "Pending",
        fzl_sub, delta_color="off",
        help="Lowest forecast 0°C freezing-level altitude over the next 72 hours compared against Chews Ridge summit (5,039 ft) to assess snow/ice risk on Tassajara Road.",
    )
    b3.metric(
        "Recent Rain (24h / 72h) & 30d API", f"{s.get('precip_24hr_in', 0.0):.2f}\" / {s.get('precip_72hr_in', 0.0):.2f}\"",
        f"API: {s.get('api_in', 0.0):.2f}\" | Wet: {wet_window}", delta_color="off",
        help="Observed Stone Office rain over the past 24 and 72 hours, 30-day decayed Antecedent Precipitation Index (API), and the upcoming 72-hour wet timing window.",
    )
    wytd = float(creek_bundle.get("wytd_in", 0.0))
    b4.metric(
        "Oct 1 WYTD vs 10\" Slide Mark", f"{wytd:.2f} / {SLIDE_SEASON_MARK_IN:.1f} in",
        f"{'Above' if wytd >= SLIDE_SEASON_MARK_IN else 'Below'} 10.0 in regional priming mark", delta_color="off",
        help="Cumulative Stone Office rainfall since October 1 compared against the regional 10-inch hillslope saturation benchmark for shallow slides and road slumps.",
    )

    # --- Two Clean Operational Charts (Explicitly Anchored Dual Axes) ---
    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        st.markdown("**Observed Creek Stage vs. Landmarks & Local Rain (Past 72h)**")
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        gdf = creek_bundle.get("gauge_df", pd.DataFrame())
        ok_df = gdf[(gdf["qc_flag"] == "OK") & gdf["stream_stage_ft"].notna()].copy() if not gdf.empty else pd.DataFrame()
        t_end = pd.Timestamp(now_utc).tz_convert(LOCAL_TZ)
        t_start = t_end - pd.Timedelta(hours=72)
        if not ok_df.empty:
            ok_df["loc"] = pd.to_datetime(ok_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            fig1.add_trace(go.Scatter(x=ok_df["loc"], y=ok_df["stream_stage_ft"], mode="lines+markers",
                                      line=dict(color="#0284c7", width=2.4), name="Observed Stage (ft)"), secondary_y=False)
            stage_top = max(float(ok_df["stream_stage_ft"].max()) + 2.0, 15.5)
        else:
            fig1.add_trace(go.Scatter(x=[t_start, t_end], y=[0.0, 0.0], mode="lines",
                                      line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"), secondary_y=False)
            fig1.add_annotation(x=t_start + pd.Timedelta(hours=36), y=8.0,
                                text="Awaiting footbridge radar telemetry", showarrow=False, font=dict(size=12, color="#94a3b8"))
            stage_top = 15.5
        max_r1 = 0.15
        if not obs_df.empty:
            o72 = obs_df.head(72).copy()
            o72["loc"] = pd.to_datetime(o72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            o72["r_in"] = pd.to_numeric(o72["precip_1hr_mm"], errors="coerce").fillna(0.0) / 25.4
            max_r1 = max(0.15, float(o72["r_in"].max()) * 1.35)
            fig1.add_trace(go.Bar(x=o72["loc"], y=o72["r_in"], name="Observed Rain (in/hr)",
                                  marker_color="rgba(16,185,129,0.55)"), secondary_y=True)
        for lm in landmarks:
            fig1.add_hline(y=float(lm["stage_ft"]), line_dash="dot", line_color=lm.get("color", "#64748b"),
                           annotation_text=f"{lm['label'].replace(' (Placeholder)', '')} ({lm['stage_ft']} ft)",
                           annotation_position="top left", secondary_y=False)
        fig1.update_yaxes(title_text="Stage (ft)", range=[0, stage_top], gridcolor=GRID_RGBA, secondary_y=False)
        fig1.update_yaxes(title_text="Rain (in/hr)", range=[0, max_r1], showgrid=False, secondary_y=True)
        fig1.update_layout(height=360, margin=dict(t=32, b=35, l=48, r=48), hovermode="x unified",
                           plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
        st.plotly_chart(fig1, width="stretch")

    with ch_col2:
        st.markdown("**Incoming 72h MOS Rain (Expected / P90) & Freezing Level**")
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        max_r2 = 0.20
        has_fzl = False
        if not fc72.empty:
            fc72["loc"] = pd.to_datetime(fc72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            q_exp = pd.to_numeric(fc72.get("mos_qpf_mm", 0.0), errors="coerce").fillna(0.0) / 25.4
            q_p90 = pd.to_numeric(fc72.get("mos_qpf_p90_mm", 0.0), errors="coerce").fillna(0.0) / 25.4
            max_r2 = max(0.20, float(max(q_exp.max(), q_p90.max())) * 1.30)
            fig2.add_trace(go.Bar(x=fc72["loc"], y=q_exp, name="MOS Expected Rain (in/hr)", marker_color="#0284c7"), secondary_y=False)
            fig2.add_trace(go.Scatter(x=fc72["loc"], y=q_p90, mode="lines", line=dict(color="#c2410c", width=1.8, dash="dash"),
                                      name="MOS P90 Rain (in/hr)"), secondary_y=False)
            if "om_freezing_level_m" in fc72.columns and fc72["om_freezing_level_m"].notna().any():
                has_fzl = True
                fzl_ft = (pd.to_numeric(fc72["om_freezing_level_m"], errors="coerce") * FT_PER_M).round(0)
                fig2.add_trace(go.Scatter(x=fc72["loc"], y=fzl_ft, mode="lines", line=dict(color="#818cf8", width=2.2),
                                          name="0°C Freezing Level (ft)"), secondary_y=True)
            else:
                # Anchor secondary_y so Chews Ridge hline stays strictly on the right elevation axis
                fig2.add_trace(go.Scatter(x=[fc72["loc"].iloc[0], fc72["loc"].iloc[-1]], y=[CHEWS_ELEV_FT, CHEWS_ELEV_FT],
                                          mode="lines", line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"), secondary_y=True)
        fig2.add_hline(y=CHEWS_ELEV_FT, line_dash="dot", line_color="#818cf8",
                       annotation_text="Chews Ridge Summit (5,039 ft)", annotation_position="top right", secondary_y=True)
        fig2.update_yaxes(title_text="Rain (in/hr)", range=[0, round(max_r2, 2)], gridcolor=GRID_RGBA, secondary_y=False)
        fig2.update_yaxes(title_text="Freezing Level (ft MSL)", range=[2000, 12000] if not has_fzl else None,
                          showgrid=False, secondary_y=True)
        fig2.update_layout(height=360, margin=dict(t=32, b=35, l=48, r=52), hovermode="x unified",
                           plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
        st.plotly_chart(fig2, width="stretch")

    # --- Collapsible Regional Context & Historical Reference Strip ---
    with st.expander("Regional Context: Downstream USGS 11151870, CNRFC FFG, Water Temp & External Links", expanded=False):
        r1, r2, r3 = st.columns(3)
        usgs = creek_bundle.get("usgs_11151870") or {}
        r1.metric(
            "USGS 11151870 (Arroyo Seco Downstream)",
            f"{usgs.get('stage_ft')} ft" if usgs.get("stage_ft") is not None else "Pending / Cached",
            "Action 13 ft | Mod 15 ft | Rec 16.34 ft", delta_color="off",
            help="Downstream regional context from USGS 11151870 (Arroyo Seco near Greenfield) via the modernized USGS OGC Water Data API.",
        )
        ffg = creek_bundle.get("cnrfc_ffg") or {}
        ffg_str = f"{ffg.get('ffg_1h_in','--')} / {ffg.get('ffg_3h_in','--')} / {ffg.get('ffg_6h_in','--')} in" if ffg.get("status") == "OK" else "NoData / Cached"
        r2.metric(
            "CNRFC Gridded FFG (1h / 3h / 6h)", ffg_str, f"Status: {ffg.get('status', 'Unfetched')}",
            delta_color="off",
            help="Daily cached California-Nevada River Forecast Center Flash Flood Guidance (1h, 3h, and 6h rainfall needed for flash flooding).",
        )
        wt_c = latest_ok.get("water_temp_c") if latest_ok else None
        r3.metric(
            "Footbridge PT100 Water Temp",
            f"{float(wt_c):.1f} °C ({float(wt_c)*9/5+32:.1f} °F)" if pd.notna(wt_c) else "Awaiting PT100",
            f"Battery: {latest_ok.get('battery_v')} V" if latest_ok and latest_ok.get("battery_v") else "15-min LoRaWAN",
            delta_color="off",
            help="Direct Tassajara Creek water temperature and battery health from the Milesight EM500-PT100 sensor.",
        )
        if hist_storms:
            st.markdown("**Historical Storm Reference Anchors (`data/creek_landmarks.json`):**")
            h_df = pd.DataFrame(hist_storms).rename(columns={
                "event": "Historical Event", "rain_24h_in": "24h Rain (in)",
                "rain_72h_in": "72h Rain (in)", "stage_ft": "Peak Stage (ft)", "note": "Reference Notes",
            })
            if "Peak Stage (ft)" in h_df.columns:
                h_df["Peak Stage (ft)"] = h_df["Peak Stage (ft)"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "—")
            st.dataframe(h_df, width="stretch", hide_index=True)
        st.markdown(
            "**External Reference Links (When WAN Online — Not Scraped):** "
            "[NWS Monterey (MTR) Point Forecast](https://forecast.weather.gov/MapClick.php?lat=36.2337&lon=-121.5501) &bull; "
            "[CW3E Atmospheric River Scale](https://cw3e.ucsd.edu/arscale/) &bull; "
            "[USGS 11151870 Arroyo Seco Hydrograph](https://waterdata.usgs.gov/monitoring-location/11151870/) &bull; "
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
    ok_df = gdf[(gdf["qc_flag"] == "OK") & gdf["stream_stage_ft"].notna()].copy() if not gdf.empty else pd.DataFrame()
    with st.expander("Physical Stream Gauge Calibration & Ecology Diagnostics (Milesight Stage vs. Modeled CFS)", expanded=not ok_df.empty):
        if ok_df.empty:
            st.info("Pre-commissioning: Once the Old Bathhouse Footbridge radar (EM410-RDL) and water temperature probe (EM500-PT100) begin reporting, this panel will automatically plot Observed Stage (ft) vs. Modeled Routed Discharge (CFS) for rating-curve calibration, plus Water Temp vs. Air Temp.")
            return
        ok_df["loc"] = pd.to_datetime(ok_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        c1, c2 = st.columns(2)
        with c1:
            fig_cal = make_subplots(specs=[[{"secondary_y": True}]])
            fig_cal.add_trace(go.Scatter(x=ok_df["loc"], y=ok_df["stream_stage_ft"], mode="lines+markers",
                                         line=dict(color="#0284c7", width=2.2), name="Observed Stage (ft)"), secondary_y=False)
            h_df = (hydro_bundle or {}).get("hist_hydro_df", pd.DataFrame())
            if not h_df.empty:
                h72 = h_df.tail(72).copy()
                h72["loc"] = pd.to_datetime(h72["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
                fig_cal.add_trace(go.Scatter(x=h72["loc"], y=h72["discharge_index_cfs"], mode="lines",
                                             line=dict(color="#10b981", width=1.8, dash="dash"), name="Modeled Creek Q (CFS)"), secondary_y=True)
            fig_cal.update_yaxes(title_text="Observed Stage (ft)", gridcolor=GRID_RGBA, secondary_y=False)
            fig_cal.update_yaxes(title_text="Modeled Discharge (CFS)", showgrid=False, secondary_y=True)
            fig_cal.update_layout(title="Observed Stage vs. Modeled Discharge", height=320, margin=dict(t=42, b=30, l=45, r=45),
                                  hovermode="x unified", plot_bgcolor=PLOT_BG_RGBA, paper_bgcolor="rgba(0,0,0,0)",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0))
            st.plotly_chart(fig_cal, width="stretch")
        with c2:
            fig_eco = go.Figure()
            if ok_df["water_temp_c"].notna().any():
                fig_eco.add_trace(go.Scatter(x=ok_df["loc"], y=ok_df["water_temp_c"], mode="lines",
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
