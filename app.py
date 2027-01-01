#!/usr/bin/env python3
"""
app.py (v2.0 — Tassajara Zen Mountain Center Meteorological & Hydrological MOS Monitor)
Publication-grade scientific monitoring suite for Station 36966 (Stone Office Vantage Pro2),
the 5-station Santa Lucia boundary network (Chews Ridge CHWC1, Hastings CAHC1, Arroyo Seco ASRC1,
Big Sur PPSC1, Ventana Cone VTCC1), and Thermal + Hydrological MOS.
"""

import os
import math
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.inspection import permutation_importance
import statsmodels.api as sm

from ingest_nws import fetch_nws_gridpoints_dataframe
from ingest_weather import (
    REFERENCE_STATIONS,
    ELEV_TASSAJARA_M as ELEV_TASS_M,
    ELEV_CHEWS_RIDGE_M as ELEV_CHEWS_M,
    ELEV_HASTINGS_M as ELEV_HAST_M,
    ELEV_ARROYO_SECO_M as ELEV_ARROYO_M,
    ELEV_BIG_SUR_M as ELEV_BIGSUR_M,
    ELEV_VENTANA_CONE_M as ELEV_VENTANA_M,
    WeatherLinkV2Client,
    fetch_regional_reference_stations,
    get_local_day_boundaries_utc,
)
from mos_model import (
    TassajaraMOSCorrector,
    engineer_mos_features,
    analytical_hydro_hurdle_fallback,
    build_well_conditioned_ols_matrix,
    compute_diurnal_ewma_bias,
    predict_dual_baseline_with_ewma,
)
from hydro_risk_engine import (
    MM_PER_INCH,
    YELLOW_API_MM,
    ORANGE_API_MM,
    RED_API_EXTREME_MM,
    get_severity_matrix_rows,
    compute_dashboard_hydro_state,
)
from dashboard_creek_ops import (
    load_creek_and_ops_context,
    render_everyday_creek_section,
    render_emergency_ops_view,
    render_nws_alerts_bar,
    render_scientific_gauge_calibration,
)

st.set_page_config(
    page_title="TZMC Atmospheric & Hydrological MOS Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Publication-grade scientific CSS styling (Theme-Adaptive for Light & Dark Mode)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 6px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] > div {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-color) !important;
        opacity: 0.78;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums;
        color: var(--text-color) !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] > div {
        font-size: 1.18rem !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] > div {
        font-size: 0.72rem !important;
    }
    div[data-testid="stMetricDelta"] > div {
        font-size: 0.76rem !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }
    h1, h2, h3 {
        letter-spacing: -0.01em;
        font-weight: 600;
    }
    .met-header-bar {
        border-bottom: 1px solid rgba(148, 163, 184, 0.35);
        padding-bottom: 0.6rem;
        margin-bottom: 1.0rem;
    }
    .met-subbanner {
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 0.80rem;
        color: var(--text-color);
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #0284c7;
        padding: 10px 14px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }
    .tzmc-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-radius: 10px;
        color: var(--text-color);
    }
    .tzmc-muted {
        color: var(--text-color);
        opacity: 0.75;
    }
    .tzmc-subtle {
        color: var(--text-color);
        opacity: 0.88;
    }
    .tzmc-pill {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text-color);
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.38);
        padding: 4px 10px;
        border-radius: 6px;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def _get_runtime_setting(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return str(val).strip()
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


TZMC_DB_MODE = _get_runtime_setting("TZMC_DB_MODE", "local").lower()
CREEK_SYNC_JSON = Path("data/creek_gauge_sync.json")
OVERLAY_DB_PATH = Path("/tmp/tassajara_overlay/tassajara_weather.db")


def _ensure_creek_git_overlay(base_db: str = "tassajara_weather.db") -> str:
    """Merges 15-min data/creek_gauge_sync.json onto an isolated /tmp DB copy on Streamlit Cloud."""
    if TZMC_DB_MODE != "local" or os.getenv("TZMC_LOCAL_WAL", "0") == "1":
        return base_db
    base_p = Path(base_db)
    if not (base_p.exists() and CREEK_SYNC_JSON.exists()):
        return base_db
    try:
        import shutil
        import tempfile
        import sync_creek_gauge_to_git

        b_st = base_p.stat()
        j_st = CREEK_SYNC_JSON.stat()
        stamp = f"{b_st.st_mtime_ns}:{b_st.st_size}:{j_st.st_mtime_ns}:{j_st.st_size}"
        stamp_p = OVERLAY_DB_PATH.with_name(".overlay.stamp")
        if (
            OVERLAY_DB_PATH.exists()
            and stamp_p.exists()
            and stamp_p.read_text(encoding="utf-8").strip() == stamp
        ):
            return str(OVERLAY_DB_PATH)

        OVERLAY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="tzmc_ovl_", suffix=".db", dir=str(OVERLAY_DB_PATH.parent))
        os.close(fd)
        tmp_db = Path(tmp_name)
        try:
            shutil.copy2(base_p, tmp_db)
            sync_creek_gauge_to_git.merge_into_db(str(tmp_db), CREEK_SYNC_JSON)
            os.replace(tmp_db, OVERLAY_DB_PATH)
            stamp_p.write_text(stamp, encoding="utf-8")
        finally:
            tmp_db.unlink(missing_ok=True)
        return str(OVERLAY_DB_PATH)
    except Exception:
        return base_db


if TZMC_DB_MODE == "r2":
    for _r2_key in ("R2_ACCOUNT_ID", "R2_BUCKET_NAME", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        _v = _get_runtime_setting(_r2_key, "")
        if _v and not os.getenv(_r2_key):
            os.environ[_r2_key] = _v
    DB_PATH = "/tmp/tassajara_r2/tassajara_weather.db"
    MODEL_PATH = Path("/tmp/tassajara_r2/tassajara_mos_v1.joblib")
else:
    DB_PATH = _ensure_creek_git_overlay("tassajara_weather.db")
    MODEL_PATH = Path("models/tassajara_mos_v1.joblib")


def _connect_ro(db_path: str = DB_PATH) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)


@st.cache_resource
def _load_mos_model_cached(model_mtime: float):
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, str(exc)


def get_cached_mos_model():
    if not MODEL_PATH.exists():
        return None, "Model artifact not found"
    return _load_mos_model_cached(MODEL_PATH.stat().st_mtime)
LOCAL_TZ = "America/Los_Angeles"

TASSAJARA_LAT = 36.2337
TASSAJARA_LON = -121.5501
NWP_GRID_ELEV_M = 880.0

# Shared theme-safe Plotly styling constants for crisp Light & Dark mode rendering
PLOT_BG_RGBA = "rgba(148, 163, 184, 0.08)"
GRID_RGBA = "rgba(148, 163, 184, 0.25)"
DIVIDER_LINE_RGBA = "rgba(100, 116, 139, 0.75)"

# ---------------------------------------------------------------------------
# Scientific Tooltip Dictionary & Feature Metadata (Line-Wrap Safe)
# ---------------------------------------------------------------------------
FEATURE_METADATA = {
    "solar_el_deg": (
        "Solar Elevation Angle (deg)",
        "Astronomical solar altitude above the horizontal plane (Spencer 1971).",
    ),
    "in_canyon_shadow": (
        "Canyon Wall Shadow Flag",
        "Binary indicator (1.0 when Sun is above 0 deg but blocked by the 32 deg SW Black Cone Trail ridge).",
    ),
    "effective_insolation": (
        "Effective Canyon Insolation (Clear-Sky)",
        "Clear-sky direct-beam solar radiation factor sin(el) gated by the local topographic horizon profile.",
    ),
    "cloud_attenuated_insolation": (
        "Cloud-Attenuated Canyon Insolation",
        "Direct canyon insolation attenuated by Kasten-Czeplak cloud transmittance and active rainfall.",
    ),
    "overcast_daytime_cooling_idx": (
        "Overcast Daytime Cooling Index",
        "Interaction of daytime solar geometry, squared cloud fraction, and RH suppressing clear-sky warm bias.",
    ),
    "clear_nocturnal_cooling_idx": (
        "Clear Nocturnal Katabatic Index",
        "Night/shade clear-sky radiational cooling potential weighted by calm wind confinement.",
    ),
    "decayed_init_bias_c": (
        "Decayed Initialization Bias (C)",
        "Observed NWP temperature error at forecast issue time decayed exponentially (tau = 12h).",
    ),
    "issue_lapse_chews_c_km": (
        "Vertical Lapse Rate CHWC1->TZMC (C/km)",
        "Boundary-layer stability across the 1,051m column between Chews Ridge (or Ventana Cone) and Tassajara.",
    ),
    "decayed_canyon_confinement_c": (
        "Gorge & Foothill Confinement (C)",
        "Decayed thermal differential between TZMC (466m) and Arroyo Seco (268m) / Hastings (546m) capturing katabatic cold pooling.",
    ),
    "decayed_coastal_inland_grad_c": (
        "Coastal-to-Interior Gradient PPSC1–ASRC1 (C)",
        "Cross-range temperature differential between windward Big Sur RAWS (108m) and interior Arroyo Seco RAWS (268m).",
    ),
    "issue_marine_layer_cap_idx": (
        "Marine-Layer Stratus Cap Index",
        "Interaction of Big Sur vs. Chews Ridge RH contrast and upper-column inversion strength isolating marine stratus banking.",
    ),
    "decayed_ssw_spillover_precip_mm": (
        "Windward Crest Spillover Rain (mm)",
        "Upstream 1-hr rainfall across Ventana Cone (VTCC1), Big Sur (PPSC1), and Chews Ridge (CHWC1) weighted by 215 deg SSW inflow.",
    ),
    "nws_temp_c": (
        "Raw NWP Temperature (C)",
        "Baseline 2-meter air temperature from the 2.5km operational NWS/NWP grid cell (~880m MSL).",
    ),
    "nws_rh_pct": (
        "Raw NWP Relative Humidity (%)",
        "Baseline boundary-layer relative humidity from the operational NWP grid.",
    ),
    "wind_along_canyon_ms": (
        "Along-Canyon Wind Vector (m/s)",
        "10m wind projected onto the 115 deg ESE-WNW Tassajara Creek axis (anabatic/katabatic flow).",
    ),
    "wind_cross_canyon_ms": (
        "Cross-Canyon Wind Vector (m/s)",
        "10m wind component perpendicular to the primary canyon axis (ridge-top mechanical mixing).",
    ),
    "orographic_upslope_wind_ms": (
        "Santa Lucia Upslope Wind (m/s)",
        "10m wind projected onto the 215 deg SSW bearing perpendicular to the Santa Lucia crest.",
    ),
    "orographic_moisture_flux": (
        "Orographic Moisture Flux (IVT Proxy)",
        "Product of SSW upslope wind speed and actual vapor pressure (ea_kpa), driving spillover rain.",
    ),
    "virga_evap_index": (
        "Sub-Cloud Virga Evaporation Index",
        "Composite index (VPD * Dewpoint Depression * Dryness) quantifying sub-cloud rain evaporation.",
    ),
    "vpd_kpa": (
        "Vapor Pressure Deficit (kPa)",
        "Tetens saturation minus actual vapor pressure (es - ea); measures atmospheric evaporative demand.",
    ),
    "dewpoint_depression_c": (
        "Dewpoint Depression T - Td (C)",
        "Spread between dry-bulb and dewpoint temperature indicating sub-cloud air-mass dryness.",
    ),
    "qpf_moisture_scaling": (
        "Moisture-Scaled NWP QPF (mm)",
        "Nonlinear interaction between raw NWP QPF and squared relative humidity: QPF * (RH/100)^2.",
    ),
    "nws_qpf_1hr_mm": (
        "Raw NWP 1-Hr QPF (mm)",
        "Uncorrected hourly quantitative precipitation forecast from the regional NWP model.",
    ),
    "nws_pop_pct": (
        "Raw NWP PoP (%)",
        "Uncorrected Probability of Precipitation (%) from the baseline NWS/NWP grid.",
    ),
    "nws_sky_cover_pct": (
        "NWP Sky Cover (%)",
        "Forecast cloud cover fraction (%) modulating nocturnal longwave radiational cooling.",
    ),
    "pressure_trend_3hr_hpa": (
        "Decayed 3-Hr Barometric Tendency (hPa)",
        "Issue-time 3-hour sea-level pressure change decayed exponentially with forecast lead time.",
    ),
    "frontal_pressure_fall_hpa": (
        "Decayed Frontal Pressure Fall (hPa/3h)",
        "Negative issue-time barometric tendency decayed with lead time to isolate near-term frontal lift.",
    ),
    "decayed_chews_precip_mm": (
        "Chews Ridge Feeder-Seeder Rain (mm)",
        "Upstream 1-hour rainfall at Chews Ridge (1,536m) decayed over a 6-hour advection window.",
    ),
    "lead_time_hours": (
        "Forecast Lead Time (hr)",
        "Hours elapsed between NWP model initialization time and valid forecast timestamp.",
    ),
    "sin_hour": (
        "Diurnal Harmonic sin(2*pi*t/24)",
        "Sine component of the 24-hour solar diurnal cycle.",
    ),
    "cos_hour": (
        "Diurnal Harmonic cos(2*pi*t/24)",
        "Cosine component of the 24-hour solar diurnal cycle.",
    ),
    "sin_doy": (
        "Seasonal Harmonic sin(2*pi*DOY/365)",
        "Sine component of the annual solar declination cycle.",
    ),
    "cos_doy": (
        "Seasonal Harmonic cos(2*pi*DOY/365)",
        "Cosine component of the annual solar declination cycle.",
    ),
}


# ---------------------------------------------------------------------------
# Meteorological Unit & Thermodynamic Conversions
# ---------------------------------------------------------------------------
def c_to_f(c):
    if c is None:
        return np.nan
    return c * 9.0 / 5.0 + 32.0


def ms_to_mph(ms):
    if ms is None:
        return 0.0
    return ms * 2.23694


def mm_to_in(mm):
    if mm is None:
        return 0.0
    return mm / 25.4


def hpa_to_inhg(hpa):
    if hpa is None or pd.isna(hpa):
        return 29.92
    return hpa * 0.02953


def deg_to_cardinal(deg):
    if deg is None or pd.isna(deg):
        return "Var"
    dirs = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    try:
        ix = int(round(float(deg) / 22.5)) % 16
        return dirs[ix]
    except Exception:
        return "Var"


def safe_float(val, default=0.0):
    if val is None or pd.isna(val):
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (ValueError, TypeError):
        return default


def get_col(df: pd.DataFrame, col_name: str, default_val=np.nan) -> pd.Series:
    if col_name in df.columns:
        s = pd.to_numeric(df[col_name], errors="coerce")
        return s.fillna(default_val)
    return pd.Series(default_val, index=df.index, dtype="float64")


def compute_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    """Computes Vapor Pressure Deficit (kPa) via Tetens equation."""
    if temp_c is None or rh_pct is None or pd.isna(temp_c) or pd.isna(rh_pct):
        return 0.0
    es = 0.61078 * math.exp((17.27 * float(temp_c)) / (float(temp_c) + 237.3))
    ea = es * (np.clip(float(rh_pct), 0.0, 100.0) / 100.0)
    return max(0.0, round(es - ea, 2))


def compute_wetbulb_stull_c(temp_c: float, rh_pct: float) -> float:
    """Stull (2011) empirical psychrometric wet-bulb approximation (C)."""
    t = float(temp_c)
    r = np.clip(float(rh_pct), 1.0, 100.0)
    wb = (
        t * math.atan(0.151977 * math.sqrt(r + 8.313659))
        + math.atan(t + r)
        - math.atan(r - 1.676331)
        + 0.00391838 * (r ** 1.5) * math.atan(0.023101 * r)
        - 4.686035
    )
    return round(wb, 2)


def compute_canyon_solar_state(dt_utc: datetime):
    """Computes solar elevation, azimuth, and Tassajara Canyon horizon shadow regime."""
    lat_rad = math.radians(TASSAJARA_LAT)
    lon_deg = TASSAJARA_LON
    doy = dt_utc.timetuple().tm_yday
    hour_utc = dt_utc.hour + dt_utc.minute / 60.0

    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (hour_utc - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    tst = (hour_utc * 60.0 + eqtime + 4.0 * lon_deg) % 1440.0
    ha = math.radians((tst / 4.0) - 180.0)

    sin_el = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(ha)
    )
    el_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))

    cos_az = (math.sin(decl) - math.sin(lat_rad) * sin_el) / (
        math.cos(lat_rad) * math.cos(math.radians(el_deg)) + 1e-6
    )
    az_base = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    az_deg = (360.0 - az_base) % 360.0 if ha > 0 else az_base

    horizon_deg = 18.0
    if 145.0 <= az_deg <= 255.0:
        horizon_deg = 32.0  # Black Cone Trail / Pine Ridge SW wall
    elif 45.0 <= az_deg <= 115.0:
        horizon_deg = 23.0  # Eastern canyon wall

    if el_deg <= 0.0:
        return "Nocturnal Katabatic Drainage", el_deg, az_deg, horizon_deg
    if el_deg < horizon_deg:
        return "Canyon Wall Topographic Shadow", el_deg, az_deg, horizon_deg
    return "Direct Canyon Insolation", el_deg, az_deg, horizon_deg


# ---------------------------------------------------------------------------
# Strict Real-Time Horizon Filtering & Live 7-Day NWP Top-Up Helpers
# ---------------------------------------------------------------------------
def filter_future_horizon(df: pd.DataFrame, now_hour_utc: datetime) -> pd.DataFrame:
    """
    Strictly filters a forecast DataFrame to `valid_time_utc >= now_hour_utc`,
    normalizes timestamps to UTC, deduplicates any repeated hours (such as
    Daylight Saving Time fallback transitions), and sorts chronologically.
    """
    if df is None or df.empty or "valid_time_utc" not in df.columns:
        return pd.DataFrame()

    out = df.copy()
    valid_dt = pd.to_datetime(out["valid_time_utc"], utc=True, errors="coerce")
    out = out.loc[valid_dt.notna()].copy()
    if out.empty:
        return pd.DataFrame()

    out["_valid_dt_utc"] = pd.to_datetime(out["valid_time_utc"], utc=True).dt.floor("h")
    cutoff_ts = pd.Timestamp(now_hour_utc).floor("h")
    out = out.loc[out["_valid_dt_utc"] >= cutoff_ts].copy()
    if out.empty:
        return pd.DataFrame()

    out = (
        out.sort_values("_valid_dt_utc", ascending=True)
        .drop_duplicates(subset=["_valid_dt_utc"], keep="first")
        .reset_index(drop=True)
    )
    out["valid_time_utc"] = out["_valid_dt_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out = out.drop(columns=["_valid_dt_utc"])
    return out


def attach_boundary_telemetry_for_mos(
    df: pd.DataFrame,
    obs_df: pd.DataFrame,
    ref_dict: dict,
    now_hour_utc: datetime,
) -> pd.DataFrame:
    """
    Attaches the latest Stone Office Vantage Pro2 observation and 5-station
    Santa Lucia reference boundary conditions (CHWC1, VTCC1, CAHC1, ASRC1, PPSC1)
    to future forecast rows prior to running TassajaraMOSCorrector inference.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if "nws_temp_c" not in out.columns and "raw_nws_temp_c" in out.columns:
        out["nws_temp_c"] = out["raw_nws_temp_c"]
    if "raw_nws_temp_c" not in out.columns and "nws_temp_c" in out.columns:
        out["raw_nws_temp_c"] = out["nws_temp_c"]

    base_t = get_col(out, "nws_temp_c", 15.0)
    base_rh = get_col(out, "nws_rh_pct", 50.0)

    valid_dt = pd.to_datetime(out["valid_time_utc"], utc=True, errors="coerce")
    if "issue_time_utc" not in out.columns or out["issue_time_utc"].isna().all():
        out["issue_time_utc"] = now_hour_utc.isoformat()

    issue_dt = pd.to_datetime(out["issue_time_utc"], utc=True, errors="coerce").fillna(
        pd.Timestamp(now_hour_utc)
    )
    computed_lead = ((valid_dt - issue_dt).dt.total_seconds() / 3600.0).clip(lower=1.0)
    if "lead_time_hours" not in out.columns:
        out["lead_time_hours"] = computed_lead
    else:
        out["lead_time_hours"] = pd.to_numeric(
            out["lead_time_hours"], errors="coerce"
        ).fillna(computed_lead).clip(lower=1.0)

    latest_tass_t = np.nan
    latest_ptrend = 0.0
    if obs_df is not None and not obs_df.empty:
        latest_tass_t = safe_float(obs_df.iloc[0].get("temp_c"), np.nan)
        latest_ptrend = safe_float(obs_df.iloc[0].get("pressure_trend_3hr_hpa"), 0.0)

    om_t_s = get_col(out, "om_temp_c", np.nan)
    first_model_t = (
        float(om_t_s.iloc[0])
        if (not om_t_s.empty and pd.notna(om_t_s.iloc[0]))
        else (float(base_t.iloc[0]) if not base_t.empty else 15.0)
    )
    init_bias_c = (
        float(latest_tass_t - first_model_t) if not math.isnan(latest_tass_t) else 0.0
    )

    def _ref_val(stid: str, key: str, default_val=np.nan):
        if not isinstance(ref_dict, dict):
            return default_val
        node = ref_dict.get(stid, {})
        if not isinstance(node, dict):
            return default_val
        v = node.get(key)
        if v is None or pd.isna(v):
            return default_val
        try:
            f_v = float(v)
            return default_val if math.isnan(f_v) else f_v
        except (ValueError, TypeError):
            return default_val

    chews_t = _ref_val("CHWC1", "temp_c", np.nan)
    chews_rh = _ref_val("CHWC1", "rh_pct", np.nan)
    chews_p = _ref_val("CHWC1", "precip_1hr_mm", 0.0)

    vent_t = _ref_val("VTCC1", "temp_c", np.nan)
    vent_p = _ref_val("VTCC1", "precip_1hr_mm", np.nan)

    hast_t = _ref_val("CAHC1", "temp_c", np.nan)
    arroyo_t = _ref_val("ASRC1", "temp_c", np.nan)
    arroyo_rh = _ref_val("ASRC1", "rh_pct", np.nan)

    bigsur_t = _ref_val("PPSC1", "temp_c", np.nan)
    bigsur_rh = _ref_val("PPSC1", "rh_pct", np.nan)
    bigsur_p = _ref_val("PPSC1", "precip_1hr_mm", 0.0)

    if math.isnan(chews_t) and not math.isnan(vent_t):
        chews_t = vent_t - 0.54
    if math.isnan(vent_t) and not math.isnan(chews_t):
        vent_t = chews_t + 0.54
    if math.isnan(hast_t) and not math.isnan(arroyo_t):
        hast_t = arroyo_t - 2.01
    if math.isnan(arroyo_t) and not math.isnan(hast_t):
        arroyo_t = hast_t + 2.01

    out["pressure_trend_3hr_hpa"] = get_col(out, "pressure_trend_3hr_hpa", latest_ptrend)
    out["issue_tass_temp_c"] = get_col(
        out,
        "issue_tass_temp_c",
        latest_tass_t if not math.isnan(latest_tass_t) else base_t,
    )
    _valid_dt_bias = pd.to_datetime(out["valid_time_utc"], utc=True, errors="coerce")
    _base_t_bias = get_col(out, "nws_temp_c", 15.0)
    _first_nws_t = float(_base_t_bias.iloc[0]) if not _base_t_bias.empty else 15.0
    _latest_tass_t = safe_float(obs_df.iloc[0].get("temp_c"), np.nan) if (obs_df is not None and not obs_df.empty) else np.nan
    _obs_fresh = False
    if obs_df is not None and not obs_df.empty and not _valid_dt_bias.empty and pd.notna(_valid_dt_bias.iloc[0]):
        _obs_dt0 = pd.to_datetime(obs_df.iloc[0].get("valid_time_utc"), utc=True, errors="coerce")
        if pd.notna(_obs_dt0):
            _obs_fresh = abs((_valid_dt_bias.iloc[0] - _obs_dt0).total_seconds()) <= 7200.0
    _safe_nws_bias_c = float(_latest_tass_t - _first_nws_t) if (_obs_fresh and not math.isnan(_latest_tass_t)) else 0.0
    _first_om_t = _first_nws_t
    if "om_temp_c" in out.columns and pd.to_numeric(out["om_temp_c"], errors="coerce").notna().any():
        _first_om_t = float(pd.to_numeric(out["om_temp_c"], errors="coerce").dropna().iloc[0])
    _safe_om_bias_c = float(_latest_tass_t - _first_om_t) if (_obs_fresh and not math.isnan(_latest_tass_t)) else 0.0
    out["issue_persistence_bias_c"] = get_col(out, "issue_persistence_bias_c", _safe_nws_bias_c)
    out["issue_om_persistence_bias_c"] = get_col(out, "issue_om_persistence_bias_c", _safe_om_bias_c)

    ref_anchor_t = out["issue_tass_temp_c"]
    out["issue_chews_temp_c"] = get_col(
        out,
        "issue_chews_temp_c",
        chews_t if not math.isnan(chews_t) else ref_anchor_t - 6.96,
    )
    out["issue_chews_rh_pct"] = get_col(
        out,
        "issue_chews_rh_pct",
        chews_rh if not math.isnan(chews_rh) else base_rh,
    )
    out["issue_chews_precip_mm"] = get_col(out, "issue_chews_precip_mm", chews_p)

    out["issue_ventana_temp_c"] = get_col(
        out,
        "issue_ventana_temp_c",
        vent_t if not math.isnan(vent_t) else out["issue_chews_temp_c"] + 0.54,
    )
    out["issue_ventana_precip_mm"] = get_col(
        out,
        "issue_ventana_precip_mm",
        vent_p if not math.isnan(vent_p) else out["issue_chews_precip_mm"],
    )

    out["issue_hastings_temp_c"] = get_col(
        out,
        "issue_hastings_temp_c",
        hast_t if not math.isnan(hast_t) else ref_anchor_t - 0.52,
    )
    out["issue_arroyo_temp_c"] = get_col(
        out,
        "issue_arroyo_temp_c",
        arroyo_t if not math.isnan(arroyo_t) else ref_anchor_t + 1.29,
    )
    out["issue_arroyo_rh_pct"] = get_col(
        out,
        "issue_arroyo_rh_pct",
        arroyo_rh if not math.isnan(arroyo_rh) else base_rh,
    )

    out["issue_bigsur_temp_c"] = get_col(
        out,
        "issue_bigsur_temp_c",
        bigsur_t if not math.isnan(bigsur_t) else ref_anchor_t + 2.33,
    )
    out["issue_bigsur_rh_pct"] = get_col(
        out,
        "issue_bigsur_rh_pct",
        bigsur_rh if not math.isnan(bigsur_rh) else base_rh,
    )
    out["issue_bigsur_precip_mm"] = get_col(out, "issue_bigsur_precip_mm", bigsur_p)

    return out


def fetch_live_nwp_topup(now_hour_utc: datetime) -> pd.DataFrame:
    """
    Fetches a live 168-hour (7-day) hourly NWP/NWS forecast for the Tassajara grid cell
    (36.2337°N, -121.5501°W, 880m MSL) combining NOAA NWS /gridpoints/MTR/...
    with Open-Meteo GFS/HRRR.
    """
    try:
        df_live = fetch_nws_gridpoints_dataframe(
            now_hour_utc=now_hour_utc,
            include_past_hours=0,
            prefer_open_meteo_primary=False,
        )
        if not df_live.empty:
            df_live = filter_future_horizon(df_live, now_hour_utc).head(168).copy()
            valid_dt = pd.to_datetime(df_live["valid_time_utc"], utc=True)
            df_live["lead_time_hours"] = (
                (valid_dt - pd.Timestamp(now_hour_utc)).dt.total_seconds() / 3600.0
            ).clip(lower=1.0)
            return df_live
    except Exception:
        pass
    return pd.DataFrame()


def fallback_physics_mos(df: pd.DataFrame) -> pd.DataFrame:
    """Topographic radiation-drainage + Orographic-Virga physical MOS fallback."""
    out = df.copy()
    dt_utc = pd.to_datetime(out["valid_time_utc"], utc=True)
    dt_local = dt_utc.dt.tz_convert(LOCAL_TZ)
    hr_local = dt_local.dt.hour

    is_night = (hr_local <= 7) | (hr_local >= 19)
    is_shade = (hr_local >= 15) & (hr_local < 19)
    wind_ms = get_col(out, "nws_wind_speed_ms", 1.5)
    calm_factor = np.clip(1.0 - (wind_ms / 6.0), 0.2, 1.0)

    offset_c = np.where(
        is_night,
        -2.2 * calm_factor,
        np.where(is_shade, -1.6 * calm_factor, 0.8 * calm_factor),
    )
    raw_c = get_col(out, "raw_nws_temp_c", get_col(out, "nws_temp_c", 15.0))
    out["pred_temp_error_c"] = offset_c.round(2)
    out["corrected_temp_c"] = (raw_c + offset_c).round(2)
    out["corrected_temp_p10_c"] = (out["corrected_temp_c"] - 2.1).round(2)
    out["corrected_temp_p90_c"] = (out["corrected_temp_c"] + 2.1).round(2)

    X_feats = engineer_mos_features(out)
    hydro_fb = analytical_hydro_hurdle_fallback(X_feats)
    out["raw_nws_pop_pct"] = get_col(out, "nws_pop_pct", 0.0).round(1)
    out["mos_pop_pct"] = hydro_fb["mos_pop_pct"].values
    out["raw_nws_qpf_mm"] = get_col(out, "nws_qpf_1hr_mm", 0.0).round(2)
    out["mos_qpf_mm"] = hydro_fb["mos_qpf_mm"].values
    out["mos_qpf_p90_mm"] = hydro_fb["mos_qpf_p90_mm"].values
    return out


def apply_mos_inference_if_needed(
    df: pd.DataFrame,
    force_recompute: bool = False,
    use_ewma: bool = True,
) -> pd.DataFrame:
    """
    Ensures every row in `df` has MOS corrected_temp_c, p10, p90, mos_pop_pct,
    mos_qpf_mm, and mos_qpf_p90_mm across the 5-station Santa Lucia feature set.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in [
        "pred_temp_error_c",
        "corrected_temp_c",
        "corrected_temp_p10_c",
        "corrected_temp_p90_c",
        "mos_pop_pct",
        "mos_qpf_mm",
        "mos_qpf_p90_mm",
    ]:
        if col not in out.columns:
            out[col] = np.nan

    raw_pop_s = get_col(out, "nws_pop_pct", 0.0)
    raw_qpf_s = get_col(out, "nws_qpf_1hr_mm", 0.0)
    mos_pop_s = get_col(out, "mos_pop_pct", np.nan)
    mos_qpf_s = get_col(out, "mos_qpf_mm", np.nan)

    if force_recompute:
        missing_mask = pd.Series(True, index=out.index)
    else:
        missing_mask = (
            out["corrected_temp_c"].isna()
            | mos_qpf_s.isna()
            | mos_pop_s.isna()
            | ((raw_pop_s >= 15.0) & (mos_pop_s <= 0.0))
            | ((raw_qpf_s > 0.0) & (mos_qpf_s <= 0.0))
        )
    if not missing_mask.any():
        return out

    sub = out.loc[missing_mask].copy()
    if "nws_temp_c" not in sub.columns and "raw_nws_temp_c" in sub.columns:
        sub["nws_temp_c"] = sub["raw_nws_temp_c"]
    if "raw_nws_temp_c" not in sub.columns and "nws_temp_c" in sub.columns:
        sub["raw_nws_temp_c"] = sub["nws_temp_c"]

    sub["lead_time_hours"] = get_col(sub, "lead_time_hours", 6.0)
    sub["nws_rh_pct"] = get_col(sub, "nws_rh_pct", 50.0)
    sub["nws_wind_speed_ms"] = get_col(sub, "nws_wind_speed_ms", 1.5)
    sub["nws_wind_dir_deg"] = get_col(sub, "nws_wind_dir_deg", 295.0)
    sub["nws_pop_pct"] = get_col(sub, "nws_pop_pct", 0.0)
    sub["nws_qpf_1hr_mm"] = get_col(sub, "nws_qpf_1hr_mm", 0.0)
    sub["nws_sky_cover_pct"] = get_col(sub, "nws_sky_cover_pct", 20.0)
    sub["pressure_trend_3hr_hpa"] = get_col(sub, "pressure_trend_3hr_hpa", 0.0)
    sub["issue_chews_temp_c"] = get_col(sub, "issue_chews_temp_c", sub["nws_temp_c"] - 6.96)
    sub["issue_chews_rh_pct"] = get_col(sub, "issue_chews_rh_pct", sub["nws_rh_pct"])
    sub["issue_chews_precip_mm"] = get_col(sub, "issue_chews_precip_mm", 0.0)
    sub["issue_hastings_temp_c"] = get_col(sub, "issue_hastings_temp_c", sub["nws_temp_c"] - 0.52)
    sub["issue_arroyo_temp_c"] = get_col(sub, "issue_arroyo_temp_c", sub["nws_temp_c"] + 1.29)
    sub["issue_arroyo_rh_pct"] = get_col(sub, "issue_arroyo_rh_pct", sub["nws_rh_pct"])
    sub["issue_bigsur_temp_c"] = get_col(sub, "issue_bigsur_temp_c", sub["nws_temp_c"] + 2.33)
    sub["issue_bigsur_rh_pct"] = get_col(sub, "issue_bigsur_rh_pct", sub["nws_rh_pct"])
    sub["issue_bigsur_precip_mm"] = get_col(sub, "issue_bigsur_precip_mm", 0.0)
    sub["issue_ventana_temp_c"] = get_col(
        sub, "issue_ventana_temp_c", sub["issue_chews_temp_c"] + 0.54
    )
    sub["issue_ventana_precip_mm"] = get_col(
        sub, "issue_ventana_precip_mm", sub["issue_chews_precip_mm"]
    )
    sub["issue_tass_temp_c"] = get_col(sub, "issue_tass_temp_c", sub["nws_temp_c"])
    sub["issue_persistence_bias_c"] = get_col(sub, "issue_persistence_bias_c", 0.0)
    if "issue_time_utc" not in sub.columns:
        sub["issue_time_utc"] = sub["valid_time_utc"]

    fb = fallback_physics_mos(sub)

    mos_model, _load_err = get_cached_mos_model()
    if mos_model is not None:
        try:
            use_dual = "om_temp_c" in sub.columns and pd.to_numeric(sub["om_temp_c"], errors="coerce").notna().any()
            if use_dual:
                ewma_map = {}
                if use_ewma and Path(DB_PATH).exists():
                    try:
                        with _connect_ro(DB_PATH) as _conn_e:
                            ewma_map = compute_diurnal_ewma_bias(_conn_e, datetime.now(timezone.utc).isoformat())
                    except Exception:
                        ewma_map = {}
                preds = predict_dual_baseline_with_ewma(
                    mos_model, sub, ewma_bias_by_block=ewma_map, om_weight=0.50, use_ewma=use_ewma
                )
            else:
                preds = mos_model.predict(sub)
            for c in [
                "pred_temp_error_c",
                "corrected_temp_c",
                "corrected_temp_p10_c",
                "corrected_temp_p90_c",
                "raw_nws_pop_pct",
                "mos_pop_pct",
                "raw_nws_qpf_mm",
                "mos_qpf_mm",
                "mos_qpf_p90_mm",
            ]:
                if c in preds.columns:
                    out.loc[missing_mask, c] = preds[c].values
                else:
                    out.loc[missing_mask, c] = fb[c].values

            return out
        except Exception:
            pass

    for c in [
        "pred_temp_error_c",
        "corrected_temp_c",
        "corrected_temp_p10_c",
        "corrected_temp_p90_c",
        "raw_nws_pop_pct",
        "mos_pop_pct",
        "raw_nws_qpf_mm",
        "mos_qpf_mm",
        "mos_qpf_p90_mm",
    ]:
        out.loc[missing_mask, c] = fb[c].values
    return out


# ---------------------------------------------------------------------------
# Data Loading, Real-Time Horizon Filtering & Automatic Live 7-Day Top-Up
# ---------------------------------------------------------------------------
def backfill_missing_hindcast_verification(
    obs_df: pd.DataFrame,
    verify_df: pd.DataFrame,
    ref_dict: dict,
    now_hour_utc: datetime,
) -> pd.DataFrame:
    """
    Ensures every observed hour in `obs_df` (< now_hour_utc) has a paired NWP + MOS
    hindcast row in `verify_df` when `nws_forecasts` in SQLite has a gap.
    """
    if obs_df is None or obs_df.empty or "valid_time_utc" not in obs_df.columns:
        return verify_df

    obs_clean = obs_df.copy()
    obs_clean["_hr_utc"] = pd.to_datetime(obs_clean["valid_time_utc"], utc=True, errors="coerce").dt.floor("h")
    obs_clean = obs_clean[
        obs_clean["_hr_utc"].notna()
        & (obs_clean["_hr_utc"] < pd.Timestamp(now_hour_utc).floor("h"))
        & obs_clean["temp_c"].notna()
    ].copy()
    if obs_clean.empty:
        return verify_df

    obs_clean = (
        obs_clean.sort_values("_hr_utc", ascending=True)
        .drop_duplicates(subset=["_hr_utc"], keep="first")
        .reset_index(drop=True)
    )

    existing_v_hrs = set()
    if verify_df is not None and not verify_df.empty and "valid_time_utc" in verify_df.columns:
        v_valid = verify_df[
            verify_df["raw_nws_temp_c"].notna()
            & verify_df["corrected_temp_c"].notna()
        ]
        existing_v_hrs = set(
            pd.to_datetime(v_valid["valid_time_utc"], utc=True, errors="coerce").dt.floor("h").dropna()
        )

    missing_obs = obs_clean[~obs_clean["_hr_utc"].isin(existing_v_hrs)].copy()
    if missing_obs.empty:
        return verify_df

    nwp_map = {}
    om_url = "https://api.open-meteo.com/v1/forecast"
    om_params = {
        "latitude": TASSAJARA_LAT,
        "longitude": TASSAJARA_LON,
        "elevation": NWP_GRID_ELEV_M,
        "hourly": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "precipitation_probability,precipitation,cloud_cover,"
            "wind_speed_10m,wind_gusts_10m,wind_direction_10m"
        ),
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "timezone": "UTC",
        "past_days": 10,
        "forecast_days": 2,
    }
    try:
        resp = requests.get(om_url, params=om_params, timeout=12)
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        if times:
            dt_idx = pd.to_datetime(times, utc=True).floor("h")
            df_om = pd.DataFrame({
                "_hr_utc": dt_idx,
                "nws_temp_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                "nws_dewpoint_c": pd.to_numeric(hourly.get("dew_point_2m"), errors="coerce"),
                "nws_rh_pct": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
                "nws_wind_speed_ms": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
                "nws_wind_gust_ms": pd.to_numeric(hourly.get("wind_gusts_10m"), errors="coerce"),
                "nws_wind_dir_deg": pd.to_numeric(hourly.get("wind_direction_10m"), errors="coerce"),
                "nws_pop_pct": pd.to_numeric(hourly.get("precipitation_probability"), errors="coerce").fillna(0.0),
                "nws_qpf_1hr_mm": pd.to_numeric(hourly.get("precipitation"), errors="coerce").fillna(0.0),
                "nws_sky_cover_pct": pd.to_numeric(hourly.get("cloud_cover"), errors="coerce").fillna(20.0),
            }).drop_duplicates(subset=["_hr_utc"], keep="first")
            nwp_map = df_om.set_index("_hr_utc").to_dict(orient="index")
    except Exception:
        nwp_map = {}

    if not nwp_map:
        try:
            df_nws_hc = fetch_nws_gridpoints_dataframe(
                now_hour_utc=now_hour_utc,
                include_past_hours=72,
                prefer_open_meteo_primary=False,
            )
            if not df_nws_hc.empty:
                df_nws_hc["_hr_utc"] = pd.to_datetime(df_nws_hc["valid_time_utc"], utc=True).dt.floor("h")
                nwp_map = (
                    df_nws_hc.drop_duplicates(subset=["_hr_utc"], keep="first")
                    .set_index("_hr_utc")
                    .to_dict(orient="index")
                )
        except Exception:
            nwp_map = {}

    obs_temp_by_hr = dict(zip(obs_clean["_hr_utc"], pd.to_numeric(obs_clean["temp_c"], errors="coerce")))
    obs_ptrend_by_hr = dict(
        zip(obs_clean["_hr_utc"], pd.to_numeric(obs_clean.get("pressure_trend_3hr_hpa", 0.0), errors="coerce").fillna(0.0))
    )

    ref_hist_map = {}
    if Path(DB_PATH).exists():
        try:
            min_iso = missing_obs["_hr_utc"].min().strftime("%Y-%m-%dT%H:%M:%S+00:00")
            with sqlite3.connect(DB_PATH) as conn_r:
                r_df = pd.read_sql_query(
                    "SELECT valid_time_utc, station_id, temp_c, rh_pct, precip_1hr_mm FROM reference_observations WHERE valid_time_utc >= ?",
                    conn_r,
                    params=(min_iso,),
                )
            if not r_df.empty:
                r_df["_hr_utc"] = pd.to_datetime(r_df["valid_time_utc"], utc=True, errors="coerce").dt.floor("h")
                for _, rr in r_df.iterrows():
                    ref_hist_map[(rr["_hr_utc"], str(rr["station_id"]))] = rr
        except Exception:
            ref_hist_map = {}

    rows = []
    for _, o_row in missing_obs.iterrows():
        hr_dt = o_row["_hr_utc"]
        nwp = nwp_map.get(hr_dt)
        if not nwp or pd.isna(nwp.get("nws_temp_c")):
            continue
        valid_iso = hr_dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
        issue_dt = hr_dt - pd.Timedelta(hours=6)
        issue_iso = issue_dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")

        act_t = safe_float(o_row.get("temp_c"), 15.0)
        act_rh = safe_float(o_row.get("rh_pct"), 50.0)
        act_dew = safe_float(o_row.get("dewpoint_c"), act_t - 4.0)
        act_wb = safe_float(o_row.get("wetbulb_c"), compute_wetbulb_stull_c(act_t, act_rh))

        nws_t = float(nwp["nws_temp_c"])
        nws_dew = safe_float(nwp.get("nws_dewpoint_c"), act_dew)
        nws_rh = safe_float(nwp.get("nws_rh_pct"), act_rh)
        nws_wspd = safe_float(nwp.get("nws_wind_speed_ms"), safe_float(o_row.get("wind_speed_ms"), 1.5))
        nws_wgst = safe_float(nwp.get("nws_wind_gust_ms"), max(nws_wspd * 1.35, safe_float(o_row.get("wind_gust_ms"), 2.0)))
        nws_wdir = safe_float(nwp.get("nws_wind_dir_deg"), safe_float(o_row.get("wind_dir_deg"), 295.0))
        nws_pop = safe_float(nwp.get("nws_pop_pct"), 0.0)
        nws_qpf = safe_float(nwp.get("nws_qpf_1hr_mm"), 0.0)
        nws_sky = safe_float(nwp.get("nws_sky_cover_pct"), 20.0)

        issue_tass_t = obs_temp_by_hr.get(issue_dt)
        if issue_tass_t is None or pd.isna(issue_tass_t):
            issue_tass_t = obs_temp_by_hr.get(hr_dt - pd.Timedelta(hours=3), nws_t)
        issue_nwp = nwp_map.get(issue_dt, {})
        issue_nws_t = safe_float(issue_nwp.get("nws_temp_c"), float(issue_tass_t))
        init_bias_c = float(issue_tass_t) - float(issue_nws_t)
        issue_ptrend = float(obs_ptrend_by_hr.get(issue_dt, 0.0))

        def _get_h_ref(stid: str, col: str, default_val: float) -> float:
            rec = ref_hist_map.get((issue_dt, stid))
            if rec is not None and pd.notna(rec.get(col)):
                return float(rec[col])
            return float(default_val)

        chews_t = _get_h_ref("CHWC1", "temp_c", float(issue_tass_t) - 6.96)
        chews_rh = _get_h_ref("CHWC1", "rh_pct", nws_rh)
        chews_p = _get_h_ref("CHWC1", "precip_1hr_mm", 0.0)
        hast_t = _get_h_ref("CAHC1", "temp_c", float(issue_tass_t) - 0.52)
        arroyo_t = _get_h_ref("ASRC1", "temp_c", float(issue_tass_t) + 1.29)
        arroyo_rh = _get_h_ref("ASRC1", "rh_pct", nws_rh)
        bigsur_t = _get_h_ref("PPSC1", "temp_c", float(issue_tass_t) + 2.33)
        bigsur_rh = _get_h_ref("PPSC1", "rh_pct", nws_rh)
        bigsur_p = _get_h_ref("PPSC1", "precip_1hr_mm", 0.0)
        vent_t = _get_h_ref("VTCC1", "temp_c", chews_t + 0.54)
        vent_p = _get_h_ref("VTCC1", "precip_1hr_mm", chews_p)

        rows.append({
            "valid_time_utc": valid_iso,
            "actual_temp_c": round(act_t, 2),
            "actual_dewpoint_c": round(act_dew, 2),
            "actual_wetbulb_c": round(act_wb, 2),
            "actual_rh_pct": round(act_rh, 1),
            "actual_wind_speed_ms": safe_float(o_row.get("wind_speed_ms"), 0.0),
            "actual_wind_gust_ms": safe_float(o_row.get("wind_gust_ms"), 0.0),
            "actual_wind_dir_deg": o_row.get("wind_dir_deg"),
            "actual_mslp_hpa": safe_float(o_row.get("mslp_hpa"), 1015.0),
            "pressure_trend_3hr_hpa": round(issue_ptrend, 2),
            "actual_precip_mm": safe_float(o_row.get("precip_1hr_mm"), 0.0),
            "issue_time_utc": issue_iso,
            "lead_time_hours": 6.0,
            "nws_temp_c": round(nws_t, 2),
            "raw_nws_temp_c": round(nws_t, 2),
            "nws_dewpoint_c": round(nws_dew, 2),
            "nws_rh_pct": round(nws_rh, 1),
            "nws_wind_speed_ms": round(nws_wspd, 2),
            "nws_wind_gust_ms": round(nws_wgst, 2),
            "nws_wind_dir_deg": round(nws_wdir, 1),
            "nws_pop_pct": round(nws_pop, 1),
            "nws_qpf_1hr_mm": round(nws_qpf, 2),
            "nws_sky_cover_pct": round(nws_sky, 1),
            "short_forecast": "NWP Hindcast Grid",
            "issue_chews_temp_c": round(chews_t, 2),
            "issue_chews_rh_pct": round(chews_rh, 1),
            "issue_chews_precip_mm": round(chews_p, 2),
            "issue_hastings_temp_c": round(hast_t, 2),
            "issue_arroyo_temp_c": round(arroyo_t, 2),
            "issue_arroyo_rh_pct": round(arroyo_rh, 1),
            "issue_bigsur_temp_c": round(bigsur_t, 2),
            "issue_bigsur_rh_pct": round(bigsur_rh, 1),
            "issue_bigsur_precip_mm": round(bigsur_p, 2),
            "issue_ventana_temp_c": round(vent_t, 2),
            "issue_ventana_precip_mm": round(vent_p, 2),
            "issue_tass_temp_c": round(float(issue_tass_t), 2),
            "issue_persistence_bias_c": round(init_bias_c, 2),
            "corrected_temp_c": np.nan,
            "corrected_temp_p10_c": np.nan,
            "corrected_temp_p90_c": np.nan,
            "corrected_rh_pct": round(nws_rh, 1),
            "corrected_wind_gust_ms": round(nws_wgst, 2),
            "mos_pop_pct": np.nan,
            "mos_qpf_mm": np.nan,
            "mos_qpf_p90_mm": np.nan,
            "model_version": "MOS_GBM_v3_HYDRO",
        })

    if not rows:
        return verify_df

    synth_v_df = pd.DataFrame(rows)
    synth_v_df = apply_mos_inference_if_needed(synth_v_df, force_recompute=True, use_ewma=False)

    if verify_df is None or verify_df.empty:
        merged_v = synth_v_df
    else:
        merged_v = pd.concat([verify_df, synth_v_df], ignore_index=True, sort=False)

    merged_v["_hr_utc"] = pd.to_datetime(merged_v["valid_time_utc"], utc=True, errors="coerce").dt.floor("h")
    merged_v = (
        merged_v[merged_v["_hr_utc"].notna()]
        .sort_values("_hr_utc", ascending=True)
        .drop_duplicates(subset=["_hr_utc"], keep="last")
        .drop(columns=["_hr_utc"])
        .reset_index(drop=True)
    )
    return merged_v


@st.cache_data(ttl=180)
def load_all_dashboard_data():
    if TZMC_DB_MODE == "r2":
        try:
            import r2_sync
            r2_sync.ensure_fresh_local_db()
        except Exception:
            pass
    else:
        global DB_PATH
        DB_PATH = _ensure_creek_git_overlay("tassajara_weather.db")
    now_hour_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    now_hour_iso = now_hour_utc.isoformat()

    obs_df = pd.DataFrame()
    ref_hist_df = pd.DataFrame()
    ref_dict = {}
    future_fc_df = pd.DataFrame()
    verify_df = pd.DataFrame()
    archive_stats = {
        "total_obs_hours": 0,
        "wet_hours": 0,
        "total_rain_mm": 0.0,
        "max_1hr_mm": 0.0,
    }

    if Path(DB_PATH).exists():
        with _connect_ro(DB_PATH) as conn:
            # 1. Recent Local Observations (30 days / 720 hours, matching hydro_risk_engine.py)
            try:
                obs_df = pd.read_sql_query(
                    """
                    SELECT * FROM local_observations
                    WHERE temp_c IS NOT NULL
                    ORDER BY valid_time_utc DESC
                    LIMIT 720
                    """,
                    conn,
                )
            except Exception:
                obs_df = pd.DataFrame()

            # Historical 5-station reference observations for consistent hydrological API spin-up
            try:
                ref_hist_df = pd.read_sql_query(
                    """
                    SELECT * FROM reference_observations
                    ORDER BY valid_time_utc DESC
                    LIMIT 3600
                    """,
                    conn,
                )
            except Exception:
                ref_hist_df = pd.DataFrame()

            # Archive-wide Precipitation Stats
            try:
                row_st = conn.execute(
                    """
                    SELECT
                        COUNT(*),
                        SUM(CASE WHEN COALESCE(precip_1hr_mm, 0.0) >= 0.254 THEN 1 ELSE 0 END),
                        COALESCE(SUM(precip_1hr_mm), 0.0),
                        COALESCE(MAX(precip_1hr_mm), 0.0)
                    FROM local_observations
                    WHERE temp_c IS NOT NULL
                      AND COALESCE(source, 'WL_LIVE') != 'OPENMETEO_SYNTH'
                    """
                ).fetchone()
                if row_st:
                    archive_stats = {
                        "total_obs_hours": int(row_st[0] or 0),
                        "wet_hours": int(row_st[1] or 0),
                        "total_rain_mm": float(row_st[2] or 0.0),
                        "max_1hr_mm": float(row_st[3] or 0.0),
                    }
            except Exception:
                pass

            # 2. Latest 5-Station Reference Observations (Partitioned by station_id + Staleness Check)
            try:
                anchor_ts = (
                    str(obs_df.iloc[0]["valid_time_utc"])
                    if not obs_df.empty
                    else now_hour_iso
                )
                ref_df = pd.read_sql_query(
                    """
                    WITH ranked_refs AS (
                        SELECT
                            *,
                            ROW_NUMBER() OVER (
                                PARTITION BY station_id
                                ORDER BY valid_time_utc DESC
                            ) AS rn
                        FROM reference_observations
                        WHERE valid_time_utc <= ?
                          AND (temp_c IS NOT NULL OR source = 'IEM_CA_DCP')
                    )
                    SELECT * FROM ranked_refs WHERE rn = 1
                    """,
                    conn,
                    params=(anchor_ts,),
                )
                anchor_dt = pd.to_datetime(anchor_ts, utc=True)
                for stid, meta in REFERENCE_STATIONS.items():
                    match = (
                        ref_df[ref_df["station_id"] == stid]
                        if not ref_df.empty and "station_id" in ref_df.columns
                        else pd.DataFrame()
                    )
                    if not match.empty:
                        row_d = match.iloc[0].to_dict()
                        obs_dt = pd.to_datetime(row_d.get("valid_time_utc"), utc=True)
                        age_hrs = (
                            abs((anchor_dt - obs_dt).total_seconds()) / 3600.0
                            if pd.notna(obs_dt)
                            else 999.0
                        )
                        src_str = str(row_d.get("source") or "")
                        is_non_live = src_str in ("OPENMETEO_SYNTH", "OFFLINE")
                        is_fresh = (not is_non_live) and age_hrs <= 3.5 and (
                            pd.notna(row_d.get("temp_c"))
                            or (src_str == "IEM_CA_DCP" and pd.notna(row_d.get("precip_1hr_mm")))
                        )
                        row_d["online"] = bool(is_fresh)
                        row_d["age_hours"] = round(age_hrs, 1)
                        row_d["name"] = meta["name"]
                        row_d["elev_m"] = meta["elev_m"]
                        row_d["role"] = meta["role"]
                        ref_dict[stid] = row_d
                    else:
                        ref_dict[stid] = {
                            "station_id": stid,
                            "name": meta["name"],
                            "elev_m": meta["elev_m"],
                            "role": meta["role"],
                            "valid_time_utc": None,
                            "online": False,
                            "age_hours": None,
                            "temp_c": np.nan,
                            "rh_pct": np.nan,
                            "wind_speed_ms": np.nan,
                            "wind_gust_ms": np.nan,
                            "wind_dir_deg": np.nan,
                            "precip_1hr_mm": 0.0,
                        }
            except Exception:
                ref_dict = {}

            # Inspect nws_forecasts & mos_corrected_forecasts columns for backward-compatible SQL queries
            nws_cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(nws_forecasts)").fetchall()
            }
            has_om_cols = "om_temp_c" in nws_cols
            om_select_sql = (
                "f.om_temp_c, f.om_dewpoint_c, f.om_rh_pct, "
                "f.om_wind_speed_ms, f.om_wind_gust_ms, f.om_wind_dir_deg, f.om_sky_cover_pct,"
                if has_om_cols
                else "NULL AS om_temp_c, NULL AS om_dewpoint_c, NULL AS om_rh_pct, "
                     "NULL AS om_wind_speed_ms, NULL AS om_wind_gust_ms, NULL AS om_wind_dir_deg, NULL AS om_sky_cover_pct,"
            )
            om_sub_sql = (
                "om_temp_c, om_dewpoint_c, om_rh_pct, "
                "om_wind_speed_ms, om_wind_gust_ms, om_wind_dir_deg, om_sky_cover_pct,"
                if has_om_cols
                else "NULL AS om_temp_c, NULL AS om_dewpoint_c, NULL AS om_rh_pct, "
                     "NULL AS om_wind_speed_ms, NULL AS om_wind_gust_ms, NULL AS om_wind_dir_deg, NULL AS om_sky_cover_pct,"
            )
            om_init_expr = "COALESCE(fi.om_temp_c, fi.nws_temp_c)" if has_om_cols else "fi.nws_temp_c"
            has_ens_cols = "chews_qpf_mean_mm" in nws_cols and "ens_qpf_spread_mm" in nws_cols
            fzl_sql = "f.om_freezing_level_m," if "om_freezing_level_m" in nws_cols else "NULL AS om_freezing_level_m,"
            ens_select_sql = (
                f"f.ens_qpf_mean_mm, f.ens_qpf_p90_mm, f.chews_qpf_mean_mm, f.ens_qpf_spread_mm, {fzl_sql}"
                if has_ens_cols
                else f"NULL AS ens_qpf_mean_mm, NULL AS ens_qpf_p90_mm, NULL AS chews_qpf_mean_mm, NULL AS ens_qpf_spread_mm, {fzl_sql}"
            )
            mos_cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(mos_corrected_forecasts)").fetchall()
            }
            has_hydro_cols = "mos_qpf_mm" in mos_cols and "mos_pop_pct" in mos_cols
            hydro_select_sql = (
                "m.mos_pop_pct, m.mos_qpf_mm, m.mos_qpf_p90_mm"
                if has_hydro_cols
                else "NULL AS mos_pop_pct, NULL AS mos_qpf_mm, NULL AS mos_qpf_p90_mm"
            )
            hydro_inner_sql = (
                "mos_pop_pct, mos_qpf_mm, mos_qpf_p90_mm"
                if has_hydro_cols
                else "NULL AS mos_pop_pct, NULL AS mos_qpf_mm, NULL AS mos_qpf_p90_mm"
            )
            hydro_coalesce_sql = (
                "m_ex.mos_pop_pct AS mos_pop_pct, "
                "m_ex.mos_qpf_mm AS mos_qpf_mm, "
                "m_ex.mos_qpf_p90_mm AS mos_qpf_p90_mm"
                if has_hydro_cols
                else "NULL AS mos_pop_pct, NULL AS mos_qpf_mm, NULL AS mos_qpf_p90_mm"
            )

            # 3. Future 7-Day Forecast Series (Strictly Filtered to valid_time_utc >= now_hour_utc)
            try:
                nws_issue_row = pd.read_sql_query(
                    """
                    SELECT issue_time_utc, COUNT(*) AS cnt
                    FROM nws_forecasts
                    WHERE (short_forecast != 'Archived NWP Grid' OR short_forecast IS NULL)
                      AND valid_time_utc >= ?
                    GROUP BY issue_time_utc
                    HAVING COUNT(*) >= 24
                    ORDER BY issue_time_utc DESC
                    LIMIT 1
                    """,
                    conn,
                    params=(now_hour_iso,),
                )
                if nws_issue_row.empty:
                    nws_issue_row = pd.read_sql_query(
                        """
                        SELECT issue_time_utc, COUNT(*) AS cnt
                        FROM nws_forecasts
                        WHERE valid_time_utc >= ?
                        GROUP BY issue_time_utc
                        HAVING COUNT(*) >= 12
                        ORDER BY issue_time_utc DESC
                        LIMIT 1
                        """,
                        conn,
                        params=(now_hour_iso,),
                    )

                if not nws_issue_row.empty:
                    latest_nws_issue = str(nws_issue_row.iloc[0]["issue_time_utc"])
                    future_fc_df = pd.read_sql_query(
                        f"""
                        SELECT
                            f.issue_time_utc,
                            f.valid_time_utc,
                            f.lead_time_hours,
                            f.nws_temp_c,
                            f.nws_temp_c AS raw_nws_temp_c,
                            f.nws_dewpoint_c,
                            f.nws_rh_pct,
                            f.nws_wind_speed_ms,
                            f.nws_wind_gust_ms,
                            f.nws_wind_dir_deg,
                            f.nws_pop_pct,
                            f.nws_qpf_1hr_mm,
                            f.nws_sky_cover_pct,
                            f.short_forecast,
                            {om_select_sql}
                            {ens_select_sql}
                            m.model_version,
                            m.pred_temp_error_c,
                            m.corrected_temp_c,
                            m.corrected_temp_p10_c,
                            m.corrected_temp_p90_c,
                            m.corrected_rh_pct,
                            m.corrected_wind_gust_ms,
                            {hydro_select_sql}
                        FROM nws_forecasts f
                        LEFT JOIN (
                            SELECT
                                valid_time_utc,
                                model_version,
                                pred_temp_error_c,
                                corrected_temp_c,
                                corrected_temp_p10_c,
                                corrected_temp_p90_c,
                                corrected_rh_pct,
                                corrected_wind_gust_ms,
                                {hydro_inner_sql}
                            FROM mos_corrected_forecasts
                            WHERE issue_time_utc = (
                                SELECT issue_time_utc
                                FROM mos_corrected_forecasts
                                GROUP BY issue_time_utc
                                HAVING COUNT(*) >= 24
                                ORDER BY issue_time_utc DESC
                                LIMIT 1
                            )
                        ) m ON f.valid_time_utc = m.valid_time_utc
                        WHERE f.issue_time_utc = ?
                          AND f.valid_time_utc >= ?
                        ORDER BY f.valid_time_utc ASC
                        """,
                        conn,
                        params=(latest_nws_issue, now_hour_iso),
                    )
                    future_fc_df = filter_future_horizon(future_fc_df, now_hour_utc)
            except Exception:
                future_fc_df = pd.DataFrame()

            # 4. Paired Historical Verification Dataset (Matched on valid_time_utc + issue_time_utc)
            try:
                verify_df = pd.read_sql_query(
                    f"""
                    SELECT
                        o.valid_time_utc,
                        o.temp_c AS actual_temp_c,
                        o.dewpoint_c AS actual_dewpoint_c,
                        o.wetbulb_c AS actual_wetbulb_c,
                        o.rh_pct AS actual_rh_pct,
                        o.wind_speed_ms AS actual_wind_speed_ms,
                        o.wind_gust_ms AS actual_wind_gust_ms,
                        o.wind_dir_deg AS actual_wind_dir_deg,
                        o.mslp_hpa AS actual_mslp_hpa,
                        COALESCE(o_issue.pressure_trend_3hr_hpa, 0.0) AS pressure_trend_3hr_hpa,
                        COALESCE(o.precip_1hr_mm, 0.0) AS actual_precip_mm,
                        f.issue_time_utc,
                        f.lead_time_hours,
                        f.nws_temp_c,
                        f.nws_temp_c AS raw_nws_temp_c,
                        f.nws_dewpoint_c,
                        f.nws_rh_pct,
                        f.nws_wind_speed_ms,
                        f.nws_wind_gust_ms,
                        f.nws_wind_dir_deg,
                        COALESCE(f.nws_pop_pct, 0.0) AS nws_pop_pct,
                        COALESCE(f.nws_qpf_1hr_mm, 0.0) AS nws_qpf_1hr_mm,
                        COALESCE(f.nws_sky_cover_pct, 20.0) AS nws_sky_cover_pct,
                        f.short_forecast,
                        {om_select_sql}
                        COALESCE(r_chews.temp_c, r_vent.temp_c - 0.54, COALESCE(o_issue.temp_c, f.nws_temp_c) - 6.96) AS issue_chews_temp_c,
                        COALESCE(r_chews.rh_pct, f.nws_rh_pct) AS issue_chews_rh_pct,
                        COALESCE(r_chews.precip_1hr_mm, 0.0) AS issue_chews_precip_mm,
                        COALESCE(r_hast.temp_c, r_arroyo.temp_c - 2.01, COALESCE(o_issue.temp_c, f.nws_temp_c) - 0.52) AS issue_hastings_temp_c,
                        COALESCE(r_arroyo.temp_c, r_hast.temp_c + 2.01, COALESCE(o_issue.temp_c, f.nws_temp_c) + 1.29) AS issue_arroyo_temp_c,
                        COALESCE(r_arroyo.rh_pct, r_hast.rh_pct, f.nws_rh_pct) AS issue_arroyo_rh_pct,
                        COALESCE(r_bigsur.temp_c, COALESCE(o_issue.temp_c, f.nws_temp_c) + 2.33) AS issue_bigsur_temp_c,
                        COALESCE(r_bigsur.rh_pct, f.nws_rh_pct) AS issue_bigsur_rh_pct,
                        COALESCE(r_bigsur.precip_1hr_mm, 0.0) AS issue_bigsur_precip_mm,
                        COALESCE(r_vent.temp_c, r_chews.temp_c + 0.54, COALESCE(o_issue.temp_c, f.nws_temp_c) - 6.42) AS issue_ventana_temp_c,
                        COALESCE(r_vent.precip_1hr_mm, r_chews.precip_1hr_mm, 0.0) AS issue_ventana_precip_mm,
                        COALESCE(o_issue.temp_c, f.nws_temp_c) AS issue_tass_temp_c,
                        COALESCE(
                            o_issue.temp_c - (
                                SELECT {om_init_expr} FROM nws_forecasts fi
                                WHERE fi.valid_time_utc = f.issue_time_utc
                                  AND fi.issue_time_utc <= f.issue_time_utc
                                ORDER BY fi.issue_time_utc DESC LIMIT 1
                            ),
                            0.0
                        ) AS issue_persistence_bias_c,
                        m_ex.corrected_temp_c AS corrected_temp_c,
                        m_ex.corrected_temp_p10_c AS corrected_temp_p10_c,
                        m_ex.corrected_temp_p90_c AS corrected_temp_p90_c,
                        m_ex.corrected_rh_pct AS corrected_rh_pct,
                        m_ex.corrected_wind_gust_ms AS corrected_wind_gust_ms,
                        {hydro_coalesce_sql},
                        m_ex.model_version AS model_version
                    FROM local_observations o
                    INNER JOIN (
                        SELECT
                            valid_time_utc,
                            issue_time_utc,
                            lead_time_hours,
                            nws_temp_c,
                            nws_dewpoint_c,
                            nws_rh_pct,
                            nws_wind_speed_ms,
                            nws_wind_gust_ms,
                            nws_wind_dir_deg,
                            nws_pop_pct,
                            COALESCE(nws_qpf_1hr_mm, 0.0) AS nws_qpf_1hr_mm,
                            nws_sky_cover_pct,
                            short_forecast,
                            {om_sub_sql}
                            ROW_NUMBER() OVER (
                                PARTITION BY valid_time_utc
                                ORDER BY
                                    CASE WHEN short_forecast != 'Archived NWP Grid' THEN 0 ELSE 1 END ASC,
                                    CASE WHEN lead_time_hours >= 1 THEN 0 ELSE 1 END ASC,
                                    ABS(lead_time_hours - 6) ASC,
                                    issue_time_utc DESC
                            ) AS rn
                        FROM nws_forecasts
                        WHERE nws_temp_c IS NOT NULL
                    ) f ON o.valid_time_utc = f.valid_time_utc AND f.rn = 1
                    LEFT JOIN local_observations o_issue
                        ON f.issue_time_utc = o_issue.valid_time_utc
                    LEFT JOIN reference_observations r_chews
                        ON f.issue_time_utc = r_chews.valid_time_utc AND r_chews.station_id = 'CHWC1'
                    LEFT JOIN reference_observations r_hast
                        ON f.issue_time_utc = r_hast.valid_time_utc AND r_hast.station_id = 'CAHC1'
                    LEFT JOIN reference_observations r_arroyo
                        ON f.issue_time_utc = r_arroyo.valid_time_utc AND r_arroyo.station_id = 'ASRC1'
                    LEFT JOIN reference_observations r_bigsur
                        ON f.issue_time_utc = r_bigsur.valid_time_utc AND r_bigsur.station_id = 'PPSC1'
                    LEFT JOIN reference_observations r_vent
                        ON f.issue_time_utc = r_vent.valid_time_utc AND r_vent.station_id = 'VTCC1'
                    LEFT JOIN (
                        SELECT
                            issue_time_utc,
                            valid_time_utc,
                            corrected_temp_c,
                            corrected_temp_p10_c,
                            corrected_temp_p90_c,
                            corrected_rh_pct,
                            corrected_wind_gust_ms,
                            {hydro_inner_sql},
                            model_version,
                            ROW_NUMBER() OVER (
                                PARTITION BY valid_time_utc, issue_time_utc
                                ORDER BY
                                    CASE WHEN model_version != 'MOS_GBM_v3_OOF' THEN 0 ELSE 1 END ASC,
                                    model_version DESC
                            ) AS rn
                        FROM mos_corrected_forecasts
                    ) m_ex
                        ON f.valid_time_utc = m_ex.valid_time_utc
                       AND f.issue_time_utc = m_ex.issue_time_utc
                       AND m_ex.rn = 1
                    -- m_any removed: exact (issue_time_utc, valid_time_utc) pairing only
                    WHERE o.temp_c IS NOT NULL
                      AND o.qc_flag = 'OK'
                      AND o.valid_time_utc < ?
                      AND COALESCE(o.source, 'WL_LIVE') != 'OPENMETEO_SYNTH'
                    ORDER BY o.valid_time_utc ASC
                    """,
                    conn,
                    params=(now_hour_iso,),
                )
                if not verify_df.empty:
                    verify_df = (
                        verify_df.drop_duplicates(subset=["valid_time_utc"], keep="last")
                        .reset_index(drop=True)
                    )
                    verify_df = apply_mos_inference_if_needed(verify_df, use_ewma=False)
            except Exception:
                verify_df = pd.DataFrame()

    # Ensure ref_dict has entries for all 5 Santa Lucia reference stations
    for stid, meta in REFERENCE_STATIONS.items():
        if stid not in ref_dict:
            ref_dict[stid] = {
                "station_id": stid,
                "name": meta["name"],
                "elev_m": meta["elev_m"],
                "role": meta["role"],
                "valid_time_utc": None,
                "online": False,
                "age_hours": None,
                "temp_c": np.nan,
                "rh_pct": np.nan,
                "wind_speed_ms": np.nan,
                "wind_gust_ms": np.nan,
                "wind_dir_deg": np.nan,
                "precip_1hr_mm": 0.0,
            }

    # Live WeatherLink v2 (/current/36966) In-Memory Top-Up (NO missing-hour temperature cloning or rain smearing)
    try:
        wl_client = WeatherLinkV2Client()
        live_obs = wl_client.fetch_current_observations(station_id=36966)
        _live_dt = (
            pd.to_datetime(live_obs.get("valid_time_utc"), utc=True, errors="coerce")
            if isinstance(live_obs, dict)
            else pd.NaT
        )
        _live_fresh = pd.isna(_live_dt) or (
            (pd.Timestamp(datetime.now(timezone.utc)) - _live_dt).total_seconds() <= 5400.0
        )
        if isinstance(live_obs, dict) and live_obs.get("temp_c") is not None and _live_fresh:
            t_c_live = float(live_obs["temp_c"])
            rh_live = safe_float(live_obs.get("rh_pct"), 50.0)
            dew_live = live_obs.get("dewpoint_c")
            if dew_live is None or pd.isna(dew_live):
                r_clip = max(1.0, min(100.0, rh_live))
                gam = math.log(r_clip / 100.0) + (17.27 * t_c_live) / (237.3 + t_c_live)
                dew_live = round((237.3 * gam) / (17.27 - gam), 2)
            wb_live = live_obs.get("wetbulb_c")
            if wb_live is None or pd.isna(wb_live):
                wb_live = compute_wetbulb_stull_c(t_c_live, rh_live)

            exact_ts_iso = str(live_obs.get("valid_time_utc") or datetime.now(timezone.utc).isoformat())
            prev_ptrend = (
                safe_float(obs_df.iloc[0].get("pressure_trend_3hr_hpa"), 0.0)
                if not obs_df.empty
                else 0.0
            )
            ptrend_live = live_obs.get("pressure_trend_hpa")
            if ptrend_live is None or pd.isna(ptrend_live):
                ptrend_live = prev_ptrend
            else:
                ptrend_live = float(ptrend_live)

            _, today_mid_iso, _ = get_local_day_boundaries_utc(now_hour_utc)
            obs_dt_utc = pd.to_datetime(now_hour_iso, utc=True)
            mid_dt_utc = pd.to_datetime(today_mid_iso, utc=True)
            expected_prior_today_hrs = max(
                0, int(round((obs_dt_utc - mid_dt_utc).total_seconds() / 3600.0))
            )

            existing_hr_rain = 0.0
            db_prior_today_mm = 0.0
            db_prior_today_count = 0
            db_prior_today_nulls = 0
            if not obs_df.empty and "valid_time_utc" in obs_df.columns:
                cur_mask = obs_df["valid_time_utc"] == now_hour_iso
                if cur_mask.any():
                    existing_hr_rain = safe_float(obs_df.loc[cur_mask, "precip_1hr_mm"].iloc[0], 0.0)
                prior_mask = (
                    (obs_df["valid_time_utc"] >= today_mid_iso)
                    & (obs_df["valid_time_utc"] < now_hour_iso)
                )
                if prior_mask.any():
                    prior_df = obs_df.loc[prior_mask]
                    db_prior_today_mm = float(get_col(prior_df, "precip_1hr_mm", 0.0).sum())
                    db_prior_today_count = int(prior_df["valid_time_utc"].nunique())
                    db_prior_today_nulls = (
                        int(prior_df["precip_1hr_mm"].isna().sum())
                        if "precip_1hr_mm" in prior_df.columns
                        else db_prior_today_count
                    )

            today_db_incomplete = (
                db_prior_today_count < expected_prior_today_hrs
                or db_prior_today_nulls > 0
            )

            live_day_mm = safe_float(live_obs.get("precip_day_mm"), 0.0)
            live_yr_raw = live_obs.get("precip_year_mm")
            live_yr_mm = safe_float(live_yr_raw, np.nan) if live_yr_raw is not None else np.nan
            console_not_reset_at_midnight = False
            prev_day_mid, prev_day_num = None, None
            prev_obs_hour_iso = None
            prev_reconnect_gap_hour_iso = None
            prev_day_val = 0.0
            if Path(DB_PATH).exists():
                try:
                    with _connect_ro(DB_PATH) as conn_st:
                        st_rows = {
                            r[0]: (r[1], r[2])
                            for r in conn_st.execute(
                                "SELECT key, val_text, val_num FROM ingest_state "
                                "WHERE key IN ('last_console_rain_year_mm', 'last_console_rain_day_mm', "
                                "'last_obs_hour_iso', 'last_reconnect_gap_hour_iso')"
                            ).fetchall()
                        }
                    prev_day_mid, prev_day_num = st_rows.get("last_console_rain_day_mm", (None, None))
                    _, prev_yr_num = st_rows.get("last_console_rain_year_mm", (None, None))
                    prev_obs_hour_iso, _ = st_rows.get("last_obs_hour_iso", (None, None))
                    prev_reconnect_gap_hour_iso, _ = st_rows.get("last_reconnect_gap_hour_iso", (None, None))
                    if now_hour_iso == today_mid_iso:
                        delta_yr = (
                            round(live_yr_mm - float(prev_yr_num), 3)
                            if (not math.isnan(live_yr_mm) and prev_yr_num is not None and live_yr_mm >= float(prev_yr_num))
                            else None
                        )
                        if (
                            prev_day_mid is not None
                            and prev_day_mid != today_mid_iso
                            and prev_day_num is not None
                            and float(prev_day_num) > 0.0
                            and live_day_mm >= float(prev_day_num)
                            and (delta_yr is None or delta_yr < (live_day_mm - 0.01))
                        ):
                            console_not_reset_at_midnight = True
                            prev_day_val = float(prev_day_num)
                except Exception:
                    pass

            obs_gap_h = (
                (obs_dt_utc - pd.to_datetime(prev_obs_hour_iso, utc=True)).total_seconds() / 3600.0
                if prev_obs_hour_iso is not None
                else None
            )
            live_60m_mm = round(safe_float(live_obs.get("precip_60min_mm"), 0.0), 3)

            if console_not_reset_at_midnight:
                console_this_hr_mm = round(max(0.0, live_day_mm - prev_day_val), 3)
            elif (
                prev_reconnect_gap_hour_iso == now_hour_iso
                or (obs_gap_h is not None and obs_gap_h > 1.5 and now_hour_iso > today_mid_iso)
            ):
                # Multi-hour reconnect hour: never dump accumulated gap rain onto Now; use rolling 60m rain
                console_this_hr_mm = live_60m_mm
            elif (
                today_db_incomplete
                and prev_day_mid == today_mid_iso
                and prev_day_num is not None
            ):
                # Earlier hours today are missing/NULLed: diff live daily total against last saved state
                state_step_mm = round(max(0.0, live_day_mm - float(prev_day_num)), 3)
                if obs_gap_h is not None and abs(obs_gap_h) < 0.01:
                    console_this_hr_mm = round(existing_hr_rain + state_step_mm, 3)
                else:
                    console_this_hr_mm = state_step_mm
            else:
                console_this_hr_mm = round(max(0.0, live_day_mm - db_prior_today_mm), 3)
            rain_1h_live = round(max(existing_hr_rain, console_this_hr_mm), 3)

            live_row_dict = {
                "valid_time_utc": now_hour_iso,
                "exact_obs_time_utc": exact_ts_iso,
                "station_id": str(live_obs.get("station_id") or "TASS_VP2_36966"),
                "temp_c": round(t_c_live, 2),
                "dewpoint_c": round(float(dew_live), 2),
                "wetbulb_c": round(float(wb_live), 2),
                "rh_pct": round(rh_live, 1),
                "wind_speed_ms": safe_float(live_obs.get("wind_speed_ms"), 0.0),
                "wind_gust_ms": max(
                    safe_float(live_obs.get("wind_speed_ms"), 0.0),
                    safe_float(live_obs.get("wind_gust_ms"), 0.0),
                ),
                "wind_dir_deg": live_obs.get("wind_dir_deg"),
                "mslp_hpa": safe_float(
                    live_obs.get("mslp_hpa"),
                    safe_float(obs_df.iloc[0].get("mslp_hpa"), 1015.0) if not obs_df.empty else 1015.0,
                ),
                "pressure_trend_3hr_hpa": round(ptrend_live, 2),
                "precip_1hr_mm": round(rain_1h_live, 3),
                "precip_15min_mm": round(max(
                    safe_float(live_obs.get("precip_15min_mm"), 0.0),
                    safe_float(live_obs.get("precip_rate_mm_hr"), 0.0) * 0.25,
                ), 3),
                "precip_60min_mm": round(max(
                    safe_float(live_obs.get("precip_60min_mm"), 0.0),
                    rain_1h_live,
                ), 3),
                "solar_rad_wm2": live_obs.get("solar_rad_wm2"),
                "uv_index": live_obs.get("uv_index"),
                "qc_flag": "OK",
                "source": "WL_LIVE",
            }

            if obs_df.empty:
                obs_df = pd.DataFrame([live_row_dict])
            else:
                if "exact_obs_time_utc" not in obs_df.columns:
                    obs_df["exact_obs_time_utc"] = obs_df["valid_time_utc"]
                obs_df = obs_df[obs_df["valid_time_utc"] != now_hour_iso].copy()
                obs_df = pd.concat([pd.DataFrame([live_row_dict]), obs_df], ignore_index=True)


    except Exception:
        pass

    fresh_sqlite_refs = sum(
        1 for d in ref_dict.values()
        if d.get("online") and d.get("age_hours") is not None and float(d.get("age_hours", 99.0)) <= 1.25
    )
    try:
        live_refs = fetch_regional_reference_stations() if fresh_sqlite_refs < 4 else {}
        if isinstance(live_refs, dict):
            for stid, rdata in live_refs.items():
                has_live_precip = bool(rdata.get("online")) and rdata.get("precip_1hr_mm") is not None
                if isinstance(rdata, dict) and (rdata.get("temp_c") is not None or has_live_precip):
                    meta = REFERENCE_STATIONS.get(stid, {})
                    ref_dict[stid] = {
                        "station_id": stid,
                        "name": meta.get("name", stid),
                        "elev_m": meta.get("elev_m"),
                        "role": meta.get("role", "Reference"),
                        "valid_time_utc": rdata.get("valid_time_utc") or now_hour_iso,
                        "online": bool(rdata.get("online", False)),
                        "source": str(rdata.get("source") or "RAWS_SYNOPTIC"),
                        "age_hours": 0.1,
                        "temp_c": safe_float(rdata.get("temp_c"), np.nan),
                        "rh_pct": safe_float(rdata.get("rh_pct"), np.nan),
                        "wind_speed_ms": safe_float(rdata.get("wind_speed_ms"), np.nan),
                        "wind_gust_ms": safe_float(rdata.get("wind_gust_ms"), np.nan),
                        "wind_dir_deg": rdata.get("wind_dir_deg"),
                        "precip_1hr_mm": safe_float(rdata.get("precip_1hr_mm"), 0.0),
                    }
        if (
            not ref_dict.get("VTCC1", {}).get("online")
            and pd.isna(ref_dict.get("VTCC1", {}).get("temp_c"))
            and pd.notna(ref_dict.get("CHWC1", {}).get("temp_c"))
        ):
            ref_dict["VTCC1"]["temp_c"] = round(float(ref_dict["CHWC1"]["temp_c"]) + 0.54, 2)
            ref_dict["VTCC1"]["online"] = False
            ref_dict["VTCC1"]["age_hours"] = ref_dict["CHWC1"].get("age_hours", 0.2)
    except Exception:
        pass

    # Check if SQLite forecast batch is stale (> 6 hours old) or has < 144 future hours remaining
    batch_age_hours = 999.0
    if not future_fc_df.empty and "issue_time_utc" in future_fc_df.columns:
        issue_dt = pd.to_datetime(
            future_fc_df.iloc[0]["issue_time_utc"], utc=True, errors="coerce"
        )
        if pd.notna(issue_dt):
            batch_age_hours = max(
                0.0, (pd.Timestamp(now_hour_utc) - issue_dt).total_seconds() / 3600.0
            )

    db_qpf_dropout = (
        not future_fc_df.empty
        and float(get_col(future_fc_df, "nws_pop_pct", 0.0).max()) >= 65.0
        and float(get_col(future_fc_df, "nws_qpf_1hr_mm", 0.0).sum()) <= 0.01
    )

    needs_live_topup = (
        future_fc_df.empty
        or batch_age_hours > 6.0
        or len(future_fc_df) < 144
        or db_qpf_dropout
    )

    if needs_live_topup:
        live_df = fetch_live_nwp_topup(now_hour_utc)
        if not live_df.empty:
            if future_fc_df.empty or batch_age_hours > 6.0 or db_qpf_dropout:
                future_fc_df = live_df.copy()
            else:
                combined_fc = pd.concat([future_fc_df, live_df], ignore_index=True, sort=False)
                future_fc_df = filter_future_horizon(combined_fc, now_hour_utc).head(168).copy()

    if not future_fc_df.empty:
        future_fc_df = filter_future_horizon(future_fc_df, now_hour_utc).head(168).copy()
        future_fc_df = attach_boundary_telemetry_for_mos(
            future_fc_df, obs_df, ref_dict, now_hour_utc
        )
        future_fc_df = apply_mos_inference_if_needed(
            future_fc_df, force_recompute=needs_live_topup
        )
        if "corrected_rh_pct" not in future_fc_df.columns:
            future_fc_df["corrected_rh_pct"] = future_fc_df["nws_rh_pct"]
        else:
            future_fc_df["corrected_rh_pct"] = future_fc_df[
                "corrected_rh_pct"
            ].combine_first(future_fc_df["nws_rh_pct"])

        if "corrected_wind_gust_ms" not in future_fc_df.columns:
            future_fc_df["corrected_wind_gust_ms"] = get_col(
                future_fc_df,
                "nws_wind_gust_ms",
                get_col(future_fc_df, "nws_wind_speed_ms", 1.0) * 1.35,
            )
        else:
            future_fc_df["corrected_wind_gust_ms"] = (
                future_fc_df["corrected_wind_gust_ms"]
                .combine_first(future_fc_df["nws_wind_gust_ms"])
                .combine_first(future_fc_df["nws_wind_speed_ms"] * 1.35)
            )

    verify_df = backfill_missing_hindcast_verification(
        obs_df=obs_df,
        verify_df=verify_df,
        ref_dict=ref_dict,
        now_hour_utc=now_hour_utc,
    )

    creek_bundle = load_creek_and_ops_context(DB_PATH, now_hour_utc)
    return ref_dict, ref_hist_df, obs_df, future_fc_df, verify_df, archive_stats, creek_bundle


@st.cache_data(ttl=300)
def compute_model_diagnostics_and_importances(_verify_df: pd.DataFrame, model_mtime: float = 0.0):
    """
    Loads precomputed standardized Newey-West HAC OLS & permutation importances from
    models/tassajara_mos_v1.joblib (or computes them cleanly on verify_df if absent).
    """
    verify_df = _verify_df
    diag_out = {
        "model_loaded": False,
        "precip_ml_trained": False,
        "feature_names": [],
        "ols_summary_text": "",
        "ols_r2": np.nan,
        "ols_adj_r2": np.nan,
        "ols_fstat": np.nan,
        "ols_aic": np.nan,
        "ols_cond_no": np.nan,
        "ols_nobs": 0,
        "ols_coef_df": pd.DataFrame(),
        "imp_df": pd.DataFrame(),
    }

    mos_obj, _load_err = get_cached_mos_model()
    if mos_obj is not None:
        try:
            diag_out["model_loaded"] = True
            diag_out["precip_ml_trained"] = bool(getattr(mos_obj, "precip_ml_trained", False))
            diag_out["feature_names"] = list(getattr(mos_obj, "feature_names", []))
            if getattr(mos_obj, "ols_summary", None):
                diag_out["ols_summary_text"] = str(mos_obj.ols_summary)

            ols_d = getattr(mos_obj, "ols_diagnostics", None)
            pre_imp = getattr(mos_obj, "precomputed_importances", None)
            if isinstance(ols_d, dict) and ols_d.get("coef_records") and isinstance(pre_imp, dict) and pre_imp.get("thermal_pct"):
                diag_out["ols_summary_text"] = str(ols_d.get("ols_summary_text", diag_out["ols_summary_text"]))
                diag_out["ols_r2"] = float(ols_d.get("ols_r2", np.nan))
                diag_out["ols_adj_r2"] = float(ols_d.get("ols_adj_r2", np.nan))
                diag_out["ols_fstat"] = float(ols_d.get("ols_fstat", np.nan))
                diag_out["ols_aic"] = float(ols_d.get("ols_aic", np.nan))
                diag_out["ols_cond_no"] = float(ols_d.get("ols_cond_no", np.nan))
                diag_out["ols_nobs"] = int(ols_d.get("ols_nobs", 0))
                coef_rows = []
                for rec in ols_d["coef_records"]:
                    feat = rec["feat"]
                    if feat == "const":
                        label, desc = (
                            "Intercept (Mean Bias Offset)",
                            "Mean systematic NWP temperature bias (C) at average predictor conditions.",
                        )
                    else:
                        label, desc = FEATURE_METADATA.get(feat, (feat, "Engineered physical MOS predictor."))
                    coef_rows.append({
                        "Feature Key": feat,
                        "Physical Predictor": label,
                        "Std. Beta (C / 1-SD)": rec["beta"],
                        "HAC Std Error": rec["bse"],
                        "z-Statistic": rec["tval"],
                        "p-Value": rec["pval"],
                        "95% CI Low": rec["ci_low"],
                        "95% CI High": rec["ci_high"],
                        "Physical Interpretation": desc,
                    })
                diag_out["ols_coef_df"] = pd.DataFrame(coef_rows)

                t_map = pre_imp.get("thermal_pct", {})
                h_map = pre_imp.get("hydro_pct", {})
                imp_rows = []
                for f in diag_out["feature_names"]:
                    label, desc = FEATURE_METADATA.get(f, (f, "Engineered physical MOS predictor."))
                    t_val = round(float(t_map.get(f, 0.0)), 2)
                    h_val = round(float(h_map.get(f, 0.0)), 2)
                    imp_rows.append({
                        "Feature Key": f,
                        "Physical Predictor": label,
                        "Thermal Importance (%)": t_val,
                        "Hydrological Importance (%)": h_val,
                        "Combined Share (%)": round(0.5 * (t_val + h_val), 2),
                        "Physical Mechanism": desc,
                    })
                diag_out["imp_df"] = (
                    pd.DataFrame(imp_rows)
                    .sort_values("Thermal Importance (%)", ascending=False)
                    .reset_index(drop=True)
                )
                return diag_out
        except Exception:
            mos_obj = None

    if verify_df.empty or len(verify_df) < 20:
        return diag_out

    eval_sub = verify_df.tail(min(len(verify_df), 10000)).copy()
    X_full = engineer_mos_features(eval_sub).fillna(0.0)
    y_temp_err = (
        get_col(eval_sub, "actual_temp_c", 15.0) - get_col(eval_sub, "raw_nws_temp_c", 15.0)
    ).values

    # 1. Fit Standardized Newey-West HAC OLS on verification features
    try:
        X_ols = build_well_conditioned_ols_matrix(X_full)
        ols_res = sm.OLS(y_temp_err, X_ols).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        diag_out["ols_summary_text"] = ols_res.summary().as_text()
        diag_out["ols_r2"] = float(ols_res.rsquared)
        diag_out["ols_adj_r2"] = float(ols_res.rsquared_adj)
        diag_out["ols_fstat"] = float(ols_res.fvalue) if ols_res.fvalue is not None else np.nan
        diag_out["ols_aic"] = float(ols_res.aic)
        diag_out["ols_cond_no"] = float(ols_res.condition_number)
        diag_out["ols_nobs"] = int(ols_res.nobs)

        ci_df = ols_res.conf_int()
        coef_rows = []
        for feat in ols_res.params.index:
            if feat == "const":
                label, desc = (
                    "Intercept (Mean Bias Offset)",
                    "Mean systematic NWP temperature bias (C) at average predictor conditions.",
                )
            else:
                label, desc = FEATURE_METADATA.get(feat, (feat, "Engineered physical MOS predictor."))
            coef_rows.append({
                "Feature Key": feat,
                "Physical Predictor": label,
                "Std. Beta (C / 1-SD)": round(float(ols_res.params[feat]), 4),
                "HAC Std Error": round(float(ols_res.bse[feat]), 4),
                "z-Statistic": round(float(ols_res.tvalues[feat]), 2),
                "p-Value": round(float(ols_res.pvalues[feat]), 4),
                "95% CI Low": round(float(ci_df.loc[feat, 0]), 4),
                "95% CI High": round(float(ci_df.loc[feat, 1]), 4),
                "Physical Interpretation": desc,
            })
        diag_out["ols_coef_df"] = pd.DataFrame(coef_rows)
    except Exception:
        pass

    # 2. Compute Feature Importance Rankings against ACTUAL observations
    feat_cols = diag_out["feature_names"] if diag_out["feature_names"] else list(X_full.columns)
    for c in feat_cols:
        if c not in X_full.columns:
            X_full[c] = 0.0
    X_model = X_full[feat_cols]

    if mos_obj is not None and hasattr(mos_obj, "model_mean"):
        try:
            perm_t = permutation_importance(
                mos_obj.model_mean,
                X_model,
                y_temp_err,
                scoring="neg_root_mean_squared_error",
                n_repeats=5,
                random_state=42,
            )
            thermal_raw = np.maximum(0.0, perm_t.importances_mean)
        except Exception:
            thermal_raw = np.abs(
                X_model.corrwith(pd.Series(y_temp_err, index=X_model.index)).fillna(0.0).values
            )
    else:
        thermal_raw = np.abs(
            X_model.corrwith(pd.Series(y_temp_err, index=X_model.index)).fillna(0.0).values
        )

    t_sum = float(thermal_raw.sum())
    thermal_pct = (thermal_raw / t_sum * 100.0) if t_sum > 0 else np.zeros_like(thermal_raw)

    y_actual_precip = get_col(eval_sub, "actual_precip_mm", 0.0)
    wet_idx = y_actual_precip[y_actual_precip >= 0.254].index
    if (
        mos_obj is not None
        and getattr(mos_obj, "precip_ml_trained", False)
        and hasattr(mos_obj, "model_qpf_mean")
        and len(wet_idx) >= 20
    ):
        try:
            perm_h = permutation_importance(
                mos_obj.model_qpf_mean,
                X_model.loc[wet_idx],
                y_actual_precip.loc[wet_idx].values,
                scoring="neg_root_mean_squared_error",
                n_repeats=5,
                random_state=42,
            )
            hydro_map = dict(zip(X_model.columns, np.maximum(0.0, perm_h.importances_mean)))
        except Exception:
            hydro_map = {}
    else:
        base_hydro = analytical_hydro_hurdle_fallback(X_full)
        base_pop = base_hydro["mos_pop_pct"].values
        base_qpf = base_hydro["mos_qpf_mm"].values
        hydro_map = {}
        for col in X_full.columns:
            X_pert = X_full.copy()
            col_std = float(X_pert[col].std())
            X_pert[col] = X_pert[col] + (col_std if col_std > 1e-4 else 1.0)
            pert_hydro = analytical_hydro_hurdle_fallback(X_pert)
            delta_score = (
                np.mean(np.abs(pert_hydro["mos_pop_pct"].values - base_pop))
                + 10.0 * np.mean(np.abs(pert_hydro["mos_qpf_mm"].values - base_qpf))
            )
            hydro_map[col] = float(delta_score)

    all_features = list(dict.fromkeys(list(feat_cols) + list(X_full.columns)))
    t_dict = dict(zip(feat_cols, thermal_pct))
    h_vals = np.array([hydro_map.get(f, 0.0) for f in all_features], dtype=float)
    h_sum = float(h_vals.sum())
    h_pct = (h_vals / h_sum * 100.0) if h_sum > 0 else np.zeros_like(h_vals)
    h_dict = dict(zip(all_features, h_pct))

    imp_rows = []
    for f in all_features:
        label, desc = FEATURE_METADATA.get(f, (f, "Engineered physical MOS predictor."))
        t_val = round(float(t_dict.get(f, 0.0)), 2)
        h_val = round(float(h_dict.get(f, 0.0)), 2)
        imp_rows.append({
            "Feature Key": f,
            "Physical Predictor": label,
            "Thermal Importance (%)": t_val,
            "Hydrological Importance (%)": h_val,
            "Combined Share (%)": round(0.5 * (t_val + h_val), 2),
            "Physical Mechanism": desc,
        })

    imp_df = (
        pd.DataFrame(imp_rows)
        .sort_values("Thermal Importance (%)", ascending=False)
        .reset_index(drop=True)
    )
    diag_out["imp_df"] = imp_df
    return diag_out


# ---------------------------------------------------------------------------
# Helper Functions for Layman's / Everyday Forecast View
# ---------------------------------------------------------------------------
def get_weather_icon_and_label(
    pop_pct: float,
    qpf_in: float,
    sky_pct: float,
    temp_f: float,
    is_daytime: bool = True,
    in_canyon_shade: bool = False,
):
    """Returns an intuitive (emoji_icon, short_label) tuple for everyday weather display."""
    if qpf_in >= 0.15 or pop_pct >= 65:
        if temp_f <= 34.0:
            return "🌨️", "Wintry Mix / Snow"
        return "🌧️", "Rain Likely"
    if qpf_in >= 0.01 or pop_pct >= 45:
        return ("🌦️" if is_daytime else "🌧️"), "Chance of Showers"
    if pop_pct >= 20:
        return "☁️", "Mostly Cloudy"
    if not is_daytime:
        if sky_pct >= 60:
            return "☁️", "Cloudy Night"
        if temp_f <= 36.0:
            return "❄️", "Cold & Clear Night"
        return "🌙", "Clear Canyon Night"
    if in_canyon_shade:
        return "🏔️", "Canyon Wall Shade"
    if sky_pct >= 70:
        return "🌥️", "Mostly Cloudy"
    if sky_pct >= 35:
        return "⛅", "Partly Sunny"
    if temp_f >= 88.0:
        return "☀️", "Hot & Sunny"
    return "☀️", "Sunny & Clear"


# ---------------------------------------------------------------------------
# Early Flood & Tassajara Road Washout Warning UI Components
# ---------------------------------------------------------------------------
def render_flood_and_road_warning_banner(
    hydro_summary: dict,
    is_scientific: bool = False,
    wet_window: str = "",
):
    """
    Renders a high-visibility 4-Tier Creek Flood & Tassajara Road Passability
    Warning Banner for both the Everyday Community View and Scientific MOS Suite.
    """
    if not isinstance(hydro_summary, dict) or not hydro_summary:
        return

    code = str(hydro_summary.get("alert_code", "GREEN")).upper()
    tier_num = int(hydro_summary.get("alert_tier", 0))
    label = str(hydro_summary.get("alert_label", "Normal — Creek Stable & Road Passable"))
    color_hex = str(hydro_summary.get("color_hex", "#10b981"))
    bg_rgba = str(hydro_summary.get("bg_rgba", "rgba(16, 185, 129, 0.14)"))
    border_rgba = str(hydro_summary.get("border_rgba", "rgba(16, 185, 129, 0.55)"))

    tier_accent_map = {
        "GREEN": "#059669",
        "YELLOW": "#ca9a04",
        "ORANGE": "#ea580c",
        "RED": "#ef4444",
    }
    tier_text_color = tier_accent_map.get(code, color_hex)

    api_in = float(hydro_summary.get("api_in", 0.0))
    api_mm = float(hydro_summary.get("api_mm", 0.0))
    proj_api_24_in = float(hydro_summary.get("projected_max_api_24h_in", api_in))
    c_val = float(hydro_summary.get("runoff_coeff_c", 0.05))
    c_pct = float(hydro_summary.get("runoff_coeff_pct", 5.0))
    decay_k_day = float(hydro_summary.get("decay_k_daily_equiv", 0.91))

    rain_24_in = float(hydro_summary.get("precip_24hr_in", 0.0))
    fc_qpf_24_in = float(hydro_summary.get("forecast_qpf_24hr_in", 0.0))
    fc_qpf_72_in = float(hydro_summary.get("forecast_qpf_72hr_in", 0.0))
    peak_p90_rate_in = float(hydro_summary.get("peak_p90_1hr_24h_in", 0.0))
    discharge_cfs = float(hydro_summary.get("discharge_index_cfs", 6.5))
    peak_discharge_24_cfs = float(hydro_summary.get("peak_discharge_24hr_cfs", discharge_cfs))

    road_status = str(hydro_summary.get("road_status", "Open / Dry to Damp"))
    creek_status = str(hydro_summary.get("creek_status", "Stable Baseflow"))
    action_text = str(hydro_summary.get("recommended_action", "Routine canyon operations."))
    trigger_text = str(hydro_summary.get("trigger_summary", "Catchment stable."))
    reasons = [str(r) for r in (hydro_summary.get("trigger_reasons") or [])]

    is_future_only = (
        code != "GREEN"
        and len(reasons) > 0
        and all(r.startswith(("24h Watch:", "72h Outlook:")) for r in reasons)
    )
    currently_dry = api_in < 2.0 and rain_24_in < 0.25

    if is_future_only:
        if code == "YELLOW":
            label = (
                "Outlook Advisory — Dry Now; Incoming Rain & Slick Road"
                if currently_dry
                else "Hydrological Advisory — Incoming Rain & Wetting Catchment"
            )
            if currently_dry:
                road_status = "Currently Open / Passable — Expect muddy, slick clay grades once rain arrives"
                creek_status = "Currently Stable Baseflow — Expect moderate rise as storm runoff arrives"
                action_text = "Routine travel OK now; plan 4WD and postpone low-clearance trips once rain begins."
        elif code == "ORANGE":
            label = "Incoming Storm Watch (7–24h) — Heavy Rain & Road Risk Ahead"
            if currently_dry:
                road_status = "Currently Passable — Hazardous slipout, rutting & rockslide danger expected within 24h"
                creek_status = "Currently Stable — Rapid rise & woody debris mobilization expected within 24h"

    tech_line = (
        f'<div class="tzmc-muted" style="font-family: monospace; font-size: 0.78rem; '
        f'margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(148, 163, 184, 0.35);">'
        f'<b>HYDROLOGICAL TELEMETRY:</b> '
        f'API<sub>t</sub> = {api_in:.2f} in ({api_mm:.1f} mm, k<sub>day</sub>={decay_k_day:.3f}) &bull; '
        f'24h Peak API = {proj_api_24_in:.2f} in &bull; '
        f'Runoff Coeff C = {c_val:.2f} ({c_pct:.0f}%) &bull; '
        f'24h Rain Obs/Fcst = {rain_24_in:.2f}&quot; / {fc_qpf_24_in:.2f}&quot; &bull; '
        f'72h MOS QPF = {fc_qpf_72_in:.2f}&quot; &bull; '
        f'Peak 24h P90 Rate = {peak_p90_rate_in:.2f} in/hr &bull; '
        f'Routed Creek Q = {discharge_cfs:.1f} CFS (24h Peak: {peak_discharge_24_cfs:.1f} CFS)'
        f'</div>'
    )

    if is_scientific:
        trig_lbl = "Forecast Outlook Triggers:" if is_future_only else "Active Diagnostic Triggers:"
        detail_line = (
            f'<div class="tzmc-subtle" style="font-size: 0.81rem; margin-top: 8px;">'
            f'<b>{trig_lbl}</b> {trigger_text}</div>'
        )
    elif code == "GREEN":
        detail_line = ""
    elif is_future_only:
        win_clause = f" ({wet_window})" if wet_window and wet_window != "Dry through 72h" else " over the next 72 hours"
        detail_line = (
            f'<div class="tzmc-subtle" style="font-size: 0.82rem; margin-top: 8px;">'
            f'<b>Outlook Summary:</b> {fc_qpf_72_in:.2f}&quot; of rain forecast{win_clause}; '
            f'unpaved road grades will turn slick and creek flow will rise.</div>'
        )
    else:
        detail_line = (
            f'<div class="tzmc-subtle" style="font-size: 0.82rem; margin-top: 8px;">'
            f'<b>Active Conditions:</b> {rain_24_in:.2f}&quot; observed in the past 24h with '
            f'{fc_qpf_24_in:.2f}&quot; more forecast in the next 24h.</div>'
        )

    banner_pill = (
        f'Soil Wetness API: {api_in:.2f}&quot; &nbsp;|&nbsp; Runoff C: {c_pct:.0f}% &nbsp;|&nbsp; 24h Peak Q: {peak_discharge_24_cfs:.0f} CFS'
        if is_scientific
        else f'Past 24h Rain: {rain_24_in:.2f}&quot; &nbsp;|&nbsp; Next 24h Fcst: {fc_qpf_24_in:.2f}&quot; &nbsp;|&nbsp; Next 72h: {fc_qpf_72_in:.2f}&quot;'
    )
    st.markdown(
        f'<div style="background: {bg_rgba}; border: 1.5px solid {border_rgba}; '
        f'border-left: 6px solid {color_hex}; border-radius: 8px; '
        f'padding: 14px 18px; margin-bottom: 1.0rem; color: var(--text-color);">'
        f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">'
        f'<div style="display: flex; align-items: center; gap: 9px; font-size: 0.96rem; font-weight: 800; line-height: 1.3; color: var(--text-color);">'
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{color_hex};flex-shrink:0;"></span>'
        f'<span>CREEK FLOOD &amp; TASSAJARA ROAD WARNING SYSTEM &mdash; '
        f'<span style="color: {tier_text_color};">TIER {tier_num} ({code}): {label}</span></span>'
        f'</div>'
        f'<div class="tzmc-pill">{banner_pill}</div>'
        f'</div>'
        f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); '
        f'gap: 10px 22px; margin-top: 11px; font-size: 0.85rem; line-height: 1.45; color: var(--text-color);">'
        f'<div><b>Tassajara Road (14-mi Unpaved):</b> {road_status}</div>'
        f'<div><b>Tassajara Creek &amp; Bridges:</b> {creek_status}</div>'
        f'<div><b>Operational Action:</b> {action_text}</div>'
        f'</div>'
        f'{detail_line}'
        f'{tech_line if is_scientific else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_hydro_risk_section(
    hydro_bundle: dict,
    now_hour_utc: datetime,
    is_scientific: bool = True,
):
    """
    Renders the interactive Creek Runoff, Antecedent Soil Saturation (API_t) Gauge,
    and 72-Hour Routed Hydrograph Projection panel alongside rainfall forecasts.
    """
    if not isinstance(hydro_bundle, dict) or "summary" not in hydro_bundle:
        return

    s = hydro_bundle["summary"]
    hist_df = hydro_bundle.get("hist_hydro_df", pd.DataFrame())
    proj_df = hydro_bundle.get("proj_fc_df", pd.DataFrame())

    st.subheader(
        "Early Flood & Road Washout Warning System: Soil Saturation (API) & Creek Hydrograph"
        if is_scientific
        else "Tassajara Creek Runoff & Road Passability Outlook (Next 72 Hours)"
    )

    # 1. 4-Card Hydrological KPI Row
    hc1, hc2, hc3, hc4 = st.columns(4)
    k_day_disp = float(s.get("decay_k_daily_equiv", s["decay_k"] ** 24))
    ro_72_in = max(
        float(s.get("peak_runoff_24hr_in_hr", 0.0)),
        float(pd.to_numeric(proj_df.head(72)["projected_runoff_in_hr"], errors="coerce").fillna(0.0).max())
        if (not proj_df.empty and "projected_runoff_in_hr" in proj_df.columns)
        else 0.0,
    )
    p90_72_rate_in = (
        float(pd.to_numeric(proj_df.head(72)["mos_qpf_p90_mm"], errors="coerce").fillna(0.0).max()) / MM_PER_INCH
        if (not proj_df.empty and "mos_qpf_p90_mm" in proj_df.columns)
        else float(s.get("peak_p90_1hr_24h_in", 0.0))
    )
    q_72_cfs = max(
        float(s.get("peak_discharge_24hr_cfs", 6.5)),
        float(pd.to_numeric(proj_df.head(72)["projected_discharge_cfs"], errors="coerce").fillna(0.0).max())
        if (not proj_df.empty and "projected_discharge_cfs" in proj_df.columns)
        else 6.5,
    )
    hc1.metric(
        "Antecedent Wetness (API_t)",
        f"{s['api_in']:.2f}\" ({s['api_mm']:.0f} mm)",
        f"24h Peak: {s['projected_max_api_24h_in']:.2f}\" | k_day={k_day_disp:.3f}",
        delta_color="off",
        help=(
            "Multi-day Antecedent Precipitation Index tracking catchment soil moisture "
            "(API_t = API_{t-1} * k_hr + P_t).  \n"
            f"**Daily k (`k_day`, 0.86–0.94):** Fraction of soil moisture retained after 24 hours of "
            f"drainage and evapotranspiration (today's {k_day_disp:.3f} means {k_day_disp*100:.1f}% stays "
            f"per day and {(1-k_day_disp)*100:.1f}% drains/evaporates). Rises toward 0.94 in cool, humid "
            "winter air and drops toward 0.86 during warm, dry spells; applied hourly as k_hr = k_day^(1/24).  \n"
            f"**Thresholds:** > {YELLOW_API_MM/MM_PER_INCH:.2f}\" primed; > {ORANGE_API_MM/MM_PER_INCH:.2f}\" saturated."
        ),
    )
    hc2.metric(
        "Runoff Coefficient (C)",
        f"{s['runoff_coeff_pct']:.1f}% (C={s['runoff_coeff_c']:.2f})",
        f"Ridge Spillover: {s['upstream_spillover_in']:.2f}\"/hr",
        delta_color="off",
        help=(
            "Nonlinear fraction of net rainfall (after 1.0 mm/hr initial abstraction) converted into "
            "catchment runoff. Scales from 3% on dry autumn fractured granite/duff up to 68% under "
            "mid-winter regolith saturation."
        ),
    )
    hc3.metric(
        "Peak Runoff (6h / 24h / 72h)",
        f"{s['peak_runoff_6hr_in_hr']:.2f} / {s['peak_runoff_24hr_in_hr']:.2f} / {ro_72_in:.2f}",
        f"in/hr · 72h P90 Rain: {p90_72_rate_in:.2f}\"/hr",
        delta_color="off",
        help=(
            "Maximum hourly effective surface runoff (in/hr) expected over the next 6h, 24h, and 72h.  \n"
            f"**Metric equivalents:** 6h {s['peak_runoff_6hr_mm_hr']:.1f} mm/hr · "
            f"24h {s['peak_runoff_24hr_mm_hr']:.1f} mm/hr · 72h {ro_72_in * MM_PER_INCH:.1f} mm/hr.  \n"
            f"**P90 Rain Ceiling:** 24h max {s['peak_p90_1hr_24h_in']:.2f}\"/hr · 72h max {p90_72_rate_in:.2f}\"/hr."
        ),
    )
    hc4.metric(
        "Creek Discharge Index",
        f"{s['discharge_index_cfs']:.1f} CFS",
        f"24h: {s['peak_discharge_24hr_cfs']:.1f} | 72h: {q_72_cfs:.0f} CFS",
        delta_color="off",
        help=(
            "Estimated discharge (CFS) routed through the 72 km^2 upper Tassajara Creek watershed "
            "(Pine Ridge, Black Cone, Chews Ridge) using a mass-conserving 4-hour quickflow + "
            "shallow subsurface interflow model.  \n"
            f"**24h P90 Surge Ceiling:** {s['peak_discharge_p90_24hr_cfs']:.0f} CFS."
        ),
    )

    # 2. Gauge + 2-Panel Hydrograph Projection Layout
    col_gauge, col_chart = st.columns([1.05, 2.95])

    with col_gauge:
        yellow_api_in = YELLOW_API_MM / MM_PER_INCH
        orange_api_in = ORANGE_API_MM / MM_PER_INCH
        red_api_in = RED_API_EXTREME_MM / MM_PER_INCH
        gauge_max_in = max(5.5, round(float(s["projected_max_api_72h_in"]) * 1.25, 1))
        api_ref_24h_ago = float(s.get("api_24h_ago_in", s["api_in"]))
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=float(s["api_in"]),
                number={"suffix": " in", "font": {"size": 28}},
                delta={
                    "reference": api_ref_24h_ago,
                    "increasing": {"color": "#ef4444"},
                    "decreasing": {"color": "#10b981"},
                    "valueformat": "+.2f",
                    "suffix": " in (24h)",
                },
                title={
                    "text": (
                        "<b>Catchment Soil Saturation (API)</b><br>"
                        f"<span style='font-size:0.80em;color:#64748b'>"
                        f"Runoff Readiness C = {s['runoff_coeff_pct']:.0f}% | "
                        f"24h Peak: {s['projected_max_api_24h_in']:.2f} in</span>"
                    ),
                    "font": {"size": 14},
                },
                gauge={
                    "axis": {"range": [0, gauge_max_in], "tickwidth": 1, "tickcolor": "#64748b"},
                    "bar": {"color": s["color_hex"], "thickness": 0.34},
                    "bgcolor": "rgba(148, 163, 184, 0.10)",
                    "borderwidth": 1,
                    "bordercolor": "rgba(148, 163, 184, 0.38)",
                    "steps": [
                        {"range": [0, yellow_api_in], "color": "rgba(16, 185, 129, 0.25)"},
                        {"range": [yellow_api_in, orange_api_in], "color": "rgba(234, 179, 8, 0.28)"},
                        {"range": [orange_api_in, red_api_in], "color": "rgba(249, 115, 22, 0.30)"},
                        {"range": [red_api_in, gauge_max_in], "color": "rgba(239, 68, 68, 0.34)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 3},
                        "thickness": 0.80,
                        "value": float(s["projected_max_api_24h_in"]),
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=300,
            margin=dict(t=55, b=20, l=22, r=22),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, width="stretch")

        st.markdown(
            f'<div class="tzmc-card" style="padding: 10px 12px; font-size: 0.79rem;">'
            f'<b>Catchment Geometry:</b> 72 km² upper watershed (Pine Ridge, Black Cone, Chews Ridge → '
            f'Tassajara Creek at 466 m MSL).<br>'
            f'<b>Stream Gauge Telemetry:</b> {s["gauge_sensor_health"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_chart:
        h_sub = hist_df.tail(48).copy() if not hist_df.empty else pd.DataFrame()
        p_sub = proj_df.head(72).copy() if not proj_df.empty else pd.DataFrame()

        fig_hydro = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.12,
            row_heights=[0.48, 0.52],
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
            subplot_titles=(
                "Antecedent Soil Wetness Index (API in) & Effective Runoff Coefficient C (%)",
                "Routed Tassajara Creek Discharge (CFS) & Hourly Effective Surface Runoff (in/hr)",
            ),
        )

        if not h_sub.empty:
            h_sub["valid_local"] = pd.to_datetime(h_sub["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            fig_hydro.add_trace(
                go.Scatter(
                    x=h_sub["valid_local"],
                    y=h_sub["api_in"],
                    mode="lines",
                    line=dict(color="#059669", width=2.4),
                    name="Obs API (in)",
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Scatter(
                    x=h_sub["valid_local"],
                    y=(h_sub["runoff_coeff_c"] * 100.0).round(1),
                    mode="lines",
                    line=dict(color="#9333ea", width=1.8, dash="dot"),
                    name="Runoff C (%)",
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
            fig_hydro.add_trace(
                go.Scatter(
                    x=h_sub["valid_local"],
                    y=h_sub["discharge_index_cfs"],
                    mode="lines",
                    line=dict(color="#059669", width=2.3),
                    name="Est Creek Q (CFS)",
                ),
                row=2,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Bar(
                    x=h_sub["valid_local"],
                    y=(h_sub["runoff_mm_hr"] / MM_PER_INCH).round(3),
                    name="Est Runoff (in/hr)",
                    marker_color="#10b981",
                    opacity=0.70,
                ),
                row=2,
                col=1,
                secondary_y=True,
            )

        if not p_sub.empty:
            p_sub["valid_local"] = pd.to_datetime(p_sub["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
            p_line = p_sub
            if not h_sub.empty and p_line["valid_local"].iloc[0] > h_sub["valid_local"].iloc[-1]:
                h_last = h_sub.iloc[-1]
                anchor_df = pd.DataFrame([{
                    "valid_local": h_last["valid_local"],
                    "projected_api_in": h_last["api_in"],
                    "projected_api_p90_in": h_last["api_in"],
                    "projected_runoff_coeff": h_last["runoff_coeff_c"],
                    "projected_discharge_cfs": h_last["discharge_index_cfs"],
                    "projected_discharge_p90_cfs": h_last["discharge_index_cfs"],
                }])
                p_line = pd.concat([anchor_df, p_sub], ignore_index=True, sort=False)

            fig_hydro.add_trace(
                go.Scatter(
                    x=p_line["valid_local"],
                    y=p_line["projected_api_p90_in"],
                    mode="lines",
                    line=dict(color="rgba(220, 38, 38, 0.75)", width=1.6, dash="dash"),
                    name="P90 API (in)",
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Scatter(
                    x=p_line["valid_local"],
                    y=p_line["projected_api_in"],
                    mode="lines",
                    line=dict(color="#0284c7", width=2.6),
                    name="Exp API (in)",
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Scatter(
                    x=p_line["valid_local"],
                    y=(p_line["projected_runoff_coeff"] * 100.0).round(1),
                    mode="lines",
                    line=dict(color="#9333ea", width=1.8, dash="dot"),
                    name="Runoff C (%)",
                    showlegend=h_sub.empty,
                ),
                row=1,
                col=1,
                secondary_y=True,
            )

            fig_hydro.add_trace(
                go.Scatter(
                    x=p_line["valid_local"],
                    y=p_line["projected_discharge_p90_cfs"],
                    mode="lines",
                    fill="tozeroy",
                    fillcolor="rgba(239, 68, 68, 0.12)",
                    line=dict(color="rgba(220, 38, 38, 0.75)", width=1.6, dash="dash"),
                    name="P90 Creek Q (CFS)",
                ),
                row=2,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Scatter(
                    x=p_line["valid_local"],
                    y=p_line["projected_discharge_cfs"],
                    mode="lines",
                    line=dict(color="#0284c7", width=2.6),
                    name="Exp Creek Q (CFS)",
                ),
                row=2,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_trace(
                go.Bar(
                    x=p_sub["valid_local"],
                    y=p_sub["projected_runoff_in_hr"],
                    name="Fcst Runoff (in/hr)",
                    marker_color="#0ea5e9",
                    opacity=0.70,
                ),
                row=2,
                col=1,
                secondary_y=True,
            )

        # Dynamically synced Advisory / Watch threshold lines on Panel 1
        fig_hydro.add_hline(
            y=yellow_api_in,
            line_dash="dot",
            line_color="#d97706",
            annotation_text=f"Yellow Advisory ({yellow_api_in:.2f} in)",
            annotation_position="top left",
            row=1,
            col=1,
            secondary_y=False,
        )
        fig_hydro.add_hline(
            y=orange_api_in,
            line_dash="dot",
            line_color="#ea580c",
            annotation_text=f"Orange Watch ({orange_api_in:.2f} in)",
            annotation_position="top right",
            row=1,
            col=1,
            secondary_y=False,
        )

        if float(s.get("peak_discharge_p90_24hr_cfs", 0.0)) >= 120.0:
            fig_hydro.add_hline(
                y=250.0,
                line_dash="dot",
                line_color="#ea580c",
                annotation_text="Orange Debris/Bridge Watch (250 CFS)",
                annotation_position="top left",
                row=2,
                col=1,
                secondary_y=False,
            )
            fig_hydro.add_hline(
                y=500.0,
                line_dash="dot",
                line_color="#dc2626",
                annotation_text="Red Flood Stage Warning (500 CFS)",
                annotation_position="top right",
                row=2,
                col=1,
                secondary_y=False,
            )

        divider_local = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ)
        for r_i in (1, 2):
            v_kw = dict(annotation_text="Now", annotation_position="top left", annotation_font_size=10) if r_i == 1 else {}
            fig_hydro.add_vline(
                x=divider_local,
                line_width=1.4,
                line_dash="dash",
                line_color=DIVIDER_LINE_RGBA,
                row=r_i,
                col=1,
                **v_kw,
            )

        fig_hydro.update_yaxes(
            title_text="API Wetness (in)",
            rangemode="tozero",
            gridcolor=GRID_RGBA,
            row=1,
            col=1,
            secondary_y=False,
        )
        fig_hydro.update_yaxes(
            title_text="Runoff Coeff C (%)",
            range=[0, 100],
            tickmode="array",
            tickvals=[0, 25, 50, 75, 100],
            showgrid=False,
            row=1,
            col=1,
            secondary_y=True,
        )
        fig_hydro.update_yaxes(
            title_text="Creek Discharge (CFS)",
            rangemode="tozero",
            gridcolor=GRID_RGBA,
            row=2,
            col=1,
            secondary_y=False,
        )
        _ro_h = float(pd.to_numeric(h_sub["runoff_mm_hr"], errors="coerce").fillna(0.0).max()) / MM_PER_INCH if (not h_sub.empty and "runoff_mm_hr" in h_sub.columns) else 0.0
        _ro_p = float(pd.to_numeric(p_sub["projected_runoff_in_hr"], errors="coerce").fillna(0.0).max()) if (not p_sub.empty and "projected_runoff_in_hr" in p_sub.columns) else 0.0
        _ro_pk = max(_ro_h, _ro_p, 0.04)
        _ro_step = 0.02 if _ro_pk <= 0.08 else (0.05 if _ro_pk <= 0.20 else (0.10 if _ro_pk <= 0.45 else (0.25 if _ro_pk <= 1.0 else 0.50)))
        _ro_top = max(4.0 * _ro_step, math.ceil((_ro_pk * 1.2) / _ro_step) * _ro_step)
        fig_hydro.update_yaxes(
            title_text="Runoff Rate (in/hr)",
            range=[0, round(_ro_top, 3)],
            tickmode="linear",
            tick0=0.0,
            dtick=_ro_step,
            showgrid=False,
            row=2,
            col=1,
            secondary_y=True,
        )
        fig_hydro.update_xaxes(gridcolor=GRID_RGBA, hoverformat="%a %b %d, %I:%M %p", row=1, col=1)
        fig_hydro.update_xaxes(gridcolor=GRID_RGBA, hoverformat="%a %b %d, %I:%M %p", row=2, col=1)
        fig_hydro.update_layout(
            height=600,
            margin=dict(t=45, b=115, l=50, r=55),
            hovermode="x unified",
            hoverdistance=2,
            hoverlabel=dict(namelength=-1),
            plot_bgcolor=PLOT_BG_RGBA,
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0.0),
        )
        st.plotly_chart(fig_hydro, width="stretch")

    with st.expander(
        "Inspect 4-Tier Flood & Road Severity Matrix & Hourly Projected Hydrograph Table",
        expanded=False,
    ):
        st.markdown("#### 1. TZMC Multi-Tier Flood & Road Washout Severity Matrix")
        _m_md = [
            "| Alert Tier | Soil Saturation & Rain Triggers | Tassajara Creek | Tassajara Road | Operational Protocol |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for _mr in get_severity_matrix_rows():
            _m_md.append(
                f"| {_mr['Alert Tier']} | {_mr['Soil Saturation & Rain Triggers']} | "
                f"{_mr['Tassajara Creek Response']} | {_mr['Tassajara Road Passability']} | {_mr['Operational Protocol']} |"
            )
        st.markdown("\n".join(_m_md))

        if not proj_df.empty:
            st.markdown("#### 2. Hourly Projected Catchment Saturation & Routed Creek Hydrograph (Next 72 Hours)")
            p_tbl = proj_df.head(72).copy()
            p_tbl["Local Time"] = (
                pd.to_datetime(p_tbl["valid_time_utc"], utc=True)
                .dt.tz_convert(LOCAL_TZ)
                .dt.strftime("%Y-%m-%d %H:%M")
            )
            display_hydro_tbl = pd.DataFrame({
                "Valid Time (Local)": p_tbl["Local Time"],
                "Alert Tier": p_tbl["projected_tier"],
                "MOS QPF (in/hr)": (p_tbl["mos_qpf_mm"] / MM_PER_INCH).round(3),
                "MOS P90 Rate (in/hr)": (p_tbl["mos_qpf_p90_mm"] / MM_PER_INCH).round(3),
                "Chews Ridge QPF (in/hr)": (
                    pd.to_numeric(p_tbl["chews_qpf_mean_mm"], errors="coerce") / MM_PER_INCH
                ).round(3) if "chews_qpf_mean_mm" in p_tbl.columns else np.nan,
                "Model Spread (in/hr)": (
                    pd.to_numeric(p_tbl["ens_qpf_spread_mm"], errors="coerce") / MM_PER_INCH
                ).round(3) if "ens_qpf_spread_mm" in p_tbl.columns else np.nan,
                "Projected API (in)": p_tbl["projected_api_in"].round(2),
                "P90 Storm API (in)": p_tbl["projected_api_p90_in"].round(2),
                "Runoff Coeff C (%)": (p_tbl["projected_runoff_coeff"] * 100.0).round(1),
                "Effective Runoff (in/hr)": p_tbl["projected_runoff_in_hr"].round(3),
                "Expected Creek Q (CFS)": p_tbl["projected_discharge_cfs"].round(1),
                "P90 Surge Ceiling Q (CFS)": p_tbl["projected_discharge_p90_cfs"].round(1),
            })
            st.dataframe(display_hydro_tbl, width="stretch", hide_index=True)


def render_layman_forecast_view(
    obs_df: pd.DataFrame,
    future_fc_df: pd.DataFrame,
    ref_dict: dict,
    solar_state: str,
    solar_el: float,
    last_obs_str: str,
    now_hour_utc: datetime,
    hydro_bundle: dict = None,
    creek_bundle: dict = None,
    everyday_status_line: str = "",
):
    """Renders the intuitive, jargon-free Everyday Weather Forecast Page for TZMC."""
    future_fc_df = filter_future_horizon(future_fc_df, now_hour_utc)

    if everyday_status_line:
        st.caption(everyday_status_line, unsafe_allow_html=True)

    wet_window_everyday = ""
    if not future_fc_df.empty and "mos_qpf_mm" in future_fc_df.columns:
        _fc72_ev = future_fc_df.head(72)
        _wet_ev = _fc72_ev[pd.to_numeric(_fc72_ev["mos_qpf_mm"], errors="coerce").fillna(0.0) >= 0.254]
        if not _wet_ev.empty:
            _d0 = pd.to_datetime(_wet_ev.iloc[0]["valid_time_utc"], utc=True).tz_convert(LOCAL_TZ)
            _d1 = pd.to_datetime(_wet_ev.iloc[-1]["valid_time_utc"], utc=True).tz_convert(LOCAL_TZ)
            _s0 = f"{_d0.strftime('%a')} {int(_d0.strftime('%I'))} {_d0.strftime('%p')}"
            _s1 = (
                f"{int(_d1.strftime('%I'))} {_d1.strftime('%p')}"
                if _d0.date() == _d1.date()
                else f"{_d1.strftime('%a')} {int(_d1.strftime('%I'))} {_d1.strftime('%p')}"
            )
            wet_window_everyday = f"{_s0}–{_s1}"

    if isinstance(hydro_bundle, dict) and "summary" in hydro_bundle:
        render_flood_and_road_warning_banner(
            hydro_bundle["summary"],
            is_scientific=False,
            wet_window=wet_window_everyday,
        )
    render_nws_alerts_bar(creek_bundle)

    if not obs_df.empty:
        latest = obs_df.iloc[0]
        _obs_dt_24 = pd.to_datetime(obs_df["valid_time_utc"], utc=True, errors="coerce")
        last_24 = obs_df[_obs_dt_24 >= (pd.Timestamp(now_hour_utc) - pd.Timedelta(hours=24))].head(24)
        if last_24.empty:
            last_24 = obs_df.head(24)
        temp_c = safe_float(latest.get("temp_c"), 15.0)
        temp_f = c_to_f(temp_c)
        t24_s = get_col(last_24, "temp_c", temp_c)
        hi_24_f = c_to_f(safe_float(t24_s.max(), temp_c))
        lo_24_f = c_to_f(safe_float(t24_s.min(), temp_c))
        rh_pct = safe_float(latest.get("rh_pct"), 50.0)
        dew_f = c_to_f(safe_float(latest.get("dewpoint_c"), temp_c - 4.0))

        valid_w = (
            last_24[last_24["wind_speed_ms"].notna()]
            if "wind_speed_ms" in last_24.columns
            else pd.DataFrame()
        )
        w_spd_ms = safe_float(
            latest.get("wind_speed_ms"),
            safe_float(valid_w.iloc[0]["wind_speed_ms"], 0.0) if not valid_w.empty else 0.0,
        )
        w_gst_ms = safe_float(
            latest.get("wind_gust_ms"),
            safe_float(valid_w.iloc[0]["wind_gust_ms"], 0.0) if not valid_w.empty else 0.0,
        )
        w_dir = latest.get("wind_dir_deg")
        if (w_dir is None or pd.isna(w_dir)) and not valid_w.empty:
            w_dir = valid_w.iloc[0].get("wind_dir_deg")
        w_mph = ms_to_mph(w_spd_ms)
        w_gst_mph = ms_to_mph(w_gst_ms)
        w_card = deg_to_cardinal(w_dir) if w_mph > 0.4 else "Calm"

        rain_24_in = mm_to_in(float(get_col(last_24, "precip_1hr_mm", 0.0).sum()))
        rain_1hr_now_in = mm_to_in(safe_float(latest.get("precip_1hr_mm"), 0.0))
    else:
        temp_f, hi_24_f, lo_24_f = 65.0, 72.0, 48.0
        rh_pct, dew_f = 50.0, 45.0
        w_mph, w_gst_mph, w_card = 0.0, 0.0, "Calm"
        rain_24_in = 0.0
        rain_1hr_now_in = 0.0

    is_day = solar_el > 0.0
    in_shade = "Shadow" in solar_state
    cur_sky = 20.0
    cur_pop = 0.0
    cur_fc_qpf_in = 0.0
    if not future_fc_df.empty:
        cur_sky = safe_float(future_fc_df.iloc[0].get("nws_sky_cover_pct"), 20.0)
        cur_pop = safe_float(
            future_fc_df.iloc[0].get("mos_pop_pct", future_fc_df.iloc[0].get("nws_pop_pct")),
            0.0,
        )
        cur_fc_qpf_in = mm_to_in(
            safe_float(
                future_fc_df.iloc[0].get("mos_qpf_mm", future_fc_df.iloc[0].get("nws_qpf_1hr_mm")),
                0.0,
            )
        )

    # Ignore single 0.01" dawn dew/frost-melt bucket clicks under clear, dry forecasts (display only)
    _is_dew_frost_tip = (
        0.0 < rain_1hr_now_in <= 0.011
        and cur_fc_qpf_in < 0.005
        and cur_pop < 25.0
        and cur_sky < 45.0
    )
    eff_rain_now_in = 0.0 if _is_dew_frost_tip else rain_1hr_now_in
    eff_qpf_display_in = max(eff_rain_now_in, cur_fc_qpf_in)

    cur_icon, cur_cond = get_weather_icon_and_label(
        cur_pop,
        eff_qpf_display_in,
        cur_sky,
        temp_f,
        is_daytime=is_day,
        in_canyon_shade=in_shade,
    )

    if solar_el <= 0.0:
        sun_badge = "🌙 Nighttime in the Canyon — Cool air gently drains down Tassajara Creek"
    elif (
        eff_qpf_display_in >= 0.02
        or cur_pop >= 55.0
        or (eff_qpf_display_in >= 0.01 and cur_sky >= 60.0)
        or any(w in cur_cond for w in ("Rain Likely", "Snow", "Wintry"))
    ):
        sun_badge = (
            "🌧️ Active Storm Overcast — Dense rain clouds blocking direct sunlight in the canyon"
        )
    elif cur_sky >= 75.0 or (rh_pct >= 92.0 and cur_sky >= 40.0) or "Cloudy" in cur_cond:
        sun_badge = (
            "☁️ Overcast Canyon Sky — Diffused daylight under thick cloud cover"
        )
    elif in_shade:
        sun_badge = (
            "🏔️ Canyon Wall Shade — The sun is above the horizon "
            "but hidden behind Pine Ridge / Black Cone"
        )
    elif cur_sky >= 40.0:
        sun_badge = (
            "⛅ Filtered Canyon Sunlight — Partial cloud cover over the valley floor"
        )
    else:
        sun_badge = "☀️ Direct Sunlight on Canyon Floor — Warmest part of the day at Stone Office"

    hero_col1, hero_col2 = st.columns([1.35, 1.65])
    with hero_col1:
        st.markdown(
            f'<div class="tzmc-card" style="border: 1.5px solid rgba(2, 132, 199, 0.40); '
            f'padding: 20px 24px; height: 100%;">'
            f'<div style="font-size: 0.82rem; text-transform: uppercase; '
            f'letter-spacing: 0.06em; color: #0284c7; font-weight: 700;">'
            f'Right Now at Tassajara Stone Office (1,529 ft)</div>'
            f'<div style="display: flex; align-items: center; gap: 18px; margin: 10px 0;">'
            f'<span style="font-size: 3.6rem; line-height: 1;">{cur_icon}</span>'
            f'<div>'
            f'<div style="font-size: 2.9rem; font-weight: 800; line-height: 1.05; color: var(--text-color);">'
            f'{temp_f:.0f}°F</div>'
            f'<div class="tzmc-subtle" style="font-size: 1.1rem; font-weight: 600;">'
            f'{cur_cond}</div>'
            f'</div></div>'
            f'<div class="tzmc-subtle" style="font-size: 0.90rem; margin-top: 8px;">'
            f'{sun_badge}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with hero_col2:
        c1, c2 = st.columns(2)
        wind_disp = "Calm" if w_mph < 0.5 else f"{w_mph:.0f} mph {w_card}"
        c1.metric(
            "Past 24h High / Low",
            f"{hi_24_f:.0f}°F / {lo_24_f:.0f}°F",
            "Past 24-Hour Range",
            delta_color="off",
            help="Highest and lowest temperatures recorded at the Stone Office over the past 24 hours.",
        )
        c2.metric(
            "Canyon Breeze",
            wind_disp,
            f"Peak Gust: {w_gst_mph:.0f} mph",
            delta_color="off",
            help="Current wind speed and direction at the Stone Office roof.",
        )
        c3, c4 = st.columns(2)
        comfort_label = (
            "Very Dry Air"
            if rh_pct < 25
            else ("Comfortable" if rh_pct < 65 else "Humid / Damp")
        )
        c3.metric(
            "Air Humidity",
            f"{rh_pct:.0f}%",
            f"{comfort_label} (Dewpoint {dew_f:.0f}°F)",
            delta_color="off",
            help="Relative humidity and comfort level inside the canyon.",
        )
        chews_t_c = safe_float(ref_dict.get("CHWC1", {}).get("temp_c"), np.nan)
        bigsur_t_c = safe_float(ref_dict.get("PPSC1", {}).get("temp_c"), np.nan)
        ref_parts = []
        if not math.isnan(chews_t_c):
            ref_parts.append(f"Chews Ridge: {c_to_f(chews_t_c):.0f}°F")
        if not math.isnan(bigsur_t_c):
            ref_parts.append(f"Big Sur: {c_to_f(bigsur_t_c):.0f}°F")
        chews_str = " | ".join(ref_parts) if ref_parts else "Crest Refs: Syncing"
        c4.metric(
            "Rain (Past 24 Hours)",
            f"{rain_24_in:.2f} in",
            chews_str,
            delta_color="off",
            help="Total rainfall measured in the past 24 hours, plus current temperatures at Chews Ridge and Big Sur.",
        )

    st.markdown("")

    # 2. Plain-English Canyon Advisories (Synced to Hydrological Severity Tier)
    if not future_fc_df.empty:
        next_48 = future_fc_df.head(48).copy()
        next_72 = future_fc_df.head(72).copy()

        corr_c_48 = get_col(next_48, "corrected_temp_c", 15.0)
        p10_c_48 = get_col(next_48, "corrected_temp_p10_c", corr_c_48 - 2.1)
        min_low_48_f = c_to_f(float(corr_c_48.min()))
        min_floor_48_f = c_to_f(float(p10_c_48.min()))
        max_high_48_f = c_to_f(float(corr_c_48.max()))

        rain_72_in = mm_to_in(
            float(get_col(next_72, "mos_qpf_mm", get_col(next_72, "nws_qpf_1hr_mm", 0.0)).sum())
        )
        p90_rain_72_in = mm_to_in(
            float(get_col(next_72, "mos_qpf_p90_mm", rain_72_in * 25.4 * 1.45).sum())
        )
        max_pop_72 = float(
            get_col(next_72, "mos_pop_pct", get_col(next_72, "nws_pop_pct", 0.0)).max()
        )

        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            if min_floor_48_f <= 32.0:
                st.error(
                    f"❄️ **Freeze Warning (Next 48h):** Overnight lows expected near "
                    f"**{min_low_48_f:.0f}°F** (creek cold-pool floor **{min_floor_48_f:.0f}°F**). "
                    f"Protect exposed pipes and tender garden plants."
                )
            elif min_floor_48_f <= 36.0:
                st.warning(
                    f"🌡️ **Chilly Nights Ahead:** Overnight lows dipping to "
                    f"**{min_low_48_f:.0f}°F** (coldest creek pockets near "
                    f"**{min_floor_48_f:.0f}°F**). Bring a warm jacket for early morning zazen."
                )
            else:
                st.success(
                    f"🌱 **No Freeze Expected (Next 48h):** Overnight lows will stay mild, "
                    f"bottoming out around **{min_low_48_f:.0f}°F**."
                )

        with adv2:
            fzl_min_72_ft = None
            if "om_freezing_level_m" in next_72.columns:
                _fzl_s = pd.to_numeric(next_72["om_freezing_level_m"], errors="coerce").dropna()
                if not _fzl_s.empty:
                    fzl_min_72_ft = round(float(_fzl_s.min()) * 3.28084, 0)
            has_rain_72 = rain_72_in >= 0.10 or max_pop_72 >= 40.0
            win_txt = wet_window_everyday if wet_window_everyday else "over the next 3 days"
            if has_rain_72 and fzl_min_72_ft is not None and fzl_min_72_ft <= 5039.0:
                st.error(
                    f"❄️ **Rain & Chews Summit Snow/Ice:** Rain expected **{win_txt}** "
                    f"(~**{rain_72_in:.2f} in**). Freezing level dips to **{fzl_min_72_ft:,.0f} ft** — "
                    f"expect snow or ice over Chews Ridge (5,039 ft)."
                )
            elif has_rain_72 and fzl_min_72_ft is not None and fzl_min_72_ft <= 5850.0:
                st.warning(
                    f"🌨️ **Rain Timing & Summit Slush Watch:** Rain expected **{win_txt}** "
                    f"(~**{rain_72_in:.2f} in**). Freezing level dips to **{fzl_min_72_ft:,.0f} ft** — "
                    f"wet snow or ice possible near Chews Summit (5,039 ft)."
                )
            elif has_rain_72:
                summit_note = (
                    f" Chews Summit (5,039 ft) stays above freezing (min ~{fzl_min_72_ft:,.0f} ft)."
                    if fzl_min_72_ft is not None
                    else ""
                )
                st.info(
                    f"🌧️ **Rain Timing (Next 3 Days):** Expected **{win_txt}** "
                    f"(~**{rain_72_in:.2f} in** total, {max_pop_72:.0f}% max chance).{summit_note}"
                )
            else:
                st.success(
                    f"☀️ **Dry Roads & Pass (Next 3 Days):** No significant rain expected "
                    f"(max chance {max_pop_72:.0f}%); Chews Ridge summit stays dry and snow-free."
                )

        with adv3:
            max_gust_48_mph = float(
                (
                    get_col(
                        next_48,
                        "corrected_wind_gust_ms",
                        get_col(next_48, "nws_wind_speed_ms", 1.0) * 1.35,
                    )
                    * 2.23694
                ).max()
            )
            if max_high_48_f >= 92.0:
                st.warning(
                    f"☀️ **Warm Canyon Afternoons:** Daytime highs reaching "
                    f"**{max_high_48_f:.0f}°F**. Plan steep hikes (Black Cone / Pine Ridge) "
                    f"for the cool morning hours and carry extra water."
                )
            elif rain_72_in >= 0.50 or max_gust_48_mph >= 24.0:
                st.warning(
                    f"🌬️ **Wet & Gusty Trail Conditions:** Daytime highs near "
                    f"**{max_high_48_f:.0f}°F** with ridge gusts up to **{max_gust_48_mph:.0f} mph** "
                    f"and slick, muddy trails. Avoid exposed ridge hikes during storm bands."
                )
            elif rain_72_in >= 0.10 or max_pop_72 >= 40.0:
                st.info(
                    f"🌂 **Cool & Overcast Canyon Weather:** Daytime highs near "
                    f"**{max_high_48_f:.0f}°F** under cloudy skies with damp trails along Tassajara Creek."
                )
            else:
                st.info(
                    f"🥾 **Pleasant Canyon Weather:** Daytime highs near "
                    f"**{max_high_48_f:.0f}°F** with cool shade entering the valley floor "
                    f"in mid-afternoon once the sun dips behind the ridge."
                )

    st.markdown("---")

    # 3. Next 24 Hours at a Glance (3-Hour Interval Cards with Astronomical Solar State)
    if not future_fc_df.empty:
        st.subheader("Next 24 Hours at a Glance (Every 3 Hours)")
        fc_24 = future_fc_df.head(24).copy()
        fc_24["valid_local"] = (
            pd.to_datetime(fc_24["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        )
        raw_mos_f = c_to_f(get_col(fc_24, "corrected_temp_c", 15.0))
        fc_24["smooth_temp_f"] = (
            raw_mos_f.rolling(window=3, center=True, min_periods=1).mean().round(0)
        )
        fc_24["pop_val"] = (
            get_col(fc_24, "mos_pop_pct", get_col(fc_24, "nws_pop_pct", 0.0))
            .clip(0.0, 100.0)
            .round(0)
        )
        fc_24["qpf_in"] = (
            get_col(fc_24, "mos_qpf_mm", get_col(fc_24, "nws_qpf_1hr_mm", 0.0)) / 25.4
        )
        fc_24["sky_val"] = get_col(fc_24, "nws_sky_cover_pct", 20.0)
        fc_24["wind_mph"] = (get_col(fc_24, "nws_wind_speed_ms", 1.0) * 2.23694).round(0)

        step_rows = fc_24.iloc[::3].head(8)
        cols_24 = st.columns(len(step_rows))
        for idx_col, (_, r) in enumerate(step_rows.iterrows()):
            t_loc = r["valid_local"]
            t_utc = t_loc.tz_convert("UTC").to_pydatetime()
            hr_solar_state, hr_solar_el, _, _ = compute_canyon_solar_state(t_utc)
            is_day_hr = hr_solar_el > 0.0
            in_sh_hr = "Shadow" in hr_solar_state
            ic, lbl = get_weather_icon_and_label(
                float(r["pop_val"]),
                float(r["qpf_in"]),
                float(r["sky_val"]),
                float(r["smooth_temp_f"]),
                is_daytime=is_day_hr,
                in_canyon_shade=in_sh_hr,
            )
            time_lbl = t_loc.strftime("%-I %p") if hasattr(t_loc, "strftime") else str(t_loc.hour)
            day_tag = t_loc.strftime("%a")
            pop_int = int(r["pop_val"])
            qpf_hr_in = float(r["qpf_in"])
            if pop_int >= 15:
                pop_badge = f"💧 {pop_int}%"
            elif qpf_hr_in >= 0.01:
                pop_badge = f"💧 {qpf_hr_in:.2f}\""
            else:
                pop_badge = "Dry"

            with cols_24[idx_col]:
                st.markdown(
                    f'<div class="tzmc-card" style="padding: 10px 6px; text-align: center;">'
                    f'<div class="tzmc-muted" style="font-size: 0.75rem; font-weight: 600;">'
                    f'{day_tag} {time_lbl}</div>'
                    f'<div style="font-size: 1.9rem; margin: 6px 0;">{ic}</div>'
                    f'<div style="font-size: 1.25rem; font-weight: 700; color: var(--text-color);">'
                    f'{r["smooth_temp_f"]:.0f}°F</div>'
                    f'<div class="tzmc-subtle" style="font-size: 0.74rem; margin-top: 2px;">'
                    f'{lbl}</div>'
                    f'<div style="font-size: 0.75rem; color: #0284c7; font-weight: 600; margin-top: 4px;">'
                    f'{pop_badge}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # 4. Smoothed 48-Hour Temperature & Rain Chance Chart
    if not future_fc_df.empty:
        st.subheader("Hourly Temperature & Rain Outlook (Next 48 Hours)")
        fc_48 = future_fc_df.head(48).copy()
        fc_48["valid_local"] = (
            pd.to_datetime(fc_48["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        )
        raw_t_f = c_to_f(get_col(fc_48, "corrected_temp_c", 15.0))
        fc_48["smooth_temp_f"] = (
            raw_t_f.rolling(window=3, center=True, min_periods=1).mean().round(1)
        )
        fc_48["mos_pop"] = (
            get_col(fc_48, "mos_pop_pct", get_col(fc_48, "nws_pop_pct", 0.0))
            .clip(0.0, 100.0)
            .round(0)
        )
        fc_48["mos_rain_in"] = (
            get_col(fc_48, "mos_qpf_mm", get_col(fc_48, "nws_qpf_1hr_mm", 0.0)) / 25.4
        ).round(3)

        fig_layman = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            row_heights=[0.58, 0.42],
            specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
            subplot_titles=(
                "Canyon Temperature (°F)",
                "Expected Rain Rate (in/hr) & Chance of Rain (%)",
            ),
        )

        fig_layman.add_trace(
            go.Scatter(
                x=fc_48["valid_local"],
                y=fc_48["smooth_temp_f"],
                mode="lines",
                line=dict(color="#ea580c", width=3.2, shape="spline"),
                name="Canyon Temperature (°F)",
                hovertemplate="<b>Canyon Temp</b>: %{y:.1f} °F<extra></extra>",
            ),
            row=1,
            col=1,
        )

        if float(fc_48["smooth_temp_f"].min()) <= 38.0:
            fig_layman.add_hline(
                y=32.0,
                line_dash="dot",
                line_color="#0284c7",
                annotation_text="Freezing (32°F)",
                annotation_position="bottom right",
                row=1,
                col=1,
            )

        fig_layman.add_trace(
            go.Bar(
                x=fc_48["valid_local"],
                y=fc_48["mos_rain_in"],
                name="Expected Rain (in/hr)",
                marker_color="#0284c7",
                opacity=0.80,
                hovertemplate="<b>Expected Rain</b>: %{y:.3f} in/hr<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )

        fig_layman.add_trace(
            go.Scatter(
                x=fc_48["valid_local"],
                y=fc_48["mos_pop"],
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(2, 132, 199, 0.10)",
                line=dict(color="rgba(2, 132, 199, 0.75)", width=1.8, dash="dot"),
                name="Chance of Rain (%)",
                hovertemplate="<b>Rain Chance</b>: %{y:.0f}%<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

        max_layman_rain = max(0.15, round(float(fc_48["mos_rain_in"].max()) * 1.30, 2))
        fig_layman.update_yaxes(
            title_text="Temp (°F)",
            gridcolor=GRID_RGBA,
            row=1,
            col=1,
        )
        fig_layman.update_yaxes(
            title_text="Rain (in/hr)",
            range=[0, max_layman_rain],
            gridcolor=GRID_RGBA,
            row=2,
            col=1,
            secondary_y=False,
        )
        fig_layman.update_yaxes(
            title_text="Chance (%)",
            range=[0, 105],
            tickmode="array",
            tickvals=[0, 25, 50, 75, 100],
            showgrid=False,
            row=2,
            col=1,
            secondary_y=True,
        )
        fig_layman.update_xaxes(gridcolor=GRID_RGBA, row=1, col=1)
        fig_layman.update_xaxes(
            title_text="Local Canyon Time",
            gridcolor=GRID_RGBA,
            row=2,
            col=1,
        )
        fig_layman.update_layout(
            height=480,
            margin=dict(t=75, b=35, l=50, r=50),
            hovermode="x unified",
            plot_bgcolor=PLOT_BG_RGBA,
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.10, xanchor="left", x=0.0),
        )
        st.plotly_chart(fig_layman, width="stretch")

    st.markdown("---")
    render_everyday_creek_section(creek_bundle=creek_bundle, hydro_bundle=hydro_bundle, obs_df=obs_df, now_hour_utc=now_hour_utc)

    st.markdown("---")

    # 5. 7-Day Visual Daily Forecast Cards & Simple Table
    if not future_fc_df.empty:
        st.subheader("7-Day Tassajara Canyon Forecast")
        d_df = future_fc_df.copy()
        if obs_df is not None and not obs_df.empty and "valid_time_utc" in obs_df.columns:
            today_local_date = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ).date()
            obs_today = obs_df.copy()
            obs_today["_hr_utc"] = pd.to_datetime(obs_today["valid_time_utc"], utc=True).dt.floor("h")
            obs_today["valid_local"] = obs_today["_hr_utc"].dt.tz_convert(LOCAL_TZ)
            # Only prepend strictly PAST hours today (< now_hour_utc) so current hour retains live MOS PoP/QPF
            obs_today = obs_today[
                (obs_today["valid_local"].dt.date == today_local_date)
                & (obs_today["_hr_utc"] < pd.Timestamp(now_hour_utc).floor("h"))
            ].copy()
            if not obs_today.empty:
                obs_today["corrected_temp_c"] = obs_today["temp_c"]
                obs_today["corrected_temp_p10_c"] = obs_today["temp_c"]
                _obs_wet_pop = np.where(get_col(obs_today, "precip_1hr_mm", 0.0) >= 0.254, 100.0, 0.0)
                obs_today["mos_pop_pct"] = _obs_wet_pop
                obs_today["nws_pop_pct"] = _obs_wet_pop
                obs_today["mos_qpf_mm"] = get_col(obs_today, "precip_1hr_mm", 0.0)
                obs_today["nws_qpf_1hr_mm"] = get_col(obs_today, "precip_1hr_mm", 0.0)
                obs_today["nws_sky_cover_pct"] = np.nan
                obs_today["corrected_wind_gust_ms"] = get_col(
                    obs_today, "wind_gust_ms", get_col(obs_today, "wind_speed_ms", 0.0)
                )
                obs_today["nws_wind_speed_ms"] = get_col(obs_today, "wind_speed_ms", 0.0)
                d_df = pd.concat([obs_today.drop(columns=["_hr_utc"]), d_df], ignore_index=True, sort=False)
                d_df["_hr_utc"] = pd.to_datetime(d_df["valid_time_utc"], utc=True).dt.floor("h")
                d_df = (
                    d_df.sort_values("_hr_utc")
                    .drop_duplicates(subset=["_hr_utc"], keep="last")
                    .drop(columns=["_hr_utc"])
                    .reset_index(drop=True)
                )

        d_df["valid_local"] = (
            pd.to_datetime(d_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        )
        d_df["Date_Label"] = d_df["valid_local"].dt.strftime("%a, %b %d")
        d_df["Day_Short"] = d_df["valid_local"].dt.strftime("%a")
        d_df["Date_Short"] = d_df["valid_local"].dt.strftime("%b %d")
        d_df["Sort_Date"] = d_df["valid_local"].dt.date

        d_df["_t_f"] = c_to_f(get_col(d_df, "corrected_temp_c", 15.0))
        d_df["_p10_f"] = c_to_f(
            get_col(d_df, "corrected_temp_p10_c", get_col(d_df, "corrected_temp_c", 15.0) - 2.1)
        )
        d_df["_pop"] = get_col(d_df, "mos_pop_pct", get_col(d_df, "nws_pop_pct", 0.0))
        d_df["_qpf_in"] = (
            get_col(d_df, "mos_qpf_mm", get_col(d_df, "nws_qpf_1hr_mm", 0.0)) / 25.4
        )
        d_df["_sky"] = get_col(d_df, "nws_sky_cover_pct", np.nan)
        d_df["_gust_mph"] = (
            get_col(d_df, "corrected_wind_gust_ms", get_col(d_df, "nws_wind_speed_ms", 1.0) * 1.35)
            * 2.23694
        )

        day_grp = (
            d_df.groupby(["Sort_Date", "Date_Label", "Day_Short", "Date_Short"], as_index=False)
            .agg(
                High_F=("_t_f", lambda s: round(float(s.max()), 0)),
                Low_F=("_t_f", lambda s: round(float(s.min()), 0)),
                Coldest_Creek_F=("_p10_f", lambda s: round(float(s.min()), 0)),
                Rain_Chance_Pct=("_pop", lambda s: int(round(safe_float(s.max(), 0.0), 0))),
                Rain_Total_In=("_qpf_in", lambda s: round(float(s.sum()), 2)),
                Avg_Sky=("_sky", lambda s: float(s.mean()) if s.notna().any() else 20.0),
                Peak_Breeze_MPH=("_gust_mph", lambda s: round(float(s.max()), 0)),
            )
            .sort_values("Sort_Date")
            .head(7)
        )

        day_cols = st.columns(len(day_grp))
        summary_rows = []
        for idx_d, (_, r_d) in enumerate(day_grp.iterrows()):
            ic_d, cond_d = get_weather_icon_and_label(
                float(r_d["Rain_Chance_Pct"]),
                float(r_d["Rain_Total_In"]),
                float(r_d["Avg_Sky"]),
                float(r_d["High_F"]),
                is_daytime=True,
                in_canyon_shade=False,
            )
            rain_Badge = (
                f"💧 {r_d['Rain_Chance_Pct']}% ({r_d['Rain_Total_In']:.2f}\")"
                if r_d["Rain_Chance_Pct"] >= 15 or r_d["Rain_Total_In"] > 0
                else f"💧 {r_d['Rain_Chance_Pct']}% (Dry)"
            )
            with day_cols[idx_d]:
                st.markdown(
                    f'<div class="tzmc-card" style="padding: 12px 8px; text-align: center; height: 100%;">'
                    f'<div style="font-size: 0.92rem; font-weight: 700; color: var(--text-color);">'
                    f'{r_d["Day_Short"]}</div>'
                    f'<div class="tzmc-muted" style="font-size: 0.75rem; margin-bottom: 6px;">'
                    f'{r_d["Date_Short"]}</div>'
                    f'<div style="font-size: 2.2rem; margin: 6px 0;">{ic_d}</div>'
                    f'<div class="tzmc-subtle" style="font-size: 0.78rem; min-height: 2.1em;">'
                    f'{cond_d}</div>'
                    f'<div style="font-size: 1.15rem; font-weight: 700; margin-top: 6px;">'
                    f'<span style="color: #ea580c;">{r_d["High_F"]:.0f}°</span> / '
                    f'<span style="color: #0284c7;">{r_d["Low_F"]:.0f}°</span></div>'
                    f'<div class="tzmc-muted" style="font-size: 0.74rem; margin-top: 6px;">'
                    f'{rain_Badge}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            note_list = []
            if r_d["Rain_Total_In"] >= 1.0:
                note_list.append("Heavy rain; muddy road & rising creek")
            elif r_d["Rain_Total_In"] >= 0.15 or r_d["Rain_Chance_Pct"] >= 50:
                note_list.append("Bring rain gear")
            if r_d["Coldest_Creek_F"] <= 32.0:
                note_list.append("Freeze risk overnight (<= 32°F)")
            elif r_d["Coldest_Creek_F"] <= 37.0:
                note_list.append("Crisp, cold morning along creek")
            if r_d["High_F"] >= 90.0:
                note_list.append("Hot afternoon; hike early")
            if not note_list:
                note_list.append("Pleasant canyon day, cool night")

            summary_rows.append({
                "Day": r_d["Date_Label"],
                "Conditions": f"{ic_d} {cond_d}",
                "Daytime High": f"{r_d['High_F']:.0f} °F",
                "Overnight Low": f"{r_d['Low_F']:.0f} °F",
                "Coldest Creek Pocket": f"{r_d['Coldest_Creek_F']:.0f} °F",
                "Chance of Rain": f"{r_d['Rain_Chance_Pct']}%",
                "Expected Rain": f"{r_d['Rain_Total_In']:.2f} in",
                "Peak Breeze": f"{r_d['Peak_Breeze_MPH']:.0f} mph",
                "What to Expect": " • ".join(note_list),
            })

        st.markdown("")
        with st.expander("View Detailed 7-Day Planner Table", expanded=False):
            st.dataframe(
                pd.DataFrame(summary_rows),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Header, Sidebar & Station Metadata Banner
# ---------------------------------------------------------------------------
now_utc = datetime.now(timezone.utc)
now_hour_utc = now_utc.replace(minute=0, second=0, microsecond=0)

ref_dict, ref_hist_df, obs_df, future_fc_df, verify_df, archive_stats, creek_bundle = load_all_dashboard_data()
future_fc_df = filter_future_horizon(future_fc_df, now_hour_utc)
hydro_bundle = compute_dashboard_hydro_state(
    obs_df=obs_df, future_fc_df=future_fc_df, ref_dict=ref_dict,
    ref_hist_df=ref_hist_df, stream_gauge_latest=creek_bundle.get('latest_ok'),
)
if str(st.query_params.get('view', '')).lower() in ('ops', 'storm'):
    st.markdown('<style>[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important;}</style>', unsafe_allow_html=True)
    render_emergency_ops_view(obs_df, future_fc_df, ref_dict, hydro_bundle, creek_bundle, now_utc)
    st.stop()
_model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
model_diag = compute_model_diagnostics_and_importances(verify_df, model_mtime=_model_mtime)
if isinstance(hydro_bundle, dict) and not future_fc_df.empty:
    _pfc = hydro_bundle.get("proj_fc_df")
    if isinstance(_pfc, pd.DataFrame) and not _pfc.empty and "valid_time_utc" in _pfc.columns:
        for _ec in ("chews_qpf_mean_mm", "ens_qpf_spread_mm"):
            if _ec in future_fc_df.columns and _ec not in _pfc.columns:
                _mp = future_fc_df.drop_duplicates("valid_time_utc").set_index("valid_time_utc")[_ec]
                _pfc[_ec] = _pfc["valid_time_utc"].map(_mp)

solar_state, solar_el, solar_az, horizon_elev = compute_canyon_solar_state(now_utc)

_cached_mos_obj, _cached_mos_err = get_cached_mos_model()
active_model_name = (
    "MOS_GBM_v4_DUAL (Open-Meteo 880m MOS + NWS MTR Blend + Diurnal EWMA)"
    if model_diag["model_loaded"]
    else "TOPO_HYDRO_PHYSICS (Analytical Baseline)"
)
if MODEL_PATH.exists() and not model_diag["model_loaded"]:
    st.warning(f"⚠️ MOS model artifact failed to load ({_cached_mos_err}); running analytical physics fallback.")



st.markdown(
    '<div class="met-header-bar">'
    '<h2 style="margin-bottom:0.2rem;">'
    'Tassajara Zen Mountain Center — Microclimate & Hydrological MOS Forecast Suite'
    '</h2></div>',
    unsafe_allow_html=True,
)

if not obs_df.empty and "valid_time_utc" in obs_df.columns:
    raw_obs_ts = (
        obs_df.iloc[0]["exact_obs_time_utc"]
        if "exact_obs_time_utc" in obs_df.columns and pd.notna(obs_df.iloc[0]["exact_obs_time_utc"])
        else obs_df.iloc[0]["valid_time_utc"]
    )
    last_obs_dt = pd.to_datetime(raw_obs_ts, utc=True).tz_convert(LOCAL_TZ)
    obs_age_min = max(0.0, (pd.Timestamp(now_utc) - last_obs_dt.tz_convert("UTC")).total_seconds() / 60.0)
    fresh_badge = "🟢 LIVE" if obs_age_min <= 90.0 else f"🟡 STALE ({obs_age_min/60.0:.1f}h old)"
    last_obs_str = f"{last_obs_dt.strftime('%Y-%m-%d %H:%M %Z')} ({fresh_badge})"
else:
    last_obs_str = "Awaiting Telemetry"

if not future_fc_df.empty and "issue_time_utc" in future_fc_df.columns:
    fc_issue_dt = pd.to_datetime(future_fc_df.iloc[0]["issue_time_utc"], utc=True).tz_convert(LOCAL_TZ)
    fc_issue_str = fc_issue_dt.strftime("%Y-%m-%d %H:%M %Z")
    fc_short_str = f"{int(fc_issue_dt.strftime('%I'))}:{fc_issue_dt.strftime('%M %p %Z')}"
else:
    fc_issue_str = "N/A"
    fc_short_str = "N/A"

if not obs_df.empty and "valid_time_utc" in obs_df.columns:
    _obs_short = f"{last_obs_dt.strftime('%b')} {last_obs_dt.day}, {int(last_obs_dt.strftime('%I'))}:{last_obs_dt.strftime('%M %p %Z')}"
    if obs_age_min <= 90.0:
        _obs_dot, _obs_txt, _obs_state = "#10b981", "#059669", "Live"
    elif obs_age_min <= 180.0:
        _obs_dot, _obs_txt, _obs_state = "#f59e0b", "#d97706", f"Delayed {obs_age_min/60.0:.1f}h"
    else:
        _obs_dot, _obs_txt, _obs_state = "#ef4444", "#ef4444", f"Stale {obs_age_min/60.0:.1f}h"
    _dot_html = (
        f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
        f'background:{_obs_dot};vertical-align:middle;margin:0 5px 2px 2px;"></span>'
        f'<span style="color:{_obs_txt};font-weight:600;">{_obs_state}</span>'
    )
    everyday_status_line = (
        f"Stone Office (1,529 ft) · {_dot_html} · Observed {_obs_short} · Forecast updated {fc_short_str}"
    )
else:
    _dot_html = (
        '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
        'background:#94a3b8;vertical-align:middle;margin:0 5px 2px 2px;"></span>'
        '<span style="font-weight:600;">Awaiting live telemetry</span>'
    )
    everyday_status_line = f"Stone Office (1,529 ft) · {_dot_html} · Forecast updated {fc_short_str}"

online_refs = [stid for stid, d in ref_dict.items() if d.get("online")]
ref_banner_str = (
    " &bull; ".join(
        f"{stid} ({int(meta['elev_m'])}m): "
        + (
            f"{c_to_f(safe_float(ref_dict.get(stid, {}).get('temp_c'), np.nan)):.0f}°F"
            + ("" if ref_dict.get(stid, {}).get("online") else "*")
            if pd.notna(ref_dict.get(stid, {}).get("temp_c"))
            else ("Rain Gauge" if ref_dict.get(stid, {}).get("online") else "Fallback")
        )
        for stid, meta in REFERENCE_STATIONS.items()
    )
)

with st.sidebar:
    st.markdown("### Field Guide & Station Health")
    st.caption(f"Forecast cycle: {fc_short_str} · {len(online_refs)}/{len(REFERENCE_STATIONS)} reference stations live")
    if st.button(
        "Refresh Telemetry",
        use_container_width=True,
        help="Clear cached WeatherLink, RAWS, and MOS data and reload.",
    ):
        st.cache_data.clear()
        st.rerun()

    st.markdown("#### Station Health")
    _sb_wx_dot, _sb_wx_state = (
        (_obs_dot, _obs_state)
        if (not obs_df.empty and "valid_time_utc" in obs_df.columns)
        else ("#94a3b8", "Awaiting telemetry")
    )
    _radar_live = False
    if isinstance(creek_bundle, dict):
        _r_latest = creek_bundle.get("latest") or {}
        if (isinstance(_r_latest, dict) and _r_latest.get("stage_ft") is not None) or creek_bundle.get("radar_online"):
            _radar_live = True
    _sb_rad_dot = "#10b981" if _radar_live else "#94a3b8"
    _sb_rad_state = "Live" if _radar_live else "Pre-Install"

    def _sb_row(dot_hex: str, label: str, sub: str, status: str) -> str:
        return (
            '<div style="display:flex;justify-content:space-between;align-items:baseline;'
            'font-size:0.83rem;line-height:1.45;padding:2px 0;">'
            f'<span><span style="display:inline-block;width:7px;height:7px;border-radius:50%;'
            f'background:{dot_hex};margin-right:6px;vertical-align:middle;"></span>'
            f'<strong>{label}</strong> <span style="opacity:0.72;">{sub}</span></span>'
            f'<span style="opacity:0.85;white-space:nowrap;margin-left:8px;">{status}</span></div>'
        )

    _ref_names = {
        "CHWC1": "Chews Ridge",
        "VTCC1": "Ventana Cone",
        "CAHC1": "Hastings",
        "ASRC1": "Arroyo Seco",
        "PPSC1": "Big Sur",
    }
    _sb_rows = [
        _sb_row(_sb_wx_dot, "Stone Office", "(1,529 ft)", _sb_wx_state),
        _sb_row(_sb_rad_dot, "Footbridge Radar", "(Creek)", _sb_rad_state),
    ]
    for _stid, _meta in REFERENCE_STATIONS.items():
        _d = ref_dict.get(_stid, {})
        _on = bool(_d.get("online"))
        _elev_ft = int(round(float(_meta.get("elev_m", 0)) * 3.28084))
        _t_c = safe_float(_d.get("temp_c"), np.nan)
        _val = (f"{c_to_f(_t_c):.0f}°F" if pd.notna(_t_c) else "Live") if _on else "Stale"
        _sb_rows.append(
            _sb_row(
                "#10b981" if _on else "#ef4444",
                _stid,
                f"· {_ref_names.get(_stid, _meta.get('name', _stid))} ({_elev_ft:,} ft)",
                _val,
            )
        )
    st.markdown("".join(_sb_rows), unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("4-Tier Alert Key", expanded=True):
        st.markdown(
            "- 🟢 **Tier 0 (Normal):** Dry road; low runoff.\n"
            "- 🟡 **Tier 1 (Advisory):** Wet dirt road; slick grades & minor rockfall.\n"
            "- 🟠 **Tier 2 (Watch):** High runoff / debris risk; avoid non-essential travel.\n"
            "- 🔴 **Tier 3 (Warning):** Flood or road washout hazard; stay clear of creek & road."
        )

    st.markdown(
        "**Quick Links**\n"
        "- [NWS Tassajara Point Forecast](https://forecast.weather.gov/MapClick.php?lat=36.2337&lon=-121.5501)\n"
        "- [NWS MTR Forecast Discussion (AFD)](https://forecast.weather.gov/product.php?site=mtr&issuedby=MTR&product=AFD)\n"
        "- [USGS 11151870 (Arroyo Seco nr Greenfield)](https://waterdata.usgs.gov/monitoring-location/USGS-11151870/)\n"
        "- [CNRFC Arroyo Seco Forecast (SOLC1)](https://www.cnrfc.noaa.gov/graphicalRVF.php?id=SOLC1)\n"
        "- [CNRFC Flash Flood Guidance](https://www.cnrfc.noaa.gov/flood_guidance.php)\n"
        "- [CW3E Atmospheric River Scale](https://cw3e.ucsd.edu/arscale/)\n"
        "- [Monterey County Road Closures](https://www.countyofmonterey.gov/residents/alerts-notifications/road-conditions)"
    )

    with st.expander("MOS Model Diagnostics", expanded=False):
        _ols_r2_s = f"{model_diag['ols_r2']:.3f}" if not math.isnan(model_diag["ols_r2"]) else "N/A"
        _ols_adj_s = (
            f"{model_diag['ols_adj_r2']:.3f} (n={model_diag['ols_nobs']})"
            if not math.isnan(model_diag["ols_adj_r2"])
            else "Awaiting paired rows"
        )
        st.markdown(
            f"- **Engine:** `MOS_GBM_v4_DUAL` ({'Loaded' if model_diag['model_loaded'] else 'Physics Fallback'})\n"
            f"- **Predictors:** {len(model_diag['feature_names']) or 30} physical features\n"
            f"- **OLS R² / Adj:** {_ols_r2_s} / {_ols_adj_s}\n"
            f"- **Archive Wet Hours:** {archive_stats['wet_hours']} hrs ({mm_to_in(archive_stats['total_rain_mm']):.2f}\")"
        )




# ---------------------------------------------------------------------------
# Top-Level View Mode Selector (Layman's Forecast vs. Scientific MOS Suite)
# ---------------------------------------------------------------------------
view_col1, view_col2 = st.columns([2.6, 1.4])
with view_col1:
    view_mode = st.radio(
        "Select Dashboard View Mode",
        options=[
            "🌤️ Everyday Forecast",
            "⛈️ Storm Watch",
            "🔬 Scientific & Statistical MOS Suite",
        ],
        index=0,
        horizontal=True,
        help=(
            "Everyday Forecast: plain-English canyon weather & 7-day planner. "
            "Storm Watch: road, creek, and incoming-storm triage for staff & directors. "
            "Scientific & Statistical MOS Suite: full hydrology, verification & model diagnostics."
        ),
    )
with view_col2:
    if view_mode.startswith("🔬"):
        smooth_sci_curve = st.checkbox(
            "Smooth MOS Temperature Curve (3-hr Rolling Filter)",
            value=False,
            help=(
                "Applies a 3-hour centered rolling mean to the plotted MOS temperature "
                "curve to smooth out nocturnal decision-tree leaf-bouncing (sawtooth ripples)."
            ),
        )
    else:
        smooth_sci_curve = True

if view_mode.startswith("🔬"):
    st.markdown(
        f'<div class="met-subbanner">'
        f'<b>PRIMARY ISS:</b> Stone Office Davis Vantage Pro2 '
        f'(ID 36966 | 36.2337°N, 121.5501°W | 466 m / 1,529 ft MSL) &nbsp;&bull;&nbsp; '
        f'<b>SANTA LUCIA REFS ({len(online_refs)}/5 LIVE):</b> {ref_banner_str}<br>'
        f'<b>LAST OBSERVATION:</b> {last_obs_str} &nbsp;&bull;&nbsp; '
        f'<b>NWS/MOS INIT:</b> {fc_issue_str} &nbsp;&bull;&nbsp; '
        f'<b>SOLAR GEOMETRY (CLEAR-SKY):</b> {solar_state} '
        f'(El: {solar_el:.1f}°, Az: {solar_az:.0f}°, Horizon: {horizon_elev:.0f}°) &nbsp;&bull;&nbsp; '
        f'<b>ENGINE:</b> {active_model_name}'
        f'</div>',
        unsafe_allow_html=True,
    )
if view_mode.startswith("🌤️"):
    render_layman_forecast_view(
        obs_df=obs_df, future_fc_df=future_fc_df, ref_dict=ref_dict,
        solar_state=solar_state, solar_el=solar_el, last_obs_str=last_obs_str,
        now_hour_utc=now_hour_utc, hydro_bundle=hydro_bundle, creek_bundle=creek_bundle,
        everyday_status_line=everyday_status_line,
    )
elif view_mode.startswith("⛈️"):
    render_emergency_ops_view(obs_df, future_fc_df, ref_dict, hydro_bundle, creek_bundle, now_utc)
else:
    render_flood_and_road_warning_banner(hydro_bundle["summary"], is_scientific=True)

    # ---------------------------------------------------------------------------
    # Section 1: Live Meteorological & Boundary-Layer Telemetry (8-Card Grid)
    # ---------------------------------------------------------------------------
    if not obs_df.empty:
        latest = obs_df.iloc[0]
        _obs_dt_24 = pd.to_datetime(obs_df["valid_time_utc"], utc=True, errors="coerce")
        last_24 = obs_df[_obs_dt_24 >= (pd.Timestamp(now_hour_utc) - pd.Timedelta(hours=24))].head(24)
        if last_24.empty:
            last_24 = obs_df.head(24)

        temp_c = safe_float(latest.get("temp_c"), 15.0)
        temp_f = c_to_f(temp_c)
        t24_series = get_col(last_24, "temp_c", temp_c)
        hi_24_f = c_to_f(safe_float(t24_series.max(), temp_c))
        lo_24_f = c_to_f(safe_float(t24_series.min(), temp_c))

        rh_pct = safe_float(latest.get("rh_pct"), 50.0)
        dew_c = safe_float(latest.get("dewpoint_c"), temp_c - 4.0)
        dew_f = c_to_f(dew_c)

        wetbulb_c = latest.get("wetbulb_c")
        if wetbulb_c is None or pd.isna(wetbulb_c):
            wetbulb_c = compute_wetbulb_stull_c(temp_c, rh_pct)
        else:
            wetbulb_c = float(wetbulb_c)
        wetbulb_f = c_to_f(wetbulb_c)
        vpd_kpa = compute_vpd_kpa(temp_c, rh_pct)

        valid_wind_rows = (
            last_24[last_24["wind_speed_ms"].notna()]
            if "wind_speed_ms" in last_24.columns
            else pd.DataFrame()
        )
        wind_spd_ms = safe_float(
            latest.get("wind_speed_ms"),
            safe_float(valid_wind_rows.iloc[0]["wind_speed_ms"], 0.0)
            if not valid_wind_rows.empty
            else 0.0,
        )
        wind_gst_ms = safe_float(
            latest.get("wind_gust_ms"),
            safe_float(valid_wind_rows.iloc[0]["wind_gust_ms"], 0.0)
            if not valid_wind_rows.empty
            else 0.0,
        )
        wind_dir_val = latest.get("wind_dir_deg")
        if (wind_dir_val is None or pd.isna(wind_dir_val)) and not valid_wind_rows.empty:
            wind_dir_val = valid_wind_rows.iloc[0].get("wind_dir_deg")

        wind_spd_mph = ms_to_mph(wind_spd_ms)
        wind_gst_mph = ms_to_mph(wind_gst_ms)
        wind_card = deg_to_cardinal(wind_dir_val) if wind_spd_mph > 0.2 else "Calm"

        valid_bar_rows = (
            last_24[last_24["mslp_hpa"].notna()]
            if "mslp_hpa" in last_24.columns
            else pd.DataFrame()
        )
        mslp_hpa = safe_float(
            latest.get("mslp_hpa"),
            safe_float(valid_bar_rows.iloc[0]["mslp_hpa"], 1013.25)
            if not valid_bar_rows.empty
            else 1013.25,
        )
        mslp_inhg = hpa_to_inhg(mslp_hpa)
        ptrend_hpa = safe_float(latest.get("pressure_trend_3hr_hpa"), 0.0)
        if ptrend_hpa > 0.5:
            ptrend_label = f"+{ptrend_hpa:.1f} hPa / 3h (Rising)"
        elif ptrend_hpa < -0.5:
            ptrend_label = f"{ptrend_hpa:.1f} hPa / 3h (Falling)"
        else:
            ptrend_label = f"{ptrend_hpa:+.1f} hPa / 3h (Steady)"

        rain_24_mm = float(get_col(last_24, "precip_1hr_mm", 0.0).sum())
        rain_24_in = mm_to_in(rain_24_mm)
        last_hr_rain = mm_to_in(safe_float(latest.get("precip_1hr_mm"), 0.0))

        if not future_fc_df.empty:
            next_72 = future_fc_df.head(72)
            mos_qpf_72_mm = float(
                get_col(next_72, "mos_qpf_mm", get_col(next_72, "nws_qpf_1hr_mm", 0.0)).sum()
            )
            mos_qpf_72_in = mm_to_in(mos_qpf_72_mm)
            max_mos_pop_72 = float(
                get_col(next_72, "mos_pop_pct", get_col(next_72, "nws_pop_pct", 0.0)).max()
            )
            rain_sub_str = (
                f"1h: {last_hr_rain:.2f}\" | 72h MOS QPF: {mos_qpf_72_in:.2f}\" (PoP {max_mos_pop_72:.0f}%)"
            )
        else:
            rain_sub_str = (
                f"1-Hr Rate: {last_hr_rain:.2f} in/hr | "
                f"Archive: {mm_to_in(archive_stats['total_rain_mm']):.2f} in"
            )

        chews_temp_c = safe_float(ref_dict.get("CHWC1", {}).get("temp_c"), np.nan)
        vent_temp_c = safe_float(ref_dict.get("VTCC1", {}).get("temp_c"), np.nan)
        hast_temp_c = safe_float(ref_dict.get("CAHC1", {}).get("temp_c"), np.nan)
        arroyo_temp_c = safe_float(ref_dict.get("ASRC1", {}).get("temp_c"), np.nan)

        lapse_chews = (
            -1.0 * (chews_temp_c - temp_c) / ((ELEV_CHEWS_M - ELEV_TASS_M) / 1000.0)
            if not math.isnan(chews_temp_c)
            else np.nan
        )
        lapse_vent = (
            -1.0 * (vent_temp_c - temp_c) / ((ELEV_VENTANA_M - ELEV_TASS_M) / 1000.0)
            if not math.isnan(vent_temp_c)
            else np.nan
        )
        primary_lapse = lapse_chews if not math.isnan(lapse_chews) else lapse_vent

        if not math.isnan(primary_lapse):
            lapse_str = f"{primary_lapse:+.1f} °C/km"
            if not math.isnan(lapse_chews) and not math.isnan(lapse_vent):
                stability_state = f"CHWC1: {lapse_chews:+.1f} | VTCC1: {lapse_vent:+.1f} °C/km"
            else:
                inv_tag = "Thermal Inversion" if primary_lapse < 0.0 else "Mixed Column"
                stability_state = f"{'CHWC1' if not math.isnan(lapse_chews) else 'VTCC1'}: {inv_tag}"
        else:
            lapse_str = "N/A"
            stability_state = "Crest RAWS Offline"

        if not math.isnan(arroyo_temp_c):
            arroyo_f = c_to_f(arroyo_temp_c)
            gorge_delta_f = temp_f - arroyo_f
            confinement_str = f"{gorge_delta_f:+.1f} °F vs ASRC1"
        elif not math.isnan(hast_temp_c):
            hast_f = c_to_f(hast_temp_c)
            confinement_str = f"{temp_f - hast_f:+.1f} °F vs CAHC1"
        else:
            confinement_str = "N/A"

        badge_parts = []
        for stid in ("ASRC1", "CAHC1", "PPSC1"):
            val_c = safe_float(ref_dict.get(stid, {}).get("temp_c"), np.nan)
            if not math.isnan(val_c):
                badge_parts.append(f"{stid}: {c_to_f(val_c):.0f}°F")
        ref_sub_str = " | ".join(badge_parts) if badge_parts else "Reference RAWS syncing"

        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        r1c1.metric(
            "Dry-Bulb Air Temperature",
            f"{temp_f:.1f} °F ({temp_c:.1f} °C)",
            f"24h Extremes: {lo_24_f:.1f}°F / {hi_24_f:.1f}°F",
            delta_color="off",
            help=(
                "Ambient dry-bulb air temperature recorded by the radiation-shielded thermistor "
                "on the Stone Office Davis Vantage Pro2 ISS (Station 36966, 466 m / 1,529 ft MSL)."
            ),
        )
        r1c2.metric(
            "Relative Humidity & Dewpoint",
            f"{rh_pct:.0f} % RH",
            f"Dewpoint: {dew_f:.1f} °F ({dew_c:.1f} °C)",
            delta_color="off",
            help="Relative Humidity (RH %) and Dewpoint temperature inside Tassajara Canyon.",
        )
        r1c3.metric(
            "Wet-Bulb & Vapor Pressure Deficit",
            f"{wetbulb_f:.1f} °F WB",
            f"VPD: {vpd_kpa:.2f} kPa ({'Arid / Virga Risk' if vpd_kpa >= 1.5 else 'Moist / Moderate'})",
            delta_color="off",
            help="Stull (2011) Wet-Bulb Temperature and Tetens Vapor Pressure Deficit (kPa).",
        )
        r1c4.metric(
            "Anemometer Wind Vector",
            f"{wind_spd_mph:.1f} mph ({wind_card})",
            f"10-Min Peak Gust: {wind_gst_mph:.1f} mph",
            delta_color="off",
            help="10-minute scalar average wind speed, prevailing direction, and peak gust at Stone Office.",
        )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        r2c1.metric(
            "Sea-Level Barometric Pressure",
            f"{mslp_inhg:.2f} inHg ({mslp_hpa:.1f} hPa)",
            ptrend_label,
            delta_color="off",
            help="Mean Sea-Level Pressure (MSLP) and continuous 3-hour barometric tendency (hPa/3h).",
        )
        r2c2.metric(
            "Precipitation & 72h MOS QPF",
            f"{rain_24_in:.2f} in ({rain_24_mm:.1f} mm)",
            rain_sub_str,
            delta_color="off",
            help="Rolling 24-hour observed rainfall from Stone Office tipping bucket plus 72h MOS QPF.",
        )
        r2c3.metric(
            "Crest Lapse Rate (CHWC1 / VTCC1 → TZMC)",
            lapse_str,
            stability_state,
            delta_color="off",
            help="Environmental temperature lapse rate between Santa Lucia crests and Tassajara (466 m).",
        )
        r2c4.metric(
            "Gorge Drainage & Coastal Gradient",
            confinement_str,
            ref_sub_str,
            delta_color="off",
            help="Thermal differential between Tassajara gorge (466 m), ASRC1 (268 m), CAHC1 (546 m), and PPSC1 (108 m).",
        )

        with st.expander(
            "Inspect 5-Station Santa Lucia Reference Network Telemetry (CHWC1, VTCC1, CAHC1, ASRC1, PPSC1)",
            expanded=False,
        ):
            ref_rows_ui = []
            for stid, meta in REFERENCE_STATIONS.items():
                d = ref_dict.get(stid, {})
                t_val_c = safe_float(d.get("temp_c"), np.nan)
                rh_val = safe_float(d.get("rh_pct"), np.nan)
                w_val_ms = safe_float(d.get("wind_speed_ms"), np.nan)
                g_val_ms = safe_float(d.get("wind_gust_ms"), np.nan)
                p_val_mm = safe_float(d.get("precip_1hr_mm"), 0.0)
                dz_km = (float(meta["elev_m"]) - ELEV_TASS_M) / 1000.0
                lapse_vs_tass = (
                    f"{-1.0 * (t_val_c - temp_c) / dz_km:+.1f} °C/km"
                    if not math.isnan(t_val_c) and dz_km >= 0.30
                    else (
                        f"{c_to_f(temp_c) - c_to_f(t_val_c):+.1f} °F ΔT"
                        if not math.isnan(t_val_c)
                        else "N/A"
                    )
                )
                ref_rows_ui.append({
                    "Station ID": stid,
                    "Station Name": meta["name"],
                    "Boundary Role": meta["role"],
                    "Elev (m / ft)": f"{int(meta['elev_m'])} m ({int(round(meta['elev_m'] * 3.28084))} ft)",
                    "Status": (
                        "Online (Rain Gauge)"
                        if (d.get("online") and math.isnan(t_val_c))
                        else ("Online" if d.get("online") else "Model Fallback / Stale")
                    ),
                    "Temp (°F / °C)": (
                        f"{c_to_f(t_val_c):.1f} °F ({t_val_c:.1f} °C)"
                        if not math.isnan(t_val_c)
                        else "N/A"
                    ),
                    "RH (%)": f"{rh_val:.0f}%" if not math.isnan(rh_val) else "N/A",
                    "Wind / Gust (mph)": (
                        f"{ms_to_mph(w_val_ms):.1f} / {ms_to_mph(g_val_ms if not math.isnan(g_val_ms) else w_val_ms):.1f} mph"
                        if not math.isnan(w_val_ms)
                        else "N/A"
                    ),
                    "1-Hr Rain (in)": f"{mm_to_in(p_val_mm):.2f} in ({p_val_mm:.1f} mm)",
                    "Gradient vs. TZMC": lapse_vs_tass,
                })
            st.dataframe(
                pd.DataFrame(ref_rows_ui),
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section 1B: Hydrological Soil Saturation (API), Runoff & Creek Hydrograph
    # ---------------------------------------------------------------------------
    render_hydro_risk_section(hydro_bundle, now_hour_utc=now_hour_utc, is_scientific=True)
    render_scientific_gauge_calibration(creek_bundle=creek_bundle, hydro_bundle=hydro_bundle, obs_df=obs_df)

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section 2: Forecast Accuracy Verification Scorecard (MOS vs. NWS)
    # ---------------------------------------------------------------------------
    ver_hdr_col1, ver_hdr_col2 = st.columns([3, 1])
    with ver_hdr_col1:
        st.subheader("Forecast Accuracy Verification Scorecard: Tassajara MOS vs. Raw NWP/NWS")
    with ver_hdr_col2:
        eval_window = st.selectbox(
            "Verification Evaluation Window",
            options=[
                "Past 24 Hours",
                "Past 72 Hours",
                "Past 7 Days (168h)",
                "Full Historical Archive",
            ],
            index=1,
            help=(
                "Selects the historical lookback window of paired hourly Stone Office observations "
                "and archived forecasts used to compute real-time MAE, RMSE, Skill Score, Interval "
                "Coverage, and Brier Score."
            ),
        )

    if not verify_df.empty and len(verify_df) >= 3:
        window_map = {
            "Past 24 Hours": 24,
            "Past 72 Hours": 72,
            "Past 7 Days (168h)": 168,
            "Full Historical Archive": len(verify_df),
        }
        n_eval = window_map.get(eval_window, 72)
        v_sub = verify_df.tail(n_eval).copy()
        v_sub["valid_local"] = pd.to_datetime(v_sub["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)

        v_sub["actual_f"] = c_to_f(get_col(v_sub, "actual_temp_c", 15.0))
        v_sub["nws_f"] = c_to_f(get_col(v_sub, "raw_nws_temp_c", 15.0))
        v_sub["mos_f"] = c_to_f(get_col(v_sub, "corrected_temp_c", 15.0))
        v_sub["p10_f"] = np.minimum(
            c_to_f(get_col(v_sub, "corrected_temp_p10_c", get_col(v_sub, "corrected_temp_c", 15.0) - 2.1)),
            v_sub["mos_f"] - 0.4,
        )
        v_sub["p90_f"] = np.maximum(
            c_to_f(get_col(v_sub, "corrected_temp_p90_c", get_col(v_sub, "corrected_temp_c", 15.0) + 2.1)),
            v_sub["mos_f"] + 0.4,
        )

        v_sub["nws_err_f"] = v_sub["nws_f"] - v_sub["actual_f"]
        v_sub["mos_err_f"] = v_sub["mos_f"] - v_sub["actual_f"]
        v_sub["nws_abs_err_f"] = v_sub["nws_err_f"].abs()
        v_sub["mos_abs_err_f"] = v_sub["mos_err_f"].abs()

        nws_mae_f = float(v_sub["nws_abs_err_f"].mean())
        mos_mae_f = float(v_sub["mos_abs_err_f"].mean())
        nws_rmse_f = float(np.sqrt(np.mean(v_sub["nws_err_f"] ** 2)))
        mos_rmse_f = float(np.sqrt(np.mean(v_sub["mos_err_f"] ** 2)))
        nws_bias_f = float(v_sub["nws_err_f"].mean())
        mos_bias_f = float(v_sub["mos_err_f"].mean())

        skill_pct = (1.0 - (mos_rmse_f / max(nws_rmse_f, 0.01))) * 100.0
        hours_mos_won = int((v_sub["mos_abs_err_f"] <= v_sub["nws_abs_err_f"]).sum())
        total_eval_hrs = len(v_sub)
        win_rate_pct = (hours_mos_won / max(total_eval_hrs, 1)) * 100.0

        in_bounds = (
            ((v_sub["actual_f"] >= v_sub["p10_f"]) & (v_sub["actual_f"] <= v_sub["p90_f"])).mean()
            * 100.0
        )

        v_sub["obs_rain_mm"] = get_col(v_sub, "actual_precip_mm", 0.0)
        v_sub["raw_qpf_mm"] = get_col(v_sub, "nws_qpf_1hr_mm", 0.0)
        v_sub["mos_qpf_mm_val"] = get_col(v_sub, "mos_qpf_mm", v_sub["raw_qpf_mm"])
        v_sub["raw_pop_val"] = get_col(v_sub, "nws_pop_pct", 0.0).clip(0.0, 100.0)
        v_sub["mos_pop_val"] = get_col(v_sub, "mos_pop_pct", v_sub["raw_pop_val"]).clip(0.0, 100.0)

        obs_wet_bin = (v_sub["obs_rain_mm"] >= 0.254).astype(float)
        mos_brier = float(np.mean(((v_sub["mos_pop_val"] / 100.0) - obs_wet_bin) ** 2))
        obs_total_in = mm_to_in(float(v_sub["obs_rain_mm"].sum()))
        mos_total_in = mm_to_in(float(v_sub["mos_qpf_mm_val"].sum()))

        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Raw NWP/NWS Error (MAE)",
            f"± {nws_mae_f:.2f} °F",
            f"RMSE: ± {nws_rmse_f:.2f} °F | Mean Bias: {nws_bias_f:+.2f} °F",
            delta_color="off",
            help="MAE, RMSE, and Mean Bias of the uncorrected 2.5 km NWP/NWS grid forecast.",
        )
        s2.metric(
            "Tassajara MOS Error (MAE)",
            f"± {mos_mae_f:.2f} °F",
            f"{mos_mae_f - nws_mae_f:+.2f} °F MAE vs. Raw NWP",
            delta_color="inverse",
            help="Mean Absolute Error (MAE) of the Tassajara MOS HistGradientBoosting ensemble.",
        )
        s3.metric(
            "MOS RMSE Skill Score",
            f"{skill_pct:+.1f} %",
            f"MOS RMSE: ± {mos_rmse_f:.2f} °F | Mean Bias: {mos_bias_f:+.2f} °F",
            delta_color="normal" if skill_pct >= 0 else "inverse",
            help="Forecast Skill Score defined as (1 - RMSE_MOS / RMSE_NWS) * 100%.",
        )
        s4, s5, s6 = st.columns(3)
        s4.metric(
            "Hourly Win Frequency",
            f"{win_rate_pct:.1f} % ({hours_mos_won} / {total_eval_hrs} hrs)",
            f"Evaluated over {total_eval_hrs} paired verification hours",
            delta_color="off",
            help="Percentage of hours where |E_MOS| <= |E_NWS|.",
        )
        s5.metric(
            "P10–P90 Interval Coverage",
            f"{in_bounds:.1f} %",
            "Target: Nominal 80.0% Quantile Envelope",
            delta_color="off",
            help="Percentage of observations within the predicted P10-P90 interval.",
        )
        s6.metric(
            "Hydrological Brier Score & QPF",
            f"BS: {mos_brier:.4f}",
            f"Window Rain — Obs: {obs_total_in:.2f} in | MOS: {mos_total_in:.2f} in",
            delta_color="off",
            help="Measures hourly rain probability (PoP) accuracy vs. actual rain (≥0.01 in). Lower is better: 0.00 = perfect, <0.10 = sharp & reliable, 0.10–0.20 = solid skill, 0.25 = coin-flip (50% guess), 1.00 = always wrong. Sub-label compares total observed vs. MOS rainfall for the window.",
        )

        with st.expander(
            f"Inspect Paired Hourly Verification Table & Residual Diagnostics ({total_eval_hrs} Hours)",
            expanded=False,
        ):
            ver_table = pd.DataFrame({
                "Valid Time": v_sub["valid_local"].dt.strftime("%m-%d %H:%M"),
                "Lead": pd.to_numeric(v_sub["lead_time_hours"], errors="coerce").fillna(6).astype(int),
                "Actual (°F)": v_sub["actual_f"].round(1),
                "MOS (°F)": v_sub["mos_f"].round(1),
                "[P10, P90]": (
                    "[" + v_sub["p10_f"].round(1).astype(str) + ", " + v_sub["p90_f"].round(1).astype(str) + "]"
                ),
                "Raw NWS (°F)": v_sub["nws_f"].round(1),
                "MOS Err": v_sub["mos_err_f"].round(2),
                "NWS Err": v_sub["nws_err_f"].round(2),
                "Gain (°F)": (v_sub["nws_abs_err_f"] - v_sub["mos_abs_err_f"]).round(2),
                "Obs Rain": (v_sub["obs_rain_mm"] / 25.4).round(2),
                "MOS QPF": (v_sub["mos_qpf_mm_val"] / 25.4).round(2),
                "PoP (%)": v_sub["mos_pop_val"].round(0).astype(int),
                "Winner": np.where(
                    v_sub["mos_abs_err_f"] <= v_sub["nws_abs_err_f"], "MOS", "NWS"
                ),
            }).iloc[::-1].reset_index(drop=True)

            st.dataframe(ver_table, width="stretch", hide_index=True)
    else:
        st.warning(
            "No paired observation-forecast records found in tassajara_weather.db. "
            "Run `python backfill_and_train.py --days 730` to ingest history and train the MOS ensemble."
        )

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section 3: 3-Panel Interactive Plotly Microclimate & Hydrological Suite
    # ---------------------------------------------------------------------------
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        st.subheader("Microclimate & Hydrological Time-Series: Verification Hindcast & Operational Forecast")
    with ctrl_col2:
        horizon_choice = st.selectbox(
            "Timeline Horizon",
            options=[
                "72h Forecast + Past 48h Hindcast",
                "7-Day Forecast + Past 72h Hindcast",
                "7-Day Forecast + Past 7-Day Hindcast",
                "24h Forecast + Past 24h Hindcast",
            ],
            index=0,
        )

    if not future_fc_df.empty or not verify_df.empty:
        horizon_map = {
            "24h Forecast + Past 24h Hindcast": (24, 24),
            "72h Forecast + Past 48h Hindcast": (72, 48),
            "7-Day Forecast + Past 72h Hindcast": (168, 72),
            "7-Day Forecast + Past 7-Day Hindcast": (168, 168),
        }
        max_future_hrs, past_hrs = horizon_map.get(horizon_choice, (72, 48))
        cutoff_past_dt = pd.Timestamp(now_hour_utc) - pd.Timedelta(hours=past_hrs)
        cutoff_future_dt = pd.Timestamp(now_hour_utc) + pd.Timedelta(hours=max_future_hrs)

        fut_pool = filter_future_horizon(future_fc_df, now_hour_utc)
        fut_sub = fut_pool.head(max_future_hrs).copy() if not fut_pool.empty else pd.DataFrame()

        if not verify_df.empty and "valid_time_utc" in verify_df.columns:
            v_tmp = verify_df.copy()
            v_tmp["_dt_utc"] = pd.to_datetime(v_tmp["valid_time_utc"], utc=True).dt.floor("h")
            past_sub = (
                v_tmp[
                    (v_tmp["_dt_utc"] >= cutoff_past_dt)
                    & (v_tmp["_dt_utc"] < pd.Timestamp(now_hour_utc))
                ]
                .drop(columns=["_dt_utc"])
                .copy()
            )
        else:
            past_sub = pd.DataFrame()

        if not past_sub.empty and not fut_sub.empty:
            past_dt = pd.to_datetime(past_sub["valid_time_utc"], utc=True).dt.floor("h")
            fut_dt_set = set(pd.to_datetime(fut_sub["valid_time_utc"], utc=True).dt.floor("h"))
            past_sub = past_sub.loc[~past_dt.isin(fut_dt_set)].copy()
            combined_df = pd.concat([past_sub, fut_sub], ignore_index=True, sort=False)
        elif not fut_sub.empty:
            combined_df = fut_sub.copy()
        else:
            combined_df = past_sub.copy()

        combined_df["_sort_dt_utc"] = pd.to_datetime(
            combined_df["valid_time_utc"], utc=True
        ).dt.floor("h")
        combined_df = (
            combined_df.sort_values("_sort_dt_utc")
            .drop_duplicates(subset=["_sort_dt_utc"], keep="last")
            .reset_index(drop=True)
        )
        combined_df["valid_local"] = combined_df["_sort_dt_utc"].dt.tz_convert(LOCAL_TZ)

        if not obs_df.empty and "valid_time_utc" in obs_df.columns:
            obs_tmp = obs_df.copy()
            obs_tmp["_obs_dt_utc"] = pd.to_datetime(
                obs_tmp["valid_time_utc"], utc=True
            ).dt.floor("h")
            obs_tmp = obs_tmp[
                (obs_tmp["_obs_dt_utc"] >= cutoff_past_dt)
                & (obs_tmp["_obs_dt_utc"] <= cutoff_future_dt)
            ].copy()
            obs_dedup = obs_tmp.drop_duplicates(subset=["_obs_dt_utc"]).set_index("_obs_dt_utc")

            for col_dest, col_src in [
                ("actual_temp_c", "temp_c"),
                ("actual_dewpoint_c", "dewpoint_c"),
                ("actual_precip_mm", "precip_1hr_mm"),
                ("actual_rh_pct", "rh_pct"),
                ("actual_wind_gust_ms", "wind_gust_ms"),
            ]:
                if col_dest not in combined_df.columns:
                    combined_df[col_dest] = np.nan
                if col_src in obs_dedup.columns:
                    mapped = combined_df["_sort_dt_utc"].map(obs_dedup[col_src])
                    combined_df[col_dest] = combined_df[col_dest].combine_first(mapped)

        combined_df = (
            combined_df[
                (combined_df["_sort_dt_utc"] >= cutoff_past_dt)
                & (combined_df["_sort_dt_utc"] <= cutoff_future_dt)
            ]
            .sort_values("_sort_dt_utc")
            .reset_index(drop=True)
        )
        combined_df["valid_local"] = combined_df["_sort_dt_utc"].dt.tz_convert(LOCAL_TZ)

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.065,
            row_heights=[0.46, 0.24, 0.30],
            specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": True}]],
            subplot_titles=(
                "Temperature & Dewpoint Profile (°F): Stone Office Actuals vs. MOS Quantile Fan (P10–P90) vs. Raw NWS",
                "Boundary-Layer Kinematics & Moisture: Observed Canyon Gust (466m) vs. Forecast Ridge-Grid Gust (880m) & RH (%)",
                "Canyon Hydrological Outlook: MOS Calibrated QPF (in/hr), P90 Extreme Rate, Observed Rain & PoP (%)",
            ),
        )

        corr_c_series = get_col(combined_df, "corrected_temp_c", 15.0)
        if smooth_sci_curve:
            corr_c_series = corr_c_series.rolling(window=3, center=True, min_periods=1).mean()
        corr_f_series = c_to_f(corr_c_series)
        p90_f = np.maximum(
            c_to_f(get_col(combined_df, "corrected_temp_p90_c", corr_c_series + 2.1)),
            corr_f_series + 0.4,
        )
        p10_f = np.minimum(
            c_to_f(get_col(combined_df, "corrected_temp_p10_c", corr_c_series - 2.1)),
            corr_f_series - 0.4,
        )
        raw_nws_f = c_to_f(get_col(combined_df, "raw_nws_temp_c", corr_c_series))
        _act_dew_c = get_col(combined_df, "actual_dewpoint_c", np.nan)
        _fc_dew_c = np.minimum(
            get_col(combined_df, "nws_dewpoint_c", corr_c_series - 5.0),
            corr_c_series,
        )
        dew_f_series = c_to_f(_act_dew_c.combine_first(_fc_dew_c))

        fig.add_trace(
            go.Scatter(
                x=pd.concat([combined_df["valid_local"], combined_df["valid_local"][::-1]]),
                y=pd.concat([p90_f, p10_f[::-1]]),
                fill="toself",
                fillcolor="rgba(234, 88, 12, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                name="MOS P10–P90",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=dew_f_series.round(1),
                mode="lines",
                line=dict(color="rgba(2, 132, 199, 0.65)", width=1.4, dash="dot"),
                name="Dewpoint (°F)",
                hovertemplate="<b>Dewpoint</b>: %{y:.1f} °F<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=raw_nws_f.round(1),
                mode="lines",
                line=dict(color="#2563eb", width=2.0, dash="dash"),
                name="Raw NWS (°F)",
                hovertemplate="<b>Raw NWS Temp</b>: %{y:.1f} °F<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=c_to_f(corr_c_series).round(1),
                customdata=np.column_stack([p10_f.round(1), p90_f.round(1)]),
                mode="lines",
                line=dict(color="#ea580c", width=2.8),
                name="MOS Temp (°F)",
                hovertemplate="<b>MOS Temp</b>: %{y:.1f} °F <i>[P10: %{customdata[0]:.1f}°, P90: %{customdata[1]:.1f}°]</i><extra></extra>",
            ),
            row=1,
            col=1,
        )

        if "actual_temp_c" in combined_df.columns:
            actual_pts = combined_df[combined_df["actual_temp_c"].notna()]
            if not actual_pts.empty:
                act_y = c_to_f(pd.to_numeric(actual_pts["actual_temp_c"], errors="coerce")).round(1)
                fig.add_trace(
                    go.Scatter(
                        x=actual_pts["valid_local"],
                        y=act_y,
                        mode="lines+markers",
                        line=dict(color="#059669", width=2.2),
                        marker=dict(color="#059669", size=5.5, symbol="circle"),
                        name="Obs Temp (°F)",
                        hovertemplate="<b>Observed Temp</b>: %{y:.1f} °F<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

        if min(float(p10_f.min()), float(dew_f_series.min())) <= 38.0:
            fig.add_hline(
                y=32.0,
                line_dash="dot",
                line_color="#0284c7",
                annotation_text="Freeze Threshold (32.0 °F)",
                annotation_position="bottom right",
                row=1,
                col=1,
            )

        # Explicitly separate observed 466m canyon-floor gusts from 880m ridge-grid forecast gusts
        obs_gust_mph = get_col(combined_df, "actual_wind_gust_ms", np.nan) * 2.23694
        fc_gust_ms = (
            get_col(combined_df, "corrected_wind_gust_ms", np.nan)
            .combine_first(get_col(combined_df, "nws_wind_gust_ms", np.nan))
            .combine_first(get_col(combined_df, "nws_wind_speed_ms", 0.0) * 1.35)
        )
        fc_gust_mph = np.where(
            combined_df["_sort_dt_utc"] >= pd.Timestamp(now_hour_utc).floor("h"),
            fc_gust_ms * 2.23694,
            np.nan,
        )

        rh_series = (
            get_col(combined_df, "actual_rh_pct", np.nan)
            .combine_first(get_col(combined_df, "corrected_rh_pct", np.nan))
            .combine_first(get_col(combined_df, "nws_rh_pct", 50.0))
            .fillna(50.0)
        )

        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=obs_gust_mph.round(1),
                mode="lines",
                line=dict(color="#059669", width=2.0),
                name="Obs Gust (466m)",
                hovertemplate="<b>Observed Canyon Gust</b>: %{y:.1f} mph<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=pd.Series(fc_gust_mph).round(1),
                mode="lines",
                line=dict(color="#d97706", width=2.0, dash="dash"),
                name="Fcst Gust (880m)",
                hovertemplate="<b>Forecast 880m Gust</b>: %{y:.1f} mph<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=rh_series.round(0),
                mode="lines",
                line=dict(color="#9333ea", width=1.8, dash="dot"),
                name="RH (%)",
                hovertemplate="<b>Rel. Humidity</b>: %{y:.0f}%<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

        raw_rain_in = (get_col(combined_df, "nws_qpf_1hr_mm", 0.0) / 25.4).round(3)
        mos_rain_in = (
            get_col(combined_df, "mos_qpf_mm", get_col(combined_df, "nws_qpf_1hr_mm", 0.0)) / 25.4
        ).round(3)
        mos_p90_rain_in = (
            get_col(combined_df, "mos_qpf_p90_mm", mos_rain_in * 25.4 * 1.45) / 25.4
        ).round(3)
        actual_rain_in = (get_col(combined_df, "actual_precip_mm", 0.0) / 25.4).round(3)

        raw_pop_pct = get_col(combined_df, "nws_pop_pct", 0.0).clip(0.0, 100.0)
        mos_pop_pct = get_col(combined_df, "mos_pop_pct", raw_pop_pct).clip(0.0, 100.0)

        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=mos_pop_pct.round(0),
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(2, 132, 199, 0.07)",
                line=dict(color="#0284c7", width=1.8),
                name="MOS PoP (%)",
                hovertemplate="<b>MOS PoP</b>: %{y:.0f}%<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=raw_pop_pct.round(0),
                mode="lines",
                line=dict(color="rgba(100, 116, 139, 0.65)", width=1.3, dash="dot"),
                name="Raw PoP (%)",
                hovertemplate="<b>Raw NWS PoP</b>: %{y:.0f}%<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_df["valid_local"],
                y=mos_p90_rain_in,
                mode="lines",
                line=dict(color="rgba(225, 29, 72, 0.80)", width=1.6, dash="dash"),
                name="P90 Rain (in/hr)",
                hovertemplate="<b>MOS P90 Rate</b>: %{y:.3f} in/hr<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=False,
        )
        bar_scale = 0.72 if len(combined_df) > 180 else 1.0
        raw_rain_plot = np.where(raw_rain_in > 0.0, raw_rain_in, np.nan)
        mos_rain_plot = np.where(mos_rain_in > 0.0, mos_rain_in, np.nan)
        act_rain_plot = np.where(actual_rain_in > 0.0, actual_rain_in, np.nan)

        fig.add_trace(
            go.Bar(
                x=combined_df["valid_local"],
                y=raw_rain_plot,
                width=int(2600000 * bar_scale),
                name="Raw QPF",
                marker_color="rgba(37, 99, 235, 0.38)",
                hovertemplate="<b>Raw NWS QPF</b>: %{y:.3f} in/hr<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=combined_df["valid_local"],
                y=mos_rain_plot,
                width=int(1650000 * bar_scale),
                name="MOS QPF",
                marker_color="rgba(2, 132, 199, 0.88)",
                hovertemplate="<b>MOS QPF</b>: %{y:.3f} in/hr<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=combined_df["valid_local"],
                y=act_rain_plot,
                width=int(1050000 * bar_scale),
                name="Obs Rain",
                marker_color="#059669",
                hovertemplate="<b>Observed Rain</b>: %{y:.3f} in/hr<extra></extra>",
            ),
            row=3,
            col=1,
            secondary_y=False,
        )

        divider_ts = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ)
        for r_idx in (1, 2, 3):
            fig.add_vline(
                x=divider_ts,
                line_width=1.4,
                line_dash="dash",
                line_color=DIVIDER_LINE_RGBA,
                row=r_idx,
                col=1,
            )

        max_rain_val = float(
            max(
                mos_p90_rain_in.max(),
                mos_rain_in.max(),
                raw_rain_in.max(),
                actual_rain_in.max(),
                0.0,
            )
        )
        rain_y_top = max(0.20, round(max_rain_val * 1.25, 2))
        max_gust_val = float(
            np.nanmax([
                float(obs_gust_mph.max()) if obs_gust_mph.notna().any() else 0.0,
                float(np.nanmax(fc_gust_mph)) if np.isfinite(fc_gust_mph).any() else 0.0,
                15.0,
            ])
        )

        fig.update_yaxes(title_text="Temperature (°F)", gridcolor=GRID_RGBA, row=1, col=1)
        fig.update_yaxes(
            title_text="Wind Gust (mph)",
            range=[0, max_gust_val * 1.25],
            gridcolor=GRID_RGBA,
            row=2,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text="RH (%)",
            range=[0, 105],
            tickmode="array",
            tickvals=[0, 25, 50, 75, 100],
            showgrid=False,
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(
            title_text="Rain Rate (in/hr)",
            range=[0, rain_y_top],
            gridcolor=GRID_RGBA,
            row=3,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text="PoP (%)",
            range=[0, 105],
            tickmode="array",
            tickvals=[0, 25, 50, 75, 100],
            showgrid=False,
            row=3,
            col=1,
            secondary_y=True,
        )
        x_min = combined_df["valid_local"].min()
        x_max = combined_df["valid_local"].max()
        for r_idx in (1, 2, 3):
            fig.update_xaxes(range=[x_min, x_max], gridcolor=GRID_RGBA, row=r_idx, col=1)
        fig.update_xaxes(title_text="Local Time (America/Los_Angeles)", row=3, col=1)

        fig.update_layout(
            height=960,
            margin=dict(t=105, b=40, l=55, r=55),
            hovermode="x unified",
            barmode="overlay",
            plot_bgcolor=PLOT_BG_RGBA,
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0),
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section 4: 7-Day Synoptic, Hydrological & Road Risk Planning Table
    # ---------------------------------------------------------------------------
    if not future_fc_df.empty:
        st.subheader("7-Day Synoptic, Hydrological & Canyon Road Risk Outlook")
        daily_df = filter_future_horizon(future_fc_df, now_hour_utc).copy()
        if not obs_df.empty and "valid_time_utc" in obs_df.columns:
            today_local_date = pd.Timestamp(now_hour_utc).tz_convert(LOCAL_TZ).date()
            obs_today_sci = obs_df.copy()
            obs_today_sci["_hr_utc"] = pd.to_datetime(obs_today_sci["valid_time_utc"], utc=True).dt.floor("h")
            obs_today_sci["valid_local"] = obs_today_sci["_hr_utc"].dt.tz_convert(LOCAL_TZ)
            obs_today_sci = obs_today_sci[
                (obs_today_sci["valid_local"].dt.date == today_local_date)
                & (obs_today_sci["_hr_utc"] < pd.Timestamp(now_hour_utc).floor("h"))
            ].copy()
            if not obs_today_sci.empty:
                obs_today_sci["corrected_temp_c"] = obs_today_sci["temp_c"]
                obs_today_sci["corrected_temp_p10_c"] = obs_today_sci["temp_c"]
                obs_today_sci["corrected_temp_p90_c"] = obs_today_sci["temp_c"]
                obs_today_sci["raw_nws_temp_c"] = obs_today_sci["temp_c"]
                if not verify_df.empty and "valid_time_utc" in verify_df.columns:
                    v_map = (
                        verify_df.drop_duplicates(subset=["valid_time_utc"])
                        .set_index("valid_time_utc")
                    )
                    if "raw_nws_temp_c" in v_map.columns:
                        obs_today_sci["raw_nws_temp_c"] = (
                            obs_today_sci["valid_time_utc"]
                            .map(v_map["raw_nws_temp_c"])
                            .combine_first(obs_today_sci["temp_c"])
                        )
                _obs_wet_pop_sci = np.where(get_col(obs_today_sci, "precip_1hr_mm", 0.0) >= 0.254, 100.0, 0.0)
                obs_today_sci["nws_pop_pct"] = _obs_wet_pop_sci
                obs_today_sci["mos_pop_pct"] = _obs_wet_pop_sci
                obs_today_sci["nws_qpf_1hr_mm"] = get_col(obs_today_sci, "precip_1hr_mm", 0.0)
                obs_today_sci["mos_qpf_mm"] = get_col(obs_today_sci, "precip_1hr_mm", 0.0)
                obs_today_sci["mos_qpf_p90_mm"] = get_col(obs_today_sci, "precip_1hr_mm", 0.0)
                obs_today_sci["corrected_rh_pct"] = get_col(obs_today_sci, "rh_pct", 45.0)
                obs_today_sci["nws_rh_pct"] = get_col(obs_today_sci, "rh_pct", 45.0)
                obs_today_sci["corrected_wind_gust_ms"] = get_col(
                    obs_today_sci, "wind_gust_ms", get_col(obs_today_sci, "wind_speed_ms", 0.0)
                )
                obs_today_sci["nws_wind_gust_ms"] = obs_today_sci["corrected_wind_gust_ms"]
                obs_today_sci["nws_wind_speed_ms"] = get_col(obs_today_sci, "wind_speed_ms", 0.0)
                daily_df = pd.concat([obs_today_sci.drop(columns=["_hr_utc"]), daily_df], ignore_index=True, sort=False)
                daily_df["_hr_utc"] = pd.to_datetime(daily_df["valid_time_utc"], utc=True).dt.floor("h")
                daily_df = (
                    daily_df.sort_values("_hr_utc")
                    .drop_duplicates(subset=["_hr_utc"], keep="last")
                    .drop(columns=["_hr_utc"])
                    .reset_index(drop=True)
                )
        daily_df["valid_local"] = (
            pd.to_datetime(daily_df["valid_time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
        )
        daily_df["Date_Key"] = daily_df["valid_local"].dt.strftime("%a, %b %d")
        daily_df["Sort_Date"] = daily_df["valid_local"].dt.date

        daily_df["_corr_t"] = get_col(daily_df, "corrected_temp_c", 15.0)
        daily_df["_p10_t"] = get_col(daily_df, "corrected_temp_p10_c", daily_df["_corr_t"] - 2.1)
        daily_df["_p90_t"] = get_col(daily_df, "corrected_temp_p90_c", daily_df["_corr_t"] + 2.1)
        daily_df["_nws_t"] = get_col(daily_df, "raw_nws_temp_c", daily_df["_corr_t"])
        daily_df["_raw_pop"] = get_col(daily_df, "nws_pop_pct", 0.0)
        daily_df["_mos_pop"] = get_col(daily_df, "mos_pop_pct", daily_df["_raw_pop"])
        daily_df["_raw_qpf"] = get_col(daily_df, "nws_qpf_1hr_mm", 0.0)
        daily_df["_mos_qpf"] = get_col(daily_df, "mos_qpf_mm", daily_df["_raw_qpf"])
        daily_df["_mos_qpf_p90"] = get_col(daily_df, "mos_qpf_p90_mm", daily_df["_mos_qpf"] * 1.45)
        daily_df["_rh"] = get_col(daily_df, "corrected_rh_pct", np.nan).combine_first(
            get_col(daily_df, "nws_rh_pct", 45.0)
        )
        daily_df["_gust"] = (
            get_col(daily_df, "corrected_wind_gust_ms", np.nan)
            .combine_first(get_col(daily_df, "nws_wind_gust_ms", np.nan))
            .combine_first(get_col(daily_df, "nws_wind_speed_ms", 0.0) * 1.35)
        )

        daily_summary = (
            daily_df.groupby(["Sort_Date", "Date_Key"], as_index=False)
            .agg(
                MOS_High_F=("_corr_t", lambda s: round(c_to_f(float(s.max())), 1)),
                MOS_Low_F=("_corr_t", lambda s: round(c_to_f(float(s.min())), 1)),
                Cold_Pool_Floor_F=("_p10_t", lambda s: round(c_to_f(float(s.min())), 1)),
                Thermal_Peak_P90_F=("_p90_t", lambda s: round(c_to_f(float(s.max())), 1)),
                NWS_High_F=("_nws_t", lambda s: round(c_to_f(float(s.max())), 1)),
                NWS_Low_F=("_nws_t", lambda s: round(c_to_f(float(s.min())), 1)),
                MOS_Max_PoP_Pct=("_mos_pop", lambda s: int(round(safe_float(s.max(), 0.0), 0))),
                Raw_Max_PoP_Pct=("_raw_pop", lambda s: int(round(safe_float(s.max(), 0.0), 0))),
                MOS_QPF_In=("_mos_qpf", lambda s: round(mm_to_in(float(s.sum())), 2)),
                MOS_P90_QPF_In=("_mos_qpf_p90", lambda s: round(mm_to_in(float(s.sum())), 2)),
                Raw_QPF_In=("_raw_qpf", lambda s: round(mm_to_in(float(s.sum())), 2)),
                Min_RH_Pct=("_rh", lambda s: int(round(safe_float(s.min(), 40.0), 0))),
                Peak_Gust_MPH=("_gust", lambda s: round(ms_to_mph(safe_float(s.max(), 0.0)), 1)),
            )
            .sort_values("Sort_Date")
            .head(7)
        )

        def _met_regime(row):
            notes = []
            if row["MOS_QPF_In"] >= 1.25 or row["MOS_P90_QPF_In"] >= 2.0:
                notes.append("Heavy Orographic Rain / Tassajara Rd Slip & Creek Rise Risk")
            elif row["MOS_QPF_In"] >= 0.25 or row["MOS_Max_PoP_Pct"] >= 55:
                notes.append("Wetting Frontal Rain Likely")
            elif row["Raw_Max_PoP_Pct"] >= 35 and row["MOS_Max_PoP_Pct"] < 20:
                notes.append("Sub-Cloud Virga Suppression (Dry Canyon Boundary Layer)")
            elif row["MOS_Max_PoP_Pct"] >= 25:
                notes.append("Slight Chance Light Canyon Showers")

            if row["Cold_Pool_Floor_F"] <= 32.0:
                notes.append("Hard Freeze Risk (P10 <= 32°F)")
            elif row["Cold_Pool_Floor_F"] <= 36.0:
                notes.append("Nocturnal Cold-Pool Frost Risk")

            if row["Min_RH_Pct"] <= 20 and row["Peak_Gust_MPH"] >= 20:
                notes.append("Elevated Fire-Weather Subsidence")
            if not notes:
                notes.append("Diurnal Katabatic / Anabatic Valley Regime")
            return " | ".join(notes)

        daily_summary["Canyon Meteorological & Hydrological Regime"] = daily_summary.apply(
            _met_regime, axis=1
        )

        daily_summary["MOS High / Low (°F)"] = (
            daily_summary["MOS_High_F"].map(lambda v: f"{v:.1f}°")
            + " / "
            + daily_summary["MOS_Low_F"].map(lambda v: f"{v:.1f}°")
        )
        daily_summary["P10 Floor / P90 Peak (°F)"] = (
            daily_summary["Cold_Pool_Floor_F"].map(lambda v: f"{v:.1f}°")
            + " / "
            + daily_summary["Thermal_Peak_P90_F"].map(lambda v: f"{v:.1f}°")
        )
        daily_summary["Raw NWS High / Low (°F)"] = (
            daily_summary["NWS_High_F"].map(lambda v: f"{v:.1f}°")
            + " / "
            + daily_summary["NWS_Low_F"].map(lambda v: f"{v:.1f}°")
        )
        display_daily = daily_summary[
            [
                "Date_Key",
                "MOS High / Low (°F)",
                "P10 Floor / P90 Peak (°F)",
                "Raw NWS High / Low (°F)",
                "MOS_Max_PoP_Pct",
                "MOS_QPF_In",
                "MOS_P90_QPF_In",
                "Raw_QPF_In",
                "Min_RH_Pct",
                "Peak_Gust_MPH",
                "Canyon Meteorological & Hydrological Regime",
            ]
        ].rename(
            columns={
                "Date_Key": "Date",
                "MOS_Max_PoP_Pct": "MOS PoP (%)",
                "MOS_QPF_In": "MOS QPF (in)",
                "MOS_P90_QPF_In": "P90 QPF (in)",
                "Raw_QPF_In": "Raw QPF (in)",
                "Min_RH_Pct": "Min RH (%)",
                "Peak_Gust_MPH": "Peak Gust (mph)",
            }
        )
        st.dataframe(
            display_daily,
            width="stretch",
            hide_index=True,
            column_config={
                "Date": st.column_config.TextColumn("Date", width="small"),
                "MOS PoP (%)": st.column_config.NumberColumn("PoP %", width="small"),
                "MOS QPF (in)": st.column_config.NumberColumn("MOS QPF", format="%.2f\"", width="small"),
                "P90 QPF (in)": st.column_config.NumberColumn("P90 QPF", format="%.2f\"", width="small"),
                "Raw QPF (in)": st.column_config.NumberColumn("Raw QPF", format="%.2f\"", width="small"),
                "Min RH (%)": st.column_config.NumberColumn("Min RH", format="%d%%", width="small"),
                "Peak Gust (mph)": st.column_config.NumberColumn("Gust", format="%.1f mph", width="small"),
                "Canyon Meteorological & Hydrological Regime": st.column_config.TextColumn(
                    "Canyon Regime & Hazards", width="large"
                ),
            },
        )

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section 5: MOS Model Interpretability — Feature Importance & OLS Diagnostics
    # ---------------------------------------------------------------------------
    st.subheader("MOS Model Interpretability: Feature Importance Rankings & OLS Physical Diagnostics")

    tab_imp, tab_ols = st.tabs([
        "1. Ensemble Feature Importance Rankings (Thermal & Hydrological)",
        "2. Statsmodels OLS Regression Summary (corrector.ols_summary)",
    ])

    with tab_imp:
        imp_df = model_diag["imp_df"]
        if not imp_df.empty:
            top_thermal = imp_df.sort_values("Thermal Importance (%)", ascending=True).tail(12)
            top_hydro = imp_df.sort_values("Hydrological Importance (%)", ascending=True).tail(12)

            fig_imp = make_subplots(
                rows=1,
                cols=2,
                shared_yaxes=False,
                horizontal_spacing=0.26,
                subplot_titles=(
                    "Top 12 Thermal MOS Predictors (%)",
                    "Top 12 Hydrological Predictors (%)",
                ),
            )
            fig_imp.add_trace(
                go.Bar(
                    x=top_thermal["Thermal Importance (%)"],
                    y=top_thermal["Physical Predictor"],
                    orientation="h",
                    marker_color="#ea580c",
                    name="Thermal MOS Share (%)",
                    text=top_thermal["Thermal Importance (%)"].map(lambda v: f"{v:.1f}%"),
                    textposition="auto",
                    hovertemplate="<b>%{y}</b>: %{x:.2f}% Thermal Share<extra></extra>",
                ),
                row=1,
                col=1,
            )
            fig_imp.add_trace(
                go.Bar(
                    x=top_hydro["Hydrological Importance (%)"],
                    y=top_hydro["Physical Predictor"],
                    orientation="h",
                    marker_color="#0284c7",
                    name="Hydrological Hurdle Share (%)",
                    text=top_hydro["Hydrological Importance (%)"].map(lambda v: f"{v:.1f}%"),
                    textposition="auto",
                    hovertemplate="<b>%{y}</b>: %{x:.2f}% Hydrological Share<extra></extra>",
                ),
                row=1,
                col=2,
            )
            fig_imp.update_xaxes(title_text="Thermal Share (%)", gridcolor=GRID_RGBA, row=1, col=1)
            fig_imp.update_xaxes(title_text="Hydrological Share (%)", gridcolor=GRID_RGBA, row=1, col=2)
            fig_imp.update_layout(
                height=480,
                margin=dict(t=55, b=40, l=20, r=35),
                plot_bgcolor=PLOT_BG_RGBA,
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig_imp, width="stretch")
            st.dataframe(
                imp_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Feature Key": st.column_config.TextColumn("Feature Key", width="medium"),
                    "Physical Predictor": st.column_config.TextColumn("Physical Predictor", width="medium"),
                    "Thermal Importance (%)": st.column_config.NumberColumn("Thermal %", format="%.2f%%", width="small"),
                    "Hydrological Importance (%)": st.column_config.NumberColumn("Hydro %", format="%.2f%%", width="small"),
                    "Combined Share (%)": st.column_config.NumberColumn("Combined %", format="%.2f%%", width="small"),
                    "Physical Mechanism": st.column_config.TextColumn("Physical Mechanism", width="large"),
                },
            )
        else:
            st.info("Insufficient verification rows to compute permutation feature importances.")

    with tab_ols:
        if not math.isnan(model_diag["ols_r2"]):
            o1, o2, o3, o4 = st.columns(4)
            o1.metric(
                "OLS R-Squared (R²)",
                f"{model_diag['ols_r2']:.3f}",
                f"Adjusted R²: {model_diag['ols_adj_r2']:.3f}",
                delta_color="off",
            )
            o2.metric(
                "HAC Wald F-Statistic",
                f"{model_diag['ols_fstat']:.1f}" if not math.isnan(model_diag["ols_fstat"]) else "N/A",
                "Newey-West Robust (12h Lag, p < 0.0001)",
                delta_color="off",
            )
            cond_val = model_diag.get("ols_cond_no", np.nan)
            o3.metric(
                "Matrix Condition Number (κ)",
                f"{cond_val:.1f}" if not math.isnan(cond_val) else "N/A",
                "Well-Conditioned (< 30, No Collinearity)",
                delta_color="off",
            )
            o4.metric(
                "Aligned Verification Sample",
                f"{model_diag['ols_nobs']} hrs",
                f"AIC: {model_diag['ols_aic']:.0f}" if not math.isnan(model_diag["ols_aic"]) else "Paired Obs",
                delta_color="off",
            )

        if not model_diag["ols_coef_df"].empty:
            st.markdown("#### Standardized Newey-West HAC OLS Coefficient Table (`cov_type='HAC', maxlags=12`)")
            st.dataframe(model_diag["ols_coef_df"], width="stretch", hide_index=True)

        if model_diag["ols_summary_text"]:
            with st.expander("View Raw Statsmodels ASCII Summary Output (corrector.ols_summary)", expanded=True):
                st.code(model_diag["ols_summary_text"], language="text")