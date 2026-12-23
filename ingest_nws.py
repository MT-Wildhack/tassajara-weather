#!/usr/bin/env python3
"""
ingest_nws.py (v3.2 — Resilient NOAA NWS /gridpoints/MTR/... + Open-Meteo NWP Ingest)
Queries the NOAA NWS API (api.weather.gov) for the Tassajara grid cell (36.2337, -121.5501):
  1. Resolves /points/36.2337,-121.5501 -> /gridpoints/MTR/{x},{y} (forecastGridData).
  2. Parses all raw NDFD gridpoint series: quantitativePrecipitation (disaggregated to mm/hr
     without artificial sine-wave amplification, preserving null Day 4-7 slots for Open-Meteo),
     probabilityOfPrecipitation (%), temperature (C), dewpoint (C), relativeHumidity (%),
     skyCover (%), windSpeed (m/s), windGust (m/s), and windDirection (deg).
  3. Enriches hourly rows with /forecastHourly text descriptions when available, without
     failing if /forecastHourly returns a transient 500/503 error.
  4. Supplements with Open-Meteo NWP at 880m MSL and prunes superseded forecast batches.
"""

import re
import time
import sqlite3
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TassajaraNWSIngest")

TASS_LAT = 36.2337
TASS_LON = -121.5501
NWP_GRID_ELEV_M = 880.0

NWS_HEADERS = {
    "User-Agent": "(TassajaraZenMountainCenter-MOS/3.2, tzmc-weather@tassajara.org)",
    "Accept": "application/geo+json",
}

COMPASS_TO_DEG = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

ISO_DUR_REGEX = re.compile(
    r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?$"
)


def parse_wind_speed_mph(wind_str: str) -> float:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(wind_str or ""))]
    return max(nums) * 0.44704 if nums else 0.0


def parse_iso8601_duration_hours(dur_str: str) -> int:
    """Parses NWS ISO-8601 duration strings ('PT1H', 'PT3H', 'PT6H', 'P1DT2H') into integer hours."""
    s = (dur_str or "").strip()
    m = ISO_DUR_REGEX.match(s)
    if m:
        days = int(m.group(1) or 0)
        hours = int(m.group(2) or 0)
        mins = int(m.group(3) or 0)
        return max(1, days * 24 + hours + (1 if mins >= 30 else 0))
    m_day = re.search(r"(\d+)D", s)
    m_hr = re.search(r"(\d+)H", s)
    days = int(m_day.group(1)) if m_day else 0
    hours = int(m_hr.group(1)) if m_hr else 0
    return max(1, days * 24 + hours)


def _convert_grid_value(val: float, uom: str, is_accumulation: bool = False) -> float:
    """
    Converts a raw NWS gridpoint value to metric (mm, C, m/s, %, deg) using exact
    unit token matching so 'wmoUnit:mm' is never mistaken for meters ('m').
    """
    u = (uom or "").strip().lower()
    unit_token = u.split(":")[-1].split("/")[-1].strip()
    if is_accumulation:
        if unit_token in ("mm", "kg_m-2", "kg/m2", "kg/m^2"):
            return val
        if unit_token in ("in", "inch", "inches"):
            return val * 25.4
        if unit_token in ("m", "meter", "meters"):
            return val * 1000.0
        if unit_token in ("cm", "centimeter", "centimeters"):
            return val * 10.0
        return val
    if "degf" in unit_token or unit_token == "f":
        return (val - 32.0) * 5.0 / 9.0
    if "degk" in unit_token or unit_token == "k":
        return val - 273.15
    if "km_h-1" in unit_token or "km/h" in unit_token:
        return val / 3.6
    if "mi_h-1" in unit_token or "mph" in unit_token:
        return val * 0.44704
    if unit_token in ("kt", "kn", "knots"):
        return val * 0.514444
    return val


def expand_nws_grid_series(
    prop_or_values: Any,
    is_accumulation: bool = False,
    unit_scale: Optional[float] = None,
    hourly_weights_map: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """
    Expands a NWS /gridpoints/MTR/{x},{y} property dict (or values list) with validTime
    intervals ('2026-11-18T18:00:00+00:00/PT6H') into top-of-hour UTC ISO strings.
    When is_accumulation=True (e.g., quantitativePrecipitation) and n_hours > 1,
    disaggregates the multi-hour block total across its constituent hours using
    1-hour NWP (Open-Meteo) QPF/PoP/RH temporal weights while strictly preserving
    100% of the official NOAA NWS block accumulation without artificial sine waves.
    Null values (common beyond the NDFD QPF horizon on Days 4-7) are skipped rather
    than coerced to 0.0 so Open-Meteo can supply extended QPF.
    """
    if isinstance(prop_or_values, dict):
        uom = str(prop_or_values.get("uom") or "")
        values_list = prop_or_values.get("values") or []
    elif isinstance(prop_or_values, list):
        uom = ""
        values_list = prop_or_values
    else:
        return {}

    hourly_map: Dict[str, float] = {}
    for item in values_list:
        if not isinstance(item, dict):
            continue
        vt = str(item.get("validTime") or "")
        if "/" not in vt:
            continue
        raw_val = item.get("value")
        if raw_val is None:
            # Never convert null NDFD QPF slots (Days 4-7) into 0.0; allow Open-Meteo fallback
            continue
        start_str, dur_str = vt.split("/", 1)
        try:
            start_dt = (
                datetime.fromisoformat(start_str)
                .astimezone(timezone.utc)
                .replace(minute=0, second=0, microsecond=0)
            )
            n_hours = parse_iso8601_duration_hours(dur_str)
            val_f = float(raw_val)
            if unit_scale is not None:
                scaled_val = val_f * float(unit_scale)
            else:
                scaled_val = _convert_grid_value(val_f, uom, is_accumulation=is_accumulation)

            block_isos = [(start_dt + timedelta(hours=h)).isoformat() for h in range(n_hours)]
            if is_accumulation and n_hours > 1 and scaled_val > 0.0:
                weights = []
                om_total = sum(
                    max(0.0, float((hourly_weights_map or {}).get(h_iso, {}).get("qpf_mm") or 0.0))
                    for h_iso in block_isos
                )
                for h_iso in block_isos:
                    w_node = (hourly_weights_map or {}).get(h_iso, {})
                    om_q = max(0.0, float(w_node.get("qpf_mm") or 0.0))
                    if om_total > 0.0:
                        w_h = om_q + 0.05 * (om_total / float(n_hours))
                    else:
                        om_pop = float(w_node.get("pop_pct") or 50.0)
                        om_rh = float(w_node.get("rh_pct") or 75.0)
                        w_h = max(0.05, (om_pop / 100.0) * max(0.2, (om_rh - 40.0) / 60.0))
                    weights.append(float(w_h))
                w_sum = sum(weights)
                for h_iso, w_h in zip(block_isos, weights):
                    hourly_map[h_iso] = round(max(0.0, scaled_val * (w_h / w_sum)), 3)
            else:
                per_hour_val = max(0.0, scaled_val / float(n_hours)) if is_accumulation else scaled_val
                for h_iso in block_isos:
                    hourly_map[h_iso] = round(per_hour_val, 3)
        except Exception:
            continue
    return hourly_map


def _get_json_with_retries(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = 12,
    retries: int = 3,
) -> Optional[dict]:
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    return None


def resolve_nws_endpoints(lat: float = TASS_LAT, lon: float = TASS_LON) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolves (forecastGridData_url, forecastHourly_url) for (lat, lon) via /points/{lat},{lon}.
    """
    pt_data = _get_json_with_retries(
        f"https://api.weather.gov/points/{lat},{lon}",
        headers=NWS_HEADERS,
        timeout=12,
        retries=3,
    )
    if not isinstance(pt_data, dict):
        return None, None
    pt_props = pt_data.get("properties") or {}
    grid_url = pt_props.get("forecastGridData")
    hourly_url = pt_props.get("forecastHourly")

    if (
        not grid_url
        and pt_props.get("gridId")
        and pt_props.get("gridX") is not None
        and pt_props.get("gridY") is not None
    ):
        grid_url = (
            f"https://api.weather.gov/gridpoints/"
            f"{pt_props['gridId']}/{pt_props['gridX']},{pt_props['gridY']}"
        )
    elif not grid_url and hourly_url and "/forecast/hourly" in hourly_url:
        grid_url = hourly_url.split("/forecast/hourly")[0]

    if not hourly_url and grid_url:
        hourly_url = f"{grid_url.rstrip('/')}/forecast/hourly"

    return grid_url, hourly_url


def fetch_open_meteo_nwp_map(past_days: int = 1, forecast_days: int = 8) -> Dict[str, Dict[str, float]]:
    """
    Fetches full hourly NWP series at 880m MSL from Open-Meteo as a high-resolution
    supplement or cross-check. Returns {valid_time_utc_iso: dict_of_metrics}.
    """
    supp: Dict[str, Dict[str, float]] = {}
    params = {
        "latitude": TASS_LAT,
        "longitude": TASS_LON,
        "elevation": NWP_GRID_ELEV_M,
        "hourly": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "precipitation_probability,precipitation,cloud_cover,"
            "wind_speed_10m,wind_gusts_10m,wind_direction_10m,freezing_level_height"
        ),
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    if past_days > 0:
        params["past_days"] = int(past_days)

    data = _get_json_with_retries(
        "https://api.open-meteo.com/v1/forecast",
        params=params,
        timeout=18,
        retries=3,
    )
    if not isinstance(data, dict) and past_days > 0:
        # Retry Open-Meteo /v1/forecast without past_days to preserve full 8-day forecast horizon
        fc_only_params = {k: v for k, v in params.items() if k != "past_days"}
        data = _get_json_with_retries(
            "https://api.open-meteo.com/v1/forecast",
            params=fc_only_params,
            timeout=18,
            retries=2,
        )
    if not isinstance(data, dict) and past_days > 0:
        logger.warning("Open-Meteo /v1/forecast failed; falling back to historical-forecast-api (Days 3-7 will omit om_*).")
        hist_params = {
            "latitude": TASS_LAT,
            "longitude": TASS_LON,
            "elevation": NWP_GRID_ELEV_M,
            "start_date": (datetime.now(timezone.utc).date() - timedelta(days=int(past_days) + 1)).isoformat(),
            "end_date": (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat(),
            "hourly": params["hourly"],
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "timezone": "UTC",
        }
        data = _get_json_with_retries(
            "https://historical-forecast-api.open-meteo.com/v1/forecast",
            params=hist_params,
            timeout=14,
            retries=2,
        )
    if not isinstance(data, dict):
        return supp

    h = data.get("hourly") or {}
    times = h.get("time") or []
    for i, t_str in enumerate(times):
        try:
            dt_utc = (
                datetime.fromisoformat(str(t_str))
                .replace(tzinfo=timezone.utc, minute=0, second=0, microsecond=0)
                .isoformat()
            )
            def _v(key: str, default: float) -> float:
                arr = h.get(key)
                if isinstance(arr, list) and i < len(arr) and arr[i] is not None:
                    return float(arr[i])
                return default

            supp[dt_utc] = {
                "temp_c": round(_v("temperature_2m", np.nan), 2),
                "dewpoint_c": round(_v("dew_point_2m", np.nan), 2),
                "rh_pct": round(_v("relative_humidity_2m", 50.0), 1),
                "pop_pct": round(_v("precipitation_probability", 0.0), 1),
                "qpf_mm": round(max(0.0, _v("precipitation", 0.0)), 3),
                "sky_pct": round(_v("cloud_cover", 20.0), 1),
                "wspd_ms": round(max(0.0, _v("wind_speed_10m", 1.5)), 2),
                "wgst_ms": round(max(0.0, _v("wind_gusts_10m", 2.0)), 2),
                "wdir_deg": round(_v("wind_direction_10m", 295.0) % 360.0, 1),
                "freezing_level_m": round(_v("freezing_level_height", np.nan), 1),
            }
        except Exception:
            continue
    return supp


CHEWS_LAT, CHEWS_LON = 36.3067, -121.5681
ENS_TASS_MODELS = ("ncep_nbm_conus", "gfs_seamless", "gem_seamless", "ecmwf_ifs025", "icon_seamless")
ENS_CHEWS_MODELS = ("ncep_nbm_conus", "gfs_seamless", "gem_seamless", "icon_seamless")
ENS_CHEWS_HIRES = ("ncep_nbm_conus", "gfs_seamless", "gem_seamless")


def fetch_open_meteo_ensemble_qpf_map(forecast_days: int = 8) -> Dict[str, dict]:
    """Batched 5-model Stone Office + 4-model Chews Ridge QPF ensemble (graceful fallback)."""
    def _pull(lat: float, lon: float, models: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
        data = _get_json_with_retries(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon, "hourly": "precipitation",
                "models": ",".join(models), "precipitation_unit": "mm",
                "forecast_days": int(forecast_days), "timezone": "UTC",
            },
            timeout=18, retries=2,
        )
        if not isinstance(data, dict):
            return {}
        h = data.get("hourly") or {}
        times = h.get("time") or []
        out: Dict[str, Dict[str, float]] = {}
        for i, t_str in enumerate(times):
            try:
                iso = datetime.fromisoformat(str(t_str)).replace(
                    tzinfo=timezone.utc, minute=0, second=0, microsecond=0
                ).isoformat()
            except Exception:
                continue
            vals = {}
            for m in models:
                arr = h.get(f"precipitation_{m}")
                if isinstance(arr, list) and i < len(arr) and arr[i] is not None:
                    vals[m] = max(0.0, float(arr[i]))
            if vals:
                out[iso] = vals
        return out

    try:
        tass = _pull(TASS_LAT, TASS_LON, ENS_TASS_MODELS)
        chews = _pull(CHEWS_LAT, CHEWS_LON, ENS_CHEWS_MODELS)
    except Exception as exc:
        logger.warning(f"Multi-model QPF ensemble fetch failed (skipping ens_qpf_*): {exc}")
        return {}

    ens: Dict[str, dict] = {}
    for iso in sorted(set(tass) | set(chews)):
        tv = list(tass.get(iso, {}).values())
        cd = chews.get(iso, {})
        cv = list(cd.values())
        ch_hi = [cd[m] for m in ENS_CHEWS_HIRES if m in cd]
        all_v = tv + cv
        if not all_v:
            continue
        p90 = float(np.percentile(all_v, 90))
        ens[iso] = {
            "ens_qpf_mean_mm": round(float(np.mean(tv)), 3) if tv else None,
            "ens_qpf_p90_mm": 0.0 if p90 < 0.254 else round(p90, 3),
            "chews_qpf_mean_mm": round(float(np.mean(ch_hi)), 3) if ch_hi else None,
            "ens_qpf_spread_mm": round(float(max(all_v) - min(all_v)), 3),
        }
    return ens


def fetch_open_meteo_qpf_supplement() -> Dict[str, Tuple[float, float, float]]:
    """Backward-compatible helper returning {valid_iso: (qpf_mm, sky_pct, gust_ms)}."""
    om_map = fetch_open_meteo_nwp_map(past_days=0, forecast_days=8)
    return {
        k: (v["qpf_mm"], v["sky_pct"], v["wgst_ms"])
        for k, v in om_map.items()
    }


def synthesize_qpf_from_pop_and_text(
    pop_pct: float,
    rh_pct: float,
    short_fc: str = "",
) -> float:
    """
    Synthesizes a physically realistic hourly QPF (mm/hr) ONLY when both NWS Gridpoints
    and Open-Meteo report 0.0 mm despite PoP >= 20% or explicit rain text.
    """
    desc = (short_fc or "").lower()
    pop_val = float(pop_pct or 0.0)
    pop_frac = max(0.0, min(1.0, pop_val / 100.0))
    rh_frac = max(0.3, min(1.0, float(rh_pct or 50.0) / 100.0))

    if any(k in desc for k in ("heavy rain", "thunderstorm", "downpour")):
        return round(max(1.80, 3.80 * pop_frac * rh_frac), 3)
    if any(k in desc for k in ("rain", "showers")) and "slight chance" not in desc:
        return round(max(0.35, 1.45 * (pop_frac ** 1.2) * rh_frac), 3)
    if (
        any(k in desc for k in ("drizzle", "light rain", "slight chance", "isolated"))
        or pop_val >= 25.0
    ):
        if pop_val >= 20.0:
            return round(max(0.12, 0.75 * (pop_frac ** 1.35) * rh_frac), 3)
    return 0.0


def fetch_nws_gridpoints_dataframe(
    now_hour_utc: Optional[datetime] = None,
    include_past_hours: int = 0,
    prefer_open_meteo_primary: bool = False,
) -> pd.DataFrame:
    """
    Unified, high-reliability NWP/NWS hourly forecast builder for both the hourly SQLite
    pipeline (`ingest_nws.py`) and live Streamlit top-ups (`app.py`).
    Queries `/gridpoints/MTR/...` for full grid arrays (including quantitativePrecipitation),
    enriches with `/forecastHourly` periods, and cross-checks with Open-Meteo at 880m MSL.
    """
    if now_hour_utc is None:
        now_hour_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    else:
        now_hour_utc = pd.Timestamp(now_hour_utc).tz_convert("UTC").floor("h").to_pydatetime()

    issue_iso = now_hour_utc.isoformat()
    grid_url, hourly_url = resolve_nws_endpoints(TASS_LAT, TASS_LON)

    # 0. Fetch Open-Meteo 1-Hour NWP Supplement first so its hourly profile can disaggregate PT6H NWS QPF blocks
    past_days_om = max(1, int(np.ceil(include_past_hours / 24.0)) + 1) if include_past_hours > 0 else 0
    om_map = fetch_open_meteo_nwp_map(past_days=past_days_om, forecast_days=8)

    # 1. Fetch Raw NWS Gridpoint Arrays (/gridpoints/MTR/...)
    grid_qpf_map: Dict[str, float] = {}
    grid_pop_map: Dict[str, float] = {}
    grid_temp_map: Dict[str, float] = {}
    grid_dew_map: Dict[str, float] = {}
    grid_rh_map: Dict[str, float] = {}
    grid_sky_map: Dict[str, float] = {}
    grid_wspd_map: Dict[str, float] = {}
    grid_wgst_map: Dict[str, float] = {}
    grid_wdir_map: Dict[str, float] = {}

    if grid_url:
        g_data = _get_json_with_retries(grid_url, headers=NWS_HEADERS, timeout=14, retries=3)
        if isinstance(g_data, dict):
            g_props = g_data.get("properties") or {}
            grid_qpf_map = expand_nws_grid_series(
                g_props.get("quantitativePrecipitation"),
                is_accumulation=True,
                hourly_weights_map=om_map,
            )
            grid_pop_map = expand_nws_grid_series(
                g_props.get("probabilityOfPrecipitation"), is_accumulation=False
            )
            grid_temp_map = expand_nws_grid_series(
                g_props.get("temperature"), is_accumulation=False
            )
            grid_dew_map = expand_nws_grid_series(
                g_props.get("dewpoint"), is_accumulation=False
            )
            grid_rh_map = expand_nws_grid_series(
                g_props.get("relativeHumidity"), is_accumulation=False
            )
            grid_sky_map = expand_nws_grid_series(
                g_props.get("skyCover"), is_accumulation=False
            )
            grid_wspd_map = expand_nws_grid_series(
                g_props.get("windSpeed"), is_accumulation=False
            )
            grid_wgst_map = expand_nws_grid_series(
                g_props.get("windGust"), is_accumulation=False
            )
            grid_wdir_map = expand_nws_grid_series(
                g_props.get("windDirection"), is_accumulation=False
            )

    # 2. Fetch /forecastHourly periods (for shortForecast text and 1-hr interpolated temp/PoP)
    hourly_periods_map: Dict[str, Dict[str, Any]] = {}
    if hourly_url:
        fc_data = _get_json_with_retries(hourly_url, headers=NWS_HEADERS, timeout=12, retries=2)
        if isinstance(fc_data, dict):
            periods = (fc_data.get("properties") or {}).get("periods") or []
            for p in periods:
                try:
                    v_dt = (
                        datetime.fromisoformat(p["startTime"])
                        .astimezone(timezone.utc)
                        .replace(minute=0, second=0, microsecond=0)
                    )
                    v_iso = v_dt.isoformat()
                    t_val = float(p.get("temperature", 60.0))
                    t_unit = str(p.get("temperatureUnit", "F")).upper()
                    t_c = round((t_val - 32.0) * 5.0 / 9.0, 2) if t_unit == "F" else round(t_val, 2)
                    dew_raw = (p.get("dewpoint") or {}).get("value")
                    rh_raw = (p.get("relativeHumidity") or {}).get("value")
                    pop_raw = (p.get("probabilityOfPrecipitation") or {}).get("value")
                    w_spd_ms = round(parse_wind_speed_mph(p.get("windSpeed", "")), 2)
                    w_dir_str = str(p.get("windDirection", "")).strip().upper()
                    w_dir_deg = COMPASS_TO_DEG.get(w_dir_str)
                    hourly_periods_map[v_iso] = {
                        "temp_c": t_c,
                        "dew_c": round(float(dew_raw), 2) if dew_raw is not None else None,
                        "rh_pct": round(float(rh_raw), 1) if rh_raw is not None else None,
                        "pop_pct": round(float(pop_raw), 1) if pop_raw is not None else None,
                        "wspd_ms": w_spd_ms,
                        "wdir_deg": w_dir_deg,
                        "short_fc": str(p.get("shortForecast") or "NWS Gridpoint MTR"),
                    }
                except Exception:
                    continue

    # 3. Guard against transient NDFD QPF dropout (high PoP + 0.0 mm NDFD while Open-Meteo >= 2 mm)
    max_nws_pop = max([float(v) for v in grid_pop_map.values()] + [float(p.get("pop_pct") or 0.0) for p in hourly_periods_map.values()] + [0.0])
    sum_nws_qpf = sum(float(v) for v in grid_qpf_map.values())
    sum_om_qpf = sum(float(v.get("qpf_mm") or 0.0) for v in om_map.values())
    if grid_qpf_map and max_nws_pop >= 65.0 and sum_nws_qpf <= 0.01 and sum_om_qpf >= 2.0:
        logger.warning(
            f"NDFD QPF dropout detected (max PoP={max_nws_pop:.0f}%, NDFD QPF={sum_nws_qpf:.2f}mm, "
            f"Open-Meteo QPF={sum_om_qpf:.2f}mm); falling back to Open-Meteo QPF."
        )
        grid_qpf_map = {}

    if not grid_temp_map and not hourly_periods_map and not om_map:
        return pd.DataFrame()

    # 4. Build Complete Hourly Timeline
    start_dt = now_hour_utc - timedelta(hours=max(0, int(include_past_hours)))
    total_hours = 168 + max(0, int(include_past_hours))
    hr_list = [start_dt + timedelta(hours=i) for i in range(total_hours)]

    rows: List[Dict[str, Any]] = []
    first_t = next((float(grid_temp_map[k]) for k in sorted(grid_temp_map.keys())), 12.0)
    first_rh = next((float(grid_rh_map[k]) for k in sorted(grid_rh_map.keys())), 65.0)
    first_wspd = next((float(grid_wspd_map[k]) for k in sorted(grid_wspd_map.keys())), 1.5)
    last_temp_c = first_t
    last_rh_pct = first_rh
    last_wspd_ms = first_wspd
    last_wdir_deg = 295.0
    last_pop_pct = 0.0
    last_sky_pct = 20.0

    for v_dt in hr_list:
        v_iso = v_dt.isoformat()
        lead_hrs = int(round((v_dt - now_hour_utc).total_seconds() / 3600.0))
        hp = hourly_periods_map.get(v_iso, {})
        om = om_map.get(v_iso, {})

        # Temperature
        if prefer_open_meteo_primary and pd.notna(om.get("temp_c")):
            t_c = float(om["temp_c"])
        elif hp.get("temp_c") is not None:
            t_c = float(hp["temp_c"])
        elif v_iso in grid_temp_map:
            t_c = float(grid_temp_map[v_iso])
        elif pd.notna(om.get("temp_c")):
            t_c = float(om["temp_c"])
        else:
            t_c = last_temp_c
        last_temp_c = t_c

        # Relative Humidity
        if prefer_open_meteo_primary and pd.notna(om.get("rh_pct")):
            rh_pct = float(om["rh_pct"])
        elif hp.get("rh_pct") is not None:
            rh_pct = float(hp["rh_pct"])
        elif v_iso in grid_rh_map:
            rh_pct = float(grid_rh_map[v_iso])
        elif pd.notna(om.get("rh_pct")):
            rh_pct = float(om["rh_pct"])
        else:
            rh_pct = last_rh_pct
        rh_pct = float(np.clip(rh_pct, 1.0, 100.0))
        last_rh_pct = rh_pct

        # Dewpoint
        if prefer_open_meteo_primary and pd.notna(om.get("dewpoint_c")):
            dew_c = float(om["dewpoint_c"])
        elif hp.get("dew_c") is not None:
            dew_c = float(hp["dew_c"])
        elif v_iso in grid_dew_map:
            dew_c = float(grid_dew_map[v_iso])
        elif pd.notna(om.get("dewpoint_c")):
            dew_c = float(om["dewpoint_c"])
        else:
            dew_c = round(t_c - ((100.0 - rh_pct) / 5.0), 2)

        # Wind Speed, Gust & Direction
        if prefer_open_meteo_primary and pd.notna(om.get("wspd_ms")):
            wspd_ms = float(om["wspd_ms"])
        elif v_iso in grid_wspd_map:
            wspd_ms = float(grid_wspd_map[v_iso])
        elif hp.get("wspd_ms") is not None:
            wspd_ms = float(hp["wspd_ms"])
        elif pd.notna(om.get("wspd_ms")):
            wspd_ms = float(om["wspd_ms"])
        else:
            wspd_ms = last_wspd_ms
        last_wspd_ms = wspd_ms

        g_grid = float(grid_wgst_map.get(v_iso, 0.0))
        g_om = float(om.get("wgst_ms", 0.0)) if pd.notna(om.get("wgst_ms")) else 0.0
        if prefer_open_meteo_primary and g_om > 0.0:
            wgst_ms = max(wspd_ms, g_om)
        elif g_grid > 0.0:
            wgst_ms = max(wspd_ms, g_grid)
        elif g_om > 0.0:
            wgst_ms = max(wspd_ms, g_om)
        else:
            wgst_ms = round(wspd_ms * 1.35, 2)

        if prefer_open_meteo_primary and pd.notna(om.get("wdir_deg")):
            wdir_deg = float(om["wdir_deg"])
        elif v_iso in grid_wdir_map:
            wdir_deg = float(grid_wdir_map[v_iso])
        elif hp.get("wdir_deg") is not None:
            wdir_deg = float(hp["wdir_deg"])
        elif pd.notna(om.get("wdir_deg")):
            wdir_deg = float(om["wdir_deg"])
        else:
            wdir_deg = last_wdir_deg
        last_wdir_deg = wdir_deg

        # Probability of Precipitation (PoP %)
        if hp.get("pop_pct") is not None:
            pop_pct = float(hp["pop_pct"])
        elif v_iso in grid_pop_map:
            pop_pct = float(grid_pop_map[v_iso])
        elif pd.notna(om.get("pop_pct")):
            pop_pct = float(om["pop_pct"])
        else:
            pop_pct = last_pop_pct
        if prefer_open_meteo_primary and pd.notna(om.get("pop_pct")):
            pop_pct = max(
                float(om["pop_pct"]),
                pop_pct if v_iso in grid_pop_map or hp.get("pop_pct") is not None else 0.0,
            )
        pop_pct = float(np.clip(pop_pct, 0.0, 100.0))
        last_pop_pct = pop_pct

        # Quantitative Precipitation Forecast (QPF mm/hr)
        short_fc = str(
            hp.get("short_fc")
            or ("Live NWP Grid" if prefer_open_meteo_primary else "NWS Gridpoint MTR")
        )
        has_nws_qpf_slot = v_iso in grid_qpf_map
        nws_grid_qpf = float(grid_qpf_map.get(v_iso, 0.0))
        om_qpf = float(om.get("qpf_mm", 0.0)) if pd.notna(om.get("qpf_mm")) else 0.0

        if prefer_open_meteo_primary and not has_nws_qpf_slot and om_qpf > 0.0:
            qpf_1hr_mm = round(om_qpf, 3)
        elif has_nws_qpf_slot:
            # Strictly preserve official NWS /gridpoints/MTR QPF (including true 0.0 mm hours)
            qpf_1hr_mm = round(nws_grid_qpf, 3)
        elif om_qpf > 0.0:
            # Beyond NWS NDFD QPF horizon (or if NDFD QPF array is empty), use Open-Meteo NWP QPF
            qpf_1hr_mm = round(om_qpf, 3)
        elif not grid_qpf_map and not om_map:
            qpf_1hr_mm = round(
                synthesize_qpf_from_pop_and_text(pop_pct, rh_pct, short_fc), 3
            )
        else:
            qpf_1hr_mm = 0.0

        # Sky Cover (%)
        if v_iso in grid_sky_map:
            sky_pct = float(grid_sky_map[v_iso])
        elif pd.notna(om.get("sky_pct")):
            sky_pct = float(om["sky_pct"])
        else:
            sky_pct = 65.0 if pop_pct >= 25.0 else last_sky_pct
        sky_pct = float(np.clip(sky_pct, 0.0, 100.0))
        last_sky_pct = sky_pct

        def _om_opt(key: str, ndigits: int = 2):
            v = om.get(key)
            if v is None or pd.isna(v):
                return None
            return round(float(v), ndigits)

        rows.append({
            "issue_time_utc": issue_iso,
            "valid_time_utc": v_iso,
            "lead_time_hours": lead_hrs,
            "nws_temp_c": round(t_c, 2),
            "raw_nws_temp_c": round(t_c, 2),
            "nws_dewpoint_c": round(dew_c, 2),
            "nws_rh_pct": round(rh_pct, 1),
            "nws_wind_speed_ms": round(wspd_ms, 2),
            "nws_wind_gust_ms": round(wgst_ms, 2),
            "nws_wind_dir_deg": round(wdir_deg % 360.0, 1),
            "nws_pop_pct": round(pop_pct, 1),
            "nws_qpf_1hr_mm": round(qpf_1hr_mm, 3),
            "nws_sky_cover_pct": round(sky_pct, 1),
            "short_forecast": short_fc,
            "om_temp_c": _om_opt("temp_c", 2),
            "om_dewpoint_c": _om_opt("dewpoint_c", 2),
            "om_rh_pct": _om_opt("rh_pct", 1),
            "om_wind_speed_ms": _om_opt("wspd_ms", 2),
            "om_wind_gust_ms": _om_opt("wgst_ms", 2),
            "om_wind_dir_deg": _om_opt("wdir_deg", 1),
            "om_sky_cover_pct": _om_opt("sky_pct", 1),
            "om_freezing_level_m": _om_opt("freezing_level_m", 1),
        })

    return pd.DataFrame(rows)


def fetch_and_store_nws_hourly(db_path: str = "tassajara_weather.db") -> int:
    """
    Fetches the latest 7-day hourly forecast from NWS /gridpoints/MTR/... (+ /forecastHourly & Open-Meteo),
    inserts the operational batch into nws_forecasts, and logs summary accumulation.
    """
    now_hr_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    df_fc = fetch_nws_gridpoints_dataframe(
        now_hour_utc=now_hr_utc,
        include_past_hours=0,
        prefer_open_meteo_primary=False,
    )
    if df_fc.empty:
        logger.warning("NWS /gridpoints/MTR and Open-Meteo forecast fetch returned 0 rows.")
        return 0

    df_future = df_fc[
        pd.to_datetime(df_fc["valid_time_utc"], utc=True) >= pd.Timestamp(now_hr_utc)
    ].copy()
    ens_map = fetch_open_meteo_ensemble_qpf_map(forecast_days=8)
    _vk = pd.to_datetime(df_future["valid_time_utc"], utc=True).dt.floor("h").map(lambda t: t.isoformat())
    for _c in ('ens_qpf_mean_mm', 'ens_qpf_p90_mm', 'chews_qpf_mean_mm', 'ens_qpf_spread_mm'):
        df_future[_c] = _vk.map(lambda k, c=_c: ens_map.get(k, {}).get(c))
    rows_to_insert = [
        (
            str(r["issue_time_utc"]),
            str(r["valid_time_utc"]),
            int(r["lead_time_hours"]),
            float(r["nws_temp_c"]),
            float(r["nws_dewpoint_c"]) if pd.notna(r["nws_dewpoint_c"]) else None,
            float(r["nws_rh_pct"]),
            float(r["nws_wind_speed_ms"]),
            float(r["nws_wind_gust_ms"]),
            float(r["nws_wind_dir_deg"]),
            float(r["nws_pop_pct"]),
            float(r["nws_qpf_1hr_mm"]),
            float(r["nws_sky_cover_pct"]),
            str(r["short_forecast"]),
            float(r["om_temp_c"]) if pd.notna(r.get("om_temp_c")) else None,
            float(r["om_dewpoint_c"]) if pd.notna(r.get("om_dewpoint_c")) else None,
            float(r["om_rh_pct"]) if pd.notna(r.get("om_rh_pct")) else None,
            float(r["om_wind_speed_ms"]) if pd.notna(r.get("om_wind_speed_ms")) else None,
            float(r["om_wind_gust_ms"]) if pd.notna(r.get("om_wind_gust_ms")) else None,
            float(r["om_wind_dir_deg"]) if pd.notna(r.get("om_wind_dir_deg")) else None,
            float(r["om_sky_cover_pct"]) if pd.notna(r.get("om_sky_cover_pct")) else None,
            float(r["ens_qpf_mean_mm"]) if pd.notna(r.get("ens_qpf_mean_mm")) else None,
            float(r["ens_qpf_p90_mm"]) if pd.notna(r.get("ens_qpf_p90_mm")) else None,
            float(r["chews_qpf_mean_mm"]) if pd.notna(r.get("chews_qpf_mean_mm")) else None,
            float(r["ens_qpf_spread_mm"]) if pd.notna(r.get("ens_qpf_spread_mm")) else None,
            float(r["om_freezing_level_m"]) if pd.notna(r.get("om_freezing_level_m")) else None,
        )
        for _, r in df_future.iterrows()
    ]

    with sqlite3.connect(db_path, timeout=30) as conn:
        existing_cols = {c[1] for c in conn.execute("PRAGMA table_info(nws_forecasts)").fetchall()}
        for om_col in (
            "om_temp_c", "om_dewpoint_c", "om_rh_pct",
            "om_wind_speed_ms", "om_wind_gust_ms", "om_wind_dir_deg", "om_sky_cover_pct",
            "ens_qpf_mean_mm", "ens_qpf_p90_mm", "chews_qpf_mean_mm", "ens_qpf_spread_mm", "om_freezing_level_m",
        ):
            if om_col not in existing_cols:
                conn.execute(f"ALTER TABLE nws_forecasts ADD COLUMN {om_col} REAL;")
        conn.executemany(
            """
            INSERT OR REPLACE INTO nws_forecasts (
                issue_time_utc, valid_time_utc, lead_time_hours,
                nws_temp_c, nws_dewpoint_c, nws_rh_pct,
                nws_wind_speed_ms, nws_wind_gust_ms, nws_wind_dir_deg,
                nws_pop_pct, nws_qpf_1hr_mm, nws_sky_cover_pct, short_forecast,
                om_temp_c, om_dewpoint_c, om_rh_pct,
                om_wind_speed_ms, om_wind_gust_ms, om_wind_dir_deg, om_sky_cover_pct,
                ens_qpf_mean_mm, ens_qpf_p90_mm, chews_qpf_mean_mm, ens_qpf_spread_mm, om_freezing_level_m
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()

    wet_fc_hrs = sum(1 for r in rows_to_insert if r[10] > 0.0)
    total_qpf_mm = sum(r[10] for r in rows_to_insert)
    logger.info(
        f"Stored {len(rows_to_insert)} NWS /gridpoints/MTR hourly periods "
        f"({wet_fc_hrs} wet hrs, total 7d QPF = {total_qpf_mm:.2f} mm / {total_qpf_mm/25.4:.2f} in)."
    )
    return len(rows_to_insert)


def prune_old_forecasts(db_path: str = "tassajara_weather.db", keep_days: int = 14) -> None:
    """
    Prunes superseded multi-batch operational forecasts older than `keep_days`,
    retaining 1 canonical causal verification row (closest to 6h lead, preferring
    Open-Meteo-backed rows) per historical valid_time_utc in nws_forecasts and per
    (valid_time_utc, model_version) in mos_corrected_forecasts.
    """
    cutoff_iso = (
        datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        - timedelta(days=int(keep_days))
    ).isoformat()
    with sqlite3.connect(db_path, timeout=30) as conn:
        nws_cols = {c[1] for c in conn.execute("PRAGMA table_info(nws_forecasts)").fetchall()}
        source_rank_sql = (
            "CASE WHEN om_temp_c IS NOT NULL THEN 0 "
            "WHEN short_forecast = 'Archived NWP Grid' THEN 1 ELSE 2 END ASC,"
            if "om_temp_c" in nws_cols
            else "CASE WHEN short_forecast = 'Archived NWP Grid' THEN 0 ELSE 1 END ASC,"
        )
        conn.execute(
            f"""
            DELETE FROM nws_forecasts
            WHERE valid_time_utc < ?
              AND rowid NOT IN (
                  SELECT rowid FROM (
                      SELECT rowid,
                             ROW_NUMBER() OVER (
                                 PARTITION BY valid_time_utc
                                 ORDER BY
                                     CASE WHEN lead_time_hours >= 1 AND issue_time_utc < valid_time_utc THEN 0 ELSE 1 END ASC,
                                     {source_rank_sql}
                                     ABS(lead_time_hours - 6) ASC,
                                     issue_time_utc DESC
                             ) AS rn
                      FROM nws_forecasts
                      WHERE valid_time_utc < ?
                  ) WHERE rn = 1
              )
            """,
            (cutoff_iso, cutoff_iso),
        )
        conn.execute(
            """
            DELETE FROM mos_corrected_forecasts
            WHERE valid_time_utc < ?
              AND rowid NOT IN (
                  SELECT rowid FROM (
                      SELECT rowid,
                             ROW_NUMBER() OVER (
                                 PARTITION BY valid_time_utc, model_version
                                 ORDER BY
                                     CASE WHEN issue_time_utc < valid_time_utc THEN 0 ELSE 1 END ASC,
                                     ABS((julianday(valid_time_utc) - julianday(issue_time_utc)) * 24.0 - 6.0) ASC,
                                     issue_time_utc DESC
                             ) AS rn
                      FROM mos_corrected_forecasts
                      WHERE valid_time_utc < ?
                  ) WHERE rn = 1
              )
            """,
            (cutoff_iso, cutoff_iso),
        )
        conn.commit()


ingest_nws_forecasts = fetch_and_store_nws_hourly
fetch_and_store_nws_forecasts = fetch_and_store_nws_hourly
run_nws_ingest = fetch_and_store_nws_hourly
main = fetch_and_store_nws_hourly


if __name__ == "__main__":
    fetch_and_store_nws_hourly()