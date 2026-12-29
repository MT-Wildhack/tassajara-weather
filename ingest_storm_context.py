#!/usr/bin/env python3
"""Fail-soft external storm signals: NWS MTR alerts, USGS OGC API 11151870, CNRFC FFG cache."""

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger("TassajaraStormContext")

NWS_HEADERS = {
    "User-Agent": "(TassajaraZenMountainCenter-MOS/3.3, tzmc-weather@tassajara.org)",
    "Accept": "application/geo+json",
}
TASS_LAT, TASS_LON = 36.2337, -121.5501
USGS_SITE_ID = "USGS-11151870"
USGS_THRESHOLDS_FT = {"action": 13.0, "moderate": 15.0, "record": 16.34}


def _set_state_json(conn: sqlite3.Connection, key: str, payload: Dict[str, Any], ts_iso: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, NULL, ?)",
        (key, json.dumps(payload), ts_iso),
    )


def fetch_nws_mtr_active_alerts() -> Optional[Dict[str, Any]]:
    url = f"https://api.weather.gov/alerts/active?point={TASS_LAT},{TASS_LON}"
    try:
        r = requests.get(url, headers=NWS_HEADERS, timeout=10)
        r.raise_for_status()
        feats = (r.json() or {}).get("features") or []
        alerts = []
        for f in feats:
            p = f.get("properties") or {}
            alerts.append({
                "event": str(p.get("event") or "NWS Alert"),
                "severity": str(p.get("severity") or ""),
                "headline": str(p.get("headline") or ""),
                "onset": p.get("onset"),
                "expires": p.get("expires"),
                "senderName": str(p.get("senderName") or "NWS Monterey"),
            })
        return {"fetched_utc": datetime.now(timezone.utc).isoformat(), "alerts": alerts}
    except Exception as exc:
        logger.warning(f"NWS MTR alerts fetch skipped (offline/transient): {exc}")
        return None


def fetch_usgs_arroyo_seco_latest():
    """Fetches live stage (00065), discharge CFS (00060), 3h stage trend, and 72h peak stage for USGS 11151870."""
    import json as _json
    import urllib.request as _ureq
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz

    now_ref = datetime.now(timezone.utc)
    headers = {"User-Agent": "tassajara-weather/1.0 (TZMC Hydrological Monitor)", "Accept": "application/geo+json, application/json"}

    def _get_json(url: str) -> dict:
        req = _ureq.Request(url, headers=headers)
        with _ureq.urlopen(req, timeout=15) as resp:
            return _json.loads(resp.read().decode("utf-8"))

    base = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
    stage_data = _get_json(f"{base}/latest-continuous/items?f=json&monitoring_location_id=USGS-11151870&parameter_code=00065")
    feats = stage_data.get("features") or []
    if not feats:
        raise RuntimeError("USGS 11151870 OGC latest-continuous returned no 00065 features")
    props = feats[0].get("properties") or {}
    stage_ft = round(float(props["value"]), 2) if props.get("value") is not None else None
    obs_utc = props.get("time")

    discharge_cfs = None
    try:
        cfs_data = _get_json(f"{base}/latest-continuous/items?f=json&monitoring_location_id=USGS-11151870&parameter_code=00060")
        c_feats = cfs_data.get("features") or []
        if c_feats and (c_feats[0].get("properties") or {}).get("value") is not None:
            discharge_cfs = round(float(c_feats[0]["properties"]["value"]), 1)
    except Exception:
        discharge_cfs = None

    stage_delta_3h_ft = None
    stage_peak_72h_ft = None
    stage_peak_72h_utc = None
    stage_series_72h = []
    if stage_ft is not None:
        try:
            end_dt = _dt.fromisoformat(obs_utc.replace("Z", "+00:00")) if obs_utc else now_ref.astimezone(_tz.utc)
            t_start = (end_dt - _td(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t_end = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            hist = _get_json(
                f"{base}/continuous/items?f=json&monitoring_location_id=USGS-11151870&parameter_code=00065&time={t_start}/{t_end}&limit=1000"
            )
            pts = []
            for ft in hist.get("features") or []:
                p = ft.get("properties") or {}
                if p.get("value") is not None and p.get("time"):
                    pts.append((_dt.fromisoformat(p["time"].replace("Z", "+00:00")), float(p["value"])))
            if pts:
                target = end_dt - _td(hours=3)
                closest_t, closest_v = min(pts, key=lambda x: abs((x[0] - target).total_seconds()))
                if abs((closest_t - target).total_seconds()) <= 5400:
                    stage_delta_3h_ft = round(stage_ft - closest_v, 2)
                peak_t, peak_v = max(pts, key=lambda x: x[1])
                if stage_ft > peak_v:
                    peak_t, peak_v = end_dt, stage_ft
                stage_peak_72h_ft = round(peak_v, 2)
                stage_peak_72h_utc = peak_t.isoformat()
                hourly_peaks = {}
                for t_pt, v_pt in sorted(pts, key=lambda x: x[0]):
                    bk = t_pt.replace(minute=0, second=0, microsecond=0)
                    if bk not in hourly_peaks or v_pt > hourly_peaks[bk][1]:
                        hourly_peaks[bk] = (t_pt, v_pt)
                stage_series_72h = [
                    [t_pt.strftime("%Y-%m-%dT%H:%MZ"), round(v_pt, 2)]
                    for _, (t_pt, v_pt) in sorted(hourly_peaks.items())
                ]
                end_iso = end_dt.strftime("%Y-%m-%dT%H:%MZ")
                if not stage_series_72h or stage_series_72h[-1][0] < end_iso:
                    stage_series_72h.append([end_iso, round(stage_ft, 2)])
        except Exception:
            pass

    return {
        "site_id": "11151870",
        "site_name": "Arroyo Seco Canyon (USGS 11151870)",
        "stage_ft": stage_ft,
        "discharge_cfs": discharge_cfs,
        "stage_delta_3h_ft": stage_delta_3h_ft,
        "stage_peak_72h_ft": stage_peak_72h_ft,
        "stage_peak_72h_utc": stage_peak_72h_utc,
        "stage_series_72h": stage_series_72h,
        "observed_utc": obs_utc,
        "fetched_utc": now_ref.isoformat(),
        "status": "OK" if stage_ft is not None else "NoData",
    }


def fetch_cnrfc_ffg_if_stale(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
    """Fail-soft daily cache for CNRFC 1h/3h/6h FFG; never blocks on NoData or network errors."""
    now_dt = datetime.now(timezone.utc)
    row = conn.execute("SELECT updated_utc FROM ingest_state WHERE key = 'cnrfc_ffg_json'").fetchone()
    if row and row[0]:
        try:
            age_h = (now_dt - datetime.fromisoformat(row[0])).total_seconds() / 3600.0
            if age_h < 20.0:
                return None
        except Exception:
            pass
    # Query official NOAA NWS / CNRFC Flash Flood Guidance text product for Monterey (MTR)
    import re
    list_url = "https://api.weather.gov/products/types/FFG/locations/MTR"
    try:
        r_list = requests.get(list_url, headers=NWS_HEADERS, timeout=10)
        r_list.raise_for_status()
        graph = (r_list.json() or {}).get("@graph") or []
        if not graph or not graph[0].get("@id"):
            raise RuntimeError("No active MTR FFG text bulletin")
        r_prod = requests.get(graph[0]["@id"], headers=NWS_HEADERS, timeout=10)
        r_prod.raise_for_status()
        text = str((r_prod.json() or {}).get("productText") or "")
        ffg_1h = ffg_3h = ffg_6h = None
        for line in text.splitlines():
            up = line.upper()
            if any(k in up for k in ("CAC053", "CAZ517", "MONTEREY")):
                nums = re.findall(r"\b\d+\.\d+\b", line)
                if len(nums) >= 3:
                    ffg_1h, ffg_3h, ffg_6h = float(nums[0]), float(nums[1]), float(nums[2])
                    break
        if ffg_1h is None and ffg_3h is None and ffg_6h is None:
            raise RuntimeError("No Monterey FFG line matched in MTR bulletin")
        return {"status": "OK", "ffg_1h_in": ffg_1h, "ffg_3h_in": ffg_3h, "ffg_6h_in": ffg_6h, "fetched_utc": now_dt.isoformat()}
    except Exception as exc:
        logger.info(f"CNRFC FFG daily fetch unavailable/NoData ({exc}); preserving prior cache.")
        return None


def refresh_external_storm_context(db_path: str = "tassajara_weather.db") -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    alerts = fetch_nws_mtr_active_alerts()
    usgs = fetch_usgs_arroyo_seco_latest()
    with sqlite3.connect(db_path, timeout=20) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS ingest_state (key TEXT PRIMARY KEY, val_text TEXT, val_num REAL, updated_utc TEXT)"
        )
        if alerts is not None:
            _set_state_json(conn, "nws_mtr_alerts_json", alerts, now_iso)
        if usgs is not None:
            _set_state_json(conn, "usgs_11151870_json", usgs, now_iso)
        ffg = fetch_cnrfc_ffg_if_stale(conn)
        if ffg is not None:
            _set_state_json(conn, "cnrfc_ffg_json", ffg, now_iso)
        conn.commit()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    refresh_external_storm_context()
