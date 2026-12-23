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


def fetch_usgs_arroyo_seco_latest() -> Optional[Dict[str, Any]]:
    """Queries modernized USGS Water Data OGC API v1 (NOT legacy waterservices.usgs.gov)."""
    url = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/latest-continuous/items"
    params = {
        "monitoring_location_id": USGS_SITE_ID,
        "parameter_code": "00065",
        "f": "json",
        "limit": 5,
    }
    try:
        r = requests.get(url, params=params, headers={"Accept": "application/geo+json"}, timeout=12)
        r.raise_for_status()
        feats = (r.json() or {}).get("features") or []
        if not feats:
            return None
        props = feats[0].get("properties") or {}
        val = props.get("value")
        stage_ft = round(float(val), 2) if val is not None else None
        return {
            "site_id": "11151870",
            "site_name": "Arroyo Seco nr Greenfield (Downstream Context)",
            "stage_ft": stage_ft,
            "unit": str(props.get("unit_of_measure") or "ft"),
            "obs_time_utc": str(props.get("time") or ""),
            "thresholds_ft": USGS_THRESHOLDS_FT,
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        logger.warning(f"USGS OGC API 11151870 fetch skipped (offline/transient): {exc}")
        return None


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
            return {"status": "NoData", "ffg_1h_in": None, "ffg_3h_in": None, "ffg_6h_in": None, "fetched_utc": now_dt.isoformat()}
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
            return {"status": "NoData", "ffg_1h_in": None, "ffg_3h_in": None, "ffg_6h_in": None, "fetched_utc": now_dt.isoformat()}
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
