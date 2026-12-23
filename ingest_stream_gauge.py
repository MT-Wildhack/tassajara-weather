#!/usr/bin/env python3
"""Local Milesight UG56-915M HTTP webhook listener & QC engine for Tassajara Creek."""

import base64
import json
import logging
import os
import sqlite3
import struct
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/stream_gauge_ingest.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("TassajaraStreamGauge")

DB_PATH = os.getenv("TZMC_DB_PATH", "tassajara_weather.db")
LANDMARKS_PATH = Path(os.getenv("TZMC_LANDMARKS_PATH", "data/creek_landmarks.json"))
WEBHOOK_HOST = os.getenv("MILESIGHT_WEBHOOK_HOST", "0.0.0.0")
WEBHOOK_PORT = int(os.getenv("MILESIGHT_WEBHOOK_PORT", "8090"))
WEBHOOK_TOKEN = (os.getenv("MILESIGHT_WEBHOOK_TOKEN") or "").strip()

FT_PER_M = 3.28084
SPIKE_JUMP_M = 0.35          # ~1.15 ft abrupt jump requires 2nd-sample confirmation
SPIKE_CONFIRM_TOL_M = 0.25   # 2nd sample within 0.25 m confirms real shift
DEBRIS_DROP_M = 0.1524       # 0.50 ft abrupt drop threshold for debris-dam detector
DB_LOCK = threading.Lock()


def load_landmarks() -> Dict[str, Any]:
    default = {
        "gauge_id": "TASS_CREEK_FOOTBRIDGE",
        "bridge_datum_m": 4.572,
        "radar_min_valid_m": 0.30,
        "radar_max_valid_m": 10.0,
        "device_euis": {},
    }
    if LANDMARKS_PATH.exists():
        try:
            default.update(json.loads(LANDMARKS_PATH.read_text(encoding="utf-8")))
        except Exception as exc:
            logger.warning(f"Failed reading {LANDMARKS_PATH}: {exc}")
    return default


def _connect_wal(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=20)
    conn.execute("PRAGMA busy_timeout = 15000;")
    if os.getenv("TZMC_LOCAL_WAL", "1") == "1":
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingest_state (
            key TEXT PRIMARY KEY, val_text TEXT, val_num REAL, updated_utc TEXT
        )
        """
    )
    return conn


def _set_state(conn: sqlite3.Connection, key: str, val_text: Optional[str], val_num: Optional[float], ts: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, ?, ?)",
        (key, val_text, val_num, ts),
    )


def decode_milesight_tlv_b64(b64_data: str) -> Dict[str, Any]:
    """Fallback TLV decoder for Milesight EM410-RDL & EM500-PT100 raw LoRaWAN payloads."""
    out: Dict[str, Any] = {}
    try:
        raw = base64.b64decode(b64_data)
    except Exception:
        return out
    i, n = 0, len(raw)
    while i + 2 <= n:
        ch, typ = raw[i], raw[i + 1]
        i += 2
        if ch == 0x01 and typ == 0x75 and i + 1 <= n:
            out["battery_pct"] = float(raw[i])
            i += 1
        elif ch == 0x03 and typ == 0x67 and i + 2 <= n:
            out["water_temp_c"] = round(struct.unpack("<h", raw[i:i + 2])[0] / 10.0, 2)
            i += 2
        elif ch in (0x03, 0x04) and typ == 0x82 and i + 2 <= n:
            out["distance_m"] = round(struct.unpack("<H", raw[i:i + 2])[0] / 1000.0, 4)
            i += 2
        elif ch in (0x04, 0x05) and typ == 0x00 and i + 1 <= n:
            out["tilt_flag"] = int(raw[i]) != 0
            i += 1
        elif ch == 0xFF:
            break
        else:
            break
    return out


def parse_milesight_uplink(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts normalized fields from UG56 Embedded NS JSON (with Base64 TLV fallback)."""
    obj = payload.get("object") or payload.get("decoded_payload") or payload
    if not isinstance(obj, dict):
        obj = {}
    parsed: Dict[str, Any] = {
        "dev_eui": str(payload.get("devEUI") or payload.get("dev_eui") or payload.get("deviceInfo", {}).get("devEui") or "").upper(),
        "valid_time_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "distance_m": None,
        "water_temp_c": None,
        "battery_v": None,
        "battery_pct": None,
        "tilt_flag": False,
    }
    ts_raw = payload.get("time") or payload.get("received_at") or payload.get("timestamp")
    if ts_raw:
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")).astimezone(timezone.utc)
            parsed["valid_time_utc"] = dt.replace(microsecond=0).isoformat()
        except Exception:
            pass

    if "distance" in obj and obj["distance"] is not None:
        d_val = float(obj["distance"])
        parsed["distance_m"] = round(d_val / 1000.0, 4) if d_val > 25.0 else round(d_val, 4)
    if "temperature" in obj and obj["temperature"] is not None:
        parsed["water_temp_c"] = round(float(obj["temperature"]), 2)
    if "battery" in obj and obj["battery"] is not None:
        b_pct = float(obj["battery"])
        parsed["battery_pct"] = b_pct
        parsed["battery_v"] = round(3.0 + 0.006 * max(0.0, min(100.0, b_pct)), 3)
    if "battery_v" in obj and obj["battery_v"] is not None:
        parsed["battery_v"] = round(float(obj["battery_v"]), 3)
    pos = str(obj.get("position") or obj.get("tilt_status") or "").lower()
    if pos in ("tilt", "tilted", "1", "true"):
        parsed["tilt_flag"] = True

    if parsed["distance_m"] is None and parsed["water_temp_c"] is None and payload.get("data"):
        tlv = decode_milesight_tlv_b64(str(payload["data"]))
        for k in ("distance_m", "water_temp_c", "battery_pct", "tilt_flag"):
            if k in tlv and parsed.get(k) in (None, False):
                parsed[k] = tlv[k]
        if parsed["battery_v"] is None and parsed["battery_pct"] is not None:
            parsed["battery_v"] = round(3.0 + 0.006 * max(0.0, min(100.0, parsed["battery_pct"])), 3)
    return parsed


def _is_active_rain(conn: sqlite3.Connection, now_dt: datetime) -> bool:
    """True if Stone Office recorded active rain in the past 60 min (I15, I60, or hourly)."""
    cutoff = (now_dt - timedelta(minutes=75)).isoformat()
    st_rows = dict(
        conn.execute(
            "SELECT key, val_num FROM ingest_state WHERE key IN ('stone_office_i15_mm','stone_office_i60_mm') AND updated_utc >= ?",
            (cutoff,),
        ).fetchall()
    )
    if float(st_rows.get("stone_office_i15_mm") or 0.0) >= 0.5:
        return True
    if float(st_rows.get("stone_office_i60_mm") or 0.0) >= 1.5:
        return True
    row = conn.execute(
        "SELECT precip_1hr_mm FROM local_observations WHERE valid_time_utc >= ? ORDER BY valid_time_utc DESC LIMIT 1",
        ((now_dt - timedelta(hours=2)).isoformat(),),
    ).fetchone()
    return bool(row and row[0] is not None and float(row[0]) >= 1.0)


def _check_debris_dam_drop(conn: sqlite3.Connection, gauge_id: str, now_dt: datetime, stage_m: float) -> Tuple[bool, float]:
    """Flags >= 0.5 ft drop over 15-30 min confirmed across 2+ consecutive OK uplinks during active rain."""
    if not _is_active_rain(conn, now_dt):
        return False, 0.0
    rows = conn.execute(
        """
        SELECT valid_time_utc, stream_stage_m FROM stream_gauge_observations
        WHERE gauge_id = ? AND qc_flag = 'OK' AND stream_stage_m IS NOT NULL
          AND valid_time_utc >= ? AND valid_time_utc < ?
        ORDER BY valid_time_utc DESC LIMIT 8
        """,
        (gauge_id, (now_dt - timedelta(minutes=45)).isoformat(), now_dt.isoformat()),
    ).fetchall()
    if len(rows) < 2:
        return False, 0.0
    prev_ok_stage = float(rows[0][1])
    baseline_stages = []
    for ts_s, st_v in rows:
        age_min = (now_dt - datetime.fromisoformat(ts_s)).total_seconds() / 60.0
        if 12.0 <= age_min <= 45.0:
            baseline_stages.append(float(st_v))
    if not baseline_stages:
        return False, 0.0
    peak_prior = max(baseline_stages)
    drop_now = peak_prior - stage_m
    drop_prev = peak_prior - prev_ok_stage
    if drop_now >= DEBRIS_DROP_M and drop_prev >= (0.65 * DEBRIS_DROP_M):
        return True, round(drop_now * FT_PER_M, 2)
    return False, 0.0


def process_uplink(payload: Dict[str, Any], db_path: str = DB_PATH) -> Dict[str, Any]:
    cfg = load_landmarks()
    gauge_id = str(cfg.get("gauge_id", "TASS_CREEK_FOOTBRIDGE"))
    datum_m = float(cfg.get("bridge_datum_m", 4.572))
    min_d = float(cfg.get("radar_min_valid_m", 0.30))
    max_d = float(cfg.get("radar_max_valid_m", 10.0))

    p = parse_milesight_uplink(payload)
    ts_iso = p["valid_time_utc"]
    now_dt = datetime.fromisoformat(ts_iso)
    dist_m = p["distance_m"]
    temp_c = p["water_temp_c"]
    batt_v = p["battery_v"]

    if dist_m is None and temp_c is None:
        return {"status": "ignored", "reason": "no_distance_or_temp"}

    with DB_LOCK, _connect_wal(db_path) as conn:
        if dist_m is not None:
            _set_state(conn, "creek_radar_last_utc", ts_iso, dist_m, ts_iso)
        if temp_c is not None:
            _set_state(conn, "creek_temp_last_utc", ts_iso, temp_c, ts_iso)

        if temp_c is None:
            t_row = conn.execute(
                "SELECT water_temp_c FROM stream_gauge_observations WHERE gauge_id = ? AND water_temp_c IS NOT NULL AND valid_time_utc >= ? ORDER BY valid_time_utc DESC LIMIT 1",
                (gauge_id, (now_dt - timedelta(minutes=60)).isoformat()),
            ).fetchone()
            temp_c = float(t_row[0]) if t_row else None

        stage_m, stage_ft, rise_m_hr = None, None, 0.0
        qc_flag = "OK"
        health = "TILT_WARNING" if p["tilt_flag"] else "OK"
        if batt_v is not None and batt_v < 3.15:
            health = "LOW_BATTERY"

        if dist_m is not None:
            stage_m = round(datum_m - dist_m, 3)
            stage_ft = round(stage_m * FT_PER_M, 2)
            if dist_m < min_d or dist_m > max_d or stage_m < -0.5:
                qc_flag = "QC_OUT_OF_RANGE"
            else:
                prev_ok = conn.execute(
                    "SELECT valid_time_utc, stream_stage_m FROM stream_gauge_observations WHERE gauge_id = ? AND qc_flag = 'OK' AND stream_stage_m IS NOT NULL AND valid_time_utc < ? ORDER BY valid_time_utc DESC LIMIT 1",
                    (gauge_id, ts_iso),
                ).fetchone()
                prev_raw = conn.execute(
                    "SELECT valid_time_utc, stream_stage_m, qc_flag FROM stream_gauge_observations WHERE gauge_id = ? AND stream_stage_m IS NOT NULL AND valid_time_utc < ? ORDER BY valid_time_utc DESC LIMIT 1",
                    (gauge_id, ts_iso),
                ).fetchone()
                if prev_ok:
                    prev_ok_dt = datetime.fromisoformat(prev_ok[0])
                    dt_min = (now_dt - prev_ok_dt).total_seconds() / 60.0
                    delta_m = stage_m - float(prev_ok[1])
                    if 0.0 < dt_min <= 20.0 and abs(delta_m) > SPIKE_JUMP_M:
                        confirmed = False
                        if prev_raw and prev_raw[2] == "QC_SPIKE_UNCONFIRMED":
                            if abs(stage_m - float(prev_raw[1])) <= SPIKE_CONFIRM_TOL_M or (
                                (stage_m - float(prev_ok[1])) * (float(prev_raw[1]) - float(prev_ok[1])) > 0
                                and abs(delta_m) >= 0.30
                            ):
                                confirmed = True
                        if not confirmed:
                            qc_flag = "QC_SPIKE_UNCONFIRMED"
                    if qc_flag == "OK" and 10.0 <= dt_min <= 90.0:
                        rise_m_hr = round(delta_m / (dt_min / 60.0), 3)

            if qc_flag == "OK":
                is_dam, drop_ft = _check_debris_dam_drop(conn, gauge_id, now_dt, stage_m)
                if is_dam:
                    health = "DEBRIS_DAM_DROP_ANOMALY"
                    _set_state(
                        conn,
                        "creek_debris_dam_anomaly_json",
                        json.dumps({"active": True, "drop_ft": drop_ft, "detected_utc": ts_iso, "stage_ft": stage_ft}),
                        drop_ft,
                        ts_iso,
                    )
                else:
                    _set_state(
                        conn,
                        "creek_debris_dam_anomaly_json",
                        json.dumps({"active": False, "drop_ft": 0.0, "checked_utc": ts_iso}),
                        0.0,
                        ts_iso,
                    )
        else:
            s_row = conn.execute(
                "SELECT stream_stage_m, stream_stage_ft, rate_of_rise_m_hr FROM stream_gauge_observations WHERE gauge_id = ? AND qc_flag = 'OK' AND stream_stage_m IS NOT NULL AND valid_time_utc >= ? ORDER BY valid_time_utc DESC LIMIT 1",
                (gauge_id, (now_dt - timedelta(minutes=30)).isoformat()),
            ).fetchone()
            if s_row:
                stage_m, stage_ft, rise_m_hr = s_row[0], s_row[1], s_row[2]

        conn.execute(
            """
            INSERT OR REPLACE INTO stream_gauge_observations (
                valid_time_utc, gauge_id, stream_stage_m, stream_stage_ft,
                rate_of_rise_m_hr, estimated_discharge_cfs, water_temp_c,
                battery_v, sensor_health, qc_flag
            ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
            """,
            (ts_iso, gauge_id, stage_m, stage_ft, rise_m_hr, temp_c, batt_v, health, qc_flag),
        )
        conn.commit()

    res = {"status": "ok", "ts": ts_iso, "stage_ft": stage_ft, "rise_m_hr": rise_m_hr, "water_temp_c": temp_c, "qc_flag": qc_flag, "health": health}
    logger.info(f"Gauge uplink stored: {res}")
    return res


class MilesightWebhookHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug(fmt, *args)

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "healthy", "service": "tzmc-stream-gauge"})
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/milesight/uplink":
            self._send_json(404, {"error": "invalid_endpoint"})
            return
        if WEBHOOK_TOKEN and self.headers.get("X-TZMC-Token", "").strip() != WEBHOOK_TOKEN:
            self._send_json(401, {"error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 65536:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            result = process_uplink(payload)
            self._send_json(200, result)
        except Exception as exc:
            logger.error(f"Uplink processing error: {exc}")
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    server = ThreadingHTTPServer((WEBHOOK_HOST, WEBHOOK_PORT), MilesightWebhookHandler)
    logger.info(f"Milesight HTTP webhook listener active on {WEBHOOK_HOST}:{WEBHOOK_PORT}/milesight/uplink")
    server.serve_forever()


if __name__ == "__main__":
    main()
