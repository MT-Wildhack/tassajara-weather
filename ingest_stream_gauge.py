#!/usr/bin/env python3
"""Local Milesight UG56-915M HTTP webhook listener & QC engine for Tassajara Creek."""

import base64
import json
import logging
import os
import re
import sqlite3
import struct
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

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
HEX16_RE = re.compile(r"^[0-9A-F]{16}$")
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
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ingest_state (
            key TEXT PRIMARY KEY, val_text TEXT, val_num REAL, updated_utc TEXT
        );
        CREATE TABLE IF NOT EXISTS stream_gauge_observations (
            valid_time_utc TEXT,
            gauge_id TEXT DEFAULT 'TASS_CREEK_FOOTBRIDGE',
            stream_stage_m REAL,
            stream_stage_ft REAL,
            rate_of_rise_m_hr REAL DEFAULT 0.0,
            estimated_discharge_cfs REAL,
            water_temp_c REAL,
            battery_v REAL,
            sensor_health TEXT DEFAULT 'OK',
            qc_flag TEXT DEFAULT 'OK',
            PRIMARY KEY (valid_time_utc, gauge_id)
        );
        CREATE INDEX IF NOT EXISTS idx_stream_gauge_time
            ON stream_gauge_observations(valid_time_utc);
        """
    )
    return conn


def _set_state(
    conn: sqlite3.Connection,
    key: str,
    val_text: Optional[str],
    val_num: Optional[float],
    ts: str,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO ingest_state (key, val_text, val_num, updated_utc) VALUES (?, ?, ?, ?)",
        (key, val_text, val_num, ts),
    )


def _get_state_json(conn: sqlite3.Connection, key: str, default: Any) -> Any:
    row = conn.execute("SELECT val_text FROM ingest_state WHERE key = ?", (key,)).fetchone()
    if not row or not row[0]:
        return default
    try:
        return json.loads(row[0])
    except Exception:
        return default


def _normalize_eui(raw: Any) -> str:
    return re.sub(r"[:\-\s]", "", str(raw or "")).upper()


def _is_valid_eui(eui: str) -> bool:
    return bool(HEX16_RE.match(eui))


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
        elif ch == 0x83 and typ == 0x67 and i + 3 <= n:
            out["water_temp_c"] = round(struct.unpack("<h", raw[i:i + 2])[0] / 10.0, 2)
            i += 3
        elif ch in (0x03, 0x04) and typ == 0x82 and i + 2 <= n:
            out["distance_m"] = round(struct.unpack("<H", raw[i:i + 2])[0] / 1000.0, 4)
            i += 2
        elif ch in (0x83, 0x93) and typ == 0x82 and i + 3 <= n:
            # EM410-RDL threshold / mutation rapid-alarm payload (2B mm + 1B alarm status)
            out["distance_m"] = round(struct.unpack("<H", raw[i:i + 2])[0] / 1000.0, 4)
            i += 3
        elif ch in (0x04, 0x05) and typ == 0x00 and i + 1 <= n:
            out["tilt_flag"] = int(raw[i]) != 0
            i += 1
        elif ch == 0xFF:
            break
        else:
            break
    return out


def _parse_timestamp_utc(ts_raw: Any) -> str:
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    if ts_raw is None or ts_raw == "":
        return now_iso
    if isinstance(ts_raw, (int, float)):
        epoch = float(ts_raw)
        if epoch > 1e12:
            epoch /= 1000.0
        try:
            return datetime.fromtimestamp(epoch, tz=timezone.utc).replace(microsecond=0).isoformat()
        except Exception:
            return now_iso
    s = str(ts_raw).strip()
    if re.match(r"^\d+(?:\.\d+)?$", s):
        return _parse_timestamp_utc(float(s))
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
        return dt.replace(microsecond=0).isoformat()
    except Exception:
        return now_iso


def parse_milesight_uplink(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts normalized fields from UG56 Embedded NS JSON (object, objectJSON, or Base64 TLV)."""
    obj = payload.get("object") or payload.get("decoded_payload")
    if obj is None and payload.get("objectJSON"):
        try:
            obj = json.loads(str(payload["objectJSON"]))
        except Exception:
            obj = None
    if not isinstance(obj, dict):
        obj = payload if isinstance(payload, dict) else {}

    dev_eui = _normalize_eui(
        payload.get("devEUI")
        or payload.get("dev_eui")
        or (payload.get("deviceInfo") or {}).get("devEui")
        or (payload.get("end_device_ids") or {}).get("dev_eui")
        or ""
    )
    parsed: Dict[str, Any] = {
        "dev_eui": dev_eui,
        "valid_time_utc": _parse_timestamp_utc(
            payload.get("time") or payload.get("received_at") or payload.get("timestamp")
        ),
        "distance_m": None,
        "water_temp_c": None,
        "battery_v": None,
        "battery_pct": None,
        "tilt_flag": False,
    }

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

    b64_raw = payload.get("data") or (payload.get("uplink_message") or {}).get("frm_payload")
    if parsed["distance_m"] is None and parsed["water_temp_c"] is None and b64_raw:
        tlv = decode_milesight_tlv_b64(str(b64_raw))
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
    try:
        row = conn.execute(
            "SELECT precip_1hr_mm FROM local_observations WHERE valid_time_utc >= ? ORDER BY valid_time_utc DESC LIMIT 1",
            ((now_dt - timedelta(hours=2)).isoformat(),),
        ).fetchone()
        return bool(row and row[0] is not None and float(row[0]) >= 1.0)
    except sqlite3.OperationalError:
        return False


def _load_radar_history(conn: sqlite3.Connection, gauge_id: str, now_dt: datetime) -> List[Dict[str, Any]]:
    """Loads recent confirmed radar-only readings from ingest_state (with DB bootstrap fallback)."""
    hist = _get_state_json(conn, "creek_recent_radar_json", None)
    if isinstance(hist, list) and hist:
        return [
            {"ts": str(x["ts"]), "stage_m": float(x["stage_m"])}
            for x in hist
            if isinstance(x, dict) and x.get("ts") and x.get("stage_m") is not None
        ]
    rows = conn.execute(
        """
        SELECT valid_time_utc, stream_stage_m FROM stream_gauge_observations
        WHERE gauge_id = ? AND qc_flag = 'OK' AND stream_stage_m IS NOT NULL
          AND valid_time_utc >= ? AND valid_time_utc < ?
        ORDER BY valid_time_utc ASC
        """,
        (gauge_id, (now_dt - timedelta(minutes=120)).isoformat(), now_dt.isoformat()),
    ).fetchall()
    return [{"ts": str(r[0]), "stage_m": float(r[1])} for r in rows[-16:]]


def _check_debris_dam_drop(
    conn: sqlite3.Connection,
    now_dt: datetime,
    stage_m: float,
    radar_hist: List[Dict[str, Any]],
) -> Tuple[bool, float]:
    """Flags >= 0.5 ft drop over 15-30 min confirmed across 2+ consecutive radar OK uplinks during rain."""
    if not _is_active_rain(conn, now_dt):
        return False, 0.0
    prior = [
        (datetime.fromisoformat(x["ts"]), float(x["stage_m"]))
        for x in radar_hist
        if datetime.fromisoformat(x["ts"]) < now_dt
        and (now_dt - datetime.fromisoformat(x["ts"])).total_seconds() <= 2700.0
    ]
    if len(prior) < 2:
        return False, 0.0
    prior.sort(key=lambda pair: pair[0], reverse=True)
    prev_ok_stage = prior[0][1]
    baseline_stages = [
        st_v
        for dt_v, st_v in prior
        if 12.0 <= ((now_dt - dt_v).total_seconds() / 60.0) <= 45.0
    ]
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

    # Enforce configured DevEUI routing once real EUIs replace placeholders in creek_landmarks.json
    euis = cfg.get("device_euis") or {}
    radar_eui = _normalize_eui(euis.get("radar_eui"))
    temp_eui = _normalize_eui(euis.get("temp_eui"))
    has_radar_eui = _is_valid_eui(radar_eui)
    has_temp_eui = _is_valid_eui(temp_eui)
    dev_eui = p["dev_eui"]
    if dev_eui and (has_radar_eui or has_temp_eui):
        if has_radar_eui and dev_eui == radar_eui:
            temp_c = None
        elif has_temp_eui and dev_eui == temp_eui:
            dist_m = None
        elif has_radar_eui and has_temp_eui:
            logger.warning(f"Ignoring uplink from unregistered DevEUI: {dev_eui}")
            return {"status": "ignored", "reason": "unknown_dev_eui", "dev_eui": dev_eui}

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
            radar_hist = _load_radar_history(conn, gauge_id, now_dt)
            prior_radar = sorted(
                (
                    (datetime.fromisoformat(x["ts"]), float(x["stage_m"]))
                    for x in radar_hist
                    if datetime.fromisoformat(x["ts"]) < now_dt
                ),
                key=lambda pair: pair[0],
                reverse=True,
            )

            if dist_m < min_d or dist_m > max_d or stage_m < -0.5:
                qc_flag = "QC_OUT_OF_RANGE"
            else:
                if prior_radar:
                    prev_ok_dt, prev_ok_stage = prior_radar[0]
                    dt_min = (now_dt - prev_ok_dt).total_seconds() / 60.0
                    delta_m = stage_m - prev_ok_stage
                    if 0.0 < dt_min <= 20.0 and abs(delta_m) > SPIKE_JUMP_M:
                        confirmed = False
                        pending = _get_state_json(conn, "creek_pending_spike_json", None)
                        if isinstance(pending, dict) and pending.get("ts") and pending.get("stage_m") is not None:
                            pend_dt = datetime.fromisoformat(str(pending["ts"]))
                            pend_age = (now_dt - pend_dt).total_seconds() / 60.0
                            pend_stage = float(pending["stage_m"])
                            if 0.0 < pend_age <= 25.0 and (
                                abs(stage_m - pend_stage) <= SPIKE_CONFIRM_TOL_M
                                or (
                                    (stage_m - prev_ok_stage) * (pend_stage - prev_ok_stage) > 0
                                    and abs(delta_m) >= 0.30
                                )
                            ):
                                confirmed = True
                        if not confirmed:
                            qc_flag = "QC_SPIKE_UNCONFIRMED"
                            _set_state(
                                conn,
                                "creek_pending_spike_json",
                                json.dumps({"ts": ts_iso, "stage_m": stage_m}),
                                stage_m,
                                ts_iso,
                            )
                        else:
                            _set_state(conn, "creek_pending_spike_json", "", None, ts_iso)
                    else:
                        _set_state(conn, "creek_pending_spike_json", "", None, ts_iso)

                # Anchor rate-of-rise on a 10-90 min baseline so 5-min storm cadence stays live
                if qc_flag == "OK":
                    anchor = next(
                        (
                            (dt_v, st_v)
                            for dt_v, st_v in prior_radar
                            if 10.0 <= ((now_dt - dt_v).total_seconds() / 60.0) <= 90.0
                        ),
                        None,
                    )
                    if anchor is not None:
                        anchor_dt_min = (now_dt - anchor[0]).total_seconds() / 60.0
                        rise_m_hr = round((stage_m - anchor[1]) / (anchor_dt_min / 60.0), 3)

            if qc_flag == "OK":
                is_dam, drop_ft = _check_debris_dam_drop(conn, now_dt, stage_m, radar_hist)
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

                updated_hist = [x for x in radar_hist if x["ts"] != ts_iso]
                updated_hist.append({"ts": ts_iso, "stage_m": stage_m})
                updated_hist.sort(key=lambda x: x["ts"])
                _set_state(
                    conn,
                    "creek_recent_radar_json",
                    json.dumps(updated_hist[-16:]),
                    stage_m,
                    ts_iso,
                )
        else:
            s_row = conn.execute(
                """
                SELECT stream_stage_m, stream_stage_ft, rate_of_rise_m_hr, sensor_health
                FROM stream_gauge_observations
                WHERE gauge_id = ? AND qc_flag = 'OK' AND stream_stage_m IS NOT NULL
                  AND valid_time_utc >= ?
                ORDER BY valid_time_utc DESC LIMIT 1
                """,
                (gauge_id, (now_dt - timedelta(minutes=30)).isoformat()),
            ).fetchone()
            if s_row:
                stage_m, stage_ft, rise_m_hr = s_row[0], s_row[1], s_row[2]
                # Preserve active radar tilt/debris-dam warning across temp-only packets
                if health == "OK" and s_row[3] in ("TILT_WARNING", "DEBRIS_DAM_DROP_ANOMALY"):
                    health = str(s_row[3])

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

    res = {
        "status": "ok",
        "ts": ts_iso,
        "stage_ft": stage_ft,
        "rise_m_hr": rise_m_hr,
        "water_temp_c": temp_c,
        "qc_flag": qc_flag,
        "health": health,
    }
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
        req_path = urlsplit(self.path).path.rstrip("/")
        if req_path == "/health":
            self._send_json(200, {"status": "healthy", "service": "tzmc-stream-gauge"})
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        parts = urlsplit(self.path)
        if parts.path.rstrip("/") != "/milesight/uplink":
            self._send_json(404, {"error": "invalid_endpoint"})
            return
        if WEBHOOK_TOKEN and self.headers.get("X-TZMC-Token", "").strip() != WEBHOOK_TOKEN:
            self._send_json(401, {"error": "unauthorized"})
            return
        qs = parse_qs(parts.query)
        event = (qs.get("event") or [""])[0].strip().lower()
        if event and event not in ("up", "uplink"):
            self._send_json(200, {"status": "ignored", "event": event})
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
    with _connect_wal(DB_PATH):
        pass
    server = ThreadingHTTPServer((WEBHOOK_HOST, WEBHOOK_PORT), MilesightWebhookHandler)
    logger.info(f"Milesight HTTP webhook listener active on {WEBHOOK_HOST}:{WEBHOOK_PORT}/milesight/uplink")
    server.serve_forever()


if __name__ == "__main__":
    main()
